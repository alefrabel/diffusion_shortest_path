import math
import torch
import torch.nn as nn

from tokenizer import get_tokenizer
from transformers.models.phi3.configuration_phi3 import Phi3Config
from models.my_phi3 import BidirectionalPhi3Model


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        half = d_model // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, dtype=torch.float32) / half
        )
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        # sigma: (B,) float — noise level
        args = sigma[:, None].float() * self.freqs[None, :]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)  # (B, d_model)
        return self.mlp(emb)


class DiffusionLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        tokenizer = get_tokenizer(cfg, use_mask=True)

        self.vocab_size    = len(tokenizer)
        self.pad_token_id  = tokenizer.encode("[PAD]")[0]
        self.mask_token_id = tokenizer.encode("[MASK]")[0]
        self.bos_token_id  = tokenizer.encode("BoS")[0]
        self.eos_token_id  = tokenizer.encode("EoS")[0]

        config = Phi3Config(
            vocab_size=self.vocab_size,
            bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            attn_implementation="sdpa",
            **cfg.model.parameters,
        )
        config.use_cache = False

        self.transformer = BidirectionalPhi3Model(config)
        self.lm_head     = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.time_embed  = SinusoidalTimeEmbedding(config.hidden_size)

    def forward(self, x_t, sigma, attention_mask=None):
        """
        x_t:   (B, L) noisy token ids — corruptible positions may be [MASK]
        sigma: (B,)   noise level = -log(1 - t), float >= 0
        """
        B, L = x_t.shape

        if attention_mask is None:
            attention_mask = torch.ones(B, L, device=x_t.device, dtype=torch.long)
        else:
            attention_mask = attention_mask.to(dtype=torch.long, device=x_t.device)

        inputs_embeds = self.transformer.get_input_embeddings()(x_t)

        sigma = sigma.to(device=x_t.device, dtype=inputs_embeds.dtype)
        sigma = sigma.clamp(max=10.0)
        t_emb = self.time_embed(sigma)  # (B, d_model)
        inputs_embeds = inputs_embeds + t_emb[:, None, :]  # (B, L, d_model)

        outputs = self.transformer(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
        )

        logits = self.lm_head(outputs.last_hidden_state)  # (B, L, vocab_size)
        logits[:, :, self.mask_token_id] = -torch.inf     # SUBS: never predict [MASK]
        return logits


class MDLMNoiser(nn.Module):
    def __init__(self, mask_token_id: int, pad_token_id: int):
        super().__init__()
        self.mask_token_id = mask_token_id
        self.pad_token_id  = pad_token_id

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 is_corruptible: torch.Tensor) -> torch.Tensor:
        """
        x0:             (B, L) clean token ids
        t:              (B,)   continuous timestep in [0, 1], float
        is_corruptible: (B, L) True for answer/CoT positions, False for question
        """
        B, L = x0.shape
        t = t.to(device=x0.device, dtype=torch.float32)

        # With linear schedule alpha_t = 1 - t, masking prob = 1 - alpha_t = t
        should_mask = torch.rand(B, L, device=x0.device) < t.view(B, 1)
        # Pad guard: in leak mode pad_token_id is the real [PAD] id, so [PAD]
        # positions are skipped. In absorbing mode the noiser is built with
        # pad_token_id=-1 — a sentinel that never matches any real id —
        # making this a no-op so EoS-filled tail positions stay corruptible.
        should_mask = should_mask & (x0 != self.pad_token_id)
        should_mask = should_mask & is_corruptible.bool()

        z_t = x0.clone()
        z_t[should_mask] = self.mask_token_id
        return z_t

    @staticmethod
    def t_to_sigma(t: torch.Tensor) -> torch.Tensor:
        # sigma = -log(alpha_t) = -log(1 - t)
        return -torch.log((1 - t).clamp(min=1e-5))