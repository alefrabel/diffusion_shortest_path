import torch 
import torch.nn as nn

from tokenizer import get_tokenizer

# 1. Import the specific Config so we can build from scratch (no download)
from transformers.models.phi3.configuration_phi3 import Phi3Config

# 2. Import YOUR custom model that has the bidirectional mask fix
from models.my_phi3 import BidirectionalPhi3Model


class DiffusionLM(nn.Module):
    def __init__(self, cfg, T: int):
        super().__init__()   

        tokenizer = get_tokenizer(cfg)
        self.vocab_size = len(tokenizer)
        self.T = T  # save T for clamping later
        self.pad_token_id = tokenizer.encode("[PAD]")[0]

        # 3. Build Config Manually (Crucial for Custom Size)
        # We pass **cfg.model.parameters to resize layers/heads/hidden_size
        config = Phi3Config(
            vocab_size=self.vocab_size,
            bos_token_id=tokenizer.encode("BoS")[0],
            eos_token_id=tokenizer.encode("EoS")[0],
            pad_token_id=tokenizer.encode("[PAD]")[0],
            attn_implementation="sdpa",
            **cfg.model.parameters,
        )
        
        # Disable cache since we aren't generating text token-by-token
        config.use_cache = False

        # 4. Initialize Custom Bidirectional Model
        # This uses random weights + your custom config + the mask fix
        self.transformer = BidirectionalPhi3Model(config)
        
        # Add LM head separately since base model doesn't include it
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        
        d_model = config.hidden_size

        # Time embedding: t -> R^{d_model}
        self.time_embed = nn.Sequential(
            nn.Embedding(T, d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x_t, t, attention_mask=None):
        """
        x_t: (B, L) noisy token ids at timestep t
        t:   (B,) integer timesteps in [0, T-1]
        """
        batch_size, seq_len = x_t.shape

        if attention_mask is None:
            attention_mask = torch.ones(
                batch_size, seq_len, device=x_t.device, dtype=torch.long
            )
        else:
            attention_mask = attention_mask.to(dtype=torch.long, device=x_t.device)

        # Token embeddings
        inputs_embeds = self.transformer.get_input_embeddings()(x_t)

        # Time embedding (make sure t is on device, long, and clamped)
        t = t.to(x_t.device).long().clamp(min=0, max=self.T - 1)
        t_emb = self.time_embed(t)      # (B, d)
        t_emb = t_emb[:, None, :]       # (B, 1, d)
        inputs_embeds = inputs_embeds + t_emb

        # Forward through transformer (Using the Bidirectional Mask form my_phi3.py)
        outputs = self.transformer(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
        )
        
        # Apply LM head
        logits = self.lm_head(outputs.last_hidden_state)  # (B, L, vocab_size)
        return logits


class DiscreteNoiser(nn.Module):

    def __init__(self, T: int, vocab_size: int, pad_token_id: int, max_corruption: float = 0.95):
        super().__init__()
        self.T = T
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        # Linearly increasing corruption probabilities
        probs = torch.linspace(0.0, max_corruption, T)  
        self.register_buffer("corruption_probs", probs)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, is_corruptible: torch.Tensor):
        """
        Sample x_t ~ q(x_t | x_0, t), ensuring the conditional input (Question) is never corrupted.
        """
        device = x0.device
        B, L = x0.shape

        t = t.to(device=device).long().clamp(min=0, max=self.T - 1)

        # Get corruption probability p_t for each element in the batch
        p_t = self.corruption_probs[t]             # (B,)
        p_t = p_t.view(B, 1)                       # (B, 1) for broadcasting

        # Uniform noise in [0, 1) for each token position
        u = torch.rand(B, L, device=device)        # (B, L)

        # Decide which tokens to corrupt based on probability
        corruption_mask = u < p_t                  # (B, L) bool

        # 1. Never corrupt PAD tokens
        corruption_mask &= (x0 != self.pad_token_id)

        # 2. CRUCIAL: Never corrupt Question tokens (Hard Conditional Constraint)
        corruption_mask &= is_corruptible.bool()

        # Sample random replacement tokens from the vocab, EXCLUDING PAD
        noise = torch.randint(
            low=0,
            high=self.vocab_size - 1,
            size=(B, L),
            device=device,
        )
        # Shift any index >= pad_token_id by +1 so PAD is skipped
        noise = torch.where(noise >= self.pad_token_id, noise + 1, noise)

        # Apply corruption: If corruption_mask is True, use noise; otherwise, keep x0
        x_t = torch.where(corruption_mask, noise, x0)
        return x_t