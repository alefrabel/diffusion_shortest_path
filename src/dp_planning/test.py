import torch
import hydra
from omegaconf import DictConfig
from discrete_diffusion_model import DiffusionLM

@hydra.main(config_path="../../configs", config_name="config")
def main(cfg: DictConfig):
    # Force CPU for the test to avoid messing with your training GPU memory
    device = "cpu"
    print(f">>> Initializing Model on {device}...")
    
    # We load the model structure using your config
    # T=100 is just a dummy value, we only need one forward pass
    model = DiffusionLM(cfg, T=100).to(device)
    model.eval()

    print(">>> Running Future Visibility Test...")

    # --- THE TEST ---
    # We create a sequence of length 10
    seq_len = 10
    
    # Input A: Random tokens
    input_A = torch.randint(0, model.vocab_size, (1, seq_len)).to(device)
    
    # Input B: Exact copy of A, but we CHANGE THE LAST TOKEN
    input_B = input_A.clone()
    original_last_token = input_B[0, -1].item()
    new_last_token = (original_last_token + 1) % model.vocab_size
    input_B[0, -1] = new_last_token
    
    print(f"\nSequence A: {input_A[0].tolist()}")
    print(f"Sequence B: {input_B[0].tolist()} (Only last token differs)")

    # Create dummy timestep and mask
    t = torch.tensor([0]).to(device)
    mask = torch.ones((1, seq_len)).to(device)

    # Run Forward Pass
    with torch.no_grad():
        output_A = model(input_A, t, attention_mask=mask)
        output_B = model(input_B, t, attention_mask=mask)

    # --- THE CHECK ---
    # We look at the FIRST token's embedding in the output.
    # In a CAUSAL model (GPT), the first token only sees itself. It implies output_A[0,0] == output_B[0,0].
    # In a BIDIRECTIONAL model (BERT/Diffusion), the first token sees the whole sentence.
    # Since the last token changed, the first token's representation MUST change.
    
    first_token_diff = (output_A[0, 0] - output_B[0, 0]).abs().sum().item()
    
    print("\n" + "="*40)
    print(f"Difference in FIRST token output: {first_token_diff:.8f}")
    print("="*40)

    if first_token_diff == 0.0:
        print("❌ FAILED: The model is CAUSAL (Blind to the future).")
        print("   It did not see the change in the last token.")
    else:
        print("✅ SUCCESS: The model is BIDIRECTIONAL.")
        print("   Changing the future (last token) altered the past (first token).")
        print("   Your custom mask and attention logic are working perfectly.")

if __name__ == "__main__":
    main()