import sys
import os
import torch

# Add beats folder to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "beats"))

from BEATs import BEATs, BEATsConfig

# Path to checkpoint
checkpoint_path = os.path.join(
    os.path.dirname(__file__),
    "..",
    "checkpoints",
    "BEATs_iter3_plus_AS2M.pt"
)

print("Loading checkpoint...")

checkpoint = torch.load(checkpoint_path, map_location="cpu")

cfg = BEATsConfig(checkpoint["cfg"])

model = BEATs(cfg)

model.load_state_dict(checkpoint["model"])

model.eval()

print("✅ BEATs model loaded successfully!")

print("\nModel Information")
print("-------------------------")
print("Embedding Dimension:", cfg.encoder_embed_dim)
print("Encoder Layers:", cfg.encoder_layers)
print("Attention Heads:", cfg.encoder_attention_heads)