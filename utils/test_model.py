import os
import sys
import torch
from torch.utils.data import DataLoader

# Add project folders
PROJECT_ROOT = os.path.join(
    os.path.dirname(__file__),
    ".."
)

sys.path.append(
    os.path.join(PROJECT_ROOT, "training")
)

sys.path.append(
    os.path.join(PROJECT_ROOT, "models")
)

from dataset import FSD50KDataset
from collate import collate_fn
from forensic_sed_model import ForensicSEDModel


dataset = FSD50KDataset(
    dataset_root=os.path.join(
        PROJECT_ROOT,
        "Datasets",
        "FSD50K",
    )
)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False,
    collate_fn=collate_fn,
)

batch = next(iter(loader))

print("Waveforms :", batch["waveforms"].shape)
print("Targets   :", batch["targets"].shape)

model = ForensicSEDModel(
    num_classes=200
)

with torch.no_grad():

    logits = model(batch["waveforms"])

print("\nForward Pass Successful!")

print("Logits Shape :", logits.shape)