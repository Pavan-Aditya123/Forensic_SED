import os
import sys

from torch.utils.data import DataLoader

# Add training folder
sys.path.append(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "training",
    )
)

from dataset import FSD50KDataset
from collate import collate_fn


dataset = FSD50KDataset(
    dataset_root=os.path.join(
        os.path.dirname(__file__),
        "..",
        "Datasets",
        "FSD50K",
    )
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    collate_fn=collate_fn,
)

batch = next(iter(loader))

print("\nBatch Information")
print("---------------------------")

print("Waveforms :", batch["waveforms"].shape)
print("Targets   :", batch["targets"].shape)
print("Filenames :", len(batch["filenames"]))
print("Labels    :", len(batch["labels"]))