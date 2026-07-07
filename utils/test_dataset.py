import os
import sys

# Add training folder to Python path
sys.path.append(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "training",
    )
)

from dataset import FSD50KDataset

dataset = FSD50KDataset(
    dataset_root=os.path.join(
        os.path.dirname(__file__),
        "..",
        "Datasets",
        "FSD50K",
    )
)

print("\nDataset initialized successfully!")
print(f"Dataset Size : {len(dataset)}")

sample = dataset[0]

print("\nSample Information")
print("---------------------------")

print(f"Filename      : {sample['filename']}")
print(f"Split         : {sample['split']}")
print(f"Labels        : {sample['labels']}")

print(f"\nNumber of Windows : {len(sample['windows'])}")

print("\nFirst Window")
print("----------------")
print(sample["windows"][0])

print(f"Target Shape       : {sample['target'].shape}")

print(
    f"Positive Labels    : {int(sample['target'].sum().item())}"
)