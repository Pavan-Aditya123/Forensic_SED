import os
import sys

import torch
from torch.utils.data import DataLoader

# --------------------------------------------------
# Project Paths
# --------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.append(PROJECT_ROOT)

# --------------------------------------------------
# Imports
# --------------------------------------------------

from training.dataset import FSD50KDataset
from training.collate import collate_fn

from training.config import *

from training.losses import get_loss_function
from training.optimizer import get_optimizer

from training.train import train_one_epoch
from training.validate import validate_one_epoch

from models.forensic_sed_model import (
    ForensicSEDModel,
)

# --------------------------------------------------
# Dataset
# --------------------------------------------------

train_dataset = FSD50KDataset(
    dataset_root=os.path.join(
        PROJECT_ROOT,
        "Datasets",
        "FSD50K",
    ),
    split="train",
)

val_dataset = FSD50KDataset(
    dataset_root=os.path.join(
        PROJECT_ROOT,
        "Datasets",
        "FSD50K",
    ),
    split="val",
)

print("\nDataset Information")
print("---------------------------")
print(f"Training Samples   : {len(train_dataset)}")
print(f"Validation Samples : {len(val_dataset)}")

# --------------------------------------------------
# DataLoaders
# --------------------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)

print("\nDataLoaders Created Successfully")
print("--------------------------------")
print(f"Train Batches      : {len(train_loader)}")
print(f"Validation Batches : {len(val_loader)}")

# --------------------------------------------------
# Model
# --------------------------------------------------

model = ForensicSEDModel(
    num_classes=NUM_CLASSES,
)

model = model.to(DEVICE)

print("\nModel Created Successfully")
print("--------------------------")
print(f"Device : {DEVICE}")

# --------------------------------------------------
# Loss Function
# --------------------------------------------------

criterion = get_loss_function()

print("\nLoss Function")
print("-------------")
print(type(criterion).__name__)

# --------------------------------------------------
# Optimizer
# --------------------------------------------------

optimizer = get_optimizer(
    model=model,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

print("\nOptimizer")
print("---------")
print(type(optimizer).__name__)

# --------------------------------------------------
# Training Loop
# --------------------------------------------------

best_val_loss = float("inf")

print("\nStarting Training...")
print("--------------------------")

for epoch in range(EPOCHS):

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    # -----------------------------
    # Training
    # -----------------------------

    train_loss = train_one_epoch(
        model=model,
        dataloader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=DEVICE,
    )

    # -----------------------------
    # Validation
    # -----------------------------

    (
        val_loss,
        precision,
        recall,
        f1,
    ) = validate_one_epoch(
        model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=DEVICE,
    )

    # -----------------------------
    # Print Results
    # -----------------------------

    print(f"Train Loss : {train_loss:.6f}")
    print(f"Val Loss   : {val_loss:.6f}")

    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")
    print(f"F1 Score   : {f1:.4f}")

    # -----------------------------
    # Save Best Model
    # -----------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        os.makedirs(
            CHECKPOINT_DIR,
            exist_ok=True,
        )

        checkpoint_path = os.path.join(
            CHECKPOINT_DIR,
            BEST_MODEL_NAME,
        )

        torch.save(
            model.state_dict(),
            checkpoint_path,
        )

        print("✅ Best model saved.")