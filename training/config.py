import torch


# ======================================================
# Dataset
# ======================================================

NUM_CLASSES = 200

SAMPLE_RATE = 16000


# ======================================================
# Training
# ======================================================

BATCH_SIZE = 2

EPOCHS = 1

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4


# ======================================================
# Device
# ======================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ======================================================
# Checkpoints
# ======================================================

CHECKPOINT_DIR = "checkpoints"

BEST_MODEL_NAME = "best_model.pth"

LAST_MODEL_NAME = "last_model.pth"