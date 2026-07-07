import torch.nn as nn


def get_loss_function():
    """
    Returns the loss function used for
    multi-label sound event detection.
    """

    return nn.BCEWithLogitsLoss()