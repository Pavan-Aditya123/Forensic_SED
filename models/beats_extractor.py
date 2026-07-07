import os
import sys

import torch
import torch.nn as nn

# Add BEATs source to path
sys.path.append(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "beats"
    )
)

from BEATs import BEATs, BEATsConfig


class BEATsExtractor(nn.Module):
    """
    Wrapper around the official Microsoft BEATs model.
    """

    def __init__(self):
        super().__init__()

        checkpoint_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "checkpoints",
            "BEATs_iter3_plus_AS2M.pt"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu"
        )

        cfg = BEATsConfig(checkpoint["cfg"])

        self.model = BEATs(cfg)

        self.model.load_state_dict(
            checkpoint["model"]
        )

        self.model.eval()

    @torch.no_grad()
    def extract(self, waveform):

        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        features, _ = self.model.extract_features(
            waveform
        )

        return features