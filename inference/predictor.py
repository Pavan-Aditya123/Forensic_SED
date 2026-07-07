import os
import sys

import torch

# --------------------------------------------------
# Project Path
# --------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
    )
)

sys.path.append(PROJECT_ROOT)

# --------------------------------------------------
# Imports
# --------------------------------------------------

from models.forensic_sed_model import (
    ForensicSEDModel,
)

from training.config import (
    DEVICE,
    NUM_CLASSES,
    CHECKPOINT_DIR,
    BEST_MODEL_NAME,
)

from utils.audio_loader import AudioLoader


class Predictor:
    """
    Loads the trained model and performs inference.

    Supports prediction from:
        • Audio file
        • Waveform
    """

    def __init__(self):

        self.device = DEVICE

        self.audio_loader = AudioLoader(
            sample_rate=16000,
            fixed_length=False,
        )

        self.model = ForensicSEDModel(
            num_classes=NUM_CLASSES,
        )

        checkpoint_path = os.path.join(
            PROJECT_ROOT,
            CHECKPOINT_DIR,
            BEST_MODEL_NAME,
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
        )

        self.model.load_state_dict(
            checkpoint
        )

        self.model.to(self.device)

        self.model.eval()

        print("Model loaded successfully.")

    @torch.no_grad()
    def predict_waveform(
        self,
        waveform,
    ):
        """
        Predict from a waveform tensor.
        """

        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        waveform = waveform.to(self.device)

        logits = self.model(
            waveform
        )

        probabilities = torch.sigmoid(
            logits
        )

        return probabilities.squeeze(0).cpu()

    @torch.no_grad()
    def predict(
        self,
        audio_path,
    ):
        """
        Predict directly from an audio file.
        """

        waveform = self.audio_loader.load_audio(
            audio_path
        )

        return self.predict_waveform(
            waveform
        )