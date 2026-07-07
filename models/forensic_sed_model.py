import torch
import torch.nn as nn

from models.beats_extractor import BEATsExtractor
from models.temporal_classifier import TemporalClassifier


class ForensicSEDModel(nn.Module):
    """
    Complete Forensic Sound Event Detection Model.

    Waveform
        ↓
    BEATs
        ↓
    Transformer
        ↓
    Multi-label Classifier
    """

    def __init__(self, num_classes):
        super().__init__()

        self.feature_extractor = BEATsExtractor()

        self.classifier = TemporalClassifier(
            num_classes=num_classes
        )

    def forward(self, waveforms):
        """
        Args:
            waveforms:
                Tensor [Batch, Samples]

        Returns:
            logits:
                Tensor [Batch, num_classes]
        """

        # Extract BEATs embeddings
        features = self.feature_extractor.extract(
            waveforms
        )

        # Classification
        logits = self.classifier(features)

        return logits