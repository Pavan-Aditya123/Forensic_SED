import torch
import torch.nn as nn


class TemporalClassifier(nn.Module):
    """
    Temporal classifier for BEATs embeddings.

    Input:
        [Batch, Time, 768]

    Output:
        [Batch, num_classes]
    """

    def __init__(
        self,
        input_dim=768,
        num_heads=8,
        num_layers=2,
        hidden_dim=1024,
        dropout=0.1,
        num_classes=None,
    ):
        super().__init__()
        if num_classes is None:
            raise ValueError("num_classes must be specified.")

        # -------------------------------
        # Transformer Encoder
        # -------------------------------
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # -------------------------------
        # Temporal Pooling
        # Converts:
        # [Batch, Time, Feature]
        # ->
        # [Batch, Feature]
        # -------------------------------
        self.pool = nn.AdaptiveAvgPool1d(1)

        # Normalize pooled features
        self.norm = nn.LayerNorm(input_dim)

        # -------------------------------
        # Classification Head
        # -------------------------------
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        """
        Args:
            x : Tensor
                Shape = [Batch, Time, 768]

        Returns:
            logits :
                Shape = [Batch, num_classes]
        """

        # Transformer Encoding
        x = self.transformer(x)

        # [Batch, Time, Feature]
        # ->
        # [Batch, Feature, Time]
        x = x.transpose(1, 2)

        # Global Average Pooling
        x = self.pool(x)

        # Remove last dimension
        # [Batch, Feature, 1]
        # ->
        # [Batch, Feature]
        x = x.squeeze(-1)

        # Normalize
        x = self.norm(x)

        # Multi-label classification logits
        logits = self.classifier(x)

        return logits