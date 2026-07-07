from pathlib import Path
import sys

import pandas as pd
from torch.utils.data import Dataset

# Add utils folder to Python path
sys.path.append(
    str(Path(__file__).parent.parent / "utils")
)

from audio_loader import AudioLoader
from label_encoder import LabelEncoder


class FSD50KDataset(Dataset):
    """
    PyTorch Dataset for the FSD50K development dataset.
    """

    def __init__(
        self,
        dataset_root,
        split=None,
    ):

        self.dataset_root = Path(dataset_root)

        # -------------------------
        # Dataset Paths
        # -------------------------

        self.audio_dir = (
            self.dataset_root /
            "Audio" /
            "FSD50K.dev_audio"
        )

        self.csv_path = (
            self.dataset_root /
            "Ground_Truth" /
            "FSD50K.ground_truth" /
            "dev.csv"
        )

        self.vocab_path = (
            self.dataset_root /
            "Ground_Truth" /
            "FSD50K.ground_truth" /
            "vocabulary.csv"
        )

        # -------------------------
        # Read CSV files
        # -------------------------

        self.data = pd.read_csv(self.csv_path)

        # -------------------------
        # Official FSD50K Split
        # -------------------------

        if split is not None:
            self.data = self.data[
                self.data["split"] == split
            ].reset_index(drop=True)

        self.vocabulary = pd.read_csv(
            self.vocab_path,
            header=None,
        )

        # -------------------------
        # Audio Loader
        # -------------------------

        self.audio_loader = AudioLoader(
            sample_rate=16000,
            fixed_length = True,
        )

        # -------------------------
        # Label Encoder
        # -------------------------

        self.label_encoder = LabelEncoder(
            self.vocab_path
        )

        print(f"Loaded {len(self.data)} clips")
        print(f"Loaded {len(self.vocabulary)} classes")

    def __len__(self):
        """
        Total number of samples.
        """
        return len(self.data)

    def __getitem__(self, idx):
        """
        Returns one dataset sample.
        """

        row = self.data.iloc[idx]

        filename = str(row["fname"]) + ".wav"

        audio_path = self.audio_dir / filename

        # -------------------------
        # Load audio
        # -------------------------

        waveform = self.audio_loader.load_audio(audio_path)

        # -------------------------
        # Labels
        # -------------------------

        labels = row["labels"]

        target = self.label_encoder.encode(labels)

        mids = row["mids"]

        split = row["split"]

        sample = {
            "waveform": waveform,
            "target": target,
            "audio_path": str(audio_path),
            "filename": filename,
            "labels": labels,
            "mids": mids,
            "split": split,
        }

        return sample