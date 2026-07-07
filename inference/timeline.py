import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
    )
)

sys.path.append(PROJECT_ROOT)

from inference.predictor import Predictor
from utils.audio_loader import AudioLoader
from utils.label_decoder import LabelDecoder


class TimelineGenerator:
    """
    Performs sliding-window inference on
    a complete audio recording.
    """

    def __init__(
        self,
        sample_rate=16000,
        window_duration=5.0,
        hop_duration=2.5,
    ):

        self.sample_rate = sample_rate

        self.window_samples = int(
            sample_rate * window_duration
        )

        self.hop_samples = int(
            sample_rate * hop_duration
        )

        self.audio_loader = AudioLoader(
            sample_rate=sample_rate,
            fixed_length=False,
        )

        self.predictor = Predictor()

        self.decoder = LabelDecoder(
            os.path.join(
                PROJECT_ROOT,
                "Datasets",
                "FSD50K",
                "Ground_Truth",
                "FSD50K.ground_truth",
                "vocabulary.csv",
            )
        )

    def analyze(
        self,
        audio_path,
        threshold=0.5,
    ):

        waveform = self.audio_loader.load_audio(
            audio_path
        )

        results = []

        total_samples = len(waveform)

        start = 0

        while start < total_samples:

            end = start + self.window_samples

            window = waveform[start:end]

            # Pad last window
            if len(window) < self.window_samples:

                import torch.nn.functional as F

                window = F.pad(
                    window,
                    (
                        0,
                        self.window_samples
                        - len(window),
                    ),
                )

            probabilities = (
                self.predictor.predict_waveform(
                    window
                )
            )

            predictions = self.decoder.decode(
                probabilities,
                threshold=threshold,
            )

            results.append(
                {
                    "start_time": start
                    / self.sample_rate,

                    "end_time": min(
                        end,
                        total_samples,
                    )
                    / self.sample_rate,

                    "predictions": predictions,
                }
            )

            start += self.hop_samples

        return results