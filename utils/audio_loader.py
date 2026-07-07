import librosa
import soundfile as sf
import torch
import torch.nn.functional as F


class AudioLoader:
    """
    Audio loading utility.

    Training Mode:
        Returns fixed-length waveform
        (pad/crop).

    Inference Mode:
        Returns full waveform.
    """

    def __init__(
        self,
        sample_rate=16000,
        fixed_length=True,
        max_duration=5.0,
    ):

        self.sample_rate = sample_rate

        self.fixed_length = fixed_length

        self.max_samples = int(
            sample_rate * max_duration
        )

    def load_audio(
        self,
        audio_path,
    ):

        waveform, sr = sf.read(audio_path)

        # -------------------------
        # Stereo -> Mono
        # -------------------------

        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)

        # -------------------------
        # Resample
        # -------------------------

        if sr != self.sample_rate:

            waveform = librosa.resample(
                waveform,
                orig_sr=sr,
                target_sr=self.sample_rate,
            )

        waveform = torch.tensor(
            waveform,
            dtype=torch.float32,
        )

        # -------------------------
        # Normalize
        # -------------------------

        max_value = waveform.abs().max()

        if max_value > 0:

            waveform = waveform / max_value

        # -------------------------
        # Training Mode
        # -------------------------

        if self.fixed_length:

            if len(waveform) > self.max_samples:

                waveform = waveform[
                    : self.max_samples
                ]

            elif len(waveform) < self.max_samples:

                pad = (
                    self.max_samples
                    - len(waveform)
                )

                waveform = F.pad(
                    waveform,
                    (0, pad),
                )

        # -------------------------
        # Inference Mode
        # -------------------------
        # Return complete waveform

        return waveform