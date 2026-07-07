import torch


class SlidingWindowGenerator:
    def __init__(
        self,
        sample_rate=16000,
        window_size=1.0,
        hop_size=0.5,
    ):
        self.sample_rate = sample_rate
        self.window_samples = int(window_size * sample_rate)
        self.hop_samples = int(hop_size * sample_rate)

    def generate(self, waveform):

        windows = []

        for start in range(
            0,
            len(waveform) - self.window_samples + 1,
            self.hop_samples,
        ):

            end = start + self.window_samples

            windows.append(
                {
                    "start_sample": start,
                    "end_sample": end,
                    "start_time": start / self.sample_rate,
                    "end_time": end / self.sample_rate,
                    "waveform": waveform[start:end],
                }
            )

        return windows