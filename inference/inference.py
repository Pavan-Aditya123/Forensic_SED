import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
    )
)

sys.path.append(PROJECT_ROOT)

from inference.timeline import TimelineGenerator


class ForensicInference:
    """
    High-level interface for forensic
    sound event detection.
    """

    def __init__(self):

        self.timeline = TimelineGenerator()

    def analyze(
        self,
        audio_path,
        threshold=0.5,
    ):

        return self.timeline.analyze(
            audio_path,
            threshold=threshold,
        )