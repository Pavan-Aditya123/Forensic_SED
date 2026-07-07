import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
    )
)

sys.path.append(PROJECT_ROOT)

from inference.inference import ForensicInference
from inference.postprocess import EventMerger

engine = ForensicInference()

merger = EventMerger()

audio_path = os.path.join(
    PROJECT_ROOT,
    "Datasets",
    "FSD50K",
    "Audio",
    "FSD50K.dev_audio",
    "64760.wav",
)

results = engine.analyze(audio_path)

merged = merger.merge(results)

print("\nMerged Events")
print("--------------------------")

for event, segments in merged.items():

    print(f"\n{event}")

    for segment in segments:

        print(
            f"  {segment['start_time']:.2f}"
            f" - "
            f"{segment['end_time']:.2f}"
            f"    Confidence: {segment['confidence']:.3f}"
        )