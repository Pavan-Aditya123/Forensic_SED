import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
    )
)

sys.path.append(PROJECT_ROOT)

from inference.inference import (
    ForensicInference,
)

engine = ForensicInference()

audio_path = os.path.join(
    PROJECT_ROOT,
    "Datasets",
    "FSD50K",
    "Audio",
    "FSD50K.dev_audio",
    "64760.wav",
)

results = engine.analyze(
    audio_path,
    threshold=0.5,
)

print("\nWindow Predictions")
print("------------------------------")

for window in results:

    print(
        f"\n[{window['start_time']:.2f} - "
        f"{window['end_time']:.2f}]"
    )

    if not window["predictions"]:
        print("No events detected.")
        continue

    for event in window["predictions"]:

        print(
            f"{event['class']:<35}"
            f"{event['confidence']:.3f}"
        )