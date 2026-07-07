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

timeline = TimelineGenerator()

audio_path = os.path.join(
    PROJECT_ROOT,
    "Datasets",
    "FSD50K",
    "Audio",
    "FSD50K.dev_audio",
    "64760.wav",
)

results = timeline.analyze(
    audio_path,
    threshold=0.5,
)

print("\nTimeline Results")
print("----------------------------")

for window in results:

    print(
        f"\n{window['start_time']:.2f}"
        f" - "
        f"{window['end_time']:.2f}"
    )

    for event in window["predictions"]:

        print(
            f"  {event['class']:<35}"
            f"{event['confidence']:.3f}"
        )