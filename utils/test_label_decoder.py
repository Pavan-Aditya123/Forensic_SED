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
from utils.label_decoder import LabelDecoder

predictor = Predictor()

decoder = LabelDecoder(
    os.path.join(
        PROJECT_ROOT,
        "Datasets",
        "FSD50K",
        "Ground_Truth",
        "FSD50K.ground_truth",
        "vocabulary.csv",
    )
)

audio_path = os.path.join(
    PROJECT_ROOT,
    "Datasets",
    "FSD50K",
    "Audio",
    "FSD50K.dev_audio",
    "64760.wav",
)

probabilities = predictor.predict(audio_path)

predictions = decoder.decode(
    probabilities,
    threshold=0.50,
)

print("\nDetected Sounds")
print("--------------------------")

if len(predictions) == 0:
    print("No sounds detected.")

else:

    for prediction in predictions:

        print(
            f"{prediction['class']:<35}"
            f"{prediction['confidence']:.4f}"
        )