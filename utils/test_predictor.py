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


predictor = Predictor()

audio_path = os.path.join(
    PROJECT_ROOT,
    "Datasets",
    "FSD50K",
    "Audio",
    "FSD50K.dev_audio",
    "64760.wav",
)

probabilities = predictor.predict(audio_path)

print("\nPrediction Successful!")
print("-------------------------")

print("Output Shape :", probabilities.shape)

print("Maximum Probability :", probabilities.max().item())

print("Minimum Probability :", probabilities.min().item())