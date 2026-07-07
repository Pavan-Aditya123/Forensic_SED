import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
    )
)

sys.path.append(PROJECT_ROOT)

from utils.audio_loader import AudioLoader

audio_path = os.path.join(
    PROJECT_ROOT,
    "Datasets",
    "FSD50K",
    "Audio",
    "FSD50K.dev_audio",
    "64760.wav",
)

# -------------------------
# Training Mode
# -------------------------

train_loader = AudioLoader(
    sample_rate=16000,
    fixed_length=True,
)

train_waveform = train_loader.load_audio(
    audio_path
)

print("\nTraining Mode")
print("----------------------")
print("Shape :", train_waveform.shape)
print(
    "Duration :",
    len(train_waveform) / 16000,
    "seconds",
)

# -------------------------
# Inference Mode
# -------------------------

infer_loader = AudioLoader(
    sample_rate=16000,
    fixed_length=False,
)

infer_waveform = infer_loader.load_audio(
    audio_path
)

print("\nInference Mode")
print("----------------------")
print("Shape :", infer_waveform.shape)
print(
    "Duration :",
    len(infer_waveform) / 16000,
    "seconds",
)