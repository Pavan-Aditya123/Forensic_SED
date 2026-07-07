import os
import sys

# Allow importing from models and utils
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "models"))
sys.path.append(os.path.dirname(__file__))

from audio_loader import AudioLoader
from window_generator import SlidingWindowGenerator
from beats_extractor import BEATsExtractor

# Load audio
loader = AudioLoader()

audio_path = os.path.join(
    os.path.dirname(__file__),
    "..",
    "datasets",
    "test_audio",
    "crime_scene.wav"   # change if needed
)

waveform = loader.load_audio(audio_path)

# Generate windows
generator = SlidingWindowGenerator(
    sample_rate=16000,
    window_size=1.0,
    hop_size=0.5
)

windows = generator.generate(waveform)

print(f"Generated {len(windows)} windows")

# Load BEATs
extractor = BEATsExtractor()

print("BEATs loaded successfully!\n")

# Test first window only
features = extractor.extract(windows[0]["waveform"])

print("Feature Shape:", features.shape)
print("Feature Type :", features.dtype)