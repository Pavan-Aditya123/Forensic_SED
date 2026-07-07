import os
import sys

# Add project folders to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "models"))
sys.path.append(os.path.dirname(__file__))

from audio_loader import AudioLoader
from window_generator import SlidingWindowGenerator
from beats_extractor import BEATsExtractor
from temporal_classifier import TemporalClassifier

# Load audio
loader = AudioLoader()

audio_path = os.path.join(
    os.path.dirname(__file__),
    "..",
    "datasets",
    "test_audio",
    "crime_scene.wav"   # Change if needed
)

waveform = loader.load_audio(audio_path)

# Generate windows
generator = SlidingWindowGenerator(
    sample_rate=16000,
    window_size=1.0,
    hop_size=0.5
)

windows = generator.generate(waveform)

# Load BEATs
extractor = BEATsExtractor()

# Extract features from the first window
features = extractor.extract(windows[0]["waveform"])

print("BEATs Feature Shape :", features.shape)

# Load Transformer
classifier = TemporalClassifier()

# Pass BEATs features through Transformer
output = classifier(features)

print("Transformer Output Shape :", output.shape)