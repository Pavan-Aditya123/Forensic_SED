import os

from audio_loader import AudioLoader
from window_generator import SlidingWindowGenerator

# Load audio
loader = AudioLoader()

audio_path = os.path.join(
    os.path.dirname(__file__),
    "..",
    "datasets",
    "test_audio",
    "crime_scene.wav"      # change if your filename is different
)

waveform = loader.load_audio(audio_path)

print(f"Audio Length : {len(waveform)/16000:.2f} sec")

# Generate windows
generator = SlidingWindowGenerator(
    sample_rate=16000,
    window_size=1.0,
    hop_size=0.5
)

windows = generator.generate(waveform)

print(f"Total Windows : {len(windows)}\n")

for i, window in enumerate(windows):
    print(
        f"Window {i+1}: "
        f"{window['start_time']:.2f}s -> "
        f"{window['end_time']:.2f}s"
    )