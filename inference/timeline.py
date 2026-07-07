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
from utils.audio_loader import AudioLoader
from utils.label_decoder import LabelDecoder
from inference.postprocess import EventMerger
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path


class TimelineGenerator:
    """
    Performs sliding-window inference on
    a complete audio recording.
    """

    def __init__(
        self,
        sample_rate=16000,
        window_duration=5.0,
        hop_duration=2.5,
    ):

        self.sample_rate = sample_rate

        self.window_samples = int(
            sample_rate * window_duration
        )

        self.hop_samples = int(
            sample_rate * hop_duration
        )

        self.audio_loader = AudioLoader(
            sample_rate=sample_rate,
            fixed_length=False,
        )

        self.predictor = Predictor()

        self.decoder = LabelDecoder(
            os.path.join(
                PROJECT_ROOT,
                "Datasets",
                "FSD50K",
                "Ground_Truth",
                "FSD50K.ground_truth",
                "vocabulary.csv",
            )
        )

        self.merger = EventMerger()

    def analyze(
        self,
        audio_path,
        threshold=0.5,
        hierarchy_filter=False,
    ):

        waveform = self.audio_loader.load_audio(
            audio_path
        )

        results = []

        total_samples = len(waveform)

        start = 0

        while start < total_samples:

            end = start + self.window_samples

            window = waveform[start:end]

            # Pad last window
            if len(window) < self.window_samples:

                import torch.nn.functional as F

                window = F.pad(
                    window,
                    (
                        0,
                        self.window_samples
                        - len(window),
                    ),
                )

            probabilities = (
                self.predictor.predict_waveform(
                    window
                )
            )

            predictions = self.decoder.decode(
                probabilities,
                threshold=threshold,
            )

            results.append(
                {
                    "start_time": start
                    / self.sample_rate,

                    "end_time": min(
                        end,
                        total_samples,
                    )
                    / self.sample_rate,

                    "predictions": predictions,
                }
            )

            start += self.hop_samples

        # Merge events
        merger = EventMerger(hierarchy_filter=hierarchy_filter)
        merged_events = merger.merge(results)

        return merged_events

    def generate_timeline(
        self,
        merged_events,
        audio_path,
        output_path="outputs/timeline/timeline.png",
    ):
        """
        Generate a PNG timeline visualization.
        Each detected sound appears on its own row.
        """
        
        # Get audio duration
        try:
            import soundfile as sf
            waveform, sr = sf.read(audio_path)
            audio_duration = len(waveform) / sr
        except:
            audio_duration = 0.0
        
        # Calculate total duration from events if audio duration not available
        if audio_duration == 0.0:
            max_end = 0.0
            for event, segments in merged_events.items():
                for segment in segments:
                    if segment["end_time"] > max_end:
                        max_end = segment["end_time"]
            audio_duration = max_end if max_end > 0 else 10.0

        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Get unique events and sort them
        unique_events = list(merged_events.keys())
        unique_events.sort()
        
        # Assign colors to events
        colors = plt.cm.tab20(range(len(unique_events)))
        color_map = dict(zip(unique_events, colors))
        
        # Plot each event on its own row
        y_positions = {}
        for i, event in enumerate(unique_events):
            y_positions[event] = len(unique_events) - i - 1
        
        for event, segments in merged_events.items():
            y = y_positions[event]
            color = color_map[event]
            
            for segment in segments:
                start = segment["start_time"]
                end = segment["end_time"]
                duration = end - start
                
                # Draw bar
                rect = patches.Rectangle(
                    (start, y - 0.4),
                    duration,
                    0.8,
                    linewidth=1,
                    edgecolor='black',
                    facecolor=color,
                    alpha=0.7
                )
                ax.add_patch(rect)
                
                # Add confidence text if bar is wide enough
                if duration > 1.0:
                    ax.text(
                        start + duration / 2,
                        y,
                        f"{segment['confidence']:.2f}",
                        ha='center',
                        va='center',
                        fontsize=8,
                        color='white',
                        weight='bold'
                    )
        
        # Set up axes
        ax.set_xlim(0, audio_duration)
        ax.set_ylim(-0.5, len(unique_events) - 0.5)
        
        # Set y-axis labels
        ax.set_yticks(list(y_positions.values()))
        ax.set_yticklabels(unique_events)
        
        # Set labels and title
        ax.set_xlabel('Time (seconds)', fontsize=12, weight='bold')
        ax.set_ylabel('Sound Events', fontsize=12, weight='bold')
        ax.set_title('Estimated Event Intervals', fontsize=14, weight='bold')
        
        # Add grid
        ax.grid(True, axis='x', alpha=0.3, linestyle='--')
        
        # Adjust layout
        plt.tight_layout()
        
        # Save figure
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Timeline saved to {output_path}")
        
        return output_path