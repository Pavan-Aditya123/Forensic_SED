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
from inference.report import ForensicReport

engine = ForensicInference()

merger = EventMerger()

report = ForensicReport()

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

report.print_report(
    merged
)

report.export_json(
    merged
)

report.export_csv(
    merged
)