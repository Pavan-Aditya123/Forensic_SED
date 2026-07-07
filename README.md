# Forensic Sound Event Detection (Forensic_SED)

A deep learning-based system for forensic audio analysis using BEATs audio feature extractor and Transformer classifier for sound event detection.

## 📋 Project Overview

Forensic_SED is a production-ready sound event detection system designed for forensic audio analysis. It leverages state-of-the-art BEATs (Audio Spectrogram Transformer) for feature extraction and a temporal Transformer classifier for event detection. The system is trained on the FSD50K dataset and can identify 200 different sound classes.

**Key Features:**
- Window-level sliding window inference for long audio recordings
- Professional forensic reporting (TXT, HTML, JSON, CSV)
- Timeline visualization with estimated event intervals
- Hierarchy-aware label filtering
- Batch processing support
- Both CLI and Gradio web interface
- Modular, production-quality codebase

**Important Note:** Current timestamps are window-level estimated intervals because the model is trained on weak labels (FSD50K). These are not frame-accurate timestamps.

## 🏗️ Architecture

### Core Pipeline

```
Audio Input → AudioLoader → Sliding Window → BEATs Feature Extractor → 
Transformer Classifier → Label Decoder → Event Merger → Report Generation
```

### Components

**Audio Processing:**
- `AudioLoader`: Loads and preprocesses audio (resampling, normalization, mono conversion)
- `WindowGenerator`: Creates sliding windows for long audio analysis

**Feature Extraction:**
- `BEATs`: Pre-trained audio spectrogram transformer for feature extraction
- `BEATsExtractor`: Wraps BEATs model for integration

**Classification:**
- `TemporalClassifier`: Transformer-based classifier for sound event detection
- `ForensicSEDModel`: Complete model combining BEATs and classifier

**Training:**
- `Dataset`: FSD50K dataset loader with data augmentation
- `LabelEncoder`: Encodes sound class labels
- `Trainer`: Training loop with validation
- `Validator`: Model evaluation and metrics calculation

**Inference:**
- `Predictor`: Loads trained model for inference
- `TimelineGenerator`: Sliding window inference on complete audio
- `LabelDecoder`: Converts model outputs to class names
- `EventMerger`: Merges consecutive windows with same events
- `HierarchyFilter`: Filters labels based on FSD50K hierarchy

**Reporting:**
- `ForensicReport`: Generates professional forensic reports
- Exports to TXT, HTML, JSON, CSV formats
- Timeline visualization with matplotlib

## 📁 Folder Structure

```
Forensic_SED/
├── forensic.py              # Main CLI entry point
├── gui.py                   # Gradio web interface
├── README.md                # This file
├── requirments.txt          # Python dependencies
│
├── beats/                   # BEATs model implementation
│   ├── BEATs.py
│   ├── backbone.py
│   ├── modules.py
│   ├── quantizer.py
│   └── Tokenizers.py
│
├── models/                  # Model architectures
│   ├── beats_extractor.py   # BEATs feature extractor wrapper
│   ├── forensic_sed_model.py # Complete SED model
│   └── temporal_classifier.py # Transformer classifier
│
├── training/                # Training pipeline
│   ├── config.py            # Configuration parameters
│   ├── dataset.py           # Dataset loader
│   ├── label_encoder.py     # Label encoding
│   ├── collate.py           # Batch collation
│   ├── losses.py            # Loss functions
│   ├── metrics.py           # Evaluation metrics
│   ├── optimizer.py         # Optimizer configuration
│   ├── run_training.py      # Training script
│   ├── train.py             # Training loop
│   └── validate.py          # Validation loop
│
├── inference/               # Inference pipeline
│   ├── predictor.py         # Model predictor
│   ├── timeline.py          # Sliding window inference
│   ├── postprocess.py       # Event merging
│   ├── report.py            # Report generation
│   └── inference.py         # High-level interface
│
├── utils/                   # Utilities
│   ├── audio_loader.py      # Audio loading
│   ├── label_decoder.py     # Label decoding
│   ├── load_beats.py         # BEATs loading
│   ├── window_generator.py  # Window generation
│   └── hierarchy_filter.py # Hierarchy filtering
│
├── outputs/                 # Generated outputs
│   ├── reports/             # TXT reports
│   ├── json/                # JSON exports
│   ├── csv/                 # CSV exports
│   ├── html/                # HTML reports
│   └── timeline/            # Timeline PNG images
│
├── checkpoints/             # Model checkpoints
│   ├── best_model.pth       # Best validation model
│   └── last_model.pth       # Last epoch model
│
├── Datasets/                # Dataset storage
│   └── FSD50K/              # FSD50K dataset
│
└── pretrained/              # Pre-trained BEATs weights
```

## 🚀 Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for training)
- 8GB+ RAM

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/Forensic_SED.git
cd Forensic_SED
```

2. Install dependencies:
```bash
pip install -r requirments.txt
```

3. Download FSD50K dataset:
```bash
# Follow FSD50K dataset download instructions
# Place in Datasets/FSD50K/
```

4. Download pre-trained BEATs:
```bash
# Download BEATs checkpoint
# Place in pretrained/
```

## 🎓 Training

### Prepare Dataset

Ensure FSD50K dataset is properly structured:
```
Datasets/FSD50K/
├── FSD50K.dev_audio/
├── FSD50K.eval_audio/
└── FSD50K.ground_truth/
    ├── dev.csv
    ├── eval.csv
    └── vocabulary.csv
```

### Run Training

```bash
python training/run_training.py
```

Training configuration can be modified in `training/config.py`:
- `NUM_CLASSES`: Number of sound classes (200)
- `BATCH_SIZE`: Training batch size
- `EPOCHS`: Number of training epochs
- `LEARNING_RATE`: Optimizer learning rate
- `DEVICE`: CUDA or CPU

### Checkpoints

Best model is saved to `checkpoints/best_model.pth` based on validation performance.

## 🔬 Inference

### CLI Usage

**Single File Analysis:**
```bash
# Basic analysis
python forensic.py audio.wav

# With all outputs
python forensic.py audio.wav --all

# Custom threshold
python forensic.py audio.wav --threshold 0.7 --json --csv

# With hierarchy filtering
python forensic.py audio.wav --hierarchy-filter --timeline
```

**Batch Processing:**
```bash
# Process all WAV files in a folder
python forensic.py Evidence/ --json --csv --txt

# With all outputs
python forensic.py Evidence/ --all
```

**CLI Arguments:**
- `--threshold`: Confidence threshold (default: 0.5)
- `--output`: Output directory (default: outputs)
- `--json`: Export to JSON
- `--csv`: Export to CSV
- `--txt`: Export to TXT report
- `--html`: Export to HTML report
- `--timeline`: Generate timeline PNG
- `--all`: Generate all outputs
- `--hierarchy-filter`: Enable hierarchy-aware filtering

### Web Interface (Gradio)

Launch the web interface:
```bash
python gui.py
```

The interface will be available at `http://localhost:7860`

**Features:**
- Upload audio files
- Adjust confidence threshold
- Enable hierarchy filtering
- View detected events in table
- View timeline visualization
- Download reports (TXT, JSON, CSV, PNG)

## 📊 Example Outputs

### Console Report
```
======================================================================
FORENSIC AUDIO ANALYSIS REPORT
======================================================================

CASE INFORMATION
----------------------------------------------------------------------
Evidence Filename     : evidence.wav
Analysis Date/Time    : 2026-07-07 18:48:00
Audio Duration        : 30.50 seconds
Model Name            : BEATs + Transformer Classifier
Confidence Threshold  : 0.500

DETECTED EVENTS
----------------------------------------------------------------------

Event Number          : 1
Event Name            : Speech
Estimated Start Time  : 2.50 sec
Estimated End Time    : 8.30 sec
Duration              : 5.80 sec
Confidence            : 0.892
----------------------------------------------------------------------
...
```

### Timeline Visualization

Timeline PNG shows each detected sound event on its own row with:
- Event name on Y-axis
- Time on X-axis
- Colored bars indicating event intervals
- Confidence values displayed on bars

### JSON Export
```json
[
    {
        "event": "Speech",
        "start_time": 2.5,
        "end_time": 8.3,
        "confidence": 0.892
    },
    ...
]
```

### CSV Export
```csv
Event,Start Time,End Time,Confidence
Speech,2.5,8.3,0.892
Door_slam,10.2,11.5,0.756
...
```

## 🔧 Hierarchy Filtering

FSD50K uses underscore-separated label hierarchy:
- `Music`
- `Musical_instrument`
- `Plucked_string_instrument`
- `Guitar`
- `Electric_guitar`

By default, all detected labels are shown. With `--hierarchy-filter`, only the most specific labels are kept (e.g., `Electric_guitar` instead of `Guitar`).

## 📸 Screenshots

*(Screenshots would be added here showing the GUI and example outputs)*

## 🔮 Future Work

- [ ] Frame-level timestamp refinement
- [ ] Real-time streaming analysis
- [ ] Multi-language support
- [ ] Additional audio formats (MP3, FLAC)
- [ ] Confidence calibration
- [ ] Ensemble models
- [ ] Custom model training interface
- [ ] Audio enhancement preprocessing
- [ ] Speaker diarization integration
- [ ] Mobile deployment support

## 📝 License

This project is for educational and research purposes.

## 🙏 Acknowledgments

- BEATs model by Chen et al.
- FSD50K dataset by Fonseca et al.
- PyTorch and HuggingFace communities

## 📧 Contact

For questions or issues, please open a GitHub issue.

---

**Note:** This system is designed for forensic audio analysis assistance. Results should be verified by human experts for critical applications.