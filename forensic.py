#!/usr/bin/env python3
"""
Forensic Sound Event Detection - CLI Entry Point

Analyzes audio files for sound events using BEATs + Transformer model.
Supports single file analysis and batch processing.
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.append(PROJECT_ROOT)

from inference.timeline import TimelineGenerator
from inference.report import ForensicReport


def analyze_single_file(
    audio_path,
    threshold=0.5,
    output_dir="outputs",
    export_json=False,
    export_csv=False,
    export_txt=False,
    export_html=False,
    generate_timeline=False,
    hierarchy_filter=False,
):
    """
    Analyze a single audio file.
    """
    print(f"\nAnalyzing: {audio_path}")
    print("=" * 70)
    
    # Initialize components
    timeline_gen = TimelineGenerator()
    report_gen = ForensicReport(output_dir=output_dir)
    
    # Analyze audio
    merged_events = timeline_gen.analyze(
        audio_path,
        threshold=threshold,
        hierarchy_filter=hierarchy_filter,
    )
    
    # Generate base filename for outputs
    base_name = Path(audio_path).stem
    
    # Print console report
    report_gen.print_report(
        merged_events,
        audio_path=audio_path,
        threshold=threshold,
    )
    
    # Export JSON
    if export_json:
        report_gen.export_json(
            merged_events,
            filename=f"{base_name}.json",
        )
    
    # Export CSV
    if export_csv:
        report_gen.export_csv(
            merged_events,
            filename=f"{base_name}.csv",
        )
    
    # Export TXT
    if export_txt:
        report_gen.export_txt(
            merged_events,
            audio_path=audio_path,
            threshold=threshold,
            filename=f"{base_name}.txt",
        )
    
    # Export HTML
    if export_html:
        report_gen.export_html(
            merged_events,
            audio_path=audio_path,
            threshold=threshold,
            filename=f"{base_name}.html",
        )
    
    # Generate timeline
    if generate_timeline:
        timeline_path = os.path.join(
            output_dir,
            "timeline",
            f"{base_name}.png"
        )
        timeline_gen.generate_timeline(
            merged_events,
            audio_path,
            output_path=timeline_path,
        )
    
    print(f"\nAnalysis complete for: {audio_path}")
    print("=" * 70)
    
    return merged_events


def analyze_folder(
    folder_path,
    threshold=0.5,
    output_dir="outputs",
    export_json=False,
    export_csv=False,
    export_txt=False,
    export_html=False,
    generate_timeline=False,
    hierarchy_filter=False,
):
    """
    Analyze all WAV files in a folder.
    """
    folder = Path(folder_path)
    
    if not folder.exists():
        print(f"Error: Folder not found: {folder_path}")
        sys.exit(1)
    
    # Find all WAV files
    wav_files = list(folder.glob("*.wav"))
    
    if not wav_files:
        print(f"No WAV files found in: {folder_path}")
        sys.exit(1)
    
    print(f"\nFound {len(wav_files)} WAV file(s) to process")
    print("=" * 70)
    
    results = {}
    
    for i, wav_file in enumerate(wav_files, 1):
        print(f"\n[{i}/{len(wav_files)}] Processing: {wav_file.name}")
        print("-" * 70)
        
        try:
            merged_events = analyze_single_file(
                str(wav_file),
                threshold=threshold,
                output_dir=output_dir,
                export_json=export_json,
                export_csv=export_csv,
                export_txt=export_txt,
                export_html=export_html,
                generate_timeline=generate_timeline,
                hierarchy_filter=hierarchy_filter,
            )
            results[str(wav_file)] = merged_events
        except Exception as e:
            print(f"Error processing {wav_file.name}: {e}")
            continue
    
    print(f"\n{'=' * 70}")
    print(f"Batch processing complete: {len(results)}/{len(wav_files)} files processed")
    print(f"{'=' * 70}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Forensic Sound Event Detection using BEATs + Transformer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze single file with all outputs
  python forensic.py audio.wav --json --csv --txt --html --timeline
  
  # Analyze with custom threshold
  python forensic.py audio.wav --threshold 0.7
  
  # Batch process folder
  python forensic.py Evidence/ --json --csv
  
  # With hierarchy filtering
  python forensic.py audio.wav --hierarchy-filter
        """
    )
    
    parser.add_argument(
        "input_path",
        help="Audio file (WAV) or folder containing WAV files",
    )
    
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for detection (default: 0.5)",
    )
    
    parser.add_argument(
        "--output",
        default="outputs",
        help="Output directory (default: outputs)",
    )
    
    parser.add_argument(
        "--json",
        action="store_true",
        help="Export results to JSON",
    )
    
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Export results to CSV",
    )
    
    parser.add_argument(
        "--txt",
        action="store_true",
        help="Export report to TXT",
    )
    
    parser.add_argument(
        "--html",
        action="store_true",
        help="Export report to HTML",
    )
    
    parser.add_argument(
        "--timeline",
        action="store_true",
        help="Generate timeline visualization (PNG)",
    )
    
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate all outputs (JSON, CSV, TXT, HTML, Timeline)",
    )
    
    parser.add_argument(
        "--hierarchy-filter",
        action="store_true",
        help="Enable hierarchy-aware filtering (keep most specific labels only)",
    )
    
    args = parser.parse_args()
    
    # If --all is set, enable all export options
    if args.all:
        args.json = True
        args.csv = True
        args.txt = True
        args.html = True
        args.timeline = True
    
    # Check if input is file or folder
    input_path = Path(args.input_path)
    
    if not input_path.exists():
        print(f"Error: Path not found: {args.input_path}")
        sys.exit(1)
    
    print("\n" + "=" * 70)
    print("FORENSIC SOUND EVENT DETECTION".center(70))
    print("=" * 70)
    
    if input_path.is_file():
        # Single file analysis
        if input_path.suffix.lower() != ".wav":
            print(f"Warning: Input file is not a WAV file: {input_path}")
        
        analyze_single_file(
            str(input_path),
            threshold=args.threshold,
            output_dir=args.output,
            export_json=args.json,
            export_csv=args.csv,
            export_txt=args.txt,
            export_html=args.html,
            generate_timeline=args.timeline,
            hierarchy_filter=args.hierarchy_filter,
        )
    
    elif input_path.is_dir():
        # Batch processing
        analyze_folder(
            str(input_path),
            threshold=args.threshold,
            output_dir=args.output,
            export_json=args.json,
            export_csv=args.csv,
            export_txt=args.txt,
            export_html=args.html,
            generate_timeline=args.timeline,
            hierarchy_filter=args.hierarchy_filter,
        )
    
    else:
        print(f"Error: Invalid input path: {args.input_path}")
        sys.exit(1)


if __name__ == "__main__":
    main()
