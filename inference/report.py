import json
import csv
from pathlib import Path
from datetime import datetime
import soundfile as sf


class ForensicReport:

    def __init__(self, output_dir="outputs"):

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Create subdirectories
        (self.output_dir / "reports").mkdir(exist_ok=True)
        (self.output_dir / "json").mkdir(exist_ok=True)
        (self.output_dir / "csv").mkdir(exist_ok=True)
        (self.output_dir / "html").mkdir(exist_ok=True)

    def _get_audio_duration(self, audio_path):
        """Get audio duration in seconds."""
        try:
            waveform, sr = sf.read(audio_path)
            duration = len(waveform) / sr
            return duration
        except:
            return 0.0

    def _calculate_summary(self, merged_events):
        """Calculate summary statistics."""
        total_events = 0
        unique_events = len(merged_events)
        confidences = []

        for event, segments in merged_events.items():
            for segment in segments:
                total_events += 1
                confidences.append(segment["confidence"])

        if confidences:
            avg_confidence = sum(confidences) / len(confidences)
            max_confidence = max(confidences)
            min_confidence = min(confidences)
        else:
            avg_confidence = 0.0
            max_confidence = 0.0
            min_confidence = 0.0

        return {
            "total_events": total_events,
            "unique_events": unique_events,
            "average_confidence": avg_confidence,
            "highest_confidence": max_confidence,
            "lowest_confidence": min_confidence,
        }

    def print_report(
        self,
        merged_events,
        audio_path=None,
        threshold=0.5,
    ):

        print("\n")
        print("=" * 70)
        print("FORENSIC AUDIO ANALYSIS REPORT".center(70))
        print("=" * 70)

        # Case Information
        print("\nCASE INFORMATION")
        print("-" * 70)
        print(f"Evidence Filename     : {Path(audio_path).name if audio_path else 'N/A'}")
        print(f"Analysis Date/Time    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        if audio_path:
            duration = self._get_audio_duration(audio_path)
            print(f"Audio Duration        : {duration:.2f} seconds")
        print(f"Model Name            : BEATs + Transformer Classifier")
        print(f"Confidence Threshold  : {threshold:.3f}")

        # Detected Events
        print("\nDETECTED EVENTS")
        print("-" * 70)

        event_number = 1
        for event, segments in merged_events.items():

            for segment in segments:

                duration = segment["end_time"] - segment["start_time"]

                print(f"\nEvent Number          : {event_number}")
                print(f"Event Name            : {event}")
                print(f"Estimated Start Time  : {segment['start_time']:.2f} sec")
                print(f"Estimated End Time    : {segment['end_time']:.2f} sec")
                print(f"Duration              : {duration:.2f} sec")
                print(f"Confidence            : {segment['confidence']:.3f}")

                event_number += 1
                print("-" * 70)

        # Summary
        summary = self._calculate_summary(merged_events)
        print("\nSUMMARY")
        print("-" * 70)
        print(f"Total Events          : {summary['total_events']}")
        print(f"Unique Events         : {summary['unique_events']}")
        print(f"Average Confidence    : {summary['average_confidence']:.3f}")
        print(f"Highest Confidence    : {summary['highest_confidence']:.3f}")
        print(f"Lowest Confidence     : {summary['lowest_confidence']:.3f}")
        print("=" * 70)

    def export_json(
        self,
        merged_events,
        filename="results.json",
    ):

        data = []

        for event, segments in merged_events.items():

            for segment in segments:

                data.append(
                    {
                        "event": event,
                        "start_time": segment["start_time"],
                        "end_time": segment["end_time"],
                        "confidence": segment["confidence"],
                    }
                )

        output_path = self.output_dir / "json" / filename

        with open(
            output_path,
            "w",
        ) as f:

            json.dump(
                data,
                f,
                indent=4,
            )

        print(f"\nJSON saved to {output_path}")

    def export_csv(
        self,
        merged_events,
        filename="results.csv",
    ):

        output_path = self.output_dir / "csv" / filename

        with open(
            output_path,
            "w",
            newline="",
        ) as f:

            writer = csv.writer(f)

            writer.writerow(
                [
                    "Event",
                    "Start Time",
                    "End Time",
                    "Confidence",
                ]
            )

            for event, segments in merged_events.items():

                for segment in segments:

                    writer.writerow(
                        [
                            event,
                            segment["start_time"],
                            segment["end_time"],
                            segment["confidence"],
                        ]
                    )

        print(f"CSV saved to {output_path}")

    def export_txt(
        self,
        merged_events,
        audio_path=None,
        threshold=0.5,
        filename="report.txt",
    ):

        output_path = self.output_dir / "reports" / filename

        with open(output_path, "w") as f:

            f.write("=" * 70 + "\n")
            f.write("FORENSIC AUDIO ANALYSIS REPORT".center(70) + "\n")
            f.write("=" * 70 + "\n")

            # Case Information
            f.write("\nCASE INFORMATION\n")
            f.write("-" * 70 + "\n")
            f.write(f"Evidence Filename     : {Path(audio_path).name if audio_path else 'N/A'}\n")
            f.write(f"Analysis Date/Time    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            if audio_path:
                duration = self._get_audio_duration(audio_path)
                f.write(f"Audio Duration        : {duration:.2f} seconds\n")
            f.write(f"Model Name            : BEATs + Transformer Classifier\n")
            f.write(f"Confidence Threshold  : {threshold:.3f}\n")

            # Detected Events
            f.write("\nDETECTED EVENTS\n")
            f.write("-" * 70 + "\n")

            event_number = 1
            for event, segments in merged_events.items():

                for segment in segments:

                    duration = segment["end_time"] - segment["start_time"]

                    f.write(f"\nEvent Number          : {event_number}\n")
                    f.write(f"Event Name            : {event}\n")
                    f.write(f"Estimated Start Time  : {segment['start_time']:.2f} sec\n")
                    f.write(f"Estimated End Time    : {segment['end_time']:.2f} sec\n")
                    f.write(f"Duration              : {duration:.2f} sec\n")
                    f.write(f"Confidence            : {segment['confidence']:.3f}\n")

                    event_number += 1
                    f.write("-" * 70 + "\n")

            # Summary
            summary = self._calculate_summary(merged_events)
            f.write("\nSUMMARY\n")
            f.write("-" * 70 + "\n")
            f.write(f"Total Events          : {summary['total_events']}\n")
            f.write(f"Unique Events         : {summary['unique_events']}\n")
            f.write(f"Average Confidence    : {summary['average_confidence']:.3f}\n")
            f.write(f"Highest Confidence    : {summary['highest_confidence']:.3f}\n")
            f.write(f"Lowest Confidence     : {summary['lowest_confidence']:.3f}\n")
            f.write("=" * 70 + "\n")

        print(f"TXT report saved to {output_path}")

    def export_html(
        self,
        merged_events,
        audio_path=None,
        threshold=0.5,
        filename="report.html",
    ):

        output_path = self.output_dir / "html" / filename

        html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>Forensic Audio Analysis Report</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 900px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        h1 {
            text-align: center;
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }
        h2 {
            color: #34495e;
            border-left: 4px solid #3498db;
            padding-left: 10px;
            margin-top: 30px;
        }
        .info-table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }
        .info-table th, .info-table td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        .info-table th {
            background-color: #3498db;
            color: white;
        }
        .event-card {
            background-color: #ecf0f1;
            padding: 15px;
            margin: 10px 0;
            border-radius: 5px;
            border-left: 4px solid #e74c3c;
        }
        .summary-box {
            background-color: #d5f4e6;
            padding: 20px;
            border-radius: 5px;
            margin-top: 20px;
        }
        .summary-item {
            display: inline-block;
            margin: 10px 20px;
            font-size: 18px;
        }
        .label {
            font-weight: bold;
            color: #2c3e50;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>FORENSIC AUDIO ANALYSIS REPORT</h1>
        
        <h2>CASE INFORMATION</h2>
        <table class="info-table">
            <tr>
                <th>Field</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Evidence Filename</td>
                <td>{filename}</td>
            </tr>
            <tr>
                <td>Analysis Date/Time</td>
                <td>{datetime}</td>
            </tr>
            <tr>
                <td>Audio Duration</td>
                <td>{duration} seconds</td>
            </tr>
            <tr>
                <td>Model Name</td>
                <td>BEATs + Transformer Classifier</td>
            </tr>
            <tr>
                <td>Confidence Threshold</td>
                <td>{threshold:.3f}</td>
            </tr>
        </table>

        <h2>DETECTED EVENTS</h2>
        {events}

        <div class="summary-box">
            <h2>SUMMARY</h2>
            <div class="summary-item">
                <span class="label">Total Events:</span> {total_events}
            </div>
            <div class="summary-item">
                <span class="label">Unique Events:</span> {unique_events}
            </div>
            <div class="summary-item">
                <span class="label">Average Confidence:</span> {avg_conf:.3f}
            </div>
            <div class="summary-item">
                <span class="label">Highest Confidence:</span> {max_conf:.3f}
            </div>
            <div class="summary-item">
                <span class="label">Lowest Confidence:</span> {min_conf:.3f}
            </div>
        </div>
    </div>
</body>
</html>
"""

        # Build events HTML
        events_html = ""
        event_number = 1
        for event, segments in merged_events.items():
            for segment in segments:
                duration = segment["end_time"] - segment["start_time"]
                events_html += f"""
                <div class="event-card">
                    <p><span class="label">Event Number:</span> {event_number}</p>
                    <p><span class="label">Event Name:</span> {event}</p>
                    <p><span class="label">Estimated Start Time:</span> {segment['start_time']:.2f} sec</p>
                    <p><span class="label">Estimated End Time:</span> {segment['end_time']:.2f} sec</p>
                    <p><span class="label">Duration:</span> {duration:.2f} sec</p>
                    <p><span class="label">Confidence:</span> {segment['confidence']:.3f}</p>
                </div>
                """
                event_number += 1

        # Get summary
        summary = self._calculate_summary(merged_events)
        duration = self._get_audio_duration(audio_path) if audio_path else 0.0

        # Fill template
        html_content = html_content.format(
            filename=Path(audio_path).name if audio_path else "N/A",
            datetime=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            duration=f"{duration:.2f}",
            threshold=threshold,
            events=events_html,
            total_events=summary['total_events'],
            unique_events=summary['unique_events'],
            avg_conf=summary['average_confidence'],
            max_conf=summary['highest_confidence'],
            min_conf=summary['lowest_confidence'],
        )

        with open(output_path, "w") as f:
            f.write(html_content)

        print(f"HTML report saved to {output_path}")