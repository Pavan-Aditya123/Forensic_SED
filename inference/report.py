import json
import csv
from pathlib import Path


class ForensicReport:

    def __init__(self, output_dir="outputs"):

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def print_report(
        self,
        merged_events,
    ):

        print("\n")
        print("=" * 60)
        print("FORENSIC AUDIO ANALYSIS REPORT")
        print("=" * 60)

        total_events = 0

        for event, segments in merged_events.items():

            print(f"\n{event}")

            for segment in segments:

                total_events += 1

                print(
                    f"  Start      : {segment['start_time']:.2f} sec"
                )

                print(
                    f"  End        : {segment['end_time']:.2f} sec"
                )

                print(
                    f"  Confidence : {segment['confidence']:.3f}"
                )

                print("-" * 40)

        print(f"\nTotal Events : {total_events}")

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

        output_path = self.output_dir / filename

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

        output_path = self.output_dir / filename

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