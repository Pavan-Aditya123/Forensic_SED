#!/usr/bin/env python3
"""
Forensic Sound Event Detection - Gradio GUI

Web interface for audio analysis using BEATs + Transformer model.
"""

import sys
import os
from pathlib import Path
import tempfile

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.append(PROJECT_ROOT)

import gradio as gr
from inference.timeline import TimelineGenerator
from inference.report import ForensicReport


class ForensicGUI:
    """
    Gradio GUI for forensic sound event detection.
    """
    
    def __init__(self):
        self.timeline_gen = TimelineGenerator()
        self.report_gen = ForensicReport(output_dir="outputs")
        self.temp_dir = tempfile.mkdtemp()
    
    def analyze_audio(
        self,
        audio_file,
        threshold,
        hierarchy_filter,
    ):
        """
        Analyze uploaded audio file.
        """
        if audio_file is None:
            return None, None, None, "Please upload an audio file."
        
        try:
            # Analyze audio
            merged_events = self.timeline_gen.analyze(
                audio_file,
                threshold=threshold,
                hierarchy_filter=hierarchy_filter,
            )
            
            # Generate timeline
            timeline_path = os.path.join(
                self.temp_dir,
                "timeline.png"
            )
            self.timeline_gen.generate_timeline(
                merged_events,
                audio_file,
                output_path=timeline_path,
            )
            
            # Generate report text
            report_text = self._generate_report_text(
                merged_events,
                audio_file,
                threshold,
            )
            
            # Generate events table
            events_table = self._generate_events_table(merged_events)
            
            return timeline_path, events_table, report_text, "Analysis complete!"
            
        except Exception as e:
            return None, None, None, f"Error: {str(e)}"
    
    def _generate_report_text(
        self,
        merged_events,
        audio_path,
        threshold,
    ):
        """
        Generate formatted report text for display.
        """
        from datetime import datetime
        
        lines = []
        lines.append("=" * 70)
        lines.append("FORENSIC AUDIO ANALYSIS REPORT".center(70))
        lines.append("=" * 70)
        lines.append("")
        lines.append("CASE INFORMATION")
        lines.append("-" * 70)
        lines.append(f"Evidence Filename     : {Path(audio_path).name}")
        lines.append(f"Analysis Date/Time    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Model Name            : BEATs + Transformer Classifier")
        lines.append(f"Confidence Threshold  : {threshold:.3f}")
        lines.append("")
        lines.append("DETECTED EVENTS")
        lines.append("-" * 70)
        
        event_number = 1
        for event, segments in merged_events.items():
            for segment in segments:
                duration = segment["end_time"] - segment["start_time"]
                lines.append(f"\nEvent Number          : {event_number}")
                lines.append(f"Event Name            : {event}")
                lines.append(f"Estimated Start Time  : {segment['start_time']:.2f} sec")
                lines.append(f"Estimated End Time    : {segment['end_time']:.2f} sec")
                lines.append(f"Duration              : {duration:.2f} sec")
                lines.append(f"Confidence            : {segment['confidence']:.3f}")
                event_number += 1
                lines.append("-" * 70)
        
        # Summary
        total_events = sum(len(segments) for segments in merged_events.values())
        unique_events = len(merged_events)
        confidences = [
            seg["confidence"]
            for segments in merged_events.values()
            for seg in segments
        ]
        
        if confidences:
            avg_conf = sum(confidences) / len(confidences)
            max_conf = max(confidences)
            min_conf = min(confidences)
        else:
            avg_conf = max_conf = min_conf = 0.0
        
        lines.append("\nSUMMARY")
        lines.append("-" * 70)
        lines.append(f"Total Events          : {total_events}")
        lines.append(f"Unique Events         : {unique_events}")
        lines.append(f"Average Confidence    : {avg_conf:.3f}")
        lines.append(f"Highest Confidence    : {max_conf:.3f}")
        lines.append(f"Lowest Confidence     : {min_conf:.3f}")
        lines.append("=" * 70)
        
        return "\n".join(lines)
    
    def _generate_events_table(self, merged_events):
        """
        Generate events table data for Gradio Dataframe.
        """
        data = []
        for event, segments in merged_events.items():
            for segment in segments:
                duration = segment["end_time"] - segment["start_time"]
                data.append([
                    event,
                    f"{segment['start_time']:.2f}",
                    f"{segment['end_time']:.2f}",
                    f"{duration:.2f}",
                    f"{segment['confidence']:.3f}",
                ])
        
        if not data:
            return None
        
        return data
    
    def export_txt(self, merged_events, audio_file, threshold):
        """
        Export report to TXT file.
        """
        if merged_events is None:
            return None
        
        output_path = os.path.join(
            self.temp_dir,
            f"{Path(audio_file).stem}_report.txt"
        )
        
        self.report_gen.export_txt(
            merged_events,
            audio_path=audio_file,
            threshold=threshold,
            filename=output_path,
        )
        
        return output_path
    
    def export_json(self, merged_events, audio_file):
        """
        Export results to JSON file.
        """
        if merged_events is None:
            return None
        
        output_path = os.path.join(
            self.temp_dir,
            f"{Path(audio_file).stem}_results.json"
        )
        
        self.report_gen.export_json(
            merged_events,
            filename=output_path,
        )
        
        return output_path
    
    def export_csv(self, merged_events, audio_file):
        """
        Export results to CSV file.
        """
        if merged_events is None:
            return None
        
        output_path = os.path.join(
            self.temp_dir,
            f"{Path(audio_file).stem}_results.csv"
        )
        
        self.report_gen.export_csv(
            merged_events,
            filename=output_path,
        )
        
        return output_path
    
    def create_interface(self):
        """
        Create Gradio interface.
        """
        with gr.Blocks(
            title="Forensic Sound Event Detection",
            theme=gr.themes.Soft(),
        ) as interface:
            
            gr.Markdown(
                """
                # 🔍 Forensic Sound Event Detection
                
                Analyze audio files for sound events using BEATs + Transformer model.
                
                **Note:** Timestamps are estimated event intervals based on window-level predictions.
                """
            )
            
            with gr.Row():
                with gr.Column(scale=1):
                    audio_input = gr.Audio(
                        label="Upload Audio File",
                        type="filepath",
                    )
                    
                    threshold_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.5,
                        step=0.05,
                        label="Confidence Threshold",
                    )
                    
                    hierarchy_checkbox = gr.Checkbox(
                        label="Enable Hierarchy Filtering",
                        value=False,
                        info="Keep only most specific labels (e.g., Electric_guitar instead of Guitar)",
                    )
                    
                    analyze_btn = gr.Button(
                        "🔬 Analyze Audio",
                        variant="primary",
                        size="lg",
                    )
                
                with gr.Column(scale=2):
                    status_output = gr.Textbox(
                        label="Status",
                        interactive=False,
                    )
                    
                    timeline_output = gr.Image(
                        label="Timeline Visualization",
                    )
            
            with gr.Row():
                events_table = gr.Dataframe(
                    label="Detected Events",
                    headers=[
                        "Event",
                        "Start Time (s)",
                        "End Time (s)",
                        "Duration (s)",
                        "Confidence",
                    ],
                    interactive=False,
                )
                
                report_text = gr.Textbox(
                    label="Full Report",
                    lines=20,
                    interactive=False,
                )
            
            with gr.Row():
                download_txt = gr.DownloadButton(
                    label="📄 Download TXT Report",
                    variant="secondary",
                )
                download_json = gr.DownloadButton(
                    label="📊 Download JSON",
                    variant="secondary",
                )
                download_csv = gr.DownloadButton(
                    label="📈 Download CSV",
                    variant="secondary",
                )
                download_timeline = gr.DownloadButton(
                    label="🖼️ Download Timeline PNG",
                    variant="secondary",
                )
            
            # State to store merged events
            merged_events_state = gr.State(None)
            
            # Analyze button click
            analyze_btn.click(
                fn=self.analyze_audio,
                inputs=[
                    audio_input,
                    threshold_slider,
                    hierarchy_checkbox,
                ],
                outputs=[
                    timeline_output,
                    events_table,
                    report_text,
                    status_output,
                ],
            ).then(
                fn=lambda x: x,
                inputs=[events_table],
                outputs=[merged_events_state],
            )
            
            # Download buttons
            download_txt.click(
                fn=self.export_txt,
                inputs=[
                    merged_events_state,
                    audio_input,
                    threshold_slider,
                ],
                outputs=[download_txt],
            )
            
            download_json.click(
                fn=self.export_json,
                inputs=[
                    merged_events_state,
                    audio_input,
                ],
                outputs=[download_json],
            )
            
            download_csv.click(
                fn=self.export_csv,
                inputs=[
                    merged_events_state,
                    audio_input,
                ],
                outputs=[download_csv],
            )
            
            download_timeline.click(
                fn=lambda x: x,
                inputs=[timeline_output],
                outputs=[download_timeline],
            )
        
        return interface


def main():
    """
    Launch Gradio interface.
    """
    gui = ForensicGUI()
    interface = gui.create_interface()
    
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )


if __name__ == "__main__":
    main()
