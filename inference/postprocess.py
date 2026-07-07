import sys
import os

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
    )
)

sys.path.append(PROJECT_ROOT)

from utils.hierarchy_filter import HierarchyFilter


class EventMerger:
    """
    Merges consecutive windows containing
    the same detected event.
    """

    def __init__(self, hierarchy_filter=False):

        self.hierarchy_filter = hierarchy_filter
        self.hierarchy = HierarchyFilter() if hierarchy_filter else None

    def merge(self, window_predictions):

        merged_events = {}

        for window in window_predictions:

            start = window["start_time"]
            end = window["end_time"]

            for prediction in window["predictions"]:

                event = prediction["class"]
                confidence = prediction["confidence"]

                if event not in merged_events:

                    merged_events[event] = [
                        {
                            "start_time": start,
                            "end_time": end,
                            "confidence": confidence,
                        }
                    ]

                    continue

                last = merged_events[event][-1]

                # Merge overlapping or adjacent windows
                if start <= last["end_time"]:

                    last["end_time"] = max(
                        last["end_time"],
                        end,
                    )

                    last["confidence"] = max(
                        last["confidence"],
                        confidence,
                    )

                else:

                    merged_events[event].append(
                        {
                            "start_time": start,
                            "end_time": end,
                            "confidence": confidence,
                        }
                    )

        # Apply hierarchy filtering if enabled
        if self.hierarchy_filter and self.hierarchy:
            merged_events = self.hierarchy.filter(
                merged_events,
                show_hierarchy=False,
            )

        return merged_events