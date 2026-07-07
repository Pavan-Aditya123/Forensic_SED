from typing import Dict, List, Optional


class HierarchyFilter:
    """
    Filters sound event labels based on FSD50K hierarchy.
    
    FSD50K uses underscore-separated hierarchy:
    - Music
    - Musical_instrument
    - Plucked_string_instrument
    - Guitar
    - Electric_guitar
    
    The most specific label has the most underscores.
    """

    def __init__(self):
        self.hierarchy_map = {}

    def _get_hierarchy_level(self, label: str) -> int:
        """
        Get hierarchy level based on underscore count.
        More underscores = more specific.
        """
        return label.count("_")

    def _get_parent_labels(self, label: str) -> List[str]:
        """
        Get all parent labels in the hierarchy chain.
        """
        parts = label.split("_")
        parents = []
        
        for i in range(len(parts) - 1):
            parent = "_".join(parts[:i+1])
            parents.append(parent)
        
        return parents

    def filter(
        self,
        merged_events: Dict[str, List[Dict]],
        show_hierarchy: bool = False,
    ) -> Dict[str, List[Dict]]:
        """
        Filter events to keep only the most specific labels.
        
        Args:
            merged_events: Dictionary of event names to segments
            show_hierarchy: If True, return hierarchy chain. 
                          If False, return only most specific.
        
        Returns:
            Filtered events dictionary.
        """
        # Group events by hierarchy chains
        chains = {}
        
        for event, segments in merged_events.items():
            level = self._get_hierarchy_level(event)
            parents = self._get_parent_labels(event)
            
            # Create chain key (all labels in hierarchy)
            chain_key = tuple(parents + [event])
            
            if chain_key not in chains:
                chains[chain_key] = []
            
            chains[chain_key].append({
                "event": event,
                "level": level,
                "segments": segments,
            })

        # Filter to keep only most specific from each chain
        filtered_events = {}
        
        for chain, event_list in chains.items():
            # Sort by level (descending) - most specific first
            event_list.sort(key=lambda x: x["level"], reverse=True)
            
            if show_hierarchy:
                # Return all events in hierarchy
                for item in event_list:
                    filtered_events[item["event"]] = item["segments"]
            else:
                # Return only most specific (first after sorting)
                most_specific = event_list[0]
                filtered_events[most_specific["event"]] = most_specific["segments"]

        return filtered_events

    def format_with_hierarchy(
        self,
        merged_events: Dict[str, List[Dict]],
    ) -> str:
        """
        Format events showing hierarchy relationships.
        
        Example:
        Electric_guitar
        └── Guitar
        └── Plucked_string_instrument
        └── Musical_instrument
        """
        filtered = self.filter(merged_events, show_hierarchy=False)
        
        output = []
        
        for event, segments in filtered.items():
            parents = self._get_parent_labels(event)
            
            # Add main event
            output.append(event)
            
            # Add parents with tree symbols
            for i, parent in enumerate(reversed(parents)):
                if i == 0:
                    output.append(f"└── {parent}")
                else:
                    output.append(f"    └── {parent}")
        
        return "\n".join(output)
