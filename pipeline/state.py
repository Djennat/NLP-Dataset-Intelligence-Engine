from typing import TypedDict, List, Dict

class PipelineState(TypedDict, total=False):
    # Agent1
    raw_docs: List[Dict]
    ingestion_stats: Dict

    # Agent2
    dataset_profile: Dict
    clusters: Dict