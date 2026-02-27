from langgraph.graph import StateGraph
from pipeline.state import PipelineState

from agents.ingestion_agent1 import run_ingestion
from agents.profiler_agent2 import run_agent2


def build_graph():

    graph = StateGraph(PipelineState)

    graph.add_node("agent1", run_ingestion)
    graph.add_node("agent2", run_agent2)

    graph.set_entry_point("agent1")
    graph.add_edge("agent1", "agent2")

    return graph.compile()