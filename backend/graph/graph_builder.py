from langgraph.graph import StateGraph
from langgraph.graph import END

from backend.graph.state import GraphState

from backend.graph.nodes import (
    retrieve_node,
    context_node,
    generate_node,
)


# CREATE GRAPH
workflow = StateGraph(GraphState)


# ADD NODES
workflow.add_node(
    "retrieve",
    retrieve_node
)

workflow.add_node(
    "build_context",
    context_node
)

workflow.add_node(
    "generate",
    generate_node
)


# DEFINE FLOW
workflow.set_entry_point("retrieve")

workflow.add_edge(
    "retrieve",
    "build_context"
)

workflow.add_edge(
    "build_context",
    "generate"
)

workflow.add_edge(
    "generate",
    END
)


# COMPILE GRAPH
rag_graph = workflow.compile()