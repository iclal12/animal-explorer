
from langgraph.graph import StateGraph, START, END

from src.agent.state import AnimalExplorerState

from src.agent.nodes import (
    image_classification_node,
    confidence_check_node,
    knowledge_retrieval_node,
    evidence_check_node,
    report_generation_node
)


# =====================================
# CONDITIONAL ROUTING FUNCTIONS
# =====================================

def route_confidence(state: AnimalExplorerState) -> str:

    if state["confidence_status"] == "high":
        return "high"

    return "low"


def route_evidence(state: AnimalExplorerState) -> str:

    if state["evidence_status"] == "sufficient":
        return "sufficient"

    return "insufficient"


# =====================================
# BUILD LANGGRAPH WORKFLOW
# =====================================

workflow = StateGraph(AnimalExplorerState)


# Add nodes
workflow.add_node("image_classification", image_classification_node)
workflow.add_node("confidence_check", confidence_check_node)
workflow.add_node("knowledge_retrieval", knowledge_retrieval_node)
workflow.add_node("evidence_check", evidence_check_node)
workflow.add_node("report_generation", report_generation_node)


# Define workflow edges
workflow.add_edge(START, "image_classification")

workflow.add_edge(
    "image_classification",
    "confidence_check"
)


# Conditional edge: confidence check
workflow.add_conditional_edges(
    "confidence_check",
    route_confidence,
    {
        "high": "knowledge_retrieval",
        "low": END
    }
)


workflow.add_edge(
    "knowledge_retrieval",
    "evidence_check"
)


# Conditional edge: evidence check
workflow.add_conditional_edges(
    "evidence_check",
    route_evidence,
    {
        "sufficient": "report_generation",
        "insufficient": END
    }
)


workflow.add_edge(
    "report_generation",
    END
)


# Compile workflow
app = workflow.compile()


print("Animal Explorer LangGraph workflow compiled successfully!")
