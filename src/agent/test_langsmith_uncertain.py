
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

from src.agent.graph import app

# Low-confidence test state
initial_state = {
    "image_path": "uncertain_test.jpg",
    "predicted_animal": None,
    "confidence": 0.42,
    "confidence_status": None,
    "retrieved_documents": [],
    "evidence_status": None,
    "report": None,
    "system_status": "started"
}

print("\nStarting uncertain classification test...")

# Run the confidence node through LangGraph
# Classification is intentionally skipped for this test.
from src.agent.nodes import confidence_check_node
from langgraph.graph import StateGraph, START, END
from src.agent.state import AnimalExplorerState

test_workflow = StateGraph(AnimalExplorerState)

test_workflow.add_node("confidence_check", confidence_check_node)
test_workflow.add_edge(START, "confidence_check")

test_workflow.add_conditional_edges(
    "confidence_check",
    lambda state: "low" if state["confidence_status"] == "low" else "high",
    {
        "low": END,
        "high": END
    }
)

test_app = test_workflow.compile()

result = test_app.invoke(initial_state)

print("\nTest completed!")
print("Confidence:", result["confidence"])
print("Confidence status:", result["confidence_status"])
print("System status:", result["system_status"])
print("Report generated:", result["report"] is not None)

assert result["confidence_status"] == "low"
assert result["report"] is None

print("\nUNCERTAIN CLASSIFICATION TEST PASSED!")
