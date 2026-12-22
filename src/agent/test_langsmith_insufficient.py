
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

from src.agent.nodes import evidence_check_node
from src.agent.state import AnimalExplorerState
from langgraph.graph import StateGraph, START, END


# Create a test state with insufficient evidence
initial_state = {
    "image_path": "test_image.jpg",
    "predicted_animal": "Butterfly",
    "confidence": 0.95,
    "confidence_status": "high",
    
    "retrieved_documents": [
      {
         "animal_label": "Butterfly",
          "text": "Butterflies have colorful wings."
      },
      {
          "animal_label": "Cat",
            "text": "Cats are domestic animals."
        }
    ],

    "evidence_status": None,
    "report": None,
    "system_status": "retrieval_completed"
}


# Build a small LangGraph workflow
test_workflow = StateGraph(AnimalExplorerState)

test_workflow.add_node("evidence_check", evidence_check_node)

test_workflow.add_edge(START, "evidence_check")

test_workflow.add_conditional_edges(
    "evidence_check",
    lambda state: (
        "sufficient"
        if state["evidence_status"] == "sufficient"
        else "insufficient"
    ),
    {
        "sufficient": END,
        "insufficient": END
    }
)

test_app = test_workflow.compile()


print("\nStarting insufficient evidence test...")

result = test_app.invoke(initial_state)

print("\nTest completed!")
print("Predicted animal:", result["predicted_animal"])
print("Confidence:", result["confidence"])
print("Evidence status:", result["evidence_status"])
print("System status:", result["system_status"])
print("Valid documents:", len(result["retrieved_documents"]))
print("Report generated:", result["report"] is not None)


# Assertions
assert result["evidence_status"] == "insufficient"
assert result["system_status"] == "insufficient_evidence"
assert result["report"] is None

print("\nINSUFFICIENT EVIDENCE TEST PASSED!")
