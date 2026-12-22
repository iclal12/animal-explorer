
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables before importing the graph
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

from src.agent.graph import app


image_path = PROJECT_ROOT / "dataset" / "images" / "Butterfly" / "00001.jpg"

initial_state = {
    "image_path": str(image_path),
    "predicted_animal": None,
    "confidence": None,
    "confidence_status": None,
    "retrieved_documents": [],
    "evidence_status": None,
    "report": None,
    "system_status": "started"
}

print("Starting LangGraph workflow...")

result = app.invoke(initial_state)

print("\nWorkflow completed!")
print("Predicted animal:", result["predicted_animal"])
print("Confidence:", result["confidence"])
print("Evidence status:", result["evidence_status"])
print("System status:", result["system_status"])
print("Report generated:", result["report"] is not None)
