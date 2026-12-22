
from src.agent.graph import app


test_state = {
    "image_path": "dataset/images/Butterfly/00001.jpg",
    "predicted_animal": None,
    "confidence": None,
    "confidence_status": None,
    "retrieved_documents": [],
    "evidence_status": None,
    "report": None,
    "system_status": "started"
}


print("\n========== ANIMAL EXPLORER WORKFLOW ==========")

result = app.invoke(test_state)


print("\n========== WORKFLOW RESULT ==========")

print("Predicted animal:", result["predicted_animal"])
print("Confidence:", result["confidence"])
print("Confidence status:", result["confidence_status"])
print("Evidence status:", result["evidence_status"])
print("System status:", result["system_status"])

if result.get("report"):
    print("\n========== GENERATED REPORT ==========")
    print(result["report"])

else:
    print("\nNo report was generated.")

assert result["confidence_status"] == "high"
assert result["evidence_status"] == "sufficient"
assert result["report"] is not None
assert result["system_status"] == "report_generated"

print("\nFULL WORKFLOW TEST PASSED!")
