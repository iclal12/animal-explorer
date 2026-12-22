
from src.agent.nodes import report_generation_node

test_state = {
    "image_path": "dataset/images/Butterfly/00001.jpg",
    "predicted_animal": "Butterfly",
    "confidence": 0.9987,
    "confidence_status": "high",
    "retrieved_documents": [
        {
            "animal_label": "Butterfly",
            "topic": "Habitat and distribution",
            "text": "Butterflies live in various habitats, including forests, meadows and gardens.",
            "sources": ["Butterfly Knowledge Base"]
        },
        {
            "animal_label": "Butterfly",
            "topic": "Diet",
            "text": "Most adult butterflies feed on nectar from flowers.",
            "sources": ["Butterfly Knowledge Base"]
        },
        {
            "animal_label": "Butterfly",
            "topic": "Life cycle and reproduction",
            "text": "Butterflies undergo complete metamorphosis.",
            "sources": ["Butterfly Knowledge Base"]
        }
    ],
    "evidence_status": "sufficient",
    "report": None,
    "system_status": "evidence_approved"
}

result = report_generation_node(test_state)

print("\n========== GENERATED REPORT ==========\n")
print(result["report"])

assert result["report"] is not None
assert "BUTTERFLY" in result["report"]
assert "Habitat and distribution" in result["report"]
assert "Diet" in result["report"]
assert "Life cycle and reproduction" in result["report"]
assert result["system_status"] == "report_generated"

print("\nREPORT GENERATION TEST PASSED!")
