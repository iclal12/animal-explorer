
from src.agent.nodes import knowledge_retrieval_node


test_state = {
    "image_path": "dataset/images/Butterfly/00001.jpg",
    "predicted_animal": "Butterfly",
    "confidence": 0.9987,
    "confidence_status": "high",
    "retrieved_documents": [],
    "evidence_status": None,
    "report": None,
    "system_status": "confidence_approved"
}


result = knowledge_retrieval_node(test_state)


print("\n========== RETRIEVAL TEST ==========")

print("Retrieved count:", len(result["retrieved_documents"]))

for document in result["retrieved_documents"]:

    print("\nRecord ID:", document["record_id"])
    print("Animal:", document["animal_label"])
    print("Topic:", document["topic"])
    print("Distance:", round(document["distance"], 4))

assert len(result["retrieved_documents"]) > 0

assert all(
    doc["animal_label"] == "Butterfly"
    for doc in result["retrieved_documents"]
)

print("\nRETRIEVAL TEST PASSED!")
