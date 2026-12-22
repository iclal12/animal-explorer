
from src.agent.nodes import evidence_check_node


# TEST 1: Sufficient evidence
sufficient_state = {
    "predicted_animal": "Butterfly",
    "retrieved_documents": [
        {
            "animal_label": "Butterfly",
            "text": "Butterflies live in various habitats."
        },
        {
            "animal_label": "Butterfly",
            "text": "Butterflies feed on nectar."
        },
        {
            "animal_label": "Butterfly",
            "text": "Butterflies undergo complete metamorphosis."
        },
        {
            "animal_label": "Cat",
            "text": "Cats are mammals."
        }
    ]
}

result = evidence_check_node(sufficient_state)

assert result["evidence_status"] == "sufficient"
assert len(result["retrieved_documents"]) == 3

print("\nTEST 1 PASSED: Sufficient evidence detected!")


# TEST 2: Insufficient evidence
insufficient_state = {
    "predicted_animal": "Butterfly",
    "retrieved_documents": [
        {
            "animal_label": "Butterfly",
            "text": "Butterflies have wings."
        },
        {
            "animal_label": "Cat",
            "text": "Cats are mammals."
        }
    ]
}

result = evidence_check_node(insufficient_state)

assert result["evidence_status"] == "insufficient"
assert len(result["retrieved_documents"]) == 1

print("\nTEST 2 PASSED: Insufficient evidence detected!")

print("\nALL EVIDENCE TESTS PASSED!")
