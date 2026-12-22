
from src.agent.nodes import confidence_check_node


# Test 1: High confidence
high_state = {
    "confidence": 0.9987
}

high_result = confidence_check_node(high_state)

print("\nHigh confidence result:", high_result)


# Test 2: Low confidence
low_state = {
    "confidence": 0.42
}

low_result = confidence_check_node(low_state)

print("\nLow confidence result:", low_result)


# Assertions
assert high_result["confidence_status"] == "high"
assert low_result["confidence_status"] == "low"

print("\nCONFIDENCE TESTS PASSED!")
