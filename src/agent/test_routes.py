
from src.agent.graph import route_confidence, route_evidence


# TEST 1: Low confidence
low_confidence_state = {
    "confidence_status": "low"
}

result = route_confidence(low_confidence_state)

assert result == "low"

print("TEST 1 PASSED: Low confidence routes to END.")


# TEST 2: High confidence
high_confidence_state = {
    "confidence_status": "high"
}

result = route_confidence(high_confidence_state)

assert result == "high"

print("TEST 2 PASSED: High confidence proceeds to retrieval.")


# TEST 3: Insufficient evidence
insufficient_state = {
    "evidence_status": "insufficient"
}

result = route_evidence(insufficient_state)

assert result == "insufficient"

print("TEST 3 PASSED: Insufficient evidence routes to END.")


# TEST 4: Sufficient evidence
sufficient_state = {
    "evidence_status": "sufficient"
}

result = route_evidence(sufficient_state)

assert result == "sufficient"

print("TEST 4 PASSED: Sufficient evidence proceeds to report generation.")


print("\nALL ROUTING TESTS PASSED!")
