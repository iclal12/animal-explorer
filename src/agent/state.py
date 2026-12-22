
from typing import TypedDict, Optional, List, Dict, Any


class AnimalExplorerState(TypedDict):

    # Input
    image_path: str

    # Classification results
    predicted_animal: Optional[str]
    confidence: Optional[float]

    # Confidence check
    confidence_status: Optional[str]

    # Retrieval results
    retrieved_documents: List[Dict[str, Any]]

    # Evidence check
    evidence_status: Optional[str]

    # Generated report
    report: Optional[str]

    # Workflow status
    system_status: str
