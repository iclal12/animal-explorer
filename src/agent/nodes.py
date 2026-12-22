
from pathlib import Path
from src.retrieve import (
    load_retrieval_system,
    retrieve_documents
)

import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

from src.model import create_model
from src.agent.state import AnimalExplorerState


# =====================================
# CONFIGURATION
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = PROJECT_ROOT / "models" / "best_resnet18.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Same preprocessing used during validation and testing
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================
# MODEL LOADING
# =====================================

_model = None
_class_names = None


def load_trained_model():

    global _model, _class_names

    if _model is not None:
        return _model, _class_names

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("Loading trained Animal Explorer model...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    _class_names = checkpoint["class_names"]

    _model = create_model(
        num_classes=len(_class_names)
    )

    _model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    _model.eval()

    print("Trained model loaded successfully!")
    print("Classes:", _class_names)
    print("Device:", DEVICE)

    return _model, _class_names


# =====================================
# IMAGE CLASSIFICATION NODE
# =====================================

def image_classification_node(
    state: AnimalExplorerState
) -> dict:

    print("\n--- IMAGE CLASSIFICATION NODE ---")

    image_path = Path(state["image_path"])

    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    model, class_names = load_trained_model()

    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")

    image_tensor = IMAGE_TRANSFORM(image)
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    # Model prediction
    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities,
            dim=1
        )

    predicted_animal = class_names[predicted_index.item()]
    confidence_score = confidence.item()

    print("Predicted animal:", predicted_animal)
    print(f"Confidence: {confidence_score:.4f}")

    # Return updated State fields
    return {
        "predicted_animal": predicted_animal,
        "confidence": confidence_score,
        "confidence_status": None,
        "retrieved_documents": [],
        "evidence_status": None,
        "report": None,
        "system_status": "classification_completed"
    }

# =====================================
# CONFIDENCE CHECK NODE
# =====================================

CONFIDENCE_THRESHOLD = 0.70


def confidence_check_node(
    state: AnimalExplorerState
) -> dict:

    print("\n--- CONFIDENCE CHECK NODE ---")

    confidence = state["confidence"]

    if confidence is None:
        raise ValueError(
            "Confidence value is missing!"
        )

    print(f"Confidence: {confidence:.4f}")
    print(f"Threshold: {CONFIDENCE_THRESHOLD:.2f}")

    if confidence >= CONFIDENCE_THRESHOLD:

        confidence_status = "high"
        system_status = "confidence_approved"

        print("Confidence check: PASSED")
        print("Proceeding to knowledge retrieval...")

    else:

        confidence_status = "low"
        system_status = "low_confidence"

        print("Confidence check: FAILED")
        print("Classification is uncertain.")

    return {
        "confidence_status": confidence_status,
        "system_status": system_status
    }

# =====================================
# KNOWLEDGE RETRIEVAL NODE
# =====================================

_retrieval_collection = None
_embedding_model = None


def knowledge_retrieval_node(
    state: AnimalExplorerState
) -> dict:

    global _retrieval_collection, _embedding_model

    print("\n--- KNOWLEDGE RETRIEVAL NODE ---")

    predicted_animal = state["predicted_animal"]

    if not predicted_animal:
        raise ValueError("Predicted animal is missing!")

    # Load retrieval system only once
    if _retrieval_collection is None or _embedding_model is None:

        _retrieval_collection, _embedding_model = (
            load_retrieval_system()
        )

    # Prepare a general animal information query
    query = (
        f"Information about {predicted_animal}: "
        "identification, habitat, diet, behavior, "
        "life cycle, and ecological role."
    )

    print("Animal:", predicted_animal)
    print("Query:", query)

    # Retrieve relevant documents
    results = retrieve_documents(
        query=query,
        collection=_retrieval_collection,
        model=_embedding_model,
        top_k=5,
        animal_label=predicted_animal
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    # Convert ChromaDB results into a clean list
    retrieved_documents = []

    for i, document in enumerate(documents):

        metadata = metadatas[i]

        retrieved_documents.append({
            "record_id": metadata["record_id"],
            "animal_label": metadata["animal_label"],
            "topic": metadata["topic"],
            "classification": metadata["classification"],
            "text": document,
            "sources": metadata["sources"],
            "distance": float(distances[i])
        })

    print("\nRetrieved documents:", len(retrieved_documents))

    for item in retrieved_documents:

        print(
            f"- {item['record_id']} | "
            f"{item['topic']} | "
            f"Distance: {item['distance']:.4f}"
        )

    return {
        "retrieved_documents": retrieved_documents,
        "system_status": "retrieval_completed"
    }
# =====================================
# EVIDENCE CHECK NODE
# =====================================

MINIMUM_EVIDENCE_DOCUMENTS = 3


def evidence_check_node(
    state: AnimalExplorerState
) -> dict:

    print("\n--- EVIDENCE CHECK NODE ---")

    predicted_animal = state["predicted_animal"]
    documents = state["retrieved_documents"]

    # Keep only valid documents belonging to the predicted animal
    valid_documents = [
        doc for doc in documents
        if (
            doc.get("animal_label") == predicted_animal
            and doc.get("text", "").strip()
        )
    ]

    evidence_count = len(valid_documents)

    print("Predicted animal:", predicted_animal)
    print("Valid evidence documents:", evidence_count)
    print("Minimum required:", MINIMUM_EVIDENCE_DOCUMENTS)

    if evidence_count >= MINIMUM_EVIDENCE_DOCUMENTS:

        evidence_status = "sufficient"
        system_status = "evidence_approved"

        print("Evidence check: PASSED")
        print("Enough information is available for report generation.")

    else:

        evidence_status = "insufficient"
        system_status = "insufficient_evidence"

        print("Evidence check: FAILED")
        print("Not enough information to generate a reliable report.")

    return {
        "retrieved_documents": valid_documents,
        "evidence_status": evidence_status,
        "system_status": system_status
    }

# =====================================
# REPORT GENERATION NODE
# =====================================

def report_generation_node(
    state: AnimalExplorerState
) -> dict:

    print("\n--- REPORT GENERATION NODE ---")

    predicted_animal = state["predicted_animal"]
    confidence = state["confidence"]
    documents = state["retrieved_documents"]
    evidence_status = state["evidence_status"]

    # Do not generate a report without sufficient evidence
    if evidence_status != "sufficient":
        raise ValueError(
            "Cannot generate report: evidence is insufficient!"
        )

    if not predicted_animal or confidence is None:
        raise ValueError(
            "Animal prediction or confidence is missing!"
        )

    if len(documents) < MINIMUM_EVIDENCE_DOCUMENTS:
        raise ValueError(
            "Not enough documents available for report generation!"
        )

    print("Generating report for:", predicted_animal)

    report_lines = []

    report_lines.append("=" * 60)
    report_lines.append(f"ANIMAL EXPLORER REPORT: {predicted_animal.upper()}")
    report_lines.append("=" * 60)

    report_lines.append("")
    report_lines.append("1. CLASSIFICATION RESULTS")
    report_lines.append("-" * 60)
    report_lines.append(f"Predicted animal: {predicted_animal}")
    report_lines.append(f"Model confidence: {confidence:.2%}")

    report_lines.append("")
    report_lines.append("2. RETRIEVED KNOWLEDGE")
    report_lines.append("-" * 60)

    for index, document in enumerate(documents, start=1):

        topic = document.get("topic", "General information")
        content = document.get("text", "").strip()

        if not content:
            continue

        report_lines.append(f"\n{index}. {topic}")
        report_lines.append(content)

    report_lines.append("")
    report_lines.append("3. INFORMATION SOURCES")
    report_lines.append("-" * 60)

    source_list = []

    for document in documents:

        sources = document.get("sources", [])

        if isinstance(sources, str):
            sources = [sources]

        if sources:
            source_list.extend(sources)

    unique_sources = list(dict.fromkeys(source_list))

    if unique_sources:
        for source in unique_sources:
            report_lines.append(f"- {source}")
    else:
        report_lines.append(
            "Source metadata was not available."
        )

    report_lines.append("")
    report_lines.append("4. RELIABILITY NOTE")
    report_lines.append("-" * 60)
    report_lines.append(
        "This report is based on the image classification result "
        "and the retrieved knowledge base documents."
    )
    report_lines.append(
        "The confidence score represents the model's prediction "
        "confidence, not a guarantee of correctness."
    )

    report_lines.append("")
    report_lines.append("=" * 60)
    report_lines.append("END OF REPORT")
    report_lines.append("=" * 60)

    report = "\n".join(report_lines)

    print("\nReport generated successfully!")
    print("Report length:", len(report), "characters")

    return {
        "report": report,
        "system_status": "report_generated"
    }
