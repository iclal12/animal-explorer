
import re
from pathlib import Path

import chromadb
import torch

from sentence_transformers import SentenceTransformer


# =====================================
# 1. CONFIGURATION
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

KNOWLEDGE_BASE_PATH = (
    PROJECT_ROOT
    / "knowledge_base"
    / "animal_explorer_knowledge_base.txt"
)

VECTOR_DB_PATH = PROJECT_ROOT / "vector_db"

COLLECTION_NAME = "animal_knowledge"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EXPECTED_RECORDS = 60

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =====================================
# 2. PARSE KNOWLEDGE BASE
# =====================================

def parse_knowledge_base():

    print("\nReading knowledge base...")

    if not KNOWLEDGE_BASE_PATH.exists():

        raise FileNotFoundError(
            f"Knowledge base not found: {KNOWLEDGE_BASE_PATH}"
        )

    content = KNOWLEDGE_BASE_PATH.read_text(
        encoding="utf-8-sig"
    )

    raw_records = content.split("=== RECORD ===")

    records = []

    required_fields = [
        "Record ID",
        "Animal label",
        "Topic",
        "Classification",
        "Text",
        "Sources"
    ]

    for block in raw_records:

        if "Record ID:" not in block:
            continue

        record = {}

        for field in required_fields + ["Scope note"]:

            match = re.search(
                rf"^{re.escape(field)}:\s*(.*)$",
                block,
                re.MULTILINE
            )

            if match:
                record[field] = match.group(1).strip()

        missing = [
            field for field in required_fields
            if not record.get(field)
        ]

        if missing:

            raise ValueError(
                f"Missing fields in record: {missing}"
            )

        records.append(record)

    if len(records) != EXPECTED_RECORDS:

        raise ValueError(
            f"Expected {EXPECTED_RECORDS} records, "
            f"found {len(records)}"
        )

    ids = [record["Record ID"] for record in records]

    if len(ids) != len(set(ids)):

        raise ValueError("Duplicate record IDs detected!")

    print("Records parsed:", len(records))

    print(
        "Animal categories:",
        len(set(r["Animal label"] for r in records))
    )

    return records


# =====================================
# 3. LOAD EMBEDDING MODEL
# =====================================

def load_embedding_model():

    print("\nLoading embedding model...")

    print("Model:", EMBEDDING_MODEL_NAME)

    print("Device:", DEVICE)

    model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device=DEVICE
    )

    print("Embedding model loaded!")

    return model


# =====================================
# 4. CREATE CHROMADB COLLECTION
# =====================================

def create_vector_database(records, model):

    print("\nCreating ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description": "Animal Explorer Knowledge Base",
            "hnsw:space": "cosine"
        }
    )

    documents = [
        record["Text"]
        for record in records
    ]

    ids = [
        record["Record ID"]
        for record in records
    ]

    metadatas = []

    for record in records:

        metadata = {
            "record_id": record["Record ID"],
            "animal_label": record["Animal label"],
            "topic": record["Topic"],
            "classification": record["Classification"],
            "sources": record["Sources"],
            "source_document": "animal_explorer_knowledge_base.txt"
        }

        if record.get("Scope note"):
            metadata["scope_note"] = record["Scope note"]

        metadatas.append(metadata)

    # Generate embeddings

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        documents,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print("Embedding shape:", embeddings.shape)

    # Save to ChromaDB

    print("\nSaving records to ChromaDB...")

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings.tolist()
    )

    print("Records saved successfully!")

    return client, collection


# =====================================
# 5. VERIFY DATABASE
# =====================================

def verify_database(collection, model):

    print("\nVerifying ChromaDB...")

    total_records = collection.count()

    print("Total records:", total_records)

    if total_records != EXPECTED_RECORDS:

        raise ValueError(
            f"Expected 60 records, got {total_records}"
        )

    # Test semantic retrieval

    query = "Where do elephants live and what do they eat?"

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=3,
        where={"animal_label": "Elephant"}
    )

    print("\nSAMPLE RETRIEVAL")
    print("-------------------------")

    for i, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]

        distance = results["distances"][0][i]

        print(f"\nResult {i + 1}")

        print("Record ID:", metadata["record_id"])

        print("Animal:", metadata["animal_label"])

        print("Topic:", metadata["topic"])

        print("Distance:", round(distance, 4))

        print("Text:", document[:200], "...")

    print("\nDATABASE VERIFICATION SUCCESSFUL!")


# =====================================
# 6. MAIN
# =====================================

def main():

    print("===================================")
    print("ANIMAL EXPLORER - VECTOR DATABASE")
    print("===================================")

    print("Device:", DEVICE)

    records = parse_knowledge_base()

    model = load_embedding_model()

    client, collection = create_vector_database(
        records,
        model
    )

    verify_database(collection, model)

    print("\n===================================")
    print("VECTOR DATABASE COMPLETED!")
    print("===================================")

    print("Database path:", VECTOR_DB_PATH)

    print("Collection:", COLLECTION_NAME)

    print("Total records:", collection.count())


if __name__ == "__main__":
    main()
