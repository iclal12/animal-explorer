
from pathlib import Path

import chromadb
import torch

from sentence_transformers import SentenceTransformer


# =====================================
# 1. CONFIGURATION
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VECTOR_DB_PATH = PROJECT_ROOT / "vector_db"

COLLECTION_NAME = "animal_knowledge"

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =====================================
# 2. LOAD DATABASE AND MODEL
# =====================================

def load_retrieval_system():

    print("\nLoading ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("Database loaded!")
    print("Total records:", collection.count())

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device=DEVICE
    )

    print("Embedding model loaded!")

    return collection, model


# =====================================
# 3. RETRIEVE DOCUMENTS
# =====================================

def retrieve_documents(
    query,
    collection,
    model,
    top_k=3,
    animal_label=None
):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_params = {
        "query_embeddings": query_embedding.tolist(),
        "n_results": top_k
    }

    if animal_label:

        query_params["where"] = {
            "animal_label": animal_label
        }

    results = collection.query(**query_params)

    return results


# =====================================
# 4. DISPLAY RESULTS
# =====================================

def display_results(results):

    documents = results["documents"][0]

    metadatas = results["metadatas"][0]

    distances = results["distances"][0]

    if not documents:

        print("\nNo relevant documents found.")

        return

    for i, document in enumerate(documents):

        metadata = metadatas[i]

        distance = distances[i]

        print("\n" + "=" * 50)

        print(f"RESULT {i + 1}")

        print("=" * 50)

        print("Record ID:", metadata["record_id"])

        print("Animal:", metadata["animal_label"])

        print("Topic:", metadata["topic"])

        print("Classification:", metadata["classification"])

        print("Distance:", round(distance, 4))

        print("\nDocument:")

        print(document)

        print("\nSources:")

        print(metadata["sources"])


# =====================================
# 5. MAIN
# =====================================

def main():

    print("=" * 50)

    print("ANIMAL EXPLORER - RETRIEVAL SYSTEM")

    print("=" * 50)

    collection, model = load_retrieval_system()

    query = input("\nEnter your question: ").strip()

    if not query:

        print("Please enter a question.")

        return

    animal_label = input(
        "Animal filter (optional, e.g. Elephant): "
    ).strip()

    for top_k in [3, 5]:

        print("\n\n" + "#" * 50)

        print(f"RETRIEVAL RESULTS - TOP K = {top_k}")

        print("#" * 50)

        results = retrieve_documents(
            query=query,
            collection=collection,
            model=model,
            top_k=top_k,
            animal_label=animal_label if animal_label else None
        )

        display_results(results)


if __name__ == "__main__":

    main()
