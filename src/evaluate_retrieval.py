
from pathlib import Path
import csv
import json

import chromadb
import torch

from sentence_transformers import SentenceTransformer


# =====================================
# 1. CONFIGURATION
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VECTOR_DB_PATH = PROJECT_ROOT / "vector_db"

RESULTS_PATH = PROJECT_ROOT / "results"

COLLECTION_NAME = "animal_knowledge"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOP_K_VALUES = [3, 5]


# =====================================
# 2. TEST DATASET
# =====================================

TEST_CASES = [

    # Butterfly
    {
        "animal": "Butterfly",
        "question": "Where do butterflies live?",
        "expected_id": "KB-01-02"
    },
    {
        "animal": "Butterfly",
        "question": "What do butterflies eat?",
        "expected_id": "KB-01-03"
    },

    # Cat
    {
        "animal": "Cat",
        "question": "Where do cats live?",
        "expected_id": "KB-02-02"
    },
    {
        "animal": "Cat",
        "question": "What do cats eat?",
        "expected_id": "KB-02-03"
    },

    # Chicken
    {
        "animal": "Chicken",
        "question": "Where do chickens live?",
        "expected_id": "KB-03-02"
    },
    {
        "animal": "Chicken",
        "question": "What do chickens eat?",
        "expected_id": "KB-03-03"
    },

    # Cow
    {
        "animal": "Cow",
        "question": "Where do cows live?",
        "expected_id": "KB-04-02"
    },
    {
        "animal": "Cow",
        "question": "What do cows eat?",
        "expected_id": "KB-04-03"
    },

    # Dog
    {
        "animal": "Dog",
        "question": "Where do dogs live?",
        "expected_id": "KB-05-02"
    },
    {
        "animal": "Dog",
        "question": "What do dogs eat?",
        "expected_id": "KB-05-03"
    },

    # Elephant
    {
        "animal": "Elephant",
        "question": "Where do elephants live?",
        "expected_id": "KB-06-02"
    },
    {
        "animal": "Elephant",
        "question": "What do elephants eat?",
        "expected_id": "KB-06-03"
    },

    # Horse
    {
        "animal": "Horse",
        "question": "Where do horses live?",
        "expected_id": "KB-07-02"
    },
    {
        "animal": "Horse",
        "question": "What do horses eat?",
        "expected_id": "KB-07-03"
    },

    # Sheep
    {
        "animal": "Sheep",
        "question": "Where do sheep live?",
        "expected_id": "KB-08-02"
    },
    {
        "animal": "Sheep",
        "question": "What do sheep eat?",
        "expected_id": "KB-08-03"
    },

    # Spider
    {
        "animal": "Spider",
        "question": "Where do spiders live?",
        "expected_id": "KB-09-02"
    },
    {
        "animal": "Spider",
        "question": "What do spiders eat?",
        "expected_id": "KB-09-03"
    },

    # Squirrel
    {
        "animal": "Squirrel",
        "question": "Where do squirrels live?",
        "expected_id": "KB-10-02"
    },
    {
        "animal": "Squirrel",
        "question": "What do squirrels eat?",
        "expected_id": "KB-10-03"
    }
]


# =====================================
# 3. LOAD SYSTEM
# =====================================

def load_system():

    print("\nLoading ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("Records:", collection.count())

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device=DEVICE
    )

    print("Device:", DEVICE)

    return collection, model


# =====================================
# 4. RETRIEVAL EVALUATION
# =====================================

def evaluate_retrieval(
    test_case,
    collection,
    model,
    top_k
):

    query = test_case["question"]

    animal = test_case["animal"]

    expected_id = test_case["expected_id"]

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
        where={
            "animal_label": animal
        }
    )

    retrieved_ids = results["ids"][0]

    distances = results["distances"][0]

    hit = expected_id in retrieved_ids

    if hit:

        rank = retrieved_ids.index(expected_id) + 1

        precision = 1 / top_k

        recall = 1.0

        reciprocal_rank = 1 / rank

    else:

        rank = None

        precision = 0.0

        recall = 0.0

        reciprocal_rank = 0.0

    return {

        "animal": animal,

        "question": query,

        "expected_id": expected_id,

        "retrieved_ids": retrieved_ids,

        "distances": distances,

        "hit": int(hit),

        "rank": rank,

        "precision": precision,

        "recall": recall,

        "reciprocal_rank": reciprocal_rank,

        "top_k": top_k

    }


# =====================================
# 5. SAVE RESULTS
# =====================================

def save_results(all_results):

    RESULTS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    # CSV

    csv_path = RESULTS_PATH / "retrieval_evaluation.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "animal",
                "question",
                "expected_id",
                "retrieved_ids",
                "hit",
                "rank",
                "precision",
                "recall",
                "reciprocal_rank",
                "top_k"
            ]
        )

        writer.writeheader()

        for result in all_results:

            row = result.copy()

            row["retrieved_ids"] = ";".join(
                row["retrieved_ids"]
            )

            row.pop("distances")

            writer.writerow(row)

    # JSON

    json_path = RESULTS_PATH / "retrieval_evaluation.json"

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nResults saved successfully!")

    print("CSV:", csv_path)

    print("JSON:", json_path)


# =====================================
# 6. MAIN
# =====================================

def main():

    print("=" * 55)

    print("ANIMAL EXPLORER - RETRIEVAL EVALUATION")

    print("=" * 55)

    collection, model = load_system()

    all_results = []

    for top_k in TOP_K_VALUES:

        print("\n" + "#" * 55)

        print(f"EVALUATING TOP-K = {top_k}")

        print("#" * 55)

        current_results = []

        for test_case in TEST_CASES:

            result = evaluate_retrieval(
                test_case,
                collection,
                model,
                top_k
            )

            current_results.append(result)

            all_results.append(result)

            status = "PASS" if result["hit"] else "FAIL"

            print(
                f"{result['animal']:<12} | "
                f"{status:<5} | "
                f"Expected: {result['expected_id']} | "
                f"Rank: {result['rank']}"
            )

        total = len(current_results)

        hit_rate = sum(
            r["hit"] for r in current_results
        ) / total

        mean_precision = sum(
            r["precision"] for r in current_results
        ) / total

        mean_recall = sum(
            r["recall"] for r in current_results
        ) / total

        mrr = sum(
            r["reciprocal_rank"] for r in current_results
        ) / total

        print("\nEVALUATION SUMMARY")

        print("Total queries:", total)

        print(f"Hit Rate@{top_k}: {hit_rate:.4f}")

        print(f"Precision@{top_k}: {mean_precision:.4f}")

        print(f"Recall@{top_k}: {mean_recall:.4f}")

        print(f"MRR@{top_k}: {mrr:.4f}")

    save_results(all_results)

    print("\n" + "=" * 55)

    print("RETRIEVAL EVALUATION COMPLETED!")

    print("=" * 55)


if __name__ == "__main__":

    main()
