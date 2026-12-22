import time
import json
import random
from pathlib import Path

import pandas as pd
import torch
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

from src.agent.graph import app


# =====================================
# CONFIGURATION
# =====================================

SEED = 42
SAMPLES_PER_CLASS = 3

CSV_PATH = PROJECT_ROOT / "dataset" / "split_info.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

OUTPUT_CSV = RESULTS_DIR / "end_to_end_evaluation.csv"
OUTPUT_JSON = RESULTS_DIR / "end_to_end_evaluation.json"


# =====================================
# REPRODUCIBILITY
# =====================================

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =====================================
# SELECT TEST IMAGES
# =====================================

def select_test_images():

    df = pd.read_csv(CSV_PATH)

    test_df = df[df["split"] == "test"]

    selected_groups = []

    for animal in sorted(test_df["label"].unique()):

        animal_df = test_df[
            test_df["label"] == animal
        ]

        selected = animal_df.sample(
            n=SAMPLES_PER_CLASS,
            random_state=SEED
        )

        selected_groups.append(selected)

    selected_df = pd.concat(
        selected_groups,
        ignore_index=True
    )

    return selected_df


# =====================================
# EVALUATE ONE IMAGE
# =====================================

def evaluate_image(row):

    image_path = PROJECT_ROOT / row["image_path"]

    initial_state = {
        "image_path": str(image_path),
        "predicted_animal": None,
        "confidence": None,
        "confidence_status": None,
        "retrieved_documents": [],
        "evidence_status": None,
        "report": None,
        "system_status": "started"
    }

    result = app.invoke(initial_state)

    return {
        "image_path": row["image_path"],
        "true_label": row["label"],
        "predicted_label": result.get("predicted_animal"),
        "confidence": result.get("confidence"),
        "confidence_status": result.get("confidence_status"),
        "evidence_status": result.get("evidence_status"),
        "retrieved_documents": len(
            result.get("retrieved_documents", [])
        ),
        "report_generated": bool(result.get("report")),
        "system_status": result.get("system_status")
    }


# =====================================
# MAIN EVALUATION
# =====================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("===================================")
    print("ANIMAL EXPLORER END-TO-END EVALUATION")
    print("===================================")

    print("Random seed:", SEED)
    print("Samples per class:", SAMPLES_PER_CLASS)

    selected_df = select_test_images()

    print("\nSelected test images:", len(selected_df))

    results = []

    for index, row in selected_df.iterrows():

        print("\n-----------------------------------")
        print(f"IMAGE {index + 1}/{len(selected_df)}")
        print("True label:", row["label"])
        print("Image:", row["image_path"])

        start_time = time.perf_counter()

        try:

            result = evaluate_image(row)

            result["runtime_seconds"] = round(
                time.perf_counter() - start_time, 4
            )

            results.append(result)
            print("Predicted:", result["predicted_label"])
            print("Confidence:", result["confidence"])
            print("Confidence status:", result["confidence_status"])
            print("Evidence status:", result["evidence_status"])
            print("Report generated:", result["report_generated"])

        except Exception as error:

            print("ERROR:", str(error))

            results.append({
                "runtime_seconds": round(
                    time.perf_counter() - start_time, 4
                    ),
                "image_path": row["image_path"],
                "true_label": row["label"],
                "predicted_label": None,
                "confidence": None,
                "confidence_status": None,
                "evidence_status": None,
                "retrieved_documents": 0,
                "report_generated": False,
                "system_status": "error",
                "error": str(error)
            })
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    successful_predictions = results_df[
        results_df["predicted_label"].notna()
    ]

    accepted_predictions = results_df[
        results_df["confidence_status"] == "high"
    ]

    coverage = (
        len(accepted_predictions) / len(results_df)
        if len(results_df) > 0 else 0.0
    )

    accepted_accuracy = (
        accuracy_score(
            accepted_predictions["true_label"],
            accepted_predictions["predicted_label"]
        )
        if not accepted_predictions.empty else 0.0
    )

    mean_runtime = results_df["runtime_seconds"].mean()
    total_runtime = results_df["runtime_seconds"].sum()

    if not successful_predictions.empty:

        accuracy = accuracy_score(
            successful_predictions["true_label"],
            successful_predictions["predicted_label"]
        )

        report = classification_report(
            successful_predictions["true_label"],
            successful_predictions["predicted_label"],
            output_dict=True,
            zero_division=0
        )

    else:

        accuracy = 0.0
        report = {}

    summary = {
        "seed": SEED,
        "samples_per_class": SAMPLES_PER_CLASS,
        "total_images": len(results_df),
        "successful_predictions": len(successful_predictions),
        "classification_accuracy": float(accuracy),
        "coverage": float(coverage),
        "accepted_predictions": len(accepted_predictions),
        "accepted_accuracy": float(accepted_accuracy),
        "mean_runtime_seconds": float(mean_runtime),
        "total_runtime_seconds": float(total_runtime),
        "reports_generated": int(
            results_df["report_generated"].sum()
        ),
        "errors": int(
            (results_df["system_status"] == "error").sum()
        ),
        "classification_report": report
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n===================================")
    print("END-TO-END EVALUATION SUMMARY")
    print("===================================")

    print("Total images:", summary["total_images"])
    print("Successful predictions:", summary["successful_predictions"])
    print(f"Classification accuracy: {accuracy:.4f}")
    print("Reports generated:", summary["reports_generated"])
    print("Errors:", summary["errors"])
    print(f"Coverage: {coverage:.4f}")
    print(f"Accepted accuracy: {accepted_accuracy:.4f}")
    print(f"Mean runtime: {mean_runtime:.4f} seconds")
    print(f"Total runtime: {total_runtime:.4f} seconds")

    print("\nCSV saved:", OUTPUT_CSV)
    print("JSON saved:", OUTPUT_JSON)

    print("\nEVALUATION COMPLETED!")


if __name__ == "__main__":
    main()
   