
import random
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets import load_dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
DATASET_NAME = "Rapidata/Animals-10"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
IMAGES_DIR = DATASET_DIR / "images"

CSV_PATH = DATASET_DIR / "split_info.csv"
JSON_PATH = DATASET_DIR / "split_summary.json"


# ==========================================
# 2. REPRODUCIBILITY
# ==========================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"All random seeds set to {seed}")


# ==========================================
# 3. DOWNLOAD DATASET
# ==========================================

def download_dataset():

    print("\nLoading Animals-10 dataset...")

    dataset = load_dataset(
        DATASET_NAME,
        split="train"
    )

    class_names = dataset.features["label"].names

    print(f"Total images: {len(dataset)}")
    print(f"Number of classes: {len(class_names)}")
    print(f"Classes: {class_names}")

    return dataset, class_names


# ==========================================
# 4. SAVE IMAGES
# ==========================================

def save_images(dataset, class_names):

    print("\nSaving images...")

    records = []

    for index, sample in enumerate(
        tqdm(dataset, desc="Exporting images")
    ):

        label_id = sample["label"]
        label_name = class_names[label_id]

        class_dir = IMAGES_DIR / label_name
        class_dir.mkdir(parents=True, exist_ok=True)

        image_path = class_dir / f"{index:05d}.jpg"

        if not image_path.exists():

            image = sample["image"].convert("RGB")

            image.save(
                image_path,
                format="JPEG",
                quality=95
            )

        records.append({
            "image_id": index,
            "image_path": image_path.relative_to(
                PROJECT_ROOT
            ).as_posix(),
            "label": label_name,
            "label_id": label_id
        })

    return pd.DataFrame(records)


# ==========================================
# 5. STRATIFIED SPLITTING
# ==========================================

def create_splits(df):

    print("\nCreating dataset splits...")

    indices = np.arange(len(df))
    labels = df["label_id"].values

    # 70% training, 30% remaining

    train_indices, remaining_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )

    # 15% validation, 15% testing

    val_indices, test_indices = train_test_split(
        remaining_indices,
        test_size=0.50,
        random_state=SEED,
        stratify=labels[remaining_indices]
    )

    df["split"] = ""

    df.loc[train_indices, "split"] = "train"
    df.loc[val_indices, "split"] = "validation"
    df.loc[test_indices, "split"] = "test"

    return df


# ==========================================
# 6. VERIFY DATASET
# ==========================================

def verify_splits(df, class_names):

    print("\nVerifying dataset...")

    assert len(df) == 23554
    assert df["image_id"].is_unique
    assert df["image_path"].is_unique

    assert set(df["split"].unique()) == {
        "train",
        "validation",
        "test"
    }

    # Every class must exist in all splits.

    distribution = pd.crosstab(
        df["label"],
        df["split"]
    )

    assert list(distribution.columns) == [
        "test",
        "train",
        "validation"
    ] or set(distribution.columns) == {
        "train",
        "validation",
        "test"
    }

    assert set(distribution.index) == set(class_names)
    assert (distribution > 0).all().all()

    # Verify image files exist.

    missing_files = sum(
        not (PROJECT_ROOT / path).is_file()
        for path in df["image_path"]
    )

    assert missing_files == 0, (
        f"{missing_files} image files are missing!"
    )

    print("\nSplit counts:")
    print(df["split"].value_counts())

    print("\nClass distribution:")
    print(distribution)

    print("\nAll verification checks passed!")


# ==========================================
# 7. SAVE SPLIT INFORMATION
# ==========================================

def save_split_information(df, class_names):

    DATASET_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(CSV_PATH, index=False)

    summary = {
        "dataset": DATASET_NAME,
        "random_seed": SEED,
        "total_images": len(df),
        "class_names": class_names,

        "split_ratios": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15
        },

        "split_counts": {
            name: int((df["split"] == name).sum())
            for name in ["train", "validation", "test"]
        },

        "class_distribution": {}
    }

    for split_name in ["train", "validation", "test"]:

        subset = df[df["split"] == split_name]

        summary["class_distribution"][split_name] = (
            subset["label"].value_counts().to_dict()
        )

    with open(
        JSON_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nSplit information saved:")
    print(CSV_PATH)
    print(JSON_PATH)


# ==========================================
# 8. MAIN
# ==========================================

def main():

    set_seed(SEED)

    dataset, class_names = download_dataset()

    df = save_images(dataset, class_names)

    df = create_splits(df)

    verify_splits(df, class_names)

    save_split_information(df, class_names)

    print("\n================================")
    print("DATASET PREPARATION COMPLETED!")
    print("================================")


if __name__ == "__main__":
    main()
