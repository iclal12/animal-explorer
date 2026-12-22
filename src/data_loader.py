
from pathlib import Path

import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms


# =====================================
# CONFIGURATION
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = PROJECT_ROOT / "dataset" / "split_info.csv"

BATCH_SIZE = 32
IMAGE_SIZE = 224

NUM_WORKERS = 0


# =====================================
# DATA AUGMENTATION
# =====================================

train_transform = transforms.Compose([

    transforms.RandomResizedCrop(IMAGE_SIZE),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================
# VALIDATION / TEST TRANSFORM
# =====================================

eval_transform = transforms.Compose([

    transforms.Resize(256),

    transforms.CenterCrop(IMAGE_SIZE),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================
# CUSTOM DATASET
# =====================================

class AnimalDataset(Dataset):

    def __init__(self, dataframe, class_to_idx, transform=None):

        self.dataframe = dataframe.reset_index(drop=True)

        self.class_to_idx = class_to_idx

        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = PROJECT_ROOT / row["image_path"]

        image = Image.open(image_path).convert("RGB")

        label = self.class_to_idx[row["label"]]

        if self.transform:

            image = self.transform(image)

        return image, label


# =====================================
# CREATE DATALOADERS
# =====================================

def build_dataloaders():

    df = pd.read_csv(CSV_PATH)

    class_names = sorted(df["label"].unique())

    class_to_idx = {
        name: index
        for index, name in enumerate(class_names)
    }

    train_df = df[df["split"] == "train"]

    val_df = df[df["split"] == "validation"]

    test_df = df[df["split"] == "test"]

    train_dataset = AnimalDataset(
        train_df,
        class_to_idx,
        transform=train_transform
    )

    val_dataset = AnimalDataset(
        val_df,
        class_to_idx,
        transform=eval_transform
    )

    test_dataset = AnimalDataset(
        test_df,
        class_to_idx,
        transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        class_names
    )


# =====================================
# TEST
# =====================================

if __name__ == "__main__":

    train_loader, val_loader, test_loader, classes = (
        build_dataloaders()
    )

    images, labels = next(iter(train_loader))

    print("\nDATA LOADER TEST")
    print("-------------------------")

    print("Classes:", classes)

    print("Training samples:", len(train_loader.dataset))

    print("Validation samples:", len(val_loader.dataset))

    print("Test samples:", len(test_loader.dataset))

    print("Image batch shape:", images.shape)

    print("Label batch shape:", labels.shape)

    print("Image tensor type:", images.dtype)

    print("Data loader successfully created!")
