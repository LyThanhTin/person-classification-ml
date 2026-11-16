from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

DATASET_NAME = "benjamintli/coco2017-10k"
PERSON_CLASS_ID = 0


def get_image_label(objects):
    """Return 1 when at least one COCO person annotation is present, else 0."""
    return int(PERSON_CLASS_ID in objects["category"])


def load_person_dataset(dataset_name=DATASET_NAME):
    """Load Hugging Face data and return labeled original-train and held-out splits.

    The dataset's original validation split is reserved as the final test set by
    this project. The original train split is divided into train/validation.
    """
    dataset = load_dataset(dataset_name)
    train_dataset = dataset["train"].map(
        lambda sample: {"label": get_image_label(sample["objects"])},
        desc="Creating image-level labels for training data",
    )
    test_dataset = dataset["validation"].map(
        lambda sample: {"label": get_image_label(sample["objects"])},
        desc="Creating image-level labels for held-out data",
    )
    columns = ["image", "label"]
    return dataset, train_dataset.select_columns(columns), test_dataset.select_columns(columns)


def split_train_validation(train_dataset, val_size=0.2, random_state=42):
    """Stratified split of the original training data; test data stays untouched."""
    indices = list(range(len(train_dataset)))
    labels = train_dataset["label"]
    train_indices, val_indices = train_test_split(
        indices, test_size=val_size, stratify=labels, random_state=random_state
    )
    return train_dataset.select(train_indices), train_dataset.select(val_indices)


class PersonDataset(Dataset):
    """PyTorch wrapper applying an optional image transform."""
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        image = sample["image"].convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(sample["label"])
