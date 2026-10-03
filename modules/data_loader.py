from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

DATASET_NAME = "benjamintli/coco2017-10k"
PERSON_CLASS_ID = 0

def get_image_label(objects):
    """
    Convert object-level annotations into an image-level
    binary classification label.

    Returns:
        1 -> image contains at least one person
        0 -> image contains no person
    """
    categories = objects["category"]
    return int(PERSON_CLASS_ID in categories)

def load_person_dataset():
    """
    Load the dataset and convert object annotations
    into binary image-level labels.

    Returns:
        Dataset:
            A single Hugging Face Dataset containing:
            - image
            - label
    """
    dataset = load_dataset(DATASET_NAME)

    train_dataset = dataset["train"].map(
        lambda sample: {
            "label": get_image_label(sample["objects"])
        }
    )
    test_dataset = dataset["validation"].map(
        lambda sample: {
            "label": get_image_label(sample["objects"])
        }
    )

    train_dataset = train_dataset.select_columns(["image", "label"])
    test_dataset = test_dataset.select_columns(["image", "label"])
    
    return train_dataset, test_dataset

def split_train_validation(train_dataset, val_size=0.2, random_state=42):
    """
    Split the original training set into training and
    validation sets while preserving the class distribution.

    Args:
        train_dataset: Original training dataset.
        val_size: Fraction used for validation.
        random_state: Random seed for reproducibility.

    Returns:
        train_dataset:
            Training subset.

        val_dataset:
            Validation subset.
    """
    indices = list(range(len(train_dataset)))
    labels = train_dataset["label"]

    train_indices, val_indices = train_test_split(indices, test_size=val_size, stratify=labels, random_state=random_state)

    val_dataset = train_dataset.select(val_indices)
    train_dataset = train_dataset.select(train_indices)

    return train_dataset, val_dataset

class PersonDataset(Dataset):
    """
    PyTorch Dataset wrapper for the Person vs. No Person task.

    Image preprocessing is handled separately through "transform".
    """

    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]

        image = sample["image"]
        label = sample["label"]

        if self.transform is not None:
            image = self.transform(image)

        return image, label