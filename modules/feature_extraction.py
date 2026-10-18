import numpy as np
import torch
import torch.nn as nn
from torchvision import models


def get_feature_extractor(model_name="resnet50"):
    """
    Create a pretrained model and remove its classification head.
    """

    if model_name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Identity()
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model


def extract_features(model, dataloader, device="cuda"):
    """
    Extract feature vectors from all images in a DataLoader.
    """

    model = model.to(device)
    model.eval()

    all_features = []
    all_labels = []

    with torch.no_grad():

        for images, labels in dataloader:

            images = images.to(device)
            features = model(images)
            all_features.append(features.cpu())
            all_labels.append(labels)

    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)

    return (features.numpy(), labels.numpy())


def save_features(features, labels, feature_path, label_path):
    """
    Save extracted features and labels as NumPy files.
    """

    np.save(feature_path, features)
    np.save(label_path, labels)


def load_features(feature_path, label_path):
    """
    Load saved features and labels.
    """

    features = np.load(feature_path)
    labels = np.load(label_path)

    return features, labels