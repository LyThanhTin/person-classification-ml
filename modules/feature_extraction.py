from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

MODEL_REGISTRY = {
    "resnet50": "ResNet50_Weights",
    "efficientnet_b0": "EfficientNet_B0_Weights",
    "vit_b_16": "ViT_B_16_Weights",
}


def _get_weights(model_name):
    name = model_name.lower()
    if name == "resnet50":
        return models.ResNet50_Weights.DEFAULT
    if name == "efficientnet_b0":
        return models.EfficientNet_B0_Weights.DEFAULT
    if name == "vit_b_16":
        return models.ViT_B_16_Weights.DEFAULT
    supported = ", ".join(MODEL_REGISTRY)
    raise ValueError(f"Unsupported model '{model_name}'. Choose from: {supported}")


def _build_model_and_weights(model_name):
    name = model_name.lower()
    if name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights)
        model.fc = nn.Identity()
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Identity()
    elif name == "vit_b_16":
        weights = models.ViT_B_16_Weights.DEFAULT
        model = models.vit_b_16(weights=weights)
        model.heads = nn.Identity()
    else:
        supported = ", ".join(MODEL_REGISTRY)
        raise ValueError(f"Unsupported model '{model_name}'. Choose from: {supported}")
    return model, weights


def get_feature_extractor(model_name="resnet50", return_weights=False):
    """Load a frozen pretrained backbone with its classification head removed.

    Embedding dimensions: ResNet50=2048, EfficientNet-B0=1280, ViT-B/16=768.
    """
    model, weights = _build_model_and_weights(model_name)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return (model, weights) if return_weights else model


def get_feature_transform(model_name="resnet50", image_size=224):
    """Build deterministic preprocessing using the selected weights' statistics."""
    weights = _get_weights(model_name)
    base_transform = weights.transforms()
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=base_transform.mean, std=base_transform.std),
    ])


def extract_features(model, dataloader, device=None):
    """Extract one flattened feature vector per image without updating weights."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    all_features, all_labels = [], []
    with torch.inference_mode():
        for images, labels in dataloader:
            outputs = model(images.to(device, non_blocking=True))
            outputs = outputs.flatten(start_dim=1)
            all_features.append(outputs.cpu())
            all_labels.append(torch.as_tensor(labels).cpu())
    if not all_features:
        raise ValueError("The dataloader produced no batches; cannot extract features.")
    features = torch.cat(all_features, dim=0).numpy().astype(np.float32, copy=False)
    labels = torch.cat(all_labels, dim=0).numpy().astype(np.int64, copy=False)
    return features, labels


def save_features(features, labels, feature_path, label_path):
    feature_path, label_path = Path(feature_path), Path(label_path)
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(feature_path, features)
    np.save(label_path, labels)


def load_features(feature_path, label_path):
    features = np.load(feature_path, allow_pickle=False)
    labels = np.load(label_path, allow_pickle=False)
    if len(features) != len(labels):
        raise ValueError("Feature and label counts do not match.")
    return features, labels
