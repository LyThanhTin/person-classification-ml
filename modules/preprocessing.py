from torchvision import transforms

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(image_size=IMAGE_SIZE, augmentation=False):
    """Preprocessing for the end-to-end CNN; augmentation is train-only."""
    steps = [
        transforms.Lambda(lambda image: image.convert("RGB")),
        transforms.Resize((image_size, image_size)),
    ]
    if augmentation:
        steps.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        ])
    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(steps)


def get_eval_transform(image_size=IMAGE_SIZE):
    """Deterministic resize and ImageNet normalization for validation/test."""
    return transforms.Compose([
        transforms.Lambda(lambda image: image.convert("RGB")),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
