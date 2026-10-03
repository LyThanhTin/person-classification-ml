from torchvision import transforms

IMAGE_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(image_size=IMAGE_SIZE, augmentation=False):
    """
    Create preprocessing pipeline for training images.
    Shared between Traditional (augmentation=False) and Deep Learning (augmentation=True) pipelines.
    """

    transform_list = [
        transforms.Lambda(lambda image: image.convert("RGB")),
        transforms.Resize((image_size, image_size))
    ]
    
    # Enhanced augmentation for the Deep Learning End-to-End Pipeline
    if augmentation:
        transform_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2)
        ])

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    return transforms.Compose(transform_list)


def get_eval_transform(image_size=IMAGE_SIZE):
    """
    Create preprocessing pipeline for validation/test images.
    Applies resizing and normalization without any random augmentation.
    """

    return transforms.Compose([
        transforms.Lambda(lambda image: image.convert("RGB")),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])