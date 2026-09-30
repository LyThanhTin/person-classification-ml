"""
Processed Image
       ↓
Pretrained ResNet / EfficientNet / ViT
       ↓
Deep Feature Vector

Example:
224 x 224 image
       ↓
   ResNet50
       ↓
[0.12, -0.31, 0.87, ..., 0.05]

Then:
feature vectors
       ↓
      .npy

Example:
features/
│
├── resnet50/
│   ├── train_features.npy
│   ├── val_features.npy
│   └── test_features.npy
│
├── efficientnet/
│   ├── train_features.npy
│   ├── val_features.npy
│   └── test_features.npy
│
└── vit/
    ├── train_features.npy
    ├── val_features.npy
    └── test_features.npy
"""