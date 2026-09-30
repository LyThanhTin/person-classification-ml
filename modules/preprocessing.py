"""
Raw images
(raw_image, config)
    ↓
preprocessing.py
(preprocess(image, resize=(224,224), normalize=True,...))
    ↓
processed_image
-----------------
What it could do:
RGB conversion
      ↓
resize
      ↓
normalization
      ↓
augmentation

Example:
640 x 480 RGB
        ↓
    resize
        ↓
224 x 224 RGB
        ↓
 normalization
        ↓
processed image

"""