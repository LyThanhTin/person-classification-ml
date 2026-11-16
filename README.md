# Binary Image Classification: Person vs No Person

## 1. Course Information

* **Course Name:** Machine Learning
* **Course Code:** CO3117
* **Semester:** Semester I
* **Academic Year:** 2026-2027
* **University:** Ho Chi Minh City University of Technology, VNU-HCM

## 2. Instructor

* **Instructor Name:** Trương Vĩnh Lân

## 3. Group Members

| Full Name | Student ID | Email | Role / Contribution |
| :--- | :--- | :--- | :--- |
| Lý Thành Tín | 2453252 | tin.lythanh@hcmut.edu.vn | Preprocessing, Traditional ML |
| Nguyễn Văn Trường Thịnh | 2453204 | iamthinh260606@gmail.com | EDA, Deep Learning Extension, Report |

## 4. Assignment Objectives

This project fulfills the requirements of the section named **"Machine Learning with Image Data"**. The main objective is to develop a binary image classification system that distinguishes between images containing people and images without people, using the `benjamintli/coco2017-10k` dataset.

The project consists of two distinct pipelines:

### 4.1. Mandatory Traditional Machine Learning Pipeline

The traditional ML pipeline uses modern pretrained deep learning models as frozen feature extractors, followed by traditional machine learning classifiers.

The main objectives are:

- Performing Exploratory Data Analysis (EDA) on the COCO2017-10k dataset.
- Defining image-level binary labels from COCO annotations:
  - `1 = Person`: At least one annotation has category ID `0`.
  - `0 = No Person`: No person annotation is present.
- Applying deterministic image preprocessing.
- Extracting deep feature embeddings using three pretrained architectures:
  - ResNet50 — 2048 dimensions.
  - EfficientNet-B0 — 1280 dimensions.
  - ViT-B/16 — 768 dimensions.
- Saving extracted feature vectors in `.npy` format.
- Training and evaluating three traditional classifiers:
  - Support Vector Machine (SVM, RBF kernel).
  - Logistic Regression.
  - Random Forest.
- Comparing all 3 × 3 feature extractor–classifier configurations using validation metrics.

### 4.2. Optional End-to-End Deep Learning Extension

An additional end-to-end deep learning pipeline is implemented using a custom CNN.

Unlike the traditional pipeline, the CNN learns visual features and performs classification jointly.

The objectives are:

- Designing and training a custom CNN for binary image classification.
- Evaluating its performance using the same held-out test set as the selected traditional ML model.
- Comparing the results of the two approaches.

## 5. Execution Guidelines

The complete pipeline is designed to run in **Google Colab**.

1. Upload or clone this repository into the Google Colab environment.
2. Select **Runtime → Change runtime type → GPU** if GPU acceleration is available.
3. Open `notebooks/main.ipynb`.
4. Install the required dependencies using the first cell or by running:

   ```bash
   pip install -r requirements.txt
   ```

5. Execute the notebook sequentially using **Runtime → Run all**.

### Dataset and Pretrained Weights

- The dataset (`benjamintli/coco2017-10k`) is downloaded automatically from Hugging Face.
- No personal Google Drive mounting is required.
- Pretrained model weights are downloaded through `torchvision` on first use.

**Note:** PyTorch and torchvision wheels may differ depending on the operating system and CUDA environment. If installing `torch` or `torchvision` fails, install a compatible build using the official PyTorch installation selector before installing the remaining requirements.

## 6. Data Split and Evaluation Protocol

The project follows a three-way data split:

| Dataset | Purpose |
| :--- | :--- |
| Training set | Model training and feature extraction |
| Validation set | Model selection and probability-threshold selection |
| Test set | Final held-out performance evaluation |

The original training split is divided into:

- 80% training data.
- 20% validation data.
- Stratified splitting with random seed `42`.

The original dataset validation split, containing 500 images, is reserved as the final held-out test set.

### Evaluation Rules

- Model selection is performed using validation data only.
- Probability thresholds are selected using validation data only.
- The selected traditional ML model and the custom CNN are evaluated on the same test split.
- The classification convention is:
  - `0 = No Person`
  - `1 = Person`
- The prediction threshold applies to `P(Person)`. An image is classified as Person when the predicted probability is greater than or equal to the selected threshold.

### Evaluation Metrics

The following metrics are used:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Brier score
- Confusion matrix

ROC-AUC and Brier score require probability estimates from the evaluated models.

## 7. Configuration

The main configuration options are available near the top of `notebooks/main.ipynb`.

| Configuration | Description |
| :--- | :--- |
| `FEATURE_MODELS` | Select feature extractors: `resnet50`, `efficientnet_b0`, `vit_b_16` |
| `CLASSIFIERS` | Select classifiers: `svm`, `logistic_regression`, `random_forest` |
| `IMAGE_SIZE` | Input image size |
| `FEATURE_BATCH_SIZE` | Batch size for feature extraction |
| `CNN_BATCH_SIZE` | Batch size for CNN training |
| `FORCE_REEXTRACT` | Set to `True` to rebuild cached feature embeddings |

For environments with limited GPU memory, reduce the batch size (e.g. 16 or 8). ViT-B/16 is the most computationally expensive feature extractor among the three options.

## 8. Project Structure

```text
person-classification-ml-copy/
├── modules/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── traditional_ml.py
│   ├── deep_learning.py
│   ├── evaluation.py
│   └── eda.py
│
├── notebooks/
│   └── main.ipynb
│
├── features/                  # Generated feature embeddings (.npy)
│   └── <model>/
│       ├── train_features.npy
│       ├── train_labels.npy
│       ├── val_features.npy
│       ├── val_labels.npy
│       ├── test_features.npy
│       └── test_labels.npy
│
├── outputs/                   # Generated models and results
│
├── reports/                   # Generated CSVs and report materials
│
├── requirements.txt
└── README.md
```

### Project Workflow

The project follows two separate pipelines that share the same dataset and preprocessing stage.

```text
                         DATASET
                            |
                            v
                     data_loader
                            |
                            v
                     preprocessing
                            |
               +------------+------------+
               |                         |
               v                         v
       TRADITIONAL ML               DEEP LEARNING
         PIPELINE                     PIPELINE
               |                         |
               v                         v
      feature_extraction            custom CNN
               |                         |
               v                         v
       feature vectors             predictions
               |
               v
       traditional_ml
               |
               +------------+
                            |
                            v
                        evaluation
                            |
                            v
                      FINAL RESULTS
```

## 9. Generated Artifacts

After a successful notebook execution, the following artifacts are generated.

### Feature Embeddings

Feature arrays are cached separately for each feature extractor:

```text
features/
├── resnet50/
├── efficientnet_b0/
└── vit_b_16/
```

Each extractor produces:

- `{train,val,test}_features.npy`
- `{train,val,test}_labels.npy`

### Model Outputs

```text
outputs/
├── traditional_validation_results.csv
├── final_test_comparison.csv
├── best_traditional_model.joblib
├── best_traditional_model_metadata.json
└── best_custom_cnn.pt
```

### Report Materials

```text
reports/
├── traditional_validation_results.csv
└── final_test_comparison.csv
```

## 10. Report Checklist

The final written report should cover:

1. Problem definition and binary label convention.
2. Dataset description and data-splitting strategy.
3. Exploratory Data Analysis (EDA).
4. Image preprocessing methodology.
5. The three pretrained feature extractors and their embedding dimensions.
6. The 3 × 3 traditional ML validation comparison.
7. The selected traditional ML configuration and validation-selected probability threshold.
8. Custom CNN architecture and training configuration.
9. Final held-out test comparison between the selected traditional model and CNN.
10. Confusion matrices and evaluation metrics.
11. Limitations and reproducibility details.

## 11. Links

- **Google Colab Notebook:** [Not available]
- **Project Repository:** [Not available]
- **Project Report:** [Not available]

## 12. Team Contributions
