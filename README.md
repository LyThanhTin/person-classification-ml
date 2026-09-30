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
This project fulfills the requirements of the section named "Machine Learning with Image Data". The core objectives are:
* Performing Exploratory Data Analysis (EDA) on the COCO2017-10k dataset.
* Building a mandatory traditional machine learning pipeline that extracts modern deep learning features (ResNet, EfficientNet, ViT) and saves them as `.npy` or `.h5` files.
* Training traditional classifiers (Logistic Regression, SVM, Random Forest) on the extracted features.
* Implementing an optional end-to-end Deep Learning pipeline to compare performance metrics against the traditional approach.

## 5. Execution Guidelines
1. Open the `notebooks/main.ipynb` file in Google Colab.
2. Data downloading is fully automated. The dataset (`benjamintli/coco2017-10k`) will be fetched directly from Hugging Face into the Colab environment without requiring personal cloud drive mounting.
3. Install the required dependencies using the first cell in the notebook: `pip install -r requirements.txt`.
4. Navigate to **Runtime -> Run all** to execute the complete pipeline sequentially without errors.

## 6. Project Structure
* `notebooks/`: Contains `main.ipynb` for full pipeline execution.
* `modules/`: Contains supporting Python scripts (`data_loader.py`, `preprocessing.py`, `feature_extraction.py`, `traditional_ml.py`, `deep_learning.py`, `evaluation.py`).
* `features/`: Stores extracted feature embeddings in `.npy` format.
* `reports/`: Contains the final `report.pdf` and teamwork evidence.
* `project flow/`

                         DATASET
                            │
                            ▼
                    ┌───────────────┐
                    │  data_loader  │
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │ preprocessing │
                    └───────┬───────┘
                            │
                 ┌──────────┴──────────┐
                 │                     │
                 ▼                     ▼
            TRADITIONAL           DEEP LEARNING
             PIPELINE               PIPELINE
                 │                     │
                 ▼                     ▼
       feature_extraction       deep_learning
                 │                     │
                 ▼                     │
          feature vectors              │
                 │                     │
                 ▼                     │
        traditional_ml                 │
                 │                     │
                 └──────────┬──────────┘
                            ▼
                       evaluation
                            │
                            ▼
                       FINAL RESULTS

## 7. Links
* **Google Colab Notebook:** 
* **Project Report:**