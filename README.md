# 🩸 Blood Cancer Classification using YOLOv8

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![YOLOv8](https://img.shields.io/badge/Model-YOLOv8-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview
This project utilizes the **YOLOv8 (You Only Look Once)** deep learning architecture to classify blood cell images into two categories:
1.  **ALL (Acute Lymphoblastic Leukemia):** Cancerous cells.
2.  **HEM (Hematopoiesis):** Normal/Healthy cells.

The system employs **Transfer Learning** with a CSPDarknet backbone to achieve high accuracy with efficient training times. It includes a complete pipeline for automated data splitting, augmentation, and performance evaluation.

## 🚀 Features
* **Automated Dataset Split:** Automatically divides data into Train (70%), Validation (20%), and Test (10%).
* **Data Augmentation:** Implements rotation, scaling, and flipping to prevent overfitting.
* **Model:** Uses `yolov8n-cls` (Nano) for lightweight and fast inference.
* **Analytics:** Generates Loss & Accuracy curves and Confusion Matrices automatically.

## 🛠️ Installation

1.  **Clone the Repository**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/blood-cancer-classification.git](https://github.com/YOUR_USERNAME/blood-cancer-classification.git)
    cd blood-cancer-classification
    ```

2.  **Install Dependencies**
    ```bash
    pip install ultralytics split-folders matplotlib pandas opencv-python
    ```

## 📂 Dataset Setup
**Crucial Step:** You must arrange your data locally before running the script.

1.  Create a folder named `raw_blood_cells_dataset` in the root directory.
2.  Inside it, create two subfolders: `all` and `hem`.
3.  Paste your images into the respective folders.

Structure:
```text
blood-cancer-classification/
├── raw_blood_cells_dataset/
│   ├── all/   (Put cancer images here)
│   └── hem/   (Put healthy images here)
├── train_blood_cancer.py
└── ...

🏃‍♂️ Usage
Run the main training script. It will handle the splitting, training, and evaluation in one go.

Bash

python train_blood_cancer.py
📊 Results & Evaluation
After training, the model outputs will be saved in the Blood_Cancer_Project/ directory.

Metrics
Top-1 Accuracy: (Will be displayed in terminal)

Loss Curves: Saved as custom_accuracy_plot.png

Example Output
Plaintext

✅ Dataset split successfully.
🚀 Starting Training...
...
🏆 FINAL TEST ACCURACY: 98.5%
👨‍💻 Author
Anirban Final Year B.Tech, Electronics and Instrumentation Engineering

Note: This project is for educational and research purposes only.