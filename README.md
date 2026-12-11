# AI-Based Detection and Classification of AI-Generated Images for Image Authenticity Verification

A computer vision and deep learning pipeline for detecting synthetic media and verifying image authenticity using the **CIFAKE** dataset. The system benchmarks classical frequency-domain machine learning models against fine-tuned deep neural networks (**ResNet18**) and integrates **Grad-CAM** explainability behind an interactive web interface.

---

## Project Overview

With the rapid adoption of generative diffusion models (such as Stable Diffusion and Midjourney), distinguishing authentic photographs from AI-generated visuals has become critical for digital forensics and media integrity. This repository implements an end-to-end binary classification pipeline (`REAL` vs. `FAKE`) with visual artifact localization.

### Dataset: CIFAKE
* **Total Images:** 120,000 ($32 \times 32$ RGB pixels)
* **Training Split:** 100,000 images (50,000 `REAL`, 50,000 `FAKE`)
* **Testing Split:** 20,000 images (10,000 `REAL`, 10,000 `FAKE`)
* **Composition:** Real images sourced from CIFAR-10; synthetic counterparts generated using Stable Diffusion v1.4 across matching object classes.

---

## Repository Structure

```text
cifake-ai-detection/
├── data/
│   ├── raw/                   # CIFAKE train/test directories (git-ignored)
│   │   ├── train/
│   │   │   ├── REAL/
│   │   │   └── FAKE/
│   │   └── test/
│   │       ├── REAL/
│   │       └── FAKE/
│   └── processed/             # Extracted FFT/color features (git-ignored)
├── notebooks/                 # Exploratory data analysis & prototyping
│   ├── 01_eda_and_fft_analysis.ipynb
│   ├── 02_baseline_ml_models.ipynb
│   └── 03_resnet18_training.ipynb
├── src/                       # Modular pipeline source code
│   ├── __init__.py
│   ├── dataset.py             # PyTorch DataLoaders and image transformations
│   ├── features.py            # FFT, DCT, and spatial feature extractors
│   ├── models.py              # Custom CNN and ResNet18 architectures
│   ├── explainability.py      # Grad-CAM heatmap generation
│   └── utils.py               # Evaluation metrics and plotting helpers
├── saved_models/              # Trained checkpoints (.pth, .pkl) (git-ignored)
├── app/                       # Interactive Streamlit/Gradio web demo
│   ├── app.py
│   └── static/
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/cifake-ai-detection.git
cd cifake-ai-detection
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Download & Extract the Dataset
Download the **CIFAKE** dataset from Kaggle and extract it into `data/raw/` so that the directory layout matches:
```text
data/raw/train/REAL/
data/raw/train/FAKE/
data/raw/test/REAL/
data/raw/test/FAKE/
```

---

## Usage

### 1. Train Baseline Models (Classical ML)
Extracts frequency-domain (2D Fast Fourier Transform) and color histogram features to train Logistic Regression, Random Forest, and SVM benchmarks:
```bash
python src/features.py
```

### 2. Train Deep Learning Classifier (ResNet18)
Fine-tunes a pre-trained ResNet18 backbone on CIFAKE and saves the best checkpoint to `saved_models/best_resnet18_cifake.pth`:
```bash
python src/models.py --epochs 10 --batch-size 64
```

### 3. Launch the Interactive Web Demo
Starts the local web interface for uploading images, viewing `REAL` vs. `FAKE` confidence scores, and inspecting Grad-CAM artifact heatmaps:
```bash
streamlit run app/app.py
```

---

## Methodology & Pipeline

1. **Preprocessing & Feature Extraction:** Images are normalized and analyzed in both spatial (RGB color distributions) and frequency domains (2D FFT magnitude spectra) to expose upsampling grid artifacts left by diffusion decoders.
2. **Model Benchmarking:** Classical ML classifiers establish a performance floor before training a custom 4-layer CNN and fine-tuning a pre-trained **ResNet18** backbone.
3. **Explainable AI (Grad-CAM):** Gradient-weighted Class Activation Mapping highlights high-importance pixel regions in the final convolutional block to interpret why an image is flagged as synthetic.

---

## Evaluation Metrics

Models are evaluated on the held-out 20,000-image CIFAKE test split using:
* **Accuracy**
* **Precision, Recall & F1-Score**
* **ROC-AUC Score & Confusion Matrix**

| Model | Feature Domain | Test Accuracy | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: |
| Logistic Regression | FFT + Color Histograms | *TBD* | *TBD* | *TBD* |
| Random Forest | FFT + Color Histograms | *TBD* | *TBD* | *TBD* |
| Custom 4-Layer CNN | Spatial RGB | *TBD* | *TBD* | *TBD* |
| **ResNet18 (Fine-Tuned)** | **Spatial RGB** | ***TBD*** | ***TBD*** | ***TBD*** |

---

## Team Roles & Responsibilities

| Member | Role | Core Deliverables |
| :--- | :--- | :--- |
| **Member 1** | Data Lead & Baseline ML | Dataset loaders, FFT/spatial feature extraction, classical ML benchmark metrics |
| **Member 2** | Deep Learning Lead | Custom CNN baseline, ResNet18 fine-tuning, training loss/accuracy curves |
| **Member 3** | Explainability & UI Lead | Grad-CAM visual heatmaps, Streamlit/Gradio web interface, presentation & docs |

---

## Roadmap

- [x] Repository setup and dataset ingestion pipeline
- [x] Classical ML baselines (FFT + Random Forest / SVM)
- [x] Deep transfer learning classifier (ResNet18)
- [x] Grad-CAM explainability and interactive prototype UI
- [ ] Cross-dataset generalization testing on high-resolution images (FFHQ, Midjourney)
- [ ] Vision Transformer (ViT) architecture comparison
