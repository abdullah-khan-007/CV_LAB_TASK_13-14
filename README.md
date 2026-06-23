# 🧠 Early Diagnosis of Parkinson's Disease
### Technique: PCA + Artificial Neural Network (ANN)

<p align="center">
  <img src="parkinsons_outputs/09_summary_dashboard.png" alt="Summary Dashboard" width="900"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Dataset-UCI%20Parkinsons-blueviolet" />
  <img src="https://img.shields.io/badge/Task-Binary%20Classification-green" />
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" />
</p>

---

## 📖 Overview

A complete machine learning pipeline for **non-invasive early detection of Parkinson's Disease** using voice recordings.

> A healthcare research institute uses voice recordings to detect early signs of Parkinson's Disease, dealing with hundreds of acoustic features per patient. The objective is to reduce data dimensionality and train an accurate neural network classifier for early, non-invasive diagnosis.

### Pipeline Summary

```
Raw Voice Features (22D)
        ↓
  StandardScaler
        ↓
  PCA  →  8 components  (retains ≥95% variance)
        ↓
  ANN Classifier  (8 → 128 → 64 → 32 → 1)
        ↓
  Diagnosis: Healthy / Parkinson's
```

---

## 📊 Results

| Metric | Value |
|---|---|
| **Test Accuracy** | 79.49% |
| **Precision** | 78.38% |
| **Recall (Sensitivity)** | 100.00% |
| **F1-Score** | 87.88% |
| **ROC AUC** | **0.9034** |
| **5-Fold CV Accuracy** | 83.08% ± 3.08% |

> ✅ **100% Recall** means no Parkinson's patient was missed — critical for medical screening.  
> ✅ **AUC = 0.90** indicates excellent discriminative ability.

---

## 🗂️ Dataset

**UCI Parkinson's Disease Dataset** — automatically downloaded from the UCI ML Repository.

- **Samples**: 195 patients (147 Parkinson's · 48 Healthy)
- **Features**: 22 acoustic measurements from voice recordings
- **Label**: `status` — 1 = Parkinson's, 0 = Healthy

### Key Features

| Feature Group | Examples |
|---|---|
| Fundamental frequency | `MDVP:Fo(Hz)`, `MDVP:Fhi(Hz)`, `MDVP:Flo(Hz)` |
| Jitter (frequency variation) | `MDVP:Jitter(%)`, `MDVP:RAP`, `MDVP:PPQ`, `Jitter:DDP` |
| Shimmer (amplitude variation) | `MDVP:Shimmer`, `Shimmer:APQ3`, `Shimmer:APQ5` |
| Noise ratios | `NHR`, `HNR` |
| Nonlinear dynamics | `RPDE`, `DFA`, `D2`, `PPE`, `spread1`, `spread2` |

---

## 🖼️ Output Visualizations

### 1. Feature Distributions (Healthy vs Parkinson's)
![Feature Distributions](parkinsons_outputs/01_feature_distributions.png)

### 2. Feature Correlation Matrix
![Correlation Heatmap](parkinsons_outputs/02_feature_correlation.png)

### 3. PCA Variance Explained
![PCA Variance](parkinsons_outputs/03_pca_variance.png)

### 4. 2D PCA Projection
![2D PCA](parkinsons_outputs/04_pca_2d_scatter.png)

### 5. 3D PCA Projection
![3D PCA](parkinsons_outputs/05_pca_3d_scatter.png)

### 6. ANN Training Curves
![Training Curves](parkinsons_outputs/06_training_curves.png)

### 7. Confusion Matrix
![Confusion Matrix](parkinsons_outputs/07_confusion_matrix.png)

### 8. ROC Curve
![ROC Curve](parkinsons_outputs/08_roc_curve.png)

---

## 📁 Project Structure

```
parkinsons_project/
├── parkinsons_pca_ann.py          # Main pipeline script
├── requirements.txt               # Python dependencies
├── README.md                      # This file
└── parkinsons_outputs/            # All generated outputs
    ├── parkinsons.data            # Real UCI dataset (auto-downloaded)
    ├── 01_feature_distributions.png
    ├── 02_feature_correlation.png
    ├── 03_pca_variance.png
    ├── 04_pca_2d_scatter.png
    ├── 05_pca_3d_scatter.png
    ├── 06_training_curves.png
    ├── 07_confusion_matrix.png
    ├── 08_roc_curve.png
    └── 09_summary_dashboard.png
```

---

## ⚙️ Model Architecture

### PCA (Dimensionality Reduction)
| Parameter | Value |
|---|---|
| Input features | 22 acoustic measurements |
| Variance threshold | 95% |
| Selected components | **8** (from 22) |
| Dimensionality reduction | **63.6%** fewer features |

### ANN (Neural Network Classifier)
| Layer | Units | Activation |
|---|---|---|
| Input | 8 (PCA components) | — |
| Hidden 1 | 128 | ReLU |
| Hidden 2 | 64 | ReLU |
| Hidden 3 | 32 | ReLU |
| Output | 1 | Sigmoid |

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 (adaptive) |
| Regularization (L2) | 0.001 |
| Early stopping | Yes (patience=25) |
| Max epochs | 600 |

---

## 🚀 Getting Started

### Installation

```bash
git clone https://github.com/zakariyashahid777-hue/parkinsons-pca-ann.git
cd parkinsons-pca-ann
pip install -r requirements.txt
```

### Run

```bash
python parkinsons_pca_ann.py
```

The script will:
1. **Auto-download** the real UCI Parkinson's dataset (falls back to synthetic if offline)
2. Run the **full PCA + ANN pipeline**
3. Save **9 output figures** to `parkinsons_outputs/`
4. Print a complete **evaluation report** to the console

### Expected Console Output

```
======================================================================
  PARKINSON'S DISEASE EARLY DIAGNOSIS  .  PCA + ANN Pipeline
======================================================================

[STEP 1]  Loading dataset ...
  [INFO]  Real UCI dataset loaded : 195 patients . 24 columns

[STEP 5]  Scaling features and applying PCA ...
  [INFO]  PCA components for >=95% variance: 8 / 22

[STEP 9]  Training ANN ...
  [INFO]  Architecture: Input(8) -> 128 -> 64 -> 32 -> Output(1)

[STEP 11] Evaluating model ...
  Accuracy             :  79.49%
  Recall (Sensitivity) : 100.00%
  ROC AUC              :  0.9034
  5-Fold CV Accuracy   : 83.08% +/- 3.08%
```

---

## 🧠 Why PCA + ANN?

**PCA** addresses the *curse of dimensionality*:
- Removes correlated/redundant acoustic features
- Reduces noise in the 22-dimensional feature space
- Speeds up ANN training significantly
- Retains 95%+ of discriminative information in just **8 components**

**ANN** handles non-linear decision boundaries:
- Voice biomarkers have complex non-linear relationships
- Deep networks learn hierarchical feature representations
- Robust to overfitting with L2 regularization and early stopping

---

## 📚 References

- Little, M. et al. (2008). *Suitability of Dysphonia Measurements for Telemonitoring of Parkinson's Disease.* IEEE Transactions on Biomedical Engineering.
- [UCI Parkinson's Dataset](https://archive.ics.uci.edu/ml/datasets/parkinsons)
- [scikit-learn MLPClassifier Docs](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">Built with Python · scikit-learn · Matplotlib · Seaborn</p>
