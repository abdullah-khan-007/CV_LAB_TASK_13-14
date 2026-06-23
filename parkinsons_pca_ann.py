"""
═══════════════════════════════════════════════════════════════════════════════
  Early Diagnosis of Parkinson's Disease
  Technique : PCA (Dimensionality Reduction) + ANN (Neural Network Classifier)
  Dataset   : UCI Parkinson's Voice Dataset
              195 patients . 22 acoustic features . binary label (status)
  Outputs   : 8 publication-quality figures + summary dashboard
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import warnings
import urllib.request

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                        # headless – no GUI needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D     # noqa: F401
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc,
    accuracy_score, f1_score, precision_score, recall_score,
)

warnings.filterwarnings('ignore')

# ─── Output directory ─────────────────────────────────────────────────────────
OUTPUT_DIR = 'parkinsons_outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Dark-mode colour palette (GitHub-dark inspired) ─────────────────────────
BG   = '#0d1117'
CARD = '#161b22'
EDGE = '#30363d'
FG   = '#e6edf3'
MUTED= '#8b949e'
GREEN= '#3fb950'
RED  = '#f85149'
BLUE = '#58a6ff'
PURP = '#d2a8ff'
YELL = '#e3b341'

plt.rcParams.update({
    'figure.facecolor' : BG,
    'axes.facecolor'   : CARD,
    'axes.edgecolor'   : EDGE,
    'axes.labelcolor'  : FG,
    'text.color'       : FG,
    'xtick.color'      : MUTED,
    'ytick.color'      : MUTED,
    'grid.color'       : EDGE,
    'grid.alpha'       : 0.6,
    'font.family'      : 'DejaVu Sans',
    'axes.grid'        : True,
    'axes.spines.top'  : False,
    'axes.spines.right': False,
})

def save(name: str) -> str:
    """Save current figure and close it."""
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor=plt.gcf().get_facecolor())
    print(f"  [SAVED] {path}")
    plt.close('all')
    return path


# ══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  PARKINSON'S DISEASE EARLY DIAGNOSIS  .  PCA + ANN Pipeline")
print("=" * 70)

# ─── STEP 1 . Load Dataset ────────────────────────────────────────────────────
print("\n[STEP 1]  Loading dataset …")

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "parkinsons/parkinsons.data"
)
DATA_PATH = os.path.join(OUTPUT_DIR, 'parkinsons.data')
REAL_DATA = False

try:
    urllib.request.urlretrieve(UCI_URL, DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    REAL_DATA = True
    print(f"  [INFO]  Real UCI dataset loaded : {df.shape[0]} patients . "
          f"{df.shape[1]} columns")
except Exception as exc:
    print(f"  [WARN]  Download failed ({exc}).")
    print("  [INFO]  Generating realistic synthetic dataset …")

if not REAL_DATA:
    np.random.seed(42)
    n_healthy, n_park = 48, 147

    FEAT = [
        'MDVP:Fo(Hz)',    'MDVP:Fhi(Hz)',    'MDVP:Flo(Hz)',
        'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)','MDVP:RAP',    'MDVP:PPQ',
        'Jitter:DDP',     'MDVP:Shimmer',    'MDVP:Shimmer(dB)',
        'Shimmer:APQ3',   'Shimmer:APQ5',    'MDVP:APQ',    'Shimmer:DDA',
        'NHR',            'HNR',             'RPDE',        'DFA',
        'spread1',        'spread2',         'D2',          'PPE',
    ]

    # Statistics approximate the real dataset
    PARK_MU  = np.array([145.2, 188.4,  75.0, 0.00662, 5.3e-5,  0.00340,
                          0.00368, 0.01020, 0.02971, 0.28250, 0.01565,
                          0.01982, 0.02461, 0.04693, 0.01486,  21.68,
                          0.498,   0.718,  -5.684,   0.226,   2.382,  0.208])
    PARK_SD  = np.array([61.3,  95.2,  39.8,  0.00546, 4.4e-5,  0.00286,
                          0.00305, 0.00857, 0.01963, 0.16600, 0.01098,
                          0.01297, 0.01783, 0.03289, 0.01506,   4.29,
                          0.103,   0.055,   1.090,   0.083,   0.382,  0.090])
    HEAL_MU  = np.array([181.9, 223.6, 145.2, 0.00280, 1.8e-5,  0.00136,
                          0.00159, 0.00408, 0.01270, 0.11000, 0.00665,
                          0.00794, 0.00999, 0.01996, 0.00615,  27.18,
                          0.442,   0.696,  -7.081,   0.160,   2.135,  0.131])
    HEAL_SD  = np.array([42.8,  58.2,  55.6,  0.00147, 1.0e-5,  0.00080,
                          0.00090, 0.00240, 0.00620, 0.06500, 0.00340,
                          0.00400, 0.00480, 0.01020, 0.00380,   3.86,
                          0.082,   0.041,   0.860,   0.062,   0.290,  0.055])

    X_raw = np.vstack([
        np.random.normal(PARK_MU,  PARK_SD,  (n_park,    22)),
        np.random.normal(HEAL_MU,  HEAL_SD,  (n_healthy, 22)),
    ])
    y_raw = np.array([1] * n_park + [0] * n_healthy)

    df = pd.DataFrame(X_raw, columns=FEAT)
    df.insert(0, 'name',   [f'patient_{i:03d}' for i in range(len(y_raw))])
    df['status'] = y_raw
    print(f"  [INFO]  Synthetic dataset created: {df.shape[0]} patients . "
          f"{df.shape[1]} columns")

# ─── STEP 2 . Extract Features & Labels ───────────────────────────────────────
print("\n[STEP 2]  Preparing features …")
FEAT_COLS = [c for c in df.columns if c not in ('name', 'status')]
X = df[FEAT_COLS].values
y = df['status'].values

n_park_total   = int(y.sum())
n_health_total = int((y == 0).sum())
print(f"  [INFO]  Features   : {X.shape[1]}")
print(f"  [INFO]  Samples    : {X.shape[0]}  "
      f"(Parkinson's: {n_park_total}  |  Healthy: {n_health_total})")

# ─── STEP 3 . Figure 1: Feature Distribution ──────────────────────────────────
print("\n[STEP 3]  Plotting feature distributions …")
n_feats   = len(FEAT_COLS)
n_cols_g  = 6
n_rows_g  = int(np.ceil(n_feats / n_cols_g))

fig, axes = plt.subplots(n_rows_g, n_cols_g,
                          figsize=(n_cols_g * 3.2, n_rows_g * 2.8))
fig.patch.set_facecolor(BG)
fig.suptitle("Acoustic Feature Distributions — Healthy vs Parkinson's",
             fontsize=14, fontweight='bold', color=FG, y=1.01)

axes_flat = axes.flatten()
for i, col in enumerate(FEAT_COLS):
    ax = axes_flat[i]
    ax.set_facecolor(CARD)
    vals_h = X[y == 0, i]
    vals_p = X[y == 1, i]
    ax.hist(vals_h, bins=15, color=GREEN, alpha=0.6, label='Healthy',     density=True)
    ax.hist(vals_p, bins=15, color=RED,   alpha=0.6, label="Parkinson's", density=True)
    ax.set_title(col, fontsize=7, color=FG)
    ax.tick_params(labelsize=6, colors=MUTED)
    ax.grid(True, alpha=0.3)

# Hide empty subplots
for j in range(i + 1, len(axes_flat)):
    axes_flat[j].set_visible(False)

# Shared legend
handles = [
    plt.Rectangle((0, 0), 1, 1, color=GREEN, alpha=0.7),
    plt.Rectangle((0, 0), 1, 1, color=RED,   alpha=0.7),
]
fig.legend(handles, ['Healthy', "Parkinson's"],
           loc='lower center', ncol=2, fontsize=10,
           facecolor=CARD, edgecolor=EDGE, labelcolor=FG,
           bbox_to_anchor=(0.5, -0.01))

plt.tight_layout()
save('01_feature_distributions.png')

# ─── STEP 4 . Figure 2: Correlation Heatmap ───────────────────────────────────
print("\n[STEP 4]  Plotting correlation heatmap …")
corr = pd.DataFrame(X, columns=FEAT_COLS).corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

fig, ax = plt.subplots(figsize=(14, 11))
fig.patch.set_facecolor(BG)
ax.set_facecolor(CARD)

sns.heatmap(corr, mask=mask, cmap='coolwarm', vmax=1, vmin=-1, center=0,
            square=True, linewidths=0.3, linecolor=EDGE,
            cbar_kws={'shrink': 0.8, 'label': 'Pearson r'},
            annot=False, ax=ax)
ax.set_title("Acoustic Feature Correlation Matrix",
             fontsize=14, fontweight='bold', color=FG, pad=15)
ax.tick_params(axis='x', rotation=45, labelsize=7, colors=MUTED)
ax.tick_params(axis='y', rotation=0,  labelsize=7, colors=MUTED)
plt.tight_layout()
save('02_feature_correlation.png')

# ─── STEP 5 . Scale + PCA ─────────────────────────────────────────────────────
print("\n[STEP 5]  Scaling features and applying PCA …")
scaler     = StandardScaler()
X_scaled   = scaler.fit_transform(X)

pca_full   = PCA()
pca_full.fit(X_scaled)
cumvar     = np.cumsum(pca_full.explained_variance_ratio_)
n_comp     = int(np.argmax(cumvar >= 0.95)) + 1
print(f"  [INFO]  PCA components for >=95 % variance: {n_comp} / {X.shape[1]}")

pca_final  = PCA(n_components=n_comp, random_state=42)
X_reduced  = pca_final.fit_transform(X_scaled)

# ─── STEP 6 . Figure 3: PCA Variance Explained ────────────────────────────────
print("\n[STEP 6]  Plotting PCA variance …")
evr    = pca_full.explained_variance_ratio_ * 100
n_show = min(15, len(evr))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor(BG)
fig.suptitle('PCA — Variance Explained', fontsize=14, fontweight='bold', color=FG)

ax1 = axes[0]
ax1.set_facecolor(CARD)
ax1.bar(range(1, n_show + 1), evr[:n_show], color=BLUE, alpha=0.6, edgecolor=EDGE)
ax1.bar(range(1, n_comp + 1), evr[:n_comp], color=PURP, alpha=0.9, edgecolor=EDGE,
        label=f'Selected ({n_comp} PCs)')
ax1.set_xlabel('Principal Component', color=FG)
ax1.set_ylabel('Explained Variance (%)', color=FG)
ax1.set_title('Per-Component Variance', color=FG)
ax1.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=FG)
ax1.set_xticks(range(1, n_show + 1))

ax2 = axes[1]
ax2.set_facecolor(CARD)
ax2.plot(range(1, n_show + 1), cumvar[:n_show] * 100,
         'o-', color=GREEN, linewidth=2, markersize=6)
ax2.fill_between(range(1, n_show + 1), cumvar[:n_show] * 100,
                 alpha=0.15, color=GREEN)
ax2.axhline(95,     color=YELL, linestyle='--', linewidth=1.5, label='95 % threshold')
ax2.axvline(n_comp, color=RED,  linestyle='--', linewidth=1.5,
            label=f'Selected n={n_comp}')
ax2.set_xlabel('Number of Components', color=FG)
ax2.set_ylabel('Cumulative Variance (%)', color=FG)
ax2.set_title('Cumulative Explained Variance', color=FG)
ax2.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=FG)
ax2.set_xticks(range(1, n_show + 1))
ax2.set_ylim(0, 105)

plt.tight_layout()
save('03_pca_variance.png')

# ─── STEP 7 . Figure 4: 2D PCA Scatter ───────────────────────────────────────
print("\n[STEP 7]  Plotting 2D PCA scatter …")
pca2   = PCA(n_components=2, random_state=42)
X_2d   = pca2.fit_transform(X_scaled)

fig, ax = plt.subplots(figsize=(10, 7))
fig.patch.set_facecolor(BG)
ax.set_facecolor(CARD)

for lbl, name, color, marker in [
    (0, 'Healthy',       GREEN, 'o'),
    (1, "Parkinson's",   RED,   '^'),
]:
    mask = y == lbl
    ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
               c=color, label=f'{name}  (n={mask.sum()})',
               s=65, alpha=0.85, edgecolors='white', linewidths=0.4, marker=marker)

ax.set_xlabel(f'PC1  ({pca2.explained_variance_ratio_[0]*100:.1f} % variance)', color=FG)
ax.set_ylabel(f'PC2  ({pca2.explained_variance_ratio_[1]*100:.1f} % variance)', color=FG)
ax.set_title("2D PCA Projection — Parkinson's vs Healthy",
             fontsize=13, fontweight='bold', color=FG)
ax.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=FG, fontsize=11)
plt.tight_layout()
save('04_pca_2d_scatter.png')

# ─── STEP 8 . Figure 5: 3D PCA Scatter ───────────────────────────────────────
print("\n[STEP 8]  Plotting 3D PCA scatter …")
pca3   = PCA(n_components=3, random_state=42)
X_3d   = pca3.fit_transform(X_scaled)

fig    = plt.figure(figsize=(12, 8))
fig.patch.set_facecolor(BG)
ax3d   = fig.add_subplot(111, projection='3d')
ax3d.set_facecolor(CARD)

for lbl, name, color, marker in [
    (0, 'Healthy',       GREEN, 'o'),
    (1, "Parkinson's",   RED,   '^'),
]:
    mask = y == lbl
    ax3d.scatter(X_3d[mask, 0], X_3d[mask, 1], X_3d[mask, 2],
                 c=color, label=name, s=50, alpha=0.85, marker=marker)

ax3d.set_xlabel(f'PC1 ({pca3.explained_variance_ratio_[0]*100:.1f}%)',
                color=FG, labelpad=8)
ax3d.set_ylabel(f'PC2 ({pca3.explained_variance_ratio_[1]*100:.1f}%)',
                color=FG, labelpad=8)
ax3d.set_zlabel(f'PC3 ({pca3.explained_variance_ratio_[2]*100:.1f}%)',
                color=FG, labelpad=8)
ax3d.set_title("3D PCA Projection — Parkinson's Disease Detection",
               fontsize=13, fontweight='bold', color=FG, pad=20)
ax3d.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=FG, fontsize=11)
ax3d.tick_params(colors=MUTED, labelsize=8)
ax3d.view_init(elev=22, azim=50)
plt.tight_layout()
save('05_pca_3d_scatter.png')

# ─── STEP 9 . Train ANN ───────────────────────────────────────────────────────
print("\n[STEP 9]  Training ANN …")
X_train, X_test, y_train, y_test = train_test_split(
    X_reduced, y, test_size=0.20, random_state=42, stratify=y)

print(f"  [INFO]  Train: {len(y_train)}  |  Test: {len(y_test)}")
print(f"  [INFO]  Architecture: Input({n_comp}) -> 128 -> 64 -> 32 -> Output(1)")

ann = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    alpha=1e-3,
    learning_rate_init=1e-3,
    learning_rate='adaptive',
    max_iter=600,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=25,
    verbose=False,
)
ann.fit(X_train, y_train)

print(f"  [INFO]  Stopped at epoch            : {ann.n_iter_}")
print(f"  [INFO]  Best validation score        : {ann.best_validation_score_:.4f}")

# ─── STEP 10 . Figure 6: Training Curves ─────────────────────────────────────
print("\n[STEP 10] Plotting training curves …")
has_val_scores = hasattr(ann, 'validation_scores_')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor(BG)
fig.suptitle('ANN Training Curves', fontsize=14, fontweight='bold', color=FG)

# Loss
ax = axes[0]
ax.set_facecolor(CARD)
ax.plot(ann.loss_curve_, color=RED, linewidth=2, label='Training Loss')
if has_val_scores:
    val_loss = [1 - v for v in ann.validation_scores_]
    ax.plot(val_loss, color=BLUE, linewidth=2, linestyle='--', label='Validation Loss')
ax.set_xlabel('Epoch', color=FG)
ax.set_ylabel('Cross-Entropy Loss', color=FG)
ax.set_title('Loss Curve', color=FG)
ax.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=FG)

# Accuracy
ax2 = axes[1]
ax2.set_facecolor(CARD)
if has_val_scores:
    val_acc = [v * 100 for v in ann.validation_scores_]
    ax2.plot(val_acc, color=GREEN, linewidth=2, label='Validation Accuracy')
    best_acc = max(ann.validation_scores_) * 100
    ax2.axhline(best_acc, color=YELL, linestyle='--', linewidth=1.5,
                label=f'Best: {best_acc:.1f}%')
    ax2.fill_between(range(len(val_acc)), val_acc, alpha=0.12, color=GREEN)
ax2.set_xlabel('Epoch', color=FG)
ax2.set_ylabel('Accuracy (%)', color=FG)
ax2.set_title('Validation Accuracy', color=FG)
ax2.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=FG)

plt.tight_layout()
save('06_training_curves.png')

# ─── STEP 11 . Evaluate ───────────────────────────────────────────────────────
print("\n[STEP 11] Evaluating model …")
y_pred      = ann.predict(X_test)
y_pred_prob = ann.predict_proba(X_test)[:, 1]

acc  = accuracy_score(y_test,  y_pred)
f1   = f1_score(y_test,        y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test,    y_pred)

fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc     = auc(fpr, tpr)

# Cross-validation
cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(ann, X_reduced, y, cv=cv, scoring='accuracy')

print(f"\n  {'─'*44}")
print(f"  {'Metric':<20} {'Value':>10}")
print(f"  {'─'*44}")
print(f"  {'Accuracy':<20} {acc*100:>9.2f}%")
print(f"  {'Precision':<20} {prec*100:>9.2f}%")
print(f"  {'Recall (Sensitivity)':<20} {rec*100:>9.2f}%")
print(f"  {'F1-Score':<20} {f1*100:>9.2f}%")
print(f"  {'ROC AUC':<20} {roc_auc:>10.4f}")
print(f"  {'5-Fold CV Accuracy':<20} {cv_scores.mean()*100:>7.2f}% +/- {cv_scores.std()*100:.2f}%")
print(f"  {'─'*44}")
report = classification_report(y_test, y_pred, target_names=['Healthy', "Parkinson's"])
print(f"\n{report}")

# ─── STEP 12 . Figure 7: Confusion Matrix ─────────────────────────────────────
print("\n[STEP 12] Plotting confusion matrix …")
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(7, 6))
fig.patch.set_facecolor(BG)
ax.set_facecolor(CARD)

cmap = sns.light_palette(BLUE, as_cmap=True)
sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
            xticklabels=['Healthy', "Parkinson's"],
            yticklabels=['Healthy', "Parkinson's"],
            linewidths=2, linecolor=BG, ax=ax,
            annot_kws={'size': 22, 'weight': 'bold', 'color': FG})
ax.set_xlabel('Predicted Label', color=FG, fontsize=12, labelpad=10)
ax.set_ylabel('True Label',      color=FG, fontsize=12, labelpad=10)
ax.set_title("Confusion Matrix — ANN Classifier",
             fontsize=13, fontweight='bold', color=FG, pad=15)
ax.tick_params(colors=FG, labelsize=11)
plt.tight_layout()
save('07_confusion_matrix.png')

# ─── STEP 13 . Figure 8: ROC Curve ────────────────────────────────────────────
print("\n[STEP 13] Plotting ROC curve …")
fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor(BG)
ax.set_facecolor(CARD)

ax.plot(fpr, tpr, color=BLUE, linewidth=2.5,
        label=f'ANN  (AUC = {roc_auc:.4f})')
ax.fill_between(fpr, tpr, alpha=0.15, color=BLUE)
ax.plot([0, 1], [0, 1], color=MUTED, linestyle='--',
        linewidth=1.5, label='Random Baseline')
ax.set_xlabel('False Positive Rate (1 − Specificity)', color=FG, fontsize=12)
ax.set_ylabel('True Positive Rate (Sensitivity)',      color=FG, fontsize=12)
ax.set_title("ROC Curve — Parkinson's Disease Detection",
             fontsize=13, fontweight='bold', color=FG)
ax.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=FG, fontsize=11)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
plt.tight_layout()
save('08_roc_curve.png')

# ─── STEP 14 . Figure 9: Summary Dashboard ────────────────────────────────────
print("\n[STEP 14] Building summary dashboard …")

fig = plt.figure(figsize=(20, 11))
fig.patch.set_facecolor(BG)
fig.suptitle(
    "Parkinson's Disease Early Diagnosis  .  PCA + ANN Dashboard",
    fontsize=17, fontweight='bold', color=FG, y=0.99,
)

gs = gridspec.GridSpec(3, 4, figure=fig,
                       hspace=0.52, wspace=0.38,
                       top=0.93, bottom=0.06)

# ── Row 0: KPI cards ─────────────────────────────────────────────────────────
kpis = [
    ('Accuracy',       f'{acc*100:.1f}%',   BLUE),
    ('Precision',      f'{prec*100:.1f}%',  GREEN),
    ('Recall',         f'{rec*100:.1f}%',   YELL),
    ('AUC Score',      f'{roc_auc:.3f}',    PURP),
]
for col_idx, (title, value, color) in enumerate(kpis):
    ax_k = fig.add_subplot(gs[0, col_idx])
    ax_k.set_facecolor(CARD)
    ax_k.axis('off')
    for spine in ax_k.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(color)
        spine.set_linewidth(2.5)
    ax_k.text(0.5, 0.60, value,  ha='center', va='center',
              fontsize=32, fontweight='bold', color=color,  transform=ax_k.transAxes)
    ax_k.text(0.5, 0.22, title,  ha='center', va='center',
              fontsize=12, color=MUTED, transform=ax_k.transAxes)

# ── Row 1: 2D PCA | Confusion Matrix ─────────────────────────────────────────
ax_pca = fig.add_subplot(gs[1, :2])
ax_pca.set_facecolor(CARD)
for lbl, name, color, marker in [(0, 'Healthy', GREEN, 'o'), (1, "PD", RED, '^')]:
    m = y == lbl
    ax_pca.scatter(X_2d[m, 0], X_2d[m, 1], c=color, label=name,
                   s=28, alpha=0.75, marker=marker)
ax_pca.set_title('2D PCA Projection', color=FG, fontsize=11, fontweight='bold')
ax_pca.set_xlabel(f'PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)', color=FG, fontsize=9)
ax_pca.set_ylabel(f'PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)', color=FG, fontsize=9)
ax_pca.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=FG, fontsize=9)

ax_cm = fig.add_subplot(gs[1, 2:])
ax_cm.set_facecolor(CARD)
cmap_d = sns.light_palette(BLUE, as_cmap=True)
sns.heatmap(cm, annot=True, fmt='d', cmap=cmap_d,
            xticklabels=['Healthy', 'PD'], yticklabels=['Healthy', 'PD'],
            linewidths=1.5, linecolor=BG, ax=ax_cm,
            annot_kws={'size': 18, 'weight': 'bold', 'color': FG},
            cbar=False)
ax_cm.set_title('Confusion Matrix', color=FG, fontsize=11, fontweight='bold')
ax_cm.tick_params(colors=FG, labelsize=10)
ax_cm.set_xlabel('Predicted', color=FG, fontsize=9)
ax_cm.set_ylabel('True',      color=FG, fontsize=9)

# ── Row 2: ROC | Loss curve | CV bar ─────────────────────────────────────────
ax_roc = fig.add_subplot(gs[2, 0:2])
ax_roc.set_facecolor(CARD)
ax_roc.plot(fpr, tpr, color=BLUE, linewidth=2)
ax_roc.fill_between(fpr, tpr, alpha=0.18, color=BLUE)
ax_roc.plot([0, 1], [0, 1], color=MUTED, linestyle='--', linewidth=1)
ax_roc.set_title(f'ROC  (AUC = {roc_auc:.3f})', color=FG, fontsize=11, fontweight='bold')
ax_roc.set_xlabel('FPR', color=FG, fontsize=9)
ax_roc.set_ylabel('TPR', color=FG, fontsize=9)

ax_loss = fig.add_subplot(gs[2, 2])
ax_loss.set_facecolor(CARD)
ax_loss.plot(ann.loss_curve_, color=RED, linewidth=2)
ax_loss.set_title('Training Loss', color=FG, fontsize=11, fontweight='bold')
ax_loss.set_xlabel('Epoch', color=FG, fontsize=9)
ax_loss.set_ylabel('Loss',  color=FG, fontsize=9)

ax_cv = fig.add_subplot(gs[2, 3])
ax_cv.set_facecolor(CARD)
folds  = [f'Fold {i+1}' for i in range(len(cv_scores))]
colors = [GREEN if s > cv_scores.mean() else BLUE for s in cv_scores]
bars   = ax_cv.bar(folds, cv_scores * 100, color=colors, alpha=0.85, edgecolor=EDGE)
ax_cv.axhline(cv_scores.mean() * 100, color=YELL, linestyle='--', linewidth=1.5,
              label=f'Mean={cv_scores.mean()*100:.1f}%')
ax_cv.set_title('5-Fold CV Accuracy', color=FG, fontsize=11, fontweight='bold')
ax_cv.set_ylabel('Accuracy (%)', color=FG, fontsize=9)
ax_cv.tick_params(axis='x', labelsize=8, colors=MUTED)
ax_cv.set_ylim(60, 105)
ax_cv.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=FG, fontsize=8)

save('09_summary_dashboard.png')

# ─── Final Summary ────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print(f"  [DONE]  All outputs saved to: {OUTPUT_DIR}/")
print(f"{'='*70}")
print(f"\n  Generated files:")
for fname in sorted(os.listdir(OUTPUT_DIR)):
    fpath  = os.path.join(OUTPUT_DIR, fname)
    fsize  = os.path.getsize(fpath)
    unit   = 'KB' if fsize < 1_048_576 else 'MB'
    fsize_ = fsize // 1024 if fsize < 1_048_576 else fsize // 1_048_576
    print(f"    • {fname:<45} ({fsize_:>4} {unit})")

print(f"\n  Model Summary:")
print(f"    Dataset source  : {'Real UCI' if REAL_DATA else 'Synthetic (UCI-mimicking)'}")
print(f"    Features (raw)  : {X.shape[1]}")
print(f"    PCA components  : {n_comp}  (>=95% variance retained)")
print(f"    ANN architecture: {n_comp} -> 128 -> 64 -> 32 -> 1")
print(f"    Train / Test    : {len(y_train)} / {len(y_test)}")
print(f"    Test Accuracy   : {acc*100:.2f}%")
print(f"    ROC AUC         : {roc_auc:.4f}")
print(f"    5-Fold CV       : {cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%")
