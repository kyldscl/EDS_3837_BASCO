# ADAS-EV Machine Learning Pipeline
> Sensor, telemetry & environmental data for ML-based driving assistance in Electric Vehicles  
> Dataset: https://www.kaggle.com/datasets/ziya07/adas-ev-dataset

---

## Project Structure

```
adas_ev_ml/
├── main.py                  ← Entry point – runs the full pipeline
├── requirements.txt
├── src/
│   ├── ingestion.py         ← Module 1: Data loading (Kaggle / local / synthetic)
│   ├── cleaning.py          ← Module 2: Type repair, dedup, imputation, clipping
│   ├── analysis.py          ← Module 3: Descriptive, distribution, correlation, comparison
│   ├── visualization.py     ← Module 4: 4 static + 2 animated charts
│   └── model.py             ← Module 5: Random Forest classifier, evaluation
├── data/                    ← Kaggle CSV lands here
└── outputs/                 ← All charts and GIFs saved here
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2a. With Kaggle credentials (downloads real data automatically)

**Option A – kaggle.json file**
```bash
# Place your kaggle.json at ~/.kaggle/kaggle.json
# Download from: https://www.kaggle.com/settings → API → Create New Token
mkdir -p ~/.kaggle
cp /path/to/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

**Option B – Environment variables**
```bash
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_api_key
```

### 2b. Without Kaggle credentials
The pipeline automatically generates a realistic 5,000-row synthetic
ADAS-EV dataset with injected missing values, duplicates, and corruptions —
so every cleaning and analysis step still works.

### 3. Run
```bash
python main.py
```

---

## Pipeline Steps

| Step | Module | What it does |
|------|--------|-------------|
| 1 | `ingestion.py` | Kaggle API → local CSV → synthetic fallback |
| 2 | `cleaning.py`  | Dtype repair · dedup · median imputation · physical-range clipping |
| 3 | `analysis.py`  | NumPy descriptive stats · skewness/IQR · Pearson correlation · group comparisons |
| 4 | `visualization.py` | Histograms · Boxplots · Heatmap · Scatter + 2 Matplotlib animations |
| 5 | `model.py`     | Random Forest classifier · 5-fold CV · confusion matrix · feature importance |

---

## Outputs

All files are written to `outputs/`:

| File | Type | Description |
|------|------|-------------|
| `static_01_histograms.png` | Static | Sensor value distributions with KDE overlays |
| `static_02_boxplots.png`   | Static | Signal spread by driving mode (Normal/Sport/Eco) |
| `static_03_heatmap.png`    | Static | Pearson correlation matrix of all sensor channels |
| `static_04_scatter.png`    | Static | Speed vs Torque coloured by ADAS alert level |
| `anim_01_speed_soc.gif`    | **Animated** | Real-time speed & battery SOC streaming animation |
| `anim_02_alert_distribution.gif` | **Animated** | Rolling-window ADAS alert level bar chart |
| `model_01_confusion_matrix.png` | ML | Test-set confusion matrix |
| `model_02_feature_importance.png` | ML | Gini importance ranking of sensor features |

---

## Engineering Notes

### Why Random Forest?
- Handles mixed-scale ADAS sensor data without manual normalisation.
- Provides built-in feature importance (interpretable for safety-critical systems).
- Robust to the class imbalance typical in ADAS datasets (rare critical events).

### NumPy Compliance
All mean, median, std, variance, and correlation computations use `np.mean`,
`np.median`, `np.std`, `np.var`, and `np.corrcoef` directly — not pandas wrappers.

### Error Handling
Every I/O operation, dtype coercion, and visualisation step is wrapped in
`try-except` blocks so the pipeline never crashes on partial or corrupted data.
