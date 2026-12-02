# 6g-noma-ml-prediction

Predicting power allocation and ergodic rate in a 6G NOMA (Non-Orthogonal Multiple Access) network using Random Forest, XGBoost, SVR, KNN and Stacking, comparing the models on both prediction accuracy and inference latency.

CS-877 AI & ML project, NUST.

## Folder structure

```
.
├── data/                       # Datasets
│   └── sample_dataset.xlsx     # Synthetic 6G NOMA dataset with all system parameters
├── notebooks/                  # Jupyter notebooks for EDA, training and evaluation
├── report/                     # Project report and figures
├── ai ml project overview.png  # Project overview diagram
├── requirements.txt            # Python dependencies
└── LICENSE
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
