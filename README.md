# 6g-noma-ml-prediction

Predicting power and data rate in a 6G NOMA network with five ML models: Random Forest, XGBoost, SVR, KNN and Stacking. Each model is judged on MAE, MSE and R², and on how fast it predicts.

CS-877 AI & ML project, NUST.

- NOMA (non-orthogonal multiple access): two users share the same time and frequency, and each gets a different share of the power
- Ergodic rate: a user's average data speed over many random changes in signal strength (fading)

## Main project and scenarios

- `main/` is the core project: what the brief asks for. One tower serves two users, and the models predict each user's power and rate.
- `scenarios/` is extra work beyond the brief:
  - **Hybrid** (`scenarios/hybrid`): a tower, a drone and a satellite. Each user connects to the platform with the best signal (lowest path loss). The models predict the power each platform uses and each user's rate.
  - **Real-time bus** (`scenarios/realtime_bus`): the hybrid network, with one user at home and one on a bus driving across the area. The hybrid models predict one time step at a time, to check if they are fast enough for live use (1 ms per step).

## Folder structure

```
.
├── common.py                # Shared setup: data loading, split, scaling, scoring, saved settings
├── run_all.py               # Runs every scenario's notebooks in order
├── requirements.txt
├── main/                    # Core project
│   ├── simulate.py          # Makes the dataset
│   ├── data/
│   ├── notebooks/           # 01_random_forest ... 06_final_comparison
│   └── results/             # Best settings saved by the notebooks
└── scenarios/               # Extra work beyond the brief
    ├── hybrid/              # Same layout as main
    └── realtime_bus/
        ├── simulate.py      # Makes the bus journey, using the hybrid network
        ├── data/
        └── notebooks/       # 01_realtime_demo
```

## How to run

1. Set up:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Make the datasets (hybrid before bus, because the bus reuses the hybrid network):
   ```bash
   python main/simulate.py
   python scenarios/hybrid/simulate.py
   python scenarios/realtime_bus/simulate.py
   ```
3. Run the notebooks, all at once or one scenario at a time (`main`, `hybrid` or `realtime_bus`):
   ```bash
   python run_all.py
   python run_all.py hybrid
   ```
   Inside a scenario the notebooks run in number order: the model notebooks save their best settings, then stacking and the final comparison use them. The bus notebook needs the hybrid notebooks to be run first.
   .
