"""
Real-time bus journey on the hybrid 6G NOMA network (CS-877 project)

- Same network as scenario 2: tower, drone and satellite, with the same constants and rules
- The network is imported from scenarios/hybrid/simulate.py, so nothing is copied
- Two users:
  - User 1 at home: stays at position 3, close to the tower
  - User 2 on a bus: drives from position 1 out to 50 and back
- 1,000 time steps. Each step is one row
- Fading changes every step, as it would for a moving user
- As the bus moves, user 2 switches between platforms (handover): tower, then drone, then satellite, and back
- The satellite's small random change in path loss is switched off here, so the bus switches platform once each way

Steps:
  1. Positions over time: home user fixed, bus user moving
  2. Run the hybrid network for every time step
  3. Count the steps on each platform and find the handovers

- Output: data/bus_journey.xlsx (next to this file), 1,000 rows
- The real-time notebook uses it to check how fast and how well each model predicts, one step at a time
"""
import importlib.util
from pathlib import Path

import numpy as np    # maths and random numbers
import pandas as pd   # tables, and saving to Excel

HERE = Path(__file__).resolve().parent

# Load the hybrid network from scenario 2
# - same platforms, path loss, budgets, noise and power rules
spec = importlib.util.spec_from_file_location("hybrid", HERE.parent / "hybrid" / "simulate.py")
hybrid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hybrid)

# Settings
SEED = hybrid.SEED          # same seed as scenario 2
N_STEPS = 1_000             # number of time steps in the journey
HOME_POS = 3.0              # user 1 at home, close to the tower
BUS_START, BUS_END = hybrid.D_MIN, hybrid.D_MAX   # the bus covers the whole area: 1 to 50

# Satellite path loss
# - in scenario 2 the satellite's path loss gets a small random change (about 0.5 dB) in every row
# - here it is switched off, so the satellite's path loss is the same at every step
# - with the random change, near the far edge the drone and satellite are so close that the bus user
#   would keep switching between them. Without it, the bus switches once each way
# - only for the bus. The hybrid dataset (scenario 2) keeps the random change
hybrid.SAT_PL_SPREAD = 0.0

# Single-user power rule
# - scenario 2 scales a lone user's power between the lowest and highest path loss each platform serves
# - those limits are taken from the hybrid dataset, so the bus journey follows exactly the same rule
hybrid_df = pd.read_excel(HERE.parent / "hybrid" / "data" / "hybrid_dataset.xlsx")
# - the file stores the serving platform as a name; turn it back into 0, 1, 2
for col in ["Serving_User1", "Serving_User2"]:
    hybrid_df[col] = hybrid_df[col].map({v: k for k, v in hybrid.PLATFORM_NAMES.items()})
pl_ranges = hybrid.single_user_ranges(
    np.concatenate([hybrid_df["Path_Loss_User1"], hybrid_df["Path_Loss_User2"]]),
    np.concatenate([hybrid_df["Serving_User1"], hybrid_df["Serving_User2"]]))

if __name__ == "__main__":
    rng = np.random.default_rng(SEED)

    # 1. Positions over time
    # - home user: the same position at every step
    # - bus user: out from 1 to 50 and back, slowing down smoothly at both ends (a cosine curve)
    t = np.arange(N_STEPS)
    d1 = np.full(N_STEPS, HOME_POS)
    d2 = BUS_START + (BUS_END - BUS_START) * (1 - np.cos(2 * np.pi * t / N_STEPS)) / 2

    # 2. Run the hybrid network, one row per time step
    # - fading is drawn fresh for every row, so it changes every step
    df, _ = hybrid.simulate(d1, d2, rng, pl_ranges=pl_ranges)
    df.insert(0, "Time_Step", t)

    # Save
    out_path = HERE / "data" / "bus_journey.xlsx"
    hybrid.save_table(df, out_path)
    print(df.shape, "saved to", out_path.name)

    # 3. Steps on each platform, and handovers
    names = {0: "tower", 1: "drone", 2: "satellite"}
    bus = df["Serving_User2"].map(names)
    print("Bus user, steps per platform:", bus.value_counts().to_dict())
    print("Home user, steps per platform:", df["Serving_User1"].map(names).value_counts().to_dict())
    # - a handover is a step where the serving platform is different from the step before
    changes = df.index[df["Serving_User2"].diff().fillna(0) != 0]
    print(f"Handovers for the bus user: {len(changes)}")
    for i in changes:
        print(f"  step {i}: {bus[i - 1]} -> {bus[i]}  (position {df.loc[i, 'User2_Position']:.1f})")
    hybrid.checks(df.drop(columns="Time_Step"))
