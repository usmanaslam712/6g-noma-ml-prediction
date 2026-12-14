"""
Dataset simulation for a 6G downlink NOMA network (CS-877 project)

- One base station sends data to two users at the same time, on the same frequency
- This is NOMA (non-orthogonal multiple access): the two signals are mixed,
  and each user gets a different share of the power
- Each row of the table is one scenario

Steps for each row:
  1. Place the two users at random distances from the base station
  2. Path loss: how much each signal weakens over that distance
  3. Fading: a random change in signal strength
  4. Channel gain: path loss and fading together
  5. Power split: the weaker user gets more power
  6. Ergodic rate: each user's average data speed

- Output: data/noma_dataset.xlsx (next to this file), 10,000 rows
- The ML notebooks use it to predict each user's power and rate
"""
from pathlib import Path

import numpy as np    # maths and random numbers
import pandas as pd   # tables, and saving to Excel

# Settings
SEED = 42                  # fixed seed: the same dataset comes out every run
N_ROWS = 10_000            # number of scenarios (rows)
N_FADING = 500             # fading values averaged for each rate
P_TOTAL = 40.0             # total base station power, same as the course sample file
NOISE = 1e-9               # noise power, same as the course sample file
D_MIN, D_MAX = 1.0, 30.0   # closest and furthest a user can be from the base station
PL_A, PL_B = 38.3, 66.2    # path loss formula numbers, fitted to the sample file
A_MIN, A_MAX = 0.5, 0.9    # the weaker user gets between 50% and 90% of the power

# random number generator, fixed by the seed
rng = np.random.default_rng(SEED)

# 1. User distances
# - each user gets a random distance between D_MIN and D_MAX, in every row
d1 = rng.uniform(D_MIN, D_MAX, N_ROWS)
d2 = rng.uniform(D_MIN, D_MAX, N_ROWS)

# 2. Path loss
# - the signal gets weaker the further it travels
# - path loss = how much weaker it gets. Further away = more loss
# - measured in dB, which keeps very big and very small numbers easy to read
pl1 = PL_A * np.log10(d1) + PL_B
pl2 = PL_A * np.log10(d2) + PL_B
# - change dB back to a normal number: how much of the signal is left
# - this is each user's signal strength from distance alone
beta1 = 10 ** (-pl1 / 10)
beta2 = 10 ** (-pl2 / 10)

# 3. Small-scale fading
# - the signal bounces off buildings and objects on the way
# - so the signal strength goes up and down randomly, even if the user doesn't move
# - this is called fading. We use Rayleigh fading, the usual way to model it
# - one random value per user in each row
h1 = rng.exponential(1.0, N_ROWS)
h2 = rng.exponential(1.0, N_ROWS)

# 4. Channel gain
# - channel gain = how strong the signal is when it reaches the user
# - it combines both effects: distance (path loss) and the random ups and downs (fading)
# - channel gain = fading x distance effect
g1 = h1 * beta1
g2 = h2 * beta2

# 5. Power split
# - both users share the same total power (40)
# - the user with the weaker signal gets more power, so it can still hear its own message
# - "weaker" means further away. We use distance only, not fading
user1_weak = beta1 < beta2                       # True when user 1 is the weaker user
b_strong = np.where(user1_weak, beta2, beta1)    # signal strength of the stronger user
b_weak = np.where(user1_weak, beta1, beta2)      # signal strength of the weaker user
# - gap: how different the two users are, 0 = equal, 1 = very different
gap = (b_strong - b_weak) / (b_strong + b_weak)
# - bigger gap = more power for the weaker user (between 50% and 90%)
a_weak = A_MIN + (A_MAX - A_MIN) * gap
# - turn weaker/stronger shares into user 1 and user 2 shares, which add up to 1
a1 = np.where(user1_weak, a_weak, 1 - a_weak)
a2 = 1 - a1

# 6. Ergodic rate
# - rate = how fast a user can get data
# - fading changes all the time, so the speed changes too
# - ergodic rate = the average speed: keep the distances fixed, try 500 fading values,
#   work out the speed for each one, then take the average

# - 500 new fading values per row, each times that user's distance effect
H1 = rng.exponential(1.0, (N_ROWS, N_FADING)) * beta1[:, None]
H2 = rng.exponential(1.0, (N_ROWS, N_FADING)) * beta2[:, None]
# - each user's power, repeated so it lines up with the 500 fading values
P1 = (a1 * P_TOTAL)[:, None]
P2 = (a2 * P_TOTAL)[:, None]
w1 = user1_weak[:, None]   # which user is weaker, repeated the same way

# - speed = log2(1 + signal / (interference + noise)). Stronger signal = faster speed
# - interference = the other user's signal getting in the way
# - weaker user: reads its own message and treats the other user's signal as noise
# - stronger user: uses SIC (successive interference cancellation). It reads the weaker
#   user's message first, removes it, then reads its own message with nothing in the way
r1 = np.where(w1, np.log2(1 + P1 * H1 / (P2 * H1 + NOISE)), np.log2(1 + P1 * H1 / NOISE))
r2 = np.where(~w1, np.log2(1 + P2 * H2 / (P1 * H2 + NOISE)), np.log2(1 + P2 * H2 / NOISE))
# - average the 500 speeds: one ergodic rate per user per row
rate1 = r1.mean(axis=1)
rate2 = r2.mean(axis=1)

# Build the table
# - fading and channel gain are also saved in dB, because the raw numbers are tiny
# - the last four columns (power and rate) are what the models predict
df = pd.DataFrame({
    "User1_Position": d1,
    "User2_Position": d2,
    "Small_Scale_Fading_User1": 10 * np.log10(h1),
    "Small_Scale_Fading_User2": 10 * np.log10(h2),
    "Path_Loss_User1": pl1,
    "Path_Loss_User2": pl2,
    "Channel_Gain_User1": g1,
    "Channel_Gain_User2": g2,
    "Channel_Gain_dB_User1": 10 * np.log10(g1),
    "Channel_Gain_dB_User2": 10 * np.log10(g2),
    "Power_User1": a1 * P_TOTAL,
    "Power_User2": a2 * P_TOTAL,
    "Ergodic_Rate_User1": rate1,
    "Ergodic_Rate_User2": rate2,
})

# Save
# - write the table to this scenario's data folder, whatever folder the script is run from
# - print its size and basic stats, to check the values look sensible
out_path = Path(__file__).resolve().parent / "data" / "noma_dataset.xlsx"
df.to_excel(out_path, index=False)
print(df.shape)
print(df.describe().T[["mean", "std", "min", "max"]].round(3))
