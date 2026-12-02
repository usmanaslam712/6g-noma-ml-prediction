"""
Dataset simulation for a 6G downlink NOMA network (CS-877 project).
One transmitter (terrestrial base station, TBS) serves two users with NOMA.

Per row:
  1. random user distances
  2. path loss from distance (same model as the course sample file)
  3. random Rayleigh small-scale fading
  4. channel gain = fading power x path-loss attenuation
  5. NOMA power allocation: the weaker user (by large-scale gain) gets more power
  6. ergodic rate = average NOMA rate with SIC over many fading realisations
"""
import numpy as np
import pandas as pd

# ---------------- settings ----------------
SEED = 42            # fixed so the dataset can be regenerated exactly
N_ROWS = 10_000      # number of samples
N_FADING = 500       # fading realisations averaged for each ergodic rate
P_TOTAL = 40.0       # TBS transmit power (same value as the sample's Power_TBS)
NOISE = 1e-9         # noise power (same value implied by the sample)
D_MIN, D_MAX = 1.0, 30.0   # user distance range
PL_A, PL_B = 38.3, 66.2    # path loss (dB) = PL_A * log10(d) + PL_B, fitted from the sample
A_MIN, A_MAX = 0.5, 0.9    # share of power given to the weaker user

rng = np.random.default_rng(SEED)

# 1. user positions (distance from the TBS)
d1 = rng.uniform(D_MIN, D_MAX, N_ROWS)
d2 = rng.uniform(D_MIN, D_MAX, N_ROWS)

# 2. path loss in dB, and the large-scale gain it implies
pl1 = PL_A * np.log10(d1) + PL_B
pl2 = PL_A * np.log10(d2) + PL_B
beta1 = 10 ** (-pl1 / 10)
beta2 = 10 ** (-pl2 / 10)

# 3. one snapshot of Rayleigh fading per user (|h|^2 ~ Exp(1)), stored in dB
h1 = rng.exponential(1.0, N_ROWS)
h2 = rng.exponential(1.0, N_ROWS)

# 4. instantaneous channel gain for that snapshot
g1 = h1 * beta1
g2 = h2 * beta2

# 5. NOMA power allocation based on large-scale gain
#    the weaker user gets a_weak in [0.5, 0.9]; the bigger the gap, the more it gets
user1_weak = beta1 < beta2
b_strong = np.where(user1_weak, beta2, beta1)
b_weak = np.where(user1_weak, beta1, beta2)
gap = (b_strong - b_weak) / (b_strong + b_weak)          # 0 = equal, 1 = very different
a_weak = A_MIN + (A_MAX - A_MIN) * gap
a1 = np.where(user1_weak, a_weak, 1 - a_weak)
a2 = 1 - a1

# 6. ergodic rate: average over many fading realisations (positions fixed)
H1 = rng.exponential(1.0, (N_ROWS, N_FADING)) * beta1[:, None]
H2 = rng.exponential(1.0, (N_ROWS, N_FADING)) * beta2[:, None]
P1 = (a1 * P_TOTAL)[:, None]
P2 = (a2 * P_TOTAL)[:, None]
w1 = user1_weak[:, None]
# weak user: decodes its own signal, treating the strong user's signal as interference
# strong user: removes the weak user's signal first (SIC), then decodes interference-free
r1 = np.where(w1, np.log2(1 + P1 * H1 / (P2 * H1 + NOISE)), np.log2(1 + P1 * H1 / NOISE))
r2 = np.where(~w1, np.log2(1 + P2 * H2 / (P1 * H2 + NOISE)), np.log2(1 + P2 * H2 / NOISE))
rate1 = r1.mean(axis=1)
rate2 = r2.mean(axis=1)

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

df.to_excel("noma_dataset.xlsx", index=False)
print(df.shape)
print(df.describe().T[["mean", "std", "min", "max"]].round(3))
