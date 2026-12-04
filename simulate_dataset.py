"""
Dataset simulation for a 6G downlink NOMA network (CS-877 project).

One base station sends data to two users at the same time on the same
frequency. This is called NOMA (non-orthogonal multiple access). The base
station mixes the two signals and gives each user a different share of
the power.

For each row we:
  1. Place the two users at random distances from the base station.
  2. Calculate the path loss for each user.
  3. Add random small-scale fading.
  4. Combine the two to get each user's channel gain.
  5. Split the power, giving more to the user with the weaker channel.
  6. Calculate each user's ergodic rate.

Each row is one scenario. The table is saved to noma_dataset.xlsx, and
the machine learning notebooks use it to predict the rates.
"""
import numpy as np    # maths and random numbers
import pandas as pd   # tables and saving to Excel

# ---------------- settings ----------------
SEED = 42            # Fixed seed so the same dataset comes out every run.
N_ROWS = 10_000      # Number of scenarios to generate.
N_FADING = 500       # Number of random fading values averaged for each rate.
P_TOTAL = 40.0       # Total base station power, same as the course sample file.
NOISE = 1e-9         # Noise power, same as the course sample file.
D_MIN, D_MAX = 1.0, 30.0   # Smallest and largest distance from the base station.
PL_A, PL_B = 38.3, 66.2    # Path loss formula values, fitted to the sample file.
A_MIN, A_MAX = 0.5, 0.9    # The weaker user gets between 50% and 90% of the power.

# Random number generator. With a fixed seed it gives the same numbers every time.
rng = np.random.default_rng(SEED)

# ---------------- 1. user distances ----------------
# Pick a random distance from the base station for each user in each row.
d1 = rng.uniform(D_MIN, D_MAX, N_ROWS)
d2 = rng.uniform(D_MIN, D_MAX, N_ROWS)

# ---------------- 2. path loss ----------------
# Path loss is how much the signal weakens as it travels. It grows with distance.
# It is in decibels (dB), a log scale that keeps very large and very small numbers readable.
pl1 = PL_A * np.log10(d1) + PL_B
pl2 = PL_A * np.log10(d2) + PL_B
# Convert the loss from dB into the fraction of signal that is left.
# This is each user's average signal strength, based only on distance.
beta1 = 10 ** (-pl1 / 10)
beta2 = 10 ** (-pl2 / 10)

# ---------------- 3. small-scale fading ----------------
# Fading is the fast, random change in signal strength caused by the signal
# bouncing off buildings and other objects. We use Rayleigh fading, a standard
# model for this. Here we take one random value per user.
h1 = rng.exponential(1.0, N_ROWS)
h2 = rng.exponential(1.0, N_ROWS)

# ---------------- 4. channel gain ----------------
# Channel gain is the overall signal strength: fading times the effect of distance.
g1 = h1 * beta1
g2 = h2 * beta2

# ---------------- 5. power allocation ----------------
# In NOMA the user with the weaker channel gets more power so it can still
# decode its own signal. We decide which user is weaker from distance only,
# not from the random fading.
user1_weak = beta1 < beta2                       # True when user 1 is the weaker user.
b_strong = np.where(user1_weak, beta2, beta1)    # Signal strength of the stronger user.
b_weak = np.where(user1_weak, beta1, beta2)      # Signal strength of the weaker user.
# How different the two users are, from 0 (equal) to 1 (very different).
gap = (b_strong - b_weak) / (b_strong + b_weak)
# The bigger the difference, the more power the weaker user gets.
a_weak = A_MIN + (A_MAX - A_MIN) * gap
# Convert the weaker/stronger shares into user 1 and user 2 shares. They add up to 1.
a1 = np.where(user1_weak, a_weak, 1 - a_weak)
a2 = 1 - a1

# ---------------- 6. ergodic rate ----------------
# The ergodic rate is a user's average data speed over many fading values.
# We keep the distances fixed, draw 500 fading values, calculate the speed
# for each one and take the average.

# Repeat each user's distance-based signal strength so it can be combined with all 500 fading values.
H1 = rng.exponential(1.0, (N_ROWS, N_FADING)) * beta1[:, None]
H2 = rng.exponential(1.0, (N_ROWS, N_FADING)) * beta2[:, None]
# Power given to each user, repeated in the same way.
P1 = (a1 * P_TOTAL)[:, None]
P2 = (a2 * P_TOTAL)[:, None]
w1 = user1_weak[:, None]   # Which user is weaker, repeated in the same way.

# Work out the data speed: the stronger the signal compared to noise and
# interference, the faster the speed.
# The weaker user decodes its own signal and treats the other user's signal as noise.
# The stronger user uses SIC (successive interference cancellation). It first
# decodes the weaker user's signal and removes it, then decodes its own signal
# with no interference left.
r1 = np.where(w1, np.log2(1 + P1 * H1 / (P2 * H1 + NOISE)), np.log2(1 + P1 * H1 / NOISE))
r2 = np.where(~w1, np.log2(1 + P2 * H2 / (P1 * H2 + NOISE)), np.log2(1 + P2 * H2 / NOISE))
# Average the 500 speeds to get one ergodic rate per user per row.
rate1 = r1.mean(axis=1)
rate2 = r2.mean(axis=1)

# ---------------- build the table ----------------
# Fading and channel gain are also saved in dB because the raw values are very small.
# The last two columns are the rates the models try to predict.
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

# ---------------- save ----------------
# Save the table to Excel, then print its size and basic statistics to check the values look reasonable.
df.to_excel("noma_dataset.xlsx", index=False)
print(df.shape)
print(df.describe().T[["mean", "std", "min", "max"]].round(3))
