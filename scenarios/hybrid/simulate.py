"""
Dataset simulation for a hybrid 6G NOMA network: tower, drone and satellite (CS-877 project)

- Same idea as scenario 1, but now there are 3 platforms that can serve a user:
  - Tower (TBS, terrestrial base station): on the ground at position 0
  - Drone (UAV, unmanned aerial vehicle): hovering over the area
  - Satellite: very far away, so every user sees about the same signal from it
- Two users per row. Each user connects to the platform with the lowest path loss
- If both users pick the same platform, they share it with NOMA (non-orthogonal multiple access):
  same time, same frequency, different share of the power
- Each row of the table is one scenario

Steps for each row:
  1. Place the two users at random positions
  2. Path loss from each user to each platform
  3. Each user connects to the platform with the lowest path loss (handover)
  4. Fading and channel gain to the serving platform
  5. Power: how much each platform uses
  6. Ergodic rate: each user's average data speed

- Output: data/hybrid_dataset.xlsx (next to this file), 10,000 rows
- The ML notebooks use it to predict each platform's power and each user's rate
- The network settings and rules are in functions, so scenario 3 (bus) can reuse them unchanged
"""
from pathlib import Path

import numpy as np    # maths and random numbers
import pandas as pd   # tables, and saving to Excel

# Settings: same as scenario 1, except the noise
SEED = 42                  # fixed seed: the same dataset comes out every run
N_ROWS = 10_000            # number of scenarios (rows)
N_FADING = 500             # fading values averaged for each rate
# Noise power
# - 1e-11, lower than scenario 1's 1e-9. This is a modelling choice for this scenario, used by all platforms
# - with 1e-9, users past the tower's area (path loss about 113 dB or more) get almost no rate,
#   so there would be little for the models to learn. The bus scenario reuses this value
NOISE = 1e-11
A_MIN, A_MAX = 0.5, 0.9    # NOMA: the weaker user gets between 50% and 90% of the power

# User positions
# - 1 to 50, wider than scenario 1's 1 to 30, so users reach the drone's area and the far edge
#   where the satellite takes over. With 1 to 30 the satellite would never be used
# - the minimum is 1, not 0: the tower's path loss uses log10(distance), which breaks down at 0
D_MIN, D_MAX = 1.0, 50.0

# Platforms: 0 = tower, 1 = drone, 2 = satellite
PLATFORMS = ["TBS", "UAV", "Satellite"]
# total power each platform can use: tower 40, drone 30, satellite 30
# - the satellite's total power is spread across a very wide area, so the power for one area's beam
#   is limited. 30 is that share, not the satellite's full power
BUDGET = np.array([40.0, 30.0, 30.0])

# Tower: same path loss formula as scenario 1
PL_A, PL_B = 38.3, 66.2

# Drone
# - hovers above position 30, at a height of 10
# - it has a clear line of sight to the users, so its signal weakens more slowly with distance than the tower's:
#   20 x log10(distance) instead of 38.3 x log10(distance)
# - distance to the drone is the 3D distance: along the ground and up to the drone
# - the constant 93.0 makes the tower and drone equal at position 20:
#   closer than 20 the tower is better, further out the drone is better
# - in its own area the drone is the stronger link: at position 30 its path loss is about 10 dB lower than the tower's
UAV_POS, UAV_HEIGHT = 30.0, 10.0
UAV_PL_CONST = 93.0

# Satellite
# - so far away that its path loss is about the same for every user: a fixed value plus a small random change
# - the satellite is a rare backup: users only connect to it when the tower and drone are both worse,
#   at the far edge of the area. So few rows use it
# - 118.7 is chosen so the satellite only beats the drone past about position 46.5
# - it is about 2.7 dB above the tower/drone path loss at position 20, so the satellite doesn't win there by chance
SAT_PL, SAT_PL_SPREAD = 118.7, 0.5

# Single-user power
# - a platform serving one user scales its power with that user's path loss
# - 30% of its budget for the lowest path loss it serves in the dataset, up to 100% for the highest
P_SINGLE_MIN = 0.3


def path_losses(d, rng):
    """
    Path loss from users at positions d to each platform, in dB

    - path loss = how much weaker the signal gets on the way to the user. Higher = weaker signal
    - gives one column per platform: tower, drone, satellite
    """
    tower = PL_A * np.log10(d) + PL_B
    # 3D distance to the drone: along the ground to below the drone, then up
    uav_dist = np.sqrt((d - UAV_POS) ** 2 + UAV_HEIGHT ** 2)
    uav = 20 * np.log10(uav_dist) + UAV_PL_CONST
    # satellite: the same for everyone, plus a small random change
    sat = SAT_PL + rng.normal(0, SAT_PL_SPREAD, d.shape)
    return np.stack([tower, uav, sat], axis=-1)


def single_user_ranges(pl, serving):
    """
    Lowest and highest path loss each platform serves, for the single-user power rule

    - pl: serving path loss of every user, serving: which platform each user is on
    """
    return {p: (pl[serving == p].min(), pl[serving == p].max()) for p in range(3) if (serving == p).any()}


def simulate(d1, d2, rng, pl_ranges=None):
    """
    Run the hybrid network for users at positions d1 and d2

    - one row per pair of positions
    - pl_ranges: lowest and highest path loss per platform for the single-user power rule.
      If not given, it is taken from these rows. Scenario 3 passes in the hybrid dataset's ranges
    - returns the table and the ranges used
    """
    n = len(d1)

    # 2. Path loss to every platform
    all_pl1 = path_losses(d1, rng)
    all_pl2 = path_losses(d2, rng)

    # 3. Connection (handover)
    # - handover = switching a user to a different platform when another one gives a better signal
    # - each user connects to the platform with the lowest path loss
    # - this ignores that the platforms have different power budgets, to keep the rule simple
    s1 = all_pl1.argmin(axis=1)
    s2 = all_pl2.argmin(axis=1)
    pl1 = all_pl1[np.arange(n), s1]   # path loss to the serving platform
    pl2 = all_pl2[np.arange(n), s2]

    # 4. Fading and channel gain
    # - fading: the signal bounces off buildings and objects, so its strength goes up and down randomly
    # - Rayleigh fading, as in scenario 1. One random value per user in each row
    h1 = rng.exponential(1.0, n)
    h2 = rng.exponential(1.0, n)
    # - beta: signal strength from path loss alone (dB changed back to a normal number)
    beta1 = 10 ** (-pl1 / 10)
    beta2 = 10 ** (-pl2 / 10)
    # - channel gain = how strong the signal is when it reaches the user = fading x path loss effect
    g1 = h1 * beta1
    g2 = h2 * beta2

    # 5. Power
    if pl_ranges is None:
        pl_ranges = single_user_ranges(np.concatenate([pl1, pl2]), np.concatenate([s1, s2]))
    shared = s1 == s2
    # power given to each user, and used by each platform
    p_user1 = np.zeros(n)
    p_user2 = np.zeros(n)
    platform_power = np.zeros((n, 3))   # a platform serving no one uses 0 power

    # Both users on one platform: NOMA, same rule as scenario 1
    # - the platform uses its full budget
    # - the weaker user (higher path loss) gets 50% to 90%, more when the two users are more different
    user1_weak = beta1 < beta2
    b_strong = np.where(user1_weak, beta2, beta1)
    b_weak = np.where(user1_weak, beta1, beta2)
    gap = (b_strong - b_weak) / (b_strong + b_weak)
    a_weak = A_MIN + (A_MAX - A_MIN) * gap
    a1 = np.where(user1_weak, a_weak, 1 - a_weak)
    budget_shared = BUDGET[s1]
    p_user1[shared] = (a1 * budget_shared)[shared]
    p_user2[shared] = ((1 - a1) * budget_shared)[shared]

    # One user on a platform: power grows in a straight line with that user's path loss
    # - 30% of the budget at the platform's lowest path loss, 100% at its highest
    def single_power(pl, s):
        lo = np.array([pl_ranges[p][0] for p in s])
        hi = np.array([pl_ranges[p][1] for p in s])
        share = P_SINGLE_MIN + (1 - P_SINGLE_MIN) * np.clip((pl - lo) / (hi - lo), 0, 1)
        return share * BUDGET[s]
    p_user1[~shared] = single_power(pl1, s1)[~shared]
    p_user2[~shared] = single_power(pl2, s2)[~shared]

    # each platform's power = the power it gives to the users it serves
    platform_power[np.arange(n), s1] += p_user1
    platform_power[np.arange(n), s2] += p_user2

    # 6. Ergodic rate
    # - rate = how fast a user can get data
    # - ergodic rate = the average speed over 500 fading values, with the positions kept fixed
    H1 = rng.exponential(1.0, (n, N_FADING)) * beta1[:, None]
    H2 = rng.exponential(1.0, (n, N_FADING)) * beta2[:, None]
    P1, P2 = p_user1[:, None], p_user2[:, None]
    sh, w1 = shared[:, None], user1_weak[:, None]
    # - users on different platforms: no interference, speed = log2(1 + power x gain / noise)
    alone1 = np.log2(1 + P1 * H1 / NOISE)
    alone2 = np.log2(1 + P2 * H2 / NOISE)
    # - users sharing a platform (NOMA):
    #   - weaker user: reads its own message and treats the other user's signal as noise
    #   - stronger user: uses SIC (successive interference cancellation). It reads the weaker user's
    #     message first, removes it, then reads its own with nothing in the way, so it gets the "alone" speed
    weak1 = np.log2(1 + P1 * H1 / (P2 * H1 + NOISE))
    weak2 = np.log2(1 + P2 * H2 / (P1 * H2 + NOISE))
    r1 = np.where(sh & w1, weak1, alone1)
    r2 = np.where(sh & ~w1, weak2, alone2)
    rate1 = r1.mean(axis=1)
    rate2 = r2.mean(axis=1)

    # Build the table
    # - path loss and channel gain are to the serving platform
    # - Serving columns: 0 = tower, 1 = drone, 2 = satellite. Not model inputs by default
    # - the saved file shows them as names (see save_table), so they are easy to read
    df = pd.DataFrame({
        "User1_Position": d1,
        "User2_Position": d2,
        "Small_Scale_Fading_User1": 10 * np.log10(h1),
        "Small_Scale_Fading_User2": 10 * np.log10(h2),
        "Path_Loss_User1": pl1,
        "Path_Loss_User2": pl2,
        "Channel_Gain_User1": g1,
        "Channel_Gain_User2": g2,
        "Power_TBS": platform_power[:, 0],
        "Power_UAV": platform_power[:, 1],
        "Power_Satellite": platform_power[:, 2],
        "Ergodic_Rate_User1": rate1,
        "Ergodic_Rate_User2": rate2,
        "Serving_User1": s1,
        "Serving_User2": s2,
    })
    return df, pl_ranges


# Platform names for the saved file
# - the Excel file shows "Tower", "Drone" or "Satellite" instead of 0, 1, 2
# - common.load_data turns the names back into numbers, so the models see the same data
PLATFORM_NAMES = {0: "Tower", 1: "Drone", 2: "Satellite"}


def save_table(df, out_path):
    """Save the table with the serving platform written as a name."""
    out = df.copy()
    for col in ["Serving_User1", "Serving_User2"]:
        out[col] = out[col].map(PLATFORM_NAMES)
    out.to_excel(out_path, index=False)


def checks(df):
    """Print checks that the dataset makes sense."""
    names = {0: "tower", 1: "drone", 2: "satellite"}
    s1, s2 = df["Serving_User1"], df["Serving_User2"]
    # - share of rows for each pair of platforms (order doesn't matter)
    combo = ["+".join(sorted([names[a], names[b]])) for a, b in zip(s1, s2)]
    print("Rows per platform pair (%):")
    print((pd.Series(combo).value_counts(normalize=True) * 100).round(1).to_string())
    print(f"Any user on the satellite: {((s1 == 2) | (s2 == 2)).mean() * 100:.1f}% of rows")
    # - values that should never happen
    print("Missing values:", int(df.isna().sum().sum()))
    print("Negative path loss:", int((df[["Path_Loss_User1", "Path_Loss_User2"]] < 0).sum().sum()))
    print("Channel gain above 1:", int((df[["Channel_Gain_User1", "Channel_Gain_User2"]] > 1).sum().sum()))
    print("Negative rates:", int((df[["Ergodic_Rate_User1", "Ergodic_Rate_User2"]] < 0).sum().sum()))
    # - every power column has to change between rows, or there is nothing to predict
    for col in ["Power_TBS", "Power_UAV", "Power_Satellite"]:
        print(f"{col} std: {df[col].std():.3f}")
    # - two users on one platform: their power adds up to that platform's budget
    shared = s1 == s2
    used = df[["Power_TBS", "Power_UAV", "Power_Satellite"]].to_numpy()[np.arange(len(df)), s1]
    ok = np.isclose(used[shared], BUDGET[s1[shared]]).all()
    print(f"Shared platform uses its full budget: {ok} ({int(shared.sum())} rows)")
    print(df.describe().T[["mean", "std", "min", "max"]].round(3))


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    # 1. User positions: each user gets a random position from 1 to 50, in every row
    d1 = rng.uniform(D_MIN, D_MAX, N_ROWS)
    d2 = rng.uniform(D_MIN, D_MAX, N_ROWS)
    df, _ = simulate(d1, d2, rng)

    # Save
    # - write the table to this scenario's data folder, whatever folder the script is run from
    out_path = Path(__file__).resolve().parent / "data" / "hybrid_dataset.xlsx"
    save_table(df, out_path)
    print(df.shape, "saved to", out_path.name)
    checks(df)
