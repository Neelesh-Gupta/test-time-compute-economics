# %% Setup: pinned installs, imports, seeds
%pip install -q "numpy==2.3.3" "scipy==1.16.2" "matplotlib==3.10.8"
import math
import numpy as np
import scipy
from scipy import stats
from scipy.optimize import brentq
import matplotlib
import matplotlib.pyplot as plt

SEED = 0
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"   # small model / big model or danger / helper
INK, GRAY = "#33322e", "#8a8984"
plt.rcParams.update({
    "figure.figsize": (7.5, 4.4), "figure.dpi": 110, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "lines.linewidth": 2, "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
})
print(f"numpy {np.__version__} | scipy {scipy.__version__} | matplotlib {matplotlib.__version__} | seed {SEED}")

# %% Tries on single problems
rng = np.random.default_rng(SEED)
PROBLEMS = {"easy": 0.30, "medium": 0.05, "hard": 0.005}   # p = chance that one try is right
ks = np.array([1, 3, 10, 30, 100, 300, 1000])
k_line = np.geomspace(1, 1000, 200)
WORLDS = 20_000                                            # repeat the whole experiment this many times

fig, ax = plt.subplots()
for (name, p), color in zip(PROBLEMS.items(), (GREEN, BLUE, ORANGE)):
    first_hit = rng.geometric(p, WORLDS)                   # number of the first try that is right
    simulated = np.array([(first_hit <= k).mean() for k in ks])
    formula = 1 - (1 - p) ** ks
    ax.plot(k_line, 1 - (1 - p) ** k_line, color=color, label=f"{name}: p = {p}")
    ax.plot(ks, simulated, "o", color=color, ms=7, mec="white")
    print(f"{name:6s} p={p:<5}  10 tries: simulated {simulated[2]:.3f} | formula {formula[2]:.3f}"
          f"   biggest gap {np.abs(simulated - formula).max():.3f}")
ax.set(xscale="log", xlabel="number of tries k", ylabel="chance that at least one try is right",
       title="Lines: 1 - (1 - p)^k.  Dots: simulation")
ax.legend(frameon=False)
plt.show()

# %% A whole benchmark
B, S = 0.4, 0.2                                            # shape and scale of the difficulty mix


def benchmark_pass(k: np.ndarray, b: float = B, s: float = S) -> np.ndarray:
    """Share of problems solved within k tries when lambda ~ Gamma(b, scale=s)."""
    return 1 - (1 + s * np.asarray(k, float)) ** -b


rng = np.random.default_rng(SEED)
lam = rng.gamma(B, S, 200_000)                             # one lambda per problem; small = hard
ks = np.geomspace(1, 10_000, 60)
for k in (1, 10, 100, 1000):
    print(f"k={k:<5} simulated {np.mean(1 - np.exp(-lam * k)):.3f} | formula {benchmark_pass(k):.3f}")
fail = 1 - benchmark_pass(ks)
slope = np.polyfit(np.log(ks[ks > 1000]), np.log(fail[ks > 1000]), 1)[0]
print(f"slope of the tail: {slope:.3f}  (theory: -b = {-B})")

fig, ax = plt.subplots()
for one in np.quantile(lam, [0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97]):
    ax.plot(ks, np.exp(-one * ks), color=GRAY, lw=1, alpha=0.7)
ax.plot([], [], color=GRAY, lw=1, label="single problems: fall off a cliff")
ax.plot(ks, fail, color=BLUE, lw=3, label="whole benchmark: a slow slide")
ax.plot(ks[ks > 30], (S * ks[ks > 30]) ** -B, "--", color=ORANGE, label="straight line with slope -b")
ax.set(xscale="log", yscale="log", ylim=(0.02, 1.3), xlabel="number of tries k",
       ylabel="failure rate", title="Fast curves average into a slow one")
ax.legend(frameon=False, loc="lower left")
plt.show()

# %% Majority voting
def vote_accuracy(p_right: float, p_rival: float, k: int, n_other: int = 8, runs: int = 20_000) -> float:
    """Chance that the most common answer among k tries is the right one (ties are split at random)."""
    rest = [(1 - p_right - p_rival) / n_other] * n_other   # leftover answers scatter over n_other mistakes
    votes = np.random.default_rng(SEED).multinomial(k, [p_right, p_rival, *rest], runs)
    top = votes.max(axis=1)
    return float(((votes[:, 0] == top) / (votes == top[:, None]).sum(axis=1)).mean())


ks = [1, 3, 5, 11, 21, 51, 101, 201, 401]
good = [vote_accuracy(0.35, 0.25, k) for k in ks]          # right answer is the most common one
bad = [vote_accuracy(0.25, 0.35, k) for k in ks]           # a wrong answer is the most common one
for k in (1, 11, 51, 201):
    i = ks.index(k)
    print(f"k={k:<4} right answer most common: {good[i]:.3f} | wrong answer most common: {bad[i]:.3f}")
bound = (1 - (math.sqrt(0.35) - math.sqrt(0.25)) ** 2) ** 201
print(f"bound on losing to the top rival at k=201: {bound:.3f}  (measured error, any wrong answer {1 - good[ks.index(201)]:.3f})")

fig, ax = plt.subplots()
ax.plot(ks, good, "o-", color=BLUE, mec="white", label="right 35%, top wrong answer 25%")
ax.plot(ks, bad, "o-", color=ORANGE, mec="white", label="right 25%, top wrong answer 35%")
ax.set(xscale="log", ylim=(0, 1.02), xlabel="number of votes k", ylabel="chance the vote picks the right answer",
       title="Voting amplifies whichever answer is most common")
ax.legend(frameon=False, loc="upper left")
plt.show()

# %% Picking the top score
P_RIGHT, GAP, RUNS = 0.2, 1.0, 200_000                     # right 20% of the time; right answers score 1 higher


def pick_top_accuracy(k: int, noise: str, wrong_spread: float = 1.0) -> float:
    """Chance that the highest-scored of k answers is right. Draws each group's maximum directly."""
    rng = np.random.default_rng(SEED)
    n_right = rng.binomial(k, P_RIGHT, RUNS)
    best = []
    for n, shift, spread in ((n_right, GAP, 1.0), (k - n_right, 0.0, wrong_spread)):
        with np.errstate(divide="ignore"):
            log_u = np.log(rng.random(RUNS)) / n           # max of n uniforms is U^(1/n); -inf when n = 0
        tail = -np.expm1(log_u)                            # 1 - U^(1/n), accurate when n is huge
        score = stats.norm.isf(tail) if noise == "gauss" else -np.log(-log_u)
        best.append(np.where(n > 0, shift + spread * score, -np.inf))
    return float((best[0] > best[1]).mean())


ks = np.unique(np.geomspace(1, 10**6, 25).astype(int))
CASES = {"equal bell-curve noise": ("gauss", 1.0, GREEN), "equal Gumbel noise": ("gumbel", 1.0, BLUE),
         "wrong answers 1.2x noisier": ("gauss", 1.2, ORANGE)}
fig, ax = plt.subplots()
for name, (noise, spread, color) in CASES.items():
    ax.plot(ks, [pick_top_accuracy(int(k), noise, spread) for k in ks], color=color, label=name)
    row = "  ".join(f"k={k:,}: {pick_top_accuracy(k, noise, spread):.3f}" for k in (1, 10, 100, 10_000, 10**6))
    print(f"{name:27s} {row}")
ceiling = P_RIGHT * math.exp(GAP) / (P_RIGHT * math.exp(GAP) + 1 - P_RIGHT)
print(f"Gumbel ceiling from the formula: {ceiling:.3f}")
ax.set(xscale="log", ylim=(0, 1.02), xlabel="number of scored answers k",
       ylabel="chance the top score is right", title="Same gap, same checker idea, three endings")
ax.legend(frameon=False, loc="upper left")
plt.show()

# %% Affordable vs needed tries
def affordable_tries(M: float, R: np.ndarray, data_grows: bool = True) -> np.ndarray:
    """Tries per query a small model gets for the cost of training and serving an M-times bigger one."""
    return M + ((M**2 if data_grows else M) - 1) / np.asarray(R, float)


def gamma_limit(M: float, R: float, data_grows: bool = True) -> float:
    """Skill growth below which the small model needs fewer tries (M^gamma) than it can afford."""
    return math.log(float(affordable_tries(M, R, data_grows))) / math.log(M)


M = 10
for R in (0.1, 1, 10, 10**6):
    print(f"R={R:<8} affordable tries {float(affordable_tries(M, R)):8,.1f}   "
          f"gamma limit: data grows {gamma_limit(M, R):.2f} | data fixed {gamma_limit(M, R, False):.2f}")

R_line = np.geomspace(0.01, 1000, 300)
fig, ax = plt.subplots()
ax.plot(R_line, affordable_tries(M, R_line), color=BLUE, label="affordable, data grows with the model")
ax.plot(R_line, affordable_tries(M, R_line, False), "--", color=BLUE, label="affordable, data fixed")
for g in (0.8, 1.5, 2.0):
    need = M**g
    ax.axhline(need, color=ORANGE, lw=1.4)
    ax.text(1000, need * 1.12, f"needed if gamma = {g}:  {need:.0f} tries", ha="right", fontsize=9)
    if need > M:                                           # affordable tries never drop below M
        R_flip = (M**2 - 1) / (need - M)
        ax.plot(R_flip, need, "o", color=INK, ms=7, mec="white")
        print(f"gamma={g}: the small model wins while R < {R_flip:.2f}")
    else:
        print(f"gamma={g}: needs {need:.1f} tries, always affords more than {M}, so it wins at every R")
ax.set(xscale="log", yscale="log", xlabel="traffic R (one-try serving FLOPs / training FLOPs)",
       ylabel="tries per query", title="The small model wins where blue is above orange (M = 10)")
ax.legend(frameon=False, loc="upper right")
plt.show()

# %% Crossover map
GAMMA, WALL, WALL_SHRINK, TOKENS = 1.5, 0.2, 0.5, 1000     # wall: share N=1 can never solve; 1,000 tokens per try


def accuracy(N: np.ndarray, k: np.ndarray, wall: float = WALL) -> np.ndarray:
    """Perfect-checker accuracy of a model of size N (small model = 1) with k tries."""
    return (1 - wall * N**-WALL_SHRINK) * (1 - (1 + S * k * N**GAMMA) ** -B)


def same_cost_tries(N: np.ndarray, R: float, M: float = 10) -> np.ndarray:
    """Tries that size N affords on the budget of the M-times bigger model answering once."""
    return (M**2 + R * M - N**2) / (R * N)                 # training costs N^2, serving costs R * N * k


big = float(accuracy(10.0, 1.0))
gap = lambda R, wall: float(accuracy(1.0, same_cost_tries(1.0, R), wall) - accuracy(10.0, 1.0, wall))
for R in (1, 10):
    print(f"R={R:<3} small model, {same_cost_tries(1.0, R):.1f} tries: {accuracy(1.0, same_cost_tries(1.0, R)):.3f}"
          f" | big model, 1 try: {big:.3f}")
print(f"crossover: R = {brentq(gap, 0.1, 100, args=(0.0,)):.2f} with no unsolvable problems, "
      f"R = {brentq(gap, 0.1, 100, args=(WALL,)):.2f} with {WALL:.0%} unsolvable at N=1")

N_grid, k_grid = np.meshgrid(np.geomspace(0.7, 30, 300), np.geomspace(0.5, 30_000, 300))
N_line = np.geomspace(0.7, 10, 400)
LABEL_AT = {0.3: (2.2, 1.6e3), 0.6: (20, 9e2), 0.7: (20, 1.6e3), 0.8: (20, 5e3), 0.9: (20, 6e4)}
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
for ax, R in zip(axes, (1, 10)):
    ax.set(xscale="log", yscale="log", xlim=(0.7, 30), ylim=(500, 3e7))   # set scales first so labels fit
    acc = accuracy(N_grid, k_grid)
    lines = ax.contour(N_grid, k_grid * TOKENS, acc, list(LABEL_AT), colors=GRAY, linewidths=1)
    ax.clabel(lines, fmt=lambda v: f"{v:.0%}", fontsize=8, manual=list(LABEL_AT.values()))
    ax.contour(N_grid, k_grid * TOKENS, acc, [big], colors=ORANGE, linewidths=2.5)
    ax.plot([], [], color=ORANGE, lw=2.5, label="same accuracy as the big model")
    ax.plot([], [], color=GRAY, lw=1, label="other same-accuracy lines")
    k_line = same_cost_tries(N_line, R)
    best = int(np.argmax(accuracy(N_line, k_line)))
    ax.plot(N_line, k_line * TOKENS, color=BLUE, label="same cost")
    ax.plot(1, same_cost_tries(1.0, R) * TOKENS, "o", color=BLUE, ms=9, mec="white", zorder=5,
            label="small model, many tries")
    ax.plot(10, TOKENS, "s", color=ORANGE, ms=9, mec="white", zorder=5, label="big model, one try")
    ax.plot(N_line[best], k_line[best] * TOKENS, "*", color=GREEN, ms=16, mec="white", zorder=6,
            label="best use of the budget")
    print(f"R={R:<3} best use of the same budget: size {N_line[best]:.1f}, {k_line[best]:.1f} tries, "
          f"accuracy {accuracy(N_line[best], k_line[best]):.3f}")
    winner = "small model" if gap(R, WALL) > 0 else "big model"
    ax.set(xlabel="model size N (small model = 1)", title=f"Traffic R = {R}: {winner} wins")
    ax.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    ax.minorticks_off()
axes[0].set_ylabel("inference tokens per query")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.11, 1, 1))
plt.show()
