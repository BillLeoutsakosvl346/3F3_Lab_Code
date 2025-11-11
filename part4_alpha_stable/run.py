# Part 4: Simulation from a 'difficult' (alpha-stable-like) density
# Follow the handout's recipe (steps a–e) and plot histogram density estimates
# for alpha in {0.5, 1.5} and several beta values.  :contentReference[oaicite:2]{index=2}

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from common.utils import seeded_rng, savefig

# ---------------- config ----------------
SEED = 42
OUTDIR = Path(__file__).parent / "figures"
N = 40_000                      # enough samples to see the shape but still fast
ALPHAS = [0.5, 1.5]
BETAS = [-0.8, 0.0, 0.8]
BINS = 200
rng = seeded_rng(SEED)

# ---------------- recipe (handout) ----------------
# (a) choose alpha in (0,2), alpha != 1; beta in [-1,1]; compute b, s
# (b) U ~ Uniform(-pi/2, +pi/2)
# (c) V ~ Exponential(mean=1)
# (d) X = s * sin(alpha*(U+b)) / (cos U)^(1/alpha) * [ cos(U - alpha*(U+b)) / V ]^((1-alpha)/alpha)
# (e) X is the draw.  :contentReference[oaicite:3]{index=3}
def stable_rvs(alpha: float, beta: float, N: int, rng) -> np.ndarray:
    if abs(alpha - 1.0) < 1e-12:
        raise ValueError("alpha must not be 1 for this recipe.")
    U = rng.uniform(-np.pi/2, np.pi/2, size=N)
    V = rng.exponential(scale=1.0, size=N)
    b = (1.0/alpha) * np.arctan(beta * np.tan(np.pi*alpha/2.0))
    s = (1.0 + (beta**2) * (np.tan(np.pi*alpha/2.0)**2))**(1.0/(2.0*alpha))
    num = np.sin(alpha*(U + b))
    den = (np.cos(U))**(1.0/alpha)
    inner = np.cos(U - alpha*(U + b)) / V
    X = s * (num/den) * (inner ** ((1.0 - alpha)/alpha))
    return X

def plot_hist_centered(X: np.ndarray, alpha: float, beta: float):
    # Robust window so the centre is visible even with huge outliers.
    med = np.median(X)
    q25, q75 = np.percentile(X, [25, 75])
    iqr = q75 - q25

    if alpha < 1.0:
        # Heavy tails: show a compact centre window around the median
        # (4×IQR gives a clear central view; tweak to 3×/5× if you want tighter/looser)
        lo, hi = med - 4*iqr, med + 4*iqr
    else:
        # Lighter tails: a wide quantile window is fine
        lo, hi = np.quantile(X, [0.01, 0.99])

    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        # Safety fallback
        lo, hi = np.quantile(X, [0.02, 0.98])

    plt.figure()
    plt.hist(X, bins=BINS, density=True, range=(lo, hi))
    plt.axvline(0, linestyle="--", linewidth=1)  # helpful to see skew direction
    plt.xlabel("x"); plt.ylabel("density")
    plt.title(f"alpha={alpha}, beta={beta}")
    savefig(OUTDIR / f"stable_hist_a{alpha}_b{beta}.png")


# ---------------- run all panels ----------------
for a in ALPHAS:
    for b in BETAS:
        X = stable_rvs(a, b, N, rng)
        plot_hist_centered(X, a, b)

print("Done. Saved:", [p.name for p in sorted(OUTDIR.glob("stable_hist_*.png"))])
