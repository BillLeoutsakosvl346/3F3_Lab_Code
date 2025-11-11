# Part 3: Inverse CDF sampling for Exponential(mean=1)
# Now with: histogram (density), KDE (Scott), and exact pdf overlay + legend.

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde  # KDE with Scott's rule by default  :contentReference[oaicite:0]{index=0}
from common.utils import seeded_rng, savefig

# -------------- config --------------
SEED = 42
OUTDIR = Path(__file__).parent / "figures"
N = 100_000
RANGE_MAX = 10.0  # we’ll truncate plots at 10; tail beyond is ~e^-10

rng = seeded_rng(SEED)  # NumPy’s recommended Generator via default_rng (PCG64). :contentReference[oaicite:1]{index=1}

# -------------- sample via inverse CDF --------------
# Exponential(1): F(y)=1-exp(-y), y>=0 → y = -ln(1-u)
u = rng.random(N)
y = -np.log1p(-u)  # numerically stable inverse when u≈0. :contentReference[oaicite:2]{index=2}

# -------------- verify: hist + KDE + exact pdf --------------
y_grid = np.linspace(0.0, RANGE_MAX, 500)
exp_pdf = np.exp(-y_grid)

kde = gaussian_kde(y)  # Scott’s rule bandwidth. :contentReference[oaicite:3]{index=3}

plt.figure()
plt.hist(y, bins=120, density=True, range=(0, RANGE_MAX), alpha=0.7, label="hist (density)")
plt.plot(y_grid, exp_pdf, label="exp pdf")
plt.plot(y_grid, kde.evaluate(y_grid), linestyle="--", label="KDE (Scott)")
plt.xlabel("y"); plt.ylabel("density")
plt.title("Exponential (mean=1) via inverse CDF")
plt.legend()
plt.tight_layout()
savefig(OUTDIR / "exponential_inverse_cdf_hist_kde_over_theory.png")

# Console sanity checks
tail_mass = float(np.mean(y > RANGE_MAX))  # ~ e^{-10} ≈ 4.54e-5
print(
    f"Samples: {N}  mean={y.mean():.6f}  var={y.var():.6f}  "
    f"P(Y>{RANGE_MAX})≈{tail_mass:.6e} (theory e^-{int(RANGE_MAX)}≈{np.exp(-RANGE_MAX):.6e})"
)
