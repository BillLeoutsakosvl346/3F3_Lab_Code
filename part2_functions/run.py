# Part 2: Functions of random variables
# Tasks (per handout & template):
# 1) For X ~ N(0,1), take Y = aX + b. Derive p_Y(y) via the Jacobian and verify by simulation.
# 2) For X ~ N(0,1), take Y = X^2. Derive p_Y(y) via the Jacobian (sum over inverse branches) and verify.
# We plot histogram densities (not counts) and overlay the exact theoretical densities.  :contentReference[oaicite:2]{index=2}

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
import numpy as np
import matplotlib.pyplot as plt
from common.utils import seeded_rng, savefig

# ---------------- config ----------------
SEED = 42
OUTDIR = Path(__file__).parent / "figures"
rng = seeded_rng(SEED)

# ---------------- helpers ----------------
def normal_pdf(x, mu=0.0, sigma=1.0):
    # Standard normal formula shifted & scaled
    z = (x - mu) / abs(sigma)
    return (1.0 / (math.sqrt(2.0 * math.pi) * abs(sigma))) * np.exp(-0.5 * z**2)

def chisq1_pdf(y):
    # For Y = X^2 with X ~ N(0,1): Chi-square with 1 dof
    y = np.maximum(y, 1e-12)
    return (1.0 / np.sqrt(2.0 * math.pi)) * (1.0 / np.sqrt(y)) * np.exp(-0.5 * y)

# ---------------- A) Linear transform: Y = aX + b, X ~ N(0,1) ----------------
# Jacobian idea: X = (Y - b)/a, and p_Y(y) = p_X((y-b)/a) * (1/|a|)
# => Normal with mean b and variance a^2.  :contentReference[oaicite:3]{index=3}
a, b = 2.0, -1.0
X = rng.standard_normal(100_000)
Y = a * X + b

y_axis = np.linspace(-7, 7, 600)
plt.figure()
plt.hist(Y, bins=120, density=True)
plt.plot(y_axis, normal_pdf(y_axis, mu=b, sigma=abs(a)))
plt.xlabel("y"); plt.ylabel("density")
plt.title(f"Linear transform Y=aX+b with X~N(0,1) (a={a}, b={b})")
savefig(OUTDIR / "linear_transform_hist_over_theory_density.png")

# ---- B) Square transform: Y = X^2, X ~ N(0,1) ----
X = rng.standard_normal(200_000)
Y = X**2

# start a tiny bit above 0 to avoid the infinite spike
eps = 1e-3
y_axis = np.linspace(eps, 12.0, 600)

plt.figure()
plt.hist(Y, bins=150, density=True, range=(0, 12))
plt.plot(y_axis, chisq1_pdf(y_axis))
plt.xlabel("y"); plt.ylabel("density")
plt.title("Square transform Y=X^2 with X~N(0,1) (Chi-square df=1)")
savefig(OUTDIR / "square_transform_hist_over_theory_density.png")

