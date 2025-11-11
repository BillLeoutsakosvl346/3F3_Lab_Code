# part1_uniform_normal/run.py

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from common.utils import seeded_rng, savefig

# ---------------- config ----------------
SEED = 42
OUTDIR = Path(__file__).parent / "figures"
N = 1000                               # baseline sample size
NORMAL_BINS = np.linspace(-4, 4, 41)   # 40 bins
UNIFORM_BINS = np.linspace(0, 1, 21)   # 20 bins
X_GRID_NORM = np.linspace(-5, 5, 400)
X_GRID_UNIF = np.linspace(-0.5, 1.5, 400)
J = 20
N_LIST = [100, 1000, 10000]
rng = seeded_rng(SEED)

# ---------------- helpers ----------------
def norm_pdf(x):
    return (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * x**2)

def uniform_pdf(x):
    return np.where((x >= 0.0) & (x <= 1.0), 1.0, 0.0)

# ---------------- A) counts + scaled exact PDF ----------------
# Normal
x = rng.standard_normal(N)
counts, edges = np.histogram(x, bins=NORMAL_BINS, density=False)
bin_width = edges[1] - edges[0]
centers = 0.5 * (edges[:-1] + edges[1:])

plt.figure()
plt.hist(x, bins=NORMAL_BINS, density=False)
plt.plot(centers, norm_pdf(centers) * N * bin_width)
plt.xlabel("x"); plt.ylabel("count"); plt.title("Normal: counts + scaled exact PDF")
savefig(OUTDIR / "normal_hist_over_pdf_counts.png")

# Uniform
u = rng.random(N)
ucounts, uedges = np.histogram(u, bins=UNIFORM_BINS, density=False)
ubin_width = uedges[1] - uedges[0]
ucenters = 0.5 * (uedges[:-1] + uedges[1:])
scaled_uniform_counts = np.where((ucenters >= 0.0) & (ucenters <= 1.0), N * ubin_width, 0.0)

plt.figure()
plt.hist(u, bins=UNIFORM_BINS, density=False)
plt.plot(ucenters, scaled_uniform_counts)
plt.xlabel("x"); plt.ylabel("count"); plt.title("Uniform: counts + scaled exact PDF")
savefig(OUTDIR / "uniform_hist_over_pdf_counts.png")

# ---------------- B) KDE (density) + exact PDF ----------------
# Normal KDE (Scott bandwidth default)
x2 = rng.standard_normal(N)
kde_norm = gaussian_kde(x2)
plt.figure()
plt.plot(X_GRID_NORM, kde_norm.evaluate(X_GRID_NORM))
plt.plot(X_GRID_NORM, norm_pdf(X_GRID_NORM))
plt.xlabel("x"); plt.ylabel("density"); plt.title("Normal: KDE (Scott) + exact PDF")
savefig(OUTDIR / "normal_kde_over_pdf_density.png")

# Uniform KDE
u2 = rng.random(N)
kde_unif = gaussian_kde(u2)
plt.figure()
plt.plot(X_GRID_UNIF, kde_unif.evaluate(X_GRID_UNIF))
plt.plot(X_GRID_UNIF, uniform_pdf(X_GRID_UNIF))
plt.xlabel("x"); plt.ylabel("density"); plt.title("Uniform: KDE (Scott) + exact PDF")
savefig(OUTDIR / "uniform_kde_over_pdf_density.png")

# ---------------- C) Multinomial theory check ----------------
def plot_uniform_counts_theory(Nsamples: int, J: int = 20):
    data = rng.random(Nsamples)
    bins = np.linspace(0.0, 1.0, J + 1)
    counts, edges = np.histogram(data, bins=bins, density=False)
    centers = 0.5 * (edges[:-1] + edges[1:])
    p = 1.0 / J
    mean = Nsamples * p
    sd = math.sqrt(Nsamples * p * (1.0 - p))

    plt.figure()
    plt.bar(centers, counts, width=(edges[1] - edges[0]))
    plt.axhline(mean, linestyle="--")
    plt.axhline(mean + 3*sd, linestyle=":")
    plt.axhline(mean - 3*sd, linestyle=":")
    plt.xlabel("bin center"); plt.ylabel("count")
    plt.title(f"Uniform counts vs theory (N={Nsamples}, J={J})")
    savefig(OUTDIR / f"uniform_counts_theory_N{Nsamples}.png")

for Nval in N_LIST:
    plot_uniform_counts_theory(Nval, J)
