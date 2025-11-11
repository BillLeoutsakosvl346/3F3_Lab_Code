# Part 3 — Inverse CDF sampling (Exponential, mean = 1)

**Task (per handout/template):**
- Draw `U ~ Uniform(0,1)` and set `Y = -ln(1-U)` (inverse CDF of `F(y)=1-e^{-y}`).
- Plot **histograms / kernel density estimates** and overlay them on the **target exponential pdf**.

**What the code does**
- Uses NumPy’s modern `Generator` via `default_rng` (PCG64) for reproducibility. :contentReference[oaicite:8]{index=8}
- Samples with the numerically stable inverse `-log1p(-u)`. :contentReference[oaicite:9]{index=9}
- Shows **hist (density)**, **KDE** (`scipy.stats.gaussian_kde`, Scott’s rule), and **exact pdf** `e^{-y}` on one figure. :contentReference[oaicite:10]{index=10}
- Truncates the x-axis to `[0, 10]` for readability; the omitted tail mass is ~`e^{-10}` and is printed in the console.  
  Note: with `density=True` and `range=(0,10)`, the histogram is normalized over `[0,10]` (not over `[0,∞)`), which is fine for this visual comparison. :contentReference[oaicite:11]{index=11}

**Run**
```bash
# from repo root (recommended)
python -m part3_inverse_cdf.run

# or directly (bootstrap at top of run.py)
python part3_inverse_cdf/run.py
