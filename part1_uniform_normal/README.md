# Part 1 — Uniform & Normal

**What this does (as required):**
- Histogram **counts** for **Normal(0,1)** and **Uniform(0,1)** with the **exact PDF scaled to counts** (multiply pdf by `N * bin_width`) so the overlay is apples-to-apples.
- **KDE** overlays (Scott’s rule) vs the exact PDFs on **density** scale.
- **Multinomial theory check** for Uniform with `N = 100, 1000, 10000` and `J = 20` equal bins: draw the mean line `N/J` and the `±3·sqrt(N·p·(1−p))` band with `p=1/J`.

**How to run**
```bash
# from repo root (recommended)
python -m part1_uniform_normal.run

# or directly (bootstrap is at the top of run.py)
python part1_uniform_normal/run.py
