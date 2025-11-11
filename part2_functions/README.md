# Part 2 — Functions of random variables

What this does (exactly as asked in the handout/template):
- Take **X ~ N(0,1)** and **Y = aX + b**. Use the **Jacobian** rule to get the output density and verify by simulation with a histogram **in density units** overlaid with the exact curve. This links directly to the general normal density with non-zero mean and non-unit variance. :contentReference[oaicite:5]{index=5} :contentReference[oaicite:6]{index=6}
- Take **X ~ N(0,1)** and **Y = X²**. Apply the Jacobian with **two inverse branches** (x = ±√y) to obtain the **Chi-square(1)** density, and verify with a histogram overlay. :contentReference[oaicite:7]{index=7} :contentReference[oaicite:8]{index=8}

How to run:
```bash
# from repo root (recommended)
python -m part2_functions.run

# or directly (module path bootstrap is included at the top of run.py)
python part2_functions/run.py
