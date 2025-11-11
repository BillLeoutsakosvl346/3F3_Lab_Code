# Part 4 — Simulation from a ‘difficult’ density

**What we implement (per handout):**
- Use the given numerical **recipe** to generate samples X for parameters `α ∈ (0,2), α≠1` and `β ∈ [-1,1]`.  :contentReference[oaicite:5]{index=5}
- Plot histogram **density estimates** for `α = 0.5` and `α = 1.5` with several β values, choosing the bin centres/range so the **centre** of the distribution is clearly visible despite rare, very large draws.  :contentReference[oaicite:6]{index=6}
- Comment on the interpretation of the parameters **α** and **β** in the short report.  :contentReference[oaicite:7]{index=7}

**How to run**
```bash
# from repo root (recommended)
python -m part4_alpha_stable.run

# or directly (bootstrap included at top of run.py)
python part4_alpha_stable/run.py
