# common/utils.py
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def seeded_rng(seed: int = 42):
    """Return a reproducible NumPy Generator (PCG64)."""
    return np.random.default_rng(seed)

def savefig(path: Path):
    """Tight layout + safe save + close."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()