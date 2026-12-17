"""Log-space depth: c' = W * (c/W)^k. Removes the gamma of new_light exactly (c/W = (true/W)^gamma after balancing)."""
import sys

import numpy as np

from exp import evaluate, squeeze
from sweep2 import W0, make


def log_depth(own, d0, mode, W=W0):
    u = np.log(np.clip(own, 1e-3, None) / W)            # <= ~0; gamma multiplies it, dilution shrinks it
    if mode == "chroma":                                 # also remove brightness: subtract the channel mean
        u = u - u.max(axis=1, keepdims=True)             # brightest channel at the white
    k = np.log(1 - d0) / np.minimum(u.min(axis=1), -1e-3)
    return (W * np.exp(u * k[:, None])).astype(np.float32)


def make_log(d0, mode, L=55, chroma=1.2):
    return lambda o, a: squeeze(log_depth(o, d0, mode), L=L, chroma=chroma)


if __name__ == "__main__":
    A = sys.argv[1:] or ["2", "4", "6", "7", "11", "21", "22", "23"]
    evaluate(A, "current (lin depth .9 L55 ch1.2)", transform=make(1.0, 0.9, False, L=55, chroma=1.2), refl=0.3)
    for mode in ("plain", "chroma"):
        for d0 in (0.8, 0.9, 0.95):
            for ch in (1.1, 1.2, 1.3):
                evaluate(A, f"log {mode} d0 {d0} ch {ch}", transform=make_log(d0, mode, chroma=ch), refl=0.3)
