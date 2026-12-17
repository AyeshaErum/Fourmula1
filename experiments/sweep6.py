"""Blend of linear depth and log-chroma depth (in RGB, before the squeeze)."""
import sys

import numpy as np

from exp import evaluate, squeeze
from sweep2 import depth_norm
from sweep5 import log_depth


def make_blend(w, d_lin=0.9, d_log=0.95, L=55, chroma=1.2):
    def t(o, a):
        x = (1 - w) * depth_norm(o, 1.0, d_lin, False) + w * log_depth(o, d_log, "chroma")
        return squeeze(x.astype(np.float32), L=L, chroma=chroma)
    return t


if __name__ == "__main__":
    A = sys.argv[1:] or ["2", "4", "6", "7", "11", "21", "22", "23"]
    res = []
    for w in (0.25, 0.5, 0.75):
        for ch in (1.2, 1.3):
            for L in (55, 60):
                m, rs = evaluate(A, f"blend w {w} ch {ch} L {L}", transform=make_blend(w, L=L, chroma=ch), refl=0.3)
                res.append((round(m, 3), w, ch, L, round(min(r["kept"] for r in rs), 3), round(np.mean([r["stable"] for r in rs]), 2)))
    for r in sorted(res)[:5]:
        print("  ", r)
