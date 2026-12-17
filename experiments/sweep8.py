"""Grid quantisation in (a, b) of the squeezed colour; every cell gets one fixed, well-separated colour."""
import sys

import numpy as np

from exp import evaluate
from replay import lab
from sweep6 import make_blend


def cell_colour(i, j):
    """A fixed colour per cell from its index alone (no data): neighbours far apart."""
    rng = np.random.default_rng([int(i) + 1000, int(j) + 1000])
    return rng.integers(0, 256, 3)


def quantise(rgb_u8, size, off_a, off_b):
    l = lab(rgb_u8.astype(np.float32) / 255)
    i = np.floor((l[:, 1] + off_a) / size).astype(int)
    j = np.floor((l[:, 2] + off_b) / size).astype(int)
    cache = {}
    out = np.zeros_like(rgb_u8)
    for n, key in enumerate(zip(i, j)):
        if key not in cache:
            cache[key] = cell_colour(*key)
        out[n] = cache[key]
    return out


def make_q(size, off_a, off_b, base=None):
    base = base or make_blend(0.5, L=55, chroma=1.3)
    return lambda o, a: quantise(base(o, a), size, off_a, off_b)


if __name__ == "__main__":
    A = sys.argv[1:] or ["2", "4", "6", "7", "11", "21", "22", "23"]
    res = []
    for size in (10, 15, 20, 30, 40):
        for oa in (0, 0.5):
            for ob in (0, 0.5):
                m, rs = evaluate(A, f"grid {size} off {oa}/{ob}", transform=make_q(size, oa * size, ob * size), refl=0.3)
                res.append((round(m, 3), size, oa, ob, round(min(r["kept"] for r in rs), 3),
                            round(np.mean([r["stable"] for r in rs]), 2), round(np.mean([r["match"] for r in rs]), 2)))
    for r in sorted(res)[:8]:
        print("  ", r)
