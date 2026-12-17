"""Wide hue bins of the squeezed colour, each bin an extreme colour (neighbours maximally different)."""
import sys

import numpy as np

from exp import evaluate
from replay import lab
from sweep6 import make_blend

PALETTE = np.array([[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 255], [0, 0, 255], [255, 255, 0],
                    [0, 255, 0], [255, 0, 255]], np.uint8)


def hue_bins(rgb_u8, width, offset, weak=None):
    l = lab(rgb_u8.astype(np.float32) / 255)
    h = np.degrees(np.arctan2(l[:, 2], l[:, 1])) % 360
    k = (np.floor((h + offset) / width).astype(int)) % int(round(360 / width))
    if weak is not None:  # very weak colours get their own bin
        k = np.where(np.hypot(l[:, 1], l[:, 2]) < weak, len(PALETTE) - 1, k)
    return PALETTE[k % len(PALETTE)]


def make_h(width, offset, weak=None, base=None):
    base = base or make_blend(0.5, L=55, chroma=1.3)
    return lambda o, a: hue_bins(base(o, a), width, offset, weak)


if __name__ == "__main__":
    A = sys.argv[1:] or ["2", "4", "6", "7", "11", "21", "22", "23"]
    res = []
    for width in (45, 60, 72, 90, 120):
        for off in np.arange(0, 1, 0.125):
            m, rs = evaluate(A, f"hue {width} off {off:.3f}", transform=make_h(width, off * width), refl=0.3)
            res.append((round(m, 3), width, off, round(min(r["kept"] for r in rs), 3),
                        round(np.mean([r["stable"] for r in rs]), 2), round(max(r["score"] for r in rs), 2)))
    for r in sorted(res)[:10]:
        print("  ", r)
