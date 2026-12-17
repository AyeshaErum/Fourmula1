"""Quantise the squeezed colour: hue bins (and optionally chroma bins), each bin one fixed colour, neighbours far apart."""
import sys

import numpy as np

from exp import evaluate
from replay import lab, rgb_from_lab
from sweep6 import make_blend


def quantise(rgb_u8, width, offset, L_lo, L_hi, C, cbins=None):
    l = lab(rgb_u8.astype(np.float32) / 255)
    h = np.degrees(np.arctan2(l[:, 2], l[:, 1])) % 360
    k = np.floor((h + offset) / width).astype(int)
    centre = (k + 0.5) * width - offset
    out = np.zeros_like(l)
    out[:, 0] = np.where(k % 2 == 0, L_lo, L_hi)       # neighbouring bins differ in lightness too: far apart
    chroma = np.full(len(l), C, np.float32)
    if cbins is not None:                                # weak colours (blue) get their own chroma level
        c = np.hypot(l[:, 1], l[:, 2])
        chroma = np.where(c < cbins, C * 0.5, C)
    out[:, 1] = chroma * np.cos(np.radians(centre))
    out[:, 2] = chroma * np.sin(np.radians(centre))
    return np.clip(rgb_from_lab(out) * 255 + 0.5, 0, 255).astype(np.uint8)


def make_q(**kw):
    base = make_blend(0.5, L=55, chroma=1.3)
    return lambda o, a: quantise(base(o, a), **kw)


if __name__ == "__main__":
    A = sys.argv[1:] or ["2", "4", "6", "7", "11", "21", "22", "23"]
    res = []
    for width in (20, 30, 45, 60):
        for offset in (0, 0.25, 0.5, 0.75):
            for lo, hi in ((50, 50), (35, 75)):
                m, rs = evaluate(A, f"q w {width} off {offset} L {lo}/{hi}",
                                 transform=make_q(width=width, offset=offset * width, L_lo=lo, L_hi=hi, C=40), refl=0.3)
                res.append((round(m, 3), width, offset, lo, hi, round(min(r["kept"] for r in rs), 3)))
    for r in sorted(res)[:8]:
        print("  ", r)
