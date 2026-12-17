"""Lab lightness / chroma / hue of every liquid in one production run (white-balanced, from the fast_eval cache)."""
import sys

import numpy as np

import fast_eval as F
import rules as R

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 11
run = sys.argv[2] if len(sys.argv) > 2 else "production_orange"
cap = 235
acc = {}
for r in F.load(seed):
    p = r["photo"]
    if p["set"] != run:
        continue
    for w, l in p["liquids"].items():
        if w not in r["hit"]:
            acc.setdefault(l, []).append(R.to_lab(r["own"][w][cap])[0])
for l, v in sorted(acc.items()):
    v = np.array(v)
    c, h = np.hypot(v[:, 1], v[:, 2]), np.degrees(np.arctan2(v[:, 2], v[:, 1]))
    print(f"{l:22} n={len(v):2}  L {v[:, 0].mean():5.1f}±{v[:, 0].std():3.1f}  C {c.mean():5.1f}±{c.std():3.1f}"
          f"  h {h.mean():6.1f}±{h.std():3.1f}  {F.INDEX['liquids'][l].get('recipe')}")
