"""Where does Match come from? Per production set: reference wells vs target-recipe readings, in Lab (before squeeze)."""
import sys

import numpy as np

from exp import light, owns
from replay import lab

for a in sys.argv[1:]:
    d = light(a)
    o = owns(a)
    liquids = d["index"]["liquids"]
    i = 0
    rows = {}
    for rec in d["records"]:
        for w, lid in rec["liquids"].items():
            if rec["set"].startswith("production") and w not in rec["hit"]:
                if lid.endswith(":reference") or liquids[lid].get("is_target_recipe"):
                    rows.setdefault(rec["set"], []).append((lid.endswith(":reference"), rec["id"], w, o[i]))
            i += 1
    print("seed", a)
    for s, rr in rows.items():
        ref = np.array([lab(x[3])[0] for x in rr if x[0]])
        tgt = [(x[1], x[2], lab(x[3])[0]) for x in rr if not x[0]]
        def lch(v):
            return f"L {v[0]:5.1f} C {np.hypot(v[1], v[2]):5.1f} h {np.degrees(np.arctan2(v[2], v[1])):6.1f}"
        print(f"  {s}: ref median {lch(np.median(ref, axis=0))}  (n={len(ref)}, C sd {np.std(np.hypot(ref[:, 1], ref[:, 2])):.1f}, h sd {np.std(np.degrees(np.arctan2(ref[:, 2], ref[:, 1]))):.1f})")
        for cap, w, v in tgt:
            print(f"     target {cap.split('/')[-1]:14s} {w}: {lch(v)}")
