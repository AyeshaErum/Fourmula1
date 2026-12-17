"""Where does Stable come from in the 24-hour recordings? Per set: worst wells and their change over time (after the squeeze)."""
import sys

import numpy as np

from exp import light, owns
from replay import de_vec, lab
from sweep2 import make

a = sys.argv[1]
d = light(a)
o = owns(a, refl=0.3)
col = make(1.0, 0.9, False, L=55, chroma=1.2)(o, a).astype(float)
i = 0
series = {}
for rec in d["records"]:
    for w, lid in rec["liquids"].items():
        if rec["set"].startswith("stability") and w not in rec["hit"]:
            series.setdefault((rec["set"], lid), []).append((rec["time"], rec["id"], w, col[i], o[i]))
        i += 1
for s in sorted({k[0] for k in series}):
    allc = []
    per = []
    for (ss, lid), rr in series.items():
        if ss != s:
            continue
        rr.sort(key=lambda r: (r[0], r[1]))
        first = np.median([r[3] for r in rr if r[1] == rr[0][1]], axis=0)
        de = de_vec(np.array([r[3] for r in rr]), np.repeat(first[None], len(rr), 0))
        allc += list(de)
        per.append((np.percentile(de, 95), lid, rr, de))
    print(f"{s}: p95 {np.percentile(allc, 95):.2f}, liquids {len(per)}, readings {len(allc)}")
    per.sort(key=lambda x: -x[0])
    for p95, lid, rr, de in per[:3]:
        print(f"   {lid} p95 {p95:.2f}  wells {sorted({r[2] for r in rr})}")
        for k in range(0, len(rr), max(1, len(rr) // 12)):
            t, cap, w, c, ow = rr[k]
            l1 = lab(ow)[0]
            print(f"      {t[5:16]} {w} dE {de[k]:5.2f}  raw L {l1[0]:5.1f} C {np.hypot(l1[1], l1[2]):5.1f} h {np.degrees(np.arctan2(l1[2], l1[1])):6.1f}  out {c.astype(int)}")
