"""Which wells drift in the 24-hour sets: per liquid, 95th pct change after a rule, and its first Lab colour."""
import math
import sys

import numpy as np

import fast_eval as F
import rules as R
import scoring

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 11
chroma = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
rule = R.hue_keep(chroma=chroma)
for name in ("stability_blue", "stability_orange"):
    per = {}
    for row in F.load(seed):
        p = row["photo"]
        if p["set"] != name:
            continue
        ws = [w for w in p["liquids"] if w not in row["hit"]]
        if not ws:
            continue
        own = np.array([row["own"][w][235] for w in ws])
        out, lab = rule(own), R.to_lab(own)
        for i, w in enumerate(ws):
            per.setdefault(p["liquids"][w], []).append((p["time"], out[i].astype(float), lab[i]))
    print(name)
    hours = F.INDEX["sets"][name]["same_liquid_for_hours"]
    for lid, rs in sorted(per.items()):
        rs.sort(key=lambda r: r[0])
        t0 = scoring._when(rs[0][0])
        rs = [r for r in rs if (scoring._when(r[0]) - t0) / 3600 <= 24]
        d = [scoring.delta_e(r[1], rs[0][1]) for r in rs]
        labs = np.array([r[2] for r in rs])
        c = np.hypot(labs[:, 1], labs[:, 2])
        h = np.degrees(np.arctan2(labs[:, 2], labs[:, 1]))
        print(f"  {lid:16} p95 {np.percentile(d, 95):5.1f}  L {labs[0, 0]:5.1f}  C {c.min():5.1f}-{c.max():5.1f}"
              f"  h {h.min():6.1f}..{h.max():6.1f}")
