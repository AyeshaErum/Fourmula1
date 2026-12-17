"""Final plate under a rule (from the cache): output colour per well and dE00 from the target well C2."""
import sys

import numpy as np

import fast_eval as F
import rules as R
from scoring import delta_e

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rule = eval(sys.argv[2]) if len(sys.argv) > 2 else R.hue_keep(chroma=1.7)
row = [r for r in F.load(seed) if r["photo"]["id"] == "production_orange/final-plate"][0]
ref = [r for r in F.load(seed) if r["photo"]["id"] == "production_orange/reference"][0]
ws = list(row["photo"]["liquids"])
out = rule(np.array([row["own"][w][235] for w in ws]))
rws = list(ref["photo"]["liquids"])
rout = rule(np.array([ref["own"][w][235] for w in rws]))
centre = np.median(rout.astype(float), axis=0)
c2 = out[ws.index("C2")].astype(float)
print(f"reference wells -> {np.round(centre).astype(int)}")
for i, w in enumerate(ws):
    lid = row["photo"]["liquids"][w]
    print(f"{w}  {str(F.INDEX['liquids'][lid]['recipe']):13} -> {str(out[i]):15}  dE to C2 {delta_e(out[i], c2):5.1f}"
          f"   to reference {delta_e(out[i], centre):5.1f}   camera dE to C2 {delta_e(row['before'][w], row['before']['C2']):5.1f}")
