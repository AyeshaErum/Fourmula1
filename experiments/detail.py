"""Match and Stable by set for a few rules on one seed."""
import sys

import fast_eval as F
import rules as R

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 11
for name, rule in [("v2", R.squeeze_v2()), ("hue_keep x1", R.hue_keep()), ("hue_keep x1 cstep40", R.hue_keep(chroma_step=40))]:
    r = F.score_rule(rule, seed, detail=True)
    print(name, f"score {r['score']:.2f}")
    print("   match ", {k: round(v, 2) for k, v in r["match_by"].items()})
    print("   stable", {k: round(v, 2) for k, v in r["stable_by"].items()})
