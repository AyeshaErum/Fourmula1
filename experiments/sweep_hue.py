"""Sweep hue_keep settings. Prints score and how many different-recipe pairs become indistinguishable (< 2 dE00).

    python experiments/sweep_hue.py 11              one seed
    python experiments/sweep_hue.py 0 1 2 3 11      mean over seeds
"""
import sys

import numpy as np

import fast_eval as F
import rules as R

seeds = [int(s) for s in sys.argv[1:]] or [11]


def run(name, rule):
    rs = [F.score_rule(rule, s, detail=True) for s in seeds]
    m = {k: np.mean([r[k] for r in rs]) for k in rs[0] if not isinstance(rs[0][k], dict)}
    worst = max(r["score"] for r in rs)
    st = {k[:12]: round(np.mean([r["stable_by"][k] for r in rs]), 1) for k in rs[0]["stable_by"]}
    mb = {k: round(np.mean([r["match_by"][k] for r in rs]), 1) for k in rs[0]["match_by"]}
    print(f"{name:34} score {m['score']:5.2f} (worst {worst:5.2f}) match {m['match']:4.2f} stable {m['stable']:4.2f}"
          f" kept {m['kept']:4.0%} merged {m['merged']:5.1%} final merged {m['final_merged']:5.1%}  {mb} {st}", flush=True)


if __name__ == "__main__":
    run("current filter.py (v2)", R.squeeze_v2())
    for ds in (0, 1, 5, 10):
        run(f"L60 c50 dark_step {ds}", R.hue_levels(L=60, out_chroma=(0, 30, 50, 50, 50), weak_snap=90, dark_step=ds))
