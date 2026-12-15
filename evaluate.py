"""Score your filter on the public data, exactly as the leaderboard does.

    python evaluate.py starter_filter.py                  the photos as they are
    python evaluate.py starter_filter.py --hard           like the leaderboard: new light and planted anomalies
    python evaluate.py my_filter.zip                      a zip (or a folder) with filter.py and your model files
"""
import argparse
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scoring import load_filter, score  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("filter")
parser.add_argument("--hard", action="store_true", help="change the light of every photo and plant anomalies, as the leaderboard does")
parser.add_argument("--seed", type=int, default=None, help="with --hard: which light and anomalies (random if not given)")
args = parser.parse_args()
seed = args.seed if args.seed is not None else random.randrange(10 ** 6)
done = lambda n, total: print(f"\r  {n}/{total} photos", end="", file=sys.stderr, flush=True)  # noqa: E731
r = score(load_filter(args.filter), os.path.join(HERE, "data"), light=args.hard, anomalies=args.hard, seed=seed, progress=done)
print(file=sys.stderr)
print(f"Filter: {args.filter}" + (f"   (new light and anomalies, seed {seed})" if args.hard else ""))
print(f"  Match   {r['match']:6.2f}  dE00  exact target recipe vs reference: " + ", ".join(f"{k} {v:.2f}" for k, v in r["match_by_colour"].items()))
print(f"  Stable  {r['stable']:6.2f}  dE00  same liquid later (95th percentile): " + ", ".join(f"{k.split('_')[0][:4]}-{k.split('_')[1]} {v:.2f}" for k, v in r["stable_by_set"].items()))
print(f"  Kept    {r['kept']:6.0%}        colour differences between recipes kept (85 % needed)")
print(f"  Flags   {r['flags_f1']:6.2f}        F1 of the anomalies you named ({r['anomalies']} anomalous wells in these photos)")
print(f"  SCORE   {r['score']:6.2f}        lower is better   (slowest photo {r['slowest_photo_s']} s)")
print("  For reference, the reference wells themselves differ by up to (90th pct): " + ", ".join(f"{k} {v:.2f}" for k, v in r["reference_spread_p90"].items()))
