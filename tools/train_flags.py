"""Train the anomaly flagger of filter.py and save it as flags_model.npz (next to filter.py, at the repository root).

    python tools/train_flags.py [seeds...]          default seeds: 1 2 3 4 5   (about 2 to 10 minutes)

Training photos are the public photos put through the scorer's own new light and planted anomalies (scoring.py), for
several seeds, plus the real anomalies the lab marked (a hand). Needs scikit-learn, only here: filter.py itself runs the
exported trees with numpy.
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [int(s) for s in sys.argv[1:]] or [1, 2, 3, 4, 5]
sys.path.insert(0, REPO)
import scoring  # noqa: E402
import filter as flt  # noqa: E402

INDEX = json.load(open(os.path.join(REPO, "data", "index.json"), encoding="utf-8"))
PHOTOS = sorted(INDEX["photos"], key=lambda p: (p["set"], p["time"], p["file"]))  # the scorer's order: same anomalies


def rows_for(job):
    seed, n = job
    photo = PHOTOS[n]
    image = np.asarray(Image.open(os.path.join(REPO, "data", photo["file"])).convert("RGB"))
    wells = {w: tuple(photo["wells"][w]) for w in scoring.WELLS}
    rng = np.random.default_rng([seed] + [ord(ch) for ch in photo["id"]])
    shown = scoring.new_light(image, rng)
    shown, hit = scoring.add_anomalies(shown, wells, photo["radius"], np.random.default_rng([seed, n]))
    hit |= set(photo.get("anomalies", []))
    info = scoring.info_for(photo, INDEX["plastic_rgb"])
    balanced = np.clip(shown * flt.plastic_gain(shown, info), 0, 255).astype(np.float32) / 255
    feats = flt.well_features(balanced, info)
    return [(feats[w], int(w in hit), seed) for w in scoring.WELLS]


def export(model, path):
    """HistGradientBoostingClassifier -> padded arrays (tree, node) that filter._flag_probability walks."""
    trees = [p[0].nodes for p in model._predictors]
    size = max(len(t) for t in trees)
    pad = lambda field, dtype: np.array([np.pad(t[field].astype(dtype), (0, size - len(t)), constant_values=0) for t in trees])  # noqa: E731
    is_leaf = np.array([np.pad(t["is_leaf"].astype(bool), (0, size - len(t)), constant_values=True) for t in trees])
    np.savez(path, feature=pad("feature_idx", np.int64), threshold=pad("num_threshold", np.float64), left=pad("left", np.int64),
             right=pad("right", np.int64), is_leaf=is_leaf, value=pad("value", np.float64),
             baseline=np.array(float(np.ravel(model._baseline_prediction)[0])), max_depth=np.array(int(max(t["depth"].max() for t in trees))))


if __name__ == "__main__":
    from sklearn.ensemble import HistGradientBoostingClassifier
    with Pool() as pool:
        rows = [r for rr in pool.map(rows_for, [(s, n) for s in SEEDS for n in range(len(PHOTOS))], chunksize=4) for r in rr]
    X = np.log1p(np.array([r[0] for r in rows], float))
    y = np.array([r[1] for r in rows])
    print(f"{len(y)} wells, {y.sum()} spoiled, seeds {SEEDS}")
    model = HistGradientBoostingClassifier(max_depth=4, max_iter=200, random_state=0).fit(X, y)
    out = os.path.join(REPO, "flags_model.npz")
    export(model, out)
    # the numpy version must agree with scikit-learn
    flt._MODEL.clear()
    mine = flt._flag_probability(np.array([r[0] for r in rows[:5000]]))
    assert np.allclose(mine, model.predict_proba(X[:5000])[:, 1], atol=1e-6), "exported trees disagree with scikit-learn"
    pred = model.predict_proba(X)[:, 1] > flt.FLAG_THRESHOLD
    print(f"saved {out} ({os.path.getsize(out) // 1024} KB); training F1 {2 * (pred & (y == 1)).sum() / (pred.sum() + y.sum()):.3f}")
