"""Fast scoring of per-well colour rules (the squeeze step of filter.py).

build_cache(seed): runs the scorer's light + anomalies and our white balance + flags once per photo, and stores each
well's own colour (white-balanced, uncapped, lamp reflections left out). score_rule(rule, seed) then replays
scoring.score() with rule(own_rgb_0_1 array Nx3) -> uint8 RGB Nx3 in a few seconds.

    python experiments/fast_eval.py build 0 1 2 3 4 5 6 7 11 12 13      (0 = plain photos)
"""
import json
import math
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import scoring  # noqa: E402
from scoring import WELLS, add_anomalies, delta_e, info_for, new_light, read_wells  # noqa: E402

CACHE = os.path.join(ROOT, "experiments", "cache")
DATA = os.path.join(ROOT, "data")
INDEX = json.load(open(os.path.join(DATA, "index.json"), encoding="utf-8"))
REFLECTIONS = 0.15


def _filter_module():
    scope = {"__name__": "f", "__file__": os.path.join(ROOT, "filter.py")}
    exec(compile(open(scope["__file__"], encoding="utf-8").read(), scope["__file__"], "exec"), scope)
    return scope


def own_colours(balanced, info):
    """balanced: float 0..255. Each well's colour over the squeeze circle (radius + 2), reflections left out."""
    h, w = balanced.shape[:2]
    r = int(info["radius"]["A1"]) + 2
    out = {}
    for name in WELLS:
        x, y = info["wells"][name]
        x0, x1, y0, y1 = max(0, x - r), min(w, x + r + 1), max(0, y - r), min(h, y + r + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        px = balanced[y0:y1, x0:x1][(xx - x) ** 2 + (yy - y) ** 2 <= r * r] / 255
        out[name] = {}
        for cap in (235, 255):
            p = np.minimum(px, cap / 255)
            b = p.sum(axis=1)
            out[name][cap] = np.median(p[b <= np.quantile(b, 1 - REFLECTIONS)], axis=0)
    return out


def _one(args):
    seed, n, photo = args
    f = _filter_module()
    image = np.asarray(Image.open(os.path.join(DATA, photo["file"])).convert("RGB"))
    wells = {w: tuple(photo["wells"][w]) for w in WELLS}
    before = read_wells(image, {w: wells[w] for w in photo["liquids"]}, photo["radius"])
    shown, hit = image, set()
    if seed:
        shown = new_light(shown, np.random.default_rng([seed] + [ord(ch) for ch in photo["id"]]))
        shown, hit = add_anomalies(shown, wells, photo["radius"], np.random.default_rng([seed, n]))
    info = info_for(photo, INDEX["plastic_rgb"])
    gain = f["plastic_gain"](shown, info)
    balanced = np.clip(shown * gain, 0, 255)
    feats = f["well_features"]((balanced / 255).astype(np.float32), info)
    p = f["_flag_probability"]([feats[w] for w in WELLS])
    flags = {w for w, pw in zip(WELLS, p) if pw > f["FLAG_THRESHOLD"]}
    hit |= set(photo.get("anomalies", []))
    return {"photo": photo, "before": before, "own": own_colours(balanced, info), "flags": flags, "hit": hit,
            "plain": read_wells((balanced + 0.5).astype(np.uint8), {w: wells[w] for w in photo["liquids"]}, photo["radius"])}


def build_cache(seed):
    photos = sorted(INDEX["photos"], key=lambda p: (p["set"], p["time"], p["file"]))
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(_one, [(seed, n, p) for n, p in enumerate(photos)], chunksize=8))
    pickle.dump(rows, open(os.path.join(CACHE, f"v2_seed_{seed}.pkl"), "wb"))


_LOADED = {}


def load(seed):
    if seed not in _LOADED:
        _LOADED[seed] = pickle.load(open(os.path.join(CACHE, f"v2_seed_{seed}.pkl"), "rb"))
    return _LOADED[seed]


def score_rule(rule, seed, cap=235, detail=False):
    """Replays scoring.score(). rule: Nx3 own colours (0..1) -> Nx3 uint8, or None for the plain white-balanced read."""
    rows, liquids = load(seed), INDEX["liquids"]
    seen, raw, flagged_right, flagged, planted = {}, [], 0, 0, 0
    for row in rows:
        photo = row["photo"]
        ws = list(photo["liquids"])
        if not ws:
            after = {}
        elif rule is None:
            after = row["plain"]
        else:
            mapped = rule(np.array([row["own"][w][cap] for w in ws]))
            after = {w: mapped[i].astype(float) for i, w in enumerate(ws)}
        hit, flags = row["hit"], row["flags"]
        planted += len(hit)
        flagged += len(flags)
        flagged_right += len(flags & hit)
        for w, lid in photo["liquids"].items():
            if w not in hit:
                seen.setdefault(photo["set"], {}).setdefault(lid, []).append((photo["time"], photo["id"], after[w], w))
        raw.append((row["before"], after, photo))
    match = {}
    for name, meta in INDEX["sets"].items():
        if meta["kind"] != "production" or name not in seen:
            continue
        ref = seen[name].get(f"{meta['colour']}:reference", [])
        exact = [lid for lid in seen[name] if liquids[lid].get("is_target_recipe") and not lid.endswith(":reference")]
        centre = np.median([r for _, _, r, _ in ref], axis=0)
        match[meta["colour"]] = float(np.median([delta_e(r, centre) for lid in exact for _, _, r, _ in seen[name][lid]]))
    stable = {}
    for name, groups in seen.items():
        changes = []
        for lid, readings in groups.items():
            if lid.endswith(":reference"):
                continue
            readings.sort(key=lambda r: (r[0], r[1]))
            start = scoring._when(readings[0][0])
            first = np.median([r for _, c, r, _ in readings if c == readings[0][1]], axis=0)
            window = scoring.PRODUCTION_WINDOW_MIN if INDEX["sets"][name]["kind"] == "production" else math.inf
            changes += [delta_e(r, first) for when, _, r, _ in readings if (scoring._when(when) - start) / 60 <= window]
        stable[name] = float(np.percentile(changes, 95))
    kb = ka = 0.0
    fp_kb = fp_ka = 0.0
    merged, pairs, fp_merged, fp_pairs = 0, 0, 0, 0
    for before, after, photo in raw:
        ids = [(w, l) for w, l in photo["liquids"].items() if "recipe" in liquids.get(l, {})]
        final = photo["id"] == "production_orange/final-plate"
        for i, (w1, l1) in enumerate(ids):
            for w2, l2 in ids[i + 1:]:
                if liquids[l1]["recipe"] != liquids[l2]["recipe"]:
                    d = delta_e(before[w1], before[w2])
                    if d > 5:
                        da = delta_e(after[w1], after[w2])
                        kb += d
                        ka += da
                        pairs += 1
                        merged += da < 2
                        if final:
                            fp_kb += d
                            fp_ka += da
                            fp_merged += da < 2
                            fp_pairs += 1
    kept = ka / kb
    p = flagged_right / flagged if flagged else 0
    r = flagged_right / planted if planted else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    m, s = float(np.mean(list(match.values()))), float(np.mean(list(stable.values())))
    out = {"score": m + s / 2 + 20 * max(0, 0.85 - kept) + (2 * (1 - f1) if planted else 0), "match": m, "stable": s,
           "kept": kept, "f1": f1, "final_kept": fp_ka / fp_kb, "merged": merged / pairs,
           "final_merged": fp_merged / fp_pairs}
    if detail:
        out["match_by"], out["stable_by"] = match, stable
    return out


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for s in map(int, sys.argv[2:]):
            build_cache(s)
            print("built seed", s, flush=True)
