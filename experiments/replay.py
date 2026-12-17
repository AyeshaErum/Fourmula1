"""Replay scoring.score() from the caches, with a pluggable per-well colour function. Same metric code as scoring.py."""
import math
import os
import pickle
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from scoring import KEPT_NEEDED, PRODUCTION_WINDOW_MIN, _when, delta_e  # noqa: E402

_CACHE = {}


def load(arg):
    if arg not in _CACHE:
        with open(os.path.join(HERE, "cache", f"{arg}.pkl"), "rb") as f:
            _CACHE[arg] = pickle.load(f)
    return _CACHE[arg]


def lab(rgb01):
    return cv2.cvtColor(np.asarray(rgb01, np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)


def rgb_from_lab(l):
    return cv2.cvtColor(np.asarray(l, np.float32).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)


def de_vec(rgb1, rgb2):
    """scoring.delta_e without the float(): works on arrays of colours."""
    from scoring import _lab
    (l1, a1, b1), (l2, a2, b2) = np.moveaxis(_lab(rgb1), -1, 0), np.moveaxis(_lab(rgb2), -1, 0)
    cm = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(cm ** 7 / (cm ** 7 + 25.0 ** 7)))
    a1, a2 = (1 + g) * a1, (1 + g) * a2
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    dh = h2 - h1
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(c1 * c2 == 0, 0, dh)
    d_l, d_c, d_h = l2 - l1, c2 - c1, 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh / 2))
    lm, cp = (l1 + l2) / 2, (c1 + c2) / 2
    total, gap = h1 + h2, np.abs(h1 - h2)
    hm = np.where(c1 * c2 == 0, total, np.where(gap <= 180, total / 2, np.where(total < 360, (total + 360) / 2, (total - 360) / 2)))
    t = (1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm)) + 0.32 * np.cos(np.radians(3 * hm + 6))
         - 0.2 * np.cos(np.radians(4 * hm - 63)))
    theta = 30 * np.exp(-(((hm - 275) / 25) ** 2))
    rt = -np.sin(np.radians(2 * theta)) * 2 * np.sqrt(cp ** 7 / (cp ** 7 + 25.0 ** 7))
    sl = 1 + 0.015 * (lm - 50) ** 2 / np.sqrt(20 + (lm - 50) ** 2)
    sc, sh = 1 + 0.045 * cp, 1 + 0.015 * cp * t
    return np.sqrt((d_l / sl) ** 2 + (d_c / sc) ** 2 + (d_h / sh) ** 2 + rt * (d_c / sc) * (d_h / sh))


def score_after(data, afters, flags_of=None):
    """afters: list (per record) of {well: rgb read after the filter}. Mirrors scoring.score."""
    index, records = data["index"], data["records"]
    liquids = index["liquids"]
    seen, raw = {}, []
    flagged_right = flagged = planted = 0
    for rec, after in zip(records, afters):
        hit, flags = rec["hit"], (flags_of(rec) if flags_of else rec["flags"])
        planted += len(hit)
        flagged += len(flags)
        flagged_right += len(flags & hit)
        for w, lid in rec["liquids"].items():
            if w in hit:
                continue
            seen.setdefault(rec["set"], {}).setdefault(lid, []).append((rec["time"], rec["id"], after[w], w))
        raw.append((rec["before"], after, rec))
    match = {}
    for name, meta in index["sets"].items():
        if meta["kind"] != "production" or name not in seen:
            continue
        colour = meta["colour"]
        ref = seen[name].get(f"{colour}:reference", [])
        exact = [lid for lid in seen[name] if liquids[lid].get("is_target_recipe") and not lid.endswith(":reference")]
        if not ref or not exact:
            continue
        centre = np.median([r for _, _, r, _ in ref], axis=0)
        match[colour] = float(np.median([delta_e(r, centre) for lid in exact for _, _, r, _ in seen[name][lid]]))
    stable = {}
    for name, groups in seen.items():
        changes = []
        for lid, readings in groups.items():
            if lid.endswith(":reference"):
                continue
            readings.sort(key=lambda r: (r[0], r[1]))
            start = _when(readings[0][0])
            first = np.median([r for _, capture, r, _ in readings if capture == readings[0][1]], axis=0)
            window = PRODUCTION_WINDOW_MIN if index["sets"][name]["kind"] == "production" else math.inf
            changes += [delta_e(r, first) for when, _, r, _ in readings if (_when(when) - start) / 60 <= window]
        if changes:
            stable[name] = float(np.percentile(changes, 95))
    b1, b2, a1, a2 = [], [], [], []
    for before, after, rec in raw:
        ids = [(w, l) for w, l in rec["liquids"].items() if "recipe" in liquids.get(l, {})]
        for i, (w1, l1) in enumerate(ids):
            for w2, l2 in ids[i + 1:]:
                if liquids[l1]["recipe"] != liquids[l2]["recipe"]:
                    b1.append(before[w1]); b2.append(before[w2]); a1.append(after[w1]); a2.append(after[w2])
    db = de_vec(np.array(b1), np.array(b2))
    da = de_vec(np.array(a1), np.array(a2))
    m = db > 5
    kept = da[m].sum() / db[m].sum() if m.any() else 1.0
    p = flagged_right / flagged if flagged else 0.0
    r = flagged_right / planted if planted else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    out = dict(match=float(np.mean(list(match.values()))), stable=float(np.mean(list(stable.values()))), kept=kept, f1=f1,
               match_by=match, stable_by=stable)
    out["score"] = out["match"] + out["stable"] / 2 + 20 * max(0.0, KEPT_NEEDED - kept) + (2 * (1 - f1) if planted else 0.0)
    return out


def run(arg, colour_fn, flags_of=None):
    """colour_fn(rec, well) -> uint8-ish RGB (what the reading circle shows)."""
    data = load(arg)
    afters = [{w: np.asarray(colour_fn(rec, w), float) for w in rec["liquids"]} for rec in data["records"]]
    return score_after(data, afters, flags_of)


def fmt(r):
    st = " ".join(f"{k.split('_')[0][:4]}-{k.split('_')[1][:2]} {v:.2f}" for k, v in r["stable_by"].items())
    mt = " ".join(f"{k[:2]} {v:.2f}" for k, v in r["match_by"].items())
    return f"score {r['score']:.3f}  match {r['match']:.2f} [{mt}]  stable {r['stable']:.2f} [{st}]  kept {r['kept']:.3f}  f1 {r['f1']:.3f}"
