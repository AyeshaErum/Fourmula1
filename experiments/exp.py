"""Experiments on the squeeze. python experiments/exp.py <seeds...>"""
import functools
import os
import pickle
import sys

import numpy as np

from replay import HERE, fmt, lab, load, rgb_from_lab, score_after

_LIGHT = {}


def light(arg):
    """Records without pixels (small), cached on disk."""
    if arg not in _LIGHT:
        p = os.path.join(HERE, "cache", f"light_{arg}.pkl")
        if not os.path.exists(p):
            d = load(arg)
            recs = [{k: v for k, v in r.items() if k != "wpx"} for r in d["records"]]
            pickle.dump(dict(records=recs, index=d["index"]), open(p, "wb"))
        _LIGHT[arg] = pickle.load(open(p, "rb"))
    return _LIGHT[arg]


def own_fn(px, dist, rec, cap, refl, clip_at, stat):
    src = np.minimum(np.clip(px * rec["gain"], 0, 255), cap)
    src[px >= clip_at] = cap
    b = src.sum(axis=1)
    sel = src[b <= np.quantile(b, 1 - refl)] if refl > 0 else src
    return (np.median(sel, axis=0) if stat == "median" else sel.mean(axis=0)) / 255


@functools.lru_cache(maxsize=None)
def owns(arg, cap=235, refl=0.15, clip_at=250, stat="median"):
    """Array (n_liquid_wells, 3) of own colours 0..1 in record/well order; cached on disk."""
    p = os.path.join(HERE, "cache", f"own_{arg}_{cap}_{refl}_{clip_at}_{stat}.npy")
    if os.path.exists(p):
        return np.load(p)
    out = []
    for rec in load(arg)["records"]:
        for w in rec["liquids"]:
            px, dist = rec["wpx"][w]
            out.append(own_fn(px, dist, rec, cap, refl, clip_at, stat))
    out = np.array(out, np.float32)
    np.save(p, out)
    return out


def squeeze(own, L=60, chroma=1.1, ynorm=None):
    own = np.asarray(own, np.float32)
    if ynorm is not None:
        lin = np.where(own <= 0.04045, own / 12.92, ((own + 0.055) / 1.055) ** 2.4)
        y = lin @ np.array([0.2126729, 0.7151522, 0.0721750])
        lin = lin * (ynorm / np.maximum(y, 1e-6))[:, None]
        own = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.maximum(lin, 0), 1 / 2.4) - 0.055).astype(np.float32)
    l = lab(own)
    l[:, 0] = L
    l[:, 1:] *= chroma
    rgb = rgb_from_lab(l)
    return np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)


def afters_from(arg, colours):
    recs, out, i = light(arg)["records"], [], 0
    for rec in recs:
        d = {}
        for w in rec["liquids"]:
            d[w] = colours[i].astype(float)
            i += 1
        out.append(d)
    return out


def evaluate(args, label, transform=None, verbose=False, **kw):
    own_kw = {k: kw.pop(k) for k in list(kw) if k in ("cap", "refl", "clip_at", "stat")}
    rs = []
    for a in args:
        o = owns(a, **own_kw)
        col = transform(o, a) if transform else squeeze(o, **kw)
        rs.append(score_after(light(a), afters_from(a, col)))
    mean = np.mean([r["score"] for r in rs])
    keys = ("match", "stable", "kept")
    parts = " ".join(f"{k} {np.mean([r[k] for r in rs]):.3f}" for k in keys)
    print(f"{label:34s} mean {mean:.3f} ({parts}) | " + " ".join(f"{r['score']:.2f}" for r in rs), flush=True)
    if verbose:
        for r in rs:
            print("   ", fmt(r))
    return mean, rs


if __name__ == "__main__":
    evaluate(sys.argv[1:], "baseline", verbose=True)
