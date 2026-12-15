"""How a filter is scored. The same code runs on your computer (evaluate.py) and on the leaderboard.

Your filter gets each photo and returns it corrected. Then the wells are read the same way for everyone (the median colour
inside each well's circle) and compared in CIEDE2000 (ΔE00):

  Match    the exact target recipe, made again during production, against the reference wells measured before production.
           It should read the same. Average over the three production runs. (Camera as is: about 4.)
  Stable   the same liquid photographed again later: up to 10 minutes later in the production runs (after that the fresh
           paint really settles), up to 24 hours later in the 24-hour recordings. 95th percentile of the change, averaged
           over the six photo sets.
  Kept     how much of the colour difference between different recipes your filter keeps. A filter that paints every well
           the same colour would get a perfect Match and Stable, and keeps nothing: below 85 % costs points.
  Flags    spoiled wells: the real ones in the lab's photos (a hand in front of the camera) and, on the leaderboard, more
           that it adds (glare, shadows, text, a pipette tip). Your filter may name the wells it does not trust. F1 of your
           flags, from 0 to 1. (Spoiled wells are left out of Match and Stable, whether you name them or not.)

  Score = Match + Stable / 2 + 20 × max(0, 0.85 − Kept) + 2 × (1 − Flags)          lower is better
"""
import io
import json
import math
import os
import random
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

WELLS = [f"{r}{c}" for r in "ABCD" for c in range(1, 7)]
KEPT_NEEDED = 0.85
PRODUCTION_WINDOW_MIN = 10  # after that, freshly mixed paint really changes in the well (it settles): not a camera effect


def _when(text):
    from datetime import datetime
    return datetime.fromisoformat(text).replace(tzinfo=None).timestamp()


# ------------------------------------------------------------------ colour
def _lab(rgb):
    c = np.clip(np.asarray(rgb, float), 0, 255) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    t = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(t > 216 / 24389, np.cbrt(t), (24389 / 27 * t + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def delta_e(rgb1, rgb2):
    """CIEDE2000 between sRGB colours (0-255). Under 1: hard to see; 2 to 3: visible side by side."""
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
    return float(np.sqrt((d_l / sl) ** 2 + (d_c / sc) ** 2 + (d_h / sh) ** 2 + rt * (d_c / sc) * (d_h / sh)))


def read_wells(image, wells, radius):
    """The reading everybody gets: median colour inside each well's circle."""
    out, (height, width) = {}, image.shape[:2]
    for w, (x, y) in wells.items():
        y0, y1, x0, x1 = max(0, y - radius), min(height, y + radius + 1), max(0, x - radius), min(width, x + radius + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        inside = (xx - x) ** 2 + (yy - y) ** 2 <= radius * radius
        out[w] = np.median(image[y0:y1, x0:x1][inside], axis=0)
    return out


# ------------------------------------------------------------------ what the leaderboard adds
def new_light(image, rng):
    """Another lamp, another time of day: colour balance, brightness, contrast and a gradient across the plate."""
    h, w = image.shape[:2]
    img = image.astype(np.float32) / 255
    gain = np.clip(rng.normal(1, 0.05, 3), 0.88, 1.12) * rng.uniform(0.88, 1.1)
    img = img ** rng.uniform(0.92, 1.08) * gain
    gx, gy = rng.uniform(-0.1, 0.1, 2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img *= (1 + gx * (xx / w - 0.5) + gy * (yy / h - 0.5))[..., None]
    out = Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    out.save(buffer, "JPEG", quality=int(rng.integers(88, 96)))
    return np.asarray(Image.open(buffer).convert("RGB"))


def add_anomalies(image, wells, radius, rng, rate=0.06):
    """Glare, a shadow, a smudge, text or a pipette tip over some wells. Returns the image and the wells hit."""
    img, hit = Image.fromarray(image), set()
    for w, (x, y) in wells.items():
        if rng.random() > rate:
            continue
        hit.add(w)
        kind, r = rng.integers(5), radius
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        if kind == 0:   # glare
            d.ellipse([x - r * 0.9, y - r * 0.5, x + r * 0.5, y + r * 0.6], fill=(255, 255, 250, 235))
            layer = layer.filter(ImageFilter.GaussianBlur(3))
        elif kind == 1:  # shadow
            d.ellipse([x - r * 1.3, y - r * 1.3, x + r * 0.9, y + r * 0.9], fill=(10, 10, 20, 150))
            layer = layer.filter(ImageFilter.GaussianBlur(6))
        elif kind == 2:  # smudge / dirt
            d.ellipse([x - r * 0.7, y - r * 0.8, x + r * 0.8, y + r * 0.6], fill=(120, 110, 95, 200))
            layer = layer.filter(ImageFilter.GaussianBlur(4))
        elif kind == 3:  # overlay text, like the camera app's watermark
            for k in range(4):
                d.rectangle([x - r + k * r * 0.5, y - r * 0.2, x - r + k * r * 0.5 + r * 0.35, y + r * 0.25], fill=(230, 220, 120, 230))
        else:            # pipette tip in view
            d.ellipse([x - r * 0.6, y - r * 0.6, x + r * 0.6, y + r * 0.6], fill=(205, 205, 200, 255))
            d.ellipse([x - r * 0.2, y - r * 0.2, x + r * 0.2, y + r * 0.2], fill=(90, 90, 90, 255))
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    return np.asarray(img), hit


# ------------------------------------------------------------------ running a filter
def info_for(photo, plastic):
    return {"wells": {w: list(map(int, xy)) for w, xy in photo["wells"].items()}, "radius": {w: int(photo["radius"]) for w in WELLS},
            "plastic": list(plastic)}


def apply(correct, image, info):
    """Call the filter and check what it gives back: an image, or (image, wells it does not trust)."""
    out = correct(image.copy(), info)
    flags = set()
    if isinstance(out, tuple) and len(out) == 2:
        out, flags = out
        flags = {str(w) for w in (flags or [])}
        if not flags <= set(WELLS):
            raise ValueError("the wells you flag must be names like 'C2'")
    if not isinstance(out, np.ndarray) or out.shape != image.shape or out.dtype != np.uint8:
        raise ValueError(f"correct() must return a uint8 RGB array of shape {image.shape}")
    return out, flags


def score(correct, folder, light=False, anomalies=False, seed=0, progress=None, time_limit_s=10.0):
    """Score a filter on the photos in `folder` (data/ or the leaderboard's photos). Returns a dict of results."""
    index = json.load(open(os.path.join(folder, "index.json"), encoding="utf-8"))
    liquids, plastic = index["liquids"], index["plastic_rgb"]
    raw, seen, flagged_right, flagged, planted, slowest = {}, {}, 0, 0, 0, 0.0
    photos = sorted(index["photos"], key=lambda p: (p["set"], p["time"], p["file"]))
    for n, photo in enumerate(photos):
        image = np.asarray(Image.open(os.path.join(folder, photo["file"])).convert("RGB"))
        wells = {w: tuple(photo["wells"][w]) for w in WELLS}
        before = read_wells(image, {w: wells[w] for w in photo["liquids"]}, photo["radius"])
        rng = np.random.default_rng([seed] + [ord(ch) for ch in photo["id"]])  # one light per capture, the same for all its frames
        shown, hit = image, set()
        if light:
            shown = new_light(shown, rng)
        if anomalies:
            shown, hit = add_anomalies(shown, wells, photo["radius"], np.random.default_rng([seed, n]))
        started = time.time()
        corrected, flags = apply(correct, shown, info_for(photo, plastic))
        slowest = max(slowest, time.time() - started)
        if time.time() - started > time_limit_s:
            raise TimeoutError(f"the filter took {time.time() - started:.0f} s on one photo (limit {time_limit_s:.0f} s)")
        after = read_wells(corrected, {w: wells[w] for w in photo["liquids"]}, photo["radius"])
        hit |= set(photo.get("anomalies", []))  # planted, and the real ones found in the lab's photos (a hand, a reflection)
        planted += len(hit)
        flagged += len(flags)
        flagged_right += len(flags & hit)
        for w, lid in photo["liquids"].items():
            if w in hit:
                continue  # spoiled wells are scored by Flags only
            seen.setdefault(photo["set"], {}).setdefault(lid, []).append((photo["time"], photo["id"], after[w], w))
        raw[photo["file"]] = (before, after, photo)
        if progress:
            progress(n + 1, len(photos))

    match, spread, worst = {}, {}, 0.0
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
        spread[colour] = float(np.percentile([delta_e(r, centre) for _, _, r, _ in ref], 90))
    stable = {}
    for name, groups in seen.items():
        changes = []
        for lid, readings in groups.items():
            if lid.endswith(":reference"):
                continue
            readings.sort(key=lambda r: (r[0], r[1]))
            start = _when(readings[0][0])
            first = np.median([r for _, capture, r, _ in readings if capture == readings[0][1]], axis=0)  # the first capture, all its frames
            window = PRODUCTION_WINDOW_MIN if index["sets"][name]["kind"] == "production" else math.inf
            changes += [delta_e(r, first) for when, _, r, _ in readings if (_when(when) - start) / 60 <= window]
        if changes:
            stable[name] = float(np.percentile(changes, 95))
    kept_after = kept_before = 0.0
    for before, after, photo in raw.values():
        ids = [(w, l) for w, l in photo["liquids"].items() if "recipe" in liquids.get(l, {})]
        for i, (w1, l1) in enumerate(ids):
            for w2, l2 in ids[i + 1:]:
                if liquids[l1]["recipe"] != liquids[l2]["recipe"]:
                    d = delta_e(before[w1], before[w2])
                    if d > 5:
                        kept_before += d
                        kept_after += delta_e(after[w1], after[w2])
    kept = kept_after / kept_before if kept_before else 1.0
    precision = flagged_right / flagged if flagged else 0.0
    recall = flagged_right / planted if planted else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {"match": float(np.mean(list(match.values()))) if match else math.nan,
           "stable": float(np.mean(list(stable.values()))) if stable else math.nan,
           "kept": kept, "flags_f1": f1, "anomalies": planted,
           "match_by_colour": match, "reference_spread_p90": spread, "stable_by_set": stable,
           "photos": len(photos), "slowest_photo_s": round(slowest, 2)}
    out["score"] = out["match"] + out["stable"] / 2 + 20 * max(0.0, KEPT_NEEDED - kept) + (2 * (1 - f1) if planted else 0.0)
    return out


MAX_ZIP, MAX_UNPACKED, MAX_FILES = 50 * 1024 ** 2, 200 * 1024 ** 2, 200


def unpack(zip_path, dest):
    """A team's zip: filter.py at the top (or in one top folder) and its own files (a model, tables). Returns the folder
    that holds filter.py. Refuses anything that could write outside dest."""
    import zipfile
    if os.path.getsize(zip_path) > MAX_ZIP:
        raise ValueError(f"the zip is larger than {MAX_ZIP // 1024 ** 2} MB")
    with zipfile.ZipFile(zip_path) as z:
        items = [i for i in z.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX/")]
        if len(items) > MAX_FILES or sum(i.file_size for i in items) > MAX_UNPACKED:
            raise ValueError(f"the zip may hold at most {MAX_FILES} files and {MAX_UNPACKED // 1024 ** 2} MB unpacked")
        for i in items:
            name = i.filename.replace("\\", "/")
            if name.startswith("/") or ".." in name.split("/") or ":" in name or (i.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"not allowed in the zip: {i.filename}")
        entries = [i.filename for i in items if i.filename.replace("\\", "/").split("/")[-1] == "filter.py" and i.filename.count("/") <= 1]
        if len(entries) != 1:
            raise ValueError("the zip needs exactly one filter.py, at the top or in one folder")
        for i in items:
            target = os.path.join(dest, *i.filename.replace("\\", "/").split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(i) as src, open(target, "wb") as out:
                out.write(src.read())
    return os.path.dirname(os.path.join(dest, *entries[0].split("/")))


def load_filter(path):
    """Your filter: a .py file, a folder with filter.py, or a .zip with filter.py and its model files.
    Inside filter.py, find your own files with: os.path.join(os.path.dirname(__file__), "model.onnx")."""
    import sys
    import tempfile
    if path.lower().endswith(".zip"):
        path = unpack(path, tempfile.mkdtemp(prefix="filter_"))
    entry = os.path.join(path, "filter.py") if os.path.isdir(path) else path
    entry = os.path.abspath(entry)
    sys.path.insert(0, os.path.dirname(entry))
    scope = {"__name__": "team_filter", "__file__": entry}
    exec(compile(open(entry, encoding="utf-8").read(), entry, "exec"), scope)
    if not callable(scope.get("correct")):
        raise ValueError("the file needs a function correct(image, info)")
    return scope["correct"]
