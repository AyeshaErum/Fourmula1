"""Cache, for one seed, everything the squeeze score depends on: the raw (shown) pixels of each liquid well, the plastic
spots, and the flags of the current model. Lets us replay the scoring in seconds instead of 7 minutes.

    python experiments/cache_wells.py 11            (hard: new light + anomalies, seed 11)
    python experiments/cache_wells.py plain         (photos as they are)
"""
import json
import os
import pickle
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import filter as F  # noqa: E402
from scoring import WELLS, add_anomalies, info_for, new_light  # noqa: E402

arg = sys.argv[1]
hard = arg != "plain"
seed = int(arg) if hard else 0
folder = os.path.join(ROOT, "data")
index = json.load(open(os.path.join(folder, "index.json"), encoding="utf-8"))
plastic = index["plastic_rgb"]
photos = sorted(index["photos"], key=lambda p: (p["set"], p["time"], p["file"]))
R_EXTRA = 2
records = []
for n, photo in enumerate(photos):
    image = np.asarray(Image.open(os.path.join(folder, photo["file"])).convert("RGB"))
    wells = {w: tuple(photo["wells"][w]) for w in WELLS}
    rad = photo["radius"]
    rng = np.random.default_rng([seed] + [ord(ch) for ch in photo["id"]])
    shown, hit = image, set()
    if hard:
        shown = new_light(shown, rng)
        shown, hit = add_anomalies(shown, wells, rad, np.random.default_rng([seed, n]))
    info = info_for(photo, plastic)
    _, flags = F.correct(shown.copy(), info)
    hit |= set(photo.get("anomalies", []))

    def pixels(img, x, y, r):
        h, w = img.shape[:2]
        x0, x1, y0, y1 = max(0, x - r), min(w, x + r + 1), max(0, y - r), min(h, y + r + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        inside = d2 <= r * r
        return img[y0:y1, x0:x1][inside].copy(), np.sqrt(d2[inside]).astype(np.float32)

    def raw_med(img, x, y, r):
        p, _ = pixels(img, x, y, r)
        return np.median(p, axis=0)

    wpx, before = {}, {}
    for w in WELLS:
        x, y = wells[w]
        wpx[w] = pixels(shown, x, y, rad + R_EXTRA)
        if w in photo["liquids"]:
            before[w] = raw_med(image, x, y, rad)
    # plastic spots: 4-well corners and 2-well walls, with position
    spots = []
    half = 4
    for r in range(4):
        for c in range(6):
            for dr, dc in ((0, 1), (1, 0), (1, 1)):
                if r + dr > 3 or c + dc > 5:
                    continue
                cells = [(r, c), (r + dr, c + dc)] if dr + dc == 1 else [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]
                x, y = np.mean([wells["ABCD"[a] + str(b + 1)] for a, b in cells], axis=0).astype(int)
                patch = shown[y - half:y + half + 1, x - half:x + half + 1].reshape(-1, 3)
                spots.append((x, y, dr * 10 + dc, np.median(patch, axis=0)))
    records.append(dict(file=photo["file"], set=photo["set"], id=photo["id"], time=photo["time"], liquids=photo["liquids"],
                        wells=wells, radius=rad, hit=hit, flags=set(flags), wpx=wpx, before=before, spots=spots,
                        shape=shown.shape, gain=F.plastic_gain(shown, info)))
    if n % 50 == 0:
        print(arg, n, file=sys.stderr, flush=True)
os.makedirs(os.path.join(HERE, "cache"), exist_ok=True)
with open(os.path.join(HERE, "cache", f"{arg}.pkl"), "wb") as f:
    pickle.dump(dict(records=records, index=index), f, protocol=4)
print("done", arg)
