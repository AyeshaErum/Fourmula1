"""Our filter on the final plate (data/production_orange/final-plate): before/after image and per-plate numbers.

    python experiments/final_plate_check.py            plain photos
    python experiments/final_plate_check.py --hard 11  with the leaderboard's new light (seed 11)
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scoring import delta_e, info_for, load_filter, new_light, read_wells  # noqa: E402

hard = "--hard" in sys.argv
seed = int(sys.argv[sys.argv.index("--hard") + 1]) if hard else 0
correct = load_filter(os.path.join(ROOT, "filter.py"))
index = json.load(open(os.path.join(ROOT, "data", "index.json"), encoding="utf-8"))
liquids = index["liquids"]
photos = [p for p in index["photos"] if p["id"] == "production_orange/final-plate"]

kept_b = kept_a = 0.0
merged = []
for photo in photos:
    image = np.asarray(Image.open(os.path.join(ROOT, "data", photo["file"])).convert("RGB"))
    shown = new_light(image, np.random.default_rng([seed] + [ord(c) for c in photo["id"]])) if hard else image
    out, flags = correct(shown.copy(), info_for(photo, index["plastic_rgb"]))
    wells = {w: tuple(photo["wells"][w]) for w in photo["liquids"]}
    before, after = read_wells(image, wells, photo["radius"]), read_wells(out, wells, photo["radius"])
    ws = list(photo["liquids"])
    for i, w1 in enumerate(ws):
        for w2 in ws[i + 1:]:
            r1, r2 = liquids[photo["liquids"][w1]]["recipe"], liquids[photo["liquids"][w2]]["recipe"]
            if r1 == r2:
                continue
            d = delta_e(before[w1], before[w2])
            if d > 5:
                da = delta_e(after[w1], after[w2])
                kept_b += d
                kept_a += da
                if da < 0.5 and photo is photos[0]:
                    merged.append((w1, w2, d))

    if photo is photos[0]:
        # side-by-side picture with well labels
        pair = Image.new("RGB", (image.shape[1] * 2 + 20, image.shape[0] + 40), "white")
        pair.paste(Image.fromarray(shown), (0, 40))
        pair.paste(Image.fromarray(out), (image.shape[1] + 20, 40))
        d = ImageDraw.Draw(pair)
        d.text((10, 10), "camera" + (f" (new light, seed {seed})" if hard else ""), fill="black")
        d.text((image.shape[1] + 30, 10), f"our filter   flagged: {sorted(flags) or 'none'}", fill="black")
        for w, (x, y) in wells.items():
            d.text((image.shape[1] + 20 + x - 8, 40 + y + photo["radius"] + 4), w, fill="black")
        name = "final_plate_filter" + (f"_hard{seed}" if hard else "") + ".png"
        pair.save(os.path.join(ROOT, "experiments", name))
        print(f"saved experiments/{name}")
        print(f"flags: {sorted(flags)}")
        print("well  recipe RYBW   camera RGB        filter RGB")
        for w in ws:
            lid = photo["liquids"][w]
            tag = "  <- target" if liquids[lid].get("is_target_recipe") else ""
            print(f"{w:4}  {str(liquids[lid]['recipe']):13} {str(before[w].astype(int)):17} {str(after[w].astype(int))}{tag}")

print(f"\nKept on the final plate alone: {kept_a / kept_b:.0%}")
print(f"Pairs of different recipes (dE00 > 5 before) that the filter makes identical: {len(merged)}")
for w1, w2, d in merged:
    print(f"  {w1}-{w2}: {d:.1f} dE00 apart on camera, 0 after")
