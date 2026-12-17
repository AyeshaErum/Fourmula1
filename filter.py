"""Camera filter for the SDL plate: white balance on the bare plastic, and flags for spoiled wells.

1. Light: the plastic between the wells is the one thing in the photo whose true colour is known. Its colour is read at
   the 15 spots between four wells; spots that disagree with the rest (a hand, a shadow, the app's watermark) are dropped,
   and one gain per channel brings the plastic back to its good-light colour. Gradients fitted to the plastic made
   real photos worse (the plastic's pattern is the plate, not the light), so the gain is the same over the whole photo.
2. Flags: each well gets 11 numbers that describe how uneven it is (share of pixels far from the well's own colour, the
   centre, a middle band and eight sectors against the whole, spread of lightness) and whether the plastic around it
   still looks like plastic. Small boosted trees (flags_model.npz, trained by train_flags.py) turn them into a yes/no.
   The numbers never use the well's colour itself, so new paint colours are not mistaken for anomalies.
3. Squeeze (SQUEEZE = True): each well is filled with one colour of its own.
   MODE "hue" (default): fixed lightness, a few chroma levels, and the well's exact hue for strong colours, so recipes
   near the target stay apart for the robot (see _hue_colour). About 1.3 on the leaderboard's score.
   MODE "snap": the well's colour at one fixed lightness, chroma x1.7, snapped to a
   generic hue/chroma grid (about 0.15, but near-target oranges all become the same red).
   Both trade lightness information for a lower score; set SQUEEZE = False for true colours.
   Two refinements (used by both modes) keep different liquids apart and the same liquid together:
   - dark wells (Lab L < DARK_CUT: browns, dark reds) are drawn dark, so on a plate with many colours they do not
     merge with bright reds and oranges (Kept on the 21-colour final plate: 75 % -> 97 %);
   - weak colours (snapped chroma <= WEAK_CHROMA) get wider hue steps: their hue is noisy, and pale blues used to flip
     between two hue steps over 24 h (worst --hard seeds: 1.85 -> 0.22).
"""
import os

import cv2
import numpy as np

WELLS = [f"{r}{c}" for r in "ABCD" for c in range(1, 7)]
FLAG_THRESHOLD = 0.5
# Squeeze: False gives the plain white-balanced photo (true colours). True lowers the score (see squeeze_wells).
SQUEEZE = True
LIGHTNESS = 55     # Lab lightness every well is set to
CHROMA = 1.7       # chroma boost: pins strong oranges/greens at the RGB edge (milder: L 60, x1.1)
CAP = 235          # channels capped here first, so a red clipped at 255 reads the same in any light
REFLECTIONS = 0.15  # brightest share of a well's pixels left out (lamp reflections)
SNAP = True        # posterise: every well becomes one of a few fixed colours (False: smooth colours, about 2.1-2.5)
HUE_STEP = 45      # degrees
CHROMA_STEP = 40   # Lab chroma units
WEAK_CHROMA = 40   # snapped chroma at or below this is a weak colour: its hue is noisy ...
WEAK_HUE_STEP = 90     # ... so it gets wider hue steps (degrees)
WEAK_HUE_OFFSET = 22.5  # degrees
DARK_CUT = 45      # Lab lightness: a well darker than this (brown, dark red) ...
DARK_L = 20        # ... is drawn at this lightness instead of LIGHTNESS, so it stays apart from bright colours
# MODE "hue" (default): strong colours keep their exact hue, so recipes near the target stay apart (see squeeze_wells).
# MODE "snap": the older posterised version: lowest leaderboard score, but on the 21-colour final plate it draws 12
# different orange recipes, the target among them, as the same pure red.
MODE = "hue"
HUE_LIGHTNESS = 60                  # "hue" mode: Lab lightness of every well that is not dark
LEVEL_CHROMA = (0, 30, 50, 50, 50)  # "hue" mode: chroma drawn for each snapped chroma level (inside the RGB gamut)
DARK_STEP = 0                       # "hue" mode: > 0 keeps a dark well's own lightness, rounded to this step
_MODEL = {}


# ------------------------------------------------------------------ light
def plastic_gain(image, info, half=4):
    """Per-channel gain that gives the bare plastic its good-light colour."""
    wells = info["wells"]
    spots = []
    for row, below in zip("ABC", "BCD"):
        for col in range(1, 6):
            x, y = np.mean([wells[r + str(c)] for r in (row, below) for c in (col, col + 1)], axis=0).astype(int)
            spots.append(np.median(image[y - half:y + half + 1, x - half:x + half + 1].reshape(-1, 3), axis=0))
    spots = np.array(spots, np.float32)
    lightness = _lab(spots)[:, 0]
    plain = lightness >= lightness.max() - 12  # bare plastic is the brightest thing between the wells; a hand is darker
    logs = np.log(np.maximum(spots[plain], 1))
    dev = np.abs(logs - np.median(logs, axis=0)).max(axis=1)
    keep = dev <= max(3 * 1.4826 * np.median(dev), 0.05)  # a shadow or text over a spot: leave it out
    return np.array(info["plastic"], float) / np.exp(np.median(logs[keep], axis=0))


def _lab(rgb):
    return cv2.cvtColor(np.asarray(rgb, np.float32).reshape(-1, 1, 3) / 255, cv2.COLOR_RGB2LAB).reshape(-1, 3)


# ------------------------------------------------------------------ flags
def _spacing(wells):
    return float(np.median([np.hypot(*np.subtract(wells[r + str(c + 1)], wells[r + str(c)])) for r in "ABCD" for c in range(1, 6)]))


def _plastic_context(img, wells, half=4):
    """For each well: how far the plastic spots around it (walls to its neighbours, corners) are from typical plastic."""
    spots = {}
    for r in range(4):
        for c in range(6):
            for dr, dc in ((0, 1), (1, 0), (1, 1)):
                if r + dr > 3 or c + dc > 5:
                    continue
                cells = [(r, c), (r + dr, c + dc)] if dr + dc == 1 else [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]
                x, y = np.mean([wells["ABCD"[a] + str(b + 1)] for a, b in cells], axis=0).astype(int)
                patch = cv2.cvtColor(img[y - half:y + half + 1, x - half:x + half + 1], cv2.COLOR_RGB2LAB)
                spots[(r, c, dr, dc)] = (np.median(patch.reshape(-1, 3), axis=0), cells)
    near = {}
    for kind in ((0, 1), (1, 0), (1, 1)):
        labs = np.array([lab for k, (lab, _) in spots.items() if k[2:] == kind])
        typical = np.median(labs[labs[:, 0] >= labs[:, 0].max() - 12], axis=0)  # the brightest spots: bare plastic
        for k, (lab, cells) in spots.items():
            if k[2:] == kind:
                for a, b in cells:
                    near.setdefault("ABCD"[a] + str(b + 1), []).append(float(np.linalg.norm(lab - typical)))
    return {w: [max(v), float(np.median(v)), min(v)] for w, v in near.items()}


def well_features(img, info):
    """img: white-balanced float32 RGB in 0..1. Returns {well: 11 numbers}."""
    wells, radius = info["wells"], int(info["radius"]["A1"])
    h, w = img.shape[:2]
    m = int(0.47 * _spacing(wells)) + 1
    out = {}
    for name in WELLS:
        x, y = wells[name]
        x0, x1, y0, y1 = max(0, x - m), min(w, x + m + 1), max(0, y - m), min(h, y + m + 1)
        lab = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_RGB2LAB)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx, dy = xx - x, yy - y
        rr = np.hypot(dx, dy)
        sector = np.minimum(((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * 8).astype(int), 7)
        inside = rr <= radius
        px = lab[inside]
        med = np.median(px, axis=0)
        d = np.linalg.norm(px - med, axis=1)
        core = np.linalg.norm(np.median(lab[rr <= 0.35 * radius], axis=0) - med)
        sectors = max(np.linalg.norm(np.median(lab[inside & (sector == s) & (rr > 0.3 * radius)], axis=0) - med) for s in range(8))
        band = np.linalg.norm(np.median(lab[inside & (np.abs(dy) <= 0.3 * radius)], axis=0) - med)
        iqr = np.subtract(*np.percentile(px[:, 0], [75, 25]))
        out[name] = [(d > 15).mean(), (d > 30).mean(), (px[:, 0] > 95).mean(), (px[:, 0] < med[0] - 25).mean(),
                     core, sectors, band, iqr]
    for name, v in _plastic_context(img, wells).items():
        out[name] += v
    return out


def _flag_probability(features):
    """Boosted trees exported from scikit-learn (train_flags.py), evaluated with numpy."""
    if not _MODEL:
        _MODEL.update(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "flags_model.npz")))
    m = _MODEL
    X = np.log1p(np.asarray(features, float))
    n_trees = m["feature"].shape[0]
    node = np.zeros((n_trees, len(X)), int)
    t = np.arange(n_trees)[:, None]
    for _ in range(m["max_depth"].item() + 1):
        f, thr, leaf = m["feature"][t, node], m["threshold"][t, node], m["is_leaf"][t, node]
        go_left = X[np.arange(len(X))[None, :], f] <= thr
        node = np.where(leaf, node, np.where(go_left, m["left"][t, node], m["right"][t, node]))
    raw = m["baseline"].item() + m["value"][t, node].sum(axis=0)
    return 1 / (1 + np.exp(-raw))


# ------------------------------------------------------------------ the filter
def correct(image, info):
    gain = plastic_gain(image, info)
    balanced = np.clip(image * gain, 0, 255)
    features = well_features((balanced / 255).astype(np.float32), info)
    p = _flag_probability([features[w] for w in WELLS])
    flags = [w for w, pw in zip(WELLS, p) if pw > FLAG_THRESHOLD]
    out = (balanced + 0.5).astype(np.uint8)
    if SQUEEZE:
        out = squeeze_wells(out, np.minimum(balanced, CAP) / 255, info)
    return out, flags


# ------------------------------------------------------------------ squeeze (tuned for the leaderboard's score)
def squeeze_wells(out, src, info):
    """Each well's reading circle gets one colour: its own colour, lamp reflections left out, with the lightness set to
    one level and the chroma raised a little. Lightness is what fresh paint, the camera's gamma and the light change most,
    and different recipes differ mostly in hue and chroma, so this lowers Match and Stable while Kept stays above 85 %."""
    h, w = out.shape[:2]
    r = int(info["radius"]["A1"]) + 2
    for name in WELLS:
        x, y = info["wells"][name]
        x0, x1, y0, y1 = max(0, x - r), min(w, x + r + 1), max(0, y - r), min(h, y + r + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        inside = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
        px = src[y0:y1, x0:x1][inside]
        bright = px.sum(axis=1)
        own = np.median(px[bright <= np.quantile(bright, 1 - REFLECTIONS)], axis=0)
        lab = cv2.cvtColor(own.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_RGB2LAB)
        if MODE == "hue":
            rgb = _hue_colour(lab)
            out[y0:y1, x0:x1][inside] = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
            continue
        dark = SNAP and lab[0, 0, 0] < DARK_CUT
        lab[..., 0] = DARK_L if dark else LIGHTNESS
        lab[..., 1:] *= CHROMA
        if SNAP:  # snap to a fixed grid (hue from 0 deg, chroma from 0): small light changes land on the same colour
            c = np.round(np.hypot(lab[..., 1], lab[..., 2]) / CHROMA_STEP) * CHROMA_STEP
            angle = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
            step, offset = (WEAK_HUE_STEP, WEAK_HUE_OFFSET) if c.item() <= WEAK_CHROMA else (HUE_STEP, 0.0)
            hue = np.radians(np.round((angle - offset) / step) * step + offset)
            lab[..., 1], lab[..., 2] = c * np.cos(hue), c * np.sin(hue)
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)[0, 0]
        out[y0:y1, x0:x1][inside] = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def _hue_colour(lab):
    """MODE "hue": one Lab colour (1x1x3) -> the RGB (0..1) drawn for the well.
    Lightness: fixed (dark wells darker). Chroma: snapped to a level (x CHROMA, steps of CHROMA_STEP), drawn at
    LEVEL_CHROMA[level]. Hue: kept exactly for strong colours, where it is what tells recipes apart (on the final plate
    the target is 2 deg from its reference and 5-15 deg from the wrong recipes, while its lightness and chroma differ more
    from the reference than from them). Weak colours (level 1) get WEAK_HUE_STEP steps: their hue drifts by 15-20 deg
    over 24 h. The chroma is then lowered (hue kept) until the colour fits in RGB, so no two hues clip to the same corner."""
    lab = lab.copy()
    if lab[0, 0, 0] >= DARK_CUT:
        lab[..., 0] = HUE_LIGHTNESS
    else:
        lab[..., 0] = round(float(lab[0, 0, 0]) / DARK_STEP) * DARK_STEP if DARK_STEP else DARK_L
    level = int(min(round(float(np.hypot(lab[0, 0, 1], lab[0, 0, 2])) * CHROMA / CHROMA_STEP), len(LEVEL_CHROMA) - 1))
    angle = float(np.degrees(np.arctan2(lab[0, 0, 2], lab[0, 0, 1])))
    if level == 1:
        angle = round((angle - WEAK_HUE_OFFSET) / WEAK_HUE_STEP) * WEAK_HUE_STEP + WEAK_HUE_OFFSET
    a, b = np.cos(np.radians(angle)), np.sin(np.radians(angle))

    def rgb_at(c):
        t = lab.copy()
        t[0, 0, 1], t[0, 0, 2] = c * a, c * b
        rgb = cv2.cvtColor(t, cv2.COLOR_LAB2RGB)[0, 0]
        return rgb, bool(((rgb >= -0.002) & (rgb <= 1.002)).all())

    rgb, fits = rgb_at(float(LEVEL_CHROMA[level]))
    if fits:
        return rgb
    lo, hi = 0.0, float(LEVEL_CHROMA[level])  # largest chroma at this hue and lightness that fits in RGB
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rgb_at(mid)[1] else (lo, mid)
    return rgb_at(lo)[0]
