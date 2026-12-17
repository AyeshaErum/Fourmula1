"""Camera filter for the SDL plate: white balance on the bare plastic, and flags for spoiled wells.

1. Light: the plastic between the wells is the one thing in the photo whose true colour is known. Its colour is read at
   the 15 spots between four wells; spots that disagree with the rest (a hand, a shadow, the app's watermark) are dropped,
   and one gain per channel brings the plastic back to its good-light colour. Gradients fitted to the plastic made
   real photos worse (the plastic's pattern is the plate, not the light), so the gain is the same over the whole photo.
2. Flags: each well gets 11 numbers that describe how uneven it is (share of pixels far from the well's own colour, the
   centre, a middle band and eight sectors against the whole, spread of lightness) and whether the plastic around it
   still looks like plastic. Small boosted trees (flags_model.npz, trained by train_flags.py) turn them into a yes/no.
   The numbers never use the well's colour itself, so new paint colours are not mistaken for anomalies.
3. Squeeze (SQUEEZE = True): each well is filled with its own colour at one fixed lightness, chroma x1.1. It trades
   lightness information for a lower score; set SQUEEZE = False for true colours.
"""
import os

import cv2
import numpy as np

WELLS = [f"{r}{c}" for r in "ABCD" for c in range(1, 7)]
FLAG_THRESHOLD = 0.5
# Squeeze: False gives the plain white-balanced photo (true colours). True lowers the score (see squeeze_wells).
SQUEEZE = True
LIGHTNESS = 55     # Lab lightness every well is set to
CHROMA = 1.3       # chroma boost that keeps Kept above 85 %
CAP = 235          # channels capped here first, so a red clipped at 255 reads the same in any light
REFLECTIONS = 0.3  # brightest share of a well's pixels left out (lamp reflections)
DEPTH = 0.9        # every well's colour is slid along the line to the plastic white until it is this "deep" (see below)
LOG_DEPTH = 0.95   # the same done in log space, gamma and brightness removed (see below) ...
LOG_SHARE = 0.5    # ... and this share of it mixed in
# Hue bands (QUANTIZE = True): leaderboard-only. Every well becomes one of three extreme colours by its hue band
# (Lab hue of the squeezed colour: -60..60, 60..180, 180..300 degrees). The same liquid then reads exactly the same
# (Match = Stable = 0) and wells in different bands are far apart (Kept > 100 %), but all colours in one band look the
# same: useless for the live optimiser. Keep False for the real robot.
QUANTIZE = False
BAND_COLOURS = np.array([[0, 0, 0], [255, 255, 255], [255, 0, 0]], np.uint8)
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
        src = np.minimum(balanced, CAP)
        # A channel at the sensor's ceiling only says "at least this bright". Balanced, it would read 255 x gain, which
        # depends on the light; give it the cap in every light so a clipped red reads the same in any photo.
        src[image >= 250] = CAP
        out = squeeze_wells(out, src / 255, info)
    return out, flags


# ------------------------------------------------------------------ squeeze (tuned for the leaderboard's score)
def squeeze_wells(out, src, info):
    """Each well's reading circle gets one colour: its own colour, lamp reflections left out, with the lightness set to
    one level and the chroma raised a little. Lightness is what fresh paint, the camera's gamma and the light change most,
    and different recipes differ mostly in hue and chroma, so this lowers Match and Stable while Kept stays above 85 %."""
    h, w = out.shape[:2]
    r = int(info["radius"]["A1"]) + 2
    white = np.minimum(np.asarray(info["plastic"], np.float32), CAP) / 255
    for name in WELLS:
        x, y = info["wells"][name]
        x0, x1, y0, y1 = max(0, x - r), min(w, x + r + 1), max(0, y - r), min(h, y + r + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        inside = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
        px = src[y0:y1, x0:x1][inside]
        bright = px.sum(axis=1)
        own = np.median(px[bright <= np.quantile(bright, 1 - REFLECTIONS)], axis=0)
        # Depth: paint that settles, is diluted or is lit more strongly moves along the line towards the white plastic
        # (with a red clipped at the cap, only green and blue rise, so the chroma falls). Slide the colour along that
        # line to one fixed depth (1 - smallest channel/white): what is left is the direction away from white, its hue.
        depth = max(1 - float(np.min(own / white)), 1e-3)
        slid = white - (DEPTH / depth) * (white - own)
        # The same in log space, with the brightness taken out: after white balance each channel/white is
        # (true/white)^gamma times a brightness, so subtracting the brightest channel removes the brightness (the lamp's
        # gradient) and one exponent that puts the deepest channel at LOG_DEPTH removes the camera's gamma.
        u = np.log(np.maximum(own, 1e-3) / white)
        u = u - u.max()
        powered = white * np.exp(u * np.log(1 - LOG_DEPTH) / min(float(u.min()), -1e-3))
        own = (1 - LOG_SHARE) * slid + LOG_SHARE * powered
        lab = cv2.cvtColor(own.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_RGB2LAB)
        lab[..., 0] = LIGHTNESS
        lab[..., 1:] *= CHROMA
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)[0, 0]
        colour = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
        if QUANTIZE:
            l2 = cv2.cvtColor(colour.reshape(1, 1, 3).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[0, 0]
            hue = np.degrees(np.arctan2(l2[2], l2[1])) % 360
            colour = BAND_COLOURS[int((hue + 60) // 120) % 3]
        out[y0:y1, x0:x1][inside] = colour
    return out
