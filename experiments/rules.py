"""Per-well colour rules for fast_eval.score_rule. Each maps own colours (Nx3, 0..1) to uint8 RGB (Nx3)."""
import cv2
import numpy as np


def to_lab(rgb01):
    return cv2.cvtColor(np.asarray(rgb01, np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)


def to_rgb8(lab):
    rgb = cv2.cvtColor(np.asarray(lab, np.float32).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    return np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)


def squeeze(L=55, chroma=1.7, snap=True, hue_step=45, chroma_step=40):
    """The current filter.py squeeze."""
    def rule(own):
        lab = to_lab(own)
        lab[:, 0] = L
        lab[:, 1:] *= chroma
        if snap:
            c = np.round(np.hypot(lab[:, 1], lab[:, 2]) / chroma_step) * chroma_step
            h = np.round(np.arctan2(lab[:, 2], lab[:, 1]) / np.radians(hue_step)) * np.radians(hue_step)
            lab[:, 1], lab[:, 2] = c * np.cos(h), c * np.sin(h)
        return to_rgb8(lab)
    return rule


def in_gamut(lab, iters=12):
    """Lower each colour's chroma (hue and lightness kept) until it fits in RGB, instead of clipping channels."""
    lab = np.asarray(lab, np.float32).copy()
    lo, hi = np.zeros(len(lab), np.float32), np.ones(len(lab), np.float32)
    def fits(scale):
        t = lab.copy()
        t[:, 1:] *= scale[:, None]
        rgb = cv2.cvtColor(t.reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)
        return ((rgb >= -0.002) & (rgb <= 1.002)).all(axis=1)
    ok = fits(hi)
    for _ in range(iters):
        mid = (lo + hi) / 2
        f = fits(mid)
        lo, hi = np.where(f, mid, lo), np.where(f, hi, mid)
    scale = np.where(ok, 1.0, lo)
    lab[:, 1:] *= scale[:, None]
    return lab


def hue_keep(L=55, dark_cut=45, dark_l=20, chroma=1.0, chroma_step=0, hue_step=0, hue_offset=0.0,
             weak_chroma=0, weak_step=90, weak_offset=22.5, gamut=True):
    """Lightness fixed (dark wells darker), chroma scaled (optionally snapped), hue kept or finely snapped, then gamut
    mapped by lowering chroma so different hues never collapse to the same clipped RGB corner."""
    def rule(own):
        lab = to_lab(own)
        dark = lab[:, 0] < dark_cut
        lab[:, 0] = np.where(dark, dark_l, L)
        c = np.hypot(lab[:, 1], lab[:, 2]) * chroma
        ang = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
        if chroma_step:
            c = np.round(c / chroma_step) * chroma_step
        if hue_step:
            weak = c <= weak_chroma
            step = np.where(weak, weak_step, hue_step)
            off = np.where(weak, weak_offset, hue_offset)
            ang = np.round((ang - off) / step) * step + off
        elif weak_chroma:  # strong colours keep their hue; only weak (pale, noisy-hue) colours are snapped
            weak = c <= weak_chroma
            snapped = np.round((ang - weak_offset) / weak_step) * weak_step + weak_offset
            ang = np.where(weak, snapped, ang)
            c = np.where(weak, np.round(c / 40) * 40, c)
        h = np.radians(ang)
        lab[:, 1], lab[:, 2] = c * np.cos(h), c * np.sin(h)
        if gamut:
            lab = in_gamut(lab)
        return to_rgb8(lab)
    return rule


def hue_levels(L=55, dark_cut=45, dark_l=20, boost=1.7, level_step=40, out_chroma=(0, 30, 60, 60, 60),
               weak_snap=0, weak_offset=22.5, dark_step=0):
    """Lightness fixed (dark wells darker); chroma becomes one of a few levels (snapped as before, then drawn at
    out_chroma[level], inside the RGB gamut); hue is kept exactly, so liquids of different hue stay apart.
    weak_snap > 0: level-1 (pale) colours get their hue snapped to that step."""
    def rule(own):
        lab = to_lab(own)
        dark = lab[:, 0] < dark_cut
        own_l = np.round(lab[:, 0] / dark_step) * dark_step if dark_step else dark_l
        lab[:, 0] = np.where(dark, own_l, L)
        level = np.clip(np.round(np.hypot(lab[:, 1], lab[:, 2]) * boost / level_step).astype(int), 0, len(out_chroma) - 1)
        c = np.array(out_chroma, np.float32)[level]
        ang = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
        if weak_snap:
            ang = np.where(level == 1, np.round((ang - weak_offset) / weak_snap) * weak_snap + weak_offset, ang)
        h = np.radians(ang)
        lab[:, 1], lab[:, 2] = c * np.cos(h), c * np.sin(h)
        return to_rgb8(in_gamut(lab))
    return rule


def squeeze_v2(L=55, chroma=1.7, hue_step=45, chroma_step=40, weak_chroma=40, weak_step=90, weak_offset=22.5,
               dark_cut=45, dark_l=20):
    """filter.py as of 18 Dec 00:28: dark wells drawn dark, weak colours get wider hue steps."""
    def rule(own):
        lab = to_lab(own)
        dark = lab[:, 0] < dark_cut
        lab[:, 0] = np.where(dark, dark_l, L)
        lab[:, 1:] *= chroma
        c = np.round(np.hypot(lab[:, 1], lab[:, 2]) / chroma_step) * chroma_step
        ang = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
        weak = c <= weak_chroma
        step, off = np.where(weak, weak_step, hue_step), np.where(weak, weak_offset, 0.0)
        h = np.radians(np.round((ang - off) / step) * step + off)
        lab[:, 1], lab[:, 2] = c * np.cos(h), c * np.sin(h)
        return to_rgb8(lab)
    return rule
