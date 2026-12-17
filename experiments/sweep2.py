"""Depth normalisation toward the plastic white before the squeeze."""
import sys

import numpy as np

from exp import evaluate, squeeze

A = sys.argv[1:] or ["2", "4", "6", "7", "11"]
W0 = np.minimum(np.array([226, 222, 216]) / 255, 235 / 255)


def srgb2lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin2srgb(c):
    c = np.maximum(c, 0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def depth_norm(own, alpha, d0, linear, W=W0):
    c = srgb2lin(own) if linear else own
    w = srgb2lin(W) if linear else W
    depth = np.clip(1 - (c / w).min(axis=1), 1e-3, None)
    s = (d0 / depth) ** alpha
    c2 = w - s[:, None] * (w - c)
    return (lin2srgb(c2) if linear else c2).astype(np.float32)


def make(alpha, d0, linear, L=60, chroma=1.1):
    return lambda o, a: squeeze(depth_norm(o, alpha, d0, linear), L=L, chroma=chroma)


if __name__ == "__main__":
    evaluate(A, "baseline")
    for linear in (False, True):
        for alpha in (0.25, 0.5, 0.75):
            for d0 in (0.5, 0.7):
                for ch in (1.0, 1.1, 1.2):
                    evaluate(A, f"lin {int(linear)} a {alpha} d0 {d0} ch {ch}", transform=make(alpha, d0, linear, chroma=ch))
