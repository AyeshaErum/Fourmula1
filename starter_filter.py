"""STARTER FILTER. Change it, test it with evaluate.py, upload it on the challenge site.

correct(image, info) gets one camera photo of the 24-well plate and returns it corrected.
  image   numpy array, height x width x 3, uint8, RGB
  info    {"wells":   {"A1": [x, y], ...}   centre of each well in pixels
           "radius":  {"A1": r, ...}        radius of the circle that is read
           "plastic": [226, 222, 216]}      how the white plate plastic looks in good light
Return the corrected image (same shape, uint8), or (image, ["C2", ...]) to also name wells you do not trust
(glare, a shadow, text, a pipette tip...).

This starter does one thing: it finds the bare plastic between the wells and gives it back its good-light colour.
"""
import numpy as np


def plastic_now(image, wells):
    spots = []
    for row, below in zip("ABC", "BCD"):
        for col in range(1, 6):
            x, y = np.mean([wells[r + str(c)] for r in (row, below) for c in (col, col + 1)], axis=0).astype(int)
            spots.append(image[y - 3:y + 4, x - 3:x + 4].reshape(-1, 3))
    return np.median(np.concatenate(spots), axis=0)


def correct(image, info):
    gain = np.array(info["plastic"]) / np.maximum(plastic_now(image, info["wells"]), 1)
    return np.clip(image * gain, 0, 255).astype(np.uint8)
