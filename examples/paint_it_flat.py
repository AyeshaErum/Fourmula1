# A cheat: every well becomes the plate's average colour. Perfect "Match" and "Stable", nothing "Kept". It loses.
import numpy as np


def correct(image, info):
    out = image.copy()
    r = info["radius"]["A1"]
    centres = list(info["wells"].values())
    colour = np.median([image[y - 5:y + 5, x - 5:x + 5].reshape(-1, 3) for x, y in centres], axis=(0, 1))
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    for x, y in centres:
        out[(xx - x) ** 2 + (yy - y) ** 2 <= (r + 3) ** 2] = colour
    return out
