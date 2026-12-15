"""EXAMPLE: a filter that runs a model (ONNX). Upload this folder as a zip: filter.py + model.onnx.

    python evaluate.py examples/onnx_model          (or the zip)

Your own files are next to filter.py: find them with os.path.dirname(__file__).
"""
import os

import numpy as np
import onnxruntime

HERE = os.path.dirname(os.path.abspath(__file__))
options = onnxruntime.SessionOptions()
options.intra_op_num_threads = 2
model = onnxruntime.InferenceSession(os.path.join(HERE, "model.onnx"), options, providers=["CPUExecutionProvider"])


def plastic_now(image, wells):
    spots = []
    for row, below in zip("ABC", "BCD"):
        for col in range(1, 6):
            x, y = np.mean([wells[r + str(c)] for r in (row, below) for c in (col, col + 1)], axis=0).astype(int)
            spots.append(image[y - 3:y + 4, x - 3:x + 4].reshape(-1, 3))
    return np.median(np.concatenate(spots), axis=0)


def correct(image, info):
    balanced = image * (np.array(info["plastic"]) / np.maximum(plastic_now(image, info["wells"]), 1)) / 255  # as the starter
    tensor = np.clip(balanced, 0, 1).astype(np.float32).transpose(2, 0, 1)[None]                          # 1 x 3 x H x W
    out = model.run(None, {"image": tensor})[0][0].transpose(1, 2, 0)                                      # the model
    return (out * 255 + 0.5).astype(np.uint8)
