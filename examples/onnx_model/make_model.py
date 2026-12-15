"""Makes model.onnx for this example: a tiny network (a 3 x 3 colour matrix and an offset, applied to every pixel).

Here the numbers are simply set by hand. In your work they would come from training, for example with PyTorch on the
photos in data/. Any framework that exports ONNX works the same way (PyTorch, TensorFlow, Keras, scikit-learn...).

    pip install torch onnx
    python make_model.py
"""
import os

import torch


class ColourMatrix(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = torch.nn.Conv2d(3, 3, kernel_size=1)  # out = M @ rgb + b, for every pixel
        with torch.no_grad():
            self.mix.weight.copy_(torch.tensor([[1.04, -0.03, -0.01], [-0.02, 1.03, -0.01], [-0.01, -0.03, 1.04]]).view(3, 3, 1, 1))
            self.mix.bias.zero_()

    def forward(self, image):  # image: 1 x 3 x H x W, values 0..1
        return self.mix(image).clamp(0, 1)


model = ColourMatrix().eval()
example = torch.rand(1, 3, 720, 1280)
torch.onnx.export(model, example, os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.onnx"), dynamo=False,
                  input_names=["image"], output_names=["corrected"], opset_version=17,
                  dynamic_axes={"image": {2: "height", 3: "width"}, "corrected": {2: "height", 3: "width"}})
print("model.onnx written")
