"""
src/explainability.py
Grad-CAM for the CIFAKE ResNet18.
"""

import base64
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from matplotlib import colormaps


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        # Only record when gradients are being tracked (not under torch.no_grad)
        if output.requires_grad:
            self.activations = output
            output.register_hook(lambda g: setattr(self, "gradients", g))

    def __call__(self, x, class_idx=None):
        self.model.eval()
        self.model.zero_grad()
        out = self.model(x)
        if class_idx is None:
            class_idx = int(out.argmax(dim=1).item())
        out[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        probs = torch.softmax(out, dim=1)[0].detach().cpu().numpy()
        return cam.detach().cpu().numpy(), probs, class_idx


def overlay_heatmap(pil_img, cam, size=256, alpha=0.45):
    """Blend the heatmap over the image and return a base64 PNG data URL."""
    base = pil_img.convert("RGB").resize((size, size), Image.BICUBIC)
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    heat = colormaps["jet"](np.asarray(cam_img) / 255.0)[..., :3]
    heat = (heat * 255).astype(np.uint8)
    blended = (alpha * heat + (1 - alpha) * np.asarray(base)).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(blended).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
