import cv2
import numpy as np
import torch

from model import DEVICE


class GradCAM:
    """
    Generates Grad-CAM heatmaps showing which image regions
    influenced the model's real/fake decision.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_act)
        target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, m, i, o):
        self.activations = o.detach()

    def _save_grad(self, m, gi, go):
        self.gradients = go[0].detach()

    def generate(self, img_tensor, class_idx=None):
        """
        Returns:
            cam (np.ndarray): normalised heatmap, shape (H, W), values 0–1
            class_idx (int): predicted class (0=real, 1=fake)
        """
        self.model.eval()
        img_tensor = img_tensor.unsqueeze(0).to(DEVICE)
        logits = self.model(img_tensor)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1).squeeze()
        cam = torch.relu(cam)
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), class_idx


def cam_to_heatmap_bytes(cam: np.ndarray, size: int = 224) -> bytes:
    """
    Convert a raw CAM array to a JPEG-encoded heatmap (jet colormap).
    Returns bytes ready for base64 encoding.
    """
    cam_resized = cv2.resize(cam, (size, size))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    _, buffer = cv2.imencode(".jpg", heatmap)
    return buffer.tobytes()
