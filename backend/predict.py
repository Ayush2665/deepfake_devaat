import base64
import io

import torch
import torchvision.transforms as T
from PIL import Image

from gradcam import GradCAM, cam_to_heatmap_bytes
from model import DEVICE, get_target_layer

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

val_transform = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)

LABEL_NAMES = {0: "real", 1: "fake"}

_gradcam_cache: dict[int, GradCAM] = {}


def _get_gradcam(model, backbone: str) -> GradCAM:
    key = id(model)
    if key not in _gradcam_cache:
        _gradcam_cache[key] = GradCAM(model, get_target_layer(model, backbone))
    return _gradcam_cache[key]


def predict_image(model, backbone: str, image_bytes: bytes):
    """
    Run inference on a raw image.

    Returns:
        dict with keys: label, confidence, heatmap_b64, model
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_tensor = val_transform(img)

    with torch.no_grad():
        logits = model(img_tensor.unsqueeze(0).to(DEVICE))
        probs = torch.softmax(logits, dim=1)
        pred_idx = logits.argmax(dim=1).item()
        confidence = probs[0, pred_idx].item()

    cam_gen = _get_gradcam(model, backbone)
    cam, _ = cam_gen.generate(img_tensor, class_idx=pred_idx)

    heatmap_bytes = cam_to_heatmap_bytes(cam)
    heatmap_b64 = base64.b64encode(heatmap_bytes).decode("utf-8")

    return {
        "label": LABEL_NAMES[pred_idx],
        "confidence": round(confidence, 4),
        "heatmap_b64": heatmap_b64,
        "model": backbone,
    }
