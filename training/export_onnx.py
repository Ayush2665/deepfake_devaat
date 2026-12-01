"""Export the trained detector to ONNX with Grad-CAM computed inside the graph.

Grad-CAM normally needs a backward pass. For this architecture it has a closed
form, because the head sees the backbone only through global average pooling:

    gap_k   = mean_ij A_k[i,j]
    h       = relu(W1 @ gap + b1)
    logit_c = (W2 @ h + b2)_c

so  d logit_c / d A_k[i,j] = (1/HW) * (W1^T (W2[c] * 1[h>0]))_k

The 1/HW factor is a positive constant shared by every channel, so it cancels
when the CAM is normalised by its max. That makes the CAM exactly what autograd
would produce, computable in a single forward pass -- which is what lets the
browser run it with no autograd engine.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from train import build_model


class DetectorWithCAM(nn.Module):
    """Wraps the trained model so one forward pass returns logits, probs and the CAM."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.features = model.features
        # classifier = [Dropout, Linear(1280,256), ReLU, Dropout, Linear(256,2)];
        # dropout is identity in eval mode, so only the two Linears matter.
        self.lin1: nn.Linear = model.classifier[1]
        self.lin2: nn.Linear = model.classifier[4]

    def forward(self, x: torch.Tensor):
        acts = self.features(x)                              # (N,1280,H,W)
        gap = acts.mean(dim=(2, 3))                          # (N,1280)
        h_pre = self.lin1(gap)                               # (N,256)
        logits = self.lin2(torch.relu(h_pre))                # (N,2)
        probs = torch.softmax(logits, dim=1)

        top = logits.argmax(dim=1)                           # (N,)
        w2_top = self.lin2.weight.index_select(0, top)       # (N,256)
        d_h = w2_top * (h_pre > 0).to(logits.dtype)          # (N,256)
        d_gap = d_h @ self.lin1.weight                       # (N,1280)

        cam = torch.relu((acts * d_gap[:, :, None, None]).sum(dim=1))   # (N,H,W)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return logits, probs, cam


def reference_cam(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    """Autograd Grad-CAM, matching backend/gradcam.py, used to verify the closed form."""
    acts: dict[str, torch.Tensor] = {}
    grads: dict[str, torch.Tensor] = {}
    layer = model.features[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.update(a=o.detach()))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.update(g=go[0].detach()))
    try:
        model.zero_grad()
        logits = model(x)
        idx = int(logits.argmax(dim=1).item())
        logits[0, idx].backward()
        weights = grads["g"].mean(dim=[2, 3], keepdim=True)
        cam = torch.relu((weights * acts["a"]).sum(dim=1).squeeze())
        return (cam / (cam.max() + 1e-8)).cpu().numpy()
    finally:
        h1.remove()
        h2.remove()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.manual_seed(0)
    model = build_model()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()

    wrapper = DetectorWithCAM(model).eval()

    # The closed form must reproduce autograd Grad-CAM, or the browser heatmap is a lie.
    worst = 0.0
    for _ in range(5):
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            _, _, cam_fast = wrapper(x)
        cam_ref = reference_cam(model, x)
        worst = max(worst, float(np.abs(cam_fast[0].numpy() - cam_ref).max()))
    print(f"max |closed-form CAM - autograd CAM| = {worst:.2e}")
    if worst > 1e-4:
        raise SystemExit("closed-form Grad-CAM does not match autograd; refusing to export")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        torch.randn(1, 3, 224, 224),
        str(args.out),
        input_names=["input"],
        output_names=["logits", "probs", "cam"],
        opset_version=17,
        dynamo=False,
    )
    print("wrote", args.out, f"({args.out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
