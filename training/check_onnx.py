"""Confirm the exported ONNX graph reproduces the PyTorch model on real images."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from export_onnx import DetectorWithCAM
from train import build_model, val_transform


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()

    model = build_model()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()
    wrapper = DetectorWithCAM(model).eval()

    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])

    rng = random.Random(3)
    files = []
    for cls in ("real", "fake"):
        pool = sorted((args.images / cls).glob("*.jpg"))
        files += rng.sample(pool, args.n // 2)

    worst_logit = worst_cam = 0.0
    disagree = 0
    for path in files:
        with Image.open(path) as im:
            x = val_transform(im.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            t_logits, _, t_cam = wrapper(x)
        o_logits, _, o_cam = sess.run(None, {"input": x.numpy()})

        worst_logit = max(worst_logit, float(np.abs(t_logits.numpy() - o_logits).max()))
        worst_cam = max(worst_cam, float(np.abs(t_cam.numpy() - o_cam).max()))
        if int(t_logits.argmax()) != int(o_logits.argmax()):
            disagree += 1

    print(f"images={len(files)}  max|dlogit|={worst_logit:.2e}  max|dcam|={worst_cam:.2e}")
    print(f"label disagreements: {disagree}")
    if disagree or worst_logit > 1e-3:
        raise SystemExit("ONNX export does not match PyTorch")
    print("ONNX matches PyTorch")


if __name__ == "__main__":
    main()
