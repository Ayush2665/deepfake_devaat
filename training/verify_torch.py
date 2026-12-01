"""Reference predictions from the PyTorch checkpoint, for the same images the
browser is given. Any disagreement between the two is a port bug, not noise."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image

from train import build_model, val_transform

LABELS = ["real", "fake"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, required=True)
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--list-out", type=Path, required=True)
    ap.add_argument("--pred-out", type=Path, required=True)
    args = ap.parse_args()

    model = build_model()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()

    rng = random.Random(7)
    manifest, preds = [], {}
    for cls in ("real", "fake"):
        files = sorted((args.holdout / cls).glob("*.jpg"))
        for path in rng.sample(files, args.per_class):
            with Image.open(path) as im:
                tensor = val_transform(im.convert("RGB")).unsqueeze(0)
            with torch.no_grad():
                probs = torch.softmax(model(tensor), 1)[0]
            idx = int(probs.argmax())
            manifest.append({"name": path.name, "path": str(path.resolve()), "truth": cls})
            preds[path.name] = {
                "truth": cls,
                "label": LABELS[idx],
                "confidence": round(float(probs[idx]), 4),
            }

    args.list_out.write_text(json.dumps(manifest, indent=2))
    args.pred_out.write_text(json.dumps(preds, indent=2))
    correct = sum(p["label"] == p["truth"] for p in preds.values())
    print(f"torch: {correct}/{len(preds)} correct on this sample")


if __name__ == "__main__":
    main()
