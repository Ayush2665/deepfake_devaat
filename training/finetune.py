"""Fine-tune the whole MobileNetV2 backbone, starting from the head-only checkpoint.

A frozen ImageNet backbone only reaches ~84% here: the cues that separate a
StyleGAN face from a photograph are low-level texture artefacts that ImageNet
features do not isolate on their own. Unfreezing the backbone lets those filters
adapt, which is where the accuracy comes from.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from train import CLASSES, IMAGENET_MEAN, IMAGENET_STD, SEED, build_model, val_transform

train_transform = T.Compose(
    [
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


class ImageFolderSplit(Dataset):
    def __init__(self, root: Path, transform):
        self.transform = transform
        self.items: list[tuple[Path, int]] = []
        for name, label in CLASSES.items():
            for p in sorted((root / name).glob("*.jpg")):
                self.items.append((p, label))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, label = self.items[i]
        with Image.open(path) as im:
            return self.transform(im.convert("RGB")), label


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> dict:
    model.eval()
    probs, preds, ys = [], [], []
    for imgs, labels in loader:
        logits = model(imgs)
        probs.append(torch.softmax(logits, 1)[:, 1])
        preds.append(logits.argmax(1))
        ys.append(labels)
    probs = torch.cat(probs).numpy()
    preds = torch.cat(preds).numpy()
    y = torch.cat(ys).numpy()
    return {
        "accuracy": float((preds == y).mean()),
        "roc_auc": float(roc_auc_score(y, probs)),
        "f1_real": float(f1_score(y, preds, pos_label=0, zero_division=0)),
        "f1_fake": float(f1_score(y, preds, pos_label=1, zero_division=0)),
        "n": int(len(y)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)

    model = build_model()
    model.load_state_dict(torch.load(args.init, map_location="cpu"))

    train_loader = DataLoader(
        ImageFolderSplit(args.data / "train", train_transform),
        batch_size=args.batch, shuffle=True, num_workers=2, drop_last=True,
    )
    val_loader = DataLoader(
        ImageFolderSplit(args.data / "val", val_transform),
        batch_size=args.batch, shuffle=False, num_workers=2,
    )
    hold_loader = DataLoader(
        ImageFolderSplit(args.data / "holdout", val_transform),
        batch_size=args.batch, shuffle=False, num_workers=2,
    )

    # Low LR on pretrained filters, higher on the freshly trained head.
    opt = torch.optim.Adam(
        [
            {"params": model.features.parameters(), "lr": 3e-5},
            {"params": model.classifier.parameters(), "lr": 3e-4},
        ],
        weight_decay=1e-4,
    )
    crit = nn.CrossEntropyLoss()

    best = evaluate(model, val_loader)
    best_state = copy.deepcopy(model.state_dict())
    print(f"start  val_acc={best['accuracy']:.4f} auc={best['roc_auc']:.4f}", flush=True)

    for epoch in range(args.epochs):
        model.train()
        t0, seen, correct = time.time(), 0, 0
        for bi, (imgs, labels) in enumerate(train_loader):
            opt.zero_grad()
            logits = model(imgs)
            loss = crit(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            seen += labels.size(0)
            correct += int((logits.argmax(1) == labels).sum())
            if bi % 20 == 0:
                print(
                    f"  e{epoch} {seen}/{len(train_loader.dataset)} "
                    f"loss={loss.item():.4f} acc={correct/seen:.4f} {time.time()-t0:.0f}s",
                    flush=True,
                )

        m = evaluate(model, val_loader)
        print(f"epoch {epoch}: val_acc={m['accuracy']:.4f} auc={m['roc_auc']:.4f}", flush=True)
        if (m["f1_real"] + m["f1_fake"]) > (best["f1_real"] + best["f1_fake"]):
            best, best_state = m, copy.deepcopy(model.state_dict())
            print("  ^ new best", flush=True)

    model.load_state_dict(best_state)
    metrics = {"validation": best, "holdout": evaluate(model, hold_loader)}
    metrics["training"] = {
        "images": len(train_loader.dataset),
        "per_class": len(train_loader.dataset) // 2,
        "epochs": args.epochs,
    }
    print(json.dumps(metrics, indent=2), flush=True)

    torch.save(model.state_dict(), args.out / "mobilenet_best.pth")
    (args.out / "modelCard.json").write_text(json.dumps(metrics, indent=2))
    print("saved", args.out / "mobilenet_best.pth", flush=True)


if __name__ == "__main__":
    main()
