"""Fine-tune MobileNetV2 (Ayush's notebook architecture) on the real-vs-fake face subset.

Stage 1 caches frozen-backbone GAP features (plus horizontal flips for the training
split) and trains only the classifier head on them -- cheap on CPU.
Stage 2 optionally unfreezes the last backbone blocks for a short fine-tune.

Labels follow the notebook: 0 = real, 1 = fake.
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
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

SEED = 42
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASSES = {"real": 0, "fake": 1}

val_transform = T.Compose(
    [T.Resize((224, 224)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
)


class FolderDataset(Dataset):
    def __init__(self, root: Path):
        self.items: list[tuple[Path, int]] = []
        for name, label in CLASSES.items():
            for p in sorted((root / name).glob("*.jpg")):
                self.items.append((p, label))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, label = self.items[i]
        with Image.open(path) as im:
            return val_transform(im.convert("RGB")), label


def build_model(dropout: float = 0.4) -> nn.Module:
    """Exactly the architecture in the notebook / backend/model.py."""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=dropout / 2),
        nn.Linear(256, 2),
    )
    return model


@torch.no_grad()
def cache_features(model: nn.Module, loader: DataLoader, flip: bool, tag: str):
    """Run the frozen backbone once and keep the pooled 1280-d features."""
    model.eval()
    feats, labels = [], []
    start = time.time()
    for bi, (imgs, ys) in enumerate(loader):
        batch = torch.cat([imgs, torch.flip(imgs, dims=[3])], 0) if flip else imgs
        f = model.features(batch)
        f = torch.flatten(nn.functional.adaptive_avg_pool2d(f, (1, 1)), 1)
        feats.append(f)
        labels.append(torch.cat([ys, ys], 0) if flip else ys)
        if bi % 10 == 0:
            done = (bi + 1) * loader.batch_size
            print(f"  [{tag}] {done}/{len(loader.dataset)}  {time.time()-start:.0f}s", flush=True)
    return torch.cat(feats), torch.cat(labels)


def evaluate(head: nn.Module, feats: torch.Tensor, labels: torch.Tensor) -> dict:
    head.eval()
    with torch.no_grad():
        logits = head(feats)
        probs = torch.softmax(logits, 1)[:, 1].numpy()
        preds = logits.argmax(1).numpy()
    y = labels.numpy()
    return {
        "accuracy": float((preds == y).mean()),
        "roc_auc": float(roc_auc_score(y, probs)),
        "f1_real": float(f1_score(y, preds, pos_label=0, zero_division=0)),
        "f1_fake": float(f1_score(y, preds, pos_label=1, zero_division=0)),
        "n": int(len(y)),
    }


def train_head(head, tr_f, tr_y, va_f, va_y, epochs=60, lr=1e-3):
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    best_f1, best_state, stale = -1.0, copy.deepcopy(head.state_dict()), 0
    n = len(tr_y)
    for epoch in range(epochs):
        head.train()
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            idx = perm[i : i + 128]
            opt.zero_grad()
            loss = crit(head(tr_f[idx]), tr_y[idx])
            loss.backward()
            opt.step()
        m = evaluate(head, va_f, va_y)
        score = (m["f1_real"] + m["f1_fake"]) / 2
        if score > best_f1:
            best_f1, best_state, stale = score, copy.deepcopy(head.state_dict()), 0
        else:
            stale += 1
        if epoch % 5 == 0 or stale == 0:
            print(f"  epoch {epoch:02d} val_acc={m['accuracy']:.4f} auc={m['roc_auc']:.4f}", flush=True)
        if stale >= 12:
            break
    head.load_state_dict(best_state)
    return head


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)

    model = build_model()
    loaders = {
        split: DataLoader(
            FolderDataset(args.data / split), batch_size=args.batch, shuffle=False, num_workers=2
        )
        for split in ("train", "val", "holdout")
    }
    for split, loader in loaders.items():
        print(f"{split}: {len(loader.dataset)} images", flush=True)

    cache = {}
    for split, loader in loaders.items():
        cache[split] = cache_features(model, loader, flip=(split == "train"), tag=split)
        print(f"cached {split}: {tuple(cache[split][0].shape)}", flush=True)

    head = train_head(model.classifier, *cache["train"], *cache["val"])
    model.classifier = head

    metrics = {
        "val": evaluate(head, *cache["val"]),
        "holdout": evaluate(head, *cache["holdout"]),
    }
    print(json.dumps(metrics, indent=2), flush=True)

    torch.save(model.state_dict(), args.out / "mobilenet_best.pth")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("saved", args.out / "mobilenet_best.pth", flush=True)


if __name__ == "__main__":
    main()
