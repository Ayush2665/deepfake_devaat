# Deepfake Detector — real vs fake faces, with Grad-CAM

Classifies a face photo as a real photograph or a StyleGAN-generated fake, and
renders a Grad-CAM heatmap showing which regions drove the decision.

The model runs **entirely in the visitor's browser** via ONNX Runtime Web. There
is no inference server: the image never leaves the machine, and the deployed
site keeps working with nothing running anywhere else.

## Results

Trained on 5,000 images (2,500 per class), scored on 1,000 held-out images that
were never used for training or validation.

| Split | Images | Accuracy | ROC-AUC | F1 (real) | F1 (fake) |
| --- | --- | --- | --- | --- | --- |
| Held-out | 1,000 | 92.90% | 0.9830 | 0.931 | 0.927 |
| Validation | 500 | 95.00% | 0.9871 | 0.952 | 0.948 |

End-to-end check of the deployed page, driven in a real headless browser over 40
held-out images: **38/40 correct**, and **39/40 identical to the PyTorch model**.
The single difference comes from the browser's canvas resize differing slightly
from PIL's on one borderline image.

These numbers describe StyleGAN faces only. Every fake in this dataset is
StyleGAN output, so they say nothing about diffusion-generated images, face
swaps, or ordinary camera photos.

## How it works

```
image → resize 224×224 → ImageNet normalise → MobileNetV2 → verdict + Grad-CAM
```

Grad-CAM normally needs a backward pass, which ONNX Runtime Web cannot do. For
this architecture it has a closed form, because the head sees the backbone only
through global average pooling:

```
gap_k    = mean_ij A_k[i,j]
h        = relu(W1 · gap + b1)
logit_c  = (W2 · h + b2)_c

∂logit_c/∂A_k[i,j] = (1/HW) · (W1ᵀ (W2[c] ⊙ 1[h>0]))_k
```

The `1/HW` factor is a positive constant shared by every channel, so it cancels
when the CAM is normalised by its maximum. The CAM is therefore computed inside
the exported graph in a single forward pass.

This is verified, not assumed — `training/export_onnx.py` refuses to export
unless the closed form matches autograd Grad-CAM (observed max difference
`1.2e-07`), and `training/check_onnx.py` confirms ONNX Runtime reproduces
PyTorch on real images (max logit difference `1.2e-05`, zero label changes).

## Layout

```
frontend/              Vite + React site; runs the model in-browser
  src/lib/detector.js    ONNX session, preprocessing, inference
  src/lib/heatmap.js     CAM upscaling + jet colormap
  public/model/          detector.onnx (10 MB, committed)
backend/               FastAPI server for running the PyTorch model locally
  models/                mobilenet_best.pth (committed)
training/              training, export and verification scripts
notebook/              the original Colab notebook
```

## Run the site locally

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
```

No backend needed — the site is self-contained.

## Run the PyTorch backend locally

Optional. The website does not call it; it exists for local use and for
exercising the notebook's own Grad-CAM implementation.

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
curl -F image=@some_face.jpg -F model=mobilenet http://localhost:8000/predict
```

Only `mobilenet` has weights here. Requesting `resnet` returns a 503 explaining
that, rather than failing at startup. Set `ALLOWED_ORIGINS` to add CORS origins.

A locally-running backend is **not** reachable from the deployed site: Vercel
serves the page to each visitor's own browser, which cannot route to your
machine. That is why inference was moved into the browser.

## Reproduce the training

The dataset is not redistributed here. Get it from Kaggle:
[`xhlulu/140k-real-and-fake-faces`](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces).

Arrange images as `data/{train,val,holdout}/{real,fake}/*.jpg`, then:

```bash
pip install torch torchvision scikit-learn pillow numpy onnx onnxruntime
cd training
python train.py    --data ../data --out artifacts                    # frozen backbone, head only
python finetune.py --data ../data --init artifacts/mobilenet_best.pth \
                   --out artifacts_ft --epochs 3 --batch 16          # full fine-tune
python export_onnx.py --weights artifacts_ft/mobilenet_best.pth \
                      --out ../frontend/public/model/detector.onnx
```

A frozen ImageNet backbone plateaus at **82%** here — the cues separating a
StyleGAN face from a photograph are low-level texture artefacts that ImageNet
features do not isolate. Unfreezing the backbone is what produces the jump to
93%. Batch size is capped at 16 because training activations at batch 32
exceeded 3 GB.

### Dataset note

The copy of the Kaggle archive used here was truncated, and only the dataset's
`test/` directory (10,000 real + 10,000 fake) was fully intact. The train,
validation and held-out splits were therefore all drawn from that directory,
disjointly and with a fixed seed: 2,500 / 250 / 500 images per class. The
held-out images appear in no other split.

## Credits

Frontend and backend scaffolding, the PRD and the training notebook come from
[krishaa12/deepfake-real-vs-fake-face](https://github.com/krishaa12/deepfake-real-vs-fake-face).
This repository adds in-browser inference, the closed-form Grad-CAM export, the
training and verification scripts, and the trained weights.
