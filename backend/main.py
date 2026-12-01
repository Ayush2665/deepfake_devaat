"""FastAPI server exposing the detector for local use.

The deployed website does not call this service -- it runs the same model in the
browser via ONNX (see frontend/src/lib/detector.js). This exists so the PyTorch
model can be served locally, and so the Grad-CAM implementation the notebook
uses can be exercised directly.

Run:
    cd backend
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import UnidentifiedImageError

from model import load_model
from predict import predict_image

log = logging.getLogger("uvicorn.error")

BACKEND_DIR = Path(__file__).resolve().parent
MODEL_DIR = BACKEND_DIR / "models"

# backbone key -> (torchvision backbone name, weights filename)
BACKBONES = {
    "mobilenet": ("mobilenet_v2", "mobilenet_best.pth"),
    "resnet": ("resnet18", "resnet_best.pth"),
}

DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()
]

app = FastAPI(title="Deepfake Detector API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# Load whichever checkpoints are present. A missing file is not fatal: the
# matching model is simply reported as unavailable instead of crashing boot.
_models: dict[str, tuple] = {}
for key, (backbone, filename) in BACKBONES.items():
    path = MODEL_DIR / filename
    if not path.is_file():
        log.warning("no weights for %s at %s; that model will be unavailable", key, path)
        continue
    try:
        _models[key] = (load_model(backbone, str(path)), backbone)
        log.info("loaded %s from %s", key, path)
    except Exception:
        log.exception("could not load %s from %s", key, path)

if not _models:
    log.error("no models loaded; every /predict call will return 503")


@app.get("/health")
async def health():
    return {"status": "ok", "models": sorted(_models)}


@app.post("/predict")
async def predict(image: UploadFile = File(...), model: str = Form("mobilenet")):
    if model not in BACKBONES:
        return JSONResponse(
            status_code=400,
            content={"error": f"Unknown model '{model}'; use one of {sorted(BACKBONES)}"},
        )
    if model not in _models:
        return JSONResponse(
            status_code=503,
            content={
                "error": (
                    f"Model '{model}' has no weights on this server. "
                    f"Available: {sorted(_models) or 'none'}."
                )
            },
        )

    image_bytes = await image.read()
    if not image_bytes:
        return JSONResponse(status_code=400, content={"error": "No image uploaded"})

    chosen, backbone = _models[model]
    try:
        return predict_image(chosen, backbone, image_bytes)
    except (UnidentifiedImageError, OSError):
        return JSONResponse(status_code=400, content={"error": "Not a readable image"})
    except Exception:
        log.exception("inference failed")
        return JSONResponse(status_code=500, content={"error": "Inference failed"})
