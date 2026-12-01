# Product Requirements Document — Deepfake Detector UI

**Version:** 1.0 — Draft  
**Date:** April 2026  
**Audience:** Professors / Academic reviewers  
**Stack:** React (Vite) + FastAPI + PyTorch

---

## 1. Project Overview

A two-page web application that lets reviewers upload a face image and receive a real/fake classification from a trained MobileNetV2 or ResNet18 model.

The signature interaction is a **Grad-CAM heatmap** that "peeks through" the original image on cursor hover — visually communicating where the model is looking, like layers of a sculptural face revealing its inner structure.

---

## 2. Pages

| Page | Description |
|------|-------------|
| Landing / Hero | Explains the project, shows model accuracy stats, CTA to the detector |
| Detector | Upload → inference → verdict card + hover-reveal heatmap |

---

## 3. User Flow

```
Land → Upload image → POST to FastAPI → Model runs + Grad-CAM generated → Result shown
```

1. User lands on hero page, reads project summary and model stats
2. Clicks "Try it" → goes to detector page
3. Drag-and-drops or selects a face image (JPG/PNG)
4. Selects model (MobileNetV2 or ResNet18)
5. Clicks "Analyse"
6. Verdict card appears: REAL or FAKE, confidence %, ROC-AUC badge
7. Below the image: hover over it to reveal the Grad-CAM heatmap underneath

---

## 4. Feature Requirements

| Feature | Description | Priority |
|---------|-------------|----------|
| Landing / hero page | Project overview, model accuracy (MobileNetV2 98.97%, ResNet18 98.84%), link to detector | Must |
| Image upload | Drag-and-drop zone + click-to-browse. JPG/PNG. Live preview before submission | Must |
| Model selector | Toggle between MobileNetV2 and ResNet18 before running inference | Must |
| Verdict card | REAL or FAKE label, confidence %, ROC-AUC badge. Colour-coded (warm for fake, cool for real) | Must |
| Hover-reveal heatmap | Grad-CAM heatmap beneath original image; radial spotlight follows cursor revealing heatmap underneath | Must |
| Heatmap opacity slider | Blend between full heatmap and full original image without hovering | Should |
| Download result | Export overlay (original + heatmap blended) as PNG | Should |
| Threshold slider | Reviewer adjusts classification threshold; verdict updates live | Could |
| Batch upload | Multiple images processed in sequence, results in a grid | Could |

---

## 5. Hover-Reveal Interaction Spec

This is the centrepiece interaction. Inspired by layered sculptural faces — the "real" surface conceals the "fake" evidence underneath.

### Layer stack (bottom to top)
1. **Layer 1** — Grad-CAM heatmap (jet colormap, always rendered, returned as base64 from API)
2. **Layer 2** — Original image (sits on top, full opacity by default)
3. **Mask** — Radial gradient centred on cursor, radius ~80px, feathered edges, cuts a "hole" in the top image

### Implementation
- Two absolutely-positioned `<img>` elements inside a relative container
- The top image (original) uses `-webkit-mask-image` with a `radial-gradient` that updates on `mousemove`
- Gradient: `radial-gradient(circle 80px at {x}px {y}px, transparent 0%, black 100%)`
- No canvas needed for the basic effect
- On mouse leave: mask resets to fully opaque (heatmap fully hidden)

```jsx
// React pseudocode
const handleMouseMove = (e) => {
  const rect = containerRef.current.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  setMask(`radial-gradient(circle 80px at ${x}px ${y}px, transparent 0%, black 100%)`);
};

// On the top image:
style={{ WebkitMaskImage: mask, maskImage: mask }}
```

---

## 6. Aesthetic Direction

Inspired by the layered sculptural face — dark, tactile, architectural. UI communicates "depth, truth hidden beneath surface."

| Element | Direction |
|---------|-----------|
| Palette | Near-black background (`#0d0d0d`), off-white text (`#f0ede8`), accent: heatmap red-orange (`#E24B4A`) |
| Typography | `DM Serif Display` for headings, `DM Mono` for scores/labels/data |
| Layout | Asymmetric. Large image zone left, verdict + controls right. Generous negative space |
| Motion | Heatmap reveal on hover, verdict card slides up on result, confidence bar animates fill |
| Verdict: REAL | Cool blue-white (`#85B7EB`) |
| Verdict: FAKE | Warm red-orange (`#E24B4A`) |
| Hero page | Full-width serif headline, two-column: description left, accuracy stats right |

---

## 7. API Contract

### `POST /predict`

**Request:** `multipart/form-data`
- `image` — face image file (JPG or PNG)
- `model` — `"mobilenet"` or `"resnet"`

**Response:** `application/json`
```json
{
  "label": "real",
  "confidence": 0.9874,
  "heatmap_b64": "<base64-encoded JPEG of Grad-CAM heatmap>",
  "model": "mobilenet_v2"
}
```

**Error response:**
```json
{
  "error": "No face detected / invalid image"
}
```

---

## 8. Tech Stack

### Frontend
- React (Vite)
- Plain CSS / CSS modules — no heavy UI library
- Axios for API calls
- `html2canvas` for PNG export (Download result feature)
- Google Fonts: `DM Serif Display`, `DM Mono`

### Backend
- FastAPI (Python)
- PyTorch — load `.pth` weight files
- OpenCV — convert Grad-CAM to JPEG bytes → base64
- `torchvision` — model definitions and transforms
- CORS middleware for local dev
- Uvicorn server

### Model files
- `models/mobilenet_best.pth`
- `models/resnet_best.pth`

---

## 9. Project Structure

```
deepfake-detector/
├── frontend/
│   ├── src/
│   │   ├── pages/
│   │   │   ├── Landing.jsx
│   │   │   └── Detector.jsx
│   │   ├── components/
│   │   │   ├── UploadZone.jsx
│   │   │   ├── VerdictCard.jsx
│   │   │   ├── HoverHeatmap.jsx   ← centrepiece component
│   │   │   └── ModelToggle.jsx
│   │   ├── App.jsx
│   │   └── main.jsx
│   └── vite.config.js
├── backend/
│   ├── main.py                    ← FastAPI app
│   ├── model.py                   ← build_model, GradCAM classes
│   ├── predict.py                 ← inference + heatmap generation
│   └── models/
│       ├── mobilenet_best.pth
│       └── resnet_best.pth
└── PRD.md
```

---

## 10. Out of Scope

- User accounts / authentication
- Video deepfake detection (images only)
- Model retraining from the UI
- Mobile-optimised layout (desktop-first for academic review)
- Cloud deployment (localhost demo is sufficient)

---

## 11. Model Performance (for hero page display)

| Model | Test Accuracy | ROC-AUC | F1-Real | F1-Fake |
|-------|--------------|---------|---------|---------|
| MobileNetV2 | 98.97% | 0.9995 | 0.990 | 0.990 |
| ResNet18 | 98.84% | 0.9993 | 0.988 | 0.988 |

Training dataset: 140k real and fake faces (70k/15k/15k split)  
Epochs: 10 | Batch size: 32 | Backbone unfrozen after epoch 3
