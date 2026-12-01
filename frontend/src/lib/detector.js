/**
 * Runs the trained MobileNetV2 detector in the browser via ONNX Runtime Web.
 *
 * The exported graph returns logits, probabilities and the Grad-CAM map in one
 * forward pass (the CAM has a closed form for this head -- see
 * train/export_onnx.py), so no autograd is needed on the client.
 */

// wasm-only entry point: the default export also bundles the WebGL and WebGPU
// backends, which drags a ~29 MB JSEP binary into the build that we never run.
import * as ort from "onnxruntime-web/wasm";

import { camToDataUrl } from "./heatmap.js";

// No wasmPaths override: Vite resolves the runtime's `new URL(...)` reference
// and emits the .wasm as a hashed asset, so the binary can never drift from the
// JS wrapper that loads it.
ort.env.wasm.numThreads = 1; // threads would need COOP/COEP cross-origin isolation
ort.env.logLevel = "error";

const MODEL_URL = `${import.meta.env.BASE_URL}model/detector.onnx`;
const SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const LABELS = ["real", "fake"]; // index order fixed by training: 0 = real, 1 = fake

let sessionPromise = null;

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download the model (HTTP ${res.status}).`);

  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());

  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress?.(received / total);
  }

  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}

/** Downloads and compiles the model once; later calls reuse the same session. */
export function loadDetector(onProgress) {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const bytes = await fetchWithProgress(MODEL_URL, onProgress);
      return ort.InferenceSession.create(bytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
    })().catch((err) => {
      sessionPromise = null; // let the user retry after a failed download
      throw err;
    });
  }
  return sessionPromise;
}

/**
 * Resize to 224x224 and apply ImageNet normalisation, matching the
 * `Resize((224,224)) -> ToTensor -> Normalize` transform used in training.
 */
function toTensor(source) {
  const canvas = document.createElement("canvas");
  canvas.width = SIZE;
  canvas.height = SIZE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, SIZE, SIZE);

  const { data } = ctx.getImageData(0, 0, SIZE, SIZE);
  const plane = SIZE * SIZE;
  const chw = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i += 1) {
    chw[i] = (data[i * 4] / 255 - MEAN[0]) / STD[0];
    chw[i + plane] = (data[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
    chw[i + 2 * plane] = (data[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
  }
  return new ort.Tensor("float32", chw, [1, 3, SIZE, SIZE]);
}

async function decode(file) {
  if (typeof createImageBitmap === "function") {
    return createImageBitmap(file);
  }
  const url = URL.createObjectURL(file);
  try {
    return await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("That file could not be read as an image."));
      img.src = url;
    });
  } finally {
    URL.revokeObjectURL(url);
  }
}

/** Classify one image file. Returns { label, confidence, heatmapUrl, model }. */
export async function predict(file, onProgress) {
  const session = await loadDetector(onProgress);
  const bitmap = await decode(file);
  try {
    const outputs = await session.run({ input: toTensor(bitmap) });
    const probs = outputs.probs.data;
    const index = probs[1] > probs[0] ? 1 : 0;

    const camTensor = outputs.cam;
    const [, camH, camW] = camTensor.dims;

    return {
      label: LABELS[index],
      confidence: probs[index],
      heatmapUrl: camToDataUrl(camTensor.data, camW, camH, SIZE),
      model: "mobilenet_v2",
    };
  } finally {
    bitmap.close?.();
  }
}
