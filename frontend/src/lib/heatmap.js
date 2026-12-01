/**
 * Turn a raw Grad-CAM activation map into a jet-coloured image.
 *
 * The CAM comes out of the network at the backbone's spatial resolution (7x7
 * for a 224x224 input), so it is upscaled first and coloured afterwards. Doing
 * it in that order matches the notebook, which runs `cv2.resize` on the CAM
 * values and only then applies COLORMAP_JET; colouring first and scaling the
 * RGB afterwards gives visibly different edges, because jet is not linear.
 */

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);

/** OpenCV COLORMAP_JET: blue -> cyan -> yellow -> red. */
export function jet(v) {
  return [
    Math.round(255 * clamp01(1.5 - Math.abs(4 * v - 3))),
    Math.round(255 * clamp01(1.5 - Math.abs(4 * v - 2))),
    Math.round(255 * clamp01(1.5 - Math.abs(4 * v - 1))),
  ];
}

/**
 * Bilinear resample, using the half-pixel convention that OpenCV's
 * INTER_LINEAR and torch's `align_corners=False` both use.
 */
export function upscaleBilinear(src, srcW, srcH, dstW, dstH) {
  const out = new Float32Array(dstW * dstH);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;

  for (let y = 0; y < dstH; y += 1) {
    const fy = Math.min(srcH - 1, Math.max(0, (y + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(y0 + 1, srcH - 1);
    const wy = fy - y0;

    for (let x = 0; x < dstW; x += 1) {
      const fx = Math.min(srcW - 1, Math.max(0, (x + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(x0 + 1, srcW - 1);
      const wx = fx - x0;

      const top = src[y0 * srcW + x0] * (1 - wx) + src[y0 * srcW + x1] * wx;
      const bottom = src[y1 * srcW + x0] * (1 - wx) + src[y1 * srcW + x1] * wx;
      out[y * dstW + x] = top * (1 - wy) + bottom * wy;
    }
  }
  return out;
}

/** Render a CAM to a PNG data URL of `size` x `size`. */
export function camToDataUrl(cam, camW, camH, size = 224) {
  const scaled = upscaleBilinear(cam, camW, camH, size, size);
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(size, size);

  for (let i = 0; i < scaled.length; i += 1) {
    const [r, g, b] = jet(clamp01(scaled[i]));
    img.data[i * 4] = r;
    img.data[i * 4 + 1] = g;
    img.data[i * 4 + 2] = b;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL("image/png");
}
