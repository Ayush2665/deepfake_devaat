import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import html2canvas from "html2canvas";

import HoverHeatmap from "../components/HoverHeatmap.jsx";
import UploadZone from "../components/UploadZone.jsx";
import VerdictCard from "../components/VerdictCard.jsx";
import { loadDetector, predict } from "../lib/detector.js";
import styles from "./Detector.module.css";

export default function Detector() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [heatmapOpacity, setHeatmapOpacity] = useState(100);
  const [downloading, setDownloading] = useState(false);
  const [modelProgress, setModelProgress] = useState(0);
  const [modelReady, setModelReady] = useState(false);

  const heatmapStageRef = useRef(null);

  // Warm the model up on mount so the first Analyse is not a cold download.
  useEffect(() => {
    let cancelled = false;
    loadDetector((p) => !cancelled && setModelProgress(p))
      .then(() => !cancelled && setModelReady(true))
      .catch((e) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const onAnalyse = useCallback(async () => {
    if (!file) return;
    setError(null);
    setResult(null);
    setLoading(true);
    try {
      setResult(await predict(file, setModelProgress));
      setModelReady(true);
    } catch (e) {
      setError(e?.message || "Inference failed.");
    } finally {
      setLoading(false);
    }
  }, [file]);

  const onDownload = useCallback(async () => {
    const node = heatmapStageRef.current;
    if (!node) return;
    setDownloading(true);
    try {
      const canvas = await html2canvas(node, {
        backgroundColor: "#0d0d0d",
        scale: 2,
        useCORS: true,
      });
      const a = document.createElement("a");
      a.download = "deepfake-detector-overlay.png";
      a.href = canvas.toDataURL("image/png");
      a.click();
    } catch (e) {
      setError(e?.message || "Could not export the image.");
    } finally {
      setDownloading(false);
    }
  }, []);

  const pct = Math.round(modelProgress * 100);

  return (
    <div className="page-shell">
      <header className={styles.top}>
        <Link to="/" className={styles.back}>
          ← Back
        </Link>
        <h1 className={styles.title}>Detector</h1>
      </header>

      <div className={styles.layout}>
        <section className={styles.left}>
          <UploadZone
            file={file}
            previewUrl={previewUrl}
            onFile={setFile}
            disabled={loading}
          />
          {result && previewUrl && (
            <>
              <div className={styles.sliderBlock}>
                <label className="mono-label" htmlFor="hm-opacity">
                  Heatmap blend
                </label>
                <input
                  id="hm-opacity"
                  type="range"
                  min={0}
                  max={100}
                  value={heatmapOpacity}
                  onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
                  className={styles.slider}
                />
              </div>
              <HoverHeatmap
                exportRef={heatmapStageRef}
                originalUrl={previewUrl}
                heatmapUrl={result.heatmapUrl}
                heatmapOpacity={heatmapOpacity}
              />
              <button
                type="button"
                className="btn-ghost"
                onClick={onDownload}
                disabled={downloading}
              >
                {downloading ? "Exporting…" : "Download overlay (PNG)"}
              </button>
            </>
          )}
        </section>

        <aside className={styles.right}>
          <div className={styles.modelBlock}>
            <span className="mono-label">Model</span>
            <p className={styles.modelName}>MobileNetV2 · Grad-CAM</p>
            <p className={styles.modelNote} data-testid="model-status">
              {modelReady
                ? "Running locally in your browser."
                : `Loading model… ${pct}%`}
            </p>
          </div>

          <button
            type="button"
            className="btn-primary"
            onClick={onAnalyse}
            disabled={!file || loading}
          >
            {loading ? "Analysing…" : "Analyse"}
          </button>

          {error && <p className={styles.error}>{error}</p>}

          <VerdictCard
            label={result?.label}
            confidence={result?.confidence}
            visible={Boolean(result)}
            animKey={result ? `${result.label}-${result.confidence}` : ""}
          />
        </aside>
      </div>
    </div>
  );
}
