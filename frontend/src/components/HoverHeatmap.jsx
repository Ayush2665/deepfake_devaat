import { useCallback, useRef, useState } from "react";
import styles from "./HoverHeatmap.module.css";

const RADIUS = 80;

export default function HoverHeatmap({
  originalUrl,
  heatmapUrl,
  heatmapOpacity,
  exportRef,
}) {
  const containerRef = useRef(null);
  const [mask, setMask] = useState("none");

  const assignRef = useCallback(
    (node) => {
      containerRef.current = node;
      if (typeof exportRef === "function") exportRef(node);
      else if (exportRef && "current" in exportRef) exportRef.current = node;
    },
    [exportRef]
  );

  const onMove = useCallback((e) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    setMask(
      `radial-gradient(circle ${RADIUS}px at ${x}px ${y}px, transparent 0%, black 100%)`
    );
  }, []);

  const onLeave = useCallback(() => setMask("none"), []);

  if (!originalUrl || !heatmapUrl) return null;

  const heatOpacity = Math.min(1, Math.max(0, heatmapOpacity / 100));

  return (
    <div className={styles.wrap}>
      <span className="mono-label">Grad-CAM</span>
      <p className={styles.hint}>Hover the image to reveal the heatmap beneath.</p>
      <div
        ref={assignRef}
        className={styles.stage}
        onMouseMove={onMove}
        onMouseLeave={onLeave}
      >
        <img
          src={heatmapUrl}
          alt="Grad-CAM heatmap"
          className={styles.heatmap}
          style={{ opacity: heatOpacity }}
          draggable={false}
        />
        <img
          src={originalUrl}
          alt="Original"
          className={styles.original}
          style={{ WebkitMaskImage: mask, maskImage: mask }}
          draggable={false}
        />
      </div>
    </div>
  );
}
