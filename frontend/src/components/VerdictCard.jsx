import { useEffect, useState } from "react";

import modelCard from "../modelCard.json";
import styles from "./VerdictCard.module.css";

export default function VerdictCard({ label, confidence, visible, animKey }) {
  const [entered, setEntered] = useState(false);

  useEffect(() => {
    if (!visible) {
      setEntered(false);
      return undefined;
    }
    setEntered(false);
    const id = requestAnimationFrame(() => setEntered(true));
    return () => cancelAnimationFrame(id);
  }, [visible, animKey]);

  if (!visible || label == null) return null;

  const isFake = label === "fake";
  const pct = Math.round(confidence * 1000) / 10;

  return (
    <div
      className={`${styles.card} ${isFake ? styles.fake : styles.real} ${
        entered ? styles.in : ""
      }`}
    >
      <div className={styles.verdictRow}>
        <span className="mono-label">Verdict</span>
        <span className={styles.verdict} data-testid="verdict">
          {isFake ? "FAKE" : "REAL"}
        </span>
      </div>
      <div className={styles.confBlock}>
        <div className={styles.confHead}>
          <span>Confidence</span>
          <span data-testid="confidence">{pct}%</span>
        </div>
        <div className={styles.barTrack}>
          <div
            className={styles.barFill}
            style={{ width: entered ? `${pct}%` : "0%" }}
            data-tone={isFake ? "fake" : "real"}
          />
        </div>
      </div>
      <div className={styles.badge}>
        <span className="mono-label">Held-out ROC-AUC</span>
        <span className={styles.roc}>{modelCard.holdout.roc_auc.toFixed(4)}</span>
      </div>
    </div>
  );
}
