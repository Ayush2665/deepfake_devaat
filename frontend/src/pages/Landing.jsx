import { Link } from "react-router-dom";

import modelCard from "../modelCard.json";
import styles from "./Landing.module.css";

const pct = (v) => `${(v * 100).toFixed(2)}%`;

export default function Landing() {
  const { holdout, validation, training } = modelCard;

  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <span className="mono-label">Real vs fake faces</span>
        <Link to="/detector" className={styles.navCta}>
          Try it →
        </Link>
      </header>

      <section className={styles.hero}>
        <h1 className={styles.title}>
          Truth beneath
          <br />
          the surface
        </h1>
        <div className={styles.grid}>
          <div className={styles.copy}>
            <p>
              A fine-tuned <strong>MobileNetV2</strong> decides whether a face photo is
              real or StyleGAN-generated, and a <strong>Grad-CAM</strong> heatmap shows
              which regions drove that decision — not just the score.
            </p>
            <p>
              The network runs <strong>entirely in your browser</strong> through ONNX
              Runtime. Nothing is uploaded; the image never leaves your machine.
            </p>
            <Link to="/detector" className="btn-primary">
              Open detector
            </Link>
          </div>

          <div className={styles.stats}>
            <h2 className={styles.statsTitle}>Measured performance</h2>
            <p className={styles.statsNote}>
              Trained on {training.images.toLocaleString()} images (
              {training.per_class.toLocaleString()} per class) from the{" "}
              <em>140k real and fake faces</em> dataset. Scored on{" "}
              {holdout.n.toLocaleString()} held-out images the model never saw during
              training or validation.
            </p>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th>Split</th>
                  <th>Images</th>
                  <th>Accuracy</th>
                  <th>ROC-AUC</th>
                  <th>F1-R</th>
                  <th>F1-F</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Held-out</td>
                  <td>{holdout.n.toLocaleString()}</td>
                  <td>{pct(holdout.accuracy)}</td>
                  <td>{holdout.roc_auc.toFixed(4)}</td>
                  <td>{holdout.f1_real.toFixed(3)}</td>
                  <td>{holdout.f1_fake.toFixed(3)}</td>
                </tr>
                <tr>
                  <td>Validation</td>
                  <td>{validation.n.toLocaleString()}</td>
                  <td>{pct(validation.accuracy)}</td>
                  <td>{validation.roc_auc.toFixed(4)}</td>
                  <td>{validation.f1_real.toFixed(3)}</td>
                  <td>{validation.f1_fake.toFixed(3)}</td>
                </tr>
              </tbody>
            </table>
            <p className={styles.caveat}>
              Every fake in this dataset is StyleGAN output, so these numbers describe
              StyleGAN faces only. They say nothing about diffusion-generated images or
              ordinary camera photos.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
