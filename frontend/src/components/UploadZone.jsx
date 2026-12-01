import { useCallback, useRef } from "react";
import styles from "./UploadZone.module.css";

export default function UploadZone({ file, previewUrl, onFile, disabled }) {
  const inputRef = useRef(null);

  const pick = useCallback(() => {
    if (!disabled) inputRef.current?.click();
  }, [disabled]);

  const onDrop = useCallback(
    (e) => {
      e.preventDefault();
      if (disabled) return;
      const f = e.dataTransfer.files?.[0];
      if (f && /^image\/(jpeg|png)$/i.test(f.type)) onFile(f);
    },
    [disabled, onFile]
  );

  const onChange = useCallback(
    (e) => {
      const f = e.target.files?.[0];
      if (f) onFile(f);
      e.target.value = "";
    },
    [onFile]
  );

  return (
    <div className={styles.wrap}>
      <span className="mono-label">Image</span>
      <div
        className={styles.zone}
        onDragOver={(e) => e.preventDefault()}
        onDrop={onDrop}
        onClick={pick}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            pick();
          }
        }}
        aria-disabled={disabled}
        data-has-file={Boolean(file)}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png"
          className={styles.input}
          onChange={onChange}
          disabled={disabled}
        />
        {previewUrl ? (
          <img src={previewUrl} alt="Preview" className={styles.preview} />
        ) : (
          <div className={styles.placeholder}>
            <p>Drop a face image here, or click to browse</p>
            <p className={styles.hint}>JPG or PNG</p>
          </div>
        )}
      </div>
    </div>
  );
}
