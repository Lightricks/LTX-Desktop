import type { ReactNode } from "react";

import styles from "./MsrImageChips.module.scss";
import { MsrImageThumb } from "./MsrImageThumb";
import { imageLabel } from "./msrScriptTokens";
import type { AssetRef } from "./types";

/** One chip per image of the cast. A click adds that image's token to the script. */
export function MsrImageChips({
  images,
  onInsert,
  disabled,
}: {
  /** The subject images in order, then the scene. */
  images: readonly AssetRef[];
  onInsert: (number: number) => void;
  disabled?: boolean;
}): ReactNode {
  if (images.length === 0) return null;
  return (
    <div className={styles.row}>
      {images.map((image, index) => (
        <button
          key={`${index}-${image.assetId}`}
          type="button"
          className={styles.chip}
          disabled={disabled}
          onClick={() => onInsert(index + 1)}
        >
          <MsrImageThumb image={image} className={styles.thumb} />
          {imageLabel(index + 1)}
        </button>
      ))}
      <span className={styles.hint}>Type @ or click an image to add it</span>
    </div>
  );
}
