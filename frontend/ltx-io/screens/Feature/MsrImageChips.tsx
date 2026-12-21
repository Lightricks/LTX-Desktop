import type { ReactNode } from "react";

import { useAsset } from "../../hooks/useAsset";
import { useExploreRuntime } from "../../runtime/ExploreRuntime";

import styles from "./MsrImageChips.module.scss";
import type { AssetRef } from "./types";

function ImageChip({
  label,
  image,
  onInsert,
}: {
  label: string;
  image: AssetRef;
  onInsert: () => void;
}) {
  const { mediaUrlForAsset } = useExploreRuntime();
  const asset = useAsset(image.assetId).data;
  const url = asset ? mediaUrlForAsset(asset) : null;
  return (
    <button type="button" className={styles.chip} onClick={onInsert}>
      {url ? <img className={styles.thumb} src={url} alt="" /> : null}
      {label}
    </button>
  );
}

/** One chip per image of the cast. A click writes "Image N" into the script at the cursor. */
export function MsrImageChips({
  images,
  insertText,
}: {
  /** The subject images in order, then the scene. */
  images: readonly AssetRef[];
  insertText: (text: string) => void;
}): ReactNode {
  if (images.length === 0) return null;
  return (
    <div className={styles.row}>
      {images.map((image, index) => (
        <ImageChip
          key={`${index}-${image.assetId}`}
          label={`Image ${index + 1}`}
          image={image}
          onInsert={() => insertText(`Image ${index + 1}`)}
        />
      ))}
      <span className={styles.hint}>Click to insert at the cursor</span>
    </div>
  );
}
