import { ActivityCircular } from "@ds/ActivityCircular/ActivityCircular";
import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import MediaReplaceIcon from "@ds/assets/Icons/MediaReplace.svg?react";
import PhotoIcon from "@ds/assets/Icons/Photo.svg?react";
import RemoveIcon from "@ds/assets/Icons/Remove.svg?react";
import { clsx } from "clsx";
import type { ReactNode } from "react";

import type { ExploreAsset } from "@/lib/explore-contract";

import formStyles from "../FeatureFormView.module.scss";
import type { AssetRef, ValidationIssue } from "../types";
import dropStyles from "./ImageDropzone.module.scss";
import styles from "./ImageAssetField.module.scss";
import { OverlayButton } from "./OverlayButton";
import { useImageAssetField } from "./useImageAssetField";

export function ImageAssetField({
  field,
  value,
  naturalPreview = false,
  compact = false,
  issue,
  action,
  removeTooltip,
  onChange,
}: {
  field: { id: string; label: string };
  /** The Remove button's tooltip, when removing does more than clear the slot. */
  removeTooltip?: string;
  /** A way to make the image instead of uploading it: inside the empty dropzone, then beside Replace. */
  /** `overlay` is true over a filled preview, where the action must be an icon button. */
  action?: (input: {
    setAsset: (asset: ExploreAsset) => void;
    size: "sm" | "md";
    overlay: boolean;
  }) => ReactNode;
  /** Small buttons, for a narrow tile. */
  compact?: boolean;
  /** Show the whole image at its own aspect ratio, not in a fixed-height box. */
  naturalPreview?: boolean;
  value: AssetRef | null;
  issue?: ValidationIssue;
  onChange: (value: AssetRef | null) => void;
}) {
  const size = compact ? "sm" : "md";
  const media = useImageAssetField({
    value,
    issue,
    onChange,
    chooserTitle: field.label,
  });

  return (
    <div className={formStyles.field}>
      <div className={styles.labelRow}>
        <Text as="span" variant="body" size="md" className={formStyles.fieldLabel}>
          {field.label}
        </Text>
      </div>
      {/* Outside the dropzone: the Remote chooser clicks it, and that click must not reopen the library. */}
      <input
        ref={media.fileInputRef}
        className={dropStyles.hiddenInput}
        type="file"
        accept={media.accept}
      />
      <div
        className={clsx(
          dropStyles.dropzone,
          styles.overlayHost,
          media.isDragOver && dropStyles.dragOver,
        )}
        onDragEnter={media.dragHandlers.handleDragEnter}
        onDragOver={media.dragHandlers.handleDragOver}
        onDragLeave={media.dragHandlers.handleDragLeave}
        onDrop={media.dragHandlers.handleDrop}
        onClick={media.openLibrary}
        role="button"
        tabIndex={0}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            media.openLibrary();
          }
        }}
        aria-label={field.label}
      >
        {media.previewUrl ? (
          <img
            className={clsx(
              styles.preview,
              naturalPreview && styles.previewNatural,
            )}
            src={media.previewUrl}
            alt=""
          />
        ) : (
          <div className={dropStyles.empty}>
            <PhotoIcon className={dropStyles.emptyIcon} />
            <Text as="span" variant="body" size="md">
              Drop an image or browse
            </Text>
            {/* Browse sits inside the dropzone, so an empty slot is as tall as a filled one.
                A click or key here must not reach the dropzone, which opens the library. */}
            <div
              className={styles.actions}
              onClick={(event) => event.stopPropagation()}
              onKeyDown={(event) => event.stopPropagation()}
            >
              <Button
                appearance="neutral"
                hierarchy="secondary"
                size={size}
                label="Browse"
                onClick={media.openLibrary}
              />
              {action?.({ setAsset: media.acceptAsset, size, overlay: false })}
              {/* A restored value whose preview failed is still set and still sent, so it
                  must stay removable without a preview to hang the overlay on. */}
              {value != null ? (
                <Button
                  appearance="neutral"
                  hierarchy="plain"
                  size={size}
                  label="Remove"
                  aria-label={`Remove ${field.label}`}
                  title={removeTooltip}
                  onClick={media.clear}
                />
              ) : null}
            </div>
          </div>
        )}
        {media.previewUrl ? (
          // A key press here must not reach the dropzone, which opens the library.
          <div
            className={styles.overlayActions}
            onClick={(event) => event.stopPropagation()}
            onKeyDown={(event) => event.stopPropagation()}
          >
            <OverlayButton
              label="Replace"
              ariaLabel={`Replace ${field.label}`}
              icon={<MediaReplaceIcon />}
              onClick={media.openLibrary}
            />
            {action?.({ setAsset: media.acceptAsset, size, overlay: true })}
            <OverlayButton
              label={removeTooltip ?? "Remove"}
              ariaLabel={`Remove ${field.label}`}
              icon={<RemoveIcon />}
              onClick={media.clear}
            />
          </div>
        ) : null}
        {media.isBusy ? (
          <div className={styles.overlay}>
            <ActivityCircular size={28} />
          </div>
        ) : null}
      </div>
      {media.errorMessage ? (
        <span className={formStyles.fieldError}>{media.errorMessage}</span>
      ) : null}
    </div>
  );
}
