import type { ReactNode } from "react";

import { Button } from "@ds/Button/Button";
import MagicWandIcon from "@ds/assets/Icons/MagicWand.svg?react";

import type { ExploreAsset } from "@/lib/explore-contract";

import {
  type ImagePresetId,
  type ImagePresetOption,
  imageAspectForVideo,
} from "../../components/ImageGenerator/imageGeneratorRequest";
import { useImageGeneratorModal } from "../../components/ImageGenerator/useImageGeneratorModal";
import { OverlayButton } from "./fields/OverlayButton";

const FRAME_FIELD_IDS: readonly string[] = ["startFrame", "endFrame"];

/**
 * Opens the image generator. The finished image fills the field.
 * It shows for everyone. The `createWithAi` flag stays so it can gate the button again.
 * Every frame and reference form reaches it through here.
 */
function CreateWithAiButton({
  slotName,
  useImageLabel,
  videoAspect,
  presetOptions,
  setAsset,
  size = "md",
  overlay = false,
}: {
  size?: "sm" | "md";
  /** An icon button over a filled image, beside Replace and Remove. */
  overlay?: boolean;
  /** The slot the image fills, such as "Subject 1". The icon has no text, so it names the slot. */
  slotName: string;
  useImageLabel: string;
  videoAspect: string;
  /** What the image is for. Without it the generator makes a plain image, as before. */
  presetOptions?: readonly ImagePresetOption[];
  setAsset: (asset: ExploreAsset, preset: ImagePresetId | undefined) => void;
}) {
  const openImageGenerator = useImageGeneratorModal();
  const open = () =>
    openImageGenerator({
      initialAspect: imageAspectForVideo(videoAspect),
      onUseImage: setAsset,
      useImageLabel,
      presetOptions,
    });
  if (overlay) {
    return (
      <OverlayButton
        label="Create with AI"
        ariaLabel={`Create ${slotName} with AI`}
        icon={<MagicWandIcon />}
        onClick={open}
      />
    );
  }
  return (
    <Button
      appearance="neutral"
      hierarchy="secondary"
      size={size}
      label="Create with AI"
      onClick={open}
    />
  );
}

/** The `imageAssetAction` of a form whose start and end frames can be made with AI. */
export function frameImageAssetAction({
  fieldId,
  label,
  values,
  setAsset,
  size,
  overlay,
}: {
  fieldId: string;
  label: string;
  values: { aspectRatio: string };
  setAsset: (asset: ExploreAsset) => void;
  size?: "sm" | "md";
  overlay?: boolean;
}): ReactNode {
  if (!FRAME_FIELD_IDS.includes(fieldId)) return null;
  return (
    <CreateWithAiButton
      slotName={label}
      useImageLabel={`Use as ${label.toLowerCase()}`}
      videoAspect={values.aspectRatio}
      setAsset={setAsset}
      size={size}
      overlay={overlay}
    />
  );
}

/**
 * The `imageAssetAction` of a form whose one image is a reference, such as Motion Track.
 * The image is not a start or end frame, so the button says reference image.
 */
export function referenceImageAssetAction({
  values,
  setAsset,
  size,
  overlay,
}: {
  values: { aspectRatio: string };
  setAsset: (asset: ExploreAsset) => void;
  size?: "sm" | "md";
  overlay?: boolean;
}): ReactNode {
  return (
    <CreateWithAiButton
      slotName="reference image"
      useImageLabel="Use as reference image"
      videoAspect={values.aspectRatio}
      setAsset={setAsset}
      size={size}
      overlay={overlay}
    />
  );
}

const MSR_SUBJECT_PRESETS: readonly ImagePresetOption[] = [
  { id: "msr-character", label: "Character" },
  { id: "msr-object", label: "Object" },
  { id: "msr-clothing", label: "Clothing" },
];
const MSR_SCENE_PRESETS: readonly ImagePresetOption[] = [{ id: "msr-background", label: "Background" }];

/**
 * The `imageAssetAction` of the Multiple Subject Reference form. A subject can be a character, an
 * object or an outfit. The scene is a background. The generator steers the image by that choice,
 * and `onPreset` hears it before the image fills the slot, so the subject's role can follow it.
 */
export function msrImageAssetAction({
  fieldId,
  label,
  values,
  setAsset,
  onPreset,
  size,
  overlay,
}: {
  fieldId: string;
  label: string;
  values: { aspectRatio: string };
  setAsset: (asset: ExploreAsset) => void;
  onPreset?: (assetId: string, preset: ImagePresetId | undefined) => void;
  size?: "sm" | "md";
  overlay?: boolean;
}): ReactNode {
  const isScene = fieldId === "scene";
  if (!isScene && !fieldId.startsWith("subject-")) return null;
  return (
    <CreateWithAiButton
      slotName={isScene ? "scene" : label}
      useImageLabel={`Use as ${isScene ? "scene" : label.toLowerCase()}`}
      videoAspect={values.aspectRatio}
      presetOptions={isScene ? MSR_SCENE_PRESETS : MSR_SUBJECT_PRESETS}
      setAsset={(asset, preset) => {
        onPreset?.(asset.id, preset);
        setAsset(asset);
      }}
      size={size}
      overlay={overlay}
    />
  );
}
