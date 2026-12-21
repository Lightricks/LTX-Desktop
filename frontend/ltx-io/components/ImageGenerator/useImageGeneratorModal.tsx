import { useCallback } from "react";

import type { ExploreAsset } from "@/lib/explore-contract";
import { useCardModal } from "@/ltx-io/components/shared/Modal/useCardModal";

import { ImageGenerator } from "./ImageGenerator";
import type { ImageAspect, ImagePresetId, ImagePresetOption } from "./imageGeneratorRequest";

export const IMAGE_GENERATOR_MODAL_NAME = "image-generator";

/**
 * Opens the image generator in a modal. `onUseImage` receives the finished image. The modal
 * closes after it returns.
 */
export function useImageGeneratorModal(): (input: {
  initialPrompt?: string;
  initialAspect?: ImageAspect;
  onUseImage?: (asset: ExploreAsset, preset: ImagePresetId | undefined) => void;
  useImageLabel?: string;
  presetOptions?: readonly ImagePresetOption[];
}) => void {
  const showCardModal = useCardModal(IMAGE_GENERATOR_MODAL_NAME, { closeButton: true });

  return useCallback(
    ({ initialPrompt, initialAspect, onUseImage, useImageLabel, presetOptions }) => {
      showCardModal(({ apply, cancel, setShouldPreventDismiss }) => (
        <ImageGenerator
          initialPrompt={initialPrompt}
          initialAspect={initialAspect}
          useImageLabel={useImageLabel}
          presetOptions={presetOptions}
          onCloseModal={cancel}
          setShouldPreventDismiss={setShouldPreventDismiss}
          onUseImage={
            onUseImage
              ? (asset, preset) => {
                  apply();
                  onUseImage(asset, preset);
                }
              : undefined
          }
        />
      ));
    },
    [showCardModal],
  );
}
