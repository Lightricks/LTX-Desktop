import { ActivityCircular } from "@ds/ActivityCircular/ActivityCircular";
import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import { clsx } from "clsx";
import { type CSSProperties, useEffect, useState } from "react";

import { EnhanceSplitButton } from "@/components/EnhanceSplitButton";
import { enhanceActionLabel } from "@/lib/enhance-ui-copy";
import type { ExploreAsset } from "@/lib/explore-contract";
import {
  DEFAULT_IMAGE_RESOLUTION,
  type ImageResolution,
} from "@/lib/genspace-image-resolution";
import {
  type PromptHistoryEntry,
  resolvePromptProvenance,
} from "@/lib/prompt-provenance";

import {
  GENERATION_CANCEL_CONFIRMATION,
  useCancelGeneration,
} from "../../hooks/useCancelGeneration";
import { useConfirmDeleteAction } from "../../hooks/useConfirmDeleteAction";
import { useGenerationQueue } from "../../hooks/useGenerationQueue";
import { useImageEnhance } from "../../hooks/useImageEnhance";
import { useRunQueuedGenerationNow } from "../../hooks/usePauseGenerationQueue";
import { isInFlightGeneration } from "../../lib/resultsFeedModel";
import { useExploreRuntime } from "../../runtime/ExploreRuntime";
import { isHeldByQueuePause, isNextInQueue } from "../GenerationQueue/generationQueuePanelModel";

import styles from "./ImageGenerator.module.scss";
import { ImageProviderPicker } from "./ImageProviderPicker";
import { FormOptionControl } from "../../screens/Feature/fields/FormOptionControl";
import { ImageSizeFields } from "./ImageSizeFields";
import { imageCancelErrorMessage, imageFailureMessage } from "./imageFailureMessage";
import {
  type ImageAspect,
  aspectRatioNumber,
  buildTextToImageRequest,
  fittingImageResolution,
  imageSizeForAspect,
  type ImagePresetId,
  type ImagePresetOption,
} from "./imageGeneratorRequest";
import { imageCreateErrorMessage } from "./imageProviderAvailability";
import { useImageProviderChoice } from "./useImageProviderChoice";
import { useOwnedGeneration } from "./useOwnedGeneration";

export function ImageGenerator({
  initialPrompt = "",
  initialAspect = "16:9",
  onUseImage,
  useImageLabel = "Use image",
  presetOptions,
  onCloseModal,
  setShouldPreventDismiss,
}: {
  initialPrompt?: string;
  initialAspect?: ImageAspect;
  /** When set, a finished image shows this action. The caller decides where the image goes. */
  /** The finished image, and the preset it was made with. */
  onUseImage?: (asset: ExploreAsset, preset: ImagePresetId | undefined) => void;
  useImageLabel?: string;
  /** What the image is for. The picker shows only for two or more; one is used without a picker. */
  presetOptions?: readonly ImagePresetOption[];
  onCloseModal?: () => void;
  setShouldPreventDismiss?: (fn: (() => boolean) | undefined) => void;
}) {
  const runtime = useExploreRuntime();
  const providers = useImageProviderChoice();
  const {
    createError,
    generation,
    generationId,
    hasStarted,
    inFlight,
    output,
    start,
  } = useOwnedGeneration();
  const cancel = useCancelGeneration();
  const confirmDelete = useConfirmDeleteAction();
  const queue = useGenerationQueue({
    api: runtime.api,
    generationPolling: runtime.generationPolling,
    isLive: false,
  });
  const runNow = useRunQueuedGenerationNow({ api: runtime.api });
  const heldByPause = isHeldByQueuePause(generation, queue.data);
  const isCancelling =
    cancel.isPending ||
    generation?.status === "cancelling" ||
    (generation !== undefined &&
      cancel.isSuccess &&
      cancel.variables === generation.id);

  useEffect(() => {
    if (!setShouldPreventDismiss || !onCloseModal) return;
    setShouldPreventDismiss(() => {
      if (!inFlight || isCancelling) return false;
      confirmDelete(GENERATION_CANCEL_CONFIRMATION, onCloseModal);
      return true;
    });
    return () => setShouldPreventDismiss(undefined);
  }, [confirmDelete, inFlight, isCancelling, onCloseModal, setShouldPreventDismiss]);

  const [prompt, setPrompt] = useState(initialPrompt);
  const [history, setHistory] = useState<{
    entries: PromptHistoryEntry[];
    index: number;
  }>({
    entries: [],
    index: -1,
  });
  const [aspect, setAspect] = useState<ImageAspect>(initialAspect);
  const [preset, setPreset] = useState<ImagePresetId | undefined>(presetOptions?.[0]?.id);
  // The preset of the last Generate, which made the image shown.
  const [outputPreset, setOutputPreset] = useState<ImagePresetId | undefined>(undefined);
  const [resolutionChoice, setResolutionChoice] = useState<ImageResolution>(
    DEFAULT_IMAGE_RESOLUTION,
  );
  // A shape too wide for the choice shows a smaller resolution. The choice returns on a shape that fits.
  const resolution = fittingImageResolution(aspect, resolutionChoice);
  const enhance = useImageEnhance({
    prompt,
    promptHistory: history.entries,
    historyIndex: history.index,
    onPromptHistoryChange: (entries, index) => {
      setHistory({ entries, index });
      setPrompt(entries[index]?.text ?? prompt);
    },
    disabled: inFlight,
    preset,
  });

  const { provider, blockedReason } = providers;

  // As in FeatureFormScreen: Generate waits for a manual Enhance, which replaces the prompt.
  const canGenerate =
    prompt.trim().length > 0 &&
    provider !== null &&
    blockedReason === null &&
    !inFlight &&
    !enhance.isEnhancing;
  const previewUrl = output ? runtime.mediaUrlForAsset(output) : null;
  // The preview column opens on the first Generate and stays, so the card does not change size.
  const showPreview = hasStarted;
  const failed = createError !== null || generation?.status === "failed";
  const showCancel = generation !== undefined && isInFlightGeneration(generation);
  const cancelError = showCancel ? imageCancelErrorMessage(cancel, generation.id) : null;

  const generate = () => {
    if (!canGenerate || provider === null) return;
    setOutputPreset(preset);
    start(
      buildTextToImageRequest({
        prompt,
        provenance: resolvePromptProvenance(prompt, history.entries, history.index),
        size: imageSizeForAspect(aspect, resolution),
        provider,
        preset,
      }),
    );
  };

  return (
    <div className={clsx(styles.container, showPreview && styles.withPreview)}>
      <div className={styles.controls}>
        {presetOptions && presetOptions.length > 1 ? (
          <div className={styles.field}>
            <Text as="span" variant="body" size="md" className={styles.label}>
              Type
            </Text>
            <FormOptionControl
              options={presetOptions.map((option) => ({ value: option.id, label: option.label }))}
              value={preset ?? presetOptions[0]!.id}
              onChange={setPreset}
              ariaLabel="Image type"
              forcePicker
            />
          </div>
        ) : null}
        <div className={styles.field}>
          <Text as="span" variant="body" size="md" className={styles.label}>
            Prompt
          </Text>
          <textarea
            className={styles.textarea}
            value={prompt}
            placeholder="Describe the image"
            aria-label="Image prompt"
            onChange={(event) => setPrompt(event.currentTarget.value)}
          />
          {enhance.showManualEnhance ? (
            <div className={styles.enhanceRow}>
              <EnhanceSplitButton
                label={enhanceActionLabel(enhance.enhanceProvider, enhance.isEnhancing)}
                onEnhance={() => void enhance.runEnhance()}
                disabled={!enhance.canEnhance}
                isLoading={enhance.isEnhancing}
                showProviderMenu={enhance.canToggleEnhanceProvider}
                provider={enhance.enhanceProvider}
                onProviderChange={
                  enhance.canToggleEnhanceProvider
                    ? enhance.setEnhanceProvider
                    : undefined
                }
                providerOptions={enhance.enhanceProviderOptions}
              />
              {enhance.enhanceError ? (
                <span className={styles.error} role="alert">
                  {enhance.enhanceError}
                </span>
              ) : null}
            </div>
          ) : null}
        </div>

        <div className={styles.settings}>
          <ImageSizeFields
            aspect={aspect}
            resolution={resolution}
            onAspectChange={setAspect}
            onResolutionChange={setResolutionChoice}
          />
          {providers.statusFailed ? (
            <div className={styles.field}>
              <span className={styles.error} role="alert">
                Could not check the image providers.
              </span>
              <Button
                appearance="neutral"
                hierarchy="secondary"
                size="sm"
                label="Try again"
                onClick={providers.retryStatus}
              />
            </div>
          ) : null}
          {provider !== null ? (
            <div className={clsx(styles.sizeField, styles.providerField)}>
              <ImageProviderPicker
                options={providers.options}
                provider={provider}
                blockedReason={blockedReason}
                onPick={providers.pick}
                labelClassName={styles.label}
                errorClassName={styles.error}
                segmentClassName={styles.providerSegment}
                fullWidth
              />
            </div>
          ) : null}
        </div>

        {failed ? (
          <span className={styles.error} role="alert">
            {createError !== null
              ? imageCreateErrorMessage(createError, runtime.host)
              : generation
                ? imageFailureMessage(generation)
                : ""}
          </span>
        ) : null}
        {cancelError ? (
          <span className={styles.error} role="alert">
            {cancelError}
          </span>
        ) : null}
        {generation?.status === "cancelled" ? (
          <Text as="p" variant="body" size="md" className={styles.status}>
            Cancelled
          </Text>
        ) : null}
      </div>

      {showPreview ? (
        <div className={styles.field}>
          <Text as="span" variant="body" size="md" className={styles.label}>
            Image
          </Text>
          <div
            className={styles.previewFrame}
            style={{ "--image-ratio": aspectRatioNumber(aspect) } as CSSProperties}
          >
            {previewUrl ? (
              <img className={styles.preview} src={previewUrl} alt="Generated" />
            ) : null}
            {inFlight ? (
              <div className={styles.previewStatus}>
                {heldByPause ? null : <ActivityCircular size={28} />}
                <Text as="span" variant="body" size="md">
                  {heldByPause
                    ? "Queue paused"
                    : generation?.status === "queued"
                      ? isNextInQueue(generation, queue.data)
                        ? "Next in the queue"
                        : "Waiting in the queue"
                      : "Generating"}
                </Text>
                {/* Resume would also start the waiting videos after this image. */}
                {heldByPause && generation ? (
                  <Button
                    appearance="neutral"
                    hierarchy="primary"
                    size="sm"
                    label="Run this image now"
                    disabled={runNow.isPending}
                    onClick={() => runNow.mutate(generation.id)}
                  />
                ) : null}
                {heldByPause && runNow.isError && runNow.variables === generation?.id ? (
                  <span className={styles.error} role="alert">
                    Couldn’t start the image. Try again.
                  </span>
                ) : null}
              </div>
            ) : previewUrl ? null : (
              <Text as="span" variant="body" size="md" className={styles.previewEmpty}>
                No image was made
              </Text>
            )}
          </div>
        </div>
      ) : null}

      <div className={styles.actions}>
        {showCancel ? (
          <Button
            appearance="neutral"
            hierarchy="secondary"
            size="md"
            label="Cancel"
            disabled={isCancelling}
            onClick={() =>
              confirmDelete(GENERATION_CANCEL_CONFIRMATION, () =>
                cancel.mutate(generation.id),
              )
            }
          />
        ) : null}
        {output && onUseImage && !inFlight ? (
          <Button
            appearance="neutral"
            hierarchy="secondary"
            size="md"
            label={useImageLabel}
            onClick={() => onUseImage(output, outputPreset)}
          />
        ) : null}
        <Button
          appearance="brand"
          hierarchy="primary"
          size="md"
          label={generationId === null ? "Generate" : "Regenerate"}
          isLoading={inFlight}
          disabled={!canGenerate}
          onClick={generate}
        />
      </div>
    </div>
  );
}
