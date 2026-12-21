import { useCallback, useRef, useState } from "react";

import type { PromptHistoryEntry } from "@/lib/prompt-provenance";

import type { ImagePresetId } from "../components/ImageGenerator/imageGeneratorRequest";
import { useExploreRuntime } from "../runtime/ExploreRuntime";
import {
  enhanceFailureMessage,
  historyAfterEnhance,
  shouldApplyImageEnhanceResult,
} from "./manualEnhanceOutcome";
import { useEnhanceProviderChoice } from "./useEnhanceProviderChoice";

/**
 * The Enhance button for an image prompt. The button shows only while auto-enhance is off. With
 * auto-enhance on, the backend rewrites a typed prompt when the job runs.
 */
export function useImageEnhance({
  prompt,
  promptHistory,
  historyIndex,
  onPromptHistoryChange,
  disabled,
  preset,
}: {
  prompt: string;
  promptHistory: PromptHistoryEntry[];
  historyIndex: number;
  onPromptHistoryChange: (history: PromptHistoryEntry[], index: number) => void;
  disabled: boolean;
  /** The kind of image the prompt is for. Enhance rewrites toward it. */
  preset?: ImagePresetId;
}) {
  const { api, onGeminiKeyRequired } = useExploreRuntime();
  const choice = useEnhanceProviderChoice();
  const [isEnhancing, setIsEnhancing] = useState(false);
  const [enhanceError, setEnhanceError] = useState<string | null>(null);
  // The rewrite is for the prompt and the preset it was sent with; a reply after either changed is dropped.
  const liveRef = useRef({ prompt, preset });
  liveRef.current = { prompt, preset };

  const hasPrompt = prompt.trim().length > 0;
  const providerReady =
    choice.enhanceProvider === "api" ? choice.hasGeminiApiKey : choice.hasLocalTextEncoder;
  const keyMissing = choice.enhanceProvider === "api" && !choice.hasGeminiApiKey;

  const runEnhance = useCallback(async () => {
    if (isEnhancing || !hasPrompt) return;
    setIsEnhancing(true);
    setEnhanceError(null);
    const sourcePrompt = prompt;
    const sourcePreset = preset;
    try {
      const result = await api.enhancePrompt({
        prompt: sourcePrompt,
        loraCatalogIds: [],
        provider: choice.enhanceProvider,
        mediaType: "image",
        ...(preset ? { preset } : {}),
      });
      if (!result.ok) {
        setEnhanceError(enhanceFailureMessage(result.error, onGeminiKeyRequired));
        return;
      }
      if (
        !shouldApplyImageEnhanceResult({
          livePrompt: liveRef.current.prompt,
          sourcePrompt,
          livePreset: liveRef.current.preset,
          sourcePreset,
        })
      ) {
        return;
      }
      const next = historyAfterEnhance({
        history: promptHistory,
        index: historyIndex,
        sourcePrompt,
        enhancedPrompt: result.data.enhancedPrompt,
      });
      onPromptHistoryChange(next.history, next.index);
    } catch (error) {
      setEnhanceError(error instanceof Error ? error.message : "Enhance failed.");
    } finally {
      setIsEnhancing(false);
    }
  }, [
    api,
    choice.enhanceProvider,
    hasPrompt,
    historyIndex,
    isEnhancing,
    onGeminiKeyRequired,
    onPromptHistoryChange,
    preset,
    prompt,
    promptHistory,
  ]);

  return {
    showManualEnhance: choice.showManualEnhance,
    canEnhance:
      choice.showManualEnhance &&
      hasPrompt &&
      !disabled &&
      !isEnhancing &&
      (providerReady || (keyMissing && onGeminiKeyRequired !== undefined)),
    isEnhancing,
    enhanceError,
    runEnhance,
    enhanceProvider: choice.enhanceProvider,
    canToggleEnhanceProvider: choice.canToggleEnhanceProvider,
    setEnhanceProvider: choice.setEnhanceProvider,
  };
}
