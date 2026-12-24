import { useCallback, useMemo, useState } from "react";

import type { EnhanceProvider } from "@/hooks/use-prompt-enhancer-provider";
import { isEnhanceProviderReady, resolveUsableEnhanceProvider } from "@/lib/enhance-provider";
import { enhanceProviderMenuOptions } from "@/lib/enhance-ui-copy";

import { useExploreRuntime } from "../runtime/ExploreRuntime";
import { resolveShowManualEnhance } from "./manualEnhanceVisibility";
import { usePromptEnhancerStatus } from "./usePromptEnhancerStatus";

/**
 * Which Enhance provider runs, which are choosable, and whether the Enhance button shows.
 * `status` is the backend status, null until it loads. The object stays the same until one of
 * its fields changes, so a screen can hand one choice to several buttons.
 */
export function useEnhanceProviderChoice() {
  const { persistEnhanceProviderPreference, readEnhanceProviderPreference, autoEnhancePrompts } =
    useExploreRuntime();
  const status = usePromptEnhancerStatus();
  const [providerOverride, setProviderOverride] = useState<EnhanceProvider | null>(
    () => readEnhanceProviderPreference?.() ?? null,
  );

  const hasGeminiApiKey = status?.hasGeminiApiKey ?? false;
  const hasLocalTextEncoder = status?.localEnhancementSupported ?? false;
  const hasQwen = status?.qwenEnhancementSupported ?? false;
  const enhanceProvider = resolveUsableEnhanceProvider({
    preference: providerOverride,
    hasGeminiApiKey,
    hasLocalTextEncoder,
    hasQwen,
    fallback: status?.defaultProvider ?? "api",
  });
  const showManualEnhance = resolveShowManualEnhance(
    autoEnhancePrompts,
    status?.showManualEnhance,
  );
  const canToggleEnhanceProvider = status?.canToggleProvider ?? false;
  // The chosen provider can run now: Gemma, Qwen, or Gemini with a key.
  const enhanceProviderReady = isEnhanceProviderReady(enhanceProvider, {
    hasGeminiApiKey,
    hasLocalTextEncoder,
    hasQwen,
  });
  const enhanceProviderOptions = useMemo(
    // Home and the phone have no way to ask for a key, so Gemini shows only once one is saved.
    () => enhanceProviderMenuOptions(hasQwen, hasLocalTextEncoder, hasGeminiApiKey),
    [hasQwen, hasLocalTextEncoder, hasGeminiApiKey],
  );

  const setEnhanceProvider = useCallback(
    (provider: EnhanceProvider) => {
      setProviderOverride(provider);
      persistEnhanceProviderPreference?.(provider);
    },
    [persistEnhanceProviderPreference],
  );

  return useMemo(
    () => ({
      hasGeminiApiKey,
      hasLocalTextEncoder,
      enhanceProvider,
      enhanceProviderReady,
      canToggleEnhanceProvider,
      enhanceProviderOptions,
      showManualEnhance,
      setEnhanceProvider,
      status,
    }),
    [
      hasGeminiApiKey,
      hasLocalTextEncoder,
      enhanceProvider,
      enhanceProviderReady,
      canToggleEnhanceProvider,
      enhanceProviderOptions,
      showManualEnhance,
      setEnhanceProvider,
      status,
    ],
  );
}

export type EnhanceProviderChoice = ReturnType<typeof useEnhanceProviderChoice>;
