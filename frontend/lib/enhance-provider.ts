/** "local" is the on-device Gemma, "qwen" the assistant's local Qwen, "api" Gemini. */
export type EnhanceProvider = "local" | "qwen" | "api";

export type LocalPromptEnhancer = "gemma" | "qwen";

/** Use a stored preference only when that provider can actually run. Do not persist the fallback. */
export function resolveUsableEnhanceProvider(input: {
  preference: EnhanceProvider | null | undefined;
  hasGeminiApiKey: boolean;
  hasLocalTextEncoder: boolean;
  hasQwen?: boolean;
  fallback: EnhanceProvider;
}): EnhanceProvider {
  const preferred = input.preference ?? input.fallback;
  const hasQwen = input.hasQwen ?? false;
  // The local model the fallback names comes first; the other one stands in before Gemini does.
  const fallbackIsUsableLocal =
    (input.fallback === "qwen" && hasQwen) || (input.fallback === "local" && input.hasLocalTextEncoder);
  const anyLocal: EnhanceProvider | null = fallbackIsUsableLocal
    ? input.fallback
    : input.hasLocalTextEncoder ? "local" : hasQwen ? "qwen" : null;
  if (preferred === "api" && !input.hasGeminiApiKey && anyLocal) {
    return anyLocal;
  }
  if ((preferred === "local" && !input.hasLocalTextEncoder) || (preferred === "qwen" && !hasQwen)) {
    return anyLocal ?? (input.hasGeminiApiKey ? "api" : input.fallback);
  }
  return preferred;
}

/** Whether ``provider`` can run now. Gemini without a key is not ready: Enhance then asks for one. */
export function isEnhanceProviderReady(
  provider: EnhanceProvider,
  available: { hasGeminiApiKey: boolean; hasLocalTextEncoder: boolean; hasQwen: boolean },
): boolean {
  if (provider === "api") return available.hasGeminiApiKey;
  return provider === "qwen" ? available.hasQwen : available.hasLocalTextEncoder;
}

/** The provider a saved Desktop choice stands for: "local" means the local model Settings picks. */
export function enhanceProviderFromSettings(
  preference: "local" | "api" | null | undefined,
  localPromptEnhancer: LocalPromptEnhancer | undefined,
): EnhanceProvider | null {
  if (preference === "local") return localPromptEnhancer === "qwen" ? "qwen" : "local";
  return preference === "api" ? "api" : null;
}

/** The settings patch that saves a picked provider. Picking a local model also picks it in Settings. */
export function enhanceProviderSettingsPatch(provider: EnhanceProvider): {
  promptEnhancerProviderPreference: "local" | "api";
  localPromptEnhancer?: LocalPromptEnhancer;
} {
  if (provider === "api") return { promptEnhancerProviderPreference: "api" };
  return {
    promptEnhancerProviderPreference: "local",
    localPromptEnhancer: provider === "qwen" ? "qwen" : "gemma",
  };
}

/** The provider Gen Space starts on before anything is picked: Settings chooses between two local models. */
export function defaultEnhanceProvider(available: {
  hasLocalTextEncoder: boolean;
  hasQwen: boolean;
  localPromptEnhancer: LocalPromptEnhancer | undefined;
}): EnhanceProvider {
  if (available.hasQwen && (available.localPromptEnhancer === "qwen" || !available.hasLocalTextEncoder)) return "qwen";
  return available.hasLocalTextEncoder ? "local" : "api";
}
