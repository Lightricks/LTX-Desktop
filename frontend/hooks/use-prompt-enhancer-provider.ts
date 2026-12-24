import { useEffect, useState } from 'react'
import { ApiClient } from '../lib/api-client'
import { useAppSettings } from '../contexts/AppSettingsContext'
import {
  type EnhanceProvider,
  defaultEnhanceProvider,
  enhanceProviderFromSettings,
  enhanceProviderSettingsPatch,
  resolveUsableEnhanceProvider,
} from '../lib/enhance-provider'
import { enhanceProviderMenuOptions } from '../lib/enhance-ui-copy'

export {
  resolveUsableEnhanceProvider,
  type EnhanceProvider,
  defaultEnhanceProvider,
} from '../lib/enhance-provider'

interface UsePromptEnhancerProviderResult {
  // Local requires the Gemma text-encoder checkpoint to be downloaded AND local generation to
  // actually be usable this run (e.g. not memory-constrained into API-only mode); API requires a
  // stored Gemini key to run API enhance; without a key the UI shows local Enhance only when available.
  hasLocalTextEncoder: boolean
  hasGeminiApiKey: boolean
  // The provider Enhance will actually use: the persisted preference when it's currently
  // choosable. API remains choosable without a key (clicking Enhance then opens Settings).
  // Local that's temporarily unavailable (e.g. memory-constrained run) falls back silently —
  // it does NOT overwrite the persisted preference, which only an explicit setProviderPreference
  // call changes.
  provider: EnhanceProvider
  // Split Enhance control: at least two of local Gemma, local Qwen and Gemini API are available.
  canToggleProvider: boolean
  // The rows of the provider menu: Local (Qwen) only once Qwen is downloaded.
  providerOptions: ReturnType<typeof enhanceProviderMenuOptions>
  setProviderPreference: (provider: EnhanceProvider) => void
}

// Single source of truth for which prompt-enhancer provider (local Gemma text encoder vs.
// Gemini's hosted API) is available and which one Enhance should use. `enabled` gates the local
// checkpoint lookup so it only fires once the enhancer could plausibly be shown for the current
// mode.
export function usePromptEnhancerProvider(enabled: boolean): UsePromptEnhancerProviderResult {
  const {
    settings: { hasGeminiApiKey, promptEnhancerProviderPreference, localPromptEnhancer },
    updateSettings,
    forceApiGenerations,
    modelsVersion,
  } = useAppSettings()

  const [isLocalEncoderUsable, setIsLocalEncoderUsable] = useState(false)
  const [hasQwen, setHasQwen] = useState(false)
  useEffect(() => {
    if (!enabled) return
    let cancelled = false
    void ApiClient.getPromptEnhancer().then((result) => {
      if (!cancelled) setHasQwen(result.ok && result.data.qwenEnhancementSupported === true)
    })
    void ApiClient.getTextEncoderRecommendation().then((result) => {
      // Deliberately not cp_to_download: the encoder that runs generations isn't always the one
      // that can enhance (LTX 2.5's encodes only, and enhances from a separate checkpoint), so
      // the backend reports enhancer availability on its own.
      if (!cancelled) {
        setIsLocalEncoderUsable(result.ok && result.data.local_enhancement_supported)
      }
    })
    return () => { cancelled = true }
    // modelsVersion: the enhancer is a download the user can make mid-session, and Enhance should
    // become available without a restart.
  }, [enabled, modelsVersion])

  // Downloaded isn't enough on its own — forceApiGenerations is the pure "insufficient memory
  // for local models this run" signal (deliberately NOT shouldVideoGenerateWithLtxApi, which
  // also folds in the user's own preference to use the LTX API for VIDEO specifically — that's
  // unrelated to whether the much smaller Gemma text encoder can run locally right now).
  const hasLocalTextEncoder = isLocalEncoderUsable && !forceApiGenerations
  const canToggleProvider = Number(hasLocalTextEncoder) + Number(hasQwen) + Number(hasGeminiApiKey) >= 2
  const preference = enhanceProviderFromSettings(promptEnhancerProviderPreference, localPromptEnhancer)
  const provider = resolveUsableEnhanceProvider({
    preference,
    hasGeminiApiKey,
    hasLocalTextEncoder,
    hasQwen,
    fallback: defaultEnhanceProvider({ hasLocalTextEncoder, hasQwen, localPromptEnhancer }),
  })

  const setProviderPreference = (next: EnhanceProvider) => {
    updateSettings(enhanceProviderSettingsPatch(next))
  }

  return {
    hasLocalTextEncoder,
    hasGeminiApiKey,
    provider,
    canToggleProvider,
    providerOptions: enhanceProviderMenuOptions(hasQwen, hasLocalTextEncoder),
    setProviderPreference,
  }
}
