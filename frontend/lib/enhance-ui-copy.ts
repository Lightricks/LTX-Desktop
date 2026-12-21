import type { EnhanceProvider } from '../hooks/use-prompt-enhancer-provider'

/** Menu above the Gen Space / Home Enhance split button. */
export const ENHANCE_VIA_MENU_TITLE = 'Enhance via'

/** API first — matches the common default when local Gemma is unavailable. */
export const ENHANCE_PROVIDER_MENU_OPTIONS: ReadonlyArray<{
  value: EnhanceProvider
  label: string
}> = [
  { value: 'api', label: 'Gemini API' },
  { value: 'local', label: 'Local Gemma' },
]

/** The label of the Fill descriptions button. It names the provider, as Enhance does. */
export function fillDescriptionsLabel(
  provider: EnhanceProvider,
  isFilling: boolean,
): string {
  if (isFilling) return 'Filling...'
  return provider === 'api' ? 'Fill descriptions (Gemini)' : 'Fill descriptions (Local)'
}

/** The tooltip of a description box's refresh button. It names the provider, as Fill does. */
export function refreshDescriptionLabel(provider: EnhanceProvider): string {
  return provider === 'api'
    ? 'Describe this image again (Gemini)'
    : 'Describe this image again (Local)'
}

export function enhanceActionLabel(
  provider: EnhanceProvider,
  isEnhancing: boolean,
): string {
  if (isEnhancing) return 'Enhancing...'
  return provider === 'api' ? 'Enhance (Gemini)' : 'Enhance (Local)'
}
