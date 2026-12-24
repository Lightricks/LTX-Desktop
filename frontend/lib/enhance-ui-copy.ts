import type { EnhanceProvider } from '../hooks/use-prompt-enhancer-provider'

/** Menu above the Gen Space / Home Enhance split button. */
export const ENHANCE_VIA_MENU_TITLE = 'Enhance via'

/** API first — matches the common default when local Gemma is unavailable. */
export const ENHANCE_PROVIDER_MENU_OPTIONS: ReadonlyArray<{
  value: EnhanceProvider
  label: string
}> = [
  { value: 'api', label: 'Gemini API' },
  { value: 'local', label: 'Local (Gemma)' },
  { value: 'qwen', label: 'Local (Qwen)' },
]

/** The menu rows that can run: Local (Qwen) shows only once Qwen is downloaded. */
/**
 * The Enhance menu rows. `hasGemini` false drops Gemini API, for menus that cannot ask for a key:
 * a pick there would fall back to a local model and still save Gemini as the choice.
 */
export function enhanceProviderMenuOptions(hasQwen: boolean, hasLocal = true, hasGemini = true) {
  return ENHANCE_PROVIDER_MENU_OPTIONS.filter(
    (option) =>
      (option.value !== 'qwen' || hasQwen) &&
      (option.value !== 'local' || hasLocal) &&
      (option.value !== 'api' || hasGemini),
  )
}

/** The short name a button shows for the provider. */
function providerName(provider: EnhanceProvider): string {
  return provider === 'api' ? 'Gemini' : provider === 'qwen' ? 'Qwen' : 'Local'
}

/** The label of the Fill descriptions button. It names the provider, as Enhance does. */
export function fillDescriptionsLabel(
  provider: EnhanceProvider,
  isFilling: boolean,
): string {
  if (isFilling) return 'Filling...'
  return `Fill descriptions (${providerName(provider)})`
}

/** The tooltip of a description box's refresh button. It names the provider, as Fill does. */
export function refreshDescriptionLabel(provider: EnhanceProvider): string {
  return `Describe this image again (${providerName(provider)})`
}

export function enhanceActionLabel(
  provider: EnhanceProvider,
  isEnhancing: boolean,
): string {
  if (isEnhancing) return 'Enhancing...'
  return `Enhance (${providerName(provider)})`
}
