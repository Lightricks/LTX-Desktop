import type { EnhanceProvider } from "../../../hooks/use-prompt-enhancer-provider.ts";

/**
 * The note that names what leaves the device, or null when nothing does: a Local run keeps the
 * images on the machine, and a Gemini run uploads each one.
 */
export function sentImagesNotice(
  provider: EnhanceProvider,
  images: readonly string[],
): string | null {
  if (provider !== "api" || images.length === 0) return null;
  return `Sends ${images.join(", ")} to Gemini.`;
}
