import { IMAGE_BLOCKED, IMAGE_BLOCKED_MESSAGE } from "../../lib/staticFailureNotices.ts";
import type { Generation } from "../../lib/resultsFeedModel";

const GENERIC_FAILURE = "The image could not be generated. Try again.";

export function imageFailureMessage(generation: Pick<Generation, "error_code">): string {
  return generation.error_code === IMAGE_BLOCKED ? IMAGE_BLOCKED_MESSAGE : GENERIC_FAILURE;
}

/** Null unless the last Cancel of this image failed. The image then still runs or waits. */
export function imageCancelErrorMessage(
  cancel: { isError: boolean; variables: string | undefined },
  generationId: string,
): string | null {
  return cancel.isError && cancel.variables === generationId
    ? "Couldn’t cancel the image. Try again."
    : null;
}
