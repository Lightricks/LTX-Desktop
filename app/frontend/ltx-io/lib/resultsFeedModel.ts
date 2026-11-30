import type { ExploreGeneration } from "@/lib/explore-contract";

export type Generation = ExploreGeneration;

const IN_FLIGHT_STATUSES = new Set<Generation["status"]>([
  "queued",
  "running",
  "cancelling",
]);
export function isInFlightGeneration(generation: Generation): boolean {
  return IN_FLIGHT_STATUSES.has(generation.status);
}

/** Active wall time of a completed video's final attempt, measured by the queue. */
export function formatVideoGenerationTime(generation: Generation): string | null {
  const { started_at, finished_at } = generation;
  if (
    generation.status !== "succeeded" ||
    !generation.outputs.some((asset) => asset.media_kind === "video") ||
    started_at == null || finished_at == null ||
    !Number.isSafeInteger(started_at) || !Number.isSafeInteger(finished_at) ||
    started_at < 0 || finished_at < started_at
  ) return null;

  const seconds = Math.round((finished_at - started_at) / 1000);
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor(seconds / 60) % 60;
  if (hours > 0) return `${hours}h ${minutes}m ${seconds % 60}sec`;
  if (minutes > 0) return `${minutes}m ${seconds % 60}sec`;
  return `${seconds}sec`;
}

/** True when a later snapshot contains a succeeded id the earlier one did not. */
export function hasNewSucceededGeneration(
  previous: readonly Generation[] | undefined,
  next: readonly Generation[] | undefined,
): boolean {
  if (previous == null || next == null) return false;
  const previouslySucceeded = new Set(
    previous
      .filter((generation) => generation.status === "succeeded")
      .map((generation) => generation.id),
  );
  return next.some(
    (generation) =>
      generation.status === "succeeded" &&
      !previouslySucceeded.has(generation.id),
  );
}

/**
 * Read a generation's `spec.params` as a plain object, or null when absent.
 * Accepts `unknown` so it also guards specs hydrated from untyped sources
 * (e.g. a definition's `fromGeneration(spec: unknown)`).
 */
export function readGenerationParams(spec: unknown): Record<string, unknown> | null {
  if (!spec || typeof spec !== "object") return null;
  const params = (spec as { params?: unknown }).params;
  if (!params || typeof params !== "object" || Array.isArray(params)) {
    return null;
  }
  return params as Record<string, unknown>;
}
