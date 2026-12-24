import { defaultRangeExtractor, type Range } from "@tanstack/react-virtual";

/**
 * Adds rows that must stay mounted when they are far off screen. An index outside the list
 * is ignored.
 */
export function keepRowsMounted(range: Range, rows: readonly number[]): number[] {
  const kept = rows.filter((index) => index >= 0 && index < range.count);
  return [...new Set([...kept, ...defaultRangeExtractor(range)])].sort((a, b) => a - b);
}
