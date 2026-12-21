/** `snippet` put in place of the selection, with a space on each side where a word touches it. */
export function insertAtCursor(
  text: string,
  start: number,
  end: number,
  snippet: string,
): { text: string; caret: number } {
  const before = text.slice(0, start);
  const after = text.slice(end);
  const lead = before !== "" && !/\s$/.test(before) ? " " : "";
  const trail = after !== "" && !/^[\s.,!?;:]/.test(after) ? " " : "";
  const head = `${before}${lead}${snippet}`;
  return { text: `${head}${trail}${after}`, caret: head.length + trail.length };
}
