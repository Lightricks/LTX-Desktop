import type { BaseEditor, Descendant } from "slate";
import type { HistoryEditor } from "slate-history";
import type { ReactEditor } from "slate-react";

import { IMAGE_MENTION } from "./msrDescriptions.ts";

export type ImageTokenElement = {
  type: "image-token";
  number: number;
  children: [{ text: "" }];
};
export type ScriptText = { text: string };
export type ScriptParagraph = {
  type: "paragraph";
  children: (ScriptText | ImageTokenElement)[];
};

declare module "slate" {
  interface CustomTypes {
    Editor: BaseEditor & ReactEditor & HistoryEditor;
    Element: ScriptParagraph | ImageTokenElement;
    Text: ScriptText;
  }
}

/** The label the LoRA reads for a reference: "Image 1", "Image 2", ... */
export function imageLabel(number: number): string {
  return `Image ${number}`;
}

export function imageToken(number: number): ImageTokenElement {
  return { type: "image-token", number, children: [{ text: "" }] };
}

export type ImageMention = { start: number; end: number; number: number };

/** Each `Image N` in the text that names one of the images. A higher N stays text. */
export function imageMentions(text: string, imageCount: number): ImageMention[] {
  return [...text.matchAll(IMAGE_MENTION)].flatMap((match) => {
    const number = Number(match[1]);
    if (number < 1 || number > imageCount) return [];
    return [{ start: match.index, end: match.index + match[0].length, number }];
  });
}

function lineToParagraph(line: string, imageCount: number): ScriptParagraph {
  const children: ScriptParagraph["children"] = [];
  let last = 0;
  for (const mention of imageMentions(line, imageCount)) {
    // Slate needs a text node on each side of an inline void, even an empty one.
    children.push({ text: line.slice(last, mention.start) }, imageToken(mention.number));
    last = mention.end;
  }
  children.push({ text: line.slice(last) });
  return { type: "paragraph", children };
}

/** The script as the editor's document: one paragraph per line, each `Image N` a token. */
export function scriptToDoc(script: string, imageCount: number): ScriptParagraph[] {
  return script.split("\n").map((line) => lineToParagraph(line, imageCount));
}

function nodeText(node: Descendant): string {
  if ("text" in node) return node.text;
  if (node.type === "image-token") return imageLabel(node.number);
  return node.children.map(nodeText).join("");
}

/**
 * The script text of a document or a copied fragment: each token back to `Image N`, one line
 * per paragraph.
 */
export function docToScript(nodes: readonly Descendant[]): string {
  return nodes.map(nodeText).join("\n");
}

export type ImageQuery = {
  /** Where the `@` is in the text before the caret. */
  start: number;
  /** The image numbers that match what follows the `@`, in order. */
  numbers: number[];
};

// The space may only follow a word, so "@ " is plain text, not a query.
const AT_QUERY = /(?:^|\s)@(?:([a-z]+)\s?)?(\d*)$/i;

/**
 * The `@` the user is typing, from the text before the caret, or null when there is none.
 * "@", "@im", "@image 2" and "@2" all open the image menu.
 */
export function matchImageQuery(textBeforeCaret: string, imageCount: number): ImageQuery | null {
  const match = AT_QUERY.exec(textBeforeCaret);
  if (match === null) return null;
  const [whole, word = "", digits = ""] = match;
  if (word !== "" && !"image".startsWith(word.toLowerCase())) return null;
  const numbers = Array.from({ length: imageCount }, (_, index) => index + 1).filter(
    (number) => digits === "" || String(number).startsWith(digits),
  );
  return { start: match.index + whole.indexOf("@"), numbers };
}

/**
 * The `@` query closed with Escape (by its key) once the text changes: it stays closed while
 * that query is there and is forgotten when the query is gone, so a new `@` opens the menu.
 */
export function stillDismissed(dismissed: string | null, query: string | null): string | null {
  return query === null ? null : dismissed;
}
