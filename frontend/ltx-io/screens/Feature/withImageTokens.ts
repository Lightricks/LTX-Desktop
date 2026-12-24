import { Editor, Element, Node, Path, Range, Text, Transforms } from "slate";

import { type ImageTokenElement, imageLabel, imageMentions, imageToken } from "./msrScriptTokens.ts";

/**
 * Image tokens are inline voids. Typed or pasted `Image N` text becomes a token, and a token
 * with no image (pasted from a larger cast) becomes text again. Text typed while a token is
 * selected goes after it, and a word typed right after a token gets a space first; a digit
 * joins the token back into text, so "Image 1" then "0" reads "Image 10". While a phone keyboard composes a word, the word stays text: a token
 * in its place would leave the keyboard's text on screen next to it.
 */
export function withImageTokens<T extends Editor>(
  editor: T,
  imageCount: number,
  isComposing: () => boolean = () => false,
): T {
  const { isInline, isVoid, normalizeNode, insertText } = editor;
  editor.isInline = (element) => element.type === "image-token" || isInline(element);
  editor.isVoid = (element) => element.type === "image-token" || isVoid(element);
  editor.insertText = (text, options) => {
    moveOutOfToken(editor);
    const token = isComposing() ? null : tokenBefore(editor);
    if (token !== null && /^\d/.test(text)) {
      // "Image 1" then "0" is "Image 10": the token turns back into text and is read again.
      Transforms.removeNodes(editor, { at: token[1] });
      insertText(`${imageLabel(token[0].number)}${text}`, options);
      return;
    }
    insertText(token !== null && /^\p{L}/u.test(text) ? ` ${text}` : text, options);
  };
  editor.normalizeNode = (entry, options) => {
    const [node, path] = entry;
    if (Text.isText(node) && !isComposing()) {
      const [mention] = imageMentions(node.text, imageCount);
      if (mention !== undefined) {
        // A fully typed "@Image 2" loses its `@`, as when the menu picks the image.
        const start = node.text[mention.start - 1] === "@" ? mention.start - 1 : mention.start;
        const caret = editor.selection;
        const caretInMention =
          caret !== null &&
          Range.isCollapsed(caret) &&
          Path.equals(caret.anchor.path, path) &&
          caret.anchor.offset > start &&
          caret.anchor.offset <= mention.end;
        Transforms.delete(editor, {
          at: {
            anchor: { path, offset: start },
            focus: { path, offset: mention.end },
          },
        });
        Transforms.insertNodes(editor, imageToken(mention.number), {
          at: { path, offset: start },
        });
        // The token goes before the text node when it starts it, else after the text before it.
        const tokenPath = Element.isElement(Node.get(editor, path)) ? path : Path.next(path);
        const afterPath = Path.next(tokenPath);
        if (!Node.has(editor, afterPath) || !Text.isText(Node.get(editor, afterPath))) {
          Transforms.insertNodes(editor, { text: "" }, { at: afterPath });
        }
        if (caretInMention) Transforms.select(editor, { path: afterPath, offset: 0 });
        return;
      }
    }
    if (Element.isElement(node) && node.type === "image-token" && node.number > imageCount) {
      Transforms.insertNodes(editor, { text: imageLabel(node.number) }, { at: path });
      Transforms.removeNodes(editor, { at: Path.next(path) });
      return;
    }
    normalizeNode(entry, options);
  };
  return editor;
}

/** The caret is right after a token, so a typed letter would join it in the script. */
/** The token right before a collapsed caret, or null. */
function tokenBefore(editor: Editor): [ImageTokenElement, Path] | null {
  const { selection } = editor;
  if (!selection || !Range.isCollapsed(selection) || selection.anchor.offset !== 0) return null;
  const { path } = selection.anchor;
  if (!Path.hasPrevious(path)) return null;
  const at = Path.previous(path);
  const before = Node.get(editor, at);
  return Element.isElement(before) && before.type === "image-token" ? [before, at] : null;
}

/** A caret on a token (a click selects it) moves to just after the token. */
function moveOutOfToken(editor: Editor): void {
  const token = Editor.void(editor);
  if (token) Transforms.select(editor, Editor.after(editor, token[1]) ?? Editor.end(editor, []));
}

/**
 * Puts image `number`'s token at the caret, or in place of `replace` (the typed `@` query).
 * It adds a space where a word touches it, and one after it at the end of a line, so the
 * next word typed does not join it in the script.
 */
export function insertImageToken(editor: Editor, number: number, replace?: Range): void {
  if (replace) Transforms.select(editor, replace);
  if (!editor.selection) Transforms.select(editor, Editor.end(editor, []));
  moveOutOfToken(editor);
  if (editor.selection && Range.isExpanded(editor.selection)) Transforms.delete(editor);
  const caret = editor.selection?.anchor;
  if (!caret) return;
  const text = Node.string(Node.get(editor, caret.path));
  const index = caret.path[caret.path.length - 1] ?? 0;
  const before = text.slice(0, caret.offset);
  const after = text.slice(caret.offset);
  const lead = before !== "" ? !/\s$/.test(before) : index > 0;
  const trail = after === "" || !/^[\s.,!?;:]/.test(after);
  if (lead) Transforms.insertText(editor, " ");
  Transforms.insertNodes(editor, imageToken(number));
  Transforms.move(editor);
  if (trail) Transforms.insertText(editor, " ");
}
