import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { type Descendant, Editor, Transforms, createEditor } from "slate";

import { docToScript, imageToken, scriptToDoc } from "./msrScriptTokens.ts";
import { insertImageToken, withImageTokens } from "./withImageTokens.ts";

function editorWith(script: string, imageCount: number, caret?: { line: number; offset: number }) {
  const editor = withImageTokens(createEditor(), imageCount);
  editor.children = scriptToDoc(script, imageCount) as Descendant[];
  if (caret) Transforms.select(editor, { path: [caret.line, 0], offset: caret.offset });
  else Transforms.select(editor, Editor.end(editor, []));
  return editor;
}

describe("typed image tokens", () => {
  it("turns a typed Image N into a token and keeps the caret after it", () => {
    const editor = editorWith("Wide shot, Image ", 2);
    Editor.insertText(editor, "2");
    Editor.insertText(editor, " waves");
    assert.equal(docToScript(editor.children), "Wide shot, Image 2 waves");
    assert.deepEqual(editor.children[0], {
      type: "paragraph",
      children: [{ text: "Wide shot, " }, imageToken(2), { text: " waves" }],
    });
  });

  it("does not leave the @ of a fully typed @image N in the script", () => {
    const editor = editorWith("Close-up of @image ", 2);
    Editor.insertText(editor, "2");
    assert.equal(docToScript(editor.children), "Close-up of Image 2");
  });

  it("does not put text typed on a selected token before it", () => {
    const editor = editorWith("Hello Image 1 waves", 2);
    Transforms.select(editor, { path: [0, 1, 0], offset: 0 });
    Editor.insertText(editor, "x");
    assert.equal(docToScript(editor.children), "Hello Image 1 x waves");
  });

  it("does not join a letter typed right after a token to it", () => {
    const editor = editorWith("Hello Image 1 waves", 2);
    Transforms.select(editor, { path: [0, 2], offset: 0 });
    Editor.insertText(editor, "x");
    assert.equal(docToScript(editor.children), "Hello Image 1 x waves");
  });

  it("does not turn a typed Image 10 into the Image 1 token and a 0", () => {
    // Bug caught: with two images, "Image 1" became a token and the 0 went after it.
    const editor = editorWith("Wide shot, Image ", 2);
    Editor.insertText(editor, "1");
    Editor.insertText(editor, "0");
    assert.equal(docToScript(editor.children), "Wide shot, Image 10");
    assert.deepEqual(editor.children[0], { type: "paragraph", children: [{ text: "Wide shot, Image 10" }] });
  });

  it("does not add a space before punctuation typed after a token", () => {
    const editor = editorWith("Hello Image 1 waves", 2);
    Transforms.select(editor, { path: [0, 2], offset: 0 });
    Editor.insertText(editor, ",");
    assert.equal(docToScript(editor.children), "Hello Image 1, waves");
  });

  it("does not turn Image N into a token while the keyboard is composing", () => {
    let composing = true;
    const editor = withImageTokens(createEditor(), 2, () => composing);
    editor.children = scriptToDoc("Close-up of ", 2) as Descendant[];
    Transforms.select(editor, Editor.end(editor, []));
    Editor.insertText(editor, "image2");
    assert.deepEqual(editor.children[0], {
      type: "paragraph",
      children: [{ text: "Close-up of image2" }],
    });
    composing = false;
    Editor.insertText(editor, " ");
    assert.equal(docToScript(editor.children), "Close-up of Image 2 ");
  });

  it("leaves a typed number with no image as text", () => {
    const editor = editorWith("Image ", 2);
    Editor.insertText(editor, "3");
    assert.deepEqual(editor.children[0], { type: "paragraph", children: [{ text: "Image 3" }] });
  });

  it("turns pasted lines into tokens", () => {
    const editor = editorWith("", 2);
    Editor.insertText(editor, "Image 1 hugs Image 2");
    assert.equal(docToScript(editor.children), "Image 1 hugs Image 2");
    assert.equal(
      editor.children[0] && "children" in editor.children[0]
        ? editor.children[0].children.filter((child) => "type" in child).length
        : 0,
      2,
    );
  });

  it("turns a token with no image back into text", () => {
    const editor = editorWith("", 1);
    Transforms.insertNodes(editor, imageToken(3));
    assert.equal(docToScript(editor.children), "Image 3");
    assert.deepEqual(editor.children[0], { type: "paragraph", children: [{ text: "Image 3" }] });
  });
});

describe("inserting an image token", () => {
  it("adds a space where a word touches the token, as the text insert did", () => {
    const editor = editorWith("holdsthe cup", 2, { line: 0, offset: 5 });
    insertImageToken(editor, 1);
    assert.equal(docToScript(editor.children), "holds Image 1 the cup");
  });

  it("adds no space before punctuation", () => {
    const editor = editorWith("Hello , bye", 2, { line: 0, offset: 6 });
    insertImageToken(editor, 2);
    assert.equal(docToScript(editor.children), "Hello Image 2, bye");
  });

  it("does not join the next typed word to a token at the end of a line", () => {
    const editor = editorWith("Hello ", 2);
    insertImageToken(editor, 1);
    Editor.insertText(editor, "waves");
    assert.equal(docToScript(editor.children), "Hello Image 1 waves");
  });

  it("replaces the typed @ query with the token", () => {
    const editor = editorWith("Close-up of @im", 2);
    insertImageToken(editor, 2, {
      anchor: { path: [0, 0], offset: 12 },
      focus: { path: [0, 0], offset: 15 },
    });
    assert.equal(docToScript(editor.children), "Close-up of Image 2 ");
  });

  it("puts the token at the end when the editor never had a caret", () => {
    const editor = withImageTokens(createEditor(), 2);
    editor.children = scriptToDoc("Hello", 2) as Descendant[];
    insertImageToken(editor, 1);
    assert.equal(docToScript(editor.children), "Hello Image 1 ");
  });
});
