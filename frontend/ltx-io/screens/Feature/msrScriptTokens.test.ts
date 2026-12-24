import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { REMOVED_IMAGE } from "./msrDescriptions.ts";
import {
  docToScript,
  imageMentions,
  imageToken,
  matchImageQuery,
  scriptToDoc,
  stillDismissed,
} from "./msrScriptTokens.ts";

describe("script tokens", () => {
  it("sends the script it shows: shots, timings and quoted lines come back unchanged", () => {
    const script = [
      "[3s] Wide shot matching Image 4. Image 1 on the left holding Image 3, Image 2 on the right.",
      '| [3s] Close-up of Image 1, who says "Let\'s go!"',
      "",
      '| [2s] Image 2 replies "Bring it on!"',
    ].join("\n");
    assert.equal(docToScript(scriptToDoc(script, 4)), script);
  });

  it("makes each named image a token, with a text node on each side", () => {
    assert.deepEqual(scriptToDoc("Image 1 and Image 2", 2), [
      {
        type: "paragraph",
        children: [
          { text: "" },
          imageToken(1),
          { text: " and " },
          imageToken(2),
          { text: "" },
        ],
      },
    ]);
  });

  it("leaves a number with no image as text, so its warning still shows", () => {
    const doc = scriptToDoc("Image 1 meets Image 3", 2);
    assert.deepEqual(doc[0]?.children, [{ text: "" }, imageToken(1), { text: " meets Image 3" }]);
  });

  it("writes the LoRA's own label for loosely typed mentions", () => {
    assert.equal(docToScript(scriptToDoc("image1 and Image  2", 2)), "Image 1 and Image 2");
  });

  it("leaves a removed image's mark as text", () => {
    const script = `${REMOVED_IMAGE} waves at Image 1`;
    assert.equal(docToScript(scriptToDoc(script, 1)), script);
    assert.deepEqual(imageMentions(script, 1), [
      { start: script.indexOf("Image 1"), end: script.length, number: 1 },
    ]);
  });

  it("does not read Image 10 as Image 1", () => {
    assert.deepEqual(imageMentions("Image 10", 5), []);
  });
});

describe("@ image query", () => {
  it("offers every image for a bare @", () => {
    assert.deepEqual(matchImageQuery("Wide shot, @", 3), { start: 11, numbers: [1, 2, 3] });
  });

  it("filters by number and by the word image", () => {
    assert.deepEqual(matchImageQuery("@2", 3)?.numbers, [2]);
    assert.deepEqual(matchImageQuery("@im", 3)?.numbers, [1, 2, 3]);
    assert.deepEqual(matchImageQuery("@Image 3", 3)?.numbers, [3]);
    assert.deepEqual(matchImageQuery("@4", 3)?.numbers, []);
  });

  it("does not open inside a word or for other words", () => {
    assert.equal(matchImageQuery("mail@", 3), null);
    assert.equal(matchImageQuery("@cat", 3), null);
    assert.equal(matchImageQuery("@ next", 3), null);
  });

  it("opens again for a new @ typed where one closed with Escape was deleted", () => {
    // Bug caught: the Escape stuck to the spot, so the new @ there never opened the menu.
    let closed = stillDismissed("0.0:12", "0.0:12");
    assert.equal(closed, "0.0:12");
    closed = stillDismissed(closed, null);
    assert.equal(stillDismissed(closed, "0.0:12"), null);
  });

  it("does not open for an @ followed by a space", () => {
    // Bug caught: the menu stayed open on "@ " and Enter put in Image 1.
    assert.equal(matchImageQuery("Wide shot, @ ", 3), null);
  });
});
