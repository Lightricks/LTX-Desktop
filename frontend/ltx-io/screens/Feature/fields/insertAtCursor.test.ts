import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { insertAtCursor } from "./insertAtCursor.ts";

describe("insertAtCursor", () => {
  it("adds a space on each side when the cursor is inside a word, so the label does not merge with it", () => {
    assert.deepEqual(insertAtCursor("close-upof", 8, 8, "Image 1"), {
      text: "close-up Image 1 of",
      caret: 17,
    });
  });
});
