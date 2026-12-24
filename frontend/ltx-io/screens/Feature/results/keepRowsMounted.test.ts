import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { keepRowsMounted } from "./keepRowsMounted.ts";

describe("keepRowsMounted", () => {
  it("keeps a fullscreen row that is far off screen, and ignores an index outside the list", () => {
    // Bug caught: fullscreen resizes the feed, the row leaves the range and is removed, and the
    // browser then stops the fullscreen.
    const range = { startIndex: 5, endIndex: 7, overscan: 1, count: 20 };

    assert.deepEqual(keepRowsMounted(range, [0, 15]), [0, 4, 5, 6, 7, 8, 15]);
    // Not in fullscreen (-1), or a list that got shorter (20).
    assert.deepEqual(keepRowsMounted(range, [0, -1, 20]), [0, 4, 5, 6, 7, 8]);
    assert.deepEqual(keepRowsMounted(range, [0, 6]), [0, 4, 5, 6, 7, 8]);
  });
});
