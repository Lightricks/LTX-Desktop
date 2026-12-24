import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { clipArea, placeImageMenu } from "./placeImageMenu.ts";

const phone = { left: 0, top: 0, width: 390, height: 800 };
const container = { left: 16, top: 100 };
const menu = { width: 160, height: 120 };

describe("@ menu placement", () => {
  it("opens below the caret, at the caret, when it fits", () => {
    const placement = placeImageMenu({
      caret: { left: 40, top: 200, bottom: 220 },
      container,
      menu,
      viewport: phone,
    });
    assert.deepEqual(placement, { left: 24, top: 124 });
  });

  it("moves left so it is not cut off at the right edge", () => {
    const placement = placeImageMenu({
      caret: { left: 350, top: 200, bottom: 220 },
      container,
      menu,
      viewport: phone,
    });
    // Right edge at 390 - 8: left = 222 in the page, 206 in the container.
    assert.equal(placement.left, 206);
  });

  it("does not go past the left edge when it is wider than the screen", () => {
    const placement = placeImageMenu({
      caret: { left: 100, top: 200, bottom: 220 },
      container,
      menu: { width: 500, height: 120 },
      viewport: phone,
    });
    assert.equal(placement.left, 8 - container.left);
  });

  it("opens above the caret when the keyboard leaves no room below", () => {
    const placement = placeImageMenu({
      caret: { left: 40, top: 360, bottom: 380 },
      container,
      menu,
      viewport: { ...phone, height: 420 },
    });
    assert.deepEqual(placement, { left: 24, top: 360 - 4 - 120 - 100 });
  });

  it("uses the larger side with a max height when it fits on neither", () => {
    const placement = placeImageMenu({
      caret: { left: 40, top: 100, bottom: 120 },
      container,
      menu: { width: 160, height: 300 },
      viewport: { ...phone, height: 250 },
    });
    assert.deepEqual(placement, { left: 24, top: 124 - 100, maxHeight: 250 - 8 - 124 });
  });

  it("follows the visible area when the page is zoomed or scrolled under the keyboard", () => {
    const placement = placeImageMenu({
      caret: { left: 300, top: 600, bottom: 620 },
      container,
      menu,
      viewport: { left: 100, top: 300, width: 250, height: 380 },
    });
    // Right edge at 100 + 250 - 8; below has 680 - 8 - 624 = 48 px, so it opens above.
    assert.deepEqual(placement, { left: 182 - container.left, top: 476 - container.top });
  });

  it("does not open under the Generate bar at the bottom of the form", () => {
    // The form scrolls inside 60..660 of a 800 px window; the bar covers its bottom.
    const placement = placeImageMenu({
      caret: { left: 40, top: 600, bottom: 620 },
      container,
      menu,
      viewport: clipArea(phone, { left: 0, top: 60, right: 390, bottom: 660 }),
    });
    // Below has 660 - 8 - 624 = 28 px, so it opens above the caret.
    assert.deepEqual(placement, { left: 24, top: 476 - container.top });
  });
});
