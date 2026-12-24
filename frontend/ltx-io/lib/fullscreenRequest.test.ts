import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { fullscreenOrPendingElement, requestElementFullscreen } from "./fullscreenRequest.ts";

describe("requestElementFullscreen", () => {
  it("reports the asking element while the window grows, before the browser names it fullscreen", async () => {
    // Bug caught: on Windows the window grows before document.fullscreenElement is set. The feed
    // removed the row in that gap and the request failed with "Element is not connected".
    const fakeDocument = { fullscreenElement: null as Element | null };
    Object.assign(globalThis, { document: fakeDocument });
    let grant = () => {};
    const row = {
      requestFullscreen: () =>
        new Promise<void>((resolve) => {
          grant = () => {
            fakeDocument.fullscreenElement = row;
            resolve();
          };
        }),
    } as unknown as Element;

    const request = requestElementFullscreen(row);
    assert.equal(fullscreenOrPendingElement(), row);

    grant();
    await request;
    assert.equal(fullscreenOrPendingElement(), row);

    fakeDocument.fullscreenElement = null;
    assert.equal(fullscreenOrPendingElement(), null);
  });
});
