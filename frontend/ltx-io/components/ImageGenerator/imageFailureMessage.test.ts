import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { imageCancelErrorMessage } from "./imageFailureMessage.ts";

describe("imageCancelErrorMessage", () => {
  it("hides a failed Cancel, or shows it for the next image", () => {
    const failed = { isError: true, variables: "image" };
    assert.notEqual(imageCancelErrorMessage(failed, "image"), null);
    assert.equal(imageCancelErrorMessage(failed, "next-image"), null);
    assert.equal(imageCancelErrorMessage({ ...failed, isError: false }, "image"), null);
  });
});
