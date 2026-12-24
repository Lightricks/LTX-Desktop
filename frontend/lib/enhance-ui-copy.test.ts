import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { enhanceProviderMenuOptions } from "./enhance-ui-copy.ts";

describe("enhanceProviderMenuOptions", () => {
  it("leaves Gemini API out of the Home menu while no Gemini key is saved", () => {
    const values = enhanceProviderMenuOptions(true, true, false).map((option) => option.value);
    assert.deepEqual(values, ["local", "qwen"]);
  });
});
