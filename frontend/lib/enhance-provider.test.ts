import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { defaultEnhanceProvider, isEnhanceProviderReady, resolveUsableEnhanceProvider } from "./enhance-provider.ts";

describe("resolveUsableEnhanceProvider", () => {
  it("falls back from stored api to local when the Gemini key is gone", () => {
    assert.equal(
      resolveUsableEnhanceProvider({
        preference: "api",
        hasGeminiApiKey: false,
        hasLocalTextEncoder: true,
        fallback: "api",
      }),
      "local",
    );
  });

  it("falls back from stored local to api when Gemma is unavailable", () => {
    assert.equal(
      resolveUsableEnhanceProvider({
        preference: "local",
        hasGeminiApiKey: true,
        hasLocalTextEncoder: false,
        fallback: "local",
      }),
      "api",
    );
  });

  it("falls back from a stored Qwen to Gemma when Qwen is deleted", () => {
    assert.equal(
      resolveUsableEnhanceProvider({
        preference: "qwen",
        hasGeminiApiKey: true,
        hasLocalTextEncoder: true,
        hasQwen: false,
        fallback: "api",
      }),
      "local",
    );
  });

  it("keeps the status default when nothing is stored", () => {
    assert.equal(
      resolveUsableEnhanceProvider({
        preference: null,
        hasGeminiApiKey: true,
        hasLocalTextEncoder: true,
        fallback: "api",
      }),
      "api",
    );
  });
});

describe("defaultEnhanceProvider", () => {
  it("starts Gen Space on Qwen when Settings picks it over an installed Gemma", () => {
    assert.equal(defaultEnhanceProvider({ hasLocalTextEncoder: true, hasQwen: true, localPromptEnhancer: "qwen" }), "qwen");
  });
});

describe("isEnhanceProviderReady", () => {
  it("lets Enhance run on Qwen when it is the only local model", () => {
    assert.equal(
      isEnhanceProviderReady("qwen", { hasGeminiApiKey: false, hasLocalTextEncoder: false, hasQwen: true }),
      true,
    );
  });
});
