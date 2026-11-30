import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  formatVideoGenerationTime,
  hasNewSucceededGeneration,
  isInFlightGeneration,
  readGenerationParams,
  type Generation,
} from "./resultsFeedModel.ts";

function gen(id: string, status: Generation["status"]): Generation {
  return { id, status } as Generation;
}

describe("formatVideoGenerationTime", () => {
  const startedAt = 1_795_000_000_000;
  const completed: Generation = {
    ...gen("g", "succeeded"),
    created_at: startedAt - 6_000_000,
    queued_at: startedAt - 4_000_000,
    started_at: startedAt,
    finished_at: startedAt + 862_300,
    attempt_count: 2,
    outputs: [{ media_kind: "video" } as Generation["outputs"][number]],
  };

  it("uses only the final attempt's recorded runtime, even after reopening an old project", () => {
    assert.equal(formatVideoGenerationTime(completed), "14m 22sec");
    assert.equal(formatVideoGenerationTime({ ...completed, finished_at: startedAt + 1_770_800 }), "29m 31sec");
    assert.equal(formatVideoGenerationTime({ ...completed, finished_at: startedAt + 59_700 }), "1m 0sec");
    assert.equal(formatVideoGenerationTime({ ...completed, finished_at: startedAt + 12_139_000 }), "3h 22m 19sec");
    assert.equal(formatVideoGenerationTime({ ...completed, finished_at: startedAt + 5_000 }), "5sec");
    assert.equal(formatVideoGenerationTime({ ...completed, finished_at: startedAt }), "0sec");
  });

  it("omits elapsed time when real attempt timestamps are unavailable or invalid", () => {
    for (const started_at of [null, undefined, NaN, Infinity, -1, startedAt + 900_000]) {
      assert.equal(formatVideoGenerationTime({ ...completed, started_at }), null);
    }
    assert.equal(formatVideoGenerationTime({ ...completed, finished_at: null }), null);
  });

  it("only labels completed video outputs", () => {
    for (const status of ["running", "failed", "cancelled"] as const) {
      assert.equal(formatVideoGenerationTime({ ...completed, status }), null);
    }
    assert.equal(formatVideoGenerationTime({ ...completed, outputs: [] }), null);
    const image = { ...completed.outputs[0], media_kind: "image" } as const;
    assert.equal(formatVideoGenerationTime({ ...completed, outputs: [image] }), null);
  });
});

describe("isInFlightGeneration", () => {
  it("treats queued, running, and cancelling as in-flight", () => {
    assert.equal(isInFlightGeneration(gen("a", "queued")), true);
    assert.equal(isInFlightGeneration(gen("b", "running")), true);
    assert.equal(isInFlightGeneration(gen("cancelling", "cancelling")), true);
    assert.equal(isInFlightGeneration(gen("c", "succeeded")), false);
    assert.equal(isInFlightGeneration(gen("d", "failed")), false);
    assert.equal(isInFlightGeneration(gen("e", "cancelled")), false);
  });
});

describe("hasNewSucceededGeneration", () => {
  it("ignores the first snapshot so hydrating Results does not refresh Assets", () => {
    assert.equal(hasNewSucceededGeneration(undefined, [gen("a", "succeeded")]), false);
  });

  it("detects a job that reaches succeeded after an in-flight snapshot", () => {
    assert.equal(
      hasNewSucceededGeneration([gen("a", "running")], [gen("a", "succeeded")]),
      true,
    );
  });

  it("does not treat an unchanged succeeded list as a new output", () => {
    assert.equal(
      hasNewSucceededGeneration([gen("a", "succeeded")], [gen("a", "succeeded")]),
      false,
    );
  });
});

describe("readGenerationParams", () => {
  it("returns the params object when present", () => {
    const params = { prompt: "hi", fps: 24 };
    assert.deepEqual(readGenerationParams({ params }), params);
  });

  it("returns null for non-object specs", () => {
    assert.equal(readGenerationParams(null), null);
    assert.equal(readGenerationParams(undefined), null);
    assert.equal(readGenerationParams("nope"), null);
  });

  it("returns null when params is missing or not a plain object", () => {
    assert.equal(readGenerationParams({}), null);
    assert.equal(readGenerationParams({ params: null }), null);
    assert.equal(readGenerationParams({ params: [1, 2, 3] }), null);
  });
});
