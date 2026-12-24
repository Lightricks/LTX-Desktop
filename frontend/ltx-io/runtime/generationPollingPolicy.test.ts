import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { QueryClient } from "@tanstack/react-query";

import type { Generation } from "../lib/resultsFeedModel.ts";
import {
  DESKTOP_QUEUE_POLL_INTERVAL_MS,
  DESKTOP_GENERATION_POLLING_POLICY,
  GENERATION_ERROR_BACKOFF_MAX_MS,
  CLOSED_QUEUE_POLL_INTERVAL_MS,
  GENERATION_LIST_POLL_INTERVAL_MS,
  GENERATION_POLLING_QUERY_OPTIONS,
  IDLE_QUEUE_POLL_INTERVAL_MS,
  generationRefetchInterval,
  queueRefetchInterval,
  REMOTE_QUEUE_POLL_INTERVAL_MS,
  REMOTE_GENERATION_POLLING_POLICY,
} from "./generationPollingPolicy.ts";

function row(status: Generation["status"]): Generation {
  return { id: status, status } as Generation;
}

const NO_FAILURE = { error: null, dataUpdatedAt: 0, errorUpdatedAt: 0, errorUpdateCount: 0 };

/** The state after `count` failed polls and no success. */
const failure = (count: number) => ({
  error: new Error("offline"),
  dataUpdatedAt: 0,
  errorUpdatedAt: 1_000_000,
  errorUpdateCount: count,
});

describe("host generation poll intervals", () => {
  it("polls the generation list every 10s on Desktop and Remote while a generation is in flight", () => {
    const running = { data: [row("running")], ...NO_FAILURE };

    assert.equal(
      generationRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, running, false),
      GENERATION_LIST_POLL_INTERVAL_MS,
    );
    assert.equal(
      generationRefetchInterval(REMOTE_GENERATION_POLLING_POLICY, running, false),
      GENERATION_LIST_POLL_INTERVAL_MS,
    );
  });

  it("uses the list interval while keepPolling even if the list is idle", () => {
    const idle = { data: [row("succeeded")], ...NO_FAILURE };

    assert.equal(
      generationRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, idle, true),
      GENERATION_LIST_POLL_INTERVAL_MS,
    );
    assert.equal(
      generationRefetchInterval(REMOTE_GENERATION_POLLING_POLICY, idle, true),
      GENERATION_LIST_POLL_INTERVAL_MS,
    );
  });
});

describe("generation error backoff", () => {
  it("repeats a poll every 2 s however many times it failed", async (t) => {
    t.mock.timers.enable({ apis: ["Date"], now: 1_000_000 });
    let offline = false;
    const client = new QueryClient();
    const query = client.getQueryCache().build(client, {
      queryKey: ["queue"],
      retry: false,
      networkMode: "always",
      queryFn: async () => {
        if (offline) throw new Error("offline");
        return { active: [{}], queued: [] };
      },
    });
    const poll = async () => {
      await query.fetch().catch(() => {});
      const wait = queueRefetchInterval(REMOTE_GENERATION_POLLING_POLICY, query.state, true);
      t.mock.timers.tick(Number(wait));
      return wait;
    };
    const waitsWhileOffline = async (polls: number) => {
      offline = true;
      const waits = [];
      for (let count = 0; count < polls; count += 1) waits.push(await poll());
      offline = false;
      return waits;
    };

    const growing = [2000, 4000, 8000, 16_000, 30_000, 30_000];
    assert.deepEqual(await waitsWhileOffline(6), growing);
    assert.equal(await poll(), REMOTE_QUEUE_POLL_INTERVAL_MS);
    // The error count of the query stays high after a success. The wait must start again at 2 s.
    assert.deepEqual(await waitsWhileOffline(6), growing);
  });

  it("backs off on query errors instead of using the active interval", () => {
    const failed = {
      data: [row("running")],
      ...failure(3),
    };

    assert.equal(
      generationRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, failed, true),
      8000,
    );
    assert.equal(
      generationRefetchInterval(REMOTE_GENERATION_POLLING_POLICY, failed, false),
      8000,
    );
  });
});

describe("generation idle stop", () => {
  it("stops when there is no in-flight row and create is not keeping the poll alive", () => {
    const idle = {
      data: [row("succeeded"), row("failed")],
      ...NO_FAILURE,
    };
    const empty = { data: [] as Generation[], ...NO_FAILURE };

    assert.equal(
      generationRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, idle, false),
      false,
    );
    assert.equal(
      generationRefetchInterval(REMOTE_GENERATION_POLLING_POLICY, idle, false),
      false,
    );
    assert.equal(
      generationRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, empty, false),
      false,
    );
  });

  it("keeps polling before the first successful snapshot", () => {
    const pending = { data: undefined, ...NO_FAILURE };

    assert.equal(
      generationRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, pending, false),
      GENERATION_LIST_POLL_INTERVAL_MS,
    );
  });
});

describe("generation polling focus and background options", () => {
  it("refetches on focus and reconnect, and does not poll while hidden", () => {
    assert.equal(GENERATION_POLLING_QUERY_OPTIONS.refetchOnWindowFocus, true);
    assert.equal(GENERATION_POLLING_QUERY_OPTIONS.refetchOnReconnect, true);
    assert.equal(
      GENERATION_POLLING_QUERY_OPTIONS.refetchIntervalInBackground,
      false,
    );
  });
});

describe("open queue panel polling", () => {
  const empty = { ...NO_FAILURE };
  const pending = { ...NO_FAILURE };

  it("polls the queue while the panel is open, including an empty queue", () => {
    assert.equal(
      queueRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, empty, true),
      DESKTOP_QUEUE_POLL_INTERVAL_MS,
    );
    assert.equal(
      queueRefetchInterval(REMOTE_GENERATION_POLLING_POLICY, pending, true),
      REMOTE_QUEUE_POLL_INTERVAL_MS,
    );
  });

  it("slows down once a loaded queue has nothing active or queued", () => {
    const loadedEmpty = { data: { active: [], queued: [] }, ...NO_FAILURE };
    const running = { data: { active: [{}], queued: [] }, ...NO_FAILURE };
    const waiting = { data: { active: [], queued: [{}] }, ...NO_FAILURE };

    assert.equal(
      queueRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, loadedEmpty, true),
      IDLE_QUEUE_POLL_INTERVAL_MS,
    );
    assert.equal(
      queueRefetchInterval(REMOTE_GENERATION_POLLING_POLICY, loadedEmpty, true),
      IDLE_QUEUE_POLL_INTERVAL_MS,
    );
    assert.equal(
      queueRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, running, true),
      DESKTOP_QUEUE_POLL_INTERVAL_MS,
    );
    assert.equal(
      queueRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, waiting, true),
      DESKTOP_QUEUE_POLL_INTERVAL_MS,
    );
  });

  it("polls a closed queue panel slowly", () => {
    assert.equal(
      queueRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, empty, false),
      CLOSED_QUEUE_POLL_INTERVAL_MS,
    );
    assert.equal(
      queueRefetchInterval(REMOTE_GENERATION_POLLING_POLICY, empty, false),
      CLOSED_QUEUE_POLL_INTERVAL_MS,
    );
  });

  it("uses the Desktop and Remote polling intervals supplied by ExploreRuntime", () => {
    assert.equal(
      queueRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, empty, true),
      DESKTOP_GENERATION_POLLING_POLICY.queueActiveIntervalMs,
    );
    assert.equal(
      queueRefetchInterval(REMOTE_GENERATION_POLLING_POLICY, empty, true),
      REMOTE_GENERATION_POLLING_POLICY.queueActiveIntervalMs,
    );
    assert.equal(DESKTOP_GENERATION_POLLING_POLICY.queueActiveIntervalMs, 1000);
    assert.equal(REMOTE_GENERATION_POLLING_POLICY.queueActiveIntervalMs, 2000);
  });

  it("backs off background watchers too, but never faster than their normal rate", () => {
    const early = { ...failure(1) };
    const late = { ...failure(5) };

    assert.equal(
      queueRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, early, false),
      CLOSED_QUEUE_POLL_INTERVAL_MS,
    );
    assert.equal(
      queueRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, late, false),
      GENERATION_ERROR_BACKOFF_MAX_MS,
    );
  });

  it("backs off on query errors instead of using the open-panel interval", () => {
    const failed = { ...failure(3) };

    assert.equal(
      queueRefetchInterval(DESKTOP_GENERATION_POLLING_POLICY, failed, true),
      8000,
    );
    assert.equal(
      queueRefetchInterval(REMOTE_GENERATION_POLLING_POLICY, failed, false),
      CLOSED_QUEUE_POLL_INTERVAL_MS,
    );
  });
});
