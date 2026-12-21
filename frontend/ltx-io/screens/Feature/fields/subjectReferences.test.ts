import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { initialTrimRange, isApplicableTrimRange } from "../trim/trimGeometry.ts";
import type { SubjectReference } from "../types.ts";
import {
  emptySubjectReferences,
  MSR_AUDIO_REFERENCE_MIN_SECONDS,
  MSR_AUDIO_REFERENCE_SECONDS,
  setSubjectAudio,
  setSubjectAudioByKey,
  setSubjectImage,
  subjectKey,
  validateSubjectReferences,
} from "./subjectReferences.ts";

const ref = (assetId: string) => ({ assetId });

function withImages(count: number): SubjectReference[] {
  let subjects = emptySubjectReferences();
  for (let index = 0; index < count; index += 1) {
    subjects = setSubjectImage(subjects, index, ref(`image-${index}`));
  }
  return subjects;
}

describe("subject references", () => {
  it("refuses a third voice, but lets a voiced subject replace its own clip", () => {
    let subjects = withImages(3);
    subjects = setSubjectAudio(subjects, 0, ref("voice-a"));
    subjects = setSubjectAudio(subjects, 2, ref("voice-c"));
    assert.equal(setSubjectAudio(subjects, 1, ref("voice-b"))[1]?.audio, null);
    assert.deepEqual(setSubjectAudio(subjects, 2, ref("voice-d"))[2]?.audio, ref("voice-d"));
  });

  it("refuses a voice on a subject without an image", () => {
    assert.equal(setSubjectAudio(withImages(1), 1, ref("voice"))[1]?.audio, null);
  });

  it("removes a cleared subject with its voice, and moves the later subjects up", () => {
    const voiced = setSubjectAudio(withImages(3), 2, ref("voice"));
    const removed = setSubjectImage(voiced, 1, null);
    assert.deepEqual(removed, [
      { image: ref("image-0"), audio: null },
      { image: ref("image-2"), audio: ref("voice") },
      { image: null, audio: null },
      { image: null, audio: null },
    ]);
    assert.deepEqual(validateSubjectReferences(removed, "subjects"), []);
  });

  it("keeps the voice of a subject whose image is replaced, not cleared", () => {
    const voiced = setSubjectAudio(withImages(2), 1, ref("voice"));
    assert.deepEqual(setSubjectImage(voiced, 1, ref("fox"))[1]?.audio, ref("voice"));
  });

  it("flags a gap in older saved subjects, because the descriptions would no longer match the numbers", () => {
    const gapped = withImages(3).map((subject, index) =>
      index === 1 ? { image: null, audio: null } : subject,
    );
    assert.deepEqual(
      validateSubjectReferences(gapped, "subjects").map((issue) => issue.message),
      ["Add subject 2 before subject 3."],
    );
    assert.deepEqual(validateSubjectReferences(withImages(2), "subjects"), []);
  });

  it("lets the trim modal accept its opening window for a voice clip longer than the cap", () => {
    const bounds = {
      durationSeconds: 7.1,
      maxDurationSeconds: MSR_AUDIO_REFERENCE_SECONDS,
      minDurationSeconds: MSR_AUDIO_REFERENCE_MIN_SECONDS,
    };
    const opening = initialTrimRange(
      bounds.durationSeconds,
      bounds.maxDurationSeconds,
      bounds.minDurationSeconds,
    );
    assert.equal(isApplicableTrimRange(opening, bounds), true);
    assert.equal(
      isApplicableTrimRange({ startSec: 0, endSec: MSR_AUDIO_REFERENCE_SECONDS }, bounds),
      true,
    );
  });

  it("puts a voice that finishes importing after its subject moved up on that subject, not its old slot", () => {
    const subjects = withImages(3);
    const key = subjectKey(subjects, 2);
    const moved = setSubjectImage(subjects, 0, null);
    const updated = setSubjectAudioByKey(moved, key, ref("voice"));
    assert.equal(updated?.[1]?.audio?.assetId, "voice");
    assert.equal(updated?.[1]?.image?.assetId, "image-2");
    assert.equal(updated?.[2]?.audio, null);
  });

  it("drops a voice that finishes importing after its subject was removed", () => {
    const subjects = withImages(2);
    const key = subjectKey(subjects, 1);
    assert.equal(setSubjectAudioByKey(setSubjectImage(subjects, 1, null), key, ref("voice")), null);
  });
});
