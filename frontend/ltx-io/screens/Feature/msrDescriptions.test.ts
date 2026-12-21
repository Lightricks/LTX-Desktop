import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  descriptionsForRun,
  sceneDescription,
  setDescription,
  setVoiceDescription,
  splitDescriptions,
  subjectDescription,
  voicesWithoutLine,
} from "./msrDescriptions.ts";

describe("per-image description boxes", () => {
  it("does not show the scene line in the box of a newly added subject that takes the scene's old number", () => {
    const text = "Image 1: Character, man.\nImage 2: Scene, a diner.";
    assert.equal(subjectDescription(text, 2), "");
    assert.equal(
      descriptionsForRun(text, [], 3, true),
      "Image 1: Character, man.\nImage 3: Scene, a diner.",
    );
  });

  it("keeps a trailing space while the user types, so the next word does not glue onto the last one", () => {
    const text = setDescription("", 1, "Character, man ", 2);
    assert.equal(subjectDescription(text, 1), "Character, man ");
  });

  it("sends an Audio line only for the subjects that have a voice clip now", () => {
    const text = "Image 1: A.\nImage 2: B.\nAudio 1: Voice, belongs only to Image 1.";
    assert.equal(
      descriptionsForRun(text, [2], 3, true),
      "Image 1: A.\nImage 2: B.\nAudio 2: Voice, belongs only to Image 2.",
    );
  });

  it("does not send the text of a cleared subject image as a second line with the scene's number", () => {
    const text = "Image 1: Character, man.\nImage 2: Character, dog.\nImage 3: Object, cup.\nImage 4: Scene, a diner.";
    assert.equal(
      descriptionsForRun(text, [], 3, true),
      "Image 1: Character, man.\nImage 2: Character, dog.\nImage 3: Scene, a diner.",
    );
  });

  it("does not send the text of a cleared scene image, but keeps it in the form", () => {
    const text = "Image 1: Character, man.\nImage 2: Scene, a diner.";
    assert.equal(descriptionsForRun(text, [], 2, false), "Image 1: Character, man.");
    assert.equal(sceneDescription(text), "a diner.");
  });

  it("does not double the comma or period when a voice description ends with one", () => {
    const text = setVoiceDescription("Image 1: Character, man.", 1, "deep male voice, calm.,", 2);
    assert.equal(
      descriptionsForRun(text, [1], 2, true),
      "Image 1: Character, man.\nAudio 1: deep male voice, calm, belongs only to Image 1.",
    );
  });
});

describe("voicesWithoutLine", () => {
  it("flags every voiced image when the script has no quoted line", () => {
    const script = "[3s] Image 1 stands by Image 2. | [3s] Image 2 waves.";
    assert.deepEqual(voicesWithoutLine(script, [1, 2]), [1, 2]);
  });

  it("accepts any quoted line, whoever says it", () => {
    const script = '[3s] The dealer nods. | [3s] The cat says "Hit me."';
    assert.deepEqual(voicesWithoutLine(script, [1, 2]), []);
  });

  it("accepts a line in curly quotes", () => {
    assert.deepEqual(voicesWithoutLine("Image 1 says “Hi there.”", [1]), []);
  });

  it("does not count empty quotes as a line", () => {
    assert.deepEqual(voicesWithoutLine('Image 1 says "".', [1]), [1]);
  });
});

describe("the shared descriptions parser", () => {
  it("reads 'Image N: Scene, …' as the scene and a line that starts with Scene- as a subject", () => {
    const lines = splitDescriptions("Image 1: Scene-stealing actor in a red jacket\nImage 2: Scene, a diner");
    assert.deepEqual([...lines.subjects], [[1, "Scene-stealing actor in a red jacket"]]);
    assert.equal(lines.scene, "a diner");
  });
});
