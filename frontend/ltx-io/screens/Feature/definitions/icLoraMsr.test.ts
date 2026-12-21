import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { getIcLoraMsrRecipe } from "../../../../lib/ic-lora-recipes.ts";
import { emptySubjectReferences, setSubjectImage } from "../fields/subjectReferences.ts";
import { REMOVED_IMAGE, renumberDescriptions, renumberImages } from "../msrDescriptions.ts";
import { type AssetRef, type SubjectReference, createFeatureFieldChange } from "../types.ts";

import {
  type IcLoraMsrSchema,
  type IcLoraMsrValues,
  MSR_MAX_TEXT_CHARS,
  createIcLoraMsrDefinition,
  enhanceScriptLimitIssue,
  imageRenumbering,
  msrActiveDescriptions,
  msrBoxState,
  msrPresetRole,
} from "./icLoraMsr.ts";
import { specFixture } from "./specFixture.ts";

const definition = createIcLoraMsrDefinition(getIcLoraMsrRecipe("multi-subject-reference"));
const ref = (assetId: string) => ({ assetId });

function subjects(...cast: (SubjectReference | null)[]): SubjectReference[] {
  const all = emptySubjectReferences();
  cast.forEach((subject, index) => {
    if (subject) all[index] = subject;
  });
  return all;
}

function values(patch: Partial<IcLoraMsrValues>): IcLoraMsrValues {
  return {
    ...definition.defaults,
    subjects: subjects({ image: ref("man"), audio: ref("man-voice") }),
    descriptions: "Image 1: Character, man.\nAudio 1: deep voice, belongs only to Image 1.",
    prompt: 'Image 1 says "Hello."',
    ...patch,
  };
}

function subjectsChange(value: SubjectReference[]) {
  return createFeatureFieldChange<IcLoraMsrSchema, "subjects">({
    kind: "subject-references",
    fieldId: "subjects",
    dataKey: "subjects",
    value,
  });
}

describe("MSR form", () => {
  it("does not send the voice clips or their Audio lines when Audio is Off", () => {
    const body = definition.toCreateBody(values({ audioMode: "off" }));
    assert.deepEqual(body.inputs.subjects, [{ image: { assetId: "man" } }]);
    assert.equal(body.params.descriptions, "Image 1: Character, man.");
  });

  it("blocks Generate for a script over the backend limit", () => {
    const issue = definition
      .validate(values({ prompt: "x".repeat(MSR_MAX_TEXT_CHARS + 1) }), {})
      .find((candidate) => candidate.id === "prompt-too-long");
    assert.notEqual(issue, undefined);
    assert.notEqual(issue?.blocksGenerate, false);
    assert.equal(
      definition
        .validate(values({ prompt: ` ${"x".repeat(MSR_MAX_TEXT_CHARS)} ` }), {})
        .some((candidate) => candidate.id === "prompt-too-long"),
      false,
    );
  });

  it("warns, without blocking, about a voice clip with no line, naming the image as the chips number it across a gap", () => {
    const gapped = subjects(null, { image: ref("owl"), audio: ref("owl-voice") });
    const issue = definition
      .validate(values({ subjects: gapped, prompt: "Image 1 waves." }), {})
      .find((candidate) => candidate.id === "voice-without-line");
    assert.equal(issue?.blocksGenerate, false);
    assert.match(issue?.message ?? "", /^Image 1 has a voice clip/);
  });

  it("does not warn about a voice line when Audio is Off, since the clip is not sent", () => {
    const issues = definition.validate(values({ audioMode: "off", prompt: "Image 1 waves." }), {});
    assert.equal(issues.some((candidate) => candidate.id === "voice-without-line"), false);
  });

  it("after a subject is removed, moves the later image numbers down and marks the removed one", () => {
    const dragon = ref("dragon");
    const guitar = ref("guitar");
    const lizard = ref("lizard");
    const before = {
      subjects: subjects({ image: dragon, audio: null }, { image: guitar, audio: null }, { image: lizard, audio: ref("voice") }),
      scene: ref("stage"),
    };
    const after = { subjects: setSubjectImage(before.subjects, 1, null), scene: before.scene };
    const renumbering = imageRenumbering(before, after);
    assert.notEqual(renumbering, null);
    if (renumbering === null) return;
    assert.equal(
      renumberImages('Image 1 holds Image 2 on Image 4, and Image 3 says "Hi."', renumbering),
      `Image 1 holds ${REMOVED_IMAGE} on Image 3, and Image 2 says "Hi."`,
    );
    assert.equal(
      renumberDescriptions(
        [
          "Image 1: Character, dragon.",
          "Image 2: Object, guitar.",
          "Image 3: Character, lizard.",
          "Image 4: Scene, stage.",
          "Audio 3: high voice, belongs only to Image 3.",
        ].join("\n"),
        renumbering,
        3,
      ),
      [
        "Image 1: Character, dragon.",
        "Image 2: Character, lizard.",
        "Image 3: Scene, stage.",
        "Audio 2: high voice, belongs only to Image 2.",
      ].join("\n"),
    );
    const warning = definition
      .validate(values({ prompt: `Image 1 holds ${REMOVED_IMAGE}.` }), {})
      .find((candidate) => candidate.id === "prompt-removed-image");
    assert.equal(warning?.blocksGenerate, false);
  });

  it("after a subject is added, moves the scene's number up and nothing else", () => {
    const owl = ref("owl");
    const before = { subjects: subjects({ image: owl, audio: null }), scene: ref("cafe") };
    const after = { subjects: subjects({ image: owl, audio: null }, { image: ref("cup"), audio: null }), scene: before.scene };
    const renumbering = imageRenumbering(before, after);
    assert.equal(renumberImages("Image 1 in Image 2.", renumbering ?? new Map()), "Image 1 in Image 3.");
    assert.equal(imageRenumbering({ ...before, scene: null }, { ...after, scene: null }), null);
  });

  it("warns, without blocking, about a script naming an image that does not exist", () => {
    const issue = definition
      .validate(values({ prompt: 'Image 1 says "Hi." in Image 2' }), {})
      .find((candidate) => candidate.id === "prompt-unknown-image");
    assert.equal(issue?.message, "The script names Image 2, which has no image.");
    assert.equal(issue?.blocksGenerate, false);
  });

  it("gives Enhance the descriptions Generate sends: no cleared scene line and no voice line with Audio Off", () => {
    const text = "Image 1: Character, man.\nImage 2: Scene, a diner.\nAudio 1: deep voice, belongs only to Image 1.";
    const active = msrActiveDescriptions(values({ descriptions: text, scene: null, audioMode: "off" }));
    assert.equal(active, "Image 1: Character, man.");
    assert.equal(active, definition.toCreateBody(values({ descriptions: text, scene: null, audioMode: "off" })).params.descriptions);
  });

  it("names the Enhance field over the endpoint limit, counting the script after the backend trims it", () => {
    const atLimit = "x".repeat(MSR_MAX_TEXT_CHARS);
    assert.equal(enhanceScriptLimitIssue(atLimit, ` ${atLimit} `), null);
    assert.match(enhanceScriptLimitIssue("", `${atLimit}x`) ?? "", /^The script is too long/);
    assert.match(enhanceScriptLimitIssue(`${atLimit}x`, "Image 1 waves.") ?? "", /^The descriptions are too long/);
  });

  it("marks a script mention of a cleared scene at once, so a subject added later does not take its number", () => {
    const context = { specs: specFixture() };
    const man = ref("man");
    const withScene = values({
      subjects: subjects({ image: man, audio: null }),
      scene: ref("diner"),
      prompt: "Image 1 walks into Image 2.",
    });
    const sceneChange = (scene: AssetRef | null) =>
      createFeatureFieldChange<IcLoraMsrSchema, "scene">({ kind: "image-asset", fieldId: "scene", dataKey: "scene", value: scene });
    const cleared = definition.applyChange(withScene, sceneChange(null), context);
    assert.equal(cleared.prompt, `Image 1 walks into ${REMOVED_IMAGE}.`);
    const added = definition.applyChange(
      cleared,
      createFeatureFieldChange<IcLoraMsrSchema, "subjects">({
        kind: "subject-references",
        fieldId: "subjects",
        dataKey: "subjects",
        value: setSubjectImage(cleared.subjects, 1, ref("dog")),
      }),
      context,
    );
    assert.equal(added.prompt, `Image 1 walks into ${REMOVED_IMAGE}.`);
  });

  it("gives a new subject the role of the preset it was made with, and Character when uploaded", () => {
    const context = { specs: specFixture(), presetRoles: new Map([["cape", msrPresetRole("msr-clothing")!]]) };
    const start = values({ subjects: subjects({ image: ref("man"), audio: null }) });
    const withCape = definition.applyChange(start, subjectsChange(setSubjectImage(start.subjects, 1, ref("cape"))), context);
    const withDog = definition.applyChange(withCape, subjectsChange(setSubjectImage(withCape.subjects, 2, ref("dog"))), context);
    assert.deepEqual(withDog.roles.slice(0, 3), ["character", "object", "character"]);
  });

  it("clears a replaced subject's description and resets its role to the new image's", () => {
    const start = values({
      subjects: subjects({ image: ref("man"), audio: null }, { image: ref("cup"), audio: null }),
      descriptions: "Image 1: a tall man\nImage 2: a white cup",
      roles: ["character", "object", "character", "character"],
    });
    const replaced = definition.applyChange(
      start,
      subjectsChange(setSubjectImage(start.subjects, 1, ref("dog"))),
      { specs: specFixture() },
    );
    assert.equal(replaced.descriptions, "Image 1: a tall man");
    assert.equal(replaced.roles[1], "character");
  });

  it("moves the later subjects' script mentions, descriptions and roles up when a subject is removed", () => {
    const start = values({
      subjects: subjects(
        { image: ref("man"), audio: null },
        { image: ref("cup"), audio: null },
        { image: ref("dog"), audio: null },
      ),
      descriptions: "Image 1: a tall man\nImage 2: a white cup\nImage 3: a brown dog",
      roles: ["character", "object", "character", "character"],
      prompt: "Image 3 sniffs Image 2.",
    });
    const removed = definition.applyChange(
      start,
      subjectsChange(setSubjectImage(start.subjects, 0, null)),
      { specs: specFixture() },
    );
    assert.equal(removed.prompt, "Image 2 sniffs Image 1.");
    assert.equal(removed.descriptions, "Image 1: a white cup\nImage 2: a brown dog");
    assert.deepEqual(removed.roles.slice(0, 2), ["object", "character"]);
  });

  it("makes every box with an image read-only while Fill, a refresh or Enhance runs", () => {
    for (const running of ["fill", "refresh", "enhance"] as const) {
      assert.equal(msrBoxState(true, running), "readOnly");
    }
    assert.equal(msrBoxState(true, null), "editable");
    assert.equal(msrBoxState(false, "fill"), "disabled");
  });

  it("restores a run with roles as typed, with its roles and style, without splitting the style out again", () => {
    const run = values({
      subjects: subjects({ image: ref("fox"), audio: null }, { image: ref("cape"), audio: null }),
      descriptions: "Image 1: fox, punk style\nImage 2: cape, black silk",
      roles: ["character", "object", "character", "character"],
      style: "3D cartoon style",
      prompt: "Image 1 wearing Image 2 runs.",
    });
    const body = definition.toCreateBody(run);
    assert.deepEqual(body.params.roles, ["character", "object"]);
    const restored = definition.fromGeneration(body, { specs: specFixture() });
    assert.equal(restored?.descriptions, run.descriptions);
    assert.deepEqual(restored?.roles, run.roles);
    assert.equal(restored?.style, "3D cartoon style");
  });

  it("splits an older run's role words, style and worn clothing out once, so restoring it again gives the same form", () => {
    const sent = [
      "Image 1: Character, fox, orange fur, wearing Image 2, cape, black silk, 3D cartoon style, realistic texture.",
      "Image 2: Object, cape, black silk, 3D cartoon style, realistic texture.",
      "Image 3: Scene, a rooftop at night, 3D cartoon style, realistic texture.",
      "Audio 1: Voice, belongs only to Image 1.",
    ].join("\n");
    const spec = {
      inputs: { subjects: [{ image: ref("fox") }, { image: ref("cape") }], scene: ref("roof") },
      params: { descriptions: sent, prompt: "Image 1 wearing Image 2 runs." },
    };
    const context = { specs: specFixture() };
    const restored = definition.fromGeneration(spec, context);
    assert.equal(
      restored?.descriptions,
      "Image 1: fox, orange fur\nImage 2: cape, black silk\nImage 3: Scene, a rooftop at night",
    );
    assert.deepEqual(restored?.roles.slice(0, 2), ["character", "object"]);
    assert.equal(restored?.style, "3D cartoon style");
    if (!restored) return;
    const again = definition.fromGeneration(definition.toCreateBody(restored), context);
    assert.deepEqual(
      [again?.descriptions, again?.roles, again?.style],
      [restored.descriptions, restored.roles, restored.style],
    );
  });
});
