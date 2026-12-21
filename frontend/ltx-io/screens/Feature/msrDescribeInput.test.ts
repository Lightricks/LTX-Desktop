import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { emptySubjectReferences } from "./fields/subjectReferences.ts";
import { applyDescribeReply, fillReferencesRequest } from "./msrDescribeInput.ts";
import { sentImagesNotice } from "./textRewriteReply.ts";

const ref = (assetId: string) => ({ assetId });

function cast(...ids: string[]) {
  const subjects = emptySubjectReferences();
  ids.forEach((id, index) => {
    subjects[index] = { image: ref(id), audio: null };
  });
  return subjects;
}

describe("Fill descriptions", () => {
  it("asks only for the images whose box is empty, and writes only those boxes", () => {
    const subjects = cast("man", "owl", "cup");
    const scene = ref("cafe");
    const descriptions = "Image 1: a tall man\nImage 3:   \nImage 4: Scene, a cozy cafe";
    const request = fillReferencesRequest(subjects, scene, descriptions);
    assert.deepEqual(request.input, { subjectAssetIds: ["owl", "cup"], sceneAssetId: null });
    const filled = applyDescribeReply(
      { subjects, scene, descriptions, roles: ["character", "character", "character", "character"], style: "" },
      request.targets,
      { subjects: ["an owl, brown feathers", "a white cup"], scene: null, style: null, roles: [null, "object"] },
    );
    assert.equal(
      filled.descriptions,
      "Image 1: a tall man\nImage 2: an owl, brown feathers\nImage 3: a white cup\nImage 4: Scene, a cozy cafe",
    );
    assert.deepEqual(filled.roles.slice(0, 3), ["character", "character", "object"]);
  });

  it("names nothing for Local, which keeps the images on the device", () => {
    assert.equal(sentImagesNotice("local", ["Scene", "Image 1"]), null);
  });
});
