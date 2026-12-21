import {
  type MsrRole,
  type MsrSlot,
  setDescription,
  slotDescription,
} from "./msrDescriptions.ts";
import type { AssetRef, SubjectReference } from "./types.ts";

export type DescribeReferencesInput = {
  subjectAssetIds: string[];
  sceneAssetId: string | null;
};

/** One image a describe request sends: its box, and the image it describes. */
export type DescribeTarget = { slot: MsrSlot; assetId: string };

/** A describe request, the images it uploads by the names the form shows, and their boxes. */
export type DescribeRequest = {
  input: DescribeReferencesInput;
  sentImages: string[];
  /** The subjects in slot order, then the scene: the order of the reply. */
  targets: DescribeTarget[];
};

/** A describe reply: one body per subject sent, in order, the scene's, the style and roles. */
export type DescribeReply = {
  subjects: string[];
  scene?: string | null;
  style?: string | null;
  roles: (MsrRole | null)[];
};

/** The form values a describe reply writes. */
export type DescribedFields = { descriptions: string; roles: MsrRole[]; style: string };

/** The form values a describe reply reads and writes. */
export type DescribeState = {
  subjects: readonly SubjectReference[];
  scene: AssetRef | null;
  descriptions: string;
  roles: readonly MsrRole[];
  style: string;
};

function requestFor(targets: readonly DescribeTarget[]): DescribeRequest {
  const subjects = targets.filter((target) => target.slot !== "scene");
  const scene = targets.find((target) => target.slot === "scene");
  const ordered = scene ? [...subjects, scene] : subjects;
  return {
    input: {
      subjectAssetIds: subjects.map((target) => target.assetId),
      sceneAssetId: scene?.assetId ?? null,
    },
    sentImages: ordered.map((target) =>
      target.slot === "scene" ? "Scene" : `Image ${target.slot}`,
    ),
    targets: ordered,
  };
}

/** Fill's request: each image whose description box is empty, the subjects first, then the scene. */
export function fillReferencesRequest(
  subjects: readonly SubjectReference[],
  scene: AssetRef | null,
  descriptions: string,
): DescribeRequest {
  const isEmpty = (slot: MsrSlot) => slotDescription(descriptions, slot).trim() === "";
  const targets: DescribeTarget[] = subjects.flatMap((subject, index) =>
    subject.image != null && isEmpty(index + 1)
      ? [{ slot: index + 1, assetId: subject.image.assetId }]
      : [],
  );
  if (scene != null && isEmpty("scene")) targets.push({ slot: "scene", assetId: scene.assetId });
  return requestFor(targets);
}

/** A box's refresh: its one image, or null when the box has none. */
export function refreshReferencesRequest(
  slot: MsrSlot,
  subjects: readonly SubjectReference[],
  scene: AssetRef | null,
): DescribeRequest | null {
  const image = slot === "scene" ? scene : subjects[slot - 1]?.image;
  return image == null ? null : requestFor([{ slot, assetId: image.assetId }]);
}

function slotImage(state: DescribeState, slot: MsrSlot): AssetRef | null {
  return (slot === "scene" ? state.scene : state.subjects[slot - 1]?.image) ?? null;
}

/**
 * A describe reply written into the boxes it was asked for, by order. A box whose image changed
 * while it ran keeps its text. A role the reply fixes replaces the subject's; the style is set
 * only when the field is empty.
 */
export function applyDescribeReply(
  state: DescribeState,
  targets: readonly DescribeTarget[],
  reply: DescribeReply,
): DescribedFields {
  const sceneNumber = state.subjects.filter((subject) => subject.image != null).length + 1;
  let descriptions = state.descriptions;
  const roles = [...state.roles];
  let subjectAt = 0;
  for (const target of targets) {
    const at = target.slot === "scene" ? -1 : subjectAt++;
    if (slotImage(state, target.slot)?.assetId !== target.assetId) continue;
    const body = (target.slot === "scene" ? reply.scene : reply.subjects[at])?.trim() ?? "";
    if (body !== "") descriptions = setDescription(descriptions, target.slot, body, sceneNumber);
    const role = target.slot === "scene" ? null : reply.roles[at];
    if (role != null && target.slot !== "scene") roles[target.slot - 1] = role;
  }
  const style = state.style.trim() === "" ? (reply.style?.trim() ?? "") : state.style;
  return { descriptions, roles, style };
}
