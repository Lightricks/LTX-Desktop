import type { SubjectReference, ValidationIssue } from "../types.ts";

/** The LoRA takes four subject images (pic1 to pic4). */
export const MSR_MAX_SUBJECTS = 4;

/** The LoRA takes two voice clips. Any two subjects can carry one. */
export const MSR_MAX_AUDIO_REFERENCES = 2;

/** The LoRA reads the first 5 seconds of a voice clip. A longer clip loses its tail. */
export const MSR_AUDIO_REFERENCE_SECONDS = 5;

/** The shortest trim of a voice clip. It must not exceed the cap, or no trim is valid. */
export const MSR_AUDIO_REFERENCE_MIN_SECONDS = 1;

export function emptySubjectReferences(): SubjectReference[] {
  return Array.from({ length: MSR_MAX_SUBJECTS }, () => ({ image: null, audio: null }));
}

export function audioReferenceCount(subjects: readonly SubjectReference[]): number {
  return subjects.filter((subject) => subject.audio != null).length;
}

function replaceAt(
  subjects: readonly SubjectReference[],
  index: number,
  next: SubjectReference,
): SubjectReference[] {
  return subjects.map((subject, at) => (at === index ? next : subject));
}

/**
 * Clearing a subject removes it with its voice, and the subjects after it move up, so the list
 * never has a gap. A replaced image keeps the subject's voice.
 */
export function setSubjectImage(
  subjects: readonly SubjectReference[],
  index: number,
  image: SubjectReference["image"],
): SubjectReference[] {
  const current = subjects[index];
  if (current == null) return [...subjects];
  if (image != null) return replaceAt(subjects, index, { ...current, image });
  const rest = subjects.filter((_, at) => at !== index);
  return [...rest, { image: null, audio: null }];
}

/** The subjects to show: those with an image, then one empty slot while there is room. */
export function visibleSubjectCount(subjects: readonly SubjectReference[]): number {
  // Counted to the last image, so a gap in older saved values still shows every image.
  const lastImage = subjects.reduce(
    (last, subject, index) => (subject.image != null ? index : last),
    -1,
  );
  return Math.min(lastImage + 2, subjects.length);
}

/** A voice is kept only for a subject with an image, and only while fewer than two subjects have one. */
export function setSubjectAudio(
  subjects: readonly SubjectReference[],
  index: number,
  audio: SubjectReference["audio"],
): SubjectReference[] {
  const current = subjects[index];
  if (current == null) return [...subjects];
  const limitReached =
    current.audio == null && audioReferenceCount(subjects) >= MSR_MAX_AUDIO_REFERENCES;
  if (audio != null && (current.image == null || limitReached)) return [...subjects];
  return replaceAt(subjects, index, { ...current, audio });
}

/** The image's id, counted when two subjects share an image. The empty slot is "empty". */
export function subjectKey(subjects: readonly SubjectReference[], index: number): string {
  const assetId = subjects[index]?.image?.assetId;
  if (assetId == null) return `empty-${index}`;
  const repeat = subjects
    .slice(0, index)
    .filter((subject) => subject.image?.assetId === assetId).length;
  return `${assetId}-${repeat}`;
}

/**
 * The subjects with a voice set on the subject `key` names in the current list, wherever it
 * moved, or null when it is gone: a clip that finishes importing after its subject was removed or
 * its image replaced belongs to no one.
 */
export function setSubjectAudioByKey(
  subjects: readonly SubjectReference[],
  key: string,
  audio: SubjectReference["audio"],
): SubjectReference[] | null {
  const index = subjects.findIndex((_, at) => subjectKey(subjects, at) === key);
  return index < 0 ? null : setSubjectAudio(subjects, index, audio);
}

export function validateSubjectReferences(
  subjects: readonly SubjectReference[],
  fieldId: string,
): ValidationIssue[] {
  const lastImage = subjects.reduce(
    (last, subject, index) => (subject.image != null ? index : last),
    -1,
  );
  const gap = subjects.findIndex((subject, index) => subject.image == null && index < lastImage);
  if (gap < 0) return [];
  // The descriptions name the subjects by number, so a gap would renumber them.
  return [
    {
      id: `${fieldId}-gap`,
      fieldId,
      message: `Add subject ${gap + 1} before subject ${lastImage + 1}.`,
      alwaysRevealed: true,
    },
  ];
}
