const IMAGE_LINE = /^\s*Image\s*(\d+)\s*:\s*/i;
const AUDIO_LINE = /^\s*Audio\s*(\d+)\s*:\s*/i;
const VOICE_OWNER = /,?\s*belongs only to Image\s*\d+\s*\.?\s*$/i;
/** What the LoRA reads when nobody described the voice. */
const DEFAULT_VOICE = "Voice";
// The role word ends at the comma the lines are written with ("Image 3: Scene, a diner"), so a
// subject such as "Scene-stealing actor" or "Scenery painter" is not read as the scene.
const SCENE_ROLE = /^Scene\s*(?:[,:]\s*|$)/i;

/** A subject's part: a character acts, an object is held or worn. */
export type MsrRole = "character" | "object";

export type DescriptionLines = {
  subjects: Map<number, string>;
  scene: string | null;
  /** Voice N's description, without the label and the "belongs only to Image N" ending. */
  voices: Map<number, string>;
  rest: string[];
};

/**
 * The one reader of the Descriptions text. The scene line is the `Image N:` line whose text
 * starts with "Scene,"; its number moves with the cast.
 */
export function splitDescriptions(text: string): DescriptionLines {
  const subjects = new Map<number, string>();
  let scene: string | null = null;
  const voices = new Map<number, string>();
  const rest: string[] = [];
  for (const line of text.split("\n")) {
    const audio = AUDIO_LINE.exec(line);
    if (audio !== null) {
      const number = Number(audio[1]);
      if (!voices.has(number)) {
        voices.set(number, line.slice(audio[0].length).replace(VOICE_OWNER, ""));
      }
      continue;
    }
    const image = IMAGE_LINE.exec(line);
    if (image === null) {
      if (line.trim() !== "") rest.push(line.trim());
      continue;
    }
    // Not trimmed at the end: a box rereads its line on every key, so a trailing space must stay.
    const body = line.slice(image[0].length);
    if (SCENE_ROLE.test(body)) scene = body.replace(SCENE_ROLE, "");
    else if (!subjects.has(Number(image[1]))) subjects.set(Number(image[1]), body);
  }
  return { subjects, scene, voices, rest };
}

function joinDescriptions(
  { subjects, scene, voices, rest }: DescriptionLines,
  sceneNumber: number,
): string {
  const byNumber = (lines: Map<number, string>) =>
    [...lines].filter(([, body]) => body !== "").sort(([a], [b]) => a - b);
  const lines = byNumber(subjects).map(([number, body]) => `Image ${number}: ${body}`);
  if (scene) lines.push(`Image ${sceneNumber}: Scene, ${scene}`);
  for (const [number, body] of byNumber(voices)) {
    lines.push(`Audio ${number}: ${body}, belongs only to Image ${number}.`);
  }
  return [...lines, ...rest].join("\n");
}

/** The text of subject N's line, without the `Image N:` label. */
export function subjectDescription(text: string, number: number): string {
  return splitDescriptions(text).subjects.get(number) ?? "";
}

/** The text of the scene line, without the label and the "Scene" role word. */
export function sceneDescription(text: string): string {
  return splitDescriptions(text).scene ?? "";
}

/** Voice N's description, without the label and the "belongs only to Image N" ending. */
export function voiceDescription(text: string, number: number): string {
  return splitDescriptions(text).voices.get(number) ?? "";
}

/** The Descriptions text with voice N's description replaced. An empty value means the default. */
export function setVoiceDescription(
  text: string,
  number: number,
  value: string,
  sceneNumber: number,
): string {
  const lines = splitDescriptions(text);
  lines.voices.set(number, value.replace(/\n+/g, " "));
  return joinDescriptions(lines, sceneNumber);
}

/** A description box: subject N's, or the scene's. */
export type MsrSlot = number | "scene";

/** The text of a description box. */
export function slotDescription(descriptions: string, slot: MsrSlot): string {
  return slot === "scene"
    ? sceneDescription(descriptions)
    : subjectDescription(descriptions, slot);
}

/** The Descriptions text with one line replaced. An empty value removes the line. */
export function setDescription(
  text: string,
  slot: MsrSlot,
  value: string,
  sceneNumber: number,
): string {
  const lines = splitDescriptions(text);
  const body = value.replace(/\n+/g, " ");
  if (slot === "scene") lines.scene = body.replace(SCENE_ROLE, "");
  else lines.subjects.set(slot, body);
  return joinDescriptions(lines, sceneNumber);
}

const WEARS = /\bImage\s*(\d+)\s*,?\s*(?:is\s+)?(?:wearing|wears|dressed in|puts on)\s+Image\s*(\d+)(?!\d)/gi;
// Like the backend's Fill tidy: only an item that ends in a style word is a tag ("feature-filmstyle"
// is one; "a Zorro-style eye mask" is a detail).
const STYLE_ITEM = /style$|\bfeature-film$|\btexture$|^photoreal/i;

/** A description's items without its role word, its shape and its style and texture tags. */
function garmentWords(body: string): string {
  return body
    .replace(/\.\s*$/, "")
    .split(",")
    .map((item) => item.trim())
    .filter(
      (item, index) =>
        item !== "" &&
        !(index === 0 && /^object$/i.test(item)) &&
        // Fill gives every object a shape ("rectangular shape"); worn, it only adds noise.
        !/\bshape\b/i.test(item) &&
        !STYLE_ITEM.test(item),
    )
    .join(", ");
}

/** The item a run adds to a wearer's line for garment G, or null when Image G is not an object. */
function wornItem(subjects: ReadonlyMap<number, string>, garment: number): string | null {
  const garmentBody = subjects.get(garment);
  if (garmentBody !== undefined && !/^\s*object\b/i.test(garmentBody)) return null;
  const words = garmentBody === undefined ? "" : garmentWords(garmentBody);
  return `wearing Image ${garment}${words ? `, ${words}` : ""}`;
}

/**
 * The Descriptions text a run sends: the typed lines, the scene line with the scene's number,
 * and an `Audio N:` line for each voice clip, with "Voice" when the user did not describe it.
 * The run adds the role words, the style and the clothing the script puts on a wearer.
 */
export function descriptionsForRun(
  text: string,
  voiceNumbers: readonly number[],
  sceneNumber: number,
  hasScene: boolean,
): string {
  const lines = splitDescriptions(text);
  // Subjects have no gaps, so the ones with an image are 1 to sceneNumber - 1. The text of a
  // cleared image stays in the form, but sending it would give two lines one number.
  for (const [number, body] of lines.subjects) {
    if (number >= sceneNumber) lines.subjects.delete(number);
    else lines.subjects.set(number, body.trim());
  }
  // Like a cleared subject, a cleared scene keeps its text in the form but is not sent.
  lines.scene = hasScene ? (lines.scene?.trim() ?? null) : null;
  const voices = new Map<number, string>();
  for (const number of voiceNumbers) {
    // The line adds its own comma and period around the description.
    const body = (lines.voices.get(number) ?? "").trim().replace(/[\s,.]+$/, "");
    voices.set(number, body === "" ? DEFAULT_VOICE : body);
  }
  lines.voices = voices;
  return joinDescriptions(lines, sceneNumber);
}

/**
 * The editable Descriptions text of a run's sent text: a voice line that only says the default
 * word goes, as an empty voice box sends it anyway. With the script of an older run, the
 * clothing that run wrote into a wearer's line goes too.
 */
export function editableDescriptionsFromRun(
  sent: string,
  sceneNumber: number,
  script = "",
): string {
  const lines = splitDescriptions(sent);
  // Last added first, so each wearer's line is unwound in the reverse order it was built.
  const pairs = [
    ...new Map(
      [...script.matchAll(WEARS)].map(([, wearer, garment]) => [
        `${Number(wearer)}:${Number(garment)}`,
        [Number(wearer), Number(garment)] as const,
      ]),
    ).values(),
  ].reverse();
  for (const [wearer, garment] of pairs) {
    const body = lines.subjects.get(wearer);
    const worn = wornItem(lines.subjects, garment);
    if (body === undefined || worn === null) continue;
    const bare = body.replace(/\.\s*$/, "");
    const without = bare.includes(`, ${worn}, `)
      ? bare.replace(`, ${worn}, `, ", ")
      : bare.endsWith(`, ${worn}`)
        ? bare.slice(0, -`, ${worn}`.length)
        : bare.startsWith(`${worn}, `)
          ? bare.slice(`${worn}, `.length)
          : null;
    if (without !== null) lines.subjects.set(wearer, `${without}.`);
  }
  for (const [number, body] of lines.voices) {
    if (body.trim() === DEFAULT_VOICE) lines.voices.delete(number);
  }
  return joinDescriptions(lines, sceneNumber);
}

const ROLE_WORD = /^(character|object)$/i;
const TEXTURE_TAG = /^realistic texture$/i;
const STYLE_TAG = /style$|\bfeature-film$|^photoreal/i;

function items(body: string): string[] {
  return body
    .replace(/\.\s*$/, "")
    .split(",")
    .map((item) => item.trim())
    .filter((item) => item !== "");
}

/** The form's text, roles and style of an older run's sent text. */
export type SplitRunDescriptions = {
  descriptions: string;
  /** By subject number; a line with no role word has none. */
  roles: Map<number, MsrRole>;
  style: string;
};

/**
 * An older run's sent text, split once into what the form now keeps apart. Such a run wrote the
 * role word, the style and the texture tag into each line, and the clothing the script puts on
 * a wearer; now the role and the style have their own controls and the run adds the rest.
 */
export function splitOlderRunDescriptions(
  sent: string,
  sceneNumber: number,
  script: string,
): SplitRunDescriptions {
  const lines = splitDescriptions(editableDescriptionsFromRun(sent, sceneNumber, script));
  const roles = new Map<number, MsrRole>();
  let style = "";
  const bare = (body: string[]): string => {
    const kept = [...body];
    while (kept.length > 0 && TEXTURE_TAG.test(kept[kept.length - 1]!)) kept.pop();
    return kept
      .filter((item) => {
        if (!STYLE_TAG.test(item)) return true;
        // The first line's style is the run's; the lines all carried the same one.
        if (style === "") style = item;
        return false;
      })
      .join(", ");
  };
  for (const [number, body] of [...lines.subjects].sort(([a], [b]) => a - b)) {
    const [first, ...rest] = items(body);
    if (first !== undefined && ROLE_WORD.test(first)) {
      roles.set(number, first.toLowerCase() as MsrRole);
      lines.subjects.set(number, bare(rest));
    } else {
      lines.subjects.set(number, bare(items(body)));
    }
  }
  if (lines.scene !== null) lines.scene = bare(items(lines.scene));
  return { descriptions: joinDescriptions(lines, sceneNumber), roles, style };
}

/** An old image number and its new one, or null for a removed image. Other numbers stay. */
export type ImageRenumbering = ReadonlyMap<number, number | null>;

/** What a mention of a removed image becomes, so the user sees it and rewrites the line. */
export const REMOVED_IMAGE = "[removed image]";

export const IMAGE_MENTION = /\bImage\s*(\d+)(?!\d)/gi;

/** The text with each `Image N` moved to its new number, in one pass so numbers do not chain. */
export function renumberImages(text: string, renumbering: ImageRenumbering): string {
  return text.replace(IMAGE_MENTION, (mention, digits: string) => {
    const from = Number(digits);
    if (!renumbering.has(from)) return mention;
    const to = renumbering.get(from);
    return to == null ? REMOVED_IMAGE : `Image ${to}`;
  });
}

/** The image numbers the text names, each once, in order of first mention. */
export function mentionedImages(text: string): number[] {
  return [...new Set([...text.matchAll(IMAGE_MENTION)].map((mention) => Number(mention[1])))];
}

/**
 * The Descriptions text after the subjects moved: each line takes its image's new number, the
 * lines of a removed image go, and mentions inside the lines move like the script's.
 */
export function renumberDescriptions(
  text: string,
  renumbering: ImageRenumbering,
  sceneNumber: number,
): string {
  const lines = splitDescriptions(text);
  const move = (byNumber: Map<number, string>) => {
    const moved = new Map<number, string>();
    for (const [from, body] of byNumber) {
      const to = renumbering.has(from) ? renumbering.get(from) : from;
      if (to != null) moved.set(to, renumberImages(body, renumbering));
    }
    return moved;
  };
  return joinDescriptions(
    {
      subjects: move(lines.subjects),
      scene: lines.scene === null ? null : renumberImages(lines.scene, renumbering),
      voices: move(lines.voices),
      rest: lines.rest.map((line) => renumberImages(line, renumbering)),
    },
    sceneNumber,
  );
}

const QUOTED_LINE =/"[^"]*\S[^"]*"|“[^”]*\S[^”]*”/;

/**
 * The voiced image numbers when the script has no quoted line at all, else none. With voice
 * clips and nothing to say, the model speaks words of the prompt. Who says which line is left
 * to the writer: matching lines to images by name misses scripts that use role names.
 */
export function voicesWithoutLine(
  script: string,
  imageNumbers: readonly number[],
): number[] {
  return QUOTED_LINE.test(script) ? [] : [...imageNumbers];
}
