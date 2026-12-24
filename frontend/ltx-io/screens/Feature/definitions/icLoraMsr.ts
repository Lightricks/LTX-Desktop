import type { components } from "../../../../generated/backend-openapi";
import type { IcLoraMsrRecipe } from "../../../../lib/ic-lora-recipes.ts";
import {
  type OfferingId,
  type VideoGenerationDuration,
  type VideoGenerationFps,
  type VideoGenerationResolution,
  isVideoGenerationAspectRatio,
  withDefaultOffering,
} from "../../../../lib/video-generation-model-specs.ts";
import { readGenerationParams } from "../../../lib/resultsFeedModel.ts";
import {
  type VideoFeatureAspectRatio,
  isLocalVideoSelectionReady,
} from "../../../lib/videoFieldPolicy.ts";
import { applyVideoSettingsChange } from "../../../lib/videoSettingsControls.ts";
import {
  MSR_MAX_SUBJECTS,
  audioReferenceCount,
  emptySubjectReferences,
  validateSubjectReferences,
} from "../fields/subjectReferences.ts";
import {
  type ImageRenumbering,
  type MsrRole,
  type MsrSlot,
  REMOVED_IMAGE,
  descriptionsForRun,
  editableDescriptionsFromRun,
  mentionedImages,
  renumberDescriptions,
  renumberImages,
  setDescription,
  splitDescriptions,
  splitOlderRunDescriptions,
  voicesWithoutLine,
} from "../msrDescriptions.ts";
import type {
  AssetRef,
  FeatureDefinition,
  FeatureFormModel,
  FeatureValues,
  SubjectReference,
  ValidationIssue,
} from "../types.ts";

import { type IcLoraRecipeMemory, icLoraMeterModel } from "./icLoraMemory.ts";
import { icLoraVariantId } from "./icLoraNormalize.ts";
import {
  type IcLoraAudioMode,
  type SynthesizedIcLoraCatalogSettings,
  type SynthesizedIcLoraContext,
  isIcLoraAudioMode,
  isSynthesizedIcLoraResolution,
  isSynthesizedIcLoraUnavailable,
  normalizeSynthesizedIcLoraValues,
  readSynthesizedCommonParams,
  synthesizedIcLoraVideoOptionFields,
} from "./icLoraSynthesizedCommon.ts";
import { readAssetRef } from "./videoFeature.ts";

type CreateIcLoraMsrRequest = components["schemas"]["CreateIcLoraMsrRequest"];
type IcLoraRecipeMemoryInput = components["schemas"]["IcLoraRecipeMemoryRequest"];

export type IcLoraMsrSchema = {
  subjects: { kind: "subject-references"; value: SubjectReference[] };
  scene: { kind: "image-asset"; value: AssetRef | null };
  descriptions: { kind: "textarea" };
  /** One role per subject slot. The run adds the role word to each subject's line. */
  roles: { kind: "hidden"; value: MsrRole[] };
  /** The art style, which the run adds to every image line. */
  style: { kind: "textarea" };
  prompt: { kind: "textarea" };
  // The run has no NAG. The value stays empty so the shared synthesized helpers apply.
  negativePrompt: { kind: "textarea" };
  model: { kind: "options"; value: OfferingId };
  variant: { kind: "options"; value: string };
  aspectRatio: { kind: "options"; value: VideoFeatureAspectRatio };
  resolution: { kind: "options"; value: VideoGenerationResolution };
  duration: { kind: "options"; value: VideoGenerationDuration };
  fps: { kind: "options"; value: VideoGenerationFps };
  audioMode: { kind: "options"; value: IcLoraAudioMode };
  loraStrength: { kind: "slider"; value: number };
};

export type IcLoraMsrValues = FeatureValues<IcLoraMsrSchema>;
/** The subject slots and the scene of an MSR form. */
export type MsrInputs = { subjects: SubjectReference[]; scene: AssetRef | null };

export type IcLoraMsrContext = SynthesizedIcLoraContext & {
  /** The MSR job's own ask. The Fast cell of the same size prices a far smaller job. */
  recipeMemory?: IcLoraRecipeMemory | null;
  /** The packaged example inputs that fill a new form and Reset. */
  seed?: MsrInputs;
  /** The role of each image made with Create with AI in this form, by asset id. */
  presetRoles?: ReadonlyMap<string, MsrRole>;
};

/** A subject's role when nothing says otherwise. */
export const DEFAULT_MSR_ROLE: MsrRole = "character";

/** The role a Create with AI preset makes an image for, or null for the scene or no preset. */
export function msrPresetRole(preset: string | undefined): MsrRole | null {
  if (preset === "msr-character") return "character";
  if (preset === "msr-object" || preset === "msr-clothing") return "object";
  return null;
}

function slotRoles(bySubject: ReadonlyMap<number, MsrRole> = new Map()): MsrRole[] {
  return Array.from(
    { length: MSR_MAX_SUBJECTS },
    (_, index) => bySubject.get(index + 1) ?? DEFAULT_MSR_ROLE,
  );
}

/** A Fill, a description box's refresh or Enhance, while it runs. */
export type MsrRewrite = "fill" | "refresh" | "enhance";

/**
 * A description box's state: one with no image is not sent, and while a rewrite runs every box
 * is read-only, so its reply never lands on text typed meanwhile.
 */
export function msrBoxState(
  hasImage: boolean,
  running: MsrRewrite | null,
): "disabled" | "readOnly" | "editable" {
  if (!hasImage) return "disabled";
  return running === null ? "editable" : "readOnly";
}

/**
 * The packaged example inputs: `images` are subjects 1 to 3 and then the scene, `voices`
 * holds the voice of subject 2. Subject 4 stays empty. Undefined until every file is in.
 */
export function msrSeedInputs(
  images: readonly AssetRef[] | undefined,
  voices: readonly AssetRef[] | undefined,
): MsrInputs | undefined {
  const [hedgehog, owl, cup, cafe] = images ?? [];
  const [owlVoice] = voices ?? [];
  if (!hedgehog || !owl || !cup || !cafe || !owlVoice) return undefined;
  const subjects = emptySubjectReferences();
  subjects[0] = { image: hedgehog, audio: null };
  subjects[1] = { image: owl, audio: owlVoice };
  subjects[2] = { image: cup, audio: null };
  return { subjects, scene: cafe };
}

/** What the memory advice prices for an MSR form: the clip the run makes. */
export function msrMemoryInput(values: IcLoraMsrValues): IcLoraRecipeMemoryInput | null {
  if (
    !isVideoGenerationAspectRatio(values.aspectRatio) ||
    !isSynthesizedIcLoraResolution(values.resolution)
  ) {
    return null;
  }
  return {
    model: values.model,
    resolution: values.resolution,
    cells: [values.resolution],
    audioMode: values.audioMode,
    scale: values.loraStrength,
    shape: {
      aspectRatio: values.aspectRatio,
      duration: values.duration,
      fps: values.fps,
    },
  };
}

function defaultsFor(
  recipe: IcLoraMsrRecipe,
  settings?: SynthesizedIcLoraCatalogSettings | null,
): IcLoraMsrValues {
  const audio = settings?.audio_mode;
  // The example's text is written as a run sent it, with role words and the style in each line.
  const demo = splitOlderRunDescriptions(
    recipe.demoDescriptions,
    splitDescriptions(recipe.demoDescriptions).subjects.size + 1,
    recipe.demoPrompt,
  );
  return {
    subjects: emptySubjectReferences(),
    scene: null,
    descriptions: demo.descriptions,
    roles: slotRoles(demo.roles),
    style: demo.style,
    prompt: recipe.demoPrompt,
    negativePrompt: "",
    model: "ltx-2.5-fast",
    variant: "",
    aspectRatio: "16:9",
    resolution: "720p",
    duration: recipe.homeDefaults.seconds,
    fps: recipe.homeDefaults.fps,
    audioMode: isIcLoraAudioMode(audio) ? audio : "generated",
    loraStrength: recipe.homeDefaults.loraStrength,
  };
}

/** The subject slots and scene of a saved spec, or null when the spec is not an MSR spec. */
export function readMsrInputs(spec: unknown): MsrInputs | null {
  if (typeof spec !== "object" || spec === null || !("inputs" in spec)) return null;
  const { inputs } = spec;
  if (typeof inputs !== "object" || inputs === null || !("subjects" in inputs))
    return null;
  if (!Array.isArray(inputs.subjects) || inputs.subjects.length > MSR_MAX_SUBJECTS)
    return null;
  const subjects = emptySubjectReferences();
  for (const [index, raw] of inputs.subjects.entries()) {
    if (typeof raw !== "object" || raw === null) return null;
    const image = readAssetRef("image" in raw ? raw.image : null);
    if (image == null) return null;
    subjects[index] = { image, audio: readAssetRef("audio" in raw ? raw.audio : null) };
  }
  return { subjects, scene: readAssetRef("scene" in inputs ? inputs.scene : null) };
}

function hasSubject(values: IcLoraMsrValues): boolean {
  return values.subjects[0]?.image != null;
}

export function sceneNumber(values: Pick<IcLoraMsrValues, "subjects">): number {
  return values.subjects.filter((subject) => subject.image != null).length + 1;
}

/** The backend caps the script and the descriptions at this many characters each. */
export const MSR_MAX_TEXT_CHARS = 4000;
/** The backend caps the style at this many characters. */
export const MSR_MAX_STYLE_CHARS = 200;

/** With Audio Off the run makes no sound, so the voice clips are not sent. */
export function msrVoicesIgnored(values: Pick<IcLoraMsrValues, "audioMode">): boolean {
  return values.audioMode === "off";
}

type DescriptionInputs = Pick<
  IcLoraMsrValues,
  "subjects" | "scene" | "descriptions" | "audioMode"
>;

/**
 * The Descriptions of the references the run uses: a cleared image's or scene's line and the
 * voices of an Audio Off run are left out. Generate sends this and Enhance reads it, so a
 * rewrite does not bring back a reference the run will not get.
 */
export function msrActiveDescriptions(values: DescriptionInputs): string {
  return descriptionsForRun(
    values.descriptions,
    msrVoicesIgnored(values)
      ? []
      : values.subjects.flatMap((subject, index) => (subject.audio ? [index + 1] : [])),
    sceneNumber(values),
    values.scene != null,
  ).trim();
}

/** A length as the backend counts it: code points, not UTF-16 units. */
function backendLength(text: string): number {
  return [...text].length;
}

/**
 * Why Enhance cannot send this script and these descriptions, or null. The rewrite endpoint caps
 * each at `MSR_MAX_TEXT_CHARS`; the script is counted after the backend trims it.
 */
export function enhanceScriptLimitIssue(descriptions: string, script: string): string | null {
  const scriptLength = backendLength(script.trim());
  if (scriptLength > MSR_MAX_TEXT_CHARS) {
    return `The script is too long to enhance: ${scriptLength} of ${MSR_MAX_TEXT_CHARS} characters.`;
  }
  const descriptionsLength = backendLength(descriptions);
  if (descriptionsLength > MSR_MAX_TEXT_CHARS) {
    return `The descriptions are too long to enhance: ${descriptionsLength} of ${MSR_MAX_TEXT_CHARS} characters together.`;
  }
  return null;
}

function subjectImages(subjects: readonly SubjectReference[]): AssetRef[] {
  return subjects.flatMap((subject) => (subject.image ? [subject.image] : []));
}

/**
 * How the image numbers moved when a subject was added or removed, or the scene was cleared, or
 * null when none moved. A removed subject or scene maps to null. The scene is the number after
 * the last subject, so it moves too.
 */
export function imageRenumbering(
  before: MsrInputs,
  after: MsrInputs,
): ImageRenumbering | null {
  const was = subjectImages(before.subjects);
  const now = subjectImages(after.subjects);
  // Marked at once: left as it was, the number would name the next subject added.
  if (before.scene != null && after.scene == null) {
    return new Map([[was.length + 1, null]]);
  }
  if (was.length === now.length) return null;
  const renumbering = new Map<number, number | null>();
  was.forEach((image, index) => {
    // The same AssetRef object: a removal moves the subjects, it does not copy them.
    const at = now.indexOf(image);
    renumbering.set(index + 1, at < 0 ? null : at + 1);
  });
  if (before.scene != null) renumbering.set(was.length + 1, now.length + 1);
  return [...renumbering].some(([from, to]) => from !== to) ? renumbering : null;
}

/** After a subject is added or removed, the script and descriptions follow the new numbers. */
function withRenumberedText(
  before: IcLoraMsrValues,
  after: IcLoraMsrValues,
): IcLoraMsrValues {
  const renumbering = imageRenumbering(before, after);
  if (renumbering === null) return after;
  const prompt = renumberImages(after.prompt, renumbering);
  // A cleared scene keeps its line in the form for when it comes back, and no subject moved,
  // so only the script's mentions change.
  if (subjectImages(before.subjects).length === subjectImages(after.subjects).length) {
    return { ...after, prompt };
  }
  return {
    ...after,
    prompt,
    descriptions: renumberDescriptions(after.descriptions, renumbering, sceneNumber(after)),
  };
}

/**
 * The form after its images changed: the script and descriptions follow the subjects that moved,
 * each role moves with its subject, and a replaced image's description is cleared and its role
 * reset to the new image's. A new image's role is the preset it was made with, else Character.
 */
export function withImageChanges(
  before: IcLoraMsrValues,
  after: IcLoraMsrValues,
  presetRoles: ReadonlyMap<string, MsrRole> = new Map(),
): IcLoraMsrValues {
  const renumbered = withRenumberedText(before, after);
  const roles = after.subjects.map((subject, index) => {
    const image = subject.image;
    if (image == null) return DEFAULT_MSR_ROLE;
    // The same AssetRef object: a removal moves the subjects, it does not copy them.
    const moved = before.subjects.findIndex((was) => was.image === image);
    const at =
      moved >= 0 ? moved : before.subjects[index]?.image?.assetId === image.assetId ? index : -1;
    return at >= 0
      ? (before.roles[at] ?? DEFAULT_MSR_ROLE)
      : (presetRoles.get(image.assetId) ?? DEFAULT_MSR_ROLE);
  });
  // An added or removed subject moves the others; their descriptions move with them.
  const subjectsMoved =
    subjectImages(before.subjects).length !== subjectImages(after.subjects).length;
  const pairs: [MsrSlot, AssetRef | null, AssetRef | null][] = [
    ...(subjectsMoved ? [] : before.subjects).map(
      (subject, index): [MsrSlot, AssetRef | null, AssetRef | null] => [
        index + 1,
        subject.image,
        after.subjects[index]?.image ?? null,
      ],
    ),
    ["scene", before.scene, after.scene],
  ];
  let descriptions = renumbered.descriptions;
  for (const [slot, was, now] of pairs) {
    if (was != null && now != null && was.assetId !== now.assetId) {
      descriptions = setDescription(descriptions, slot, "", sceneNumber(after));
    }
  }
  return { ...renumbered, descriptions, roles };
}

function readRoles(value: unknown): MsrRole[] | null {
  if (!Array.isArray(value)) return null;
  const roles = value.filter((role): role is MsrRole => role === "character" || role === "object");
  return roles.length === value.length ? roles : null;
}

/**
 * A saved run's descriptions, roles and style as the form shows them. A run with roles saved
 * the typed text; an older run saved the text it sent, which is split once into the three.
 */
export function msrTextFromRun(
  params: Record<string, unknown>,
  subjectsSceneNumber: number,
): Pick<IcLoraMsrValues, "descriptions" | "roles" | "style"> {
  const sent = typeof params.descriptions === "string" ? params.descriptions : "";
  const roles = readRoles(params.roles);
  if (roles !== null) {
    return {
      descriptions: editableDescriptionsFromRun(sent, subjectsSceneNumber),
      roles: slotRoles(new Map(roles.map((role, index) => [index + 1, role]))),
      style: typeof params.style === "string" ? params.style : "",
    };
  }
  const script = typeof params.prompt === "string" ? params.prompt : "";
  const split = splitOlderRunDescriptions(sent, subjectsSceneNumber, script);
  return { descriptions: split.descriptions, roles: slotRoles(split.roles), style: split.style };
}

/**
 * The image numbers of the subjects with a voice clip. Like the script chips, they count only
 * the subjects with an image, so a gap moves them.
 */
export function voicedImageNumbers(subjects: readonly SubjectReference[]): number[] {
  return subjects
    .filter((subject) => subject.image != null)
    .flatMap((subject, index) => (subject.audio != null ? [index + 1] : []));
}

function voiceWithoutLineIssue(values: IcLoraMsrValues): ValidationIssue | null {
  if (msrVoicesIgnored(values) || values.prompt.trim() === "") return null;
  const [first, ...more] = voicesWithoutLine(
    values.prompt,
    voicedImageNumbers(values.subjects),
  );
  if (first === undefined) return null;
  const message =
    more.length === 0
      ? `Image ${first} has a voice clip but no line in the script. Add its line in double quotes, such as Image ${first} says "…", or remove the voice.`
      : `Image ${first} and Image ${more.join(" and Image ")} have voice clips but no line in the script. Add each line in double quotes, such as Image ${first} says "…", or remove the voice.`;
  return {
    id: "voice-without-line",
    fieldId: "prompt",
    message,
    alwaysRevealed: true,
    blocksGenerate: false,
  };
}

export function createIcLoraMsrDefinition(
  recipe: IcLoraMsrRecipe,
  settings?: SynthesizedIcLoraCatalogSettings | null,
): FeatureDefinition<
  IcLoraMsrSchema,
  CreateIcLoraMsrRequest,
  IcLoraMsrContext,
  IcLoraMsrRecipe["id"]
> {
  const defaults = defaultsFor(recipe, settings);

  function fromGeneration(
    spec: unknown,
    context: IcLoraMsrContext,
  ): IcLoraMsrValues | null {
    const params = readGenerationParams(spec);
    const inputs = readMsrInputs(spec);
    if (!params || !inputs) return null;
    return {
      ...inputs,
      ...msrTextFromRun(params, sceneNumber(inputs)),
      aspectRatio: isVideoGenerationAspectRatio(params.aspectRatio)
        ? params.aspectRatio
        : defaults.aspectRatio,
      ...readSynthesizedCommonParams(params, context, defaults),
      negativePrompt: "",
    };
  }

  function normalize(
    values: IcLoraMsrValues,
    context: IcLoraMsrContext,
  ): IcLoraMsrValues {
    const normalized = normalizeSynthesizedIcLoraValues<IcLoraMsrSchema>(values, context, defaults);
    // A form kept from before roles and the style had their own values.
    return Array.isArray(normalized.roles) && typeof normalized.style === "string"
      ? normalized
      : {
          ...normalized,
          roles: Array.isArray(normalized.roles) ? normalized.roles : slotRoles(),
          style: typeof normalized.style === "string" ? normalized.style : "",
        };
  }

  function validate(values: IcLoraMsrValues): ValidationIssue[] {
    const issues = validateSubjectReferences(values.subjects, "subjects");
    if (!hasSubject(values)) {
      issues.push({
        id: "subjects-required",
        fieldId: "subjects",
        message: "Add an image for subject 1.",
        alwaysRevealed: true,
      });
    }
    const script = values.prompt.trim();
    if (script === "") {
      issues.push({
        id: "prompt-required",
        fieldId: "prompt",
        message: "Script is required.",
        alwaysRevealed: true,
      });
    } else if (script.length > MSR_MAX_TEXT_CHARS) {
      issues.push({
        id: "prompt-too-long",
        fieldId: "prompt",
        message: `The script is too long: ${script.length} of ${MSR_MAX_TEXT_CHARS} characters.`,
        alwaysRevealed: true,
      });
    }
    const descriptions = msrActiveDescriptions(values);
    if (descriptions.length > MSR_MAX_TEXT_CHARS) {
      issues.push({
        id: "descriptions-too-long",
        fieldId: "subjects",
        message: `The descriptions are too long: ${descriptions.length} of ${MSR_MAX_TEXT_CHARS} characters together.`,
        alwaysRevealed: true,
      });
    }
    if (backendLength(values.style.trim()) > MSR_MAX_STYLE_CHARS) {
      issues.push({
        id: "style-too-long",
        fieldId: "scene",
        message: `The style is too long: keep it under ${MSR_MAX_STYLE_CHARS} characters.`,
        alwaysRevealed: true,
      });
    }
    // Last, so a field shows a blocking issue before these warnings.
    if (values.prompt.includes(REMOVED_IMAGE)) {
      issues.push({
        id: "prompt-removed-image",
        fieldId: "prompt",
        message: `The script still names a removed image. Rewrite or delete ${REMOVED_IMAGE}.`,
        alwaysRevealed: true,
        blocksGenerate: false,
      });
    }
    // Such as the scene's number after the scene was removed, or a typo.
    const lastImage = sceneNumber(values) - (values.scene ? 0 : 1);
    const unknown = mentionedImages(values.prompt).filter((n) => n < 1 || n > lastImage);
    if (unknown.length > 0) {
      const names = unknown.map((n) => `Image ${n}`).join(" and ");
      issues.push({
        id: "prompt-unknown-image",
        fieldId: "prompt",
        message: `The script names ${names}, which ${unknown.length === 1 ? "has" : "have"} no image.`,
        alwaysRevealed: true,
        blocksGenerate: false,
      });
    }
    const voiceWarning = voiceWithoutLineIssue(values);
    if (voiceWarning) issues.push(voiceWarning);
    return issues;
  }

  function toCreateBody(
    values: IcLoraMsrValues,
    context?: IcLoraMsrContext,
  ): CreateIcLoraMsrRequest {
    if (
      validateSubjectReferences(values.subjects, "subjects").length > 0 ||
      !hasSubject(values)
    ) {
      throw new Error("The subject images are not valid.");
    }
    if (
      !isVideoGenerationAspectRatio(values.aspectRatio) ||
      !isSynthesizedIcLoraResolution(values.resolution)
    ) {
      throw new Error("A valid aspect ratio and resolution are required.");
    }
    const variantId = icLoraVariantId(values, context);
    // The clips stay in the form, so turning Audio back on brings them back.
    const sendVoices = !msrVoicesIgnored(values);
    const subjects = values.subjects.flatMap(({ image, audio }) =>
      image == null
        ? []
        : [
            {
              image: { assetId: image.assetId },
              ...(audio && sendVoices ? { audio: { assetId: audio.assetId } } : {}),
            },
          ],
    );
    return {
      contract_version: 1,
      inputs: {
        subjects,
        ...(values.scene ? { scene: { assetId: values.scene.assetId } } : {}),
      },
      params: {
        prompt: values.prompt.trim(),
        descriptions: msrActiveDescriptions(values),
        // One per subject sent; the run writes each role word and the style into the lines.
        roles: values.roles.slice(0, sceneNumber(values) - 1),
        style: values.style.trim() || null,
        negativePrompt: "",
        model: values.model,
        aspectRatio: values.aspectRatio,
        resolution: values.resolution,
        duration: values.duration,
        fps: values.fps,
        audioMode: values.audioMode,
        scale: values.loraStrength,
        ...(variantId ? { variantId } : {}),
        promptProvenance: "typed",
      },
    };
  }

  function form(
    values: IcLoraMsrValues,
    context: IcLoraMsrContext,
  ): FeatureFormModel<IcLoraMsrSchema> {
    const { aspectRatio, tail } = synthesizedIcLoraVideoOptionFields<IcLoraMsrSchema>(
      values,
      context,
    );
    return {
      fields: [
        {
          kind: "subject-references",
          id: "subjects",
          label: "Subjects",
          dataKey: "subjects",
          hint: "Subject N is Image N in the script; type @ there to add it. Under each image, pick Character or Object. For clothing, write \"Image 1 wearing Image 3\" in the script.",
          ...(msrVoicesIgnored(values) && audioReferenceCount(values.subjects) > 0
            ? { notice: "Voice clips are ignored when Audio is Off." }
            : {}),
        },
        {
          kind: "image-asset",
          id: "scene",
          label: `Scene (optional, Image ${sceneNumber(values)})`,
          dataKey: "scene",
        },
        {
          kind: "textarea",
          id: "prompt",
          label: "Script",
          dataKey: "prompt",
          placeholder: recipe.placeholder,
          helpText: [
            {
              title: "Image numbers",
              text: "Call subjects and the scene by image number: type @ or click an image above the script. Anything else in plain words.",
              pinned: true,
            },
            {
              title: "Shots",
              text: "Separate shots with | and start each with its length, like [3s]. Lengths add up to the clip; 3 s or more each.",
              pinned: true,
            },
            {
              title: "Dialogue",
              text: 'One speaker per shot, words in double quotes: Image 1 says "Let\'s go!"',
              pinned: true,
            },
            {
              title: "First shot",
              text: "Wide shot matching the scene image, with positions: Image 1 on the left, Image 2 on the right.",
            },
            {
              title: "Next shots",
              text: 'Start with "The camera cuts to" and a framing: close-up, over-the-shoulder, insert.',
            },
            {
              title: "Motion and reactions",
              text: 'Say what moves in each shot it moves. In close-ups, write the reaction: "she gasps, then laughs".',
            },
            {
              title: "Cast",
              text: "Two characters work best. Use other slots for objects or clothing.",
            },
            {
              title: "Enhance",
              text: "Optional. Turns a one-line idea into shots, or adds missing framing and image numbers. Your words stay as written.",
            },
            {
              title: "Example (9 s)",
              text: [
                "[3s] Wide shot matching Image 4, a beach at sunset. Image 1 on the left holding Image 3, Image 2 on the right.",
                '| [3s] The camera cuts to a close-up of Image 1, who grins and says "Let\'s get ready to rumble!"',
                '| [3s] The camera cuts to a close-up of Image 2, who replies "Bring it on!"',
              ].join("\n"),
            },
          ],
        },
        aspectRatio,
        ...tail,
      ],
      memory:
        context.recipeMemory != null ? icLoraMeterModel(context.recipeMemory) : null,
    };
  }

  function seedValues(context: IcLoraMsrContext): IcLoraMsrValues {
    return { ...withDefaultOffering(context.specs, defaults), ...context.seed };
  }

  return {
    id: recipe.id,
    title: recipe.title,
    defaults,
    initialValues: seedValues,
    resetValues: seedValues,
    form,
    applyChange: (values, change, context) =>
      withImageChanges(
        values,
        normalize(
          applyVideoSettingsChange<IcLoraMsrSchema>(
            values,
            change,
            context.specs,
            withDefaultOffering(context.specs, defaults),
          ),
          context,
        ),
        context.presetRoles,
      ),
    normalize,
    fromGeneration,
    validate,
    toCreateBody,
    isReady: (values, context) =>
      hasSubject(values) &&
      validateSubjectReferences(values.subjects, "subjects").length === 0 &&
      values.prompt.trim() !== "" &&
      isLocalVideoSelectionReady(values, context.specs),
    isUnavailable: isSynthesizedIcLoraUnavailable,
  };
}
