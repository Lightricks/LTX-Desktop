import { useMemo, useState } from "react";

import { type IcLoraMsrRecipeId, getIcLoraMsrRecipe } from "@/lib/ic-lora-recipes";

import {
  type EnhanceProviderChoice,
  useEnhanceProviderChoice,
} from "../../hooks/useEnhanceProviderChoice";
import { useIcLoraRecipeMemory } from "../../hooks/useIcLoraRecipeMemory";
import { useFeatureFormStore } from "../../stores/featureFormStore";

import {
  type CatalogGenerateControls,
  CatalogInstallPreflight,
} from "./CatalogInstallPreflight";
import { EnhanceScriptButton } from "./EnhanceScriptButton";
import { FeatureFormScreen } from "./FeatureFormScreen";
import type { FeatureFormPresentationAdapter } from "./FeatureFormView";
import formStyles from "./FeatureFormView.module.scss";
import {
  FillDescriptionsButton,
  RefreshDescriptionButton,
} from "./FillDescriptionsButton";
import {
  MsrDescriptionBox,
  MsrStyleField,
  MsrVoiceDescriptionBox,
} from "./MsrDescriptionBox";
import MsrScriptEditor from "./MsrScriptEditor";
import { msrImageAssetAction } from "./createWithAiImageActions";
import {
  DEFAULT_MSR_ROLE,
  type IcLoraMsrContext,
  type IcLoraMsrSchema,
  type IcLoraMsrValues,
  MSR_MAX_TEXT_CHARS,
  type MsrRewrite,
  createIcLoraMsrDefinition,
  msrActiveDescriptions,
  msrBoxState,
  msrMemoryInput,
  msrPresetRole,
  msrSeedInputs,
  readMsrInputs,
  sceneNumber,
} from "./definitions/icLoraMsr";
import { orderVideoSettingsOptionFields } from "./fields/optionControlPresentation";
import { getVideoOptionIcon } from "./fields/videoOptionIcons";
import type { MsrRole, MsrSlot } from "./msrDescriptions";
import { ResultFrame } from "./results/ResultFrame";
import type { AssetRef } from "./types";
import { useStillsIcLoraForm } from "./useStillsIcLoraForm";

/** The packaged stills that fill an empty form: subjects 1 to 3, then the scene. */
const SEED_IDS = [
  "msr-hedgehog-image",
  "msr-owl-image",
  "msr-cup-image",
  "msr-cafe-image",
] as const;
/** The packaged voice of subject 2. */
const AUDIO_SEED_IDS = ["msr-owl-voice"] as const;

/** The images the script can name: the subjects with an image in order, then the scene. */
function msrScriptImages(values: IcLoraMsrValues): AssetRef[] {
  return [
    ...values.subjects.flatMap((subject) => (subject.image ? [subject.image] : [])),
    ...(values.scene ? [values.scene] : []),
  ];
}

/** The counter shows from here, so it does not crowd a short script. */
const SCRIPT_COUNTER_FROM = MSR_MAX_TEXT_CHARS * 0.9;

type PatchValues = (patch: Partial<IcLoraMsrValues>) => void;

function msrPresentation(
  /** One provider choice for Fill, ↻ and Enhance, so a switch on one applies to all. */
  enhanceChoice: EnhanceProviderChoice,
  running: MsrRewrite | null,
  setRunning: (running: MsrRewrite | null) => void,
  presetRoles: Map<string, MsrRole>,
): FeatureFormPresentationAdapter<IcLoraMsrSchema> {
  const locked = running !== null;
  const describeProps = (
    values: IcLoraMsrValues,
    patchValues: PatchValues,
    kind: MsrRewrite,
  ) => ({
    choice: enhanceChoice,
    state: values,
    patch: patchValues,
    locked,
    onBusyChange: (busy: boolean) => setRunning(busy ? kind : null),
  });
  const box = (
    slot: MsrSlot,
    hasImage: boolean,
    values: IcLoraMsrValues,
    patchValues: PatchValues,
  ) => (
    <MsrDescriptionBox
      slot={slot}
      descriptions={values.descriptions}
      sceneNumber={sceneNumber(values)}
      state={msrBoxState(hasImage, running)}
      setDescriptions={(descriptions) => patchValues({ descriptions })}
      role={
        slot === "scene"
          ? undefined
          : {
              value: values.roles[slot - 1] ?? DEFAULT_MSR_ROLE,
              set: (role) =>
                patchValues({
                  roles: values.roles.map((was, index) =>
                    index === slot - 1 ? role : was,
                  ),
                }),
            }
      }
      // With no image it has nothing to describe, so it shows disabled.
      refresh={
        <RefreshDescriptionButton
          slot={slot}
          {...describeProps(values, patchValues, "refresh")}
        />
      }
    />
  );
  return {
    getOptionIcon: getVideoOptionIcon,
    orderOptionFields: orderVideoSettingsOptionFields,
    imageAssetAction: (input) =>
      msrImageAssetAction({
        ...input,
        onPreset: (assetId, preset) => {
          const role = msrPresetRole(preset);
          if (role !== null) presetRoles.set(assetId, role);
        },
      }),
    subjectAccessory: ({ index, placement, values, patchValues }) =>
      placement === "voice" ? (
        <MsrVoiceDescriptionBox
          number={index + 1}
          descriptions={values.descriptions}
          sceneNumber={sceneNumber(values)}
          readOnly={locked}
          setDescriptions={(descriptions) => patchValues({ descriptions })}
        />
      ) : (
        box(index + 1, values.subjects[index]?.image != null, values, patchValues)
      ),
    imageAssetAccessory: ({ fieldId, values, patchValues }) =>
      fieldId === "scene" ? (
        <>
          {box("scene", values.scene != null, values, patchValues)}
          <MsrStyleField
            value={values.style}
            readOnly={locked}
            setValue={(style) => patchValues({ style })}
          />
          <FillDescriptionsButton {...describeProps(values, patchValues, "fill")} />
        </>
      ) : null,
    renderTextarea: ({ fieldId, label, values, value, setText, readOnly, placeholder, className }) =>
      fieldId === "prompt" ? (
        <MsrScriptEditor
          value={value}
          onChange={setText}
          images={msrScriptImages(values)}
          readOnly={readOnly}
          placeholder={placeholder}
          ariaLabel={label}
          className={className}
        />
      ) : null,
    textareaAccessory: ({ fieldId, values, setText }) =>
      fieldId === "prompt" ? (
        <>
          {values.prompt.trim().length >= SCRIPT_COUNTER_FROM ? (
            <span
              className={
                values.prompt.trim().length > MSR_MAX_TEXT_CHARS
                  ? formStyles.fieldError
                  : formStyles.fieldNotice
              }
            >
              {values.prompt.trim().length} / {MSR_MAX_TEXT_CHARS}
            </span>
          ) : null}
          <EnhanceScriptButton
            choice={enhanceChoice}
            descriptions={msrActiveDescriptions(values)}
            roles={values.roles.slice(0, sceneNumber(values) - 1)}
            model={values.model}
            script={values.prompt}
            seconds={Number(values.duration) || null}
            setScript={setText}
            locked={locked}
            onBusyChange={(busy) => setRunning(busy ? "enhance" : null)}
          />
        </>
      ) : null,
    isTextareaReadOnly: (fieldId) => fieldId === "prompt" && locked,
  };
}

function IcLoraMsrForm({
  recipeId,
  controls,
}: {
  recipeId: IcLoraMsrRecipeId;
  controls: CatalogGenerateControls;
}) {
  const recipe = getIcLoraMsrRecipe(recipeId);
  const form = useStillsIcLoraForm({
    recipeId,
    catalogId: recipe.catalogId,
    seedIds: SEED_IDS,
    audioSeedIds: AUDIO_SEED_IDS,
    readSeeded: readMsrInputs,
  });
  const enhanceChoice = useEnhanceProviderChoice();
  // Fill, a box's ↻ or Enhance in flight: the text they write is read-only until it ends.
  const [running, setRunning] = useState<MsrRewrite | null>(null);
  // Filled before the image reaches the form, so the subject's role follows its preset.
  const [presetRoles] = useState(() => new Map<string, MsrRole>());
  const definition = useMemo(
    () => createIcLoraMsrDefinition(recipe, { audio_mode: controls.defaultAudioMode }),
    [recipe, controls.defaultAudioMode],
  );
  const presentation = useMemo(
    () => msrPresentation(enhanceChoice, running, setRunning, presetRoles),
    [enhanceChoice, running, presetRoles],
  );
  const baseContext = useMemo<IcLoraMsrContext>(
    () => ({
      specs: form.specs,
      catalogVariants: controls.variants,
      supportedModels: form.supportedModels,
      seed: msrSeedInputs(form.seed, form.audioSeed),
      presetRoles,
    }),
    [
      form.specs,
      controls.variants,
      form.supportedModels,
      form.seed,
      form.audioSeed,
      presetRoles,
    ],
  );
  const storedValues = useFeatureFormStore((state) => state.getValues(recipe.id)) as
    | IcLoraMsrValues
    | undefined;
  const memoryInput = msrMemoryInput(
    storedValues ?? definition.initialValues?.(baseContext) ?? definition.defaults,
  );
  const recipeMemory = useIcLoraRecipeMemory(
    recipe.id,
    form.contextReady ? memoryInput : null,
  );
  const context = useMemo(
    () => ({ ...baseContext, recipeMemory }),
    [baseContext, recipeMemory],
  );
  if (!form.contextReady && form.resourceError == null) return null;
  return (
    <FeatureFormScreen
      definition={definition}
      context={context}
      contextReady={form.contextReady}
      resourceError={form.resourceError}
      createGeneration={form.createGeneration}
      ResultFrameAdapter={ResultFrame}
      EmptyStateAdapter={form.ExampleEmpty}
      presentation={presentation}
      generateLabel={controls.generateLabel}
      generateHint={controls.generateHint}
      generateBusy={controls.generateBusy}
      generateEnabled={controls.generateEnabled}
      actionError={controls.actionError}
      interceptGenerate={controls.interceptGenerate}
      onCancelGenerate={controls.onCancelGenerate}
    />
  );
}

export function IcLoraMsrFeatureScreen({ recipeId }: { recipeId: IcLoraMsrRecipeId }) {
  const recipe = getIcLoraMsrRecipe(recipeId);
  return (
    <CatalogInstallPreflight
      kind="ic-lora"
      catalogId={recipe.catalogId}
      title={recipe.title}
      hold={false}
      renderForm={(controls) => <IcLoraMsrForm recipeId={recipeId} controls={controls} />}
    />
  );
}
