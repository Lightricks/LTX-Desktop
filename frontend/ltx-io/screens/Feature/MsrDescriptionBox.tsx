import { Button } from "@ds/Button/Button";
import type { ReactNode } from "react";

import formStyles from "./FeatureFormView.module.scss";
import styles from "./MsrDescriptionBox.module.scss";
import {
  type MsrRole,
  type MsrSlot,
  setDescription,
  setVoiceDescription,
  slotDescription,
  voiceDescription,
} from "./msrDescriptions";

const ROLE_LABELS: readonly [MsrRole, string][] = [
  ["character", "Character"],
  ["object", "Object"],
];

/** A subject's Character or Object toggle. The run writes the role word into its line. */
function MsrRoleToggle({
  slot,
  role,
  disabled,
  setRole,
}: {
  slot: number;
  role: MsrRole;
  disabled: boolean;
  setRole: (role: MsrRole) => void;
}): ReactNode {
  return (
    <div role="group" aria-label={`Image ${slot} role`} className={styles.roleGroup}>
      {ROLE_LABELS.map(([value, label]) => (
        <Button
          key={value}
          appearance="neutral"
          hierarchy={role === value ? "primary" : "secondary"}
          size="xs"
          label={label}
          aria-pressed={role === value}
          disabled={disabled}
          onClick={() => setRole(value)}
        />
      ))}
    </div>
  );
}

/**
 * One image's line of the Multiple Subject Reference descriptions, shown under that image, with
 * the subject's role and a ↻ that describes the image again. The form keeps all lines in one
 * Descriptions text.
 */
export function MsrDescriptionBox({
  slot,
  descriptions,
  sceneNumber,
  state,
  setDescriptions,
  role,
  refresh,
}: {
  slot: MsrSlot;
  descriptions: string;
  sceneNumber: number;
  /** A box with no image is not sent; while a rewrite runs, every box is read-only. */
  state: "disabled" | "readOnly" | "editable";
  setDescriptions: (text: string) => void;
  /** A subject's role and its setter. The scene has none. */
  role?: { value: MsrRole; set: (role: MsrRole) => void };
  /** The ↻ that describes this image again. */
  refresh?: ReactNode;
}): ReactNode {
  const value = slotDescription(descriptions, slot);
  const hasImage = state !== "disabled";
  return (
    <>
      {/* Shown with no image too, disabled, so the boxes in a row line up. */}
      {role !== undefined || refresh ? (
        <div className={styles.toolbar}>
          {role !== undefined && slot !== "scene" ? (
            <MsrRoleToggle
              slot={slot}
              role={role.value}
              disabled={state !== "editable"}
              setRole={role.set}
            />
          ) : null}
          {refresh}
        </div>
      ) : null}
      <textarea
        className={`${formStyles.textarea} ${state === "readOnly" ? styles.locked : ""}`}
        aria-label={slot === "scene" ? "Scene description" : `Image ${slot} description`}
        value={value}
        // Its text stays for when the image comes back.
        disabled={!hasImage}
        readOnly={state === "readOnly"}
        title={hasImage ? undefined : "Add an image first"}
        placeholder={
          !hasImage
            ? "Add an image first"
            : slot === "scene"
              ? "The place and the light"
              : "What tells it apart: kind, build, colors, clothing"
        }
        onChange={(event) =>
          setDescriptions(
            setDescription(descriptions, slot, event.currentTarget.value, sceneNumber),
          )
        }
      />
    </>
  );
}

/** Subject N's voice line, shown in its voice panel. Empty sends the plain word "Voice". */
export function MsrVoiceDescriptionBox({
  number,
  descriptions,
  sceneNumber,
  readOnly,
  setDescriptions,
}: {
  number: number;
  descriptions: string;
  sceneNumber: number;
  readOnly: boolean;
  setDescriptions: (text: string) => void;
}): ReactNode {
  return (
    <textarea
      className={`${formStyles.textarea} ${formStyles.negativePromptTextarea} ${readOnly ? styles.locked : ""}`}
      aria-label={`Voice ${number} description`}
      value={voiceDescription(descriptions, number)}
      readOnly={readOnly}
      placeholder="Describe the voice, such as: deep male voice, calm"
      onChange={(event) =>
        setDescriptions(
          setVoiceDescription(
            descriptions,
            number,
            event.currentTarget.value,
            sceneNumber,
          ),
        )
      }
    />
  );
}

/** The art style the run adds to every image line. Fill sets it only while it is empty. */
export function MsrStyleField({
  value,
  readOnly,
  setValue,
}: {
  value: string;
  readOnly: boolean;
  setValue: (value: string) => void;
}): ReactNode {
  return (
    <input
      type="text"
      className={`${formStyles.textarea} ${styles.styleInput} ${readOnly ? styles.locked : ""}`}
      aria-label="Style"
      value={value}
      readOnly={readOnly}
      placeholder="Style, such as: stop-motion clay animation style"
      onChange={(event) => setValue(event.currentTarget.value.replace(/\n+/g, " "))}
    />
  );
}
