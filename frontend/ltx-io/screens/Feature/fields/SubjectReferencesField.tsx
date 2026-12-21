import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import { Tooltip } from "@ds/Tooltip/Tooltip";
import { type ReactNode, useEffect, useRef, useState } from "react";

import type { ExploreAsset } from "@/lib/explore-contract";

import formStyles from "../FeatureFormView.module.scss";
import type { SubjectReference, ValidationIssue } from "../types";

import { AudioAssetField } from "./AudioAssetField";
import { ImageAssetField } from "./ImageAssetField";
import styles from "./SubjectReferencesField.module.scss";
import {
  MSR_AUDIO_REFERENCE_MIN_SECONDS,
  MSR_AUDIO_REFERENCE_SECONDS,
  MSR_MAX_AUDIO_REFERENCES,
  MSR_MAX_SUBJECTS,
  audioReferenceCount,
  setSubjectAudioByKey,
  setSubjectImage,
  subjectKey,
  visibleSubjectCount,
} from "./subjectReferences";

/** Beside a subject's label: a way to make the image instead of uploading it. */
export type SubjectImageAction = (input: {
  fieldId: string;
  label: string;
  setAsset: (asset: ExploreAsset) => void;
  size: "sm" | "md";
  overlay: boolean;
}) => ReactNode;

function SubjectTile({
  index,
  subject,
  voiceLimitReached,
  imageAction,
  accessory,
  voiceAccessory,
  onImageChange,
  onAudioChange,
}: {
  imageAction?: SubjectImageAction;
  accessory?: ReactNode;
  voiceAccessory?: ReactNode;
  index: number;
  subject: SubjectReference;
  voiceLimitReached: boolean;
  onImageChange: (value: SubjectReference["image"]) => void;
  onAudioChange: (value: SubjectReference["audio"]) => void;
}) {
  const [voiceOpen, setVoiceOpen] = useState(false);
  const label = `Subject ${index + 1}`;
  const showVoice = subject.image != null;
  const voicePanelVisible = subject.audio != null || voiceOpen;
  // A clip import is slow. Its reply reads these, not the render that started it: a tile that
  // was removed, or a panel that was cancelled, takes no clip, and a moved tile writes its new slot.
  const live = useRef({ mounted: false, voicePanelVisible, onAudioChange });
  live.current = { ...live.current, voicePanelVisible, onAudioChange };
  useEffect(() => {
    live.current.mounted = true;
    return () => {
      live.current.mounted = false;
    };
  }, []);
  return (
    <div className={styles.tile}>
      <ImageAssetField
        field={{ id: `subject-${index + 1}`, label }}
        compact
        removeTooltip="Remove: the later subjects move up. To swap the image and keep its Image number in the script, use Replace."
        action={
          imageAction
            ? ({ setAsset, size, overlay }) =>
                imageAction({ fieldId: `subject-${index + 1}`, label, setAsset, size, overlay })
            : undefined
        }
        value={subject.image}
        onChange={(next) => {
          if (next == null) setVoiceOpen(false);
          onImageChange(next);
        }}
      />
      {accessory}
      {showVoice ? (
        voicePanelVisible ? (
          <div className={styles.voicePanel}>
            <AudioAssetField
              field={{ id: `subject-${index + 1}-voice`, label: `${label} voice` }}
              value={subject.audio}
              trimCapSeconds={MSR_AUDIO_REFERENCE_SECONDS}
              trimMinSeconds={MSR_AUDIO_REFERENCE_MIN_SECONDS}
              onChange={(next) => {
                const { mounted, voicePanelVisible: panelOpen } = live.current;
                if (next != null && (!mounted || !panelOpen)) return;
                if (next == null) setVoiceOpen(false);
                live.current.onAudioChange(next);
              }}
            />
            {subject.audio != null ? voiceAccessory : null}
            {subject.audio == null ? (
              <Button
                appearance="neutral"
                hierarchy="plain"
                size="sm"
                label="Cancel"
                onClick={() => setVoiceOpen(false)}
              />
            ) : null}
          </div>
        ) : voiceLimitReached ? (
          // A disabled button gets no pointer events, so the tooltip hangs on the wrapper.
          <Tooltip content={`Up to ${MSR_MAX_AUDIO_REFERENCES} voice clips`}>
            <span className={styles.disabledVoiceButton}>
              <Button
                appearance="neutral"
                hierarchy="secondary"
                size="md"
                label="Add voice"
                disabled
              />
            </span>
          </Tooltip>
        ) : (
          <Button
            appearance="neutral"
            hierarchy="secondary"
            size="md"
            label="Add voice"
            onClick={() => setVoiceOpen(true)}
          />
        )
      ) : null}
    </div>
  );
}

/**
 * The subject images of a multi-subject form. Any two subjects take a voice clip through
 * an Add voice button that shows after the image is set.
 */
export function SubjectReferencesField({
  field,
  value,
  issue,
  imageAction,
  tileAccessory,
  onChange,
}: {
  imageAction?: SubjectImageAction;
  /** Below each subject's image, such as its description, or inside its voice panel. */
  tileAccessory?: (index: number, placement: "image" | "voice") => ReactNode;
  field: { id: string; label: string; hint?: string; notice?: string };
  value: SubjectReference[];
  issue?: ValidationIssue;
  onChange: (value: SubjectReference[]) => void;
}) {
  const voiceCount = audioReferenceCount(value);
  // An audio import ends after later renders: it resolves its subject in the current list.
  const latest = useRef({ value, onChange });
  latest.current = { value, onChange };
  return (
    <div className={formStyles.field}>
      <div className={styles.labelGroup}>
        <Text as="span" variant="body" size="md" className={formStyles.fieldLabel}>
          {field.label}
        </Text>
        <Text as="span" variant="body" size="sm" className={styles.hint}>
          {field.hint ? `${field.hint} ` : ""}
          Subjects: {value.filter((subject) => subject.image != null).length} of{" "}
          {MSR_MAX_SUBJECTS}. Voice clips: {voiceCount} of {MSR_MAX_AUDIO_REFERENCES}.
        </Text>
        {field.notice ? (
          <Text as="span" variant="body" size="sm" className={formStyles.fieldNotice}>
            {field.notice}
          </Text>
        ) : null}
      </div>
      <div className={styles.grid}>
        {value.slice(0, visibleSubjectCount(value)).map((subject, index) => (
          <SubjectTile
            // Keyed by image, so a removal that moves the subjects up moves their open voice panels too.
            key={subjectKey(value, index)}
            index={index}
            subject={subject}
            voiceLimitReached={
              subject.audio == null && voiceCount >= MSR_MAX_AUDIO_REFERENCES
            }
            imageAction={imageAction}
            accessory={tileAccessory?.(index, "image")}
            voiceAccessory={tileAccessory?.(index, "voice")}
            onImageChange={(next) => onChange(setSubjectImage(value, index, next))}
            onAudioChange={(next) => {
              const updated = setSubjectAudioByKey(
                latest.current.value,
                subjectKey(value, index),
                next,
              );
              if (updated !== null) latest.current.onChange(updated);
            }}
          />
        ))}
      </div>
      {issue ? <span className={formStyles.fieldError}>{issue.message}</span> : null}
    </div>
  );
}
