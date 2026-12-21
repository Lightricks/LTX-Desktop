import type { ReactNode } from "react";

import { Button } from "@ds/Button/Button";
import RefreshIcon from "@ds/assets/Icons/Reset.svg?react";

import { fillDescriptionsLabel, refreshDescriptionLabel } from "@/lib/enhance-ui-copy";

import type { EnhanceProvider } from "@/hooks/use-prompt-enhancer-provider";

import type { EnhanceProviderChoice } from "../../hooks/useEnhanceProviderChoice";
import { useExploreRuntime } from "../../runtime/ExploreRuntime";

import formStyles from "./FeatureFormView.module.scss";
import { TextRewriteButton, useTextRewrite } from "./TextRewriteButton";
import { validateSubjectReferences } from "./fields/subjectReferences";
import {
  type DescribeReply,
  type DescribeRequest,
  type DescribeState,
  type DescribedFields,
  applyDescribeReply,
  fillReferencesRequest,
  refreshReferencesRequest,
} from "./msrDescribeInput";
import type { MsrSlot } from "./msrDescriptions";

type DescribeProps = {
  choice: EnhanceProviderChoice;
  state: DescribeState;
  /** Writes the descriptions, roles and style onto the live form values. */
  patch: (patch: DescribedFields) => void;
  /** Another rewrite runs: the boxes are read-only and this action waits. */
  locked: boolean;
  onBusyChange: (busy: boolean) => void;
};

function useDescribe(
  { choice, state, patch, locked, onBusyChange }: DescribeProps,
  describe: DescribeRequest | null,
  canStart: boolean,
  failureMessage: string,
) {
  const { api } = useExploreRuntime();
  return {
    choice,
    canStart: describe !== null && canStart,
    locked,
    sentImages: describe?.sentImages ?? [],
    request: (provider: EnhanceProvider) =>
      api.describeMsrReferences({ ...describe!.input, provider }),
    onReply: (data: DescribeReply) => {
      if (describe !== null) patch(applyDescribeReply(state, describe.targets, data));
      return null;
    },
    onBusyChange,
    failureMessage,
  };
}

/**
 * "Fill descriptions" for the Multiple Subject Reference form. It describes each image whose box
 * is empty, in one call. The provider is the Enhance provider: a Gemini call uploads the images,
 * so it names them before it runs.
 */
export function FillDescriptionsButton(props: DescribeProps): ReactNode {
  const { subjects, scene, descriptions } = props.state;
  const describe = fillReferencesRequest(subjects, scene, descriptions);
  // With a gap, a later subject would be described as an earlier image number.
  const hasGap = validateSubjectReferences(subjects, "subjects").some((issue) =>
    issue.id.endsWith("-gap"),
  );
  const hasImage = subjects.some((subject) => subject.image != null) || scene != null;
  const nothingEmpty = hasImage && describe.targets.length === 0;
  const options = useDescribe(
    props,
    describe,
    describe.targets.length > 0 && !hasGap,
    "Could not fill the descriptions.",
  );
  return (
    <TextRewriteButton
      {...options}
      label={fillDescriptionsLabel}
      text={descriptions}
      hint={
        hasGap
          ? "Fill the empty subject first."
          : nothingEmpty
            ? "Every image has a description. Use ↻ to describe one again."
            : null
      }
    />
  );
}

/** A description box's ↻: describes its one image again and overwrites the box. */
export function RefreshDescriptionButton({
  slot,
  ...props
}: DescribeProps & { slot: MsrSlot }): ReactNode {
  const { subjects, scene } = props.state;
  const describe = refreshReferencesRequest(slot, subjects, scene);
  const rewrite = useTextRewrite(
    useDescribe(props, describe, true, "Could not describe the image."),
  );
  const title = [refreshDescriptionLabel(props.choice.enhanceProvider), rewrite.uploadNotice]
    .filter(Boolean)
    .join(". ");
  return (
    <>
      <Button
        appearance="neutral"
        hierarchy="plain"
        size="xs"
        isIconOnly
        leftIcon={<RefreshIcon />}
        aria-label={slot === "scene" ? "Describe the scene again" : `Describe Image ${slot} again`}
        title={title}
        isLoading={rewrite.isBusy}
        disabled={!rewrite.canRun}
        onClick={() => void rewrite.run()}
      />
      {rewrite.error ? (
        <span className={formStyles.fieldError} role="alert">
          {rewrite.error}
        </span>
      ) : null}
    </>
  );
}
