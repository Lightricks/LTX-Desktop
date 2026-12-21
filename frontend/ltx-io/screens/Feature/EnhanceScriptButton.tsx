import type { ReactNode } from "react";

import { enhanceActionLabel } from "@/lib/enhance-ui-copy";
import type { OfferingId } from "@/lib/video-generation-model-specs";

import type { EnhanceProviderChoice } from "../../hooks/useEnhanceProviderChoice";
import { usePromptEnhancerStatus } from "../../hooks/usePromptEnhancerStatus";
import { useExploreRuntime } from "../../runtime/ExploreRuntime";

import { TextRewriteButton } from "./TextRewriteButton";
import { enhanceScriptLimitIssue } from "./definitions/icLoraMsr";
import { type MsrRole, splitDescriptions } from "./msrDescriptions";

/**
 * "Enhance" for the script of the Multiple Subject Reference form. The rewrite keeps the image
 * and audio labels, the spoken lines and the `|` shot marks, and the backend refuses a reply that
 * does not. The text goes to the chosen provider, as with Enhance on the other forms.
 */
export function EnhanceScriptButton({
  choice,
  descriptions,
  roles,
  model,
  script,
  seconds,
  setScript,
  locked,
  onBusyChange,
}: {
  choice: EnhanceProviderChoice;
  /** The descriptions of the references the run uses, as Generate sends them. */
  descriptions: string;
  /** Each subject's role, so the rewrite does not place a thing like a character. */
  roles: readonly MsrRole[];
  /** The form's model: whether shots work depends on its text encoder, not the active model's. */
  model: OfferingId;
  script: string;
  /** The clip length, so the rewrite can give each shot a length that adds up to it. */
  seconds: number | null;
  setScript: (text: string) => void;
  /** Another rewrite runs. */
  locked: boolean;
  onBusyChange: (busy: boolean) => void;
}): ReactNode {
  const { api } = useExploreRuntime();
  const hasScript = script.trim().length > 0;
  // With no "Image N:" lines the rewrite has nothing to number the characters by, and invents numbers.
  const lines = splitDescriptions(descriptions);
  const hasDescriptions = lines.subjects.size > 0 || lines.scene !== null;
  // The request the endpoint would refuse with a 422: say which field is over instead.
  const limitIssue = hasScript ? enhanceScriptLimitIssue(descriptions, script) : null;
  const shotsRunAsOne =
    usePromptEnhancerStatus(model)?.localTextEncoding === false && script.includes("|");
  return (
    <TextRewriteButton
      choice={choice}
      label={enhanceActionLabel}
      text={script}
      canStart={hasScript && hasDescriptions && limitIssue === null}
      locked={locked}
      onBusyChange={onBusyChange}
      hint={
        limitIssue ??
        (hasScript && !hasDescriptions
          ? "Fill descriptions first."
          : shotsRunAsOne
            ? "Shots need the local text encoder. Without it, this script runs as one shot."
            : null)
      }
      request={(provider) =>
        api.enhanceMsrScript({
          descriptions,
          roles: [...roles],
          script,
          provider,
          ...(seconds ? { seconds } : {}),
        })
      }
      onReply={(data) => {
        setScript(data.script);
        return data.note ? { note: data.note, text: data.script } : null;
      }}
      failureMessage="Enhance failed."
    />
  );
}
