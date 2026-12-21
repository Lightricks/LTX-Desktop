import { type ReactNode, useEffect, useRef, useState } from "react";

import { EnhanceSplitButton } from "@/components/EnhanceSplitButton";
import type { EnhanceProvider } from "@/hooks/use-prompt-enhancer-provider";

import { enhanceFailureMessage } from "../../hooks/manualEnhanceOutcome";
import type { EnhanceProviderChoice } from "../../hooks/useEnhanceProviderChoice";
import { useExploreRuntime } from "../../runtime/ExploreRuntime";

import formStyles from "./FeatureFormView.module.scss";
import { sentImagesNotice } from "./textRewriteReply";

type RewriteResult<TData> =
  | { ok: true; data: TData }
  | { ok: false; error: { code: string; message: string } };

export type TextRewriteOptions<TData> = {
  /** The screen's provider choice, shared by its rewrite buttons so they all run the one shown. */
  choice: EnhanceProviderChoice;
  canStart: boolean;
  /** Another rewrite of the screen runs. The fields it writes are read-only until it ends. */
  locked?: boolean;
  /** The images the request uploads, by name. A cloud provider names them before it runs. */
  sentImages?: readonly string[];
  request: (provider: EnhanceProvider) => Promise<RewriteResult<TData>>;
  /**
   * Writes the reply onto the live form values; called from the latest render. Returns a note to
   * show while the field still holds `text`, or null.
   */
  onReply: (data: TData) => { note: string; text: string } | null;
  /** Told when the request starts and ends, so the screen locks the fields it writes. */
  onBusyChange?: (busy: boolean) => void;
  failureMessage: string;
};

/**
 * A request that rewrites form text with the Enhance provider. The screen keeps the fields it
 * writes read-only while it runs, so the reply is written as it comes. A reply that comes after
 * the action unmounted is dropped.
 */
export function useTextRewrite<TData>({
  choice,
  canStart,
  locked = false,
  sentImages = [],
  request,
  onReply,
  onBusyChange,
  failureMessage,
}: TextRewriteOptions<TData>) {
  const { onGeminiKeyRequired } = useExploreRuntime();
  const [isBusy, setIsBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [noteFor, setNoteFor] = useState<{ note: string; text: string } | null>(null);
  const liveRef = useRef({ onReply, onBusyChange });
  liveRef.current = { onReply, onBusyChange };
  const mounted = useRef(true);
  const busyRef = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      // A box removed while its refresh runs must not leave the screen locked.
      if (busyRef.current) liveRef.current.onBusyChange?.(false);
    };
  }, []);
  const providerReady =
    choice.enhanceProvider === "api" ? choice.hasGeminiApiKey : choice.hasLocalTextEncoder;
  const keyMissing = choice.enhanceProvider === "api" && !choice.hasGeminiApiKey;
  const canRun =
    canStart &&
    !isBusy &&
    !locked &&
    (providerReady || (keyMissing && onGeminiKeyRequired !== undefined));

  const setBusy = (busy: boolean) => {
    busyRef.current = busy;
    setIsBusy(busy);
    liveRef.current.onBusyChange?.(busy);
  };

  const run = async () => {
    if (!canRun) return;
    setBusy(true);
    setError(null);
    setNoteFor(null);
    try {
      const result = await request(choice.enhanceProvider);
      if (!mounted.current) return;
      if (!result.ok) {
        setError(enhanceFailureMessage(result.error, onGeminiKeyRequired));
        return;
      }
      setNoteFor(liveRef.current.onReply(result.data));
    } catch (caught) {
      if (mounted.current) setError(caught instanceof Error ? caught.message : failureMessage);
    } finally {
      if (mounted.current) setBusy(false);
    }
  };

  return {
    run,
    canRun,
    isBusy,
    error,
    noteFor,
    uploadNotice: sentImagesNotice(choice.enhanceProvider, sentImages),
  };
}

/** An action below a form textarea that rewrites its text with the Enhance provider. */
export function TextRewriteButton<TData>({
  label,
  text,
  hint,
  ...options
}: TextRewriteOptions<TData> & {
  label: (provider: EnhanceProvider, isBusy: boolean) => string;
  /** The field's text: a note shows only while the field still holds what was written. */
  text: string;
  /** A standing hint next to the action, such as why it cannot start yet. */
  hint?: string | null;
}): ReactNode {
  const { choice } = options;
  const rewrite = useTextRewrite(options);
  const note = rewrite.noteFor && rewrite.noteFor.text === text ? rewrite.noteFor.note : null;
  // The upload notice shows with the hint, so the user reads what leaves before pressing.
  const status =
    note ??
    ([rewrite.isBusy ? null : hint, rewrite.uploadNotice].filter(Boolean).join(" ") || null);

  return (
    <div className={formStyles.promptEnhanceRow}>
      <EnhanceSplitButton
        label={label(choice.enhanceProvider, rewrite.isBusy)}
        title={rewrite.uploadNotice ?? undefined}
        onEnhance={() => void rewrite.run()}
        disabled={!rewrite.canRun}
        isLoading={rewrite.isBusy}
        showProviderMenu={choice.canToggleEnhanceProvider}
        provider={choice.enhanceProvider}
        onProviderChange={
          choice.canToggleEnhanceProvider ? choice.setEnhanceProvider : undefined
        }
      />
      {rewrite.error ? (
        <span className={formStyles.fieldError} role="alert">
          {rewrite.error}
        </span>
      ) : status ? (
        <span className={formStyles.fieldNotice} role="status">
          {status}
        </span>
      ) : null}
    </div>
  );
}
