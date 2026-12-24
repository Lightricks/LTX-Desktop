import { useEffect, useRef, useState } from "react";

import PauseIcon from "@ds/assets/Icons/Pause.svg?react";
import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";

import type { GenerationQueueApi } from "../../hooks/generationQueryKeys.ts";
import { useGenerationQueue } from "../../hooks/useGenerationQueue.ts";
import {
  usePauseGenerationQueue,
  type PauseGenerationQueueApi,
} from "../../hooks/usePauseGenerationQueue.ts";
import type { ExploreGenerationPollingPolicy } from "../../runtime/generationPollingPolicy.ts";
import { queuePausedBannerText } from "./generationQueuePanelModel.ts";
import styles from "./QueuePausedBanner.module.scss";

const RESUME_ERROR_VISIBLE_MS = 10_000;

/**
 * App-wide reminder that the queue is paused. It takes its own row in the layout, so it never
 * covers or blocks the page. It also announces pause and resume for the whole app.
 */
export function QueuePausedBanner({
  api,
  generationPolling,
}: {
  api: GenerationQueueApi & PauseGenerationQueueApi;
  generationPolling: ExploreGenerationPollingPolicy;
}) {
  const { data } = useGenerationQueue({ api, generationPolling, isLive: false });
  const { mutate, reset, isPending, isError } = usePauseGenerationQueue({ api });
  const statusRef = useRef<HTMLSpanElement>(null);
  const resumedHereRef = useRef(false);
  const [wasPaused, setWasPaused] = useState(false);
  const text = queuePausedBannerText(data);
  const isPaused = text != null;

  useEffect(() => {
    if (isPaused) {
      setWasPaused(true);
      return;
    }
    // The queue can resume from another place. An old error must not show on the next pause.
    reset();
    // The focused button went away with the strip. Keep the focus here, unless the user moved it.
    // A poll can report the resume before the request returns, so this does not wait for it.
    if (resumedHereRef.current && document.activeElement === document.body) {
      statusRef.current?.focus({ preventScroll: true });
    }
    resumedHereRef.current = false;
  }, [isPaused, reset]);

  useEffect(() => {
    if (!isError) return;
    // Another device can resume and pause between two polls, which this strip does not see.
    const timer = setTimeout(reset, RESUME_ERROR_VISIBLE_MS);
    return () => clearTimeout(timer);
  }, [isError, reset]);

  const resume = () => {
    if (isPending) return;
    resumedHereRef.current = true;
    mutate(false, {
      onError: () => {
        resumedHereRef.current = false;
      },
    });
  };

  return (
    <>
      {/* Always mounted: screen readers often skip a live region that appears with its text. */}
      <span ref={statusRef} role="status" tabIndex={-1} className={styles.srOnly}>
        {isPaused ? "Queue paused" : wasPaused ? "Queue resumed" : ""}
      </span>
      {isPaused ? (
        <div
          className={styles.banner}
          role="region"
          aria-label="Queue paused"
          data-queue-paused-banner=""
        >
          <PauseIcon className={styles.icon} aria-hidden />
          <span className={styles.message} role={isError ? "alert" : undefined}>
            <Text as="span" variant="body" size="md">
              {isError ? "Couldn’t resume the queue. Try again." : text}
            </Text>
          </span>
          <Button
            label="Resume"
            appearance="neutral"
            hierarchy="secondary"
            size="md"
            aria-label="Resume queue"
            // Not `disabled`: that drops the keyboard focus during the request.
            aria-disabled={isPending}
            onClick={resume}
          />
        </div>
      ) : null}
    </>
  );
}
