import { useEffect, useRef, useState } from "react";

import { Badge } from "@ds/Badge/Badge";
import { Button } from "@ds/Button/Button";
import { Flex } from "@ds/layout/Flex/Flex";
import { Text } from "@ds/Text/Text";
import { Tooltip as BaseTooltip } from "@base-ui/react/tooltip";
import { Check, Copy } from "lucide-react";

import { copyTextToClipboard } from "@/lib/copy-to-clipboard";
import { formatRelativeTime } from "../../../lib/formatRelativeTime";
import {
  type Generation,
} from "../../../lib/resultsFeedModel";
import { generationDescriptions, generationPresentation } from "../../../lib/generationPresentation.ts";
import { useGenerationNegativePrompt } from "../../../hooks/useGenerationNegativePrompt.ts";
import styles from "./ResultMetaBar.module.scss";

const COPIED_FEEDBACK_MS = 2000;

function CopyPromptButton({ prompt }: { prompt: string }) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | undefined>(undefined);
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      window.clearTimeout(timerRef.current);
    };
  }, []);

  const label = copied ? "Prompt copied" : "Copy prompt";
  return (
    <Button
      appearance="overlay"
      hierarchy="secondary"
      size="md"
      isIconOnly
      className={styles.copyButton}
      leftIcon={copied ? <Check /> : <Copy />}
      aria-label={label}
      title={label}
      onClick={() => {
        void copyTextToClipboard(prompt).then((ok) => {
          if (!ok || !mountedRef.current) return;
          setCopied(true);
          window.clearTimeout(timerRef.current);
          timerRef.current = window.setTimeout(
            () => setCopied(false),
            COPIED_FEEDBACK_MS,
          );
        });
      }}
    />
  );
}

/** Native-delay hover: the same wait as the browser's own title tooltip. */
const PROMPT_TOOLTIP_DELAY_MS = 500;

/**
 * The prompt on one line, cut with an ellipsis; hover shows all of it. Not the native title:
 * Chromium cuts a long one short, and a prompt with its descriptions is long. Styled like the
 * native one, it scrolls, and it stays open while the pointer is on it.
 */
function PromptText({ prompt }: { prompt: string }) {
  return (
    <BaseTooltip.Root>
      <BaseTooltip.Trigger
        delay={PROMPT_TOOLTIP_DELAY_MS}
        render={
          <Text as="span" variant="body" size="md" shouldTruncate className={styles.prompt}>
            {prompt}
          </Text>
        }
      />
      <BaseTooltip.Portal>
        <BaseTooltip.Positioner side="bottom" align="start" sideOffset={4} collisionPadding={8} className={styles.promptTooltipPositioner}>
          <BaseTooltip.Popup className={styles.promptTooltip}>{prompt}</BaseTooltip.Popup>
        </BaseTooltip.Positioner>
      </BaseTooltip.Portal>
    </BaseTooltip.Root>
  );
}

export function ResultMetaBar({ generation }: { generation: Generation }) {
  const { prompt: script, badges } = generationPresentation(generation);
  // The model reads the descriptions first, then the script: one prompt, in that order.
  const descriptions = generationDescriptions(generation);
  const prompt = descriptions && script ? `${descriptions}\n\n${script}` : script;
  const timeAgo = formatRelativeTime(generation.created_at);
  const negativePromptLine = useGenerationNegativePrompt(generation);

  if (!prompt && badges.length === 0 && !timeAgo) {
    return null;
  }

  const bar = (
    <Flex
      direction="row"
      align="center"
      justify="between"
      className={styles.container}
    >
      <Flex direction="row" gap="md" align="center" className={styles.left}>
        <Flex direction="row" gap="md" align="center" className={styles.promptGroup}>
          {prompt ? <PromptText prompt={prompt} /> : null}
          {prompt ? <CopyPromptButton prompt={prompt} /> : null}
          {badges.length > 0 ? (
            <Flex gap="xs" align="center" className={styles.badges}>
              {badges.map((badge) => (
                <Badge
                  key={badge}
                  appearance="overlay"
                  className={styles.badge}
                  textVariant="body"
                  size="md"
                  text={badge}
                />
              ))}
            </Flex>
          ) : null}
        </Flex>
      </Flex>
      <Flex direction="row" gap="md" align="center" className={styles.trailing}>
        <Text
          as="span"
          size="md"
          variant="body"
          className={styles.timeAgo}
          shouldTruncate
        >
          {timeAgo}
        </Text>
      </Flex>
    </Flex>
  );

  if (negativePromptLine == null) return bar;
  return (
    <Flex direction="column" className={styles.withNegative}>
      {bar}
      <Text as="span" variant="body" size="md" className={styles.negativePrompt}>
        {negativePromptLine}
      </Text>
    </Flex>
  );
}
