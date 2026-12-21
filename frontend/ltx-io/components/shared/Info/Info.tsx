import { clsx } from "clsx";
import {
  type ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import { Text } from "@ds/Text/Text";
import {
  TOOLTIP_DEFAULT_OPEN_DELAY_MS,
  Tooltip,
  type TooltipAlign,
  type TooltipSide,
} from "@ds/Tooltip/Tooltip";
import InfoLineIcon from "@ds/assets/Icons/Info/Line.svg?react";

import styles from "./Info.module.scss";

export const INFO_SIZES = ["xs", "sm", "md", "lg", "xl"] as const;
export type InfoSize = (typeof INFO_SIZES)[number];

// Mirror the shared Tooltip open delay so hovering the label feels the same as
// hovering any other tooltip in the app.
export const INFO_DEFAULT_OPEN_DELAY_MS = TOOLTIP_DEFAULT_OPEN_DELAY_MS;
const DEFAULT_OPEN_DELAY_MS = INFO_DEFAULT_OPEN_DELAY_MS;
const INTERACTIVE_CLOSE_DELAY_MS = 200;

export function Info({
  label,
  content,
  side,
  align,
  sideOffset,
  alignOffset,
  maxWidth,
  className,
  size = "sm",
  delay,
  interactive = false,
}: {
  label?: string;
  content: ReactNode;
  side?: TooltipSide;
  align?: TooltipAlign;
  sideOffset?: number;
  alignOffset?: number;
  maxWidth?: number | string;
  className?: string;
  size?: InfoSize;
  delay?: number;
  /** Keep the tooltip open while the pointer is over it, so long content can be scrolled. */
  interactive?: boolean;
}) {
  const [isOpen, setIsOpen] = useState(false);
  const openTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const closeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const cancelPendingOpen = useCallback(() => {
    if (openTimerRef.current !== null) {
      clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (closeTimerRef.current !== null) {
      clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const showTooltip = useCallback(() => {
    cancelPendingOpen();
    const wait = delay ?? DEFAULT_OPEN_DELAY_MS;
    if (wait <= 0) {
      setIsOpen(true);
      return;
    }
    openTimerRef.current = setTimeout(() => setIsOpen(true), wait);
  }, [cancelPendingOpen, delay]);

  const hideTooltip = useCallback(() => {
    cancelPendingOpen();
    if (!interactive) {
      setIsOpen(false);
      return;
    }
    // A short grace period lets the pointer cross the gap from the icon to the tooltip.
    closeTimerRef.current = setTimeout(() => setIsOpen(false), INTERACTIVE_CLOSE_DELAY_MS);
  }, [cancelPendingOpen, interactive]);

  const keepOpen = useCallback(() => {
    if (closeTimerRef.current !== null) {
      clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  useEffect(() => cancelPendingOpen, [cancelPendingOpen]);

  return (
    <span
      className={styles.container}
      onMouseEnter={showTooltip}
      onMouseLeave={hideTooltip}
      onFocus={showTooltip}
      onBlur={hideTooltip}
    >
      {label && (
        <Text variant="label" size={size} as="span">
          {label}
        </Text>
      )}
      <Tooltip
        content={
          interactive ? (
            <div onMouseEnter={keepOpen} onMouseLeave={hideTooltip}>
              {content}
            </div>
          ) : (
            content
          )
        }
        side={side}
        align={align}
        sideOffset={sideOffset}
        alignOffset={alignOffset}
        maxWidth={maxWidth}
        className={className}
        open={isOpen}
        onOpenChange={
          interactive ? (next) => (next ? setIsOpen(true) : hideTooltip()) : setIsOpen
        }
      >
        <span className={styles.iconWrapper}>
          <InfoLineIcon className={clsx(styles.icon, styles[size])} />
        </span>
      </Tooltip>
    </span>
  );
}
