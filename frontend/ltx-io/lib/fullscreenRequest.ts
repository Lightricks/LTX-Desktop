let pendingElement: Element | null = null;

/**
 * Asks for fullscreen and remembers the element until the browser answers. On Windows the
 * window grows to fullscreen before `document.fullscreenElement` is set, so code that keeps
 * the element on screen during that resize reads this one.
 */
export function requestElementFullscreen(element: Element): Promise<void> {
  pendingElement = element;
  return element.requestFullscreen().finally(() => {
    if (pendingElement === element) pendingElement = null;
  });
}

/** The element in fullscreen, or the one that asked for it and is waiting for the browser. */
export function fullscreenOrPendingElement(): Element | null {
  return document.fullscreenElement ?? pendingElement;
}
