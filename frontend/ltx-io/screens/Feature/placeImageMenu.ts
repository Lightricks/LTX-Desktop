export type ViewportBox = { left: number; top: number; width: number; height: number };

export type MenuPlacement = { left: number; top: number; maxHeight?: number };

const GAP = 4;
const MARGIN = 8;

/**
 * Where the `@` menu goes, relative to its container: below the caret, or above it when only
 * that side fits, and moved left so its right edge stays on screen. When neither side fits
 * (a phone with its keyboard up), the larger side gets it with a max height.
 * All boxes are in client coordinates; `viewport` is the visible part of the page.
 */
export function placeImageMenu({
  caret,
  container,
  menu,
  viewport,
}: {
  caret: { left: number; top: number; bottom: number };
  container: { left: number; top: number };
  menu: { width: number; height: number };
  viewport: ViewportBox;
}): MenuPlacement {
  const minLeft = viewport.left + MARGIN;
  const maxLeft = viewport.left + viewport.width - MARGIN - menu.width;
  const left = Math.max(minLeft, Math.min(caret.left, maxLeft));
  const below = viewport.top + viewport.height - MARGIN - (caret.bottom + GAP);
  const above = caret.top - GAP - (viewport.top + MARGIN);
  const place = (top: number, maxHeight?: number): MenuPlacement => ({
    left: left - container.left,
    top: top - container.top,
    ...(maxHeight === undefined ? {} : { maxHeight }),
  });
  if (menu.height <= below) return place(caret.bottom + GAP);
  if (menu.height <= above) return place(caret.top - GAP - menu.height);
  if (below >= above) return place(caret.bottom + GAP, Math.max(below, 0));
  return place(caret.top - GAP - above, above);
}

/**
 * Where the menu can show near `element`: the visible viewport, cut to the scrolling box the
 * element sits in, since that box clips what sticks out of it.
 */
export function menuArea(element: Element): ViewportBox {
  const area = visibleViewport();
  for (let node = element.parentElement; node !== null; node = node.parentElement) {
    if (/auto|scroll/.test(getComputedStyle(node).overflowY)) {
      return clipArea(area, node.getBoundingClientRect());
    }
  }
  return area;
}

/** The part of `area` inside `box`. */
export function clipArea(
  area: ViewportBox,
  box: { left: number; top: number; right: number; bottom: number },
): ViewportBox {
  const left = Math.max(area.left, box.left);
  const top = Math.max(area.top, box.top);
  const right = Math.min(area.left + area.width, box.right);
  const bottom = Math.min(area.top + area.height, box.bottom);
  return { left, top, width: Math.max(right - left, 0), height: Math.max(bottom - top, 0) };
}

/** The part of the page on screen: on a phone, the area the keyboard and zoom leave. */
function visibleViewport(): ViewportBox {
  const visual = window.visualViewport;
  if (visual) {
    return {
      left: visual.offsetLeft,
      top: visual.offsetTop,
      width: visual.width,
      height: visual.height,
    };
  }
  return { left: 0, top: 0, width: window.innerWidth, height: window.innerHeight };
}
