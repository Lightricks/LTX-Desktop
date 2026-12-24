import { clsx } from "clsx";
import { type ReactNode, type RefObject, useEffect, useLayoutEffect, useState } from "react";
import { type Editor, Node, Range, Text } from "slate";
import { ReactEditor } from "slate-react";

import styles from "./MsrImageMenu.module.scss";
import { MsrImageThumb } from "./MsrImageThumb";
import { imageLabel, matchImageQuery } from "./msrScriptTokens";
import { type MenuPlacement, menuArea, placeImageMenu } from "./placeImageMenu";
import type { AssetRef } from "./types";

/** The `@` the user is typing: the text it replaces and the images that match it. */
export type ImageMenu = { range: Range; numbers: number[] };

export function readImageMenu(editor: Editor, imageCount: number): ImageMenu | null {
  const { selection } = editor;
  if (selection === null || !Range.isCollapsed(selection)) return null;
  const { path, offset } = selection.anchor;
  const node = Node.get(editor, path);
  if (!Text.isText(node)) return null;
  const query = matchImageQuery(node.text.slice(0, offset), imageCount);
  if (query === null || query.numbers.length === 0) return null;
  return {
    range: { anchor: { path, offset: query.start }, focus: selection.anchor },
    numbers: query.numbers,
  };
}

/** One `@` keeps its key while the user types after it, so Escape closes it until the next. */
export function menuKey(menu: ImageMenu): string {
  return `${menu.range.anchor.path.join(".")}:${menu.range.anchor.offset}`;
}

export function menuOptionId(menuId: string, number: number): string {
  return `${menuId}-${number}`;
}

const UNPLACED = { top: 0, left: 0, visibility: "hidden" } as const;

function useMenuPlacement(
  editor: Editor,
  menu: ImageMenu,
  boxRef: RefObject<HTMLDivElement>,
  menuRef: RefObject<HTMLDivElement>,
): MenuPlacement | null {
  const [placement, setPlacement] = useState<MenuPlacement | null>(null);
  const [viewportChanges, setViewportChanges] = useState(0);

  // A phone keyboard that opens or closes, a zoom or a rotation moves the visible area.
  useEffect(() => {
    const changed = () => setViewportChanges((count) => count + 1);
    const visual = window.visualViewport;
    window.addEventListener("resize", changed);
    visual?.addEventListener("resize", changed);
    visual?.addEventListener("scroll", changed);
    return () => {
      window.removeEventListener("resize", changed);
      visual?.removeEventListener("resize", changed);
      visual?.removeEventListener("scroll", changed);
    };
  }, []);

  // The menu renders hidden first, so its size is known before it is placed and painted.
  useLayoutEffect(() => {
    const box = boxRef.current;
    const menuElement = menuRef.current;
    if (box === null || menuElement === null) return;
    try {
      setPlacement(
        placeImageMenu({
          caret: ReactEditor.toDOMRange(editor, menu.range).getBoundingClientRect(),
          container: box.getBoundingClientRect(),
          menu: { width: menuElement.offsetWidth, height: menuElement.scrollHeight },
          viewport: menuArea(box),
        }),
      );
    } catch {
      // The range is not in the DOM yet; the next change places the menu.
      setPlacement(null);
    }
  }, [editor, menu, boxRef, menuRef, viewportChanges]);

  return placement;
}

/** The images that match the typed `@`, placed at the caret and kept on screen. */
export function MsrImageMenu({
  id,
  editor,
  menu,
  activeNumber,
  images,
  boxRef,
  menuRef,
  onPick,
  onActivate,
  onClose,
}: {
  id: string;
  editor: Editor;
  menu: ImageMenu;
  activeNumber: number | undefined;
  images: readonly AssetRef[];
  /** The positioned box the menu is placed in. */
  boxRef: RefObject<HTMLDivElement>;
  menuRef: RefObject<HTMLDivElement>;
  onPick: (number: number) => void;
  onActivate: (index: number) => void;
  onClose: () => void;
}): ReactNode {
  const placement = useMenuPlacement(editor, menu, boxRef, menuRef);
  return (
    <div
      ref={menuRef}
      id={id}
      role="listbox"
      aria-label="Images"
      className={styles.menu}
      style={placement ?? UNPLACED}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) onClose();
      }}
    >
      {menu.numbers.map((number, index) => {
        const image = images[number - 1];
        return (
          <div
            key={number}
            id={menuOptionId(id, number)}
            role="option"
            tabIndex={-1}
            aria-selected={number === activeNumber}
            className={clsx(styles.option, number === activeNumber && styles.optionActive)}
            // With a mouse the editor keeps its focus; a tap that moves it still clicks.
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => onPick(number)}
            onMouseEnter={() => onActivate(index)}
          >
            {image ? <MsrImageThumb image={image} className={styles.thumb} /> : null}
            {imageLabel(number)}
          </div>
        );
      })}
    </div>
  );
}
