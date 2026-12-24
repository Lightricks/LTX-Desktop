import { clsx } from "clsx";
import {
  type KeyboardEvent,
  type ReactNode,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useRef,
  useState,
} from "react";
import { type Descendant, Editor, type Range, createEditor } from "slate";
import { withHistory } from "slate-history";
import {
  Editable,
  ReactEditor,
  type RenderElementProps,
  type RenderPlaceholderProps,
  Slate,
  useFocused,
  useSelected,
  withReact,
} from "slate-react";

import { MsrImageChips } from "./MsrImageChips";
import {
  type ImageMenu,
  MsrImageMenu,
  menuKey,
  menuOptionId,
  readImageMenu,
} from "./MsrImageMenu";
import { MsrImageThumb } from "./MsrImageThumb";
import styles from "./MsrScriptEditor.module.scss";
import { type ImageTokenElement, docToScript, imageLabel, scriptToDoc, stillDismissed } from "./msrScriptTokens";
import type { AssetRef } from "./types";
import { insertImageToken, withImageTokens } from "./withImageTokens";

export type MsrScriptEditorProps = {
  value: string;
  onChange: (text: string) => void;
  /** The subject images in order, then the scene: token N shows image N. */
  images: readonly AssetRef[];
  readOnly: boolean;
  placeholder?: string;
  ariaLabel: string;
  className: string;
};

const ImagesContext = createContext<readonly AssetRef[]>([]);

function withCopyAsScript(editor: Editor): Editor {
  const { setFragmentData } = editor;
  editor.setFragmentData = (data, originEvent) => {
    setFragmentData(data, originEvent);
    data.setData("text/plain", docToScript(editor.getFragment()));
  };
  return editor;
}

function ImageTokenChip({
  attributes,
  children,
  element,
}: RenderElementProps & { element: ImageTokenElement }) {
  const image = useContext(ImagesContext)[element.number - 1];
  const selected = useSelected();
  const focused = useFocused();
  return (
    <span
      {...attributes}
      contentEditable={false}
      className={clsx(styles.token, selected && focused && styles.tokenSelected)}
    >
      {image ? <MsrImageThumb image={image} className={styles.tokenThumb} /> : null}
      {imageLabel(element.number)}
      {children}
    </span>
  );
}

function renderElement(props: RenderElementProps): JSX.Element {
  if (props.element.type === "image-token") {
    return <ImageTokenChip {...props} element={props.element} />;
  }
  return <div {...props.attributes}>{props.children}</div>;
}

/** Slate sizes the placeholder to the whole box; this keeps it inside the box's padding. */
function renderPlaceholder({ attributes, children }: RenderPlaceholderProps): JSX.Element {
  return (
    <span {...attributes} className={styles.placeholder}>
      {children}
    </span>
  );
}

function ScriptEditor({
  value,
  onChange,
  images,
  readOnly,
  placeholder,
  ariaLabel,
  className,
}: MsrScriptEditorProps) {
  const imageCount = images.length;
  const [editor] = useState(() => {
    const base = withHistory(withReact(createEditor()));
    return withCopyAsScript(
      withImageTokens(base, imageCount, () => ReactEditor.isComposing(base)),
    );
  });
  const [initialValue] = useState<Descendant[]>(() => scriptToDoc(value, imageCount));
  const [menu, setMenu] = useState<ImageMenu | null>(null);
  const [dismissed, setDismissed] = useState<string | null>(null);
  const [active, setActive] = useState(0);
  const boxRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const menuId = useId();
  const open = menu !== null && !readOnly && dismissed !== menuKey(menu) ? menu : null;
  const activeNumber = open?.numbers[Math.min(active, open.numbers.length - 1)];

  const insert = (number: number, replace?: Range) => {
    if (readOnly) return;
    insertImageToken(editor, number, replace);
    ReactEditor.focus(editor);
  };

  const handleChange = (nodes: Descendant[]) => {
    if (editor.operations.some((operation) => operation.type !== "set_selection")) {
      onChange(docToScript(nodes));
    }
    const next = readImageMenu(editor, imageCount);
    if (next === null || menu === null || menuKey(next) !== menuKey(menu)) setActive(0);
    setDismissed((closed) => stillDismissed(closed, next && menuKey(next)));
    setMenu(next);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    // The browser drops a key typed with the caret on a token; the editor types it after it.
    const typed = event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey;
    if (typed && !readOnly && Editor.void(editor)) {
      event.preventDefault();
      editor.insertText(event.key);
      return;
    }
    if (open === null || activeNumber === undefined) return;
    const count = open.numbers.length;
    const index = open.numbers.indexOf(activeNumber);
    switch (event.key) {
      case "ArrowDown":
        event.preventDefault();
        setActive((index + 1) % count);
        return;
      case "ArrowUp":
        event.preventDefault();
        setActive((index - 1 + count) % count);
        return;
      case "Enter":
      case "Tab":
        event.preventDefault();
        insert(activeNumber, open.range);
        return;
      case "Escape":
        event.preventDefault();
        setDismissed(menuKey(open));
        return;
    }
  };

  return (
    <div className={styles.root}>
      <MsrImageChips images={images} onInsert={(number) => insert(number)} disabled={readOnly} />
      <div ref={boxRef} className={styles.box}>
        <ImagesContext.Provider value={images}>
          <Slate editor={editor} initialValue={initialValue} onChange={handleChange}>
            <Editable
              className={clsx(className, styles.editor)}
              disableDefaultStyles
              renderElement={renderElement}
              renderPlaceholder={renderPlaceholder}
              placeholder={placeholder}
              readOnly={readOnly}
              aria-label={ariaLabel}
              aria-multiline
              aria-autocomplete="list"
              aria-controls={open ? menuId : undefined}
              aria-activedescendant={
                activeNumber !== undefined ? menuOptionId(menuId, activeNumber) : undefined
              }
              onKeyDown={handleKeyDown}
              // A tap on a phone can move the focus to the option first; the menu stays for it.
              onBlur={(event) => {
                if (!menuRef.current?.contains(event.relatedTarget)) setMenu(null);
              }}
            />
          </Slate>
        </ImagesContext.Provider>
        {open ? (
          <MsrImageMenu
            id={menuId}
            editor={editor}
            menu={open}
            activeNumber={activeNumber}
            images={images}
            boxRef={boxRef}
            menuRef={menuRef}
            onPick={(number) => insert(number, open.range)}
            onActivate={setActive}
            onClose={() => setMenu(null)}
          />
        ) : null}
      </div>
    </div>
  );
}

/**
 * The MSR script with each `Image N` shown as a chip. The form keeps the plain text the LoRA
 * reads; a text set from outside (Enhance, renumbering, a preset) loads a fresh editor.
 */
export default function MsrScriptEditor(props: MsrScriptEditorProps): ReactNode {
  const { value, onChange } = props;
  const sent = useRef(value);
  const [loads, setLoads] = useState(0);
  useEffect(() => {
    if (value === sent.current) return;
    sent.current = value;
    setLoads((count) => count + 1);
  }, [value]);
  const send = useCallback(
    (text: string) => {
      sent.current = text;
      onChange(text);
    },
    [onChange],
  );
  return <ScriptEditor key={`${props.images.length}:${loads}`} {...props} onChange={send} />;
}
