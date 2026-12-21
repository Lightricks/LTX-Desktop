import type { ReactNode } from "react";

import { Info } from "../../../components/shared/Info/Info";
import formStyles from "../FeatureFormView.module.scss";
import type { FeatureHelpTip } from "../types";

function TipList({ tips }: { tips: readonly FeatureHelpTip[] }) {
  return (
    <div className={formStyles.helpList}>
      {tips.map((tip) => (
        <div key={tip.title}>
          <div className={formStyles.helpTitle}>{tip.title}</div>
          <div className={formStyles.helpText}>{tip.text}</div>
        </div>
      ))}
    </div>
  );
}

function hasPinned(
  helpText: string | readonly FeatureHelpTip[],
): helpText is readonly FeatureHelpTip[] {
  return typeof helpText !== "string" && helpText.some((tip) => tip.pinned);
}

/** The info tip beside a field label. A field with pinned tips shows them under the label instead. */
export function FieldHelpInfo({
  helpText,
}: {
  helpText: string | readonly FeatureHelpTip[];
}): ReactNode {
  if (hasPinned(helpText)) return null;
  return (
    <Info
      content={typeof helpText === "string" ? helpText : <TipList tips={helpText} />}
      side="top"
      align="start"
      maxWidth={typeof helpText === "string" ? 280 : 380}
      size="sm"
      interactive={typeof helpText !== "string"}
    />
  );
}

/** The pinned tips as a short list that is always shown, and the rest behind "More tips". */
export function PinnedFieldHelp({
  helpText,
}: {
  helpText: string | readonly FeatureHelpTip[];
}): ReactNode {
  if (!hasPinned(helpText)) return null;
  const more = helpText.filter((tip) => !tip.pinned);
  return (
    <div className={formStyles.pinnedHelp}>
      <ul className={formStyles.pinnedTips}>
        {helpText
          .filter((tip) => tip.pinned)
          .map((tip) => (
            <li key={tip.title}>{tip.text}</li>
          ))}
      </ul>
      {more.length > 0 ? (
        <details className={formStyles.moreTips}>
          <summary>More tips</summary>
          <TipList tips={more} />
        </details>
      ) : null}
    </div>
  );
}
