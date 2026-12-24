import type { ReactNode } from "react";

import { useAsset } from "../../hooks/useAsset";
import { useExploreRuntime } from "../../runtime/ExploreRuntime";

import type { AssetRef } from "./types";

/** A reference image's thumbnail, or nothing while the asset loads. */
export function MsrImageThumb({
  image,
  className,
}: {
  image: AssetRef;
  className?: string;
}): ReactNode {
  const { mediaUrlForAsset } = useExploreRuntime();
  const asset = useAsset(image.assetId).data;
  const url = asset ? mediaUrlForAsset(asset) : null;
  return url ? <img className={className} src={url} alt="" /> : null;
}
