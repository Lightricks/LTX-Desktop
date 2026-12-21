import { useEffect, useState } from "react";

import type { ApiSuccessOf } from "@/lib/api-client";
import type { OfferingId } from "@/lib/video-generation-model-specs";

import { useExploreRuntime } from "../runtime/ExploreRuntime";

export type PromptEnhancerStatus = ApiSuccessOf<"getPromptEnhancer">;

/**
 * The backend's enhancer status. Null until it loads. Models changing refetches it.
 * ``model`` is the form's model: ``localTextEncoding`` is then what a run on it would use.
 */
export function usePromptEnhancerStatus(model?: OfferingId): PromptEnhancerStatus | null {
  const { api, modelsVersion } = useExploreRuntime();
  const [status, setStatus] = useState<PromptEnhancerStatus | null>(null);

  useEffect(() => {
    let cancelled = false;
    void api.getPromptEnhancer(model ? { model } : undefined).then((result) => {
      if (!cancelled && result.ok) {
        setStatus(result.data);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [api, modelsVersion, model]);

  return status;
}
