import { useMutation, useQueryClient } from "@tanstack/react-query";

import type { BoundApiClient } from "../../lib/api-client.ts";
import { unwrapApiResult } from "../lib/unwrapApiResult.ts";
import {
  generationQueryKeys,
  normalizeQueueSnapshot,
  replaceGenerationQueueCache,
} from "./generationQueryKeys.ts";

export type PauseGenerationQueueApi = Pick<
  BoundApiClient,
  "pauseGenerationQueue" | "resumeGenerationQueue"
>;

/** Pauses the queue when called with true, resumes it with false. */
export function usePauseGenerationQueue({ api }: { api: PauseGenerationQueueApi }) {
  return useQueueSnapshotMutation((paused: boolean) =>
    paused ? api.pauseGenerationQueue() : api.resumeGenerationQueue(),
  );
}

/** Starts one waiting generation during a pause. The queue stays paused. */
export function useRunQueuedGenerationNow({
  api,
}: {
  api: Pick<BoundApiClient, "runQueuedGenerationNow">;
}) {
  return useQueueSnapshotMutation((generationId: string) =>
    api.runQueuedGenerationNow(generationId),
  );
}

function useQueueSnapshotMutation<TVariables>(
  request: (variables: TVariables) => ReturnType<BoundApiClient["pauseGenerationQueue"]>,
) {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: async (variables: TVariables) =>
      normalizeQueueSnapshot(unwrapApiResult(await request(variables))),
    // A poll that started before the click must not write the old state over the new one.
    onMutate: () => queryClient.cancelQueries({ queryKey: generationQueryKeys.queue }),
    onSuccess: async (snapshot) => {
      // A poll can also start while the request runs, and return after it with the old state.
      await queryClient.cancelQueries({ queryKey: generationQueryKeys.queue });
      replaceGenerationQueueCache(queryClient, snapshot);
      void queryClient.invalidateQueries({ queryKey: generationQueryKeys.all });
    },
  });
}
