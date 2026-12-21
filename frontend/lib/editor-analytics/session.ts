import { countBucket, sessionTimeBucket } from '../../../shared/editor-analytics/buckets.ts'
import { EDITOR_SURFACE } from '../../../shared/editor-analytics/contract.ts'
import type { TrackEditorEventInput } from '../../../shared/editor-analytics/schema.ts'

// A shorter mount sends nothing. React StrictMode in dev, and a navigation that
// mounts the editor again for one render, both unmount it at once.
export const MIN_SESSION_MS = 1000

export interface EditorSession {
  markEdited: () => void
  /**
   * Returns the summary once. Later calls return null, so unmount and pagehide
   * cannot both send. Also null for a mount shorter than `MIN_SESSION_MS`.
   */
  end: () => TrackEditorEventInput | null
}

export function createEditorSession(getClipCount: () => number, now: () => number = Date.now): EditorSession {
  const startedAt = now()
  let edited = false
  let ended = false

  return {
    markEdited: () => {
      edited = true
    },
    end: () => {
      if (ended) return null
      ended = true
      const openMs = now() - startedAt
      if (openMs < MIN_SESSION_MS) return null
      return {
        eventName: 'editor_session_ended',
        details: {
          surface: EDITOR_SURFACE,
          session_time_bucket: sessionTimeBucket(openMs),
          clip_count_bucket: countBucket(getClipCount()),
          edited,
        },
      }
    },
  }
}
