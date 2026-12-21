import { z } from 'zod'

import { COUNT_BUCKETS, EDITOR_SURFACE, SESSION_TIME_BUCKETS } from './contract.ts'

// The renderer may send only this event. A strict object rejects any other key,
// so free text cannot reach the ingest payload.
export const trackEditorEventInput = z.strictObject({
  eventName: z.literal('editor_session_ended'),
  details: z.strictObject({
    surface: z.literal(EDITOR_SURFACE),
    session_time_bucket: z.enum(SESSION_TIME_BUCKETS),
    clip_count_bucket: z.enum(COUNT_BUCKETS),
    edited: z.boolean(),
  }),
})

export type TrackEditorEventInput = z.infer<typeof trackEditorEventInput>
