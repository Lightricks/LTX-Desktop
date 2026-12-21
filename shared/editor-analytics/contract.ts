// The only values editor events may carry.

/** The backend `DirectGenerationSurface` Literal has the same value. */
export const EDITOR_SURFACE = 'legacy-video-editor'

export const COUNT_BUCKETS = ['0', '1-5', '6-20', '21-50', '51+'] as const
export const SESSION_TIME_BUCKETS = ['<1m', '1-5m', '5-15m', '15-60m', '60m+'] as const
export const EXPORT_CODECS = ['h264', 'prores', 'vp9'] as const
export const EXPORT_ERROR_CODES = [
  'ffmpeg_missing',
  'path_rejected',
  'no_clips',
  'source_missing',
  'unknown_codec',
  'ffmpeg_failed',
  'internal_error',
] as const

export type CountBucket = (typeof COUNT_BUCKETS)[number]
export type SessionTimeBucket = (typeof SESSION_TIME_BUCKETS)[number]
export type ExportCodec = (typeof EXPORT_CODECS)[number]
export type ExportErrorCode = (typeof EXPORT_ERROR_CODES)[number]

/** Built in the main process from the typed `exportNative` input. */
export type EditorExportEndedDetails = {
  surface: typeof EDITOR_SURFACE
  outcome: 'succeeded' | 'failed' | 'cancelled'
  runtime_ms: number
  codec?: ExportCodec
  clip_count_bucket: CountBucket
  error_code?: ExportErrorCode
}

export const EDITOR_EVENT_NAMES = ['editor_session_ended', 'editor_export_ended'] as const
export type EditorEventName = (typeof EDITOR_EVENT_NAMES)[number]
