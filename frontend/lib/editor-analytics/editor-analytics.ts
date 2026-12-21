import { useEffect, useRef } from 'react'
import type { TrackEditorEventInput } from '../../../shared/editor-analytics/schema.ts'
import { createEditorSession, type EditorSession } from './session.ts'

// One editor is mounted at a time. With no mounted editor the mark does nothing.
let current: EditorSession | null = null

export function markEditorEdited(): void {
  current?.markEdited()
}

function send(event: TrackEditorEventInput): void {
  // Analytics must never break the editor. Main applies the opt-out.
  window.electronAPI?.trackEditorEvent(event).catch(() => {})
}

/** Sends `editor_session_ended` on unmount, or on pagehide when the app quits with the editor open. */
export function useEditorAnalyticsSession(getClipCount: () => number): void {
  const getClipCountRef = useRef(getClipCount)
  getClipCountRef.current = getClipCount

  useEffect(() => {
    const session = createEditorSession(() => getClipCountRef.current())
    const sendEnd = () => {
      const ended = session.end()
      if (ended) send(ended)
    }
    current = session
    window.addEventListener('pagehide', sendEnd)
    return () => {
      window.removeEventListener('pagehide', sendEnd)
      sendEnd()
      if (current === session) current = null
    }
  }, [])
}
