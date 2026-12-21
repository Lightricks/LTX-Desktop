import { sendAnalyticsEvent } from '../analytics'
import { handle } from '../ipc/typed-handle'

export function registerEditorAnalyticsHandlers(): void {
  // The IPC schema has already rejected unknown keys and labels.
  handle('trackEditorEvent', ({ eventName, details }) => {
    void sendAnalyticsEvent(eventName, details)
  })
}
