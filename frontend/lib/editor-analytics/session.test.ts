import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import { createEditorSession, MIN_SESSION_MS } from './session.ts'

function testSession() {
  let clock = 0
  const session = createEditorSession(() => 3, () => clock)
  return { session, advance: (ms: number) => { clock += ms } }
}

describe('editor analytics session', () => {
  it('sends the end event once when both pagehide and unmount fire', () => {
    const { session, advance } = testSession()
    advance(MIN_SESSION_MS)

    assert.notEqual(session.end(), null)
    assert.equal(session.end(), null)
  })

  it('sends nothing for a mount shorter than the minimum', () => {
    const { session, advance } = testSession()
    advance(MIN_SESSION_MS - 1)

    assert.equal(session.end(), null)
  })

  it('reports whether the user edited during the session', () => {
    const { session, advance } = testSession()
    session.markEdited()
    advance(2 * 60_000)

    assert.deepEqual(session.end()?.details, {
      surface: 'legacy-video-editor',
      session_time_bucket: '1-5m',
      clip_count_bucket: '1-5',
      edited: true,
    })
  })
})
