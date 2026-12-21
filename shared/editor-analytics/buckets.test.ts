import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import { countBucket, sessionTimeBucket } from './buckets.ts'

describe('editor analytics buckets', () => {
  it('puts each count bound in the range below it, not the next one', () => {
    const cases: Array<[number, string]> = [
      [0, '0'], [1, '1-5'], [5, '1-5'], [6, '6-20'], [20, '6-20'],
      [21, '21-50'], [50, '21-50'], [51, '51+'], [10_000, '51+'],
    ]
    for (const [count, bucket] of cases) assert.equal(countBucket(count), bucket, `count ${count}`)
  })

  it('starts the next time range exactly at its bound', () => {
    assert.equal(sessionTimeBucket(59_999), '<1m')
    assert.equal(sessionTimeBucket(60_000), '1-5m')
    assert.equal(sessionTimeBucket(60 * 60_000), '60m+')
  })
})
