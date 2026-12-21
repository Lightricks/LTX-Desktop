import {
  COUNT_BUCKETS,
  SESSION_TIME_BUCKETS,
  type CountBucket,
  type SessionTimeBucket,
} from './contract.ts'

// Each list of bounds lines up with the bucket label of the same index.
// The last label takes every value above the last bound.
const COUNT_MAX_INCLUSIVE = [0, 5, 20, 50]
const SESSION_TIME_MS_BELOW = [60_000, 5 * 60_000, 15 * 60_000, 60 * 60_000]

function pick<T>(labels: readonly T[], index: number): T {
  return labels[index === -1 ? labels.length - 1 : index]
}

export function countBucket(count: number): CountBucket {
  return pick(COUNT_BUCKETS, COUNT_MAX_INCLUSIVE.findIndex(max => count <= max))
}

export function sessionTimeBucket(ms: number): SessionTimeBucket {
  return pick(SESSION_TIME_BUCKETS, SESSION_TIME_MS_BELOW.findIndex(bound => ms < bound))
}
