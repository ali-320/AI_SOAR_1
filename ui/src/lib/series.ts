import type { SystemEvent } from "./api";
import { formatTime } from "./format";

export interface EventBucket {
  label: string;
  events: number;
  alerts: number;
  avgScore: number;
  t: number;
}

/** Group analyzed events into time buckets for timeline charts. */
export function buildEventBuckets(events: SystemEvent[], maxBuckets = 14): EventBucket[] {
  if (!events.length) return [];
  const sorted = [...events].sort((a, b) => (a.ts || 0) - (b.ts || 0));
  const minTs = sorted[0].ts || 0;
  const maxTs = sorted[sorted.length - 1].ts || minTs;
  const span = maxTs - minTs;
  const buckets = new Map<number, { events: number; alerts: number; scoreSum: number; t: number }>();

  if (span <= 0.01) {
    const b = buckets.get(0)! || { events: 0, alerts: 0, scoreSum: 0, t: minTs };
    sorted.forEach((e) => {
      b.events += 1;
      b.alerts += e.alerted ? 1 : 0;
      b.scoreSum += e.score || 0;
    });
    buckets.set(0, b);
  } else {
    const step = span / maxBuckets;
    sorted.forEach((e) => {
      const idx = Math.min(maxBuckets - 1, Math.floor(((e.ts || minTs) - minTs) / step));
      const b = buckets.get(idx) || { events: 0, alerts: 0, scoreSum: 0, t: minTs + idx * step };
      b.events += 1;
      b.alerts += e.alerted ? 1 : 0;
      b.scoreSum += e.score || 0;
      buckets.set(idx, b);
    });
  }

  return Array.from(buckets.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([, b]) => ({
      label: formatTime(b.t),
      events: b.events,
      alerts: b.alerts,
      avgScore: b.events ? b.scoreSum / b.events : 0,
      t: b.t,
    }));
}

/** Build timeline buckets from alerts when no event log is present. */
export function buildAlertBuckets(
  alerts: Array<{ timestamp: number; risk_score: number }>,
  maxBuckets = 14,
): EventBucket[] {
  if (!alerts.length) return [];
  const sorted = [...alerts].sort((a, b) => a.timestamp - b.timestamp);
  const minTs = sorted[0].timestamp;
  const maxTs = sorted[sorted.length - 1].timestamp;
  const span = maxTs - minTs;
  const buckets = new Map<number, { events: number; alerts: number; scoreSum: number; t: number }>();
  const step = span > 0.01 ? span / maxBuckets : 1;
  sorted.forEach((a) => {
    const idx = span > 0.01 ? Math.min(maxBuckets - 1, Math.floor((a.timestamp - minTs) / step)) : 0;
    const b = buckets.get(idx) || { events: 0, alerts: 0, scoreSum: 0, t: minTs + idx * step };
    b.events += 1;
    b.alerts += 1;
    b.scoreSum += a.risk_score / 100;
    buckets.set(idx, b);
  });
  return Array.from(buckets.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([, b]) => ({
      label: formatTime(b.t),
      events: b.events,
      alerts: b.alerts,
      avgScore: b.events ? b.scoreSum / b.events : 0,
      t: b.t,
    }));
}

export function isNetworkEvent(eventName: string): boolean {
  return ["connect", "socket", "bind", "listen", "accept", "accept4"].includes(eventName);
}
