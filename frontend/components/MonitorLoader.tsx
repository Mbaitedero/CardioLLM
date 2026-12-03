"use client";

import { useEffect, useState } from "react";

// One heartbeat, 50 units wide, baseline at y = 24.
const BEAT = (x: number) =>
  `L${x + 14} 24 Q${x + 17} 20 ${x + 20} 24 L${x + 23} 24 L${x + 24} 27 L${x + 25.5} 7 L${x + 27} 30 L${x + 28.5} 24 ` +
  `L${x + 33} 24 Q${x + 37} 17 ${x + 41} 24 L${x + 50} 24`;
const PATH = `M0 24 ${[0, 50, 100, 150].map(BEAT).join(" ")}`;

/** Shown while the assistant works: a monitor trace sweeping, and the elapsed time (answers take a while on CPU). */
export default function MonitorLoader({ label, startedAt }: { label: string; startedAt: number }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  const seconds = Math.max(0, Math.round((now - startedAt) / 1000));
  return (
    <div className="monitor" role="status" aria-live="polite">
      <svg viewBox="0 0 200 36" width="190" height="34" className="monitor-svg" aria-hidden="true">
        <path d={PATH} className="monitor-ghost" />
        <path d={PATH} pathLength={100} className="monitor-trace" />
      </svg>
      <span className="monitor-label">
        {label} <span className="monitor-time">{seconds} s</span>
      </span>
    </div>
  );
}

export const BeatGlyph = ({ className }: { className?: string }) => (
  <svg viewBox="0 0 50 36" width="34" height="25" className={className} aria-hidden="true">
    <path d={`M0 24 ${BEAT(0)}`} fill="none" stroke="currentColor" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" />
  </svg>
);
