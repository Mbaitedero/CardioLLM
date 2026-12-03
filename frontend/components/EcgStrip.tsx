"use client";

import { useId, useMemo } from "react";
import { EcgSignal, LEADS } from "@/lib/ecg";

// Real ECG paper geometry, in millimetres: 25 mm per second, 10 mm per millivolt,
// 1 mm minor squares and 5 mm major squares. The SVG viewBox is in mm, so it is to scale.
const MM_PER_S = 25;
const MM_PER_MV = 10;
const ROW_SECONDS = 5;
const ROW_H = 30;
const LEFT = 8; // room for the 1 mV calibration pulse
const ROW_W = LEFT + ROW_SECONDS * MM_PER_S;

function rowPath(lead: Float32Array, rate: number, start: number, top: number): string {
  const base = top + 19;
  const from = Math.floor(start * rate);
  const to = Math.min(lead.length, Math.floor((start + ROW_SECONDS) * rate));
  const stride = Math.max(1, Math.round(rate / 250));
  let d = "";
  for (let i = from; i < to; i += stride) {
    const x = LEFT + ((i - from) / rate) * MM_PER_S;
    const y = Math.min(top + ROW_H - 0.4, Math.max(top + 0.4, base - lead[i] * MM_PER_MV));
    d += `${d ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)}`;
  }
  return d;
}

const calibration = (top: number) => {
  const b = top + 19;
  return `M1 ${b} L2.5 ${b} L2.5 ${b - 10} L7.5 ${b - 10} L7.5 ${b} L${LEFT} ${b}`;
};

export default function EcgStrip({
  signal,
  samplingRate,
  lead,
}: {
  signal: EcgSignal | null;
  samplingRate: number;
  lead: number;
}) {
  const id = useId().replace(/:/g, "");
  const seconds = signal ? signal.samples / samplingRate : 10;
  const rows = Math.max(1, Math.min(2, Math.ceil(seconds / ROW_SECONDS)));
  const height = rows * ROW_H;

  const paths = useMemo(() => {
    if (!signal) return [];
    return Array.from({ length: rows }, (_, r) => rowPath(signal.leads[lead], samplingRate, r * ROW_SECONDS, r * ROW_H));
  }, [signal, samplingRate, lead, rows]);

  return (
    <svg
      className="ecg-paper"
      viewBox={`0 0 ${ROW_W} ${height}`}
      role="img"
      aria-label={signal ? `ECG rhythm strip, lead ${LEADS[lead]}, ${seconds.toFixed(0)} seconds` : "Empty ECG paper"}
    >
      <defs>
        <pattern id={`minor${id}`} width="1" height="1" patternUnits="userSpaceOnUse">
          <path d="M1 0V1H0" fill="none" stroke="var(--grid-minor)" strokeWidth="0.08" />
        </pattern>
        <pattern id={`major${id}`} width="5" height="5" patternUnits="userSpaceOnUse">
          <rect width="5" height="5" fill={`url(#minor${id})`} />
          <path d="M5 0V5H0" fill="none" stroke="var(--grid-major)" strokeWidth="0.18" />
        </pattern>
      </defs>
      <rect width={ROW_W} height={height} fill="var(--paper-ecg)" />
      <rect width={ROW_W} height={height} fill={`url(#major${id})`} />
      {Array.from({ length: rows }, (_, r) => (
        <g key={r}>
          <path d={calibration(r * ROW_H)} className="ecg-trace" />
          <text x={LEFT + 1.2} y={r * ROW_H + 4.2} className="ecg-lead">
            {signal ? LEADS[lead] : ""}
          </text>
          {signal ? (
            <path d={paths[r]} className="ecg-trace" />
          ) : (
            <path d={`M${LEFT} ${r * ROW_H + 19} H${ROW_W - 1}`} className="ecg-trace ecg-flat" />
          )}
        </g>
      ))}
    </svg>
  );
}
