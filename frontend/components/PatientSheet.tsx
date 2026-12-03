"use client";

import { useEffect, useRef, useState } from "react";
import { ExternalLink, X } from "lucide-react";
import EcgStrip from "./EcgStrip";
import type { EcgFindings, RiskFindings, Source } from "@/lib/api";
import { EcgSignal, LEADS } from "@/lib/ecg";
import { ECG_LABELS } from "@/lib/labels";

function hostOf(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return "";
  }
}

export interface ShownEcg {
  signal: EcgSignal;
  name: string;
  samplingRate: number;
}

const LEVEL_SENTENCE: Record<string, string> = {
  // Levels of the model's probability, not a ranking against other people.
  lower: "Lower estimated risk",
  moderate: "Moderate estimated risk",
  higher: "Higher estimated risk",
};

export default function PatientSheet({
  ecg,
  ecgFindings,
  risk,
  sources,
  highlight,
  onClose,
}: {
  ecg: ShownEcg | null;
  ecgFindings: EcgFindings | null;
  risk: RiskFindings | null;
  sources: Source[];
  highlight: number | null;
  onClose: () => void;
}) {
  const [lead, setLead] = useState(1); // lead II, the classic rhythm strip
  const sourceRefs = useRef<Record<number, HTMLLIElement | null>>({});

  useEffect(() => {
    if (highlight != null) sourceRefs.current[highlight]?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [highlight]);

  const probs = ecgFindings?.probabilities;
  const flagged = new Set(ecgFindings?.positive_labels ?? []);

  return (
    <div className="sheet-inner">
      <div className="sheet-head">
        <div>
          <h2>Patient sheet</h2>
          <p className="sheet-sub">Fills in as you share an ECG or your vitals.</p>
        </div>
        <button type="button" className="icon-btn sheet-close" onClick={onClose} aria-label="Close patient sheet">
          <X size={20} />
        </button>
      </div>

      <section className="sheet-section" aria-labelledby="ecg-h">
        <div className="section-head">
          <h3 id="ecg-h">ECG</h3>
          {ecg && (
            <label className="lead-select">
              <span className="visually-hidden">Lead</span>
              <select value={lead} onChange={(e) => setLead(Number(e.target.value))}>
                {LEADS.map((l, i) => (
                  <option key={l} value={i}>
                    Lead {l}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
        <div className="strip-frame">
          <EcgStrip signal={ecg?.signal ?? null} samplingRate={ecg?.samplingRate ?? 100} lead={lead} />
          {!ecg && <p className="strip-empty">No ECG yet. Attach a 12-lead file or open a sample.</p>}
        </div>
        <p className="fine">
          {ecg
            ? `${ecg.name}, ${(ecg.signal.samples / ecg.samplingRate).toFixed(0)} s at ${ecg.samplingRate} Hz. Printed at 25 mm/s, 10 mm/mV.`
            : "25 mm/s, 10 mm/mV, like a hospital printout."}
        </p>

        {ecgFindings?.error && <p className="notice">{ecgFindings.summary}</p>}
        {probs && (
          <ul className="findings">
            {ECG_LABELS.map(({ code, name, hint }) => {
              const p = probs[code] ?? 0;
              const on = flagged.has(code);
              return (
                <li key={code} className={on ? "finding is-flagged" : "finding"} title={hint}>
                  <span className="finding-name">
                    <span className="finding-label">{name}</span>
                    {on && <span className="flag">flagged</span>}
                  </span>
                  <span className="finding-bar" aria-hidden="true">
                    <span style={{ width: `${Math.round(p * 100)}%` }} />
                  </span>
                  <span className="finding-p">{Math.round(p * 100)}%</span>
                </li>
              );
            })}
          </ul>
        )}
        {probs && (
          <p className="fine">
            A finding is flagged when its probability passes the threshold tuned on validation data. The model scored AUROC
            0.93 on held-out PTB-XL ECGs, and it can still be wrong.
          </p>
        )}
      </section>

      <section className="sheet-section" aria-labelledby="risk-h">
        <h3 id="risk-h">Cardiovascular risk</h3>
        {!risk && <p className="placeholder">Add your vitals to get a risk profile.</p>}
        {risk?.error && <p className="notice">{risk.summary}</p>}
        {risk && !risk.error && risk.level && (
          <>
            <p className={`risk-level risk-${risk.level}`}>{LEVEL_SENTENCE[risk.level]}</p>
            <p className="fine">
              Model score {Math.round((risk.probability ?? 0) * 100)}%: the estimated probability of cardiovascular
              disease for these values, learned from a dataset where about half the people had it. It is not a 10-year
              risk, and not a ranking against other people.
            </p>
            {risk.risk_factors && risk.risk_factors.length > 0 && (
              <ul className="factors">
                {risk.risk_factors.map((f) => (
                  <li key={f}>{f.charAt(0).toUpperCase() + f.slice(1)}</li>
                ))}
              </ul>
            )}
          </>
        )}
      </section>

      <section className="sheet-section" aria-labelledby="src-h">
        <h3 id="src-h">Sources for the last answer</h3>
        {sources.length === 0 && <p className="placeholder">Passages the answer relies on will appear here.</p>}
        {sources.length > 0 && (
          <ol className="sources">
            {sources.map((s) => (
              <li
                key={s.n}
                id={`source-${s.n}`}
                ref={(el) => {
                  sourceRefs.current[s.n] = el;
                }}
                className={highlight === s.n ? "is-highlighted" : undefined}
              >
                <span className="source-title">
                  {s.url ? (
                    <a href={s.url} target="_blank" rel="noreferrer">
                      {s.title}
                      <ExternalLink className="source-ext" size={13} aria-hidden="true" />
                      <span className="visually-hidden"> (opens in a new tab)</span>
                    </a>
                  ) : (
                    s.title
                  )}
                </span>
                <span className="source-origin">
                  {s.source}
                  {s.url && <span className="source-host">{hostOf(s.url)}</span>}
                </span>
              </li>
            ))}
          </ol>
        )}
      </section>
    </div>
  );
}
