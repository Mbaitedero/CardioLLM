"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AlertTriangle, Cloud, FileHeart, Gauge, Laptop, RotateCcw, Settings2, ShieldAlert } from "lucide-react";
import type { AnsweredBy, ChatResponse, Vitals } from "@/lib/api";

export interface TurnData {
  id: string;
  role: "user" | "assistant";
  text: string;
  time: number;
  ecgName?: string;
  vitals?: Vitals | null;
  response?: ChatResponse;
  error?: string;
  streaming?: boolean; // the answer is still being written
  answeredBy?: AnsweredBy | null; // known while streaming, before the response arrives
}

const clock = (t: number) => new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

// Citations in the model's answer become links to the sources in the patient sheet.
// Models write them differently: "[2]", "[1, 3]", or (gpt-oss) "【2】" and "【2†source】".
// Models sometimes put HTML line breaks in table cells ("a <br> b"). Markdown would print them as
// text, so they become a separator that keeps the table intact.
const withCitations = (text: string) =>
  text
    .replace(/\s*<br\s*\/?>\s*(?=[•·-])/gi, " ")
    .replace(/\s*<br\s*\/?>\s*/gi, "; ")
    .replace(/【\s*(\d{1,2})[^】]*】/g, "[$1](#source-$1)")
    .replace(/\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\](?!\()/g, (_, list: string) =>
      list
        .split(",")
        .map((n) => `[${n.trim()}](#source-${n.trim()})`)
        .join(""),
    );

/** Small label under "CardioLLM": which model wrote this answer. */
function ModelTag({ by }: { by: AnsweredBy }) {
  const cloud = by.provider === "groq";
  return (
    <span className={`model-tag ${cloud ? "is-cloud" : ""}`} title={cloud ? "Written by Groq (cloud)" : "Written on this computer"}>
      {cloud ? <Cloud size={12} aria-hidden="true" /> : <Laptop size={12} aria-hidden="true" />}
      {cloud ? "Groq" : "Local"} <span className="model-tag-name">{by.model}</span>
    </span>
  );
}

function AnswerMarkdown({ text, onCite }: { text: string; onCite: (n: number) => void }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        table: ({ children }) => (
          <div className="table-wrap">
            <table>{children}</table>
          </div>
        ),
        a: ({ href, children }) => {
          const m = href?.match(/^#source-(\d+)$/);
          if (m) {
            const n = Number(m[1]);
            return (
              <button type="button" className="cite" onClick={() => onCite(n)} aria-label={`Show source ${n}`}>
                {n}
              </button>
            );
          }
          return (
            <a href={href} target="_blank" rel="noreferrer">
              {children}
            </a>
          );
        },
      }}
    >
      {withCitations(text)}
    </ReactMarkdown>
  );
}

export default function Turn({
  turn,
  onCite,
  onRetry,
  onGroqSettings,
}: {
  turn: TurnData;
  onCite: (n: number) => void;
  onRetry?: () => void;
  onGroqSettings?: () => void;
}) {
  const isUser = turn.role === "user";
  const r = turn.response;
  const by = r ? r.answered_by : turn.answeredBy;
  return (
    <article id={turn.id} className={`turn ${isUser ? "turn-user" : "turn-assistant"}`}>
      <header className="turn-meta">
        <span className="turn-who">{isUser ? "You" : "CardioLLM"}</span>
        <time className="turn-time">{clock(turn.time)}</time>
        {!isUser && by && <ModelTag by={by} />}
      </header>

      <div className="turn-body">
        {isUser && (
          <>
            <p className="user-text">{turn.text}</p>
            {(turn.ecgName || turn.vitals) && (
              <div className="turn-attachments">
                {turn.ecgName && (
                  <span className="chip">
                    <FileHeart size={14} aria-hidden="true" /> {turn.ecgName}
                  </span>
                )}
                {turn.vitals && (
                  <span className="chip">
                    <Gauge size={14} aria-hidden="true" /> {turn.vitals.age} years, {turn.vitals.systolic_bp}/
                    {turn.vitals.diastolic_bp} mmHg
                  </span>
                )}
              </div>
            )}
          </>
        )}

        {!isUser && turn.error && (
          <div className="turn-error" role="alert">
            <p>{turn.error}</p>
            {onRetry && (
              <button type="button" className="btn btn-quiet" onClick={onRetry}>
                <RotateCcw size={15} aria-hidden="true" /> Send again
              </button>
            )}
          </div>
        )}

        {!isUser && !r && !turn.error && turn.streaming && (
          <div className="answer answer-streaming" aria-busy="true">
            <AnswerMarkdown text={turn.text} onCite={onCite} />
          </div>
        )}

        {!isUser && r && r.emergency && (
          <div className="emergency" role="alert">
            <div className="emergency-title">
              <ShieldAlert size={22} aria-hidden="true" />
              <h3>This may be an emergency</h3>
            </div>
            {r.answer.split("\n\n").map((p, i) => (
              <p key={i}>{p}</p>
            ))}
          </div>
        )}

        {!isUser && r && !r.emergency && (
          <>
            <div className="answer">
              <AnswerMarkdown text={r.answer} onCite={onCite} />
            </div>
            {onGroqSettings && by?.provider === "groq" && (r.llm_error === "rate_limit" || r.llm_error === "key_rejected") && (
              <button type="button" className="btn btn-quiet groq-fix" onClick={onGroqSettings}>
                <Settings2 size={15} aria-hidden="true" /> Change Groq model or key
              </button>
            )}
            {r.safety_notes.length > 0 && (
              <ul className="safety-notes">
                {r.safety_notes.map((n) => (
                  <li key={n}>
                    <AlertTriangle size={16} aria-hidden="true" /> {n}
                  </li>
                ))}
              </ul>
            )}
          </>
        )}
      </div>
    </article>
  );
}
