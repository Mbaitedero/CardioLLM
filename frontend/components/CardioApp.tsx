"use client";

import { CSSProperties, KeyboardEvent, useCallback, useEffect, useRef, useState } from "react";
import { Cloud, FileHeart, Gauge, PanelLeft, PanelRight, Paperclip, SendHorizontal, Settings2, X } from "lucide-react";
import {
  API_URL,
  ChatResponse,
  EcgFindings,
  Health,
  Provider,
  ProviderInfo,
  RiskFindings,
  Sample,
  Source,
  ThreadDetail,
  ThreadSummary,
  Vitals,
  deleteThread,
  fetchSample,
  getHealth,
  getProviders,
  getSamples,
  getThread,
  listThreads,
  sendMessage,
  streamMessage,
} from "@/lib/api";
import { EcgSignal, guessSamplingRate, parseEcg } from "@/lib/ecg";
import { labelName } from "@/lib/labels";
import Link from "next/link";
import GroqSettings from "./GroqSettings";
import History from "./History";
import Resizer from "./Resizer";
import MonitorLoader, { BeatGlyph } from "./MonitorLoader";
import PatientSheet, { ShownEcg } from "./PatientSheet";
import Turn, { TurnData } from "./Turn";
import VitalsDialog from "./VitalsDialog";

interface PendingEcg {
  blob: Blob;
  name: string;
  signal: EcgSignal;
  samplingRate: number;
}

const STARTERS = [
  "What is atrial fibrillation, and why does it raise stroke risk?",
  "Is a blood pressure of 135/85 high?",
  "What are the warning signs of a heart attack?",
];

const DEFAULT_ECG_QUESTION = "Please explain my ECG.";
const DEFAULT_VITALS_QUESTION = "What does my cardiovascular risk profile mean?";

let idCounter = 0;
const newId = () => `t${Date.now()}-${idCounter++}`;

const isNarrow = () => typeof window !== "undefined" && window.innerWidth <= 1100;

/** Rebuild the screen from a saved conversation returned by GET /threads/{id}. */
function turnsFromThread(t: ThreadDetail): TurnData[] {
  return t.messages.map((m, i) => {
    const time = m.time ? Date.parse(m.time) : Date.parse(t.updated_at);
    if (m.role === "user") {
      return { id: `${t.thread_id}-${i}`, role: "user", text: m.text, time, ecgName: m.ecg_name ?? undefined, vitals: m.vitals ?? null };
    }
    const response: ChatResponse = {
      thread_id: t.thread_id,
      answer: m.text,
      emergency: !!m.emergency,
      ecg_findings: null,
      risk_findings: null,
      sources: m.sources ?? [],
      safety_notes: m.safety_notes ?? [],
      answered_by: m.answered_by ?? null,
      disclaimer: t.disclaimer,
    };
    return { id: `${t.thread_id}-${i}`, role: "assistant", text: m.text, time, response };
  });
}

const HISTORY_W = 272;
const SHEET_W = 452;
const LAYOUT_KEY = "cardiollm.layout";
const GROQ_KEY = "cardiollm.groq"; // the model switch, remembered in this browser
const GROQ_MODEL_KEY = "cardiollm.groqModel"; // Groq settings: model, remembered in this browser
const GROQ_TAB_KEY = "cardiollm.groqKey"; // Groq settings: API key, this tab only (sessionStorage)
const SHEET_DRAWER = "(max-width: 960px)"; // below this width the patient sheet is a drawer

export default function CardioApp() {
  const [turns, setTurns] = useState<TurnData[]>([]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [ecg, setEcg] = useState<PendingEcg | null>(null);
  const [vitals, setVitals] = useState<Vitals | null>(null);
  const [lastVitals, setLastVitals] = useState<Vitals | null>(null);
  const [vitalsOpen, setVitalsOpen] = useState(false);
  // streaming: the first words have arrived, so the loader gives way to the answer being written
  const [pending, setPending] = useState<{ startedAt: number; label: string; streaming?: boolean } | null>(null);
  const [attachError, setAttachError] = useState<string | null>(null);
  const [health, setHealth] = useState<Health | null | "offline">(null);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [shownEcg, setShownEcg] = useState<ShownEcg | null>(null);
  const [ecgFindings, setEcgFindings] = useState<EcgFindings | null>(null);
  const [risk, setRisk] = useState<RiskFindings | null>(null);
  const [sources, setSources] = useState<Source[]>([]);
  const [highlight, setHighlight] = useState<number | null>(null);
  const [sheetOpen, setSheetOpen] = useState(false);
  const [sheetFresh, setSheetFresh] = useState(false);
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [opening, setOpening] = useState(false);
  // Desktop layout, remembered in this browser: panel widths and whether the patient sheet is shown.
  const [historyWidth, setHistoryWidth] = useState(HISTORY_W);
  const [sheetWidth, setSheetWidth] = useState(SHEET_W);
  const [sheetShown, setSheetShown] = useState(true);
  const [layoutLoaded, setLayoutLoaded] = useState(false);
  const [narrow, setNarrow] = useState(false);
  // Model switch: off = the local model on this computer (default), on = Groq in the cloud.
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [groqOn, setGroqOn] = useState(false);
  const [groqModel, setGroqModel] = useState(""); // "" = GROQ_MODEL from .env
  const [groqKey, setGroqKey] = useState(""); // "" = GROQ_API_KEY from .env
  const [groqOpen, setGroqOpen] = useState(false);

  const fileInput = useRef<HTMLInputElement>(null);
  const textArea = useRef<HTMLTextAreaElement>(null);
  const endRef = useRef<HTMLDivElement>(null);

  const refreshHealth = useCallback(() => {
    getHealth().then(setHealth).catch(() => setHealth("offline"));
    getSamples().then(setSamples).catch(() => setSamples([]));
    getProviders().then(setProviders);
  }, []);

  const refreshThreads = useCallback(() => {
    listThreads()
      .then((t) => {
        setThreads(t);
        setHistoryError(null);
      })
      .catch(() => setHistoryError("Saved conversations are unavailable while the API is unreachable."));
  }, []);

  useEffect(() => {
    refreshHealth();
    refreshThreads();
    setHistoryOpen(!isNarrow());
  }, [refreshHealth, refreshThreads]);

  useEffect(() => {
    // A new answer is shown from its first line; anything else scrolls to the bottom.
    const last = turns[turns.length - 1];
    if (last?.role === "assistant" && !pending) {
      document.getElementById(last.id)?.scrollIntoView({ behavior: "smooth", block: "start" });
    } else {
      endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [turns, pending]);

  useEffect(() => {
    const el = textArea.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [text]);

  const attachBlob = async (blob: Blob, name: string, rate?: number) => {
    setAttachError(null);
    try {
      const signal = await parseEcg(blob, name);
      setEcg({ blob, name, signal, samplingRate: rate ?? guessSamplingRate(signal.samples) });
    } catch (e) {
      setAttachError(`${name}: ${(e as Error).message}`);
    }
  };

  const onFile = async (f: File | undefined) => {
    if (!f) return;
    if (f.size > 5 * 1024 * 1024) {
      setAttachError(`${f.name} is larger than 5 MB. Export 10 seconds of ECG as .npy or .csv.`);
      return;
    }
    await attachBlob(f, f.name);
    if (fileInput.current) fileInput.current.value = "";
  };

  const openSample = async (s: Sample) => {
    try {
      await attachBlob(await fetchSample(s.file), s.file, s.sampling_rate);
      textArea.current?.focus();
    } catch (e) {
      setAttachError((e as Error).message);
    }
  };

  const applyResponse = (r: ChatResponse) => {
    setThreadId(r.thread_id);
    setEcgFindings(r.ecg_findings);
    setRisk(r.risk_findings);
    setSources(r.sources);
    setHighlight(null);
    if (r.ecg_findings || r.risk_findings || r.sources.length) setSheetFresh(true);
  };

  const run = async (userTurn: TurnData, payload: Parameters<typeof sendMessage>[0], assistantId: string) => {
    const model =
      (payload.provider === "groq" && payload.groqModel) || providers.find((p) => p.id === payload.provider)?.model || "";
    const answeredBy = model ? { provider: payload.provider, model } : null;
    const writing = payload.provider === "groq" ? "Groq is writing an answer" : "Writing an answer";
    setPending({ startedAt: Date.now(), label: payload.ecg ? "Reading the ECG and writing an answer" : writing });
    try {
      const r = await streamMessage(payload, (soFar) => {
        setPending((p) => (p && !p.streaming ? { ...p, streaming: true } : p));
        setTurns((t) => [
          ...t.filter((x) => x.id !== assistantId),
          { id: assistantId, role: "assistant", text: soFar, time: Date.now(), streaming: true, answeredBy },
        ]);
      });
      applyResponse(r);
      setTurns((t) => [...t.filter((x) => x.id !== assistantId), { id: assistantId, role: "assistant", text: r.answer, time: Date.now(), response: r }]);
      refreshThreads();
    } catch (e) {
      setTurns((t) => [
        ...t.filter((x) => x.id !== assistantId),
        { id: assistantId, role: "assistant", text: "", time: Date.now(), error: (e as Error).message },
      ]);
    } finally {
      setPending(null);
    }
  };

  const retryPayloads = useRef<Record<string, Parameters<typeof sendMessage>[0]>>({});

  const send = async () => {
    if (pending) return;
    const message = text.trim() || (ecg ? DEFAULT_ECG_QUESTION : vitals ? DEFAULT_VITALS_QUESTION : "");
    if (!message) return;
    const userTurn: TurnData = { id: newId(), role: "user", text: message, time: Date.now(), ecgName: ecg?.name, vitals };
    const assistantId = newId();
    const payload = {
      message,
      threadId,
      vitals,
      ecg: ecg ? { blob: ecg.blob, name: ecg.name, samplingRate: ecg.samplingRate } : null,
      provider,
      groqModel: provider === "groq" ? groqModel : undefined,
      groqKey: provider === "groq" ? groqKey : undefined,
    };
    retryPayloads.current[assistantId] = payload;
    if (ecg) setShownEcg({ signal: ecg.signal, name: ecg.name, samplingRate: ecg.samplingRate });
    if (vitals) setLastVitals(vitals);
    setTurns((t) => [...t, userTurn]);
    setText("");
    setEcg(null);
    setVitals(null);
    await run(userTurn, payload, assistantId);
  };

  const retry = (assistantId: string) => {
    const payload = retryPayloads.current[assistantId];
    if (!payload || pending) return;
    run(turns.find((t) => t.id === assistantId)!, payload, assistantId);
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      send();
    }
  };

  const reset = () => {
    if (isNarrow()) setHistoryOpen(false);
    setTurns([]);
    setThreadId(null);
    setShownEcg(null);
    setEcgFindings(null);
    setRisk(null);
    setSources([]);
    setEcg(null);
    setVitals(null);
    setText("");
    setSheetFresh(false);
  };

  const openThread = async (id: string) => {
    if (pending || opening) return;
    if (id === threadId) {
      if (isNarrow()) setHistoryOpen(false);
      return;
    }
    setOpening(true);
    try {
      const t = await getThread(id);
      setTurns(turnsFromThread(t));
      setThreadId(t.thread_id);
      setEcgFindings(t.ecg_findings);
      setRisk(t.risk_findings);
      const lastAnswer = [...t.messages].reverse().find((m) => m.role === "assistant");
      setSources(lastAnswer?.sources ?? []);
      setHighlight(null);
      setShownEcg(
        t.ecg_strip
          ? {
              name: t.ecg_strip.name,
              samplingRate: t.ecg_strip.sampling_rate,
              signal: { leads: t.ecg_strip.leads.map((l) => Float32Array.from(l)), samples: t.ecg_strip.leads[0]?.length ?? 0 },
            }
          : null,
      );
      setEcg(null);
      setVitals(null);
      setText("");
      setSheetFresh(false);
      if (isNarrow()) setHistoryOpen(false);
    } catch (e) {
      setHistoryError((e as Error).message);
      refreshThreads();
    } finally {
      setOpening(false);
    }
  };

  const removeThread = async (id: string) => {
    try {
      await deleteThread(id);
      if (id === threadId) reset();
    } catch (e) {
      setHistoryError((e as Error).message);
    }
    refreshThreads();
  };

  const cite = (n: number) => {
    setHighlight(n);
    setSheetOpen(true);
    setSheetShown(true);
  };

  const groq = providers.find((p) => p.id === "groq");
  const groqAvailable = !!groq?.available || groqKey !== ""; // a key in .env or one typed in this tab
  const provider: Provider = groqOn && groqAvailable ? "groq" : "local";

  useEffect(() => {
    try {
      setGroqOn(localStorage.getItem(GROQ_KEY) === "on");
      setGroqModel(localStorage.getItem(GROQ_MODEL_KEY) ?? "");
      setGroqKey(sessionStorage.getItem(GROQ_TAB_KEY) ?? "");
    } catch {
      /* storage blocked: stay local */
    }
  }, []);

  const saveGroqSettings = (model: string, key: string) => {
    setGroqModel(model);
    setGroqKey(key);
    setGroqOpen(false);
    try {
      if (model) localStorage.setItem(GROQ_MODEL_KEY, model);
      else localStorage.removeItem(GROQ_MODEL_KEY);
      if (key) sessionStorage.setItem(GROQ_TAB_KEY, key);
      else sessionStorage.removeItem(GROQ_TAB_KEY);
    } catch {
      /* storage blocked: the settings last until the page is reloaded */
    }
    if (key) toggleGroq(true); // a key was just entered: the user wants Groq
  };

  const toggleGroq = (on: boolean) => {
    setGroqOn(on);
    try {
      localStorage.setItem(GROQ_KEY, on ? "on" : "off");
    } catch {
      /* ignore */
    }
  };

  const canSend = !pending && (text.trim() !== "" || ecg !== null || vitals !== null);
  const offline = health === "offline";
  useEffect(() => {
    const mq = window.matchMedia(SHEET_DRAWER);
    const update = () => setNarrow(mq.matches);
    update();
    mq.addEventListener("change", update);
    return () => mq.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(LAYOUT_KEY) || "{}");
      if (typeof saved.historyWidth === "number") setHistoryWidth(saved.historyWidth);
      if (typeof saved.sheetWidth === "number") setSheetWidth(saved.sheetWidth);
      if (typeof saved.sheetShown === "boolean") setSheetShown(saved.sheetShown);
      if (typeof saved.historyOpen === "boolean") setHistoryOpen(saved.historyOpen && !isNarrow());
    } catch {
      /* storage blocked or invalid: keep the defaults */
    }
    setLayoutLoaded(true);
  }, []);

  useEffect(() => {
    if (!layoutLoaded) return;
    try {
      localStorage.setItem(LAYOUT_KEY, JSON.stringify({ historyWidth, sheetWidth, sheetShown, historyOpen }));
    } catch {
      /* ignore */
    }
  }, [layoutLoaded, historyWidth, sheetWidth, sheetShown, historyOpen]);

  // Narrow screens: the sheet is a drawer. Wide screens: it is a column that can be hidden.
  const sheetVisible = narrow ? sheetOpen : sheetShown;
  const toggleSheet = () => {
    setSheetFresh(false);
    if (narrow) setSheetOpen((o) => !o);
    else setSheetShown((v) => !v);
  };

  const comps = health && health !== "offline" ? health.components : null;
  const status: [string, boolean | undefined][] = [
    ["ECG model", comps?.ecg_model],
    ["Risk model", comps?.risk_model],
    ["Knowledge base", comps?.knowledge_base],
  ];

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <button
            type="button"
            className="icon-btn history-toggle"
            onClick={() => setHistoryOpen((o) => !o)}
            aria-label={historyOpen ? "Hide conversations" : "Show conversations"}
            aria-expanded={historyOpen}
          >
            <PanelLeft size={20} />
          </button>
          <Link href="/" className="brand-home" aria-label="CardioLLM home page">
            <BeatGlyph className="brand-glyph" />
            <span className="brand-name">CardioLLM</span>
          </Link>
        </div>

        <div className="status" aria-live="polite">
          {offline ? (
            <button type="button" className="status-offline" onClick={refreshHealth}>
              API not reachable at {API_URL}. Start it with <code>python -m cardiollm.api</code>, then click to retry.
            </button>
          ) : (
            status.map(([name, ok]) => (
              <span key={name} className={`status-item ${ok ? "is-ok" : ok === false ? "is-off" : ""}`}>
                <span className="dot" aria-hidden="true" />
                {name}
                <span className="visually-hidden">{ok ? " loaded" : " not loaded"}</span>
              </span>
            ))
          )}
        </div>

        <div className="topbar-actions">
          {groq && (
            <label
              className={`model-switch ${provider === "groq" ? "is-on" : ""} ${groqAvailable ? "" : "is-disabled"}`}
              title={
                groqAvailable
                  ? `Off: ${providers.find((p) => p.id === "local")?.model ?? "local model"} on this computer. On: ${groqModel || groq.model} on Groq (faster, needs internet).`
                  : "Groq needs a key: open Groq settings, or set GROQ_API_KEY in .env and restart the API."
              }
            >
              <input
                type="checkbox"
                role="switch"
                checked={provider === "groq"}
                disabled={!groqAvailable || !!pending}
                onChange={(e) => toggleGroq(e.target.checked)}
              />
              <span className="model-switch-track" aria-hidden="true">
                <span className="model-switch-thumb" />
              </span>
              <span className="model-switch-text">
                <Cloud size={15} aria-hidden="true" /> Groq
                <span className="model-switch-sub">{!groqAvailable ? "key not set" : groqModel || "cloud, fast"}</span>
              </span>
            </label>
          )}
          {groq && (
            <button
              type="button"
              className="icon-btn"
              onClick={() => setGroqOpen(true)}
              aria-label="Groq settings: model and API key"
              title="Groq settings: model and API key"
            >
              <Settings2 size={19} />
            </button>
          )}
          <button
            type="button"
            className="icon-btn sheet-toggle"
            onClick={toggleSheet}
            aria-label={sheetVisible ? "Hide patient sheet" : "Show patient sheet"}
            aria-expanded={sheetVisible}
          >
            <PanelRight size={20} />
            {sheetFresh && !sheetVisible && <span className="fresh" aria-label="updated" />}
          </button>
        </div>
      </header>

      <main
        className={`workspace ${historyOpen ? "with-history" : ""} ${sheetShown ? "with-sheet" : ""}`}
        style={{ "--history-w": `${historyWidth}px`, "--sheet-w": `${sheetWidth}px` } as CSSProperties}
      >
        <aside className={`history ${historyOpen ? "is-open" : ""}`} aria-label="Saved conversations">
          <Resizer
            side="left"
            width={historyWidth}
            min={200}
            max={480}
            defaultWidth={HISTORY_W}
            label="Resize the conversation list"
            onChange={setHistoryWidth}
          />
          <History
            threads={threads}
            activeId={threadId}
            busy={!!pending || opening}
            error={historyError}
            onNew={reset}
            onOpen={openThread}
            onDelete={removeThread}
            onClose={() => setHistoryOpen(false)}
          />
        </aside>
        {historyOpen && <div className="scrim scrim-history" onClick={() => setHistoryOpen(false)} aria-hidden="true" />}

        <section className="conversation" aria-label="Conversation">
          <div className="scroll">
            {turns.length === 0 ? (
              <div className="welcome">
                <h1>Ask about your heart, or show it an ECG.</h1>
                <p className="lede">
                  CardioLLM reads 12-lead ECGs and your blood pressure figures, then explains them in plain language with
                  its sources. It is a student research project, not a doctor.
                </p>

                <div className="welcome-group">
                  <h2>Start with a question</h2>
                  <div className="starters">
                    {STARTERS.map((s) => (
                      <button key={s} type="button" className="starter" onClick={() => { setText(s); textArea.current?.focus(); }}>
                        {s}
                      </button>
                    ))}
                  </div>
                </div>

                {samples.length > 0 && (
                  <div className="welcome-group">
                    <h2>Or open a sample ECG from PTB-XL</h2>
                    <div className="samples">
                      {samples.filter((s) => s.file.endsWith(".npy")).map((s) => (
                        <button key={s.file} type="button" className="sample" onClick={() => openSample(s)}>
                          <BeatGlyph className="sample-glyph" />
                          {s.true_label ? labelName(s.true_label) : s.file}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="transcript" aria-live="polite">
                {turns.map((t) => (
                  <Turn
                    key={t.id}
                    turn={t}
                    onCite={cite}
                    onRetry={t.error ? () => retry(t.id) : undefined}
                    onGroqSettings={() => setGroqOpen(true)}
                  />
                ))}
                {pending && !pending.streaming && (
                  <article className="turn turn-assistant">
                    <header className="turn-meta">
                      <span className="turn-who">CardioLLM</span>
                    </header>
                    <div className="turn-body">
                      <MonitorLoader label={pending.label} startedAt={pending.startedAt} />
                    </div>
                  </article>
                )}
              </div>
            )}
            <div ref={endRef} />
          </div>

          <form
            className="composer"
            onSubmit={(e) => {
              e.preventDefault();
              send();
            }}
          >
            {(ecg || vitals || attachError) && (
              <div className="composer-attachments">
                {ecg && (
                  <span className="chip chip-live">
                    <FileHeart size={15} aria-hidden="true" />
                    {ecg.name}
                    <label className="rate">
                      <input
                        type="number"
                        min={50}
                        max={2000}
                        value={ecg.samplingRate}
                        onChange={(e) => setEcg({ ...ecg, samplingRate: Number(e.target.value) || 100 })}
                        aria-label="Sampling rate in hertz"
                      />
                      Hz
                    </label>
                    <button type="button" className="chip-x" onClick={() => setEcg(null)} aria-label="Remove ECG">
                      <X size={14} />
                    </button>
                  </span>
                )}
                {vitals && (
                  <span className="chip chip-live">
                    <Gauge size={15} aria-hidden="true" />
                    <button type="button" className="chip-edit" onClick={() => setVitalsOpen(true)}>
                      {vitals.age} years, {vitals.systolic_bp}/{vitals.diastolic_bp} mmHg
                    </button>
                    <button type="button" className="chip-x" onClick={() => setVitals(null)} aria-label="Remove vitals">
                      <X size={14} />
                    </button>
                  </span>
                )}
                {attachError && (
                  <span className="attach-error" role="alert">
                    {attachError}
                  </span>
                )}
              </div>
            )}

            <div className="composer-box">
              <label className="visually-hidden" htmlFor="message">
                Message
              </label>
              <textarea
                id="message"
                ref={textArea}
                rows={1}
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={onKey}
                placeholder={ecg ? DEFAULT_ECG_QUESTION : vitals ? DEFAULT_VITALS_QUESTION : "Ask a question about heart health"}
              />
              <div className="composer-tools">
                <input
                  ref={fileInput}
                  type="file"
                  accept=".npy,.csv"
                  hidden
                  onChange={(e) => onFile(e.target.files?.[0])}
                />
                <button type="button" className="btn btn-tool" onClick={() => fileInput.current?.click()}>
                  <Paperclip size={16} aria-hidden="true" /> ECG file
                </button>
                <button type="button" className="btn btn-tool" onClick={() => setVitalsOpen(true)}>
                  <Gauge size={16} aria-hidden="true" /> Vitals
                </button>
                <button type="submit" className="btn btn-primary send" disabled={!canSend}>
                  Send <SendHorizontal size={16} aria-hidden="true" />
                </button>
              </div>
            </div>
            {provider === "groq" && (
              <p className="cloud-note">
                <Cloud size={14} aria-hidden="true" /> Groq is on: your messages and findings are sent to Groq&apos;s
                servers. Switch it off to keep everything on this computer.
              </p>
            )}
            <p className="disclaimer">
              Educational project, not a medical device. In an emergency, call your local emergency number.
            </p>
          </form>
        </section>

        <aside className={`sheet ${sheetOpen ? "is-open" : ""}`} aria-label="Patient sheet">
          <Resizer
            side="right"
            width={sheetWidth}
            min={340}
            max={720}
            defaultWidth={SHEET_W}
            label="Resize the patient sheet"
            onChange={setSheetWidth}
          />
          <PatientSheet
            ecg={shownEcg ?? (ecg ? { signal: ecg.signal, name: ecg.name, samplingRate: ecg.samplingRate } : null)}
            ecgFindings={ecgFindings}
            risk={risk}
            sources={sources}
            highlight={highlight}
            onClose={() => setSheetOpen(false)}
          />
        </aside>
        {sheetOpen && <div className="scrim" onClick={() => setSheetOpen(false)} aria-hidden="true" />}
      </main>

      {groq && (
        <GroqSettings
          open={groqOpen}
          envModel={groq.model}
          envKey={groq.available}
          model={groqModel}
          tabKey={groqKey}
          onClose={() => setGroqOpen(false)}
          onSave={saveGroqSettings}
        />
      )}

      <VitalsDialog
        open={vitalsOpen}
        initial={vitals ?? lastVitals}
        onClose={() => setVitalsOpen(false)}
        onSave={(v) => {
          setVitals(v);
          setVitalsOpen(false);
          textArea.current?.focus();
        }}
      />
    </div>
  );
}
