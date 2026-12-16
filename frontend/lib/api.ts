// Typed client for the CardioLLM FastAPI server (see docs/API.md in the project root).

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

export type Level = "normal" | "above_normal" | "well_above_normal";

export interface Vitals {
  age: number;
  sex: "female" | "male";
  height_cm: number;
  weight_kg: number;
  systolic_bp: number;
  diastolic_bp: number;
  cholesterol: Level;
  glucose: Level;
  smoker: boolean;
  alcohol: boolean;
  physically_active: boolean;
}

export interface EcgFindings {
  probabilities?: Record<string, number>;
  positive_labels?: string[];
  summary: string;
  error?: boolean;
}

export interface RiskFindings {
  probability?: number;
  level?: "lower" | "moderate" | "higher";
  risk_factors?: string[];
  summary: string;
  error?: boolean;
}

export interface Source {
  n: number;
  title: string;
  source: string;
  url: string;
  score?: number | null;
}

/** Which model writes the answers: the local one (default) or Groq, switched in the top bar. */
export type Provider = "local" | "groq";

export interface ProviderInfo {
  id: Provider;
  label: string;
  model: string;
  available: boolean; // Groq: only when GROQ_API_KEY is set on the server
  cloud: boolean; // true when the conversation leaves this computer
}

export interface AnsweredBy {
  provider: Provider;
  model: string;
}

export interface ChatResponse {
  thread_id: string;
  answer: string;
  emergency: boolean;
  ecg_findings: EcgFindings | null;
  risk_findings: RiskFindings | null;
  sources: Source[];
  safety_notes: string[];
  doses_removed?: number;
  answered_by?: AnsweredBy | null; // null for the fixed emergency message
  llm_error?: "rate_limit" | "key_rejected" | "unavailable" | null; // the model failed for this answer
  disclaimer: string;
}

export interface Health {
  status: string;
  components: { llm: string; groq?: boolean; ecg_model: boolean; risk_model: boolean; knowledge_base: boolean };
}

export interface Sample {
  file: string;
  true_label: string;
  sampling_rate: number;
}

async function readError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d: { msg: string }) => d.msg).join("; ");
  } catch {
    /* not JSON */
  }
  return `The API answered with status ${res.status}.`;
}

export async function getHealth(): Promise<Health> {
  const res = await fetch(`${API_URL}/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
}

/** Models the top bar switch can choose from. An older API without the switch gives []. */
export async function getProviders(): Promise<ProviderInfo[]> {
  try {
    const res = await fetch(`${API_URL}/llm/providers`, { cache: "no-store" });
    return res.ok ? res.json() : [];
  } catch {
    return [];
  }
}

export interface GroqModel {
  id: string;
  context_window?: number | null;
}

/** Chat models Groq offers to this key (the typed one, else the .env key on the server). */
export async function getGroqModels(key: string): Promise<{ default: string; models: GroqModel[] }> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/llm/groq/models`, { cache: "no-store", headers: key ? { "X-Groq-Key": key } : {} });
  } catch {
    throw new Error("Can't reach the CardioLLM API.");
  }
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
}

export async function getSamples(): Promise<Sample[]> {
  const res = await fetch(`${API_URL}/samples`, { cache: "no-store" });
  if (!res.ok) return [];
  return res.json();
}

export async function fetchSample(file: string): Promise<Blob> {
  const res = await fetch(`${API_URL}/samples/${encodeURIComponent(file)}`);
  if (!res.ok) throw new Error(await readError(res));
  return res.blob();
}

export interface ChatArgs {
  message: string;
  threadId: string | null;
  vitals: Vitals | null;
  ecg: { blob: Blob; name: string; samplingRate: number } | null;
  provider: Provider;
  groqModel?: string; // Groq settings: another model for this message ("" or missing = .env)
  groqKey?: string; // Groq settings: key from this tab, sent as a header, never stored by the API
}

async function postChat(args: ChatArgs, stream: boolean): Promise<Response> {
  const suffix = stream ? "/stream" : "";
  const groq = args.provider === "groq";
  const keyHeader: Record<string, string> = groq && args.groqKey ? { "X-Groq-Key": args.groqKey } : {};
  const groqModel = groq && args.groqModel ? args.groqModel : undefined;
  try {
    if (args.ecg) {
      const form = new FormData();
      form.append("file", args.ecg.blob, args.ecg.name);
      form.append("message", args.message);
      form.append("sampling_rate", String(args.ecg.samplingRate));
      if (args.threadId) form.append("thread_id", args.threadId);
      if (args.vitals) form.append("vitals", JSON.stringify(args.vitals));
      form.append("provider", args.provider);
      if (groqModel) form.append("groq_model", groqModel);
      return await fetch(`${API_URL}/chat/ecg${suffix}`, { method: "POST", body: form, headers: keyHeader });
    }
    return await fetch(`${API_URL}/chat${suffix}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...keyHeader },
      body: JSON.stringify({
        message: args.message,
        thread_id: args.threadId,
        vitals: args.vitals,
        provider: args.provider,
        groq_model: groqModel,
      }),
    });
  } catch {
    throw new Error(`Can't reach the CardioLLM API at ${API_URL}. Start it with: python -m cardiollm.api`);
  }
}

export async function sendMessage(args: ChatArgs): Promise<ChatResponse> {
  const res = await postChat(args, false);
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
}

type StreamEvent =
  | { type: "token"; text: string }
  | ({ type: "done" } & ChatResponse)
  | { type: "error"; message: string };

/**
 * Like sendMessage, but calls onText with the answer written so far while the model writes it
 * (one JSON object per line from /chat/stream). The text has already been through the dose
 * guard on the server. Resolves with the final response, exactly as sendMessage would.
 */
export async function streamMessage(args: ChatArgs, onText: (soFar: string) => void): Promise<ChatResponse> {
  const res = await postChat(args, true);
  if (res.status === 404 || res.status === 405) return sendMessage(args); // older API without streaming
  if (!res.ok) throw new Error(await readError(res));

  let text = "";
  let final: ChatResponse | null = null;
  const handle = (line: string) => {
    if (!line.trim()) return;
    const ev = JSON.parse(line) as StreamEvent;
    if (ev.type === "token") {
      text += ev.text;
      onText(text);
    } else if (ev.type === "done") {
      const { type: _type, ...response } = ev;
      final = response;
    } else if (ev.type === "error") {
      throw new Error(ev.message);
    }
  };

  if (!res.body) {
    (await res.text()).split("\n").forEach(handle);
  } else {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      lines.forEach(handle);
      if (done) break;
    }
    handle(buffer);
  }
  if (!final) throw new Error("The answer stopped before it was complete. Please try again.");
  return final;
}

// Saved conversations (ChatGPT-style sidebar)

export interface ThreadSummary {
  thread_id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ThreadMessage {
  role: "user" | "assistant";
  text: string;
  time: string | null;
  ecg_name?: string | null;
  vitals?: Vitals | null;
  emergency?: boolean;
  sources?: Source[];
  safety_notes?: string[];
  answered_by?: AnsweredBy | null;
}

export interface ThreadDetail extends ThreadSummary {
  messages: ThreadMessage[];
  ecg_findings: EcgFindings | null;
  risk_findings: RiskFindings | null;
  ecg_strip: { name: string; sampling_rate: number; leads: number[][] } | null;
  disclaimer: string;
}

export async function listThreads(): Promise<ThreadSummary[]> {
  const res = await fetch(`${API_URL}/threads`, { cache: "no-store" });
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
}

export async function getThread(id: string): Promise<ThreadDetail> {
  const res = await fetch(`${API_URL}/threads/${encodeURIComponent(id)}`, { cache: "no-store" });
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
}

export async function deleteThread(id: string): Promise<void> {
  const res = await fetch(`${API_URL}/threads/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (!res.ok && res.status !== 404) throw new Error(await readError(res));
}
