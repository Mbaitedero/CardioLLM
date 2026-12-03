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

export interface ChatResponse {
  thread_id: string;
  answer: string;
  emergency: boolean;
  ecg_findings: EcgFindings | null;
  risk_findings: RiskFindings | null;
  sources: Source[];
  safety_notes: string[];
  disclaimer: string;
}

export interface Health {
  status: string;
  components: { llm: string; ecg_model: boolean; risk_model: boolean; knowledge_base: boolean };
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

export async function sendMessage(args: {
  message: string;
  threadId: string | null;
  vitals: Vitals | null;
  ecg: { blob: Blob; name: string; samplingRate: number } | null;
}): Promise<ChatResponse> {
  let res: Response;
  try {
    if (args.ecg) {
      const form = new FormData();
      form.append("file", args.ecg.blob, args.ecg.name);
      form.append("message", args.message);
      form.append("sampling_rate", String(args.ecg.samplingRate));
      if (args.threadId) form.append("thread_id", args.threadId);
      if (args.vitals) form.append("vitals", JSON.stringify(args.vitals));
      res = await fetch(`${API_URL}/chat/ecg`, { method: "POST", body: form });
    } else {
      res = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: args.message, thread_id: args.threadId, vitals: args.vitals }),
      });
    }
  } catch {
    throw new Error(`Can't reach the CardioLLM API at ${API_URL}. Start it with: python -m cardiollm.api`);
  }
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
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
