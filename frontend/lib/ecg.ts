// Read 12-lead ECG files in the browser so the strip can be drawn before the server answers.
// Same formats the API accepts: .npy (float32/float64, shape (samples, 12) or (12, samples))
// and .csv (one row per sample, 12 columns, header optional). Values in millivolts.

export const LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];

export interface EcgSignal {
  leads: Float32Array[]; // 12 arrays, one per lead
  samples: number;
}

function toLeads(values: ArrayLike<number>, rows: number, cols: number, fortran: boolean): EcgSignal {
  // Normalise any layout to 12 lead arrays.
  const at = (r: number, c: number) => (fortran ? values[c * rows + r] : values[r * cols + c]);
  if (cols === 12) {
    const leads = Array.from({ length: 12 }, (_, c) => Float32Array.from({ length: rows }, (_, r) => at(r, c)));
    return { leads, samples: rows };
  }
  if (rows === 12) {
    const leads = Array.from({ length: 12 }, (_, r) => Float32Array.from({ length: cols }, (_, c) => at(r, c)));
    return { leads, samples: cols };
  }
  throw new Error(`Expected 12 leads, got an array of shape (${rows}, ${cols}).`);
}

function parseNpy(buf: ArrayBuffer): EcgSignal {
  const bytes = new Uint8Array(buf);
  if (bytes[0] !== 0x93 || String.fromCharCode(...bytes.slice(1, 6)) !== "NUMPY") throw new Error("Not a .npy file.");
  const major = bytes[6];
  const view = new DataView(buf);
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const offset = (major === 1 ? 10 : 12) + headerLen;
  const header = new TextDecoder().decode(bytes.slice(major === 1 ? 10 : 12, offset));
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  const fortran = /'fortran_order':\s*True/.test(header);
  const shape = /'shape':\s*\(([^)]*)\)/.exec(header)?.[1].split(",").map((s) => s.trim()).filter(Boolean).map(Number);
  if (!shape || shape.length !== 2) throw new Error("The .npy file must hold a 2D array.");
  const data = buf.slice(offset);
  let values: ArrayLike<number>;
  if (descr === "<f4") values = new Float32Array(data);
  else if (descr === "<f8") values = new Float64Array(data);
  else if (descr === "<f2") throw new Error("float16 .npy files are not supported; save as float32.");
  else throw new Error(`Unsupported .npy data type ${descr}.`);
  return toLeads(values, shape[0], shape[1], fortran);
}

function parseCsv(text: string): EcgSignal {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length && /[a-zA-Z]/.test(lines[0])) lines.shift();
  const rows = lines.map((l) => l.split(",").map(Number));
  const cols = rows[0]?.length ?? 0;
  if (rows.some((r) => r.length !== cols || r.some(Number.isNaN))) throw new Error("The CSV must contain only numbers, 12 per row.");
  return toLeads(rows.flat(), rows.length, cols, false);
}

export async function parseEcg(blob: Blob, name: string): Promise<EcgSignal> {
  if (name.toLowerCase().endsWith(".npy")) return parseNpy(await blob.arrayBuffer());
  if (name.toLowerCase().endsWith(".csv")) return parseCsv(await blob.text());
  throw new Error("Use a .npy or .csv file.");
}

/** Best guess of the sampling rate from the length, assuming a 10 second recording. */
export function guessSamplingRate(samples: number): number {
  const candidates = [100, 250, 360, 500, 1000];
  return candidates.reduce((best, r) => (Math.abs(samples / r - 10) < Math.abs(samples / best - 10) ? r : best), 100);
}
