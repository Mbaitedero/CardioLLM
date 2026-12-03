# API reference

Start the server from the project root:

```bash
python -m cardiollm.api
```

Interactive documentation (try every endpoint from the browser): http://127.0.0.1:8000/docs

## Conversations

Every response contains a `thread_id`. Send it back with the next message to continue the same conversation: the assistant then remembers the chat history and the latest ECG and risk findings. Omit it to start a new conversation. Conversations live in server memory and are lost when the server restarts.

## `GET /health`

```json
{
  "status": "ok",
  "components": {
    "llm": "cardiollm @ http://localhost:11434/v1",
    "ecg_model": true,
    "risk_model": true,
    "knowledge_base": true
  }
}
```

## `POST /chat`

Text message, optionally with vitals. Content type `application/json`.

| Field | Type | Required | Notes |
|---|---|---|---|
| `message` | string | yes | 1 to 4,000 characters |
| `thread_id` | string | no | continue a conversation |
| `vitals` | object | no | see PatientVitals below |

**PatientVitals**

| Field | Type | Allowed values |
|---|---|---|
| `age` | int | 18 to 110 |
| `sex` | string | `female`, `male` |
| `height_cm` | number | 120 to 220 |
| `weight_kg` | number | 30 to 250 |
| `systolic_bp` | int | 70 to 260 |
| `diastolic_bp` | int | 40 to 160 |
| `cholesterol` | string | `normal` (default), `above_normal`, `well_above_normal` |
| `glucose` | string | same as cholesterol |
| `smoker` | bool | default `false` |
| `alcohol` | bool | default `false` |
| `physically_active` | bool | default `true` |

## `POST /chat/ecg`

Message plus an ECG file. Content type `multipart/form-data`.

| Form field | Type | Required | Notes |
|---|---|---|---|
| `file` | file | yes | `.npy` or `.csv`, max 5 MB |
| `message` | string | no | default "Please explain my ECG." |
| `thread_id` | string | no | continue a conversation |
| `sampling_rate` | int | no | samples per second of the file, default 100 |
| `vitals` | string | no | PatientVitals as a JSON string |

**ECG file format:** 12 leads in the standard order `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`, values in millivolts. Shape `(samples, 12)` or `(12, samples)`. CSV: one row per sample, header optional. Any length and sampling rate are accepted: the signal is resampled to 100 Hz and cropped or padded to 10 seconds. Ready-made examples are exported by notebook 01 to `models/ecg/samples/`.

Errors: `422` if the file cannot be read as a 12-lead ECG or the vitals are invalid, `413` if the file is too large.

## `GET /samples` and `GET /samples/{name}`

The demo ECGs exported by notebook 01 (`models/ecg/samples/`), so the interface can offer one-click examples.

```json
[{"file": "AFIB_ecg7221.npy", "true_label": "AFIB", "sampling_rate": 100}]
```

`GET /samples/AFIB_ecg7221.npy` returns the file itself. Only names from the listing are served.

## Response (both chat endpoints)

```json
{
  "thread_id": "3f2c9e...",
  "answer": "The ECG model flagged a pattern compatible with atrial fibrillation [1] ...",
  "emergency": false,
  "ecg_findings": {
    "probabilities": {"NORM": 0.04, "MI": 0.03, "STTC": 0.12, "CD": 0.05, "HYP": 0.02, "AFIB": 0.91},
    "positive_labels": ["AFIB"],
    "summary": "The ECG model flagged: AFIB (91%): Atrial fibrillation: ..."
  },
  "risk_findings": null,
  "sources": [
    {"n": 1, "title": "Atrial fibrillation (AFib)", "source": "CardioLLM seed notes ...", "url": "", "score": 0.82}
  ],
  "safety_notes": [],
  "disclaimer": "CardioLLM is an educational project, not a medical device. ..."
}
```

- `answer`: the assistant's reply. `[n]` refers to `sources[n-1]`.
- `emergency`: `true` when the safety layer detected an emergency; the answer is then the fixed emergency message.
- `ecg_findings`, `risk_findings`: latest results in this conversation (`null` if none yet). If a model is not available they contain `"error": true` and an explanatory `summary`.
- `safety_notes`: warnings to display prominently (doses mentioned, definitive diagnosis).
- `disclaimer`: show it permanently in the UI.

## Python examples

```python
import httpx

BASE = "http://127.0.0.1:8000"

# 1. Upload an ECG
with open("models/ecg/samples/AFIB_ecg12345.npy", "rb") as f:
    r = httpx.post(f"{BASE}/chat/ecg", files={"file": f}, data={"message": "What does my ECG show?"}, timeout=300).json()
print(r["answer"])

# 2. Follow-up in the same conversation
r = httpx.post(f"{BASE}/chat", json={"message": "Is that dangerous?", "thread_id": r["thread_id"]}, timeout=300).json()
print(r["answer"])

# 3. Risk assessment
vitals = {"age": 58, "sex": "male", "height_cm": 172, "weight_kg": 90, "systolic_bp": 148, "diastolic_bp": 92,
          "cholesterol": "above_normal", "smoker": True, "physically_active": False}
r = httpx.post(f"{BASE}/chat", json={"message": "What is my heart risk?", "vitals": vitals}, timeout=300).json()
print(r["risk_findings"]["summary"])
```

Answers can take 10 to 60 seconds on a CPU-only laptop, hence the long timeouts.

## Frontend

The web interface in `frontend/` (Next.js) uses every endpoint above; its typed client is `frontend/lib/api.ts`. CORS allows `http://localhost:3000` by default (`CORS_ORIGINS` in `.env`).
