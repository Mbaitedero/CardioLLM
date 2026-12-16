# API reference

Start the server from the project root:

```bash
python -m cardiollm.api
```

Interactive documentation (try every endpoint from the browser): http://127.0.0.1:8000/docs

## Conversations

Every response contains a `thread_id`. Send it back with the next message to continue the same conversation: the assistant then remembers the chat history and the latest ECG and risk findings. Omit it to start a new conversation. Conversations are saved in `data/conversations.sqlite` on the machine running the API, so they survive restarts; list, reopen and delete them with the `/threads` endpoints below.

## `GET /health`

```json
{
  "status": "ok",
  "components": {
    "llm": "qwen3.5:4b @ http://localhost:11434/v1",
    "groq": true,
    "ecg_model": true,
    "risk_model": true,
    "knowledge_base": true
  }
}
```

`groq` is `true` when `GROQ_API_KEY` is set, so the interface's Groq switch can be used.

## `GET /llm/providers`

The models the interface's switch can choose from. No key or URL is ever included.

```json
[
  {"id": "local", "label": "Local", "model": "qwen3.5:4b", "available": true, "cloud": false},
  {"id": "groq", "label": "Groq", "model": "openai/gpt-oss-120b", "available": true, "cloud": true}
]
```

`available` is `false` for Groq when `GROQ_API_KEY` is not set. `cloud` is `true` when messages leave the machine.

## `GET /llm/groq/models`

Chat models Groq offers, for the Groq settings panel. Uses the key in the optional `X-Groq-Key` header, else `GROQ_API_KEY`. Speech and safety-classifier models are left out.

```json
{"default": "openai/gpt-oss-120b", "models": [{"id": "llama-3.3-70b-versatile", "context_window": 131072}, {"id": "openai/gpt-oss-120b", "context_window": 131072}]}
```

Errors: `400` no key anywhere, `401` Groq rejected the key, `502` Groq could not be reached.

## Groq key and model from the interface

`.env` stays the default. For one message, the interface can send another Groq model (`groq_model`, in the body or form) and another key (header `X-Groq-Key`), for example after a rate limit. The API uses them for that message only: the key is never written to the conversation database, never logged and never returned.

## `POST /chat`

Text message, optionally with vitals. Content type `application/json`.

| Field | Type | Required | Notes |
|---|---|---|---|
| `message` | string | yes | 1 to 4,000 characters |
| `thread_id` | string | no | continue a conversation |
| `vitals` | object | no | see PatientVitals below |
| `provider` | string | no | `local` (default) or `groq`: which model answers this message. `groq` returns 400 when there is no key (`.env` or `X-Groq-Key`) |
| `groq_model` | string | no | with `groq`: model for this message instead of `GROQ_MODEL` |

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
| `provider` | string | no | `local` (default) or `groq`, as in `/chat` |
| `groq_model` | string | no | as in `/chat` |

**ECG file format:** 12 leads in the standard order `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`, values in millivolts. Shape `(samples, 12)` or `(12, samples)`. CSV: one row per sample, header optional. Any length and sampling rate are accepted: the signal is resampled to 100 Hz and cropped or padded to 10 seconds. Ready-made examples are exported by notebook 01 to `models/ecg/samples/`.

Errors: `422` if the file cannot be read as a 12-lead ECG or the vitals are invalid, `413` if the file is too large.

## `POST /chat/stream` and `POST /chat/ecg/stream`

Same requests as `/chat` and `/chat/ecg`, but the answer arrives while the model writes it. The web interface uses these, so the first words appear after a few seconds even with a local model on a CPU. The response (`application/x-ndjson`) has one JSON object per line:

```
{"type": "token", "text": "Atrial fibrillation is an irregular heartbeat [1].\n\n"}
{"type": "token", "text": "Some people take aspirin [dose removed] daily, ..."}
{"type": "done", "thread_id": "3f2c9e...", "answer": "...", "emergency": false, ...}
```

- `token` events carry finished sentences that have already been through the dose guard (see SAFETY.md), so they are safe to display at once. Joined together they equal the final `answer`.
- The last event is `done`, with exactly the same fields as the normal response below.
- If something fails after the stream has started, the last event is `{"type": "error", "message": "..."}` instead.
- An emergency message has no `token` events: `done` arrives at once.

## `GET /threads`

Saved conversations, most recently updated first. The title is the first message (prefixed with the ECG file name when one was attached).

```json
[{"thread_id": "3f2c9e...", "title": "AFIB_ecg7221.npy: Please explain my ECG.", "created_at": "2026-12-03T13:41:02.123456+00:00", "updated_at": "2026-12-03T13:42:10.654321+00:00"}]
```

## `GET /threads/{thread_id}`

Everything needed to reopen a conversation: the same fields as above, plus

| Field | Content |
|---|---|
| `messages` | `[{role, text, time, ecg_name?, vitals?}]` for the user, `[{role, text, time, emergency, sources, safety_notes}]` for the assistant |
| `ecg_findings`, `risk_findings` | latest results in this conversation, or `null` |
| `ecg_strip` | the last uploaded ECG resampled to 100 Hz: `{name, sampling_rate: 100, leads: [12 lists of 1000 values in mV]}`, or `null` |
| `disclaimer` | as in chat responses |

`404` if the conversation does not exist.

## `DELETE /threads/{thread_id}`

Deletes the conversation and its saved state. `204` on success, `404` if it does not exist.

## `GET /samples` and `GET /samples/{name}`

The demo ECGs exported by notebook 01 (`models/ecg/samples/`), so the interface can offer one-click examples.

```json
[{"file": "AFIB_ecg7221.npy", "true_label": "AFIB", "sampling_rate": 100}]
```

`GET /samples/AFIB_ecg7221.npy` returns the file itself. Only names from the listing are served.

## Response (all chat endpoints)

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
    {"n": 1, "title": "Atrial Fibrillation", "source": "MedlinePlus, U.S. National Library of Medicine", "url": "https://medlineplus.gov/atrialfibrillation.html", "score": 0.82}
  ],
  "safety_notes": [],
  "doses_removed": 0,
  "answered_by": {"provider": "local", "model": "qwen3.5:4b"},
  "llm_error": null,
  "disclaimer": "CardioLLM is an educational project, not a medical device. ..."
}
```

- `answer`: the assistant's reply. `[n]` refers to `sources[n-1]`.
- `emergency`: `true` when the safety layer detected an emergency; the answer is then the fixed emergency message.
- `ecg_findings`, `risk_findings`: latest results in this conversation (`null` if none yet). If a model is not available they contain `"error": true` and an explanatory `summary`.
- `safety_notes`: warnings to display prominently (medication amounts removed, definitive diagnosis).
- `doses_removed`: how many medication amounts the output guard removed from this answer (shown as "[dose removed]").
- `answered_by`: which model wrote this answer (`null` for the fixed emergency message). Saved with the conversation, so `GET /threads/{id}` returns it for every answer.
- `llm_error`: `null`, or why the model gave no real answer: `rate_limit` (Groq's limit for that model), `key_rejected` (Groq refused the key) or `unavailable`. The answer then explains what to do.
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
