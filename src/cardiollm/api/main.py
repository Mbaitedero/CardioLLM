"""FastAPI server for CardioLLM.

Start it from the project root with:   python -m cardiollm.api
Interactive docs (try every endpoint in the browser): http://127.0.0.1:8000/docs

Endpoints
    GET  /health      which components are loaded
    GET  /llm/providers    models the interface can switch between (local, groq) and which are available
    GET  /llm/groq/models  chat models Groq offers, for the Groq settings panel

Groq key and model from the interface: header X-Groq-Key and field groq_model, used for that
message only. The key is never stored, logged or sent back; .env stays the default.
    POST /chat        text message, optional vitals (JSON)
    POST /chat/ecg    text message + ECG file upload (multipart form)
    POST /chat/stream      same as /chat, but the answer arrives piece by piece (NDJSON)
    POST /chat/ecg/stream  same as /chat/ecg, streamed
    GET  /threads     saved conversations, newest first (for the sidebar)
    GET  /threads/{id}     one conversation: messages, findings, ECG strip
    DELETE /threads/{id}   delete one conversation
    GET  /samples     demo ECG files exported by notebook 01 (models/ecg/samples/)
    GET  /samples/{name}   download one demo ECG file
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from ..agent import CardioAssistant, ProviderUnavailable
from ..config import settings
from ..ecg import ECGFormatError, load_ecg_bytes
from .schemas import ChatRequest, ChatResponse, PatientVitals

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
MAX_ECG_BYTES = 5 * 1024 * 1024

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loads models once at startup; conversations are saved in data/conversations.sqlite
    state["assistant"] = CardioAssistant(db_path=settings.chat_db_path)
    yield
    state.clear()


app = FastAPI(title="CardioLLM API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    # The web interface on this machine, whatever port Next.js picked (3000, 3001...).
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)


def _assistant() -> CardioAssistant:
    return state["assistant"]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "components": _assistant().services.status()}


@app.get("/llm/providers")
def llm_providers() -> list[dict]:
    """For the model switch in the interface. Never includes a key or URL."""
    return _assistant().providers()


# Not chat models: speech, text to speech and safety classifiers.
_NOT_CHAT = ("whisper", "tts", "playai", "orpheus", "guard", "distil")


@app.get("/llm/groq/models")
def groq_models(x_groq_key: str | None = Header(None)) -> dict:
    """Chat models Groq offers to this key (the typed one, else GROQ_API_KEY)."""
    key = (x_groq_key or "").strip() or settings.groq_api_key
    if not key:
        raise HTTPException(400, "No Groq key: set GROQ_API_KEY in .env or enter one in Groq settings.")
    try:
        r = httpx.get(f"{settings.groq_base_url.rstrip('/')}/models", headers={"Authorization": f"Bearer {key}"}, timeout=20)
    except httpx.HTTPError as exc:
        raise HTTPException(502, "Could not reach Groq to list its models.") from exc
    if r.status_code in (401, 403):
        raise HTTPException(401, "Groq rejected this API key.")
    if r.status_code >= 400:
        raise HTTPException(502, f"Groq answered with status {r.status_code}.")
    models = [
        {"id": m["id"], "context_window": m.get("context_window")}
        for m in r.json().get("data", [])
        if m.get("active", True) and not any(w in m["id"].lower() for w in _NOT_CHAT)
    ]
    return {"default": settings.groq_model, "models": sorted(models, key=lambda m: m["id"])}


def _check_provider(provider: str, groq_key: str | None = None, groq_model: str | None = None) -> str:
    """Refuse an unknown or unconfigured provider with 400, before anything is saved or streamed."""
    try:
        _assistant().services.llm_for(provider, groq_key, groq_model)
    except ProviderUnavailable as exc:
        raise HTTPException(400, str(exc)) from exc
    return provider


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, x_groq_key: str | None = Header(None)) -> dict:
    vitals = req.vitals.model_dump() if req.vitals else None
    provider = _check_provider(req.provider, x_groq_key, req.groq_model)
    return await run_in_threadpool(
        _assistant().ask, req.thread_id, req.message, vitals,
        provider=provider, groq_key=x_groq_key, groq_model=req.groq_model,
    )


async def _read_ecg_form(file: UploadFile, vitals: str | None):
    data = await file.read()
    if len(data) > MAX_ECG_BYTES:
        raise HTTPException(413, "ECG file too large (max 5 MB).")
    try:
        signal = load_ecg_bytes(data, file.filename or "upload.npy")
    except ECGFormatError as exc:
        raise HTTPException(422, str(exc)) from exc
    vitals_dict = None
    if vitals:
        try:
            vitals_dict = PatientVitals(**json.loads(vitals)).model_dump()
        except (ValueError, ValidationError) as exc:
            raise HTTPException(422, f"Invalid vitals: {exc}") from exc
    return signal, vitals_dict


@app.post("/chat/ecg", response_model=ChatResponse)
async def chat_ecg(
    file: UploadFile = File(..., description=".npy or .csv, 12 leads, millivolts"),
    message: str = Form("Please explain my ECG."),
    thread_id: str | None = Form(None),
    sampling_rate: int = Form(100, description="Samples per second of the uploaded file (PTB-XL: 100 or 500)"),
    vitals: str | None = Form(None, description="Optional PatientVitals as a JSON string"),
    provider: str = Form("local", description="Model for this message: local (default) or groq"),
    groq_model: str | None = Form(None, description="Groq model for this message instead of GROQ_MODEL"),
    x_groq_key: str | None = Header(None),
) -> dict:
    _check_provider(provider, x_groq_key, groq_model)
    signal, vitals_dict = await _read_ecg_form(file, vitals)
    return await run_in_threadpool(
        _assistant().ask, thread_id, message, vitals_dict, signal, sampling_rate, file.filename or "ECG",
        provider, x_groq_key, groq_model,
    )


# Streaming: one JSON object per line (NDJSON). {"type": "token", "text": ...} events while the
# answer is written, then {"type": "done", ...same fields as ChatResponse}. On a CPU the first
# words appear long before the full answer is ready.


def _ndjson(events) -> StreamingResponse:
    def lines():
        try:
            for event in events:
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as exc:  # the HTTP status is already sent, so report the error in the stream
            logging.getLogger(__name__).exception("Streaming failed")
            yield json.dumps({"type": "error", "message": f"The answer could not be completed ({exc})."}) + "\n"

    # A sync generator: Starlette runs it in a thread pool, so the server stays responsive.
    return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, x_groq_key: str | None = Header(None)) -> StreamingResponse:
    vitals = req.vitals.model_dump() if req.vitals else None
    provider = _check_provider(req.provider, x_groq_key, req.groq_model)
    return _ndjson(
        _assistant().ask_stream(
            req.thread_id, req.message, vitals, provider=provider, groq_key=x_groq_key, groq_model=req.groq_model
        )
    )


@app.post("/chat/ecg/stream")
async def chat_ecg_stream(
    file: UploadFile = File(..., description=".npy or .csv, 12 leads, millivolts"),
    message: str = Form("Please explain my ECG."),
    thread_id: str | None = Form(None),
    sampling_rate: int = Form(100, description="Samples per second of the uploaded file (PTB-XL: 100 or 500)"),
    vitals: str | None = Form(None, description="Optional PatientVitals as a JSON string"),
    provider: str = Form("local", description="Model for this message: local (default) or groq"),
    groq_model: str | None = Form(None, description="Groq model for this message instead of GROQ_MODEL"),
    x_groq_key: str | None = Header(None),
) -> StreamingResponse:
    _check_provider(provider, x_groq_key, groq_model)
    signal, vitals_dict = await _read_ecg_form(file, vitals)
    return _ndjson(
        _assistant().ask_stream(
            thread_id, message, vitals_dict, signal, sampling_rate, file.filename or "ECG",
            provider, x_groq_key, groq_model,
        )
    )


@app.get("/threads")
def list_threads() -> list[dict]:
    return _assistant().list_threads()


@app.get("/threads/{thread_id}")
def get_thread(thread_id: str) -> dict:
    thread = _assistant().get_thread(thread_id)
    if thread is None:
        raise HTTPException(404, "Conversation not found.")
    return thread


@app.delete("/threads/{thread_id}", status_code=204)
def delete_thread(thread_id: str) -> None:
    if not _assistant().delete_thread(thread_id):
        raise HTTPException(404, "Conversation not found.")


def _samples_dir():
    return settings.ecg_model_path.parent / "samples"


@app.get("/samples")
def list_samples() -> list[dict]:
    """Demo ECGs with their true PTB-XL label, so the UI can offer one-click examples."""
    folder = _samples_dir()
    manifest = folder / "samples.json"
    if manifest.exists():
        items = json.loads(manifest.read_text(encoding="utf-8"))
        return [{"file": i["file"], "true_label": i.get("true_label", ""), "sampling_rate": 100}
                for i in items if (folder / i["file"]).exists()]
    if not folder.exists():
        return []
    return [{"file": f.name, "true_label": "", "sampling_rate": 100} for f in sorted(folder.glob("*.npy"))]


@app.get("/samples/{name}")
def get_sample(name: str) -> FileResponse:
    allowed = {s["file"] for s in list_samples()} | {f.name for f in _samples_dir().glob("*.csv")}
    if name not in allowed:  # only files from the listing: no path traversal
        raise HTTPException(404, "Unknown sample.")
    return FileResponse(_samples_dir() / name, media_type="application/octet-stream", filename=name)
