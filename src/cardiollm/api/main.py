"""FastAPI server for CardioLLM.

Start it from the project root with:   python -m cardiollm.api
Interactive docs (try every endpoint in the browser): http://127.0.0.1:8000/docs

Endpoints
    GET  /health      which components are loaded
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

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from ..agent import CardioAssistant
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


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> dict:
    vitals = req.vitals.model_dump() if req.vitals else None
    return await run_in_threadpool(_assistant().ask, req.thread_id, req.message, vitals)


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
) -> dict:
    signal, vitals_dict = await _read_ecg_form(file, vitals)
    return await run_in_threadpool(
        _assistant().ask, thread_id, message, vitals_dict, signal, sampling_rate, file.filename or "ECG"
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
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    vitals = req.vitals.model_dump() if req.vitals else None
    return _ndjson(_assistant().ask_stream(req.thread_id, req.message, vitals))


@app.post("/chat/ecg/stream")
async def chat_ecg_stream(
    file: UploadFile = File(..., description=".npy or .csv, 12 leads, millivolts"),
    message: str = Form("Please explain my ECG."),
    thread_id: str | None = Form(None),
    sampling_rate: int = Form(100, description="Samples per second of the uploaded file (PTB-XL: 100 or 500)"),
    vitals: str | None = Form(None, description="Optional PatientVitals as a JSON string"),
) -> StreamingResponse:
    signal, vitals_dict = await _read_ecg_form(file, vitals)
    return _ndjson(_assistant().ask_stream(thread_id, message, vitals_dict, signal, sampling_rate, file.filename or "ECG"))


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
