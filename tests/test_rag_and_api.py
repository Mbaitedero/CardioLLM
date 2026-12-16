import io
import json

import numpy as np
from fastapi.testclient import TestClient

from cardiollm.config import settings
from cardiollm.rag.indexer import load_chunks, parse_front_matter, split_text


def test_split_text_respects_size():
    text = "\n\n".join(["word " * 60] * 20)  # 20 paragraphs of ~300 chars
    chunks = split_text(text, size=900, overlap=150)
    assert len(chunks) > 1 and all(len(c) <= 900 for c in chunks)


def test_front_matter_is_parsed():
    meta, body = parse_front_matter("---\ntitle: AFib\nsource: AHA\nurl:\n---\nBody text")
    assert meta == {"title": "AFib", "source": "AHA", "url": ""} and body == "Body text"


def test_knowledge_base_loads():
    chunks = load_chunks(settings.kb_dir)
    titles = {c.metadata["title"] for c in chunks}
    assert "Atrial Fibrillation" in titles  # MedlinePlus page (scripts/build_knowledge_base.py)
    assert "Cardiovascular emergency warning signs" in titles  # team note
    assert all(c.text.strip() for c in chunks)
    medline = [c for c in chunks if c.metadata["source"].startswith("MedlinePlus")]
    assert medline and all(c.metadata["url"].startswith("https://medlineplus.gov/") for c in medline)


def test_api_endpoints(monkeypatch):
    from cardiollm.api import main
    from tests.test_graph import make_bot

    bot, _ = make_bot()
    monkeypatch.setattr(main, "CardioAssistant", lambda **kw: bot)
    with TestClient(main.app) as client:
        assert client.get("/health").json()["status"] == "ok"

        vitals = {"age": 60, "sex": "male", "height_cm": 175, "weight_kg": 80, "systolic_bp": 140, "diastolic_bp": 90}
        r = client.post("/chat", json={"message": "What is my risk?", "vitals": vitals}).json()
        assert r["risk_findings"]["level"] == "higher"

        buf = io.BytesIO()
        np.save(buf, np.zeros((1000, 12), dtype=np.float32))
        r = client.post(
            "/chat/ecg",
            files={"file": ("ecg.npy", buf.getvalue())},
            data={"message": "Explain", "thread_id": r["thread_id"], "vitals": json.dumps(vitals)},
        )
        assert r.status_code == 200 and r.json()["ecg_findings"]["positive_labels"] == ["AFIB"]

        bad = client.post("/chat/ecg", files={"file": ("ecg.txt", b"nope")}, data={"message": "x"})
        assert bad.status_code == 422


def test_sample_endpoints(monkeypatch, tmp_path):
    from cardiollm.api import main
    from tests.test_graph import make_bot

    samples = tmp_path / "ecg" / "samples"
    samples.mkdir(parents=True)
    np.save(samples / "AFIB_ecg1.npy", np.zeros((1000, 12), dtype=np.float32))
    (samples / "samples.json").write_text(json.dumps([{"file": "AFIB_ecg1.npy", "true_label": "AFIB"}]))
    old = settings.ecg_model_path
    object.__setattr__(settings, "ecg_model_path", tmp_path / "ecg" / "model.pt")
    bot, _ = make_bot()
    monkeypatch.setattr(main, "CardioAssistant", lambda **kw: bot)
    try:
        with TestClient(main.app) as client:
            assert client.get("/samples").json() == [{"file": "AFIB_ecg1.npy", "true_label": "AFIB", "sampling_rate": 100}]
            r = client.get("/samples/AFIB_ecg1.npy")
            assert r.status_code == 200 and np.load(io.BytesIO(r.content)).shape == (1000, 12)
            assert client.get("/samples/..%2F..%2Fsecret.txt").status_code == 404
            assert client.get("/samples/samples.json").status_code == 404
    finally:
        object.__setattr__(settings, "ecg_model_path", old)


def test_cors_allows_local_frontend_on_any_port(monkeypatch):
    from cardiollm.api import main
    from tests.test_graph import make_bot

    bot, _ = make_bot()
    monkeypatch.setattr(main, "CardioAssistant", lambda **kw: bot)
    with TestClient(main.app) as client:
        for origin in ["http://localhost:3000", "http://localhost:3001", "http://127.0.0.1:5173"]:
            r = client.get("/health", headers={"Origin": origin})
            assert r.headers.get("access-control-allow-origin") == origin
        r = client.get("/health", headers={"Origin": "https://evil.example.com"})
        assert "access-control-allow-origin" not in r.headers


def test_search_merges_passages_of_the_same_document(monkeypatch):
    """Two passages of one document become one source; distinct documents fill top_k."""
    import numpy as np

    from cardiollm.rag.retriever import Retriever

    def chunk(file, i, text):
        return {"text": text, "metadata": {"file": file, "chunk": i, "title": file, "source": "S", "url": f"https://x/{file}"}}

    r = Retriever.__new__(Retriever)
    r.top_k = 2
    r.chunks = [chunk("afib.md", 1, "B"), chunk("afib.md", 0, "A"), chunk("hf.md", 0, "C"), chunk("mi.md", 0, "D")]
    monkeypatch.setattr(Retriever, "ready", property(lambda self: True))
    monkeypatch.setattr(Retriever, "scores", lambda self, q: np.array([0.9, 0.8, 0.7, 0.1]))
    out = r.search("atrial fibrillation")
    assert [d["title"] for d in out] == ["afib.md", "hf.md"]
    assert out[0]["text"] == "A\n[...]\nB"  # reading order, merged
    assert out[0]["url"] == "https://x/afib.md"


def test_streaming_endpoints(monkeypatch):
    from cardiollm.api import main
    from tests.test_graph import make_bot

    bot, _ = make_bot()
    monkeypatch.setattr(main, "CardioAssistant", lambda **kw: bot)
    with TestClient(main.app) as client:
        r = client.post("/chat/stream", json={"message": "What is AFib?"})
        assert r.status_code == 200 and r.headers["content-type"].startswith("application/x-ndjson")
        events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
        assert events[-1]["type"] == "done" and events[-1]["answer"]
        assert any(e["type"] == "token" for e in events)

        buf = io.BytesIO()
        np.save(buf, np.zeros((1000, 12), dtype=np.float32))
        r = client.post("/chat/ecg/stream", files={"file": ("ecg.npy", buf.getvalue())},
                        data={"message": "Explain", "thread_id": events[-1]["thread_id"]})
        last = json.loads(r.text.strip().splitlines()[-1])
        assert last["type"] == "done" and last["ecg_findings"]["positive_labels"] == ["AFIB"]
        assert client.post("/chat/ecg/stream", files={"file": ("ecg.txt", b"nope")}, data={"message": "x"}).status_code == 422


def test_model_switch_endpoints(monkeypatch):
    from cardiollm.api import main
    from tests.test_graph import make_bot, make_bot_with_cloud

    bot, _ = make_bot()  # no Groq key
    monkeypatch.setattr(main, "CardioAssistant", lambda **kw: bot)
    with TestClient(main.app) as client:
        providers = client.get("/llm/providers").json()
        assert {p["id"]: p["available"] for p in providers} == {"local": True, "groq": False}
        assert client.get("/health").json()["components"]["groq"] is False
        r = client.post("/chat", json={"message": "Hi", "provider": "groq"})
        assert r.status_code == 400 and "GROQ_API_KEY" in r.json()["detail"]
        assert client.post("/chat/stream", json={"message": "Hi", "provider": "groq"}).status_code == 400
        assert client.post("/chat", json={"message": "Hi", "provider": "other"}).status_code == 422
        buf = io.BytesIO()
        np.save(buf, np.zeros((1000, 12), dtype=np.float32))
        r = client.post("/chat/ecg/stream", files={"file": ("ecg.npy", buf.getvalue())},
                        data={"message": "Explain", "provider": "groq"})
        assert r.status_code == 400
        assert client.post("/chat", json={"message": "Hi"}).json()["answered_by"]["provider"] == "local"

    bot, services = make_bot_with_cloud()
    monkeypatch.setattr(main, "CardioAssistant", lambda **kw: bot)
    with TestClient(main.app) as client:
        assert {p["id"]: p["available"] for p in client.get("/llm/providers").json()}["groq"] is True
        r = client.post("/chat/stream", json={"message": "What is AFib?", "provider": "groq"})
        done = json.loads(r.text.strip().splitlines()[-1])
        assert done["type"] == "done" and done["answered_by"] == {"provider": "groq", "model": "openai/gpt-oss-120b"}
        buf = io.BytesIO()
        np.save(buf, np.zeros((1000, 12), dtype=np.float32))
        r = client.post("/chat/ecg", files={"file": ("ecg.npy", buf.getvalue())},
                        data={"message": "Explain", "thread_id": done["thread_id"], "provider": "groq"})
        assert r.status_code == 200 and r.json()["answered_by"]["provider"] == "groq"
        assert len(services.cloud_llm.calls) == 2 and services.llm.calls == []


def test_groq_settings_endpoints(monkeypatch):
    import dataclasses

    import httpx

    from cardiollm.agent import services as services_module
    from cardiollm.api import main
    from tests.test_graph import _fake_groq_llm, make_bot

    made = []
    monkeypatch.setattr(services_module, "groq_llm", _fake_groq_llm(made))
    bot, _ = make_bot()  # no .env key
    monkeypatch.setattr(main, "CardioAssistant", lambda **kw: bot)
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, groq_api_key=""))
    monkeypatch.setattr(services_module, "settings", main.settings)

    seen = {}

    def fake_get(url, headers=None, timeout=None):
        seen["auth"] = headers["Authorization"]
        if headers["Authorization"] == "Bearer gsk_bad":
            return httpx.Response(401, json={}, request=httpx.Request("GET", url))
        data = [{"id": "openai/gpt-oss-120b", "active": True}, {"id": "whisper-large-v3", "active": True},
                {"id": "llama-3.3-70b-versatile", "active": True}, {"id": "old-model", "active": False}]
        return httpx.Response(200, json={"data": data}, request=httpx.Request("GET", url))

    monkeypatch.setattr(main.httpx, "get", fake_get)
    with TestClient(main.app) as client:
        r = client.get("/llm/groq/models", headers={"X-Groq-Key": "gsk_typed"})
        assert [m["id"] for m in r.json()["models"]] == ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]
        assert seen["auth"] == "Bearer gsk_typed"
        assert client.get("/llm/groq/models", headers={"X-Groq-Key": "gsk_bad"}).status_code == 401

        body = {"message": "What is AFib?", "provider": "groq", "groq_model": "llama-3.3-70b-versatile"}
        assert client.post("/chat/stream", json=body).status_code == 400  # no key anywhere
        r = client.post("/chat/stream", json=body, headers={"X-Groq-Key": "gsk_typed"})
        done = json.loads(r.text.strip().splitlines()[-1])
        assert done["answered_by"] == {"provider": "groq", "model": "llama-3.3-70b-versatile"}
        assert "gsk_typed" not in r.text and made[-1].api_key == "gsk_typed"
        buf = io.BytesIO()
        np.save(buf, np.zeros((1000, 12), dtype=np.float32))
        r = client.post("/chat/ecg", files={"file": ("ecg.npy", buf.getvalue())},
                        data={"message": "Explain", "provider": "groq", "groq_model": "openai/gpt-oss-20b"},
                        headers={"X-Groq-Key": "gsk_typed"})
        assert r.status_code == 200 and r.json()["answered_by"]["model"] == "openai/gpt-oss-20b"
        assert "gsk_typed" not in json.dumps(client.get(f"/threads/{done['thread_id']}").json())
