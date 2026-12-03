"""Saved conversations: persistence, reopening with findings and ECG strip, deletion, API endpoints."""

import numpy as np
from fastapi.testclient import TestClient

from cardiollm.agent import CardioAssistant, Services
from tests.test_graph import FakeECG, FakeLLM, FakeRetriever, FakeRisk


def services():
    return Services(llm=FakeLLM(), ecg=FakeECG(), risk=FakeRisk(), retriever=FakeRetriever())


def test_conversations_survive_a_restart(tmp_path):
    db = tmp_path / "conv.sqlite"
    bot = CardioAssistant(services=services(), db_path=db)
    bot.ask("a", "What does my ECG show?", ecg_signal=np.zeros((1000, 12)), ecg_name="AFIB_1.npy")
    bot.ask("a", "Is that dangerous?")
    bot.ask("b", "What is a normal heart rate?")

    restarted = CardioAssistant(services=services(), db_path=db)  # new process, same file
    threads = restarted.list_threads()
    assert [t["thread_id"] for t in threads] == ["b", "a"]  # newest first
    assert threads[1]["title"] == "AFIB_1.npy: What does my ECG show?"  # first message, with the ECG file name

    t = restarted.get_thread("a")
    assert [m["role"] for m in t["messages"]] == ["user", "assistant", "user", "assistant"]
    assert t["messages"][0]["ecg_name"] == "AFIB_1.npy"
    assert t["messages"][1]["sources"][0]["title"] == "Atrial fibrillation"
    assert t["ecg_findings"]["positive_labels"] == ["AFIB"]
    assert t["ecg_strip"]["name"] == "AFIB_1.npy" and len(t["ecg_strip"]["leads"]) == 12
    assert len(t["ecg_strip"]["leads"][0]) == 1000

    # the restarted assistant still has the history in its prompt
    restarted.ask("a", "And what should I ask my doctor?")
    last_call = restarted.services.llm.calls[-1]
    assert [m["role"] for m in last_call[1:]] == ["user", "assistant", "user", "assistant", "user"]


def test_emergency_turn_is_saved_with_its_flag():
    bot = CardioAssistant(services=services())
    bot.ask("e", "I have crushing chest pain right now")
    msgs = bot.get_thread("e")["messages"]
    assert msgs[1]["emergency"] is True and msgs[1]["sources"] == []


def test_delete(tmp_path):
    bot = CardioAssistant(services=services(), db_path=tmp_path / "c.sqlite")
    bot.ask("x", "hello")
    assert bot.delete_thread("x") is True
    assert bot.get_thread("x") is None and bot.list_threads() == []
    assert bot.delete_thread("x") is False


def test_thread_endpoints(monkeypatch, tmp_path):
    from cardiollm.api import main

    bot = CardioAssistant(services=services(), db_path=tmp_path / "c.sqlite")
    monkeypatch.setattr(main, "CardioAssistant", lambda **kw: bot)
    with TestClient(main.app) as client:
        tid = client.post("/chat", json={"message": "What is AFib?"}).json()["thread_id"]
        assert client.get("/threads").json()[0]["thread_id"] == tid
        assert client.get(f"/threads/{tid}").json()["messages"][0]["text"] == "What is AFib?"
        assert client.delete(f"/threads/{tid}").status_code == 204
        assert client.get(f"/threads/{tid}").status_code == 404
        assert client.delete(f"/threads/{tid}").status_code == 404
