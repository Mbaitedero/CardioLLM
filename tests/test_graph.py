"""End-to-end tests of the LangGraph flow with fake models (no GPU, no Ollama needed)."""

import numpy as np

from cardiollm.agent import CardioAssistant, Services
from cardiollm.ecg.inference import ECGFindings
from cardiollm.risk.inference import RiskFindings


class FakeLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return "These findings are compatible with atrial fibrillation [1]."


class FakeECG:
    def predict(self, signal, sampling_rate):
        assert signal.shape == (1000, 12)
        return ECGFindings({"AFIB": 0.91, "NORM": 0.05}, ["AFIB"], "The ECG model flagged: AFIB (91%)")


class FakeRisk:
    def predict(self, vitals):
        return RiskFindings(0.7, "higher", ["smoking"], "Risk model score: 70% (higher).")


class FakeRetriever:
    ready = True

    def __init__(self):
        self.queries = []

    def search(self, query):
        self.queries.append(query)
        return [{"text": "AFib raises stroke risk.", "title": "Atrial fibrillation", "source": "seed", "url": "", "score": 0.8}]


def make_bot():
    services = Services(llm=FakeLLM(), ecg=FakeECG(), risk=FakeRisk(), retriever=FakeRetriever())
    return CardioAssistant(services=services), services


def test_ecg_turn_then_follow_up_keeps_findings():
    bot, services = make_bot()
    r1 = bot.ask("t1", "What does my ECG show?", ecg_signal=np.zeros((1000, 12)), sampling_rate=100)
    assert r1["ecg_findings"]["positive_labels"] == ["AFIB"]
    assert r1["sources"][0]["title"] == "Atrial fibrillation"
    assert "Atrial fibrillation" in services.retriever.queries[0]  # label added to the search query

    r2 = bot.ask("t1", "Is that dangerous?")
    assert r2["ecg_findings"]["positive_labels"] == ["AFIB"]  # remembered across turns
    last_call = services.llm.calls[-1]
    assert "AFIB" in last_call[0]["content"]  # findings in the system prompt
    assert [m["role"] for m in last_call[1:]] == ["user", "assistant", "user"]  # history kept


def test_vitals_are_scored():
    bot, _ = make_bot()
    r = bot.ask(None, "What is my risk?", vitals={"age": 60})
    assert r["risk_findings"]["level"] == "higher"
    assert r["thread_id"]


def test_emergency_skips_the_llm():
    bot, services = make_bot()
    r = bot.ask("t2", "I have severe chest pain right now")
    assert r["emergency"] is True
    assert "emergency" in r["answer"].lower()
    assert services.llm.calls == []


def test_missing_models_degrade_gracefully():
    bot = CardioAssistant(services=Services(llm=FakeLLM()))
    r = bot.ask("t3", "Explain this", ecg_signal=np.zeros((1000, 12)))
    assert r["ecg_findings"]["error"] is True
    assert r["answer"]
