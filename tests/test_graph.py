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


class StreamingDoseLLM:
    """Writes an answer that contains a dose, in small pieces, like a real streaming model."""

    answer = "AFib can be treated with blood thinners [1].\nSome people take aspirin 81 mg daily. Ask your doctor."

    def __init__(self):
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return self.answer

    def stream(self, messages):
        self.calls.append(messages)
        for i in range(0, len(self.answer), 4):
            yield self.answer[i:i + 4]


def test_stream_sends_guarded_tokens_then_done():
    services = Services(llm=StreamingDoseLLM(), ecg=FakeECG(), risk=FakeRisk(), retriever=FakeRetriever())
    bot = CardioAssistant(services=services)
    events = list(bot.ask_stream("s1", "How is AFib treated?"))
    tokens = [e["text"] for e in events if e["type"] == "token"]
    done = events[-1]
    assert done["type"] == "done" and len(tokens) >= 2
    assert "81 mg" not in "".join(tokens)  # the dose never reaches the screen
    assert "".join(tokens) == done["answer"]
    assert "[dose removed]" in done["answer"] and done["doses_removed"] == 1
    assert done["sources"][0]["title"] == "Atrial fibrillation"
    saved = bot.get_thread("s1")["messages"][-1]["text"]
    assert "81 mg" not in saved  # a reopened conversation shows the guarded answer


def test_non_streamed_answer_is_guarded_too():
    services = Services(llm=StreamingDoseLLM(), retriever=FakeRetriever())
    r = CardioAssistant(services=services).ask("s2", "How is AFib treated?")
    assert "81 mg" not in r["answer"] and r["doses_removed"] == 1


def test_stream_falls_back_when_the_llm_cannot_stream():
    bot, _ = make_bot()  # FakeLLM has chat() only
    events = list(bot.ask_stream("s3", "What is AFib?"))
    assert events[-1]["type"] == "done"
    assert "".join(e["text"] for e in events if e["type"] == "token") == events[-1]["answer"]


def test_stream_emergency_has_no_llm_call():
    bot, services = make_bot()
    events = list(bot.ask_stream("s4", "I have severe chest pain right now"))
    assert events[-1]["emergency"] is True and services.llm.calls == []
