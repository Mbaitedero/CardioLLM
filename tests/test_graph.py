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


# Model switch: the interface can send one message to Groq and the next to the local model.


class FakeCloudLLM(FakeLLM):
    model = "openai/gpt-oss-120b"

    def chat(self, messages):
        self.calls.append(messages)
        return "Answer from the hosted model [1]."


def make_bot_with_cloud():
    services = Services(llm=FakeLLM(), retriever=FakeRetriever(), cloud_llm=FakeCloudLLM())
    services.llm.model = "qwen3.5:4b"
    return CardioAssistant(services=services), services


def test_provider_switch_picks_the_model_per_message():
    bot, services = make_bot_with_cloud()
    r1 = bot.ask("p1", "What is AFib?", provider="groq")
    assert r1["answered_by"] == {"provider": "groq", "model": "openai/gpt-oss-120b"}
    assert len(services.cloud_llm.calls) == 1 and services.llm.calls == []

    r2 = bot.ask("p1", "And in simple words?")  # default: local
    assert r2["answered_by"] == {"provider": "local", "model": "qwen3.5:4b"}
    assert len(services.llm.calls) == 1
    assert [m["role"] for m in services.llm.calls[0][1:]] == ["user", "assistant", "user"]  # same conversation

    saved = [m for m in bot.get_thread("p1")["messages"] if m["role"] == "assistant"]
    assert [m["answered_by"]["provider"] for m in saved] == ["groq", "local"]  # reopened chat keeps the labels


def test_groq_without_key_is_refused_before_anything_is_saved():
    from cardiollm.agent import ProviderUnavailable

    bot, services = make_bot()  # no cloud_llm: GROQ_API_KEY not set
    try:
        bot.ask("p2", "Hello", provider="groq")
        raise AssertionError("expected ProviderUnavailable")
    except ProviderUnavailable as exc:
        assert "GROQ_API_KEY" in str(exc)
    try:
        bot.ask("p2", "Hello", provider="gpt-9")
        raise AssertionError("expected ProviderUnavailable")
    except ProviderUnavailable:
        pass
    assert bot.list_threads() == [] and services.llm.calls == []


def test_streaming_with_groq_and_emergency_label():
    bot, services = make_bot_with_cloud()
    events = list(bot.ask_stream("p3", "What is AFib?", provider="groq"))
    assert events[-1]["type"] == "done" and events[-1]["answered_by"]["provider"] == "groq"
    assert "".join(e["text"] for e in events if e["type"] == "token") == events[-1]["answer"]
    r = bot.ask("p3", "I have severe chest pain right now", provider="groq")
    assert r["emergency"] is True and r["answered_by"] is None  # fixed message, no model


def test_providers_never_expose_the_key():
    import json

    from cardiollm.llm import ChatLLM

    services = Services(
        llm=ChatLLM(base_url="http://localhost:11434/v1", model="qwen3.5:4b", api_key="ollama"),
        cloud_llm=ChatLLM(base_url="https://api.groq.com/openai/v1", model="openai/gpt-oss-120b", api_key="gsk_secret"),
    )
    providers = services.providers()
    assert [(p["id"], p["available"], p["cloud"]) for p in providers] == [("local", True, False), ("groq", True, True)]
    assert "gsk_secret" not in json.dumps(providers) and "groq.com" not in json.dumps(providers)
    assert Services(llm=FakeLLM()).providers()[1]["available"] is False


# Groq settings panel: a key or model typed in the interface, for one message only.


class FailingCloudLLM:
    model = "openai/gpt-oss-120b"

    def __init__(self, status):
        self.status = status

    def chat(self, messages):
        from cardiollm.llm import LLMError

        raise LLMError("Groq error", status=self.status)


def _fake_groq_llm(made):
    def build(api_key, model=None):
        llm = FakeCloudLLM()
        llm.model = model or "openai/gpt-oss-120b"
        llm.api_key = api_key
        made.append(llm)
        return llm

    return build


def test_typed_groq_key_and_model_are_used_once_and_never_saved(monkeypatch, tmp_path):
    from cardiollm.agent import services as services_module

    made = []
    monkeypatch.setattr(services_module, "groq_llm", _fake_groq_llm(made))
    db = tmp_path / "conv.sqlite"
    bot = CardioAssistant(services=Services(llm=FakeLLM(), retriever=FakeRetriever()), db_path=db)  # no .env key

    r = bot.ask("k1", "What is AFib?", provider="groq", groq_key="gsk_typed_secret", groq_model="llama-3.3-70b-versatile")
    assert r["answered_by"] == {"provider": "groq", "model": "llama-3.3-70b-versatile"}
    assert made[0].api_key == "gsk_typed_secret" and len(made[0].calls) == 1
    events = list(bot.ask_stream("k1", "More?", provider="groq", groq_key="gsk_typed_secret"))
    assert events[-1]["answered_by"]["model"] == "openai/gpt-oss-120b"  # model left empty: the default
    assert bot.services.request_llms == {}  # forgotten after each message
    for f in tmp_path.iterdir():
        assert b"gsk_typed_secret" not in f.read_bytes()  # never in the conversation database


def test_groq_model_override_keeps_the_env_key(monkeypatch):
    from cardiollm.agent import ProviderUnavailable
    from cardiollm.agent import services as services_module

    made = []
    monkeypatch.setattr(services_module, "groq_llm", _fake_groq_llm(made))
    bot, services = make_bot_with_cloud()
    services.cloud_llm.api_key = "gsk_env"
    r = bot.ask("k2", "Hi", provider="groq", groq_model="openai/gpt-oss-20b")
    assert r["answered_by"]["model"] == "openai/gpt-oss-20b" and made[0].api_key == "gsk_env"
    assert services.cloud_llm.calls == []  # the .env client was not used for this message
    try:
        bot.ask("k2", "Hi", provider="groq", groq_model="bad model; rm -rf")
        raise AssertionError("expected ProviderUnavailable")
    except ProviderUnavailable:
        pass


def test_groq_rate_limit_and_rejected_key_say_what_to_change():
    for status, code in [(429, "rate_limit"), (401, "key_rejected"), (500, "unavailable")]:
        services = Services(llm=FakeLLM(), retriever=FakeRetriever(), cloud_llm=FailingCloudLLM(status))
        bot = CardioAssistant(services=services)
        r = bot.ask("e1", "Hi", provider="groq")
        assert r["llm_error"] == code
        if code == "rate_limit":
            assert "Groq settings" in r["answer"]
        done = list(bot.ask_stream("e2", "Hi", provider="groq"))[-1]
        assert done["llm_error"] == code and done["answer"] == r["answer"]
    bot, _ = make_bot()
    assert bot.ask("e3", "Hi")["llm_error"] is None
