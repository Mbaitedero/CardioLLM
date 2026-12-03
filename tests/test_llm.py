import httpx
import pytest

from cardiollm.llm import SYSTEM_PROMPT, ChatLLM, LLMError, build_system_message
from cardiollm.llm.prompts import RUNTIME_NOTES


def test_chat_parses_openai_response(monkeypatch):
    sent = {}

    def fake_post(url, json, headers, timeout):
        sent.update(url=url, json=json)
        return httpx.Response(200, json={"choices": [{"message": {"content": " Hello "}}]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    llm = ChatLLM(base_url="http://x/v1/", model="m")
    assert llm.chat([{"role": "user", "content": "hi"}]) == "Hello"
    assert sent["url"] == "http://x/v1/chat/completions" and sent["json"]["model"] == "m"


def test_chat_wraps_http_errors(monkeypatch):
    def fake_post(url, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", fake_post)
    with pytest.raises(LLMError):
        ChatLLM(base_url="http://x/v1").chat([])


def test_system_message_contains_findings_and_numbered_passages():
    msg = build_system_message(
        {"summary": "ECG summary"}, {"summary": "Risk summary"},
        [{"title": "T1", "source": "S1", "text": "P1"}, {"title": "T2", "source": "S2", "text": "P2"}],
    )
    assert msg.startswith(SYSTEM_PROMPT)
    assert "ECG: ECG summary" in msg and "Risk: Risk summary" in msg and "[2] T2 (S2)" in msg
    assert build_system_message(None, None, []) == SYSTEM_PROMPT + "\n\n" + RUNTIME_NOTES


def test_reasoning_effort_is_sent_only_when_set(monkeypatch):
    from cardiollm.config import settings

    sent = {}

    def fake_post(url, json, headers, timeout):
        sent.update(json)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    ChatLLM(base_url="http://x/v1").chat([])
    assert "reasoning_effort" not in sent
    object.__setattr__(settings, "llm_reasoning_effort", "low")
    try:
        ChatLLM(base_url="http://x/v1").chat([])
        assert sent["reasoning_effort"] == "low"
    finally:
        object.__setattr__(settings, "llm_reasoning_effort", "")


def test_empty_answer_is_an_error(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Response(200, json={"choices": [{"message": {"content": None}}]}, request=httpx.Request("POST", url)))
    with pytest.raises(LLMError):
        ChatLLM(base_url="http://x/v1").chat([])
