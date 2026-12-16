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


class _FakeStream:
    """Stands in for httpx.stream(...): a context manager with status_code and iter_lines()."""

    def __init__(self, lines, status_code=200):
        self.lines, self.status_code, self.text = lines, status_code, ""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_lines(self):
        yield from self.lines

    def read(self):
        return b""


def test_stream_yields_pieces_and_usage(monkeypatch):
    sent = {}
    lines = [
        'data: {"choices": [{"delta": {"role": "assistant"}}]}',
        'data: {"choices": [{"delta": {"content": "Hel"}}]}',
        "",
        'data: {"choices": [{"delta": {"content": "lo"}}]}',
        'data: {"choices": [], "usage": {"completion_tokens": 2}}',
        "data: [DONE]",
    ]

    def fake_stream(method, url, json, headers, timeout):
        sent.update(json)
        return _FakeStream(lines)

    monkeypatch.setattr(httpx, "stream", fake_stream)
    llm = ChatLLM(base_url="http://x/v1", model="m")
    assert list(llm.stream([{"role": "user", "content": "hi"}])) == ["Hel", "lo"]
    assert sent["stream"] is True and llm.last_usage == {"completion_tokens": 2}


def test_stream_errors_become_llm_errors(monkeypatch):
    monkeypatch.setattr(httpx, "stream", lambda *a, **kw: _FakeStream([], status_code=400))
    with pytest.raises(LLMError):
        list(ChatLLM(base_url="http://x/v1").stream([]))
    monkeypatch.setattr(httpx, "stream", lambda *a, **kw: _FakeStream(["data: [DONE]"]))
    with pytest.raises(LLMError):  # nothing written: same as an empty answer
        list(ChatLLM(base_url="http://x/v1").stream([]))


def test_llm_error_keeps_the_http_status(monkeypatch):
    import httpx

    from cardiollm.llm import ChatLLM, LLMError
    from cardiollm.llm import client as client_module

    def fake_post(url, **kw):
        return httpx.Response(401, json={"error": "invalid key"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(client_module.httpx, "post", fake_post)
    try:
        ChatLLM(base_url="http://x/v1", model="m", api_key="k").chat([{"role": "user", "content": "hi"}])
        raise AssertionError("expected LLMError")
    except LLMError as exc:
        assert exc.status == 401
