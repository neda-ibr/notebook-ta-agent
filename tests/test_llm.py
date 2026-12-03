from llm import last_json_object

def test_takes_last_object_after_think():
    raw = '<think>{"score": 9}</think> code {a: b} then {"score": 0.5, "deductions": []}'
    assert last_json_object(raw, "score") == {"score": 0.5, "deductions": []}

def test_ignores_objects_without_key():
    assert last_json_object('{"score": 1} {"x": 2}', "score") == {"score": 1}

def test_raises_without_object():
    import pytest
    with pytest.raises(ValueError):
        last_json_object("no json here", "criteria")

def test_system_prompt_names_no_course():
    import ta_agent
    assert "this course" in ta_agent.SYSTEM


# ---------------------------------------------------------------- server retries

import io
import json
import urllib.error
import urllib.request

import pytest

from llm import RequestRejected, ServerLLM, ServerUnavailable

OK = {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}


def http_error(code, headers=None):
    return urllib.error.HTTPError("http://x/v1/chat/completions", code, "err", headers or {}, io.BytesIO(b"too long"))


def fake_server(monkeypatch, outcomes):
    """Patch urlopen to raise or answer the queued outcomes in order; returns the list of calls."""
    calls = []

    def urlopen(req, timeout):
        calls.append(req)
        out = outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return io.BytesIO(json.dumps(out).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return calls


def server(sleeps, max_retries=3):
    return ServerLLM("http://x/v1", "m", max_retries=max_retries, sleep=sleeps.append)


def test_server_backs_off_on_transient_errors_then_answers(monkeypatch):
    calls = fake_server(monkeypatch, [http_error(503), urllib.error.URLError("refused"), OK])
    sleeps = []
    assert server(sleeps).chat("s", "u") == ("hi", {"prompt_tokens": 3, "completion_tokens": 1})
    assert len(calls) == 3 and len(sleeps) == 2
    assert 2 <= sleeps[0] < 4 and 4 <= sleeps[1] < 6  # doubles each time, plus jitter


def test_server_honours_retry_after(monkeypatch):
    fake_server(monkeypatch, [http_error(429, {"Retry-After": "7"}), OK])
    sleeps = []
    server(sleeps).chat("s", "u")
    assert sleeps == [7.0]


def test_server_rejection_is_not_retried(monkeypatch):
    calls = fake_server(monkeypatch, [http_error(400), OK])
    with pytest.raises(RequestRejected, match="400"):
        server([]).chat("s", "u")
    assert len(calls) == 1


def test_server_unavailable_after_retries(monkeypatch):
    calls = fake_server(monkeypatch, [TimeoutError("slow")] * 4)
    sleeps = []
    with pytest.raises(ServerUnavailable):
        server(sleeps, max_retries=3).chat("s", "u")
    assert len(calls) == 4 and len(sleeps) == 3
