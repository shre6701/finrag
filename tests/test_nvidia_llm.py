import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import nvidia_llm


class Reply:
    def __init__(self, status, content=None):
        self.status_code, self.content, self.text = status, content, "details"

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


@pytest.fixture
def api(monkeypatch):
    replies, sent = [], []
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-SECRET")
    monkeypatch.setenv("NVIDIA_MODEL", "")  # restored after each test
    monkeypatch.setattr(nvidia_llm.time, "sleep", lambda s: None)

    def post(url, json, headers, timeout):
        sent.append(json)
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(nvidia_llm.requests, "post", post)
    return replies, sent


def test_waits_and_retries_when_busy_then_drops_the_thinking(api):
    replies, sent = api
    replies += [Reply(429), nvidia_llm.requests.Timeout(), Reply(200, None), Reply(200, "<think>hm</think>\nFINAL: $5 billion")]
    assert nvidia_llm.call("q", system_prompt="s") == "FINAL: $5 billion"
    assert len(sent) == 4 and [m["role"] for m in sent[0]["messages"]] == ["system", "user"]


@pytest.mark.parametrize("status, hint", [(401, "rejected the key"), (400, "refused")])
def test_stops_with_a_clear_reason_and_never_shows_the_key(api, status, hint):
    api[0].append(Reply(status))
    with pytest.raises(SystemExit) as e:
        nvidia_llm.call("q")
    assert hint in str(e.value) and "SECRET" not in str(e.value)


def test_thinking_switch_is_only_sent_to_nemotron_3(api, monkeypatch):
    replies, sent = api
    replies += [Reply(200, "a"), Reply(200, "a")]
    nvidia_llm.call("q")
    monkeypatch.setenv("NVIDIA_MODEL", "z-ai/glm-5.3-flash")
    nvidia_llm.call("q")
    assert "chat_template_kwargs" in sent[0] and "chat_template_kwargs" not in sent[1]


def test_picks_the_next_model_when_the_account_cannot_use_the_first(api):
    replies, sent = api
    replies += [Reply(404), Reply(500), Reply(500), Reply(200, "ready"), Reply(200, "FINAL: 1")]
    assert nvidia_llm.pick_model() == nvidia_llm.MODELS[2]
    nvidia_llm.call("q")
    assert sent[-1]["model"] == nvidia_llm.MODELS[2]


def test_starts_with_the_model_already_used(api):
    api[0].append(Reply(200, "ready"))
    assert nvidia_llm.pick_model(first="z-ai/glm-5.3-flash") == "z-ai/glm-5.3-flash"


def test_says_what_to_do_when_no_model_works(api):
    api[0].extend(Reply(404) for _ in nvidia_llm.MODELS)
    with pytest.raises(SystemExit, match="NVIDIA_MODEL"):
        nvidia_llm.pick_model()
