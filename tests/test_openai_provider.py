import io
import json
from dataclasses import replace

import pytest

from app.config import Settings, _with_openai
from app.services import llm_gateway, vision_gateway
from app.services.bailian_retrieval import BailianRetrievalError, DashScopeEmbeddingGateway
from app.services.llm_gateway import DashScopeQwenGateway, LLMGatewayError
from app.services.vision_gateway import DashScopeVisionGateway, VisionImage


def _settings(**overrides):
    base = replace(
        Settings(),
        llm_provider="openai",
        openai_api_key="openai-test-key",
        dashscope_api_key="bailian-test-key",
    )
    return _with_openai(replace(base, **overrides))


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


@pytest.fixture
def sent(monkeypatch):
    requests, calls = [], []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data)
        requests.append((request, body))
        if body.get("stream"):
            chunk = {"choices": [{"delta": {"content": '{"ok": true}'}}]}
            return _Response(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n".encode())
        return _Response(
            json.dumps({"choices": [{"message": {"content": '{"ok": true}'}}]}).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    for module in (llm_gateway, vision_gateway):
        monkeypatch.setattr(
            module, "record_model_call", lambda *_a, **kw: calls.append(kw["service"])
        )
    return requests, calls


def _assert_openai_request(request, body):
    assert request.full_url == "https://api.openai.com/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer openai-test-key"
    assert body["reasoning_effort"] == "low"
    assert body["response_format"] == {"type": "json_object"}
    assert not {"temperature", "enable_thinking", "thinking_budget"} & body.keys()


@pytest.mark.parametrize(
    ("tier", "model"),
    [("fast", "gpt-6-luna"), (None, "gpt-6.2-sol"), ("thinking", "gpt-6.2-sol")],
)
def test_text_requests_use_openai_options(sent, tier, model):
    requests, calls = sent
    result = DashScopeQwenGateway(_settings()).generate_json("JSON", "x", tier=tier)
    request, body = requests[0]
    _assert_openai_request(request, body)
    assert body["model"] == model
    assert result["ok"] is True
    assert calls == ["openai"]


def test_vision_requests_use_openai_options(sent):
    requests, calls = sent
    DashScopeVisionGateway(_settings()).generate_json(
        "JSON", "x", [VisionImage(page=1, data=b"x", mime_type="image/png")]
    )
    _assert_openai_request(*requests[0])
    assert calls == ["openai-vl"]


def test_retrieval_stays_local_and_never_sends_openai_key(sent):
    settings = _settings()
    assert settings.rag_retriever_mode == "fts"
    assert settings.bailian_embedding_url == settings.bailian_rerank_url == ""
    with pytest.raises((BailianRetrievalError, ValueError)):
        DashScopeEmbeddingGateway(settings).embed("x")
    assert not [r for r, _ in sent[0] if "aliyuncs" in r.full_url]


def test_missing_openai_key_never_falls_back_to_bailian_key():
    with pytest.raises(LLMGatewayError, match="OPENAI_API_KEY"):
        DashScopeQwenGateway(_settings(openai_api_key="")).generate_json("JSON", "x")
