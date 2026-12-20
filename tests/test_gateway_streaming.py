"""Streamed replies (llm_dispatch.stream_responses), for every provider.

A fake server answers each wire format as the real ones do. The streamed
reply must come back as the same LLMResponse a non-streamed call gives, a
stream that ends early must be a dropped connection (retried), never an
answer, and the idle timeout must replace the long read timeout.
"""

from __future__ import annotations

import json

import httpx
import pytest

from harness import gateway as gw
from harness.gateway import (
    AnthropicProvider, DeepSeekProvider, GatewayConfig, ModelSpec, NodeRole,
    OllamaProvider, OpenAIProvider,
)


def _spec(provider: str) -> ModelSpec:
    return ModelSpec(
        provider=provider, model_id="m", context_window=100_000,
        input_cost_per_1m=1.0, output_cost_per_1m=2.0,
        cached_input_cost_per_1m=0.1, api_base_url="http://fake/v1",
        supports_tools=True, supports_thinking=True, supports_cache=True)


def _sse(*events: dict | str, event_names: bool = False) -> bytes:
    out = [": keep-alive\n\n"]
    for e in events:
        text = e if isinstance(e, str) else json.dumps(e)
        if event_names and isinstance(e, dict):
            out.append(f"event: {e.get('type')}\n")
        out.append(f"data: {text}\n\n")
    return "".join(out).encode()


def _provider(cls, name, handler, *, stream=True):
    prov = cls(_spec(name), api_key="k")
    prov.stream_responses = stream
    prov._client = httpx.AsyncClient(
        base_url="http://fake/v1", transport=httpx.MockTransport(handler))
    return prov


def _chunk(delta=None, finish=None, usage=None, choices=True):
    body = {"id": "c1", "model": "m", "choices": (
        [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if choices else [])}
    if usage:
        body["usage"] = usage
    return body


USAGE = {"prompt_tokens": 100, "completion_tokens": 20,
         "prompt_cache_hit_tokens": 40, "prompt_cache_miss_tokens": 60}
ASK = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("cls,name", [
    (DeepSeekProvider, "deepseek"), (OpenAIProvider, "openai"), (OllamaProvider, "ollama")])
@pytest.mark.asyncio
async def test_an_openai_style_stream_is_rebuilt_into_the_usual_reply(cls, name):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(
            _chunk({"role": "assistant", "reasoning_content": "think "}),
            _chunk({"reasoning_content": "hard"}),
            _chunk({"content": "Hel"}), _chunk({"content": "lo"}),
            _chunk(finish="stop"),
            _chunk(usage=USAGE, choices=False), "[DONE]"))

    resp = await _provider(cls, name, handler).chat_completion(ASK)
    assert seen["body"]["stream"] is True
    assert seen["body"]["stream_options"] == {"include_usage": True}
    assert (resp.content, resp.reasoning_content, resp.finish_reason) == (
        "Hello", "think hard", "stop")
    assert resp.usage.output_tokens == 20 and resp.usage.input_tokens > 0


@pytest.mark.asyncio
async def test_streamed_tool_calls_are_joined_by_index():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(
            _chunk({"tool_calls": [{"index": 0, "id": "t1", "function": {"name": "edit", "arguments": ""}}]}),
            _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"path": "a'}}]}),
            _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '.py"}'}}]}),
            _chunk({"tool_calls": [{"index": 1, "id": "t2", "function": {"name": "run", "arguments": "{}"}}]}),
            _chunk(finish="tool_calls"), _chunk(usage=USAGE, choices=False), "[DONE]"))

    resp = await _provider(DeepSeekProvider, "deepseek", handler).chat_completion(
        ASK, tools=[{"name": "edit", "description": "d", "input_schema": {"type": "object"}}])
    assert resp.tool_calls == [
        {"name": "edit", "input": {"path": "a.py"}, "id": "t1"},
        {"name": "run", "input": {}, "id": "t2"}]


@pytest.mark.asyncio
async def test_a_stream_cut_before_the_reply_is_complete_is_not_an_answer():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=_sse(_chunk({"content": "half of a rep"})))

    with pytest.raises(httpx.RemoteProtocolError):
        await _provider(DeepSeekProvider, "deepseek", handler).chat_completion(ASK)


@pytest.mark.asyncio
async def test_an_error_inside_the_stream_is_raised():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(
            _chunk({"content": "x"}), {"error": {"message": "overloaded"}}))

    with pytest.raises(gw.ProviderEmbeddedError, match="overloaded"):
        await _provider(OpenAIProvider, "openai", handler).chat_completion(ASK)


@pytest.mark.asyncio
async def test_a_server_that_ignores_stream_and_sends_json_still_works():
    body = {"choices": [{"message": {"content": "whole"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    def handler(request):
        return httpx.Response(200, json=body)

    assert (await _provider(OpenAIProvider, "openai", handler).chat_completion(ASK)).content == "whole"


@pytest.mark.asyncio
async def test_an_http_error_on_a_stream_keeps_its_body_for_the_retry_logic():
    def handler(request):
        return httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "slow down"}})

    with pytest.raises(httpx.HTTPStatusError) as caught:
        await _provider(OpenAIProvider, "openai", handler).chat_completion(ASK)
    assert caught.value.response.status_code == 429
    assert "slow down" in caught.value.response.text
    assert caught.value.response.headers["retry-after"] == "7"


@pytest.mark.asyncio
async def test_an_anthropic_stream_is_rebuilt_with_thinking_text_and_tool_use():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(
            {"type": "message_start", "message": {"id": "m1", "model": "m", "role": "assistant",
                "usage": {"input_tokens": 50, "cache_read_input_tokens": 10, "output_tokens": 1}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm "}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "ok"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Do"}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "ne"}},
            {"type": "ping"},
            {"type": "content_block_start", "index": 2, "content_block": {
                "type": "tool_use", "id": "tu1", "name": "edit", "input": {}}},
            {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"path":'}},
            {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": ' "a.py"}'}},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 33}},
            {"type": "message_stop"}, event_names=True))

    resp = await _provider(AnthropicProvider, "anthropic", handler).chat_completion(
        ASK, thinking=True,
        tools=[{"name": "edit", "description": "d", "input_schema": {"type": "object"}}])
    assert seen["body"]["stream"] is True and "stream_options" not in seen["body"]
    assert (resp.content, resp.reasoning_content, resp.finish_reason) == ("Done", "hmm ok", "tool_use")
    assert resp.tool_calls == [{"name": "edit", "input": {"path": "a.py"}, "id": "tu1"}]
    assert (resp.usage.input_tokens, resp.usage.output_tokens, resp.usage.cached_tokens) == (50, 33, 10)


@pytest.mark.asyncio
async def test_an_anthropic_stream_without_message_stop_is_cut():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(
            {"type": "message_start", "message": {"usage": {"input_tokens": 1}}}))

    with pytest.raises(httpx.RemoteProtocolError):
        await _provider(AnthropicProvider, "anthropic", handler).chat_completion(ASK)


@pytest.mark.asyncio
async def test_a_stream_without_usage_is_priced_from_an_estimate_not_at_zero():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(
            _chunk({"content": "some words here"}), _chunk(finish="stop"), "[DONE]"))

    resp = await _provider(OpenAIProvider, "openai", handler).chat_completion(ASK)
    assert resp.usage.output_tokens > 0 and resp.usage.input_tokens > 0
    assert resp.usage.cost_usd > 0


@pytest.mark.asyncio
async def test_a_provider_used_directly_does_not_stream():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    prov = _provider(OpenAIProvider, "openai", handler, stream=False)
    assert OpenAIProvider.stream_responses is False
    await prov.chat_completion(ASK)
    assert seen["body"]["stream"] is False


# --- the gateway switch and the idle timeout --------------------------------

def _config(**llm: object) -> GatewayConfig:
    gateway = gw.create_gateway_from_config({
        **_stub_routing(), "llm_dispatch": dict(llm)})
    return gateway.config


def _stub_routing() -> dict:
    gw.register_model("stub:stream-check", ModelSpec(
        provider="stub", model_id="s", context_window=64_000,
        input_cost_per_1m=0.1, output_cost_per_1m=0.2, api_base_url="", api_key="x"))
    return {"model_routing": {"planning_primary": "stub:stream-check"}}


def test_streaming_is_on_by_default_and_caps_the_read_timeout():
    cfg = _config(request_timeout_per_role={"patching": 900})
    assert cfg.stream_responses is True and cfg.stream_idle_timeout_seconds == 180.0
    gateway = gw.Gateway(cfg)
    assert gateway._request_timeout_for(NodeRole.PATCHING).read == 180.0
    tight = gw.Gateway(_config(request_timeout_per_role={"patching": 60}))
    assert tight._request_timeout_for(NodeRole.PATCHING).read == 60.0


def test_with_streaming_off_the_long_read_timeout_stands():
    cfg = _config(stream_responses=False, request_timeout_per_role={"patching": 900})
    assert gw.Gateway(cfg)._request_timeout_for(NodeRole.PATCHING).read == 900.0


@pytest.mark.asyncio
async def test_the_gateway_stamps_its_switch_on_every_provider(monkeypatch):
    for on in (True, False):
        gateway = gw.Gateway(_config(stream_responses=on))
        monkeypatch.setattr(gw, "create_provider", lambda *a, **k: OpenAIProvider(_spec("openai"), api_key="k"))
        assert (await gateway._get_provider("x")).stream_responses is on
