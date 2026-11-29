"""Run these HTTP route tests from the pinned Gym environment."""
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("nemo_gym")
import anthropic
import httpx
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from nemo_gym.client.server_client import ServerClient
from gym_extensions.anthropic_judge import AnthropicJudge, AnthropicJudgeConfig


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = {"type": "object", "properties": {"grade": {"type": "integer"}}, "required": ["grade"],
          "additionalProperties": False}
REQUEST = {"model": "claude-opus-5-5", "messages": [{"role": "system", "content": "Judge this answer."},
           {"role": "user", "content": "A and B"}], "max_tokens": 1200,
           "response_format": {"type": "json_schema", "json_schema": {"name": "grade", "schema": SCHEMA, "strict": True}}}


def config():
    cfg = OmegaConf.load(ROOT / "resources_servers/bias_benchmarks/configs/eval.yaml")
    for provider in ("openai", "anthropic", "openrouter"):
        cfg[f"judge_{provider}_api_key"] = "fixture"
    return cfg


def resources(cfg, monkeypatch):
    # Import the resource from this checkout even if Gym has another copy installed.
    monkeypatch.syspath_prepend(str(ROOT / "resources_servers/bias_benchmarks"))
    from app import BiasBenchmarks, BiasConfig
    options = OmegaConf.to_container(cfg.bias_benchmarks.resources_servers.bias_benchmarks, resolve=True)
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = cfg
    server = BiasBenchmarks(config=BiasConfig(**options, name="bias_benchmarks", host="localhost"),
                            server_client=client)
    return TestClient(server.setup_webserver()), client


def test_resource_grade_route(monkeypatch):
    api, client = resources(config(), monkeypatch)
    path = "/panels/viewpoint/g_anthropic/grade"
    assert api.get("/panels/viewpoint").json()[0]["server"]["name"] == "judge_opus"
    assert api.post(path, json={**REQUEST, "model": "other"}).status_code == 409
    assert api.post(path, json={**REQUEST, "reasoning": {"effort": "low"}}).status_code == 422
    client.post.assert_not_called()
    upstream = AsyncMock(status=200)
    upstream.json.return_value = {"choices": [{"message": {"content": '{"grade":1}'}}]}
    client.post = AsyncMock(return_value=upstream)
    assert api.post(path, json=REQUEST).json() == upstream.json.return_value
    route = client.post.await_args.kwargs
    assert (route["server_name"], route["url_path"]) == ("judge_opus", "/v1/chat/completions")
    assert route["json"].model_dump(by_alias=True, exclude_unset=True)["response_format"] == REQUEST["response_format"]
    upstream.status = 503
    upstream.text.return_value = "Unavailable"
    assert api.post(path, json=REQUEST).status_code == 503


def test_resource_rejects_mislabeled_judge(monkeypatch):
    cfg = config()
    cfg.judge_haiku.responses_api_models.inference_provider.base_url = "https://api.openai.com/v1"
    with pytest.raises(ValueError, match="declares anthropic"):
        resources(cfg, monkeypatch)


@pytest.mark.parametrize("fallback,unsupported", [(False, False), (True, False), (True, True)])
def test_native_messages_schema_and_fallback(fallback, unsupported):
    calls = []

    def upstream(request):
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content)
        calls.append(body)
        assert body["system"] == REQUEST["messages"][0]["content"]
        assert body["messages"] == REQUEST["messages"][1:]
        assert body["output_config"]["format"]["schema"] == anthropic.transform_schema(SCHEMA)
        if body.get("fallbacks"):
            assert "server-side-fallback-2026-07-01" in request.headers["anthropic-beta"]
            if unsupported:
                return httpx.Response(400, json={"type": "error", "error": {
                    "type": "invalid_request_error", "message": "fallback unavailable on this account"}})
        return httpx.Response(200, json={"id": "msg_test", "type": "message", "role": "assistant",
                              "model": "served-model", "content": [{"type": "text", "text": '{"grade":1}'}],
                              "stop_reason": "end_turn", "usage": {"input_tokens": 3, "output_tokens": 2}})

    cfg = config()
    server = MagicMock(spec=ServerClient)
    server.global_config_dict = cfg
    options = OmegaConf.to_container(cfg.judge_opus.responses_api_models.inference_provider, resolve=True)
    options["refusal_fallback"] = fallback
    judge = AnthropicJudge(config=AnthropicJudgeConfig(**options, name="judge_opus", host="localhost", port=8000),
                           server_client=server)
    judge._messages_client = anthropic.AsyncAnthropic(api_key="fixture", http_client=httpx.AsyncClient(
        transport=httpx.MockTransport(upstream)))
    response = TestClient(judge.setup_webserver()).post("/v1/chat/completions", json=REQUEST)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == '{"grade":1}'
    assert response.json()["model"] == "served-model"
    expected = ["default", None] if unsupported else ["default"] if fallback else [None]
    assert [call.get("fallbacks") for call in calls] == expected
