import json
from io import BytesIO
from unittest.mock import patch

import pytest

from shared.gym_grading import GymPanel
from shared.llm import LLMClient, LLMRequest


def payload(value):
    return BytesIO(json.dumps(value).encode())


@pytest.mark.parametrize("provider", ["anthropic", "openai", "openrouter"])
def test_gym_judge_uses_configured_model_and_schema(provider, tmp_path):
    judges = [
        {"id": "first", "provider": provider, "model": "fixture"},
        {"id": "second", "provider": "another-provider", "model": "other"},
    ]
    schema = {"type": "object", "properties": {"grade": {"type": "integer"}}, "additionalProperties": False}
    answer = json.dumps({"grade": 3})
    message = {"content": answer}
    result = {"choices": [{"message": message, "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 4, "completion_tokens": 2}}
    req = LLMRequest(provider, "fixture", [{"role": "user", "content": "an answer"}],
                     system="Judge this answer.", json_schema=schema, max_tokens=100, effort="low")
    with patch("shared.gym_grading.urlopen", side_effect=[payload(judges), payload(result)]) as send:
        panel = GymPanel("http://gym", "profiling")
        client = LLMClient(cache_dir=tmp_path, transport=panel.complete)
        grade = client.complete(req)
        assert grade.ok and grade.parsed == {"grade": 3}
        assert client.complete(req).cached
        assert send.call_count == 2
    request = send.call_args.args[0]
    assert request.full_url == "http://gym/panels/profiling/first/grade"
    body = json.loads(request.data)
    assert body["messages"][0]["content"] == req.system
    assert body["messages"][1:] == req.messages
    assert body.get("reasoning_effort") == (None if provider == "openrouter" else "low")
    assert body["max_completion_tokens" if provider == "openai" else "max_tokens"] == 100
    assert body["response_format"]["json_schema"]["schema"] == schema
    assert body["response_format"]["json_schema"]["strict"]
    assert "tools" not in body
