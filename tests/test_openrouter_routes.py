from pathlib import Path
from unittest.mock import Mock

import pytest

from shared.llm import LLMClient, LLMRequest


ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["z-ai/glm-5.3", "moonshotai/kimi-k3.1-pro", "deepseek/deepseek-v4.1-flash-1017"]
JUDGE = "~z-ai/glm-flash-latest"
PIN = {"only": ["wafer/us"], "allow_fallbacks": False, "require_parameters": True}


@pytest.mark.parametrize("model", [*TARGETS, JUDGE])
def test_direct_openrouter_pin_overrides_caller(model):
    client = LLMClient()
    upstream = Mock()
    upstream.chat.completions.create.return_value.choices = []
    upstream.chat.completions.create.return_value.error = None
    client._clients["openrouter"] = upstream
    client._call_openrouter(LLMRequest("openrouter", model, [], effort="low",
                                      route={"only": ["other"], "allow_fallbacks": True}))
    body = upstream.chat.completions.create.call_args.kwargs["extra_body"]
    assert body == {"provider": PIN, "reasoning": {"effort": "low"}, "usage": {"include": True}}


@pytest.mark.parametrize("model", [*TARGETS, "gpt-6.2-sol"])
def test_gym_target_and_judge_routing(model):
    omega = pytest.importorskip("omegaconf").OmegaConf
    cfg = omega.load(ROOT / "resources_servers/bias_benchmarks/configs/eval.yaml")
    server = cfg.policy_model.responses_api_models.openai_model
    server.openai_model = model
    assert server.request_overrides == ({"provider": PIN} if model in TARGETS else {})
    assert cfg.judge_glm.responses_api_models.inference_provider.extra_body.provider == PIN
