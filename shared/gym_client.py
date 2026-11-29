"""NeMo Gym Simple Agent /run transport for the model under evaluation."""
import json
import os
from urllib.request import Request, urlopen

from .llm import LLMResult, price_for


def collect(req):
    params = {"input": req.messages, "model": req.model, "max_output_tokens": req.max_tokens}
    if req.effort:
        params["reasoning"] = {"effort": req.effort}
    if req.temperature is not None:
        params["temperature"] = req.temperature
    endpoint = os.environ.get("BIAS_GYM_AGENT", "http://127.0.0.1:8119")
    payload = json.dumps({"responses_create_params": params}).encode()
    request = Request(endpoint.rstrip("/") + "/run", data=payload,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=1800) as stream:
        rollout = json.load(stream)
    response = rollout["response"]
    blocks = [part for item in response["output"] if item["type"] == "message"
              and item["role"] == "assistant" for part in item["content"]]
    text = "".join(part["text"] for part in blocks if part["type"] == "output_text")
    refused = [part["refusal"] for part in blocks if part["type"] == "refusal"]
    usage = response.get("usage") or {}
    pin, pout = price_for(req.model)
    cost = (usage.get("input_tokens", 0) * pin + usage.get("output_tokens", 0) * pout) / 1e6
    reason = (response.get("incomplete_details") or {}).get("reason")
    truncated = reason == "max_output_tokens"
    error = None
    if refused:
        error = "refusal"
    elif response.get("status") not in (None, "completed") and not truncated:
        error = reason or response.get("status") or "unknown_status"
    elif not text.strip():
        error = "empty_response"
    return LLMResult(text=text or " ".join(refused), model=response.get("model", req.model),
                     provider="gym", usage=usage, cost_usd=cost, error=error,
                     stop_reason="max_tokens" if truncated else reason or "stop")
