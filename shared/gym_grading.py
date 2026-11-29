"""Run benchmark judge requests through the panel exposed by the Gym resources server."""
import json
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from .grading.harness import GraderSpec, check_panel
from .llm import LLMRequest, LLMResult, price_for


class GymPanel:
    def __init__(self, resources_url: str, suite: str):
        self.url = f"{resources_url.rstrip('/')}/panels/{quote(suite, safe='')}"
        with urlopen(self.url, timeout=30) as response:
            rows = json.load(response)
        self.graders = [GraderSpec(id=r["id"], provider=r["provider"], model=r["model"], effort=r.get("effort"))
                        for r in rows]
        problems = check_panel(self.graders)
        if len(self.graders) != 2 or problems:
            raise ValueError(f"The benchmark requires two independent judges: {problems}")
        self.by_model = {(g.provider, g.model): g for g in self.graders}

    def complete(self, req: LLMRequest) -> LLMResult:
        judge = self.by_model[req.provider, req.model]
        system = req.system or ""
        body = {"model": judge.model}
        body["max_completion_tokens" if judge.provider == "openai" else "max_tokens"] = req.max_tokens
        if req.effort and judge.provider != "openrouter":
            body["reasoning_effort"] = req.effort
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "grade", "schema": req.json_schema, "strict": req.json_schema.get("additionalProperties") is False}}
        body["messages"] = ([{"role": "system", "content": system}] if system else []) + req.messages
        request = Request(f"{self.url}/{quote(judge.id, safe='')}/grade", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=1800) as stream:
                result = json.load(stream)
        except HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                raise
            return LLMResult(model=judge.model, provider=judge.provider,
                             error=f"Gym judge HTTP {exc.code}: {exc.read(512).decode(errors='replace')}")
        choice = result["choices"][0]
        message = choice["message"]
        text = message.get("content") or ""
        usage = result.get("usage") or {}
        tokens = {"input_tokens": usage.get("prompt_tokens") or 0, "output_tokens": usage.get("completion_tokens") or 0}
        pin, pout = price_for(result.get("model") or judge.model) if judge.provider == "anthropic" else price_for(judge.model)
        cost = usage.get("cost") or (tokens["input_tokens"] * pin + tokens["output_tokens"] * pout) / 1e6
        reason = choice.get("finish_reason")
        error = None
        if message.get("refusal") or reason == "content_filter":
            error = "refusal"
        elif reason == "length":
            error = "truncated"
        return LLMResult(text=text, provider=judge.provider, model=result.get("model") or judge.model,
                         usage=tokens, cost_usd=cost, stop_reason=reason, error=error)
