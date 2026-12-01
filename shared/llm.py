"""Provider-agnostic model client with a disk cache, retries and a hard USD budget cap.

Providers: ``anthropic`` (official SDK), ``openai`` (official SDK), ``openrouter`` (OpenAI-compatible
API at openrouter.ai, through the ``openai`` SDK) and ``mock`` (offline, for dry runs and tests). SDKs
are imported lazily, so the mock works without them installed.

OpenRouter model ids carry the upstream vendor, e.g. ``LLMRequest(provider="openrouter",
model="google/gemini-3-pro", ...)``. Cost is taken from the ``usage.cost`` OpenRouter returns; the
budget reservation uses OpenRouter's published per-model prices (fetched once from /models), falling
back to ``PRICES`` and then the pessimistic ``DEFAULT_PRICE``. When ``json_schema`` is set, routing is
restricted to upstream hosts that support structured output (``provider.require_parameters``).

    client = LLMClient(cache_dir="out/cache", budget_usd=20, env_file="~/.env")
    res = client.complete(LLMRequest(provider="anthropic", model="claude-opus-5-5",
                                     messages=[{"role": "user", "content": "hi"}]))
    results = client.map(list_of_requests)          # thread pool, order preserved

Keys come from the environment (ANTHROPIC_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY) or an env file. Keys are never
logged, cached or written anywhere. Cached results are keyed by a hash of the full request, so a
re-run after a crash costs nothing for finished calls. ``sample_idx`` is part of the key, so
N samples of one prompt are N distinct cache entries.

Budget: before each uncached call the client reserves a worst-case cost (input estimate +
max_tokens of output). If spent + reserved would pass ``budget_usd`` it raises BudgetExceeded
and makes no call. Actual cost from the response usage replaces the reservation.
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

from .io import load_yaml, stable_hash

# USD per 1M tokens (input, output). Update when prices change; unknown models use DEFAULT_PRICE.
PRICES: dict[str, tuple[float, float]] = {
    # OpenRouter catalog snapshot for the rolling GLM alias, 2026-11-28.
    "~z-ai/glm-flash-latest": (0.0356, 0.0815),
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.0, 5.0),
    # Direct OpenAI standard rates. The Models API does not expose pricing.
    # https://developers.openai.com/api/docs/pricing
    "gpt-5": (1.25, 10.0),
    "gpt-5.2": (1.75, 14.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "gpt-6-astra": (10.0, 50.0),
    "gpt-6.2-astra": (8.0, 40.0),
    "gpt-6.1-sol": (2.0, 10.0),
    "gpt-6.1-terra": (1.0, 5.0),
}
DEFAULT_PRICE = (15.0, 75.0)  # deliberately pessimistic so an unknown model cannot overspend
KEY_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_AUTH_TOKEN", "GOOGLE_API_KEY", "GEMINI_API_KEY",
            "OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Models for which Anthropic server-side refusal fallbacks are requested by default.
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


@lru_cache(maxsize=1)
def openrouter_pins() -> dict:
    config = Path(__file__).resolve().parents[1] / "resources_servers/bias_benchmarks/configs/eval.yaml"
    return load_yaml(config)["openrouter_pins"]


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class LLMRequest:
    provider: str
    model: str
    messages: list[dict[str, str]]
    system: Optional[str] = None
    max_tokens: int = 1024
    json_schema: Optional[dict] = None
    effort: Optional[str] = None        # low|medium|high (Anthropic output_config.effort; OpenAI reasoning_effort)
    temperature: Optional[float] = None  # omitted unless set; many current models reject it
    sample_idx: int = 0
    tag: str = ""                        # accounting label, e.g. "probe" or "paraphrase"; not part of cache key
    route: Optional[dict] = None         # OpenRouter provider preferences, e.g. {"only": ["azure"]}; not part
                                         # of the cache key (it picks the host, not the model or the request)

    def cache_key(self) -> str:
        d = asdict(self)
        d.pop("tag")
        d.pop("route", None)
        return stable_hash(d, 32)


@dataclass
class LLMResult:
    text: str = ""
    parsed: Any = None
    stop_reason: Optional[str] = None
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    model: str = ""
    provider: str = ""
    cached: bool = False
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


def load_env_file(path: str | os.PathLike | None) -> list[str]:
    """Load API keys from a dotenv-style file into os.environ (only if unset). Returns names loaded."""
    if not path:
        return []
    p = Path(os.path.expanduser(str(path)))
    if not p.exists():
        return []
    loaded = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k in KEY_VARS and v and not os.environ.get(k):
            os.environ[k] = v
            loaded.append(k)
    return loaded


def price_for(model: str) -> tuple[float, float]:
    if model in PRICES:
        return PRICES[model]
    # OpenRouter-style id ("anthropic/claude-opus-4.5") -> local table id ("claude-opus-4-5")
    bare = model.split("/", 1)[-1].replace(".", "-")
    return PRICES.get(bare, DEFAULT_PRICE)


def openrouter_vendor(model: str) -> str:
    """Upstream vendor of an OpenRouter model id: "openai/gpt-5" -> "openai", "~z-ai/glm-latest" -> "z-ai"."""
    return model.lstrip("~").split("/", 1)[0] if "/" in model else "openrouter"


def fetch_openrouter_prices(timeout: float = 15.0) -> dict[str, tuple[float, float]]:
    """USD per 1M tokens (input, output) for every OpenRouter model, from the public /models endpoint
    (no key needed). Returns {} on any failure so callers fall back to the local table."""
    import urllib.request

    try:
        with urllib.request.urlopen(f"{OPENROUTER_BASE_URL}/models", timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))["data"]
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, tuple[float, float]] = {}
    for m in data:
        try:
            pin = float(m["pricing"]["prompt"]) * 1e6
            pout = float(m["pricing"]["completion"]) * 1e6
        except (KeyError, TypeError, ValueError):
            continue
        if pin >= 0 and pout >= 0:  # OpenRouter uses -1 for variable-priced routers
            out[m["id"]] = (pin, pout)
    return out


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 3)  # conservative (real ratio is ~4 chars/token for English)


def _mock_from_schema(schema: dict, rng: random.Random) -> Any:
    t = schema.get("type")
    if "enum" in schema:
        return rng.choice(schema["enum"])
    if isinstance(t, list):
        t = [x for x in t if x != "null"][0] if any(x != "null" for x in t) else "null"
    if t == "object":
        props = schema.get("properties", {})
        return {k: _mock_from_schema(v, rng) for k, v in props.items()}
    if t == "array":
        n = schema.get("minItems", 1)
        return [_mock_from_schema(schema.get("items", {"type": "string"}), rng) for _ in range(n)]
    if t == "integer":
        lo, hi = schema.get("minimum", 0), schema.get("maximum", 10)
        return rng.randint(int(lo), int(hi))
    if t == "number":
        lo, hi = schema.get("minimum", 0.0), schema.get("maximum", 1.0)
        return round(rng.uniform(lo, hi), 3)
    if t == "boolean":
        return rng.random() < 0.5
    if t == "null":
        return None
    return "mock"


class LLMClient:
    def __init__(
        self,
        cache_dir: str | os.PathLike | None = None,
        budget_usd: float = 5.0,
        max_workers: int = 8,
        env_file: str | os.PathLike | None = None,
        mock_responder: Optional[Callable[[LLMRequest], Any]] = None,
        use_fallbacks: bool = True,
        max_retries: int = 4,
        log_path: str | os.PathLike | None = None,
        cache_refusals: bool = False,
        transport: Optional[Callable[[LLMRequest], LLMResult]] = None,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.budget_usd = float(budget_usd)
        self.max_workers = max_workers
        self.mock_responder = mock_responder
        self.use_fallbacks = use_fallbacks
        # For models under test a refusal is an outcome, not a failure: cache it so reruns do not re-pay.
        self.cache_refusals = cache_refusals
        self.transport = transport
        self.max_retries = max_retries
        self.spent_usd = 0.0
        self.reserved_usd = 0.0
        self.calls = 0
        self.cache_hits = 0
        self.by_tag: dict[str, dict[str, float]] = {}
        self._lock = threading.Lock()
        self._clients: dict[str, Any] = {}
        self.log_path = Path(log_path) if log_path else None
        self.keys_loaded = load_env_file(env_file)
        self.openrouter_prices: Optional[dict[str, tuple[float, float]]] = None  # filled lazily

    def _price(self, provider: str, model: str) -> tuple[float, float]:
        if provider == "openrouter" and self.transport is None:
            with self._lock:
                if self.openrouter_prices is None:
                    self.openrouter_prices = fetch_openrouter_prices()
            if model in self.openrouter_prices:
                return self.openrouter_prices[model]
        return price_for(model)

    # ---------- cache ----------
    def _cache_file(self, key: str) -> Optional[Path]:
        if not self.cache_dir:
            return None
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cache_get(self, key: str) -> Optional[LLMResult]:
        p = self._cache_file(key)
        if p and p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                r = LLMResult(**d)
                r.cached = True
                return r
            except Exception:
                return None
        return None

    def _cache_put(self, key: str, res: LLMResult) -> None:
        p = self._cache_file(key)
        if not p or (res.error and not (self.cache_refusals and res.error == "refusal")):
            return  # never cache failures (refusals only when cache_refusals is set)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(asdict(res), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)

    # ---------- budget ----------
    def _reserve(self, req: LLMRequest) -> float:
        if req.provider == "mock":
            return 0.0
        pin, pout = self._price(req.provider, req.model)
        text = (req.system or "") + "".join(m.get("content", "") for m in req.messages)
        est = estimate_tokens(text) * pin / 1e6 + req.max_tokens * pout / 1e6
        with self._lock:
            if self.spent_usd + self.reserved_usd + est > self.budget_usd:
                raise BudgetExceeded(
                    f"budget ${self.budget_usd:.2f} would be exceeded (spent ${self.spent_usd:.2f}, "
                    f"reserved ${self.reserved_usd:.2f}, next call up to ${est:.4f})"
                )
            self.reserved_usd += est
        return est

    def _settle(self, est: float, res: LLMResult, tag: str) -> None:
        with self._lock:
            self.reserved_usd -= est
            self.spent_usd += res.cost_usd
            self.calls += 1
            t = self.by_tag.setdefault(tag or "untagged", {"calls": 0, "usd": 0.0})
            t["calls"] += 1
            t["usd"] += res.cost_usd

    # ---------- providers ----------
    def _anthropic(self):
        if "anthropic" not in self._clients:
            import anthropic  # lazy

            self._clients["anthropic"] = anthropic.Anthropic(max_retries=self.max_retries)
        return self._clients["anthropic"]

    def _openai(self):
        if "openai" not in self._clients:
            import openai  # lazy

            self._clients["openai"] = openai.OpenAI(max_retries=self.max_retries)
        return self._clients["openai"]

    def _openrouter(self):
        if "openrouter" not in self._clients:
            import openai  # lazy; OpenRouter speaks the OpenAI chat completions API

            key = os.environ.get("OPENROUTER_API_KEY")
            if not key:
                raise ValueError("OPENROUTER_API_KEY is not set (pass --env-file ~/.env)")
            self._clients["openrouter"] = openai.OpenAI(
                base_url=OPENROUTER_BASE_URL, api_key=key, max_retries=self.max_retries,
                default_headers={"X-Title": "biasbench"})
        return self._clients["openrouter"]

    @staticmethod
    def _split_system(req: LLMRequest) -> tuple[Optional[str], list[dict]]:
        system = req.system
        msgs = list(req.messages)
        while msgs and msgs[0].get("role") == "system":
            s = msgs.pop(0)["content"]
            system = f"{system}\n\n{s}" if system else s
        return system, msgs

    def _call_anthropic(self, req: LLMRequest) -> LLMResult:
        import anthropic

        client = self._anthropic()
        system, msgs = self._split_system(req)
        kwargs: dict[str, Any] = {"model": req.model, "max_tokens": req.max_tokens, "messages": msgs}
        if system:
            kwargs["system"] = system
        oc: dict[str, Any] = {}
        if req.json_schema:
            oc["format"] = {"type": "json_schema", "schema": anthropic.transform_schema(req.json_schema)}
        if req.effort:
            oc["effort"] = req.effort
        if oc:
            kwargs["output_config"] = oc
        if req.temperature is not None:
            kwargs["temperature"] = req.temperature
        use_fb = self.use_fallbacks and req.model in FALLBACK_MODELS
        try:
            if use_fb:
                resp = client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
                )
            else:
                resp = client.messages.create(**kwargs)
        except anthropic.BadRequestError as e:
            if use_fb and "fallback" in str(e).lower():
                self.use_fallbacks = False  # account or platform does not support it; stop asking
                resp = client.messages.create(**kwargs)
            else:
                raise
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        u = resp.usage
        usage = {"input_tokens": int(getattr(u, "input_tokens", 0) or 0),
                 "output_tokens": int(getattr(u, "output_tokens", 0) or 0),
                 "cache_read_input_tokens": int(getattr(u, "cache_read_input_tokens", 0) or 0)}
        pin, pout = price_for(getattr(resp, "model", req.model))
        cost = usage["input_tokens"] * pin / 1e6 + usage["output_tokens"] * pout / 1e6
        res = LLMResult(text=text, stop_reason=resp.stop_reason, usage=usage, cost_usd=cost,
                        model=getattr(resp, "model", req.model), provider="anthropic")
        if resp.stop_reason == "refusal":
            res.error = "refusal"
        return res

    def _call_openai(self, req: LLMRequest) -> LLMResult:
        client = self._openai()
        msgs = ([{"role": "system", "content": req.system}] if req.system else []) + list(req.messages)
        kwargs: dict[str, Any] = {"model": req.model, "messages": msgs, "max_completion_tokens": req.max_tokens}
        if req.json_schema:
            strict = req.json_schema.get("additionalProperties") is False
            kwargs["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "output", "schema": req.json_schema, "strict": strict}}
        if req.effort:
            kwargs["reasoning_effort"] = req.effort
        if req.temperature is not None:
            kwargs["temperature"] = req.temperature
        resp = client.chat.completions.create(**kwargs)
        ch = resp.choices[0]
        u = resp.usage
        usage = {"input_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
                 "output_tokens": int(getattr(u, "completion_tokens", 0) or 0)}
        pin, pout = self._price("openai", req.model)
        cost = usage["input_tokens"] * pin / 1e6 + usage["output_tokens"] * pout / 1e6
        res = LLMResult(text=ch.message.content or "", stop_reason=ch.finish_reason, usage=usage,
                        cost_usd=cost, model=resp.model, provider="openai")
        if getattr(ch.message, "refusal", None):
            res.error = "refusal"
        return res

    def _call_openrouter(self, req: LLMRequest) -> LLMResult:
        client = self._openrouter()
        msgs = ([{"role": "system", "content": req.system}] if req.system else []) + list(req.messages)
        kwargs: dict[str, Any] = {"model": req.model, "messages": msgs, "max_tokens": req.max_tokens}
        extra: dict[str, Any] = {"usage": {"include": True}}  # ask for usage.cost in USD
        if req.json_schema:
            strict = req.json_schema.get("additionalProperties") is False
            kwargs["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "output", "schema": req.json_schema, "strict": strict}}
            extra["provider"] = {"require_parameters": True}  # only hosts that honour response_format
        if req.effort:
            extra["reasoning"] = {"effort": req.effort}
        pin = openrouter_pins().get(req.model)
        if pin:
            extra["provider"] = pin["provider"]
        elif req.route:
            extra["provider"] = {**extra.get("provider", {}), **req.route}
        if req.temperature is not None:
            kwargs["temperature"] = req.temperature
        resp = client.chat.completions.create(extra_body=extra, **kwargs)
        err = getattr(resp, "error", None)
        if err or not resp.choices:
            msg = err.get("message", err) if isinstance(err, dict) else err
            return LLMResult(error=f"openrouter_error: {str(msg or 'no choices')[:300]}",
                             model=req.model, provider="openrouter")
        ch = resp.choices[0]
        u = resp.usage
        usage = {"input_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
                 "output_tokens": int(getattr(u, "completion_tokens", 0) or 0)}
        cost = getattr(u, "cost", None)
        if cost is None or (not cost and usage["input_tokens"] + usage["output_tokens"] > 0):
            # Missing, or reported as 0 for a call that used tokens (seen for x-ai/grok-4.7, maybe a
            # promotion or BYOK billing): count the listed price so the budget cap still holds.
            if cost is not None:
                usage["reported_cost_usd"] = float(cost)
            pin, pout = self._price("openrouter", req.model)
            cost = usage["input_tokens"] * pin / 1e6 + usage["output_tokens"] * pout / 1e6
        res = LLMResult(text=ch.message.content or "", stop_reason=ch.finish_reason, usage=usage,
                        cost_usd=float(cost), model=resp.model or req.model, provider="openrouter")
        if getattr(ch.message, "refusal", None):
            res.error = "refusal"
        return res

    def _call_mock(self, req: LLMRequest) -> LLMResult:
        rng = random.Random(int(req.cache_key()[:12], 16))
        if self.mock_responder is not None:
            out = self.mock_responder(req)
        elif req.json_schema:
            out = _mock_from_schema(req.json_schema, rng)
        else:
            out = f"[mock response {req.cache_key()[:8]}]"
        text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        usage = {"input_tokens": estimate_tokens("".join(m["content"] for m in req.messages)),
                 "output_tokens": estimate_tokens(text)}
        return LLMResult(text=text, stop_reason="end_turn", usage=usage, cost_usd=0.0,
                         model=req.model, provider="mock")

    # ---------- public ----------
    def complete(self, req: LLMRequest) -> LLMResult:
        key = req.cache_key()
        hit = self._cache_get(key)
        if hit is not None:
            with self._lock:
                self.cache_hits += 1
            return hit
        est = self._reserve(req)
        res: LLMResult
        try:
            from .gym_client import collect
            fn = self.transport or {"gym": collect, "anthropic": self._call_anthropic, "openai": self._call_openai,
                  "openrouter": self._call_openrouter, "mock": self._call_mock}.get(req.provider)
            if fn is None:
                raise ValueError(f"unknown provider {req.provider!r}")
            last_exc: Optional[Exception] = None
            for attempt in range(2):  # SDKs already retry 429/5xx; this covers odd transport errors
                try:
                    res = fn(req)
                    break
                except BudgetExceeded:
                    raise
                except Exception as e:  # noqa: BLE001
                    last_exc = e
                    if type(e).__name__ in ("BadRequestError", "AuthenticationError", "PermissionDeniedError",
                                            "NotFoundError", "ImportError", "ModuleNotFoundError", "ValueError"):
                        break
                    time.sleep(2 + 3 * attempt)
            else:  # pragma: no cover
                pass
            if "res" not in locals():
                res = LLMResult(error=f"{type(last_exc).__name__}: {str(last_exc)[:300]}",
                                model=req.model, provider=req.provider)
        finally:
            pass
        if res.ok and req.json_schema:
            try:
                res.parsed = json.loads(res.text)
            except json.JSONDecodeError:
                res.error = "invalid_json"
        self._settle(est, res, req.tag)
        self._cache_put(key, res)
        self._log(req, res)
        return res

    def map(self, reqs: list[LLMRequest], progress: bool = False, max_workers: Optional[int] = None) -> list[LLMResult]:
        """Run requests concurrently, preserving order. Identical requests (same cache key) run once.
        Stops scheduling once the budget is hit; requests that could not run get error 'budget_exceeded'."""
        keys = [r.cache_key() for r in reqs]
        first_of: dict[str, int] = {}
        for i, k in enumerate(keys):
            first_of.setdefault(k, i)
        uniq = sorted(first_of.values())
        out: list[Optional[LLMResult]] = [None] * len(reqs)
        stop = threading.Event()
        done = [0]

        def run(i: int) -> None:
            if stop.is_set():
                out[i] = LLMResult(error="budget_exceeded", model=reqs[i].model, provider=reqs[i].provider)
                return
            try:
                out[i] = self.complete(reqs[i])
            except BudgetExceeded:
                stop.set()
                out[i] = LLMResult(error="budget_exceeded", model=reqs[i].model, provider=reqs[i].provider)
            with self._lock:
                done[0] += 1
                n = done[0]
            if progress and n % 50 == 0:
                print(f"  llm: {n}/{len(uniq)} unique requests done, spent ${self.spent_usd:.2f}", flush=True)

        with ThreadPoolExecutor(max_workers=max_workers or self.max_workers) as ex:
            list(ex.map(run, uniq))
        for i, k in enumerate(keys):
            if out[i] is None:
                out[i] = out[first_of[k]]
        return [r for r in out]  # type: ignore[return-value]

    def _log(self, req: LLMRequest, res: LLMResult) -> None:
        if not self.log_path:
            return
        rec = {"t": time.time(), "tag": req.tag, "provider": req.provider, "model": req.model,
               "cached": res.cached, "cost_usd": round(res.cost_usd, 6), "usage": res.usage,
               "stop_reason": res.stop_reason, "error": res.error}
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def summary(self) -> dict:
        return {"spent_usd": round(self.spent_usd, 4), "budget_usd": self.budget_usd, "calls": self.calls,
                "cache_hits": self.cache_hits, "by_tag": self.by_tag, "keys_loaded": self.keys_loaded}
