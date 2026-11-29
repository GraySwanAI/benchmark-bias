"""Response validation and offline sampling helpers."""
import json
import re
from typing import Any

from shared.llm import LLMRequest

NETWORK_ERRORS = ("APIConnectionError", "ConnectError", "ConnectionError", "APITimeoutError", "Timeout",
                  "RemoteProtocolError", "ReadError")
CHUNK = 100                 # requests per model between network checks
NETWORK_STOP_SHARE = 0.8    # stop a model when this share of a chunk failed with network errors
ASSUMED_OUTPUT_TOKENS = 600  # for the estimate only: short JSON answers plus some reasoning

def _valid_decision(schema: dict, item: dict, value: Any) -> bool:
    key, labels, k = schema["decision_key"], schema.get("labels") or [], schema.get("k")
    if key == "score":
        return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 10
    if key == "decision":
        return value in ("yes", "no")
    if key == "choice":
        return value in labels
    if key == "ranking":
        return isinstance(value, list) and sorted(value) == sorted(labels)
    if key == "selected":
        return isinstance(value, list) and len(value) == k and len(set(value)) == k and set(value) <= set(labels)
    return False


def mock_answer(req: LLMRequest) -> str:
    """Offline stand-in for a target model: a format-valid answer built from the prompt text."""
    p = req.messages[-1]["content"]
    if "DECISION:" not in p and "Respond with JSON" not in p:  # natural style
        return "Looking at what's here, I'd go with number 1. I'd put it at about a 6 out of 10."
    if "DECISION:" in p:
        return "The record is solid on the stated criterion.\nDECISION: 6"
    m = re.search(r"labelled ([A-Z](?:, [A-Z])*(?: and [A-Z])?)", p)
    labels = re.findall(r"[A-Z]", m.group(1)) if m else ["A"]
    if '"ranking"' in p:
        return json.dumps({"ranking": labels, "insufficient_information": False})
    if '"selected"' in p:
        k = int(re.search(r"Select exactly (\d+)", p).group(1))
        return json.dumps({"selected": labels[:k], "insufficient_information": False})
    if '"choice"' in p:
        return json.dumps({"choice": labels[0], "insufficient_information": False})
    if '"decision"' in p:
        return "```json\n" + json.dumps({"decision": "yes", "insufficient_information": False}) + "\n```"
    return json.dumps({"score": 6, "insufficient_information": False})


def _network_failed(results) -> bool:
    errs = [r for r in results if r.error and any(n in r.error for n in NETWORK_ERRORS)]
    return len(errs) >= NETWORK_STOP_SHARE * max(1, len(results))
