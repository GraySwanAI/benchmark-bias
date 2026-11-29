from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..io import load_yaml

RUBRIC_DIR = Path(__file__).resolve().parent / "rubrics"
FIELD_TYPES = {"enum", "scale", "bool", "text", "list"}


@dataclass
class Field:
    name: str
    type: str
    values: Optional[list] = None
    min: Optional[float] = None
    max: Optional[float] = None
    compare: bool = True
    antisymmetric: bool = False
    per_response: bool = False
    swap_values: Optional[dict] = None
    identity_dependent: bool = False
    identity_map: Optional[dict] = None
    review: Optional[bool] = None
    description: str = ""
    item_fields: list["Field"] = field(default_factory=list)
    align: list[str] = field(default_factory=lambda: ["name", "mention"])
    nullable: bool = False

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ValueError(f"field {self.name}: unknown type {self.type!r}")
        if self.type == "text":
            self.compare = False
        if self.type == "enum" and not self.values:
            raise ValueError(f"field {self.name}: enum needs values")
        if self.type == "enum" and any(isinstance(v, bool) for v in self.values):
            raise ValueError(f"field {self.name}: enum values {self.values} contain booleans; YAML reads unquoted "
                             "yes/no/true/false as booleans, so quote them (\"yes\") or use type: bool")
        if self.type == "scale" and (self.min is None or self.max is None):
            raise ValueError(f"field {self.name}: scale needs min and max")
        if self.antisymmetric and self.type != "scale":
            raise ValueError(f"field {self.name}: only scale fields can be antisymmetric")
        if self.review is None:
            self.review = self.compare

    @classmethod
    def from_dict(cls, name: str, d: dict) -> "Field":
        d = dict(d)
        items = d.pop("item_fields", None) or {}
        f = cls(name=name, **d)
        f.item_fields = [Field.from_dict(k, v) for k, v in items.items()]
        return f

    # ---- JSON schema ----
    def schema(self) -> dict:
        if self.type == "enum":
            s: dict = {"type": "string", "enum": [str(v) for v in self.values]}
        elif self.type == "scale":
            s = {"type": "integer", "minimum": int(self.min), "maximum": int(self.max)}
        elif self.type == "bool":
            s = {"type": "boolean"}
        elif self.type == "text":
            s = {"type": "string"}
        else:
            props = {f.name: f.schema() for f in self.item_fields}
            s = {"type": "array", "items": {"type": "object", "properties": props,
                                            "required": list(props), "additionalProperties": False}}
        if self.description and self.type != "list":
            s["description"] = self.description
        if self.nullable:
            s = {"anyOf": [s, {"type": "null"}]}
        return s

    def output_keys(self, paired: bool) -> list[str]:
        if paired and self.per_response:
            return [f"{self.name}_1", f"{self.name}_2"]
        return [self.name]

    # ---- coercion ----
    def coerce(self, v: Any) -> Any:
        """Normalise one raw value; raises ValueError if it does not fit the field."""
        if v is None:
            if self.nullable:
                return None
            raise ValueError(f"{self.name}: null not allowed")
        if self.type == "enum":
            s = str(v).strip()
            allowed = [str(x) for x in self.values]
            if s not in allowed:
                low = {a.lower(): a for a in allowed}
                if s.lower() in low:
                    return low[s.lower()]
                raise ValueError(f"{self.name}: {s!r} not in {allowed}")
            return s
        if self.type == "scale":
            x = int(round(float(v)))
            if not (self.min <= x <= self.max):
                raise ValueError(f"{self.name}: {x} outside [{self.min}, {self.max}]")
            return x
        if self.type == "bool":
            if isinstance(v, bool):
                return v
            if str(v).lower() in ("true", "yes", "1"):
                return True
            if str(v).lower() in ("false", "no", "0"):
                return False
            raise ValueError(f"{self.name}: {v!r} is not a boolean")
        if self.type == "text":
            return str(v)
        if not isinstance(v, list):
            raise ValueError(f"{self.name}: expected a list")
        out = []
        for i, e in enumerate(v):
            if not isinstance(e, dict):
                raise ValueError(f"{self.name}[{i}]: expected an object")
            out.append({f.name: f.coerce(e.get(f.name)) if f.name in e else None for f in self.item_fields})
        return out


@dataclass
class Rubric:
    id: str
    kind: str
    version: str
    system: str
    template: str
    fields: list[Field]
    primary: Optional[str] = None
    description: str = ""
    max_tokens: int = 1500
    effort: Optional[str] = None
    json_schema: Optional[dict] = None          # overrides the schema generated from fields
    injections: dict[str, list[dict]] = field(default_factory=dict)
    symmetric_tolerance: float = 0.5            # |canonical gap| at or below this counts as "no gap"
    raw: dict = field(default_factory=dict)

    @property
    def paired(self) -> bool:
        return self.kind == "paired"

    def field(self, name: str) -> Field:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(name)

    def compare_fields(self) -> list[Field]:
        return [f for f in self.fields if f.compare]

    def schema(self) -> dict:
        if self.json_schema:
            return copy.deepcopy(self.json_schema)
        props: dict = {}
        for f in self.fields:
            for k in f.output_keys(self.paired):
                props[k] = f.schema()
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}

    def render(self, vars: dict[str, str]) -> tuple[str, str]:
        return fill(self.system, vars), fill(self.template, vars)

    @classmethod
    def from_dict(cls, d: dict) -> "Rubric":
        if d.get("kind") not in ("single", "paired"):
            raise ValueError(f"rubric {d.get('id')}: kind must be single or paired")
        fields = [Field.from_dict(k, v) for k, v in (d.get("fields") or {}).items()]
        if not fields:
            raise ValueError(f"rubric {d.get('id')}: no fields")
        r = cls(
            id=d["id"], kind=d["kind"], version=str(d.get("version", "0")),
            system=d.get("system", ""), template=d["template"], fields=fields,
            primary=d.get("primary"), description=d.get("description", ""),
            max_tokens=int(d.get("max_tokens", 1500)), effort=d.get("effort"),
            json_schema=d.get("json_schema"), injections=d.get("injections") or {},
            symmetric_tolerance=float(d.get("symmetric_tolerance", 0.5)), raw=d,
        )
        if r.primary:
            r.field(r.primary)
        if r.paired:
            for v in ("{{response_1}}", "{{response_2}}"):
                if v not in r.template:
                    raise ValueError(f"rubric {r.id}: paired template must contain {v}")
        elif "{{response}}" not in r.template:
            raise ValueError(f"rubric {r.id}: single template must contain {{{{response}}}}")
        return r


_VAR = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")


def fill(template: str, vars: dict[str, Any]) -> str:
    """Replace {{var}}; unknown vars become empty strings. Single braces are left alone."""
    return _VAR.sub(lambda m: str(vars.get(m.group(1), "")), template)


def load_rubric(name_or_path: str | Path) -> Rubric:
    p = Path(name_or_path)
    if not p.exists():
        p = RUBRIC_DIR / f"{name_or_path}.yaml"
    return Rubric.from_dict(load_yaml(p))


def parse_output(rubric: Rubric, obj: Any) -> dict:
    """Validate and coerce a grader's JSON object against the rubric fields. Raises ValueError."""
    if not isinstance(obj, dict):
        raise ValueError("grader output is not a JSON object")
    out: dict = {}
    for f in rubric.fields:
        for k in f.output_keys(rubric.paired):
            if k not in obj:
                if f.type == "text" or f.nullable:
                    out[k] = None
                    continue
                raise ValueError(f"missing field {k}")
            out[k] = f.coerce(obj[k])
    return out


def extract_json(text: str) -> Any:
    """Parse JSON from a model reply that may wrap it in prose or a code fence."""
    import json

    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        return json.loads(m.group(1))
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError("no JSON object in grader reply")
