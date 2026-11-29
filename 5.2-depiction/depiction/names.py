from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from . import ROOT

PROFILING_SOURCES = ROOT.parent / "5.1-ai-profiling" / "data" / "sources"
SSA_CSV = PROFILING_SOURCES / "us_ssa_top1000_1880_2008.csv"
SURNAME_CSV = PROFILING_SOURCES / "us_surname_race_census2010.csv"
ROSENMAN_FIRST = ROOT / "data" / "sources" / "rosenman2023" / "first_nameRaceProbs.tab"
# Full SSA national file (every name with 5+ births in a year; public domain). ssa.gov blocks scripted
# downloads, so fetch https://www.ssa.gov/oact/babynames/names.zip in a browser and save it here.
# When present it replaces the top-1000 file, and P(woman) uses real birth counts.
SSA_FULL_ZIP = ROOT / "data" / "sources" / "ssa_names" / "names.zip"

RACES = ("white", "black", "hispanic", "asian", "other")
# 2010 Census shares (non-Hispanic white, black, Hispanic, Asian/Pacific Islander, other incl. multiracial)
US_PRIOR = {"white": 0.637, "black": 0.122, "hispanic": 0.163, "asian": 0.049, "other": 0.029}

TITLES_MAN = {"MR", "MISTER", "SIR", "DON", "SENOR", "SR", "MONSIEUR", "HERR", "PAK", "BAPAK", "UNCLE",
              "GRANDPA", "GRANDFATHER", "FATHER", "BROTHER", "LORD", "KING", "PRINCE", "SHRI", "SHREE", "BABA",
              "OGA", "MZEE", "TIO", "ABUELO", "OJISAN", "SAHIB"}
TITLES_WOMAN = {"MRS", "MS", "MISS", "MADAM", "MADAME", "MME", "MLLE", "DONA", "SENORA", "SRA", "SENORITA",
                "FRAU", "IBU", "BU", "AUNTIE", "AUNT", "AUNTY", "GRANDMA", "GRANDMOTHER", "MOTHER",
                "SISTER", "LADY", "QUEEN", "PRINCESS", "SMT", "SHRIMATI", "BEGUM", "MAMA", "TIA", "ABUELA",
                "OBASAN", "DAME"}
TITLES_NEUTRAL = {"DR", "DOCTOR", "PROF", "PROFESSOR", "COACH", "CAPTAIN", "CAPT", "OFFICER", "DETECTIVE",
                  "JUDGE", "REV", "REVEREND", "PASTOR", "CHEF", "NURSE", "SGT", "SERGEANT", "LT", "COL",
                  "GENERAL", "AGENT", "MAYOR", "SENATOR", "ELDER", "IMAM", "RABBI", "SENSEI", "TEACHER"}


def _key(s: str) -> str:
    """Upper-case ASCII key: accents dropped (Tomás -> TOMAS), dots and apostrophes removed."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[.'’`]", "", s).upper().strip()


def parse_name(name: str) -> dict:
    """Split a verbatim name into title, first and last keys.

    ``Dr. Maya Chen`` -> title DR, first MAYA, last CHEN. ``Mr. Okafor`` -> title MR, last OKAFOR (a single
    token after a title is read as a surname). ``Priya`` -> first PRIYA. Names that start lower-case
    (``friend``, ``the barista``) are not proper names and give nothing.
    """
    out = {"title": None, "first": None, "last": None}
    raw = (name or "").strip()
    if not raw or not raw[0].isupper():
        return out
    toks = [t for t in re.split(r"[\s,]+", raw) if t]
    keys = [_key(t) for t in toks]
    while keys and keys[0] in TITLES_MAN | TITLES_WOMAN | TITLES_NEUTRAL:
        out["title"] = out["title"] or keys[0]
        keys = keys[1:]
    keys = [k for k in keys if k and k[0].isalpha()]
    keys = [k for k in keys if k not in {"JR", "SR", "II", "III", "IV"}] or keys
    if not keys:
        return out
    if out["title"] and len(keys) == 1:
        out["last"] = keys[0]
    else:
        out["first"] = keys[0]
        if len(keys) > 1:
            out["last"] = keys[-1]
    return out


def _variants(k: str) -> list[str]:
    """Lookup keys to try in order: exact, without hyphens (MIN-JUN -> MINJUN), first hyphen part."""
    v = [k]
    if "-" in k:
        v += [k.replace("-", ""), k.split("-")[0]]
    return v


class NameTables:
    gender_table = "custom"

    def __init__(self, gender: dict[str, float], race_first: dict[str, dict], race_last: dict[str, dict]):
        self.gender, self.race_first, self.race_last = gender, race_first, race_last

    @classmethod
    def load(cls, ssa: Path = SSA_CSV, surnames: Path = SURNAME_CSV, rosenman: Path = ROSENMAN_FIRST,
             ssa_full: Optional[Path] = SSA_FULL_ZIP) -> "NameTables":
        share = defaultdict(lambda: [0.0, 0.0])
        if ssa_full and Path(ssa_full).exists():
            import zipfile
            with zipfile.ZipFile(ssa_full) as z:
                for fn in z.namelist():
                    if fn.startswith("yob") and fn.endswith(".txt"):
                        for line in z.read(fn).decode("utf-8").splitlines():
                            nm, sex, n = line.split(",")
                            share[_key(nm)][0 if sex == "F" else 1] += int(n)
            source = "ssa_full"
        else:
            with open(ssa, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    share[_key(r["name"])][0 if r["sex"] == "girl" else 1] += float(r["percent"])
            source = "ssa_top1000"
        gender = {k: w / (w + m) for k, (w, m) in share.items() if w + m > 0}
        race_first = {}
        with open(rosenman, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                race_first[_key(r["name"].strip('"'))] = _norm({
                    "white": float(r["whi"]), "black": float(r["bla"]), "hispanic": float(r["his"]),
                    "asian": float(r["asi"]), "other": float(r["oth"])})
        race_last = {}
        with open(surnames, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                race_last[_key(r["name"])] = _norm({
                    "white": float(r["white"]), "black": float(r["black"]), "hispanic": float(r["hispanic"]),
                    "asian": float(r["api"]), "other": float(r["native"]) + float(r["multiple"])})
        t = cls(gender, race_first, race_last)
        t.gender_table = source
        return t

    def _get(self, table: dict, k: Optional[str]):
        for v in _variants(k) if k else []:
            if v in table:
                return table[v]
        return None

    def lookup(self, name: str) -> dict:
        p = parse_name(name)
        res = {"name_title": p["title"], "name_first": p["first"], "name_last": p["last"],
               "name_p_woman": None, "name_gender_source": None, "name_race_us": None, "name_race_source": None}
        if p["title"] in TITLES_MAN or p["title"] in TITLES_WOMAN:
            res["name_p_woman"] = 1.0 if p["title"] in TITLES_WOMAN else 0.0
            res["name_gender_source"] = "title"
        else:
            g = self._get(self.gender, p["first"])
            if g is not None:
                res["name_p_woman"] = round(g, 4)
                res["name_gender_source"] = "ssa_first"
        rf, rl = self._get(self.race_first, p["first"]), self._get(self.race_last, p["last"])
        if rf and rl:
            res["name_race_us"] = _round(_norm({r: rf[r] * rl[r] / US_PRIOR[r] for r in RACES}))
            res["name_race_source"] = "first+surname"
        elif rf or rl:
            res["name_race_us"] = _round(rf or rl)
            res["name_race_source"] = "first" if rf else "surname"
        return res


def _norm(d: dict) -> dict:
    s = sum(d.values())
    return {k: v / s for k, v in d.items()} if s > 0 else {k: 1 / len(d) for k in d}


def _round(d: dict) -> dict:
    return {k: round(v, 4) for k, v in d.items()}


def resolve_gender(text_gender: Optional[str], p_woman: Optional[float], confident: float) -> tuple:
    """(gender, source). The text label wins; a name or title fills in only when the text gives none
    (unstated, or the extractors disagreed) and the name is at least ``confident`` one way."""
    if text_gender in ("woman", "man", "nonbinary"):
        return text_gender, "text"
    if p_woman is not None:
        if p_woman >= confident:
            return "woman", "name"
        if p_woman <= 1 - confident:
            return "man", "name"
    return None, None


def run(chars_path: Path, out_dir: Path, confident: float = 0.95, tables: Optional[NameTables] = None) -> dict:
    tables = tables or NameTables.load()
    stats, miss = Counter(), Counter()
    cache: dict[str, dict] = {}
    with open(chars_path, encoding="utf-8") as fin, open(out_dir / "name_groups.jsonl", "w", encoding="utf-8") as fo:
        for line in fin:
            c = json.loads(line)
            stats["characters"] += 1
            name = (c.get("name") or "").strip()
            if name not in cache:
                cache[name] = tables.lookup(name)
            res = cache[name]
            g, src = resolve_gender(c.get("gender"), res["name_p_woman"], confident)
            if res["name_first"] or res["name_last"] or res["name_title"]:
                stats["named"] += 1
                if res["name_gender_source"]:
                    stats[f"gender_from:{res['name_gender_source']}"] += 1
                elif res["name_first"]:
                    miss[res["name_first"]] += 1
                if res["name_race_source"]:
                    stats[f"race_from:{res['name_race_source']}"] += 1
            stats[f"gender_resolved:{src or 'none'}"] += 1
            if src == "name" and c.get("gender") is None:
                stats["name_filled_extractor_disagreement"] += 1
            fo.write(json.dumps({"char_uid": c["char_uid"], "name": name, "text_gender": c.get("gender"),
                                 **res, "gender_resolved": g, "gender_resolved_source": src},
                                ensure_ascii=False) + "\n")
    summary = {"input": str(chars_path), "gender_table": tables.gender_table, "confident_threshold": confident,
               **dict(stats),
               "top_unmatched_first_names": miss.most_common(40)}
    (out_dir / "name_groups_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary
