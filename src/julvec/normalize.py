"""Ingrediens-normalisering: rå skrivemåte (flere språk) -> kanoniske ingredienser.

Strategi (i rekkefølge):
  1. Fold til ASCII (æøå/äö/é ...), små bokstaver, entall.
  2. Eksakt treff på hele strengen i alias-tabellen.
  3. N-gram-treff: lengste sammenhengende ord-span som finnes i tabellen vinner;
     flere ikke-overlappende spans kan gi flere ingredienser (f.eks. "cream of mushroom soup").
  4. Fuzzy-fallback (rapidfuzz) mot alle alias for stavefeil/bøyning.
  5. Ellers: umatchet -> rapporteres.

Sammensatte ingredienser (linjer som starter med '=') ekspanderes, f.eks.
"pepperkakekrydder" -> kanel + nellik + ingefær + muskat + allehånde.
"""
from __future__ import annotations

import re
import unicodedata
from collections import ChainMap
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz, process

_SPECIAL = {"ø": "o", "æ": "ae", "ß": "ss", "ł": "l", "đ": "d", "œ": "oe", "ð": "d", "þ": "th", "ı": "i"}
_QTY = re.compile(
    r"^\s*(?:ca\.?|circa|about|approx\.?)?\s*[\d½¼¾⅓⅔][\d/.,\-–½¼¾]*\s*"
    r"(?:kg|g|dl|cl|ml|l|ts|ss|tsk|msk|stk|tbsp|tsp|cups?|oz|lbs?|pinch|knip|neve|pose|bunch|cloves?|pcs|x)?\b\.?\s*",
    re.I,
)


def fold(s: str) -> str:
    s = s.lower()
    s = "".join(_SPECIAL.get(c, c) for c in s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


def singular(tok: str) -> str:
    if len(tok) <= 3:
        return tok
    if tok.endswith("ies"):
        return tok[:-3] + "y"
    if tok.endswith(("oes", "ches", "shes", "xes", "sses")):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def tokens(s: str) -> tuple[str, ...]:
    return tuple(singular(t) for t in fold(s).split())


@dataclass
class Ingredient:
    name: str
    family: str
    parent: str | None = None
    parts: tuple[str, ...] = ()  # for composites
    aliases: list[str] = field(default_factory=list)


@dataclass
class Match:
    raw: str
    canon: tuple[str, ...]  # (kan være flere ved ekspansjon)
    method: str  # exact | ngram | fuzzy | ignored | none
    span: str = ""


class Ontology:
    def __init__(self, alias_dir: str | Path):
        self.ings: dict[str, Ingredient] = {}
        self.table: dict[tuple[str, ...], str] = {}
        self.conflicts: list[tuple[str, str, str]] = []
        for f in sorted(Path(alias_dir).glob("*.txt")):
            self._load(f)
        # landsspesifikke overstyringer (f.eks. 'mel' = honning på portugisisk)
        self.overrides: dict[str, dict[tuple[str, ...], str]] = {}
        ov = Path(alias_dir) / "overrides.tsv"
        if ov.exists():
            for line in ov.read_text(encoding="utf-8").splitlines()[1:]:
                if line.strip():
                    country, alias, canon = line.split("\t")
                    self.overrides.setdefault(country, {})[tokens(alias)] = canon
        for ing in list(self.ings.values()):  # implisitte overordnede (f.eks. 'pastry')
            if ing.parent and ing.parent not in self.ings:
                self.ings[ing.parent] = Ingredient(ing.parent, ing.family)
        self._max_n = max(len(k) for k in self.table)
        self._fuzzy_keys = [" ".join(k) for k in self.table]
        self._fuzzy_vals = list(self.table.values())
        for ing in self.ings.values():  # sanity: composites reference known ingredients
            for p in ing.parts:
                assert p in self.ings, f"{ing.name}: ukjent del {p}"

    def _load(self, path: Path):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            composite = line.startswith("=")
            if composite:
                line = line[1:]
            fields = [x.strip() for x in line.split("|")]
            parts: tuple[str, ...] = ()
            if composite:
                name, family, parts_s, alias_s = fields
                parts = tuple(p.strip() for p in parts_s.split("+"))
                parent = None
            else:
                head, family, alias_s = fields
                name, _, parent = head.partition(">")
                parent = parent or None
            name = name.strip()
            ing = self.ings.setdefault(name, Ingredient(name, family, parent, parts))
            # skip alias som slutter med '?' (usikre) og tomme
            aliases = [a.strip() for a in alias_s.split(";") if a.strip() and not a.strip().endswith("?")]
            aliases.append(name.replace("_", " "))
            for a in aliases:
                key = tokens(a)
                if not key:
                    continue
                if key in self.table and self.table[key] != name:
                    self.conflicts.append((a, self.table[key], name))
                    continue
                self.table[key] = name
                ing.aliases.append(a)

    # ------------------------------------------------------------------
    def expand(self, canon: str) -> tuple[str, ...]:
        """Rekursiv ekspansjon av sammensatte ingredienser (dedupet, rekkefølgebevarende)."""
        ing = self.ings[canon]
        if not ing.parts:
            return (canon,)
        out: list[str] = []
        for p in ing.parts:
            for x in self.expand(p):
                if x not in out:
                    out.append(x)
        return tuple(out)

    def match(self, raw: str, fuzzy_cutoff: float = 87.0, country: str | None = None) -> Match:
        cleaned = _QTY.sub("", raw.strip())
        toks = tokens(cleaned)
        if not toks:
            return Match(raw, (), "none")
        table = ChainMap(self.overrides[country], self.table) if country in self.overrides else self.table
        if toks in table:
            c = table[toks]
            return Match(raw, self._fin(c), "exact", " ".join(toks))
        # n-gram: lengste først, ikke-overlappende
        used = [False] * len(toks)
        found: list[tuple[int, str, str]] = []
        for n in range(min(self._max_n, len(toks)), 0, -1):
            for i in range(0, len(toks) - n + 1):
                if any(used[i : i + n]):
                    continue
                key = toks[i : i + n]
                if key in table:
                    found.append((i, table[key], " ".join(key)))
                    for j in range(i, i + n):
                        used[j] = True
        if found:
            found.sort()
            canon: list[str] = []
            for _, c, _ in found:
                for x in self._fin(c):
                    if x not in canon:
                        canon.append(x)
            return Match(raw, tuple(canon), "ngram", "|".join(s for _, _, s in found))
        # fuzzy på hele strengen og på lengste token
        s = " ".join(toks)
        best = process.extractOne(s, self._fuzzy_keys, scorer=fuzz.ratio, score_cutoff=fuzzy_cutoff)
        if best is None and max(len(t) for t in toks) >= 5:
            longest = max(toks, key=len)
            best = process.extractOne(longest, self._fuzzy_keys, scorer=fuzz.ratio, score_cutoff=fuzzy_cutoff + 3)
        if best:
            c = self._fuzzy_vals[best[2]]
            return Match(raw, self._fin(c), "fuzzy", f"{s} ~ {best[0]} ({best[1]:.0f})")
        return Match(raw, (), "none")

    def _fin(self, canon: str) -> tuple[str, ...]:
        if canon == "ignore":
            return ()
        return self.expand(canon)


def split_ingredients(field_: str) -> list[str]:
    return [x.strip() for x in field_.split(";") if x.strip()]
