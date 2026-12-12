"""Last oppskrifter, normaliser ingredienser, bygg tabell."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .normalize import Ontology, split_ingredients

ROOT = Path(__file__).resolve().parents[2]

REGION = {
    **dict.fromkeys(["Norway", "Sweden", "Denmark", "Finland", "Iceland"], "Nordic"),
    **dict.fromkeys(["United Kingdom", "Ireland"], "British Isles"),
    **dict.fromkeys(["France", "Netherlands", "Belgium"], "Western Europe"),
    **dict.fromkeys(["Germany", "Austria", "Switzerland", "Poland", "Czechia", "Slovakia", "Hungary"], "Central Europe"),
    **dict.fromkeys(["Italy", "Spain", "Portugal", "Malta", "Greece", "Cyprus", "Croatia", "Slovenia", "Serbia", "Bulgaria", "Romania"], "Southern Europe"),
    **dict.fromkeys(["Ukraine", "Russia", "Estonia", "Latvia", "Lithuania", "Georgia", "Armenia"], "Eastern Europe"),
    **dict.fromkeys(["United States", "Canada"], "North America"),
    **dict.fromkeys(["Mexico", "Peru", "Puerto Rico", "Chile", "Venezuela", "Colombia", "Brazil", "Argentina", "Cuba", "Jamaica", "Trinidad and Tobago", "Dominican Republic"], "Latin America"),
    **dict.fromkeys(["Philippines", "Japan", "South Korea", "China", "India", "Indonesia", "Thailand", "Vietnam", "Sri Lanka"], "Asia"),
    **dict.fromkeys(["Iran", "Lebanon", "Palestine", "Syria", "Egypt", "Morocco", "Tunisia"], "Middle East & N. Africa"),
    **dict.fromkeys(["Ethiopia", "South Africa", "Nigeria", "Ghana", "Kenya", "Zimbabwe", "Madagascar", "Mauritius", "Democratic Republic of the Congo", "Uganda"], "Sub-Saharan Africa"),
    **dict.fromkeys(["Australia", "New Zealand", "Samoa", "Fiji", "Tonga", "Papua New Guinea", "French Polynesia"], "Oceania"),
}


def load_raw(recipe_dir: Path | None = None) -> pd.DataFrame:
    rows = []
    for f in sorted((recipe_dir or ROOT / "data" / "recipes").glob("*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, country, typ, ings = (x.strip() for x in line.split("|"))
            rows.append(dict(name=name, country=country, type=typ, raw=split_ingredients(ings), file=f.name))
    df = pd.DataFrame(rows)
    df.insert(0, "id", range(len(df)))
    df["region"] = df.country.map(REGION)
    missing = df[df.region.isna()].country.unique()
    assert len(missing) == 0, f"Land uten region: {missing}"
    return df


def normalize_corpus(df: pd.DataFrame, onto: Ontology):
    """Returnerer (df med 'ings' + 'n_raw'), liste av alle Match-objekter."""
    ings, matches = [], []
    for raws, country in zip(df.raw, df.country):
        seen: list[str] = []
        for r in raws:
            m = onto.match(r, country=country)
            matches.append(m)
            for c in m.canon:
                if c not in seen:
                    seen.append(c)
        ings.append(seen)
    out = df.copy()
    out["ings"] = ings
    out["n_raw"] = out.raw.map(len)
    out["n_ing"] = out.ings.map(len)
    return out, matches
