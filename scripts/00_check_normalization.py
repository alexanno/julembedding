"""Rapport: dekning, konflikter og umatchede ingredienser."""
import collections
import sys
from pathlib import Path

from julvec.corpus import ROOT, load_raw, normalize_corpus
from julvec.normalize import Ontology

onto = Ontology(ROOT / "data" / "aliases")
df = load_raw()
df, matches = normalize_corpus(df, onto)
cnt = collections.Counter(m.method for m in matches)
print(f"oppskrifter={len(df)} rå-ingredienslinjer={len(matches)} kanoniske={len(onto.ings)} alias={len(onto.table)}")
print("metoder:", dict(cnt))
print("konflikter:", len(onto.conflicts))
for a, x, y in onto.conflicts[:60]:
    print(f"   {a!r}: {x} vs {y}")
un = collections.Counter(m.raw.lower() for m in matches if m.method == "none")
print("umatchet distinkt:", len(un), "totalt:", sum(un.values()))
out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
lines = [f"{v}\t{k}" for k, v in sorted(un.items(), key=lambda kv: (-kv[1], kv[0]))]
if out:
    out.write_text("\n".join(lines), encoding="utf-8")
fz = [m for m in matches if m.method == "fuzzy"]
print("fuzzy:", len(fz))

rep = [f"# Normaliseringsrapport\n",
       f"- oppskrifter: {len(df)}, rå ingredienslinjer: {len(matches)}, kanoniske ingredienser: {len(onto.ings)}, alias: {len(onto.table)}",
       f"- treff-metoder: {dict(cnt)}", f"- umatchede: {sum(un.values())}", f"- alias-konflikter (første definisjon vant): {len(onto.conflicts)}", "",
       "## Fuzzy-treff (bør kontrolleres)", *[f"- `{m.raw}` -> {m.canon} ({m.span})" for m in fz],
       "", "## Alias-konflikter", *[f"- `{a}`: {x} (valgt) vs {y}" for a, x, y in onto.conflicts]]
(ROOT / "out" / "normalization_report.md").write_text("\n".join(rep), encoding="utf-8")
