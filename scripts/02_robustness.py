"""Stresstest av normaliseringen: forstyrr rå-strenger og mål hvor mye som gjenfinnes."""
import random
import numpy as np
from julvec.corpus import ROOT, load_raw
from julvec.normalize import Ontology

onto = Ontology(ROOT / "data" / "aliases")
df = load_raw()
rng = random.Random(1)

def typo(s):
    out = []
    for w in s.split(" "):
        if len(w) >= 6 and rng.random() < 0.7:
            i = rng.randrange(1, len(w) - 1)
            op = rng.choice(["del", "swap", "dup"])
            w = w[:i] + w[i + 1:] if op == "del" else (w[:i] + w[i + 1] + w[i] + w[i + 2:] if op == "swap" else w[:i] + w[i] + w[i:])
        out.append(w)
    return " ".join(out)

PERT = {
    "ingen (baseline)": lambda s: s,
    "STORE BOKSTAVER": lambda s: s.upper(),
    "mengde foran ('2 dl ...')": lambda s: rng.choice(["2 dl ", "200 g ", "1 ts ", "ca. 3 ss ", "500 g "]) + s,
    "kommentar etter (', finely chopped')": lambda s: s + rng.choice([", finely chopped", " (fresh)", " til pynt", ", finhakket"]),
    "stavefeil (1 tegn i lange ord)": typo,
    "alt samtidig": lambda s: rng.choice(["1 dl ", "100 g "]) + typo(s).upper() + " (fresh)",
}
res = {}
for name, f in PERT.items():
    hit = tot = exact = 0
    for raws, country in zip(df.raw, df.country):
        for r in raws:
            base = set(onto.match(r, country=country).canon)
            if not base:
                continue
            got = set(onto.match(f(r), country=country).canon)
            tot += 1
            exact += got == base
            hit += len(got & base) / len(got | base)
    res[name] = (exact / tot, hit / tot)
lines = ["| forstyrrelse | identisk ingrediens-sett | snitt-Jaccard |", "|---|---:|---:|"]
for k, (e, j) in res.items():
    lines.append(f"| {k} | {e:.1%} | {j:.3f} |")
print("\n".join(lines))
(ROOT / "out" / "robustness.md").write_text("\n".join(lines) + "\n")
