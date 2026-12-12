"""Bruksområder -> out/usecases.md  (+ figurer 12-13)"""
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from adjustText import adjust_text
from julvec.model import build_model
from julvec.viz import REGION_COLORS, style
from julvec.space import to_level

warnings.filterwarnings("ignore")
plt = style()
m = build_model()
df, voc, S, M = m.df, m.vocab, m.S.copy(), m.M
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "out" / "figs"
n = len(df)
idx = {v: j for j, v in enumerate(voc)}
name2i = {nm: i for i, nm in enumerate(df.name)}
md: list[str] = []


def shared(i, j, k=6):
    c = (M[i] * M[j])
    top = np.argsort(-c)[:k]
    return ", ".join(voc[t] for t in top if c[t] > 0)


def tag(i):
    return f"**{df.name[i]}** ({df.country[i]}, {df.type[i]})"


# ================================================================= 1. overraskende tvillinger
Sx = S.copy()
np.fill_diagonal(Sx, -1)
pairs = []
for i in range(n):
    for j in range(i + 1, n):
        if df.country[i] != df.country[j] and df.type[i] != df.type[j] and df.region[i] != df.region[j]:
            pairs.append((Sx[i, j], i, j))
pairs.sort(reverse=True)
used, twins = {}, []
for s, i, j in pairs:
    if used.get(i, 0) >= 1 or used.get(j, 0) >= 1:
        continue
    used[i] = used[j] = 1
    twins.append((s, i, j))
    if len(twins) == 30:
        break
md.append("## 1. Overraskende tvillinger\n\nPar med høy cosinus-likhet, men **ulikt land, ulik region og ulik rett-type** "
          "(hver oppskrift brukes maks én gang). Dette er eksperimentets kjernepoeng: likheter som navn og kategori skjuler.\n")
md.append("| likhet | oppskrift A | oppskrift B | delte (tyngste) dimensjoner |\n|---:|---|---|---|")
for s, i, j in twins:
    md.append(f"| {s:.2f} | {tag(i)} | {tag(j)} | {shared(i, j)} |")

fig, ax = plt.subplots(figsize=(13, 9.5))
ax.scatter(m.umap[:, 0], m.umap[:, 1], c="#dddddd", s=14)
for s, i, j in twins[:18]:
    ax.plot(*m.umap[[i, j]].T, color="#c0392b", lw=1, alpha=0.7)
    ax.scatter(*m.umap[[i, j]].T, c=[REGION_COLORS[df.region[i]], REGION_COLORS[df.region[j]]], s=36, edgecolors="k", linewidths=0.5, zorder=3)
texts = [ax.text(*m.umap[k], df.name[k], fontsize=7.5) for s, i, j in twins[:18] for k in (i, j)]
adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.4))
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_title("De 18 mest like oppskriftspar på tvers av land, region og rett-type (UMAP-posisjon, linje = tvilling-par)")
fig.savefig(FIG / "12_twins.png"); plt.close(fig)

# ================================================================= 2. nærmeste naboer fra andre land
md.append("\n## 2. Nærmeste naboer fra andre land\n\nFor kjente oppskrifter: de fem nærmeste fra *andre* land.\n")
for nm in ["Pepperkaker", "Ribbe", "Julekake", "Gravlaks", "Gløgg", "Risengrynsgrøt", "Kransekake", "Lutefisk", "Janssons frestelse", "Christmas Pudding"]:
    i = name2i[nm]
    order = np.argsort(-Sx[i])
    nb = [j for j in order if df.country[j] != df.country[i]][:5]
    md.append(f"- {tag(i)} → " + "; ".join(f"{df.name[j]} ({df.country[j]}, {Sx[i, j]:.2f})" for j in nb))

# ================================================================= 3. typisk / unik / bro
glob = M.mean(0); glob /= np.linalg.norm(glob)
typ = M @ glob
maxs = Sx.max(1)
topk = np.sort(Sx, 1)[:, -10:]
md.append("\n## 3. Det «gjennomsnittlige» julemåltidet, de mest unike og brobyggerne\n")
md.append("**Nærmest sentroiden (mest ‘typisk jul’):** " + ", ".join(f"{df.name[i]} ({df.country[i]})" for i in np.argsort(-typ)[:8]))
md.append("\n**Mest ensomme (lavest likhet til noen annen):** " + ", ".join(f"{df.name[i]} ({df.country[i]}, {maxs[i]:.2f})" for i in np.argsort(maxs)[:10]))
# bro: nabolag med mange ulike regioner
ent = []
for i in range(n):
    nbs = np.argsort(-Sx[i])[:10]
    p = df.region[nbs].value_counts(normalize=True).values
    ent.append(-(p * np.log(p)).sum())
md.append("\n**Brobyggere (10 nærmeste naboer fra flest ulike regioner):** " + ", ".join(f"{df.name[i]} ({df.country[i]})" for i in np.argsort(ent)[::-1][:10]))
md.append("\n**Medoid per region** (oppskriften som i snitt er mest lik resten av regionen):\n")
for r in REGION_COLORS:
    ids = np.where(df.region == r)[0]
    sub = S[np.ix_(ids, ids)].mean(1)
    i = ids[sub.argmax()]
    md.append(f"- {r}: {tag(i)}")

# ================================================================= 4. oppskrifts-aritmetikk
def arith(name, minus=(), plus=(), top=6):
    v = M[name2i[name]].copy()
    for a in minus:
        v[idx[a]] = 0
    for a in plus:
        v[idx[a]] = np.log((1 + n) / (1 + m.ing_count[idx[a]])) + 1.0
    v /= np.linalg.norm(v)
    s = M @ v
    s[name2i[name]] = -1
    o = np.argsort(-s)[:top]
    return [(df.name[j], df.country[j], s[j]) for j in o]


md.append("\n## 4. Oppskrifts-aritmetikk (bytt ingredienser og se hvor du lander)\n")
for nm, minus, plus in [
    ("Ribbe", ["pork"], ["lamb"]),
    ("Ribbe", [], ["orange_zest", "star_anise", "soy_sauce"]),
    ("Pepperkaker", ["ginger"], ["cardamom"]),
    ("Pepperkaker", ["clove", "ginger"], ["cocoa", "dark_chocolate"]),
    ("Gløgg", ["red_wine"], ["white_wine"]),
    ("Julekake", ["raisin", "candied_fruit"], ["dark_chocolate"]),
    ("Gravlaks", ["salmon"], ["beef"]),
    ("Risengrynsgrøt", [], ["chili", "garlic"]),
    ("Pecan Pie", ["pecan"], ["almond"]),
]:
    res = arith(nm, minus, plus)
    md.append(f"- **{nm}** − {', '.join(minus) or '∅'} + {', '.join(plus)} → " + "; ".join(f"{a} ({b}, {c:.2f})" for a, b, c in res))

# ================================================================= 5. spiskammer
def pantry(have, top=6):
    v = np.zeros(len(voc))
    for a in have:
        v[idx[a]] = np.log((1 + n) / (1 + m.ing_count[idx[a]])) + 1.0
    v /= np.linalg.norm(v)
    s = M @ v
    o = np.argsort(-s)[:top]
    out = []
    for j in o:
        missing = [x for x in df.ings_l[j] if x not in have]
        out.append(f"{df.name[j]} ({df.country[j]}, {s[j]:.2f}; mangler: {', '.join(missing[:6]) or '–'})")
    return out


md.append("\n## 5. «Hva kan jeg lage?» – søk i rommet med det du har i skapet\n")
for have in [["potato", "cream", "butter", "garlic", "nutmeg"],
             ["flour", "butter", "sugar", "cinnamon", "ginger", "honey", "clove"],
             ["pork", "orange", "garlic", "chili"],
             ["almond", "sugar", "egg_white"],
             ["rice", "milk", "vanilla", "almond"]]:
    md.append(f"- **{', '.join(have)}** → " + "; ".join(pantry(have)))

# ================================================================= 6. ingrediens-substitutter
Ci = m.ing_vec @ m.ing_vec.T
md.append("\n## 6. Ingrediens-substitutter (nærmeste i ingrediensrommet)\n")
for a in ["cardamom", "golden_syrup", "lard", "rum", "almond", "sour_cream", "clove", "walnut", "honey", "dill", "marzipan", "cream"]:
    j = idx[a]
    o = [k for k in np.argsort(-Ci[j]) if k != j][:6]
    md.append(f"- **{a}** ≈ " + ", ".join(voc[k] for k in o))

# ================================================================= 7. regionale signaturer
md.append("\n## 7. Regionale signaturer – hvilke ingredienser kjennetegner regionen?\n\n"
          "Rangert etter log-odds-ratio (region mot resten, glattet), minst 4 forekomster i regionen.\n")
B = m.space.B.toarray()
for r in REGION_COLORS:
    sel = (df.region == r).values
    a = B[sel].sum(0) + 0.5; b = (~sel).sum() - B[~sel].sum(0) + 0.5
    c = B[~sel].sum(0) + 0.5; d = sel.sum() - B[sel].sum(0) + 0.5
    lo = np.log(a / d) - np.log(c / b) if False else np.log((a / (sel.sum() - B[sel].sum(0) + 0.5)) / ((B[~sel].sum(0) + 0.5) / ((~sel).sum() - B[~sel].sum(0) + 0.5)))
    ok = B[sel].sum(0) >= 4
    o = [j for j in np.argsort(-lo) if ok[j]][:8]
    md.append(f"- **{r}** ({sel.sum()} oppskrifter): " + ", ".join(f"{voc[j]} ({B[sel][:, j].mean()*100:.0f} %)" for j in o))

# ================================================================= 8. nettverk
G = nx.Graph()
G.add_nodes_from(range(n))
k = 4
for i in range(n):
    for j in np.argsort(-Sx[i])[:k]:
        if Sx[i, j] > 0.25:
            G.add_edge(i, int(j), weight=float(Sx[i, j]))
comms = nx.community.louvain_communities(G, weight="weight", seed=7, resolution=1.0)
comms = sorted(comms, key=len, reverse=True)
cid = np.zeros(n, int)
for c, mem in enumerate(comms):
    for i in mem:
        cid[i] = c
pos = nx.spring_layout(G, weight="weight", seed=3, k=0.09, iterations=250)
fig, ax = plt.subplots(figsize=(14, 11))
nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.12, width=0.5)
cmap = plt.get_cmap("tab20")
ax.scatter([pos[i][0] for i in range(n)], [pos[i][1] for i in range(n)], c=[cmap(cid[i] % 20) for i in range(n)], s=[8 + 40 * G.degree(i) / 10 for i in range(n)], edgecolors="white", linewidths=0.3, zorder=3)
texts = []
for c, mem in enumerate(comms[:14]):
    mem = list(mem)
    sub = S[np.ix_(mem, mem)].mean(1)
    hub = mem[sub.argmax()]
    cent = np.mean([pos[i] for i in mem], 0)
    top_ing = np.argsort(-M[mem].mean(0))[:3]
    texts.append(ax.text(cent[0], cent[1], f"{df.name[hub]}\n{' · '.join(voc[t] for t in top_ing)} (n={len(mem)})", fontsize=8, weight="bold",
                         bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=cmap(c % 20), alpha=0.9)))
adjust_text(texts, ax=ax)
ax.axis("off")
ax.set_title("kNN-graf (4 nærmeste naboer, likhet > 0.25) med Louvain-samfunn; boks = samfunnets ‘hub’-oppskrift og typiske ingredienser")
fig.savefig(FIG / "13_knn_network.png"); plt.close(fig)
md.append(f"\n## 8. Nettverk\n\nkNN-grafen har {G.number_of_edges()} kanter og {len(comms)} samfunn (Louvain); de 14 største er markert i `figs/13_knn_network.png`:\n")
for c, mem in enumerate(comms[:14]):
    mem = list(mem)
    top_ing = np.argsort(-M[mem].mean(0))[:5]
    regs = df.region[mem].value_counts(normalize=True).head(2)
    md.append(f"- Samfunn {c+1} (n={len(mem)}): {' · '.join(voc[t] for t in top_ing)}; regioner: " + ", ".join(f"{r} {p:.0%}" for r, p in regs.items()))

# ================================================================= 9. kvalitetskontroll: hvor «rene» er rommet?
nb1 = Sx.argmax(1)
md.append("\n## 9. Hvor godt hjelper rommet? (1-nærmeste-nabo)\n")
md.append(f"- Nærmeste nabo har samme rett-type i **{(df.type.values[nb1] == df.type.values).mean():.0%}** av tilfellene (tilfeldig ≈ {(df.type.value_counts(normalize=True)**2).sum():.0%}).")
md.append(f"- Nærmeste nabo er fra samme region i **{(df.region.values[nb1] == df.region.values).mean():.0%}** (tilfeldig ≈ {(df.region.value_counts(normalize=True)**2).sum():.0%}).")
md.append(f"- Nærmeste nabo er fra *samme land* i **{(df.country.values[nb1] == df.country.values).mean():.0%}** (tilfeldig ≈ {(df.country.value_counts(normalize=True)**2).sum():.0%}).")

(ROOT / "out" / "usecases.md").write_text("# Bruksområder og funn\n\n" + "\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md[:60]))
