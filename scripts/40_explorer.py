"""Bygger out/explorer.html – selvstendig interaktiv utforsker av oppskriftsrommet."""
import json
import warnings
from pathlib import Path

import numpy as np
from julvec.model import build_model
from julvec.viz import FAMILY_COLORS, REGION_COLORS, TOPIC_LABELS, TYPE_COLORS

warnings.filterwarnings("ignore")
m = build_model()
df, voc = m.df, m.vocab
ROOT = Path(__file__).resolve().parents[1]
S = m.S.copy(); np.fill_diagonal(S, -1)


def norm01(XY):
    XY = XY - XY.min(0)
    return XY / XY.max(0)


U = norm01(m.umap); UI = norm01(m.ing_umap)
idx = {v: j for j, v in enumerate(voc)}
recipes = []
for i in range(len(df)):
    nb = np.argsort(-S[i])[:10]
    recipes.append(dict(
        n=df.name[i], c=df.country[i], r=df.region[i], t=df.type[i], a=int(m.topic_of[i]),
        x=round(float(U[i, 0]), 4), y=round(float(U[i, 1]), 4),
        g=[idx[x] for x in df.ings_l[i]], nb=[[int(j), round(float(S[i, j]), 2)] for j in nb],
        raw="; ".join(df.raw[i]),
    ))
ings = [dict(n=v, f=m.ing_family[j], k=int(m.ing_count[j]), x=round(float(UI[j, 0]), 4), y=round(float(UI[j, 1]), 4)) for j, v in enumerate(voc)]
ing_nb = []
Ci = m.ing_vec @ m.ing_vec.T
for j in range(len(voc)):
    o = [k for k in np.argsort(-Ci[j]) if k != j][:8]
    ing_nb.append([int(k) for k in o])
data = dict(recipes=recipes, ings=ings, ingNb=ing_nb, idf=[round(float(x), 3) for x in m.space.idf],
            topics=[TOPIC_LABELS[t] for t in range(len(m.topic_names))],
            col=dict(t=TYPE_COLORS, r=REGION_COLORS, f=FAMILY_COLORS))
html = (ROOT / "scripts" / "explorer_template.html").read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
out = ROOT / "out" / "explorer.html"
out.write_text(html, encoding="utf-8")
print(out, f"{out.stat().st_size/1024:.0f} kB")
