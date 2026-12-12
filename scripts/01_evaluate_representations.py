"""Hvilken representasjon gir best 'meningsfullt' rom?  Mål: kNN-gjenkjenning av type og region."""
import json

import numpy as np
from julvec.corpus import ROOT, load_raw, normalize_corpus
from julvec.normalize import Ontology
from julvec.space import Space, knn_accuracy

onto = Ontology(ROOT / "data" / "aliases")
df, _ = normalize_corpus(load_raw(), onto)
rows = []
maj_type = df.type.value_counts(normalize=True).iloc[0]
maj_reg = df.region.value_counts(normalize=True).iloc[0]
print(f"baseline (majoritetsklasse): type={maj_type:.3f} region={maj_reg:.3f}")
for level in ["fine", "coarse"]:
    for drop, dname in [(("water", "ignore"), "drop water"), (("water", "ignore", "salt"), "drop water+salt"),
                        (("water", "ignore", "salt", "sugar", "butter", "flour", "egg", "black_pepper"), "drop 8 staples")]:
        sp_ = Space.build(df, onto, level=level, drop=drop)
        for kind in ["binary", "tfidf", "rank", "smooth", "lsa20", "lsa50", "lsa100"]:
            M = sp_.matrix(kind)
            for k in (5,):
                rows.append(dict(level=level, drop=dname, kind=kind, dims=M.shape[1],
                                 type_acc=knn_accuracy(M, df.type.values, k), region_acc=knn_accuracy(M, df.region.values, k)))
import pandas as pd
r = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(r.sort_values("type_acc", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
r.to_csv(ROOT / "out" / "representation_eval.csv", index=False)
