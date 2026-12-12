"""Vektorrommet: oppskrifter = punkter, ingredienser = dimensjoner.

Representasjoner (alle L2-normalisert slik at prikkprodukt = cosinus-likhet):
  binary   : 1 hvis ingrediensen finnes
  tfidf    : binary * IDF  (sjeldne ingredienser teller mer enn salt/sukker)
  rank     : tfidf * rangvekt  (ingredienser tidlig i lista veier mer)
  smooth   : tfidf projisert gjennom ingrediens-likhet (kanel ~ nellik ~ ingefær)
  lsa<k>   : trunkert SVD av tfidf (tette k-dim embedding)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from .normalize import Ontology

DEFAULT_DROP = ("water", "ignore", "salt")


def to_level(ings: list[str], onto: Ontology, level: str) -> list[str]:
    """fine = kanoniske; coarse = overordnet (>) ; family = familie."""
    out, seen = [], set()
    for i in ings:
        if level == "fine":
            j = i
        elif level == "coarse":
            j = i
            while onto.ings[j].parent:
                j = onto.ings[j].parent
        elif level == "family":
            j = onto.ings[i].family
        else:
            raise ValueError(level)
        if j not in seen:
            seen.add(j)
            out.append(j)
    return out


@dataclass
class Space:
    df: pd.DataFrame          # recipes (id, name, country, region, type, ings...)
    vocab: list[str]          # dimensjoner
    B: sp.csr_matrix          # binary presence
    R: sp.csr_matrix          # rank-weighted presence
    idf: np.ndarray
    onto: Ontology
    level: str = "fine"

    # -------------------------------------------------------------
    @classmethod
    def build(cls, df: pd.DataFrame, onto: Ontology, level: str = "fine",
              drop: tuple[str, ...] = DEFAULT_DROP, min_df: int = 1, rank_tau: float = 8.0) -> "Space":
        lists = [[i for i in to_level(l, onto, level) if i not in drop] for l in df.ings]
        counts: dict[str, int] = {}
        for l in lists:
            for i in l:
                counts[i] = counts.get(i, 0) + 1
        vocab = sorted(k for k, v in counts.items() if v >= min_df)
        idx = {k: j for j, k in enumerate(vocab)}
        rows, cols, rv = [], [], []
        for r, l in enumerate(lists):
            for rank, i in enumerate(l):
                if i in idx:
                    rows.append(r); cols.append(idx[i]); rv.append(np.exp(-rank / rank_tau))
        shape = (len(df), len(vocab))
        B = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)
        R = sp.csr_matrix((rv, (rows, cols)), shape=shape)
        n = len(df)
        dfreq = np.asarray(B.sum(0)).ravel()
        idf = np.log((1 + n) / (1 + dfreq)) + 1.0
        d = df.copy()
        d["ings_l"] = lists
        return cls(d.reset_index(drop=True), vocab, B, R, idf, onto, level)

    # -------------------------------------------------------------
    def matrix(self, kind: str = "tfidf") -> np.ndarray:
        """Returnerer (n x d) tett matrise, rad-normalisert."""
        if kind == "binary":
            M = self.B.toarray()
        elif kind == "tfidf":
            M = self.B.toarray() * self.idf
        elif kind == "rank":
            M = self.R.toarray() * self.idf
        elif kind == "smooth":
            M = self.B.toarray() * self.idf
            S = self.ingredient_similarity()
            M = M @ S
        elif kind.startswith("lsa"):
            k = int(kind[3:] or 50)
            M0 = normalize(self.B.toarray() * self.idf)
            M = TruncatedSVD(k, random_state=0).fit_transform(M0)
        else:
            raise ValueError(kind)
        return normalize(M)

    def ingredient_similarity(self, shrink: float = 0.5) -> np.ndarray:
        """Ingrediens-ingrediens-likhet fra samforekomst (cosinus over oppskrifts-kolonner),
        blandet med identitet slik at hver ingrediens fortsatt er seg selv."""
        C = normalize(self.B.T.toarray() * 1.0)
        S = C @ C.T
        np.fill_diagonal(S, 0)
        S = shrink * S / (S.max(1, keepdims=True) + 1e-9)
        return np.eye(len(self.vocab)) + S

    # -------------------------------------------------------------
    def vec_of(self, ings: list[str], kind: str = "tfidf") -> np.ndarray:
        """Embedding av en ad-hoc liste kanoniske ingredienser (til søk / pantry)."""
        v = np.zeros(len(self.vocab))
        idx = {k: j for j, k in enumerate(self.vocab)}
        for i in to_level(ings, self.onto, self.level):
            if i in idx:
                v[idx[i]] = self.idf[idx[i]] if kind != "binary" else 1.0
        return v


def knn_accuracy(M: np.ndarray, labels: np.ndarray, k: int = 5) -> float:
    """Leave-one-out kNN (cosinus) majority vote."""
    S = M @ M.T
    np.fill_diagonal(S, -np.inf)
    nn = np.argpartition(-S, k, axis=1)[:, :k]
    correct = 0
    for i in range(len(labels)):
        vals, cnt = np.unique(labels[nn[i]], return_counts=True)
        correct += vals[cnt.argmax()] == labels[i]
    return correct / len(labels)
