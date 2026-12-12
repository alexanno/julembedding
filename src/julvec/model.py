"""Bygger alt som visualiseringer og bruksområder trenger, og cacher det."""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import NMF, PCA, TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

from .corpus import ROOT, load_raw, normalize_corpus
from .normalize import Ontology
from .space import Space

OUT = ROOT / "out"
N_TOPICS = 16


@dataclass
class Model:
    space: Space
    M: np.ndarray                 # (n x d) tfidf, L2-normalisert  <- selve vektorrommet
    S: np.ndarray                 # (n x n) cosinus-likhet
    umap: np.ndarray
    tsne: np.ndarray
    pca: np.ndarray
    pca_var: np.ndarray
    pca_components: np.ndarray    # (2 x d)
    W: np.ndarray                 # NMF: oppskrift x arketype
    H: np.ndarray                 # NMF: arketype x ingrediens
    topic_names: list[str]
    topic_of: np.ndarray
    ing_umap: np.ndarray
    ing_vec: np.ndarray
    ing_family: list[str]
    ing_count: np.ndarray
    cluster: np.ndarray
    extra: dict = field(default_factory=dict)

    @property
    def df(self) -> pd.DataFrame:
        return self.space.df

    @property
    def vocab(self) -> list[str]:
        return self.space.vocab


def build_model(cache: bool = True, seed: int = 42) -> Model:
    path = OUT / "data" / "model.pkl"
    if cache and path.exists():
        return pickle.loads(path.read_bytes())
    import warnings

    import umap

    warnings.filterwarnings("ignore")

    onto = Ontology(ROOT / "data" / "aliases")
    df, _ = normalize_corpus(load_raw(), onto)
    sp_ = Space.build(df, onto, level="fine")
    M = sp_.matrix("tfidf")
    S = M @ M.T
    um = umap.UMAP(n_neighbors=15, min_dist=0.15, metric="cosine", random_state=seed).fit_transform(M)
    ts = TSNE(2, perplexity=30, metric="cosine", init="pca", random_state=seed).fit_transform(M)
    pca = PCA(2, random_state=seed).fit(M)
    P = pca.transform(M)
    # NMF-arketyper (ikke-negative 'smaks-/rett-temaer')
    nmf = NMF(N_TOPICS, init="nndsvda", random_state=seed, max_iter=2000, tol=1e-5)
    W = nmf.fit_transform(M)
    H = nmf.components_
    names = []
    for t in range(N_TOPICS):
        top = np.argsort(-H[t])[:3]
        names.append(" · ".join(sp_.vocab[j] for j in top))
    topic_of = W.argmax(1)
    # ingrediensrom: transponert (ingrediens = kolonne i oppskrifts-matrisen)
    Bt = normalize(sp_.B.T.toarray().astype(float))
    iv = TruncatedSVD(30, random_state=seed).fit_transform(Bt)
    iv = normalize(iv)
    ium = umap.UMAP(n_neighbors=10, min_dist=0.3, metric="cosine", random_state=seed).fit_transform(iv)
    fam = [onto.ings[v].family for v in sp_.vocab]
    cnt = np.asarray(sp_.B.sum(0)).ravel()
    cl = AgglomerativeClustering(n_clusters=N_TOPICS, metric="cosine", linkage="average").fit_predict(M)
    m = Model(sp_, M, S, um, ts, P, pca.explained_variance_ratio_, pca.components_, W, H, names, topic_of,
              ium, iv, fam, cnt, cl)
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(m))
    return m
