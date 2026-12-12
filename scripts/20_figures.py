"""Statiske figurer (PNG) -> out/figs/"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from adjustText import adjust_text
from julvec.model import build_model
from julvec.viz import FAMILY_COLORS, REGION_COLORS, TOPIC_LABELS, TYPE_COLORS, style
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")
plt = style()
m = build_model()
df, voc = m.df, m.vocab
OUTD = Path(__file__).resolve().parents[1] / "out" / "figs"
OUTD.mkdir(parents=True, exist_ok=True)
only = set(sys.argv[1:])


def want(k):
    return not only or k in only


def scatter(ax, XY, colors, s=18, alpha=0.85, **kw):
    ax.scatter(XY[:, 0], XY[:, 1], c=colors, s=s, alpha=alpha, linewidths=0.3, edgecolors="white", **kw)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def label_points(ax, XY, idx, fs=7):
    texts = [ax.text(XY[i, 0], XY[i, 1], df.name[i], fontsize=fs, color="#111") for i in idx]
    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#999", lw=0.5), expand=(1.2, 1.4))


def legend(ax, mapping, title, ncol=1, loc="lower left", fs=8, below=False):
    h = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=7, label=k) for k, c in mapping.items()]
    kw = dict(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol) if below else dict(loc=loc, ncol=ncol)
    ax.legend(handles=h, title=title, fontsize=fs, title_fontsize=fs + 1, frameon=False, **kw)


# representative labelled recipes: medoid per type + some famous ones
famous = ["Pepperkaker", "Lebkuchen", "Gingerbread Cookies", "Christstollen", "Panettone", "Julekake", "Christmas Pudding",
          "Ribbe", "Flæskesteg", "Roast Turkey", "Gravlaks", "Glühwein", "Gløgg", "Bûche de Noël", "Lutefisk",
          "Risengrynsgrøt", "Sachertorte", "Turrón de Jijona", "Kransekake", "Pavlova", "Hallacas", "Tamales de rajas",
          "Pavo en mole", "Baklava", "Ethiopian Doro Wat", "Mulled Wine", "Eggnog", "Pecan Pie", "Borscht 12 dishes",
          "Janssons frestelse", "Chinese Christmas Roast Duck", "Goan Sorpotel", "Bibingka", "Kutia", "Beigli", "Makowiec"]
fam_idx = [int(df.index[df.name == n][0]) for n in famous if (df.name == n).any()]

# ---------------------------------------------------------------- 1: UMAP type + region
if want("umap"):
    fig, axs = plt.subplots(1, 2, figsize=(17, 8))
    scatter(axs[0], m.umap, df.type.map(TYPE_COLORS))
    axs[0].set_title("Oppskriftsrommet (UMAP) – farget etter rett-type")
    legend(axs[0], TYPE_COLORS, "type", ncol=7, below=True)
    label_points(axs[0], m.umap, fam_idx)
    scatter(axs[1], m.umap, df.region.map(REGION_COLORS))
    axs[1].set_title("… samme rom, farget etter region")
    legend(axs[1], REGION_COLORS, "region", ncol=4, below=True)
    fig.suptitle("761 juleoppskrifter som punkter i et 290-dimensjonalt ingrediensrom (cosinus, TF-IDF) projisert til 2D", y=0.99, fontsize=13)
    fig.savefig(OUTD / "01_umap_type_region.png"); plt.close(fig)

# ---------------------------------------------------------------- 2: arketyper
if want("topics"):
    fig, ax = plt.subplots(figsize=(13, 9.5))
    cmap = plt.get_cmap("tab20")
    cols = [cmap(t % 20) for t in m.topic_of]
    scatter(ax, m.umap, cols, s=22)
    for t in range(len(m.topic_names)):
        pts = m.umap[m.topic_of == t]
        c = np.median(pts, 0)
        ax.text(c[0], c[1], f"{TOPIC_LABELS[t]}\n({m.topic_names[t]})", fontsize=8, ha="center", va="center", weight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=cmap(t % 20), alpha=0.9))
    ax.set_title("16 «smaks-arketyper» (NMF) – hvert punkt farget etter dominerende arketype")
    fig.savefig(OUTD / "02_archetypes.png"); plt.close(fig)

# ---------------------------------------------------------------- 3: projeksjonssammenligning
if want("projections"):
    fig, axs = plt.subplots(1, 3, figsize=(20, 6.5))
    for ax, XY, ttl in zip(axs, [m.pca, m.tsne, m.umap], [f"PCA (PC1 {m.pca_var[0]:.1%}, PC2 {m.pca_var[1]:.1%})", "t-SNE", "UMAP"]):
        scatter(ax, XY, df.type.map(TYPE_COLORS), s=14)
        ax.set_title(ttl)
    legend(axs[2], TYPE_COLORS, "type", ncol=2, loc="best", fs=7)
    fig.suptitle("Tre projeksjoner av samme vektorrom. PCA fanger bare 9 % av variansen på 2 akser – rommet er virkelig høydimensjonalt", y=1.02)
    fig.savefig(OUTD / "03_projection_comparison.png"); plt.close(fig)

# ---------------------------------------------------------------- 4: PCA-biplot (ingrediensene som pil-dimensjoner)
if want("biplot"):
    fig, ax = plt.subplots(figsize=(12, 9))
    scatter(ax, m.pca, df.type.map(TYPE_COLORS), s=14, alpha=0.5)
    load = m.pca_components.T  # d x 2
    mag = np.linalg.norm(load, axis=1)
    top = np.argsort(-mag)[:28]
    sc = np.abs(m.pca).max() * 0.9 / mag.max()
    texts = []
    for j in top:
        ax.arrow(0, 0, load[j, 0] * sc, load[j, 1] * sc, color="#222", alpha=0.7, width=0.0012, head_width=0.012, length_includes_head=True)
        texts.append(ax.text(load[j, 0] * sc, load[j, 1] * sc, voc[j], fontsize=9, weight="bold", color="#8b0000"))
    adjust_text(texts, ax=ax)
    ax.axhline(0, c="#ccc", lw=0.5); ax.axvline(0, c="#ccc", lw=0.5)
    ax.set_xlabel(f"PC1 ({m.pca_var[0]:.1%})"); ax.set_ylabel(f"PC2 ({m.pca_var[1]:.1%})")
    legend(ax, TYPE_COLORS, "type", ncol=2, loc="upper left", fs=7)
    ax.set_title("Biplot: ingrediensene som akser i rommet – hvilke ingredienser trekker oppskriftene hvor?")
    fig.savefig(OUTD / "04_pca_biplot.png"); plt.close(fig)

# ---------------------------------------------------------------- 5: similaritetsmatrise, dendrogram-sortert
if want("heatmap"):
    D = np.clip(1 - m.S, 0, None)
    np.fill_diagonal(D, 0)
    iu = np.triu_indices(len(D), 1)
    Z = sch.linkage(D[iu], "average")
    order = sch.leaves_list(Z)
    fig = plt.figure(figsize=(12, 12))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.025, 1], height_ratios=[0.025, 1], wspace=0.01, hspace=0.01)
    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(m.S[np.ix_(order, order)], cmap="magma_r", vmin=0, vmax=0.7, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    axt = fig.add_subplot(gs[0, 1]); axl = fig.add_subplot(gs[1, 0])
    tcol = np.array([plt.matplotlib.colors.to_rgb(TYPE_COLORS[t]) for t in df.type[order]])
    axt.imshow(tcol[None], aspect="auto"); axt.axis("off")
    axl.imshow(tcol[:, None], aspect="auto"); axl.axis("off")
    cax = fig.add_axes([0.92, 0.2, 0.015, 0.4]); fig.colorbar(im, cax=cax, label="cosinus-likhet")
    fig.suptitle("Likhetsmatrise 761 × 761 (sortert etter hierarkisk klynging). Blokker langs diagonalen = ekte «familier» av oppskrifter", y=0.93)
    fig.savefig(OUTD / "05_similarity_heatmap.png"); plt.close(fig)

# ---------------------------------------------------------------- 6: land-til-land
if want("countries"):
    cnt = df.country.value_counts()
    keep = cnt[cnt >= 8].index.tolist()
    C = np.vstack([m.M[(df.country == c).values].mean(0) for c in keep])
    C = C / np.linalg.norm(C, axis=1, keepdims=True)
    S = C @ C.T
    Z = sch.linkage(np.clip(1 - S[np.triu_indices(len(S), 1)], 0, None), "average")
    order = sch.leaves_list(Z)
    fig, ax = plt.subplots(figsize=(12, 10.5))
    im = ax.imshow(S[np.ix_(order, order)], cmap="viridis", vmin=0.1, vmax=1)
    labs = [f"{keep[i]} ({cnt[keep[i]]})" for i in order]
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=8)
    for sp in ax.spines.values(): sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="cosinus mellom lands-sentroider")
    ax.set_title("Hvilke land har mest like juleoppskrifter? (land med ≥ 8 oppskrifter)")
    fig.savefig(OUTD / "06_country_similarity.png"); plt.close(fig)

# ---------------------------------------------------------------- 7: ingrediensrommet
if want("ingredients"):
    fig, ax = plt.subplots(figsize=(14, 10.5))
    sizes = 10 + 22 * np.sqrt(m.ing_count)
    ax.scatter(m.ing_umap[:, 0], m.ing_umap[:, 1], s=sizes, c=[FAMILY_COLORS[f] for f in m.ing_family], alpha=0.8, linewidths=0.4, edgecolors="white")
    top = np.argsort(-m.ing_count)[:95]
    texts = [ax.text(m.ing_umap[j, 0], m.ing_umap[j, 1], voc[j], fontsize=8) for j in top]
    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#bbb", lw=0.4))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    legend(ax, {k: v for k, v in FAMILY_COLORS.items() if k in set(m.ing_family)}, "familie", ncol=2, fs=7, loc="lower left")
    ax.set_title("Transponert: ingrediensene som punkter (nær hverandre = brukes i de samme oppskriftene)")
    fig.savefig(OUTD / "07_ingredient_space.png"); plt.close(fig)

# ---------------------------------------------------------------- 8: arketyper x region
if want("topics_region"):
    W = pd.DataFrame(m.W / m.W.sum(1, keepdims=True), columns=[TOPIC_LABELS[t] for t in range(m.W.shape[1])])
    W["region"] = df.region.values
    prof = W.groupby("region").mean()
    prof = prof.loc[list(REGION_COLORS)]
    fig, ax = plt.subplots(figsize=(14, 6.5))
    im = ax.imshow(prof.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(prof.shape[1])); ax.set_xticklabels(prof.columns, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(prof.shape[0])); ax.set_yticklabels(prof.index, fontsize=9)
    for i in range(prof.shape[0]):
        for j in range(prof.shape[1]):
            ax.text(j, i, f"{prof.values[i, j]*100:.0f}", ha="center", va="center", fontsize=7, color="#222" if prof.values[i, j] < 0.14 else "white")
    for sp in ax.spines.values(): sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="andel av arketype (%)")
    ax.set_title("Regionens «smaksprofil»: hvor mye av hver arketype finner vi i oppskriftene (gj.snitt, %)")
    fig.savefig(OUTD / "08_archetype_by_region.png"); plt.close(fig)

# ---------------------------------------------------------------- 9: familie-sammensetning per type
if want("families"):
    fams = ["sweet", "grain", "fat", "dairy", "egg", "spice", "driedfruit", "nut", "fruit", "choc", "alcohol", "herb", "veg", "meat", "fish", "condiment", "other"]
    rows = []
    for t in df.type.unique():
        sel = df.index[df.type == t]
        cnt = {f: 0 for f in fams}
        tot = 0
        for i in sel:
            for ing in df.ings_l[i]:
                fam = m.space.onto.ings[ing].family
                fam = fam if fam in cnt else "other"
                cnt[fam] += 1; tot += 1
        rows.append({"type": t, **{f: cnt[f] / tot for f in fams}})
    P = pd.DataFrame(rows).set_index("type")
    P = P.loc[P["meat"].add(P["fish"]).add(P["veg"]).sort_values().index]
    fig, ax = plt.subplots(figsize=(12, 6))
    left = np.zeros(len(P))
    for f in fams:
        ax.barh(P.index, P[f], left=left, color=FAMILY_COLORS.get(f, "#999"), label=f, edgecolor="white", linewidth=0.4)
        left += P[f].values
    ax.legend(ncol=9, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.06), frameon=False)
    ax.set_xlim(0, 1)
    ax.set_title("Ingrediensfamilie-sammensetning per rett-type – sødt ↔ salt er ‘aksen’ som dominerer rommet")
    fig.savefig(OUTD / "09_family_composition_by_type.png"); plt.close(fig)

# ---------------------------------------------------------------- 10: ingrediens-samforekomst (PMI)
if want("pmi"):
    n = len(df)
    B = m.space.B.toarray()
    top = np.argsort(-m.ing_count)[:45]
    co = B[:, top].T @ B[:, top]
    p = m.ing_count[top] / n
    pmi = np.log((co / n + 1e-9) / (np.outer(p, p)))
    np.fill_diagonal(pmi, 0)
    Z = sch.linkage(pmi, "average", metric="euclidean")
    o = sch.leaves_list(Z)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(pmi[np.ix_(o, o)], cmap="RdBu_r", vmin=-1.5, vmax=1.5)
    labs = [voc[top[i]] for i in o]
    ax.set_xticks(range(45)); ax.set_xticklabels(labs, rotation=90, fontsize=8)
    ax.set_yticks(range(45)); ax.set_yticklabels(labs, fontsize=8)
    for sp in ax.spines.values(): sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="PMI (rød = brukes oftere sammen enn tilfeldig)")
    ax.set_title("Ingrediens-samforekomst: de 45 vanligste ingrediensene (PMI)")
    fig.savefig(OUTD / "10_ingredient_pmi.png"); plt.close(fig)

# ---------------------------------------------------------------- 11: strekkode-profiler for «tilsynelatende ulike» oppskrifter
if want("barcodes"):
    picks = ["Pepperkaker", "Lebkuchen", "Gingerbread Cookies", "Pepparkakor", "Speculaas", "Moravian Spice Cookies",
             "Christstollen", "Panettone", "Julekake", "Cozonac", "Kerststol", "Bolo Rei",
             "Ribbe", "Flæskesteg", "Pernil al horno", "Lechon Filipino", "Cochinillo asado"]
    ids = [int(df.index[df.name == n][0]) for n in picks if (df.name == n).any()]
    cols = np.where(m.M[ids].sum(0) > 0)[0]
    sub = m.M[np.ix_(ids, cols)]
    # sorter kolonner etter hvor mange av valgte som har dem
    o = np.argsort(-(sub > 0).sum(0))
    cols = cols[o]; sub = sub[:, o]
    fig, ax = plt.subplots(figsize=(18, 6.8))
    ax.imshow(sub, cmap="Oranges", aspect="auto", vmin=0, vmax=0.45)
    ax.set_yticks(range(len(ids))); ax.set_yticklabels([f"{df.name[i]} ({df.country[i]})" for i in ids], fontsize=8)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([voc[j] for j in cols], rotation=90, fontsize=6.5)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title("«Strekkoder»: hver oppskrift er en vektor. Tre grupper (pepperkaker, gjærkaker, svinestek) fra mange land deler dimensjoner")
    fig.savefig(OUTD / "11_barcodes.png"); plt.close(fig)

print("ferdig", sorted(p.name for p in OUTD.glob("*.png")))
