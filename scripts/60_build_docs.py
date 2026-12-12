"""Bygger GitHub Pages-nettstedet i docs/ fra site/, out/ og paper/.
Kjør først 40_explorer.py, 50_norge_data.py, 51_norge_build.py (og pdflatex i paper/) om noe er endret."""
import shutil
from pathlib import Path

R = Path(__file__).resolve().parents[1]
D = R / "docs"
if D.exists():
    shutil.rmtree(D)
for sub in ("norge", "utforsker", "artikkel", "figurer"):
    (D / sub).mkdir(parents=True)
(D / ".nojekyll").write_text("")

BACK = '<a href="../" style="position:fixed;top:10px;left:10px;z-index:50;background:#fffdf8;color:#14382f;font:600 13px system-ui;padding:6px 12px;border-radius:99px;border:1.5px solid #e5dcc8;text-decoration:none">← Forsiden</a>'
for src, dst in ((R/"site"/"norge.html", D/"norge"/"index.html"), (R/"out"/"explorer.html", D/"utforsker"/"index.html")):
    h = src.read_text()
    i = h.index("<body")
    j = h.index(">", i) + 1
    dst.write_text(h[:j] + BACK + h[j:])

shutil.copy(R/"paper"/"artikkel.pdf", D/"artikkel"/"artikkel.pdf")
shutil.copy(R/"paper"/"artikkel.tex", D/"artikkel"/"artikkel.tex")
shutil.copy(R/"paper"/"fig_umap.png", D/"artikkel"/"fig_umap.png")

FIGS = [
 ("01_umap_type_region", "Kartet over alle 761 oppskrifter", "Hver prikk er en oppskrift. Venstre: farget etter type rett. Høyre: farget etter verdensdel."),
 ("02_archetypes", "16 smaksarketyper", "Datamaskinen finner selv grunnmønstre som gjærbrød, pepperkakekrydder, risgrøt og sild-dill-eddik."),
 ("03_projection_comparison", "Tre måter å lage kart på", "UMAP, t-SNE og PCA gir ulike bilder av samme rom."),
 ("04_pca_biplot", "De to viktigste retningene", "Hvilke ingredienser trekker oppskrifter mest i hver retning."),
 ("05_similarity_heatmap", "Alle mot alle", "Varmekart over likheten mellom oppskrifter, sortert etter grupper."),
 ("06_country_similarity", "Likhet mellom land", "Hvilke land har mest like juleoppskrifter."),
 ("07_ingredient_space", "Ingrediensenes rom", "Samme data snudd på hodet: ingredienser som punkter, plassert etter hvilke oppskrifter de brukes i."),
 ("08_archetype_by_region", "Smaksarketyper per region", "Hvor mye av hver arketype som finnes i hver verdensdel."),
 ("09_family_composition_by_type", "Hva er rettene laget av?", "Ingrediensfamilier (krydder, meieri, kjøtt …) per type rett."),
 ("10_ingredient_pmi", "Ingredienser som hører sammen", "Par av ingredienser som forekommer oftere sammen enn tilfeldig."),
 ("11_barcodes", "Strekkoder", "Hver oppskrift som et ingrediensfingeravtrykk."),
 ("12_twins", "Overraskende tvillinger", "Oppskrifter som ligner sterkt, men har ulikt land, region og rett-type."),
 ("13_knn_network", "Nabonettverk", "Hver oppskrift koblet til sine nærmeste naboer, med 19 samfunn."),
]
cards = []
for f, t, d in FIGS:
    shutil.copy(R/"out"/"figs"/f"{f}.png", D/"figurer"/f"{f}.png")
    cards.append(f'<figure><a href="{f}.png"><img src="{f}.png" loading="lazy" alt="{t}"></a><figcaption><b>{t}</b><br>{d}</figcaption></figure>')
CSS = """:root{--bg:#faf5ea;--ink:#24231f;--mut:#6d675b;--green:#14382f;--red:#b3261e;--gold:#c9973a;--line:#e5dcc8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 Georgia,serif}
h1,h2,h3,a.card,nav,footer,figcaption{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:0 22px}"""
(D/"figurer"/"index.html").write_text(f"""<!DOCTYPE html><html lang="nb"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Figurer – Julembedding</title>
<style>{CSS}header{{background:var(--green);color:#f6efdc;padding:40px 0}}h1{{margin:0}}a{{color:var(--green)}}header a{{color:var(--gold)}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:18px;margin:30px 0}}figure{{margin:0;background:#fffdf8;border:1px solid var(--line);border-radius:12px;overflow:hidden}}
figure img{{width:100%;display:block;background:#fff}}figcaption{{padding:12px 14px;font-size:14px;color:var(--mut)}}figcaption b{{color:var(--ink);font-size:15px}}</style></head>
<body><header><div class="wrap"><a href="../">← Forsiden</a><h1>Figurgalleri</h1><p>Tretten figurer fra den tekniske analysen. Klikk for full størrelse.</p></div></header>
<div class="wrap"><div class="g">{''.join(cards)}</div></div></body></html>""")

GH = "https://github.com/alexanno/julembedding"
(D/"index.html").write_text(f"""<!DOCTYPE html><html lang="nb"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Julembedding – et vektorrom for juleoppskrifter</title>
<meta name="description" content="Et eksperiment: 761 juleoppskrifter fra 82 land plassert i et vektorrom der ingrediensene er dimensjonene.">
<style>{CSS}
header{{background:var(--green);color:#f6efdc;padding:76px 0 64px}}header h1{{font-size:clamp(36px,7vw,64px);line-height:1.05;margin:0 0 16px;letter-spacing:-.02em}}
header p{{font-size:clamp(18px,2.4vw,22px);max-width:660px;margin:0;color:#dfd6bd}}.kick{{font:600 13px system-ui;letter-spacing:.14em;text-transform:uppercase;color:var(--gold);margin-bottom:14px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px;margin:36px 0}}
a.card{{display:block;background:#fffdf8;border:1px solid var(--line);border-radius:16px;padding:22px;text-decoration:none;color:var(--ink);transition:transform .15s,box-shadow .15s}}
a.card:hover{{transform:translateY(-3px);box-shadow:0 8px 20px #0001}}a.card .t{{font:700 12px system-ui;letter-spacing:.1em;text-transform:uppercase;color:var(--red)}}
a.card h2{{margin:6px 0 8px;font-size:22px;color:var(--green)}}a.card p{{margin:0;font-size:15px;color:var(--mut)}}
a.card.main{{grid-column:1/-1;background:var(--green);color:#f6efdc;border-color:var(--green)}}a.card.main h2{{color:#fff;font-size:28px}}a.card.main p{{color:#cfc6ab;font-size:17px}}a.card.main .t{{color:var(--gold)}}
.how{{background:#f3ead2;border-radius:14px;padding:20px 24px;margin:10px 0 30px}}.how b{{color:var(--green)}}
footer{{border-top:1px solid var(--line);padding:26px 0 50px;font-size:14px;color:var(--mut)}}footer a{{color:var(--green)}}</style></head>
<body><header><div class="wrap"><div class="kick">Et dataeksperiment om mat</div><h1>Julembedding</h1>
<p>Hva om ingrediensene er dimensjonene? 761 juleoppskrifter fra 82 land i ett vektorrom, og alt de avslører om likheter mellom tilsynelatende ulike retter.</p></div></header>
<div class="wrap">
<div class="grid">
<a class="card main" href="norge/"><div class="t">Start her · populærvitenskap</div><h2>Norsk jul på verdenskartet</h2><p>Hvem er norsk julemat i slekt med? Kart, infografikk, ti oppskrifter og en forklaring uten fagspråk.</p></a>
<a class="card" href="utforsker/"><div class="t">Interaktivt</div><h2>Utforsker</h2><p>Zoom rundt i hele oppskriftsrommet, søk, filtrer på ingredienser du har i skapet og se naboer.</p></a>
<a class="card" href="artikkel/artikkel.pdf"><div class="t">PDF · 3 sider</div><h2>Vitenskapelig artikkel</h2><p>Metode og resultater i <i>Acta Gastronomica Vectorialis</i> (en journal som kun finnes her).</p></a>
<a class="card" href="figurer/"><div class="t">Galleri</div><h2>13 figurer</h2><p>Kart, varmekart, arketyper, nettverk og tvillinger fra den tekniske analysen.</p></a>
<a class="card" href="{GH}/blob/main/out/usecases.md"><div class="t">Rapport</div><h2>Bruksområder</h2><p>Tvillinger, oppskriftsaritmetikk, pantrysøk, ingrediensalternativer og regionale signaturer.</p></a>
<a class="card" href="{GH}"><div class="t">Kode og data</div><h2>GitHub</h2><p>Alt kan reproduseres med <code>uv</code>: oppskrifter, ingrediensordbok, modell og skript.</p></a>
</div>
<p style="font:14px system-ui;color:var(--mut)">Artikkelens <a href="artikkel/artikkel.tex">LaTeX-kilde</a> ligger også i repoet.</p>
<div class="how"><b>Ideen i én setning:</b> hver oppskrift blir en pil i et rom med én akse per ingrediens, og to oppskrifter er like hvis pilene peker omtrent samme vei.</div>
</div>
<footer><div class="wrap">Oppskriftssamlingen er laget av en KI ut fra generell kunnskap, ikke hentet fra kilder, og er ikke et representativt utvalg. Tallene viser likhet i ingredienslister, ikke historisk opphav. Se begrensninger i <a href="{GH}#readme">README</a>.</div></footer></body></html>""")
print(sorted(str(p.relative_to(D)) for p in D.rglob("*") if p.is_file()))
