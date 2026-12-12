# 🎄 Julembedding

Et eksperiment: **et vektorrom for juleoppskrifter der hver ingrediens er en dimensjon.**
Poenget er å se likheter mellom oppskrifter som *ser* ulike ut – en norsk *Kransekake* og en spansk *Mazapán de Toledo*,
en tysk *Honigkuchen* og nederlandske *Kruidnoten*, en norsk *Ribbe* og en filippinsk *Lechon*.

👉 **Åpne `out/explorer.html`** i nettleseren for en interaktiv utforsker (panorér/zoom, filtrer på ingredienser,
«hva kan jeg lage med det jeg har?», sammenlign to oppskrifter). Alle funn står i [`out/usecases.md`](out/usecases.md).

![UMAP](out/figs/01_umap_type_region.png)

## Hva er gjort

| steg | resultat |
|---|---|
| 1. Korpus | **761 oppskrifter, ~60 land, 12 regioner** (`data/recipes/*.txt`). Ingredienslister på originalspråk (no, sv, da, fi, is, de, nl, fr, it, es, pt, pl, cs, sk + engelsk) med rotete skrivemåter, mengder og kommentarer som i virkeligheten. |
| 2. «Stemming» | **Ordbok med 321 kanoniske ingredienser og ~6300 alias** (`data/aliases/`). Aksentfolding, entall/flertall, lengste n-gram-treff, fuzzy-fallback, landsspesifikke overstyringer (*mel* = honning på portugisisk, *paprika* = grønnsak på norsk), og **sammensatte ingredienser** som ekspanderes (*pepperkakekrydder* → kanel + nellik + ingefær + muskat + allehånde; *vaniljesukker* → vanilje + sukker). 100 % av 7527 ingredienslinjer matchet. |
| 3. Vektorrom | Oppskrift = vektor over 290 ingrediensdimensjoner. Valgt: **TF-IDF, cosinus, uten vann/salt** (evaluert mot 7 alternativer, se under). |
| 4. Visualisering/bruk | UMAP, t-SNE, PCA-biplot, likhetsmatrise, landsmatrise, ingrediensrom, NMF-«smaksarketyper», kNN-nettverk, strekkoder, tvillinger, oppskriftsaritmetikk, spiskammersøk, substitutter, regionale signaturer. |

## Valg av vektorrom (objektiv evaluering)

Leave-one-out kNN (k=5, cosinus): hvor ofte stemmer naboenes flertall med oppskriftens *rett-type* / *region*?
Baseline (alltid største klasse): 23 % / 20 %. Full tabell: `out/representation_eval.csv`.

| representasjon (fine ingredienser, uten vann+salt) | type | region |
|---|---:|---:|
| binær (finnes / finnes ikke) | **68,2 %** | 45,9 % |
| **TF-IDF (valgt)** | 65,6 % | **52,7 %** |
| LSA-50 (SVD) | 66,8 % | 49,0 % |
| rangvektet TF-IDF (tidlig i lista = viktigere) | 64,7 % | 43,5 % |
| «smoothed» (ingrediens-likhet blandet inn) | 62,9 % | 46,8 % |
| TF-IDF på grovt nivå (overordnede ingredienser, 230 dim) | 65,6 % | 48,5 % |

Lærdommer: **rekkefølgen i ingredienslister er ikke mengdeinformasjon** (rangvekting skader), og å fjerne de 8 vanligste ingrediensene
hjelper ikke. Binær er best på *type*, TF-IDF best på *region* (sjeldne krydder bærer kulturell signatur) – jeg valgte TF-IDF fordi
målet er å se på tvers av kulturer.

## Utvalgte funn

**Overraskende tvillinger** (ulikt land + region + type, rangert på likhet) – se hele tabellen i `out/usecases.md`:

| likhet | A | B | delt |
|---:|---|---|---|
| 0,90 | Hefezopf (DE, brød) | Kougelhopf (FR, kake) | sitronskall, gjær, mandel, rosiner |
| 0,90 | Honigkuchen (AT, kake) | Kruidnoten (NL, kjeks) | honning, ingefær, muskat, allehånde |
| 0,86 | Kransekake (NO, kake) | Mazapán de Toledo (ES, godteri) | mandel, eggehvite, melis |
| 0,86 | Orahnjača (HR, kake) | Pan Dulce Argentino (AR, brød) | valnøtt, rom, gjær, rosiner |
| 0,84 | Mince Pies (UK, kjeks) | Australian Plum Pudding (AU, dessert) | suet, sukat, brandy, eple |
| 0,77 | Waldorfsalat (NO, tilbehør) | Cold Roast Turkey Salad (AU, hovedrett) | drue, selleri, majones, valnøtt |
| 0,71 | Kålrotstappe (NO) | Haggis with Neeps and Tatties (UK) | kålrot, potet, muskat |

**Oppskriftsaritmetikk:** *Ribbe − svin + lam* → Fårikål, Smalahove, Pinnekjøtt, Hangikjöt. *Ribbe + appelsinskall + stjerneanis + soyasaus* →
kinesisk stekt and, Lechon Filipino. *Pepperkaker − nellik − ingefær + kakao + mørk sjokolade* → trøfler og sjokoladekonfekt.

**Region-signaturer** (log-odds): Nord = sirup, sild, rugmel · Britiske øyer = suet, whisky, port · Sør-Europa = olivenolje, parmesan, appelsinskall ·
Øst-Europa = dill, rømme, valmuefrø, honning · Nord-Amerika = pekan, lønnesirup, marshmallow · Asia = soyasaus, risvin, sesamolje.

**Rommets «hovedakse»** er søtt ↔ salt (PC1/UMAP-halvdelene). Nærmeste nabo har samme rett-type i 66 % av tilfellene (tilfeldig 13 %),
samme region i 51 % (11 %) og samme land i 22 % (3 %).

| | |
|---|---|
| ![](out/figs/02_archetypes.png) | ![](out/figs/12_twins.png) |

## Figurer (`out/figs/`)
`01` UMAP type/region · `02` 16 NMF-arketyper · `03` PCA vs t-SNE vs UMAP · `04` PCA-biplot med ingrediensene som piler ·
`05` likhetsmatrise 761×761 · `06` land×land · `07` ingrediensrommet (transponert) · `08` arketyper per region ·
`09` ingrediensfamilier per rett-type · `10` ingrediens-PMI · `11` strekkoder · `12` tvillinger · `13` kNN-nettverk.

## Kjør selv (uv)

```bash
./scripts/run_all.sh                 # alt, ~2 min
uv run python scripts/00_check_normalization.py   # bare normalisering
open out/explorer.html
```

```
data/recipes/    råkorpus: «navn | land | type | ingredienser»
data/aliases/    ordbok kanonisk ← alias, sammensatte ingredienser, landsoverstyringer
src/julvec/      normalize.py (stemming) · corpus.py · space.py (vektorrom) · model.py · viz.py
scripts/         00–40 pipeline, explorer_template.html
out/             figs/, explorer.html, usecases.md, normalization_report.md, robustness.md
```

## Robusthet i «stemmingen»
Stresstest (`out/robustness.md`): store bokstaver og mengder foran → 100 %, kommentarer etter → 99,9 %, én stavefeil per langt ord → 90,7 %,
alt samtidig → 85,4 % identisk ingrediensmengde. Rapport over fuzzy-treff og alias-konflikter: `out/normalization_report.md`.

## Begrensninger – les dette før du tolker for mye
- **Korpuset er kuratert av Claude fra generell kunnskap, ikke hentet fra kilder** (nettverket tillot ikke eksterne oppskriftsdatabaser).
  Ingredienslistene er *typiske/plausible*, ikke autoritative, og ikke alle er verifisert mot originaloppskrifter. Dette er et metodeeksperiment, ikke en kokebok.
- **Dekningen er skjev:** Norden/Europa/USA er tettest (som ønsket); Afrika, Oseania og Asia er «samples» (16–47 oppskrifter per region).
- **Nordiske oppskrifter finnes i flere språkvarianter** (f.eks. risgrøt på no/sv/fi) – det blåser opp likhet *innen* regionen (flere par med cos ≈ 1,0). Regionstallene er derfor overvurdert.
- **Ingen mengder** – bare tilstedeværelse. En oppskrift med 1 klype nellik og en med 2 ss er like. Neste steg: parse mengder til gram og bruk massefraksjoner.
- Ingrediensnivået er min egen ontologi (321 klasser); noen valg er diskutable (ørret = laks, yams = søtpotet, alle «nøtter» i ett punkt når typen ikke er oppgitt).
- UMAP/t-SNE-avstander er ikke metriske; stol på nærmeste-nabo-lister og cosinus, ikke på hvor langt fra hverandre klynger ligger i 2D.
- Rett-type og region er tildelt manuelt og brukes bare til farger og evaluering – de går ikke inn i vektorene.

## Ideer videre
Mengder → gram; ekte korpus (Wikibooks/Cookpad-lignende åpne kilder) for å validere funnene; ingrediens-embedding fra tekst-LLM som alternativ til samforekomst;
«juleoppskrift-generator» via interpolasjon mellom to punkter; tidsakse (historiske oppskrifter); kart over lands-sentroider.


## Populærvitenskapelig side om norsk jul

`site/norge.html` er en selvstendig nettside (norsk, for ikke-tekniske lesere) som ser på 63 norske oppskrifter i verdensperspektiv:
en 2D-forklaring av metoden (pilene), kart, slektskap til land og verdensdeler, en seksjon om likhet internt i Norge (7 grupper, varmekart, tvillinger), hva som skiller norske ingredienser, og ti utvalgte oppskrifter med nærmeste slektninger.
Bygges med `uv run python scripts/50_norge_data.py && uv run python scripts/51_norge_build.py`.

## Nettsted (GitHub Pages) og artikkel

`docs/` er et ferdig nettsted for GitHub Pages: forside, populærvitenskapelig side (`norge/`), utforsker (`utforsker/`),
artikkel-PDF (`artikkel/`) og figurgalleri (`figurer/`). Slå på Pages under *Settings → Pages → Deploy from a branch → `/docs`*;
adressen blir `https://alexanno.github.io/julembedding/`. Bygges med `uv run python scripts/60_build_docs.py`
(kopierer fra `site/`, `out/` og `paper/`).

`paper/artikkel.tex` er en kort (3 sider) vitenskapelig artikkel i LaTeX, `cd paper && pdflatex artikkel.tex` (to ganger).
