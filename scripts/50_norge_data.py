"""Henter tall til populærvitenskapelig side om norsk jul -> site/norge_data.json"""
import json, warnings
from pathlib import Path
import numpy as np
from julvec.model import build_model

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
m = build_model(); df, S, M, voc = m.df, m.S.copy(), m.M, m.vocab
np.fill_diagonal(S, -1)
n = len(df)

LAND = {'Argentina':'Argentina','Armenia':'Armenia','Australia':'Australia','Austria':'Østerrike','Belgium':'Belgia','Brazil':'Brasil','Bulgaria':'Bulgaria','Canada':'Canada','Chile':'Chile','China':'Kina','Colombia':'Colombia','Croatia':'Kroatia','Cuba':'Cuba','Cyprus':'Kypros','Czechia':'Tsjekkia','Democratic Republic of the Congo':'DR Kongo','Denmark':'Danmark','Dominican Republic':'Den dominikanske rep.','Egypt':'Egypt','Estonia':'Estland','Ethiopia':'Etiopia','Fiji':'Fiji','Finland':'Finland','France':'Frankrike','French Polynesia':'Fransk Polynesia','Georgia':'Georgia','Germany':'Tyskland','Ghana':'Ghana','Greece':'Hellas','Hungary':'Ungarn','Iceland':'Island','India':'India','Indonesia':'Indonesia','Iran':'Iran','Ireland':'Irland','Italy':'Italia','Jamaica':'Jamaica','Japan':'Japan','Kenya':'Kenya','Latvia':'Latvia','Lebanon':'Libanon','Lithuania':'Litauen','Madagascar':'Madagaskar','Malta':'Malta','Mauritius':'Mauritius','Mexico':'Mexico','Morocco':'Marokko','Netherlands':'Nederland','New Zealand':'New Zealand','Nigeria':'Nigeria','Norway':'Norge','Palestine':'Palestina','Papua New Guinea':'Papua Ny-Guinea','Peru':'Peru','Philippines':'Filippinene','Poland':'Polen','Portugal':'Portugal','Puerto Rico':'Puerto Rico','Romania':'Romania','Russia':'Russland','Samoa':'Samoa','Serbia':'Serbia','Slovakia':'Slovakia','Slovenia':'Slovenia','South Africa':'Sør-Afrika','South Korea':'Sør-Korea','Spain':'Spania','Sri Lanka':'Sri Lanka','Sweden':'Sverige','Switzerland':'Sveits','Syria':'Syria','Thailand':'Thailand','Tonga':'Tonga','Trinidad and Tobago':'Trinidad og Tobago','Tunisia':'Tunisia','Uganda':'Uganda','Ukraine':'Ukraina','United Kingdom':'Storbritannia','United States':'USA','Venezuela':'Venezuela','Vietnam':'Vietnam','Zimbabwe':'Zimbabwe'}
REGION = {'Nordic':'Norden','Central Europe':'Sentral-Europa','Western Europe':'Vest-Europa','British Isles':'Britiske øyer','Southern Europe':'Sør-Europa','Eastern Europe':'Øst-Europa','North America':'Nord-Amerika','Latin America':'Latin-Amerika','Asia':'Asia','Middle East & N. Africa':'Midtøsten og Nord-Afrika','Sub-Saharan Africa':'Afrika sør for Sahara','Oceania':'Oseania'}
ING = {'flour':'hvetemel','butter':'smør','sugar':'sukker','golden_syrup':'lys sirup','cinnamon':'kanel','ginger':'ingefær','clove':'nellik','baking_soda':'natron','cream':'fløte','egg':'egg','almond':'mandler','powdered_sugar':'melis','egg_white':'eggehvite','lemon':'sitron','pork':'svin','salt':'salt','black_pepper':'pepper','water':'vann','lamb':'lam','swede':'kålrot','potato':'potet','cod':'torsk','lye':'lut','peas':'erter','bacon':'bacon','mustard':'sennep','vinegar':'eddik','rice':'ris','milk':'melk','tomato':'tomat','bell_pepper':'paprika','onion':'løk','olive_oil':'olivenolje','garlic':'hvitløk','olive':'oliven','chili':'chili','rum':'rom','vanilla':'vanilje','nutmeg':'muskat','cabbage':'kål','cardamom':'kardemomme','hartshorn':'hjortetakksalt','molasses':'melasse','brown_sugar':'brunt sukker','caper':'kapers','parsley':'persille','white_wine':'hvitvin','pecan':'pekannøtter','cumin':'spisskummen','marjoram':'merian','orange':'appelsin','pineapple':'ananas','bay_leaf':'laurbærblad','beef':'storfe','carrot':'gulrot','savory':'bønneurt','coconut_milk':'kokosmelk','thyme':'timian','curry':'karri','spring_onion':'vårløk','allspice':'allehånde','vegetable_oil':'matolje','whisky':'whisky','maple_syrup':'lønnesirup','ham':'skinke','cornbread':'maisbrød','sweet_potato':'søtpotet','pumpkin':'gresskar','chicken':'kylling','red_cabbage':'rødkål','apple':'eple','red_onion':'rødløk','herring':'sild','mustard_seed':'sennepsfrø','condensed_milk':'kondensert melk','coconut':'kokos','yeast':'gjær','salt':'salt','stock':'kraft','leafy_green':'bladgrønt','almond_extract':'mandelessens','biscuit':'kjeks','breadcrumbs':'brødsmuler','buttermilk':'kjernemelk','egg_yolk':'eggeplomme','evaporated_milk':'kondensert melk','honey':'honning','lard':'svinefett','lemon_zest':'sitronskall','lotus_seed':'lotusfrø','orange_zest':'appelsinskall','rye_flour':'rugmel','sage':'salvie','sauerkraut':'surkål','sausage':'pølse','sesame':'sesam','sour_cream':'rømme','walnut':'valnøtter'}
def ing_no(x): return ING.get(x, x.replace('_',' '))

def shared(i, j, k=4):
    c = M[i]*M[j]
    return [ing_no(voc[t]) for t in np.argsort(-c)[:k] if c[t] > 0]

no = np.where(df.country == 'Norway')[0]
notno = np.where(df.country != 'Norway')[0]

# --- prikker på kartet
u = m.umap; u = (u - u.min(0)) / (u.max(0) - u.min(0))
pts = [dict(x=round(float(u[i,0]),4), y=round(float(1-u[i,1]),4), n=df.name[i], c=LAND[df.country[i]], r=REGION[df.region[i]],
            k=('no' if df.country[i]=='Norway' else 'nord' if df.region[i]=='Nordic' else 'ver')) for i in range(n)]

# --- slektskap land / region
cc = {}
for c in df.country.unique():
    if c == 'Norway': continue
    j = np.where(df.country == c)[0]
    if len(j) >= 4: cc[c] = float(S[np.ix_(no, j)].max(1).mean())
land = sorted(((LAND[c], round(v*100), int((df.country==c).sum())) for c, v in cc.items()), key=lambda t: -t[1])
rg = {}
for r in df.region.unique():
    j = np.where((df.region == r) & (df.country != 'Norway'))[0]
    rg[REGION[r]] = round(float(S[np.ix_(no, j)].max(1).mean())*100)
region = sorted(rg.items(), key=lambda t: -t[1])

# --- ingrediensforskjeller
B = M > 0
fn = B[no].mean(0); fo = B[notno].mean(0)
cnt = B[no].sum(0)
cand = [j for j in range(len(voc)) if cnt[j] >= 4 and voc[j] not in ('salt','water')]
more = sorted(cand, key=lambda j: -(fn[j]/max(fo[j],1e-3)))[:6]
common = [j for j in np.argsort(-fn) if voc[j] not in ('salt','water')][:8]
less = [j for j in range(len(voc)) if fo[j] > 0.15 and fn[j] < fo[j]*0.65]
less = sorted(less, key=lambda j: fn[j]/fo[j])[:4]
def row(j): return dict(i=ing_no(voc[j]), no=round(float(fn[j])*100), verden=round(float(fo[j])*100))
ingred = dict(oftest=[row(j) for j in common], mer=[row(j) for j in more], mindre=[row(j) for j in less])

# --- tall
nord = (df.region == 'Nordic').values
stats = dict(n=n, nno=len(no), land=int(df.country.nunique()),
             nord_naboer=round(float(np.mean([nord[np.argsort(-S[i])[:5]].mean() for i in no]))*100),
             ing_no=round(float(df.ings[no].map(len).mean()),1), ing_verden=round(float(df.ings[notno].map(len).mean()),1))

# --- ti oppskrifter
picks = ['Pepperkaker','Kransekake','Ribbe','Pinnekjøtt','Lutefisk','Risengrynsgrøt','Bacalao','Eggetoddy','Kålrotstappe','Fårikål']
eur = {'Nordic','Central Europe','Western Europe','British Isles','Southern Europe','Eastern Europe'}
out = []
for p in picks:
    i = int(df.index[(df.country=='Norway') & (df.name==p)][0])
    nb = [j for j in np.argsort(-S[i]) if df.country[j] != 'Norway'][:4]
    best_no = [j for j in np.argsort(-S[i]) if df.country[j]=='Norway'][:1]
    far = [j for j in np.argsort(-S[i]) if df.region[j] not in eur][0]
    mk = lambda j: dict(id=int(j), navn=df.name[j], land=LAND[df.country[j]], sim=round(float(S[i,j])*100), delt=shared(i,j), ings=[ing_no(x) for x in df.ings[j]])
    out.append(dict(id=i, navn=p, ings=[ing_no(x) for x in df.ings[i]], nabo=[mk(j) for j in nb], fjern=mk(far),
                    typ=df.type[i]))
(ROOT/'site'/'norge_data.json').write_text(json.dumps(dict(pts=pts, land=land, region=region, ingred=ingred, stats=stats, picks=out), ensure_ascii=False))
print(json.dumps(dict(stats=stats, ingred=ingred, region=region, land=land[:12], lowland=land[-6:]), ensure_ascii=False, indent=0))
missing = {x for p in out for x in p['ings']+sum([n['ings'] for n in p['nabo']],[])+p['fjern']['ings'] if '_' in x or x.isascii() and x not in ING.values() and len(x)>3}
print('maybe untranslated:', sorted(missing))
