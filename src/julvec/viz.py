"""Felles palett og stil."""
import matplotlib as mpl
import matplotlib.pyplot as plt

REGION_COLORS = {
    "Nordic": "#2E5EAA", "British Isles": "#7B3F98", "Western Europe": "#E07B39", "Central Europe": "#C0392B",
    "Southern Europe": "#E8A317", "Eastern Europe": "#8C564B", "North America": "#2CA02C", "Latin America": "#17BECF",
    "Asia": "#E377C2", "Middle East & N. Africa": "#9AA31A", "Sub-Saharan Africa": "#6E6E6E", "Oceania": "#3D9970",
}
TYPE_COLORS = {
    "cookie": "#d95f02", "cake": "#e6ab02", "bread": "#a6761d", "dessert": "#e7298a", "candy": "#b2182b",
    "breakfast": "#fdae61", "drink": "#7570b3", "preserve": "#cb9bd1", "main": "#1b9e77", "side": "#66a61e",
    "soup": "#4a7c59", "starter": "#2b8cbe", "sauce": "#636363",
}
FAMILY_COLORS = {
    "dairy": "#8fb8de", "egg": "#f4d35e", "fat": "#c9a227", "sweet": "#e07fa0", "grain": "#b08968", "leaven": "#c9b79c",
    "spice": "#d1495b", "herb": "#2e933c", "driedfruit": "#8d5a97", "fruit": "#f08a4b", "veg": "#6aa84f", "nut": "#7f5539",
    "meat": "#9d0208", "fish": "#277da1", "alcohol": "#6a4c93", "drink": "#4cc9f0", "choc": "#3d2314", "legume": "#a7c957",
    "pastry": "#d4a373", "condiment": "#bc6c25", "aroma": "#f7b2bd", "basic": "#aaaaaa", "other": "#999999", "shellfish": "#4895ef",
}
TOPIC_LABELS = {  # manuelle navn på NMF-arketypene (deterministisk med seed=42)
    0: "Gjærbakst m/ rosiner", 1: "Svinestek & pepper", 2: "Pepperkake-krydder", 3: "Smørdeig & melis",
    4: "Fløte-desserter", 5: "Risgrøt-familien", 6: "Hvitløk · tomat · chili", 7: "Sjokolade & likør",
    8: "Mandel & kanel", 9: "Honning · valnøtt · sitrus", 10: "Eddik · dill · sild", 11: "Vin & sitrus",
    12: "Frityr-/eggebakst", 13: "Muskat · allehånde · tørket frukt", 14: "Potet · smør · tilbehør", 15: "Skinke · sennep · glasur",
}


def style():
    mpl.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12,
        "axes.labelcolor": "#333", "text.color": "#222", "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555",
    })
    return plt
