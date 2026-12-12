"""Setter sammen site/norge.html (selvstendig, data inlinet)."""
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "site"
html = (R / "norge_template.html").read_text().replace("/*DATA*/", (R / "norge_data.json").read_text().replace("</", "<\\/"))
(R / "norge.html").write_text(html)
print("norge.html", len(html)//1024, "kB")
