"""Bundle index.html + style.css + data/results.js + app.js into one file that opens anywhere.

    python site/build_standalone.py                       # site/refusal-direction-study.html, PDFs linked on GitHub
    python site/build_standalone.py --out X.html --pdf-base ./   # PDFs next to the page (as on satejpatil.in)
"""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
GH = "https://github.com/Satez101/refusal-direction-study/blob/main/paper/"

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(HERE / "refusal-direction-study.html"))
ap.add_argument("--pdf-base", default=None, help="folder URL that holds paper.pdf and synopsis.pdf")
a = ap.parse_args()

html = (HERE / "index.html").read_text(encoding="utf-8")
safe = lambda js: js.replace("</script", "<\\/script")
html = html.replace('<link rel="stylesheet" href="style.css">', "<style>\n" + (HERE / "style.css").read_text(encoding="utf-8") + "\n</style>")
html = html.replace('<script src="data/results.js"></script>\n<script src="app.js"></script>',
                    "<script>\n" + safe((HERE / "data" / "results.js").read_text(encoding="utf-8")) + "\n</script>\n<script>\n"
                    + safe((HERE / "app.js").read_text(encoding="utf-8")) + "\n</script>")
if a.pdf_base is not None:
    html = html.replace(GH + "paper.pdf", a.pdf_base + "paper.pdf").replace(GH + "synopsis.pdf", a.pdf_base + "synopsis.pdf")
assert 'src="app.js"' not in html and 'href="style.css"' not in html
Path(a.out).write_text(html, encoding="utf-8")
print("wrote", a.out, round(len(html) / 1024), "KB")
