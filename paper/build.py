"""Build paper.pdf and synopsis.pdf from the Markdown files next to this script.

    python paper/build.py

Edit paper.md / synopsis.md, then run this again. Uses the `markdown` package and the
Microsoft Edge (or Chrome) already installed on Windows to print the PDF.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]

PAPER_CSS = """
/* Laid out like a NeurIPS / arXiv preprint: US Letter, 5.5in text block, Times 10pt on 11pt. */
@page { size: letter; margin: 1in 1.5in 1in; @bottom-center { content: counter(page); font: 10pt 'Times New Roman', Times, serif; } }
* { box-sizing: border-box; }
body { margin: 0; color: #000; font: 10pt/1.12 'Times New Roman', Times, 'Nimbus Roman', serif; }
header.title { text-align: center; margin-bottom: 20pt; }
header.title h1 { font: bold 17pt/1.2 'Times New Roman', Times, serif; margin: 0; padding: 9pt 0 10pt;
                  border-top: 4pt solid #000; border-bottom: 1pt solid #000; }
header.title .author { font-weight: bold; margin: 16pt 0 1pt; }
header.title p { text-align: center; }
header.title .aff, header.title .date { margin: 0; }
h2 { font: bold 12pt/1.2 'Times New Roman', Times, serif; margin: 14pt 0 6pt; break-after: avoid; }
h2#abstract { text-align: center; margin-top: 4pt; }
h2#abstract + p { margin: 0 0.5in 14pt; }
h3 { font: bold 10pt/1.2 'Times New Roman', Times, serif; margin: 10pt 0 5pt; break-after: avoid; }
p { margin: 0 0 5.5pt; text-align: justify; hyphens: auto; }
ul, ol { margin: 0 0 6pt; padding-left: 20pt; }
li { margin-bottom: 2pt; text-align: justify; }
strong { font-weight: bold; }
code { font: 9pt 'Courier New', Courier, monospace; }
p.cap { font-size: 9pt; text-align: justify; margin: 3pt 0 12pt; }
p.tcap { font-size: 9pt; text-align: center; margin: 10pt 0 3pt; break-after: avoid; }
p.cap em, p.tcap em { font-style: normal; }
table { border-collapse: collapse; margin: 0 auto 12pt; font-size: 9pt; line-height: 1.2; break-inside: avoid;
        border-top: 1pt solid #000; border-bottom: 1pt solid #000; }
th, td { padding: 2.5pt 6pt; text-align: left; vertical-align: top; }
thead th { border-bottom: 0.6pt solid #000; font-weight: bold; }
td:not(:first-child), th:not(:first-child) { text-align: center; }
img { display: block; width: 100%; margin: 10pt auto 0; break-inside: avoid; }
p:has(> img) { break-inside: avoid; margin: 0; }
.refs p { font-size: 9pt; line-height: 1.2; padding-left: 18pt; text-indent: -18pt; text-align: left; margin-bottom: 4pt; }
"""

CSS = """
@page { size: A4; margin: 20mm 19mm 22mm; @bottom-center { content: counter(page); font: 9pt 'Geologica', sans-serif; color: #5b6475; } }
:root { --ink: #12161f; --ink2: #5b6475; --rule: #dde2ea; --accent: #6a4ce2; }
* { box-sizing: border-box; }
body { margin: 0; color: var(--ink); font: 10.6pt/1.55 'Source Serif 4', Georgia, serif; font-optical-sizing: auto;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; }
header.title { border-top: 3px solid var(--ink); padding-top: 14pt; margin-bottom: 18pt; }
header.title h1 { font: 700 30pt/1 'Geologica', sans-serif; letter-spacing: -0.035em; margin: 0 0 6pt; }
header.title .sub { font: 400 13pt/1.3 'Geologica', sans-serif; color: var(--ink2); margin: 0 0 12pt; max-width: 34em; }
header.title .meta { font: 500 9.5pt 'Geologica', sans-serif; color: var(--ink); }
header.title .meta span { color: var(--ink2); font-weight: 400; }
h2 { font: 650 14pt/1.2 'Geologica', sans-serif; letter-spacing: -0.015em; margin: 18pt 0 6pt; break-after: avoid; }
h3 { font: 600 11.5pt/1.25 'Geologica', sans-serif; margin: 13pt 0 4pt; break-after: avoid; }
p { margin: 0 0 7pt; text-align: justify; hyphens: auto; }
ul, ol { margin: 0 0 8pt; padding-left: 16pt; }
li { margin-bottom: 3pt; }
strong { font-weight: 600; }
code { font: 8.8pt 'JetBrains Mono', Consolas, monospace; background: #f0f2f6; padding: 0 2pt; border-radius: 2pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font: 8.8pt/1.35 'Geologica', sans-serif;
        font-variant-numeric: tabular-nums; break-inside: avoid; }
th, td { padding: 3.5pt 5pt; border-bottom: 0.5pt solid var(--rule); text-align: left; vertical-align: top; }
thead th { border-bottom: 1pt solid var(--ink); font-weight: 600; }
td:not(:first-child), th:not(:first-child) { text-align: right; }
img { display: block; width: 100%; margin: 8pt 0 2pt; break-inside: avoid; }
p:has(> img) { break-inside: avoid; margin-bottom: 0; }
p.cap { font: 8.6pt/1.4 'Geologica', sans-serif; color: var(--ink2); text-align: left; margin-bottom: 10pt; }
h2#abstract + p { font-size: 10pt; background: #f3f5f8; padding: 9pt 11pt; border-left: 2.5pt solid var(--accent); }
.refs p { font-size: 8.8pt; line-height: 1.4; padding-left: 14pt; text-indent: -14pt; margin-bottom: 3pt; text-align: left; }
.synopsis { font-size: 10pt; line-height: 1.45; }
.synopsis h2 { margin-top: 11pt; }
.synopsis h3 { margin: 8pt 0 2pt; font-size: 10.5pt; }
.synopsis p { margin-bottom: 5pt; }
.synopsis table { font-size: 8.8pt; }
"""

FONTS = ('<link href="https://fonts.googleapis.com/css2?family=Geologica:wght@300..800&family=Source+Serif+4:ital,'
         'opsz,wght@0,8..60,400..600;1,8..60,400&family=JetBrains+Mono&display=swap" rel="stylesheet">')


def front_matter(text: str) -> tuple[dict, str]:
    meta = {}
    if text.startswith("---"):
        head, body = text[3:].split("\n---", 1)
        for line in head.strip().splitlines():
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
        return meta, body
    return meta, text


def build(name: str, kind: str):
    meta, body = front_matter((HERE / f"{name}.md").read_text(encoding="utf-8"))
    html = markdown.markdown(body, extensions=["tables", "attr_list", "toc"])
    # figure captions: paragraphs that are only an italic "Figure ..." line
    html = html.replace("<p><em>Figure", '<p class="cap"><em>Figure').replace("<p><em>Table", '<p class="tcap"><em>Table')
    # wrap the reference list so it gets hanging indents
    html = re.sub(r'(<h2 id="references">References</h2>)(.*)$', r'\1<div class="refs">\2</div>', html, flags=re.S)
    if kind == "paper":
        head = f"""<style>{PAPER_CSS}</style>"""
        title = f"""<header class="title"><h1>{meta.get('title', '')}</h1>
<p class="author">{meta.get('author', '')}</p><p class="aff">{meta.get('affiliation', '')}</p><p class="date">{meta.get('date', '')}</p></header>"""
    else:
        head = f"""{FONTS}<style>{CSS}</style>"""
        title = f"""<header class="title"><h1>{meta.get('title', '')}</h1><p class="sub">{meta.get('subtitle', '')}</p>
<p class="meta">{meta.get('author', '')}<span>, {meta.get('date', '')}</span></p></header>"""
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{meta.get('title', name)}</title>
{head}</head><body class="{kind}">
{title}
{html}</body></html>"""
    out_html = HERE / f"{name}.html"
    out_html.write_text(doc, encoding="utf-8")
    browser = next((b for b in BROWSERS if Path(b).exists()), None) or shutil.which("msedge") or shutil.which("chrome")
    if not browser:
        print(f"{out_html.name} written; no Edge/Chrome found for the PDF (open the HTML and print to PDF).")
        return
    pdf = HERE / f"{name}.pdf"
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=15000",
                    f"--print-to-pdf={pdf}", out_html.as_uri()], check=True, capture_output=True, timeout=180)
    print(f"{pdf.name} written")


if __name__ == "__main__":
    build("paper", "paper")
    build("synopsis", "synopsis")
