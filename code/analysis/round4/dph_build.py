"""Build the DPH 2027 submission files from docs/dph2027/abstract.md.

Writes docs/dph2027/abstract.docx (python-docx) and docs/dph2027/abstract.pdf (HTML printed by headless Edge).
Both use Times New Roman 12 pt, justified text, A4 pages with 2.5 cm margins, and carry no author metadata.
"""
import base64
import html
import os
import re
import subprocess

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from pypdf import PdfReader, PdfWriter

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
SRC = "docs/dph2027/abstract.md"
FIG = "results/figures/dph2027/fig1_per_class_recall.png"
OUT = "docs/dph2027/abstract"
EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
WORK = os.path.join(os.environ.get("TEMP", "C:/Windows/Temp"), "dph_build")
FONT = "Times New Roman"


def parse(path):
    """Blocks of (kind, payload): title, heading, para, table (rows of cells), refs (list of strings)."""
    blocks, table, refs = [], [], []
    for line in open(path, encoding="utf-8").read().splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not set("".join(cells)) <= set("-: "):
                table.append(cells)
            continue
        if table:
            blocks.append(("table", table))
            table = []
        if not line.strip():
            continue
        if line.startswith("# "):
            blocks.append(("title", line[2:]))
        elif line.startswith("## "):
            blocks.append(("heading", line[3:]))
        elif re.match(r"\d+\. ", line) and blocks and blocks[-1] == ("heading", "References"):
            refs.append(line.split(". ", 1)[1])
        else:
            blocks.append(("para", line))
    if table:
        blocks.append(("table", table))
    if refs:
        blocks.append(("refs", refs))
    return blocks


def runs(text):
    """Split markdown inline emphasis into (text, bold, italic) pieces."""
    out = []
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if part.startswith("**"):
            out.append((part[2:-2], True, False))
        elif part.startswith("*"):
            out.append((part[1:-1], False, True))
        elif part:
            out.append((part, False, False))
    return out


def set_font(run, size=12, bold=False, italic=False):
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    run.bold, run.italic = bold, italic


def add_para(doc, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12, space_after=6, bold_all=False):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(0)
    for t, b, i in runs(text):
        set_font(p.add_run(t), size, b or bold_all, i)
    return p


def build_docx(blocks):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.5))
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = FONT, Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    for kind, payload in blocks:
        if kind == "title":
            add_para(doc, payload, WD_ALIGN_PARAGRAPH.CENTER, 14, 12, bold_all=True)
        elif kind == "heading":
            p = add_para(doc, payload, WD_ALIGN_PARAGRAPH.LEFT, 12, 3, bold_all=True)
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.keep_with_next = True
        elif kind == "para" and payload.startswith("**Figure 1.**"):
            pic = doc.add_paragraph()
            pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pic.paragraph_format.keep_with_next = True
            pic.add_run().add_picture(FIG, width=Cm(16.0))
            add_para(doc, payload, size=11)
        elif kind == "para" and payload.startswith("**Table 1.**"):
            p = add_para(doc, payload, size=11, space_after=3)
            p.paragraph_format.keep_with_next = True
        elif kind == "para":
            add_para(doc, payload)
        elif kind == "table":
            t = doc.add_table(rows=len(payload), cols=len(payload[0]))
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            widths = [Cm(2.4), Cm(1.9), Cm(2.2), Cm(4.4), Cm(5.1)]
            for r, row in enumerate(payload):
                for c, cell in enumerate(row):
                    tc = t.cell(r, c)
                    tc.width = widths[c]
                    tc.text = ""
                    p = tc.paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c else WD_ALIGN_PARAGRAPH.LEFT
                    p.paragraph_format.space_after = Pt(0)
                    set_font(p.add_run(cell), 11, bold=(r == 0))
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
        elif kind == "refs":
            for k, ref in enumerate(payload, 1):
                p = add_para(doc, f"{k}. {ref}", WD_ALIGN_PARAGRAPH.LEFT, 11, 2)
                p.paragraph_format.left_indent = Cm(0.6)
                p.paragraph_format.first_line_indent = Cm(-0.6)
    props = doc.core_properties
    props.author = props.last_modified_by = props.comments = props.keywords = props.subject = ""
    props.title = blocks[0][1]
    doc.save(OUT + ".docx")


def inline_html(text):
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    return re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)


def build_pdf(blocks):
    title = blocks[0][1]
    css = """@page { size: A4; margin: 2.5cm; }
body { font-family: 'Times New Roman', Times, serif; font-size: 12pt; line-height: 1.25; margin: 0; }
h1 { font-size: 14pt; text-align: center; margin: 0 0 12pt; }
h2 { font-size: 12pt; margin: 9pt 0 3pt; break-after: avoid; }
p { text-align: justify; margin: 0 0 6pt; }
p.cap { font-size: 11pt; break-after: avoid; }
table { border-collapse: collapse; margin: 0 auto 8pt; font-size: 11pt; break-inside: avoid; }
td, th { border: 0.6pt solid #000; padding: 1.5pt 6pt; text-align: center; }
td:first-child, th:first-child { text-align: left; }
figure { margin: 6pt 0 0; break-inside: avoid; text-align: center; }
figure img { width: 16cm; }
figcaption { font-size: 11pt; text-align: justify; margin-top: 3pt; }
ol { padding-left: 0.6cm; margin: 0; font-size: 11pt; }
li { margin-bottom: 2pt; text-align: left; }"""
    body = []
    pending_fig = None
    for kind, payload in blocks:
        if kind == "title":
            body.append(f"<h1>{inline_html(payload)}</h1>")
        elif kind == "heading":
            body.append(f"<h2>{inline_html(payload)}</h2>")
        elif kind == "para" and payload.startswith("**Figure 1.**"):
            img = base64.b64encode(open(FIG, "rb").read()).decode()
            body.append(f'<figure><img src="data:image/png;base64,{img}"><figcaption>{inline_html(payload)}</figcaption></figure>')
        elif kind == "para" and payload.startswith("**Table 1.**"):
            body.append(f'<p class="cap">{inline_html(payload)}</p>')
        elif kind == "para":
            body.append(f"<p>{inline_html(payload)}</p>")
        elif kind == "table":
            head = "".join(f"<th>{inline_html(c)}</th>" for c in payload[0])
            rows = "".join("<tr>" + "".join(f"<td>{inline_html(c)}</td>" for c in r) + "</tr>" for r in payload[1:])
            body.append(f"<table><tr>{head}</tr>{rows}</table>")
        elif kind == "refs":
            body.append("<ol>" + "".join(f"<li>{inline_html(r)}</li>" for r in payload) + "</ol>")
    page = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{css}</style></head><body>{''.join(body)}</body></html>")
    os.makedirs(WORK, exist_ok=True)
    page_path = os.path.join(WORK, "abstract.html")
    with open(page_path, "w", encoding="utf-8") as f:
        f.write(page)
    raw = os.path.join(WORK, "abstract_edge.pdf")
    if os.path.exists(raw):
        os.remove(raw)
    subprocess.run([EDGE, "--headless", "--disable-gpu", f"--user-data-dir={os.path.join(WORK, 'profile')}",
                    "--no-pdf-header-footer", f"--print-to-pdf={raw}", page_path],
                   check=True, capture_output=True, timeout=120)
    reader = PdfReader(raw)
    writer = PdfWriter()
    for page_ in reader.pages:
        writer.add_page(page_)
    writer.add_metadata({"/Title": title, "/Author": "", "/Creator": "", "/Producer": "", "/Subject": "", "/Keywords": ""})
    with open(OUT + ".pdf", "wb") as f:
        writer.write(f)
    os.remove(raw)
    return len(reader.pages)


if __name__ == "__main__":
    blocks = parse(SRC)
    build_docx(blocks)
    print("pages", build_pdf(blocks))
