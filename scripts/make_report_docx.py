"""Build the Amrita project-report .docx from Journal.md, inside the official template (no third-party libraries).

    python3 scripts/make_report_docx.py [--template "~/Downloads/Template - Project Report - BDA.docx"]
    -> report/TrueFace3D_Report_Amrita.docx

The template's cover page, logo, page set-up and footers are kept. Front matter: abstract, a table of contents, a list
of figures and a list of tables as Word fields (Word asks to update them on opening; page numbers appear then).
Chapters follow the template: 1 Introduction, 2 Literature Review, 3 System Specifications, 4 Proposed Methodology,
5 System Implementation, 6 Results and Analysis, 7 Conclusion and Future Scope, References. Formatting follows the
template's instructions: Times New Roman, single line spacing, justified text, numbered and titled figures and tables,
chapter name at the left of the page header. Figures and tables are renumbered in order of appearance.
"""
from __future__ import annotations

import argparse
import re
import shutil
import struct
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOURNAL = ROOT / "Journal.md"
OUT = ROOT / "report" / "TrueFace3D_Report_Amrita.docx"
TEMPLATE = Path.home() / "Downloads" / "Template - Project Report - BDA.docx"
TITLE = "FaceScape-C: A Scan-Scored Corruption Benchmark for Monocular 3D Face Reconstruction and an Image-Free FLAME-Code Corrector"
FONT = "Times New Roman"
TEXT_W_IN = 5.7                    # usable text width of the template page (8.5 in minus 1.58 in + 1.18 in margins)


# ------------------------------------------------------------------ low-level WordprocessingML helpers
def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rpr(b=False, i=False, sz=24, va=None, mono=False, color=None):
    f = "Consolas" if mono else FONT
    x = f'<w:rFonts w:ascii="{f}" w:eastAsia="{f}" w:hAnsi="{f}" w:cs="{f}"/>'
    if b: x += "<w:b/><w:bCs/>"
    if i: x += "<w:i/><w:iCs/>"
    if color: x += f'<w:color w:val="{color}"/>'
    x += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    if va: x += f'<w:vertAlign w:val="{va}"/>'
    return f"<w:rPr>{x}</w:rPr>"


def run(t, **k):
    return f'<w:r>{rpr(**k)}<w:t xml:space="preserve">{esc(t)}</w:t></w:r>'


def ppr(jc="both", before=0, after=120, line=240, keep=False, outline=None, pbb=False, ind_left=None, hanging=None, sect=""):
    x = ""
    if keep: x += "<w:keepNext/>"
    if pbb: x += "<w:pageBreakBefore/>"
    x += f'<w:spacing w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="auto"/>'
    if ind_left is not None:
        x += f'<w:ind w:left="{ind_left}"' + (f' w:hanging="{hanging}"' if hanging else "") + "/>"
    x += f'<w:jc w:val="{jc}"/>'
    if outline is not None: x += f'<w:outlineLvl w:val="{outline}"/>'
    return f"<w:pPr>{x}{sect}</w:pPr>"


def para(runs, **k):
    return f"<w:p>{ppr(**k)}{runs}</w:p>"


# ------------------------------------------------------------------ inline markdown and LaTeX -> runs
SUP = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")
GREEK = {r"\beta": "β", r"\psi": "ψ", r"\theta": "θ", r"\phi": "φ", r"\omega": "ω", r"\Delta": "Δ", r"\approx": "≈",
         r"\in": "∈", r"\cdot": "·", r"\to": "→", r"\sum": "Σ", r"\lVert": "‖", r"\rVert": "‖", r"\min": "min",
         r"\mathbb{R}": "ℝ"}


def latex_runs(s, sz=24, b=False):
    """Small LaTeX subset (as used in Journal.md) -> runs with real super/subscripts."""
    s = s.replace("{,}", ",").replace("\\qquad", "   ").replace("\\quad", "  ").replace("\\,", " ").replace("\\ ", " ")
    s = re.sub(r"\\(?:big|Big|left|right)\b", "", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1/\2)", s)
    for k, v in sorted(GREEK.items(), key=lambda kv: -len(kv[0])):
        s = s.replace(k, v)
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\tilde\s*\{\\(?:mathbf|mathcal|boldsymbol)\s*\{?(\w)\}?\}", lambda m: m.group(1) + "\u0303", s)
    s = re.sub(r"\\tilde\s*\{?(\w)\}?", lambda m: m.group(1) + "\u0303", s)
    s = re.sub(r"\\(?:mathbf|mathcal|boldsymbol|mathrm)\s*", "", s)
    s = s.replace("\\", "")
    for _ in range(3):                                   # {p} -> p, so _{p∈T({M})} becomes a clean subscript group
        s = re.sub(r"(?<![\^_])\{([^{}\s]{1,3})\}", r"\1", s)
    out, i = [], 0
    clean = lambda t: t.replace("{", "").replace("}", "")
    for m in re.finditer(r"([\^_])(\{[^{}]*\}|[^\s{])", s):
        out.append(run(clean(s[i:m.start()]), i=True, sz=sz, b=b))
        out.append(run(clean(m.group(2)), i=True, sz=sz, b=b, va="superscript" if m.group(1) == "^" else "subscript"))
        i = m.end()
    out.append(run(clean(s[i:]), i=True, sz=sz, b=b))
    return "".join(o for o in out if "<w:t xml:space=\"preserve\"></w:t>" not in o)


def inline(text, sz=24, b=False, i=False):
    """**bold**, *italic*, `code`, $math$ -> runs."""
    out = []
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$[^$]+\$)", text):
        if not tok:
            continue
        if tok.startswith("**"):
            out.append(inline(tok[2:-2], sz, True, i))
        elif tok.startswith("*") and len(tok) > 2:
            out.append(inline(tok[1:-1], sz, b, True))
        elif tok.startswith("`"):
            out.append(run(tok[1:-1], sz=sz - 2, mono=True, b=b))
        elif tok.startswith("$"):
            out.append(latex_runs(tok[1:-1], sz, b))
        else:
            out.append(run(tok, b=b, i=i, sz=sz))
    return "".join(out)


# ------------------------------------------------------------------ fields, tables, figures
def field(instr, placeholder, sz=24):
    return (f'<w:r>{rpr(sz=sz)}<w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r>{rpr(sz=sz)}<w:instrText xml:space="preserve"> {esc(instr)} </w:instrText></w:r>'
            f'<w:r>{rpr(sz=sz)}<w:fldChar w:fldCharType="separate"/></w:r>{run(placeholder, sz=sz)}'
            f'<w:r>{rpr(sz=sz)}<w:fldChar w:fldCharType="end"/></w:r>')


def field_block(instr, lines, sz=24):
    """A TOC-type field whose cached result is the given lines (shown by any viewer; Word refreshes page numbers)."""
    ps = []
    for k, (lvl, t) in enumerate(lines):
        r = run(t, sz=sz, b=(lvl == 0))
        if k == 0:
            r = (f'<w:r>{rpr(sz=sz)}<w:fldChar w:fldCharType="begin"/></w:r><w:r>{rpr(sz=sz)}<w:instrText xml:space="preserve"> '
                 f'{esc(instr)} </w:instrText></w:r><w:r>{rpr(sz=sz)}<w:fldChar w:fldCharType="separate"/></w:r>') + r
        if k == len(lines) - 1:
            r += f'<w:r>{rpr(sz=sz)}<w:fldChar w:fldCharType="end"/></w:r>'
        ps.append(para(r, jc="left", after=60, ind_left=360 * lvl))
    return "".join(ps)


def caption(kind, n, text):
    """'Figure n: text' / 'Table n: text' with a SEQ field (feeds the list of figures/tables)."""
    lab = "Figure" if kind == "Figure" else "Table"
    (FIG_LINES if lab == "Figure" else TAB_LINES).append(re.sub(r"[*`$]", "", text))
    r = run(f"{lab} ", b=True, sz=22) + field(f"SEQ {lab} \\* ARABIC", str(n), 22).replace(rpr(sz=22), rpr(b=True, sz=22)) \
        + run(": ", b=True, sz=22) + inline(text, 22)
    return para(r, jc="center", before=60 if kind == "Figure" else 120, after=200 if kind == "Figure" else 80, keep=kind == "Table")


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


TOC_LINES, FIG_LINES, TAB_LINES = [], [], []


class Doc:
    def __init__(self):
        self.body, self.media, self.rels, self.headers = [], [], [], []
        self.rid, self.pic = 200, 1

    def add(self, x):
        self.body.append(x)

    def image(self, path, width_in=TEXT_W_IN):
        w, h = png_size(path)
        width_in = min(width_in, w / 300.0 * 1.25, TEXT_W_IN)
        cx = int(width_in * 914400); cy = int(cx * h / w)
        self.rid += 1; rid = f"rId{self.rid}"; name = f"report_fig{self.pic}.png"
        self.media.append((path, name)); self.rels.append((rid, "image", f"media/{name}"))
        pid = 1000 + self.pic; self.pic += 1
        a = "http://schemas.openxmlformats.org/drawingml/2006/main"
        pic = "http://schemas.openxmlformats.org/drawingml/2006/picture"
        drawing = (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
                   f'<wp:docPr id="{pid}" name="Figure {pid}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="{a}" noChangeAspect="1"/>'
                   f'</wp:cNvGraphicFramePr><a:graphic xmlns:a="{a}"><a:graphicData uri="{pic}"><pic:pic xmlns:pic="{pic}">'
                   f'<pic:nvPicPr><pic:cNvPr id="{pid}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/>'
                   f'<a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/>'
                   f'</a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
                   f'</wp:inline></w:drawing></w:r>')
        self.add(para(drawing, jc="center", before=120, after=0, keep=True))

    def header(self, text):
        self.rid += 1; rid = f"rId{self.rid}"; n = len(self.headers) + 2
        self.headers.append((f"header{n}.xml", text)); self.rels.append((rid, "header", f"header{n}.xml"))
        return rid


def table_xml(rows, widths=None, sz=18):
    ncol = len(rows[0])
    total = int(TEXT_W_IN * 1440)
    if widths is None:
        lens = [max(len(re.sub(r"[*`$]", "", r[c])) for r in rows) for c in range(ncol)]
        lens = [min(max(l, 7), 55) for l in lens]
        widths = [int(total * l / sum(lens)) for l in lens]
        small = [w < 760 for w in widths]
        if any(small):                                  # no column narrower than about 0.53 in
            free = total - 760 * sum(small); big = sum(w for w, sm in zip(widths, small) if not sm)
            widths = [760 if sm else int(w * free / big) for w, sm in zip(widths, small)]
    border = "".join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="000000"/>' for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
    x = (f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>{border}</w:tblBorders>'
         f'<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="60" w:type="dxa"/><w:right w:w="60" w:type="dxa"/></w:tblCellMar></w:tblPr>'
         f'<w:tblGrid>{"".join(f"<w:gridCol w:w=\"{w}\"/>" for w in widths)}</w:tblGrid>')
    for k, r in enumerate(rows):
        x += "<w:tr>" + ("<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>" if k == 0 else "<w:trPr><w:cantSplit/></w:trPr>")
        for c, cell in enumerate(r):
            shade = '<w:shd w:val="clear" w:color="auto" w:fill="D9D9D9"/>' if k == 0 else ""
            x += (f'<w:tc><w:tcPr><w:tcW w:w="{widths[c]}" w:type="dxa"/>{shade}</w:tcPr>'
                  + para(inline(cell, sz, b=(k == 0)), jc="center" if (k > 0 and c > 0 and re.fullmatch(r"[-+−\d.,%→ \[\]*—·]+|[\d,]+", cell.strip())) else "left",
                         after=0, line=240) + "</w:tc>")
        x += "</w:tr>"
    return x + "</w:tbl>" + para("", after=120)


# ------------------------------------------------------------------ parse Journal.md into sections and blocks
def parse(md):
    """{heading: [blocks]} for ## and ### headings; block = (kind, payload)."""
    sections, cur, lines = {}, "_front", md.splitlines()
    sections[cur] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("## ") or ln.startswith("### "):
            cur = ln.lstrip("#").strip(); sections[cur] = []; i += 1; continue
        if ln.startswith("$$"):
            sections[cur].append(("eq", ln.strip().strip("$").strip())); i += 1; continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    rows.append([c.replace("\\|", "|") for c in cells])
                i += 1
            sections[cur].append(("table", rows)); continue
        m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", ln)
        if m:
            sections[cur].append(("img", m.group(1))); i += 1; continue
        if re.match(r"^- ", ln):
            sections[cur].append(("bullet", ln[2:])); i += 1; continue
        if re.match(r"^\d+\. ", ln):
            sections[cur].append(("num", ln)); i += 1; continue
        if ln.strip() in ("", "---"):
            i += 1; continue
        sections[cur].append(("p", ln)); i += 1
    return sections


SECTION_REFS = [("Sections IV-E and VI-D", "Sections 4.6 and 6.4"), ("Sections IV and VI", "Chapters 4 and 6"),
                ("Section IV-E", "Section 4.6"), ("Section IV-B", "Section 4.4"), ("Section VI-E", "Section 6.5"),
                ("Section VI-G", "Section 6.7"), ("Section III", "Section 4.1"), ("Section V)", "Chapter 5)"),
                ("(Section V", "(Chapter 5")]


class Numbering:
    """Renumber figures (Fig. N) and tables (TABLE/Table roman) in order of appearance in the report."""
    def __init__(self, sections, order):
        self.fig, self.tab = {}, {}
        for key in order:
            for kind, x in sections.get(key, []):
                if kind == "p" and x.startswith("*Fig. "):
                    n = re.match(r"\*Fig\. (\d+)\.", x).group(1); self.fig.setdefault(n, len(self.fig) + 1)
                if kind == "p" and x.startswith("**TABLE "):
                    n = re.match(r"\*\*TABLE ([IVX]+)\.", x).group(1); self.tab.setdefault(n, len(self.tab) + 1)

    def text(self, t):
        for a, b in SECTION_REFS:
            t = t.replace(a, b)
        t = re.sub(r"Figs?\. (\d+)([a-c]?)((?:, \d+)*)", lambda m: ("Figs. " if "," in m.group(3) else "Fig. ")
                   + str(self.fig.get(m.group(1), m.group(1))) + m.group(2)
                   + "".join(f", {self.fig.get(x, x)}" for x in re.findall(r"\d+", m.group(3))), t)
        t = re.sub(r"\b(?:TABLE|Table) ([IVX]+)\b", lambda m: f"Table {self.tab.get(m.group(1), m.group(1))}", t)
        return t


# ------------------------------------------------------------------ build
def render_blocks(doc, blocks, num, sub_prefix=None, skip_first_heading=False):
    """Write a list of parsed blocks. Captions become numbered captions; images get the following caption."""
    pending_table_caption = None
    eqn = getattr(doc, "eqn", 0)
    k = 0
    while k < len(blocks):
        kind, x = blocks[k]
        if kind == "p" and x.startswith("**TABLE "):
            m = re.match(r"\*\*TABLE ([IVX]+)\. (.*)\*\*$", x)
            pending_table_caption = (num.tab[m.group(1)], num.text(m.group(2)))
        elif kind == "table":
            if pending_table_caption:
                doc.add(caption("Table", *pending_table_caption)); pending_table_caption = None
            doc.add(table_xml([[num.text(c) for c in r] for r in x]))
        elif kind == "img":
            path = ROOT / x
            cap = blocks[k + 1][1] if k + 1 < len(blocks) and blocks[k + 1][1].startswith("*Fig.") else None
            doc.image(path)
            if cap:
                m = re.match(r"\*Fig\. (\d+)\. (.*)\*$", cap)
                doc.add(caption("Figure", num.fig[m.group(1)], num.text(m.group(2)))); k += 1
        elif kind == "eq":
            eqn += 1
            doc.add(para(latex_runs(x) + run(f"\t({eqn})", sz=24),
                         jc="center", before=60, after=120).replace("<w:pPr>", '<w:pPr><w:tabs><w:tab w:val="right" w:pos="8200"/></w:tabs>'))
        elif kind == "bullet":
            doc.add(para(run("•\t") + inline(num.text(x)), ind_left=500, hanging=280, after=60))
        elif kind == "num":
            m = re.match(r"^(\d+)\. (.*)", x)
            doc.add(para(run(f"{m.group(1)}.\t") + inline(num.text(m.group(2))), ind_left=500, hanging=280, after=60))
        elif kind == "p" and x.startswith("*Fig."):
            pass
        else:
            doc.add(para(inline(num.text(x))))
        k += 1
    doc.eqn = eqn


def h1(doc, n, title):
    TOC_LINES.append((0, f"CHAPTER {n} – {title.upper()}"))
    doc.add(para(run(f"CHAPTER – {n}", b=True, sz=32), jc="center", before=0, after=60, pbb=False, keep=True))
    doc.add(para(run(title.upper(), b=True, sz=32), jc="center", after=360, keep=True, outline=0))


def h2(doc, label, title):
    TOC_LINES.append((1, f"{label}  {title}"))
    doc.add(para(run(f"{label}  {title}", b=True, sz=28), jc="left", before=240, after=120, keep=True, outline=1))


def h3(doc, label, title):
    TOC_LINES.append((2, f"{label}  {title}"))
    doc.add(para(run(f"{label}  {title}", b=True, sz=24), jc="left", before=160, after=80, keep=True, outline=2))


def end_section(doc, header_rid, first=False):
    sect = (f'<w:sectPr><w:headerReference w:type="default" r:id="{header_rid}"/><w:footerReference w:type="default" r:id="rId17"/>'
            f'<w:pgSz w:w="12240" w:h="15840" w:code="1"/><w:pgMar w:top="1987" w:right="1699" w:bottom="1699" w:left="2275" '
            f'w:header="720" w:footer="720" w:gutter="0"/>' + ('<w:pgNumType w:start="1"/>' if first else "") +
            '<w:cols w:space="720"/><w:docGrid w:linePitch="360"/></w:sectPr>')
    doc.add(f"<w:p>{ppr(after=0, sect=sect)}</w:p>")


def strip_heading(h):
    return re.sub(r"^[A-Z]+\. ", "", re.sub(r"^[IVX]+\. ", "", h))


def build(template):
    md = JOURNAL.read_text(encoding="utf8")
    S = parse(md)
    H = {k.split(".")[0] if re.match(r"^[IVX]+\.", k) else k: k for k in S}        # "I" -> "I. Introduction"
    key = lambda prefix: next(k for k in S if k.startswith(prefix))
    order = ["I. Introduction", key("A. Parametric"), key("B. Evaluating"), key("C. Robustness benchmarks"), key("D. Reconstruction from"),
             key("E. Robustness through"), key("F. Summary"), key("A. Source"), key("B. Views"), key("C. Damage"),
             key("D. Size"), key("IV. Methodology"), key("A. Reconstruction methods"), key("B. Scan-scored"), key("C. Drift"),
             key("D. Problem"), key("E. Image-free"), key("F. Restore-then"), key("G. Generalisation"), key("H. Image-seeing"),
             key("B. Modules"), key("C. Compute"), key("A. Accuracy and robustness"), key("B. Which damage"), key("C. Drift is not"),
             key("D. The FLAME"), key("E. Restore first"), key("F. Photographs"), key("G. Image-seeing teacher"), key("VII. Discussion"),
             key("VIII. Limitations"), key("IX. Conclusion")]
    num = Numbering(S, order)
    doc = Doc()

    # ---------------- Chapter 1
    intro = S["I. Introduction"]
    h1(doc, 1, "Introduction")
    h2(doc, "1.1", "Introduction to Monocular 3D Face Reconstruction")
    render_blocks(doc, intro[0:2], num)
    h2(doc, "1.2", "Motivation and Problem Statement")
    render_blocks(doc, intro[2:6], num)
    h2(doc, "1.3", "Objectives and Contributions")
    cstart = next(i for i, b in enumerate(intro) if b[1].startswith("Our contributions"))
    render_blocks(doc, intro[cstart + 1:cstart + 6], num)
    h2(doc, "1.4", "Organisation of the Report")
    doc.add(para(inline("Chapter 2 reviews the literature on parametric face models, the evaluation of 3D face reconstruction, robustness "
                        "benchmarks, reconstruction from degraded images and face restoration. Chapter 3 lists the software and hardware "
                        "requirements. Chapter 4 describes the FaceScape-C dataset, the high-level design of the study, the evaluation "
                        "protocol and the low-level design of the proposed corrector. Chapter 5 describes the implementation modules. "
                        "Chapter 6 reports and discusses the results, and Chapter 7 concludes with limitations and future scope.")))
    end_section(doc, doc.header("CHAPTER 1 – INTRODUCTION"), first=True)

    # ---------------- Chapter 2
    h1(doc, 2, "Literature Review")
    for n, k in enumerate(["A. Parametric", "B. Evaluating", "C. Robustness benchmarks", "D. Reconstruction from", "E. Robustness through", "F. Summary"], 1):
        kk = key(k); h2(doc, f"2.{n}", strip_heading(kk)); render_blocks(doc, S[kk], num)
    end_section(doc, doc.header("CHAPTER 2 – LITERATURE REVIEW"))

    # ---------------- Chapter 3
    h1(doc, 3, "System Specifications")
    hw = dict((r[0], r[1]) for r in [b for b in S[key("A. Hardware")] if b[0] == "table"][0][1][1:])
    doc.add(para(inline("The study combines a CPU-only laptop, used for building the dataset, scoring, training the corrector and "
                        "running the explorer, with free cloud GPUs on Kaggle, used for running the five reconstruction methods on "
                        "thousands of images.")))
    h2(doc, "3.1", "Software Requirements")
    doc.add(caption("Table", 0, "Software requirements").replace(">0<", ">S<"))
    sw = [["Component", "Specification"], ["Operating system", "Ubuntu 26.04 LTS (local); Kaggle Python notebook image (cloud)"],
          ["Language and libraries", hw.get("Language and libraries", "")], ["Reconstruction methods", hw.get("Method code", "")],
          ["Face restorers", "GFPGAN v1.4, CodeFormer (official weights)"], ["Visualisation", hw.get("Visualisation", "")],
          ["Tools", "Git, Kaggle CLI (two accounts), Jupyter / nbconvert, LibreOffice"]]
    doc.add(table_xml(sw, widths=[2300, int(TEXT_W_IN * 1440) - 2300]))
    h2(doc, "3.2", "Hardware Requirements")
    doc.add(caption("Table", 0, "Hardware requirements").replace(">0<", ">H<"))
    hwrows = [["Component", "Specification"], ["Local workstation", hw.get("Local workstation", "")], ["Cloud GPU", hw.get("Cloud GPU", "")],
              ["Storage", "About 60 GB for FaceScape sources, FaceScape-C (6.5 GB), fit bundles and caches"]]
    doc.add(table_xml(hwrows, widths=[2300, int(TEXT_W_IN * 1440) - 2300]))
    end_section(doc, doc.header("CHAPTER 3 – SYSTEM SPECIFICATIONS"))

    # ---------------- Chapter 4
    h1(doc, 4, "Proposed Methodology")
    h2(doc, "4.1", "Dataset Description: FaceScape-C")
    for n, k in enumerate(["A. Source", "B. Views", "C. Damage", "D. Size"], 1):
        kk = key(k); h3(doc, f"4.1.{n}", strip_heading(kk)); render_blocks(doc, S[kk], num)
    h2(doc, "4.2", "High-Level Design")
    render_blocks(doc, S[key("IV. Methodology")], num)
    for lab, k in (("4.3", "A. Reconstruction methods"), ("4.4", "B. Scan-scored"), ("4.5", "C. Drift")):
        kk = key(k); h2(doc, lab, strip_heading(kk)); render_blocks(doc, S[kk], num)
    h2(doc, "4.6", "Low-Level Design: Image-Free FLAME-Code Corrector")
    h3(doc, "4.6.1", strip_heading(key("D. Problem"))); render_blocks(doc, S[key("D. Problem")], num)
    h3(doc, "4.6.2", "Corrector Architecture, Loss and Training"); render_blocks(doc, S[key("E. Image-free")], num)
    for lab, k in (("4.7", "F. Restore-then"), ("4.8", "G. Generalisation"), ("4.9", "H. Image-seeing")):
        kk = key(k); h2(doc, lab, strip_heading(kk)); render_blocks(doc, S[kk], num)
    end_section(doc, doc.header("CHAPTER 4 – PROPOSED METHODOLOGY"))

    # ---------------- Chapter 5
    h1(doc, 5, "System Implementation")
    h2(doc, "5.1", "Modules Used with Description"); render_blocks(doc, S[key("B. Modules")], num)
    h2(doc, "5.2", "Compute and Workflow"); render_blocks(doc, S[key("C. Compute")], num)
    end_section(doc, doc.header("CHAPTER 5 – SYSTEM IMPLEMENTATION"))

    # ---------------- Chapter 6
    h1(doc, 6, "Results and Analysis")
    for n, k in enumerate(["A. Accuracy and robustness", "B. Which damage", "C. Drift is not", "D. The FLAME", "E. Restore first",
                           "F. Photographs", "G. Image-seeing teacher"], 1):
        kk = key(k); h2(doc, f"6.{n}", strip_heading(kk)); render_blocks(doc, S[kk], num)
    h2(doc, "6.8", "Discussion"); render_blocks(doc, S[key("VII. Discussion")], num)
    end_section(doc, doc.header("CHAPTER 6 – RESULTS AND ANALYSIS"))

    # ---------------- Chapter 7
    h1(doc, 7, "Conclusion and Future Scope")
    h2(doc, "7.1", "Limitations and Ethical Considerations"); render_blocks(doc, S[key("VIII. Limitations")], num)
    h2(doc, "7.2", "Conclusion and Future Scope"); render_blocks(doc, S[key("IX. Conclusion")], num)
    end_section(doc, doc.header("CHAPTER 7 – CONCLUSION AND FUTURE SCOPE"))

    # ---------------- References (last section: uses the body's final sectPr)
    doc.add(para(run("REFERENCES", b=True, sz=32), jc="center", after=240, outline=0))
    for b in S["References"]:
        if b[0] == "p" and re.match(r"^\[\d+\]", b[1]):
            m = re.match(r"^(\[\d+\]) (.*)", b[1])
            doc.add(para(run(m.group(1) + "\t", sz=22) + inline(m.group(2), 22), ind_left=600, hanging=600, after=80))
    ref_hdr = doc.header("REFERENCES")

    # second pass: table captions in chapter 3 were written with placeholders; give every table its final number
    body = "".join(doc.body)
    tnum = iter(range(1, 100))
    body = re.sub(r'(<w:instrText xml:space="preserve"> SEQ Table \\\* ARABIC </w:instrText></w:r><w:r>.*?<w:t xml:space="preserve">)([^<]*)(</w:t>)',
                  lambda m: m.group(1) + str(next(tnum)) + m.group(3), body)
    return body, doc, ref_hdr, num


def assemble(template, out):
    body, doc, ref_hdr, num = build(template)
    # chapter 3 adds two tables before the journal's first table; shift journal table numbers in captions/text by 2
    body = shift_tables(body)
    work = OUT.parent / "_docx_build"; shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    with zipfile.ZipFile(template) as z:
        z.extractall(work)
    x = (work / "word/document.xml").read_text(encoding="utf8")
    head, rest = x.split("<w:body>", 1)
    items = re.findall(r"(<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>|<w:sectPr.*?</w:sectPr>)", rest, re.S)

    def set_text(p, text, sz=None):
        ts = list(re.finditer(r"(<w:t(?: [^>]*)?>)([^<]*)(</w:t>)", p))
        if not ts:
            return p
        out, last = [], 0
        for k, m in enumerate(ts):
            out.append(p[last:m.start()]); out.append(m.group(1) + (esc(text) if k == 0 else "") + m.group(3)); last = m.end()
        return "".join(out) + p[last:]

    cover = [it for k, it in enumerate(items[:18]) if k not in (8, 9, 12)]     # drop blank lines: the long title needs room
    cover[0] = set_text(cover[0], TITLE)
    cover[7] = set_text(cover[7], "Subject Code & Name: [TODO]")
    assert "Faculty" in "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", cover[8])), "cover layout changed"
    abstract_head = items[18]
    abstract_par = set_text(items[20], "ABSTRACT_PLACEHOLDER")
    S = parse(JOURNAL.read_text(encoding="utf8"))
    abs_text = next(b[1] for b in S["_front"] if b[1].startswith("**Abstract"))
    abs_text = re.sub(r"^\*\*Abstract—\*\* ", "", abs_text)
    keywords = next(b[1] for b in S["_front"] if b[1].startswith("**Index Terms"))
    keywords = re.sub(r"^\*\*Index Terms—\*\* ", "", keywords)
    abstract = (para(inline(abs_text), jc="both", after=200) + para(run("Keywords: ", b=True) + inline(keywords, i=True), jc="both"))
    front_sect = items[39]
    toc_lines = [(0, "ABSTRACT")] + TOC_LINES + [(0, "REFERENCES")]
    toc = items[40] + field_block('TOC \\o "1-3" \\h \\z \\u', toc_lines) + items[66]
    lof = (items[67] + field_block('TOC \\h \\z \\c "Figure"', [(1, f"Figure {k}: {t}") for k, t in enumerate(FIG_LINES, 1)])
           + items[72] + items[73]
           + field_block('TOC \\h \\z \\c "Table"', [(1, f"Table {k}: {t}") for k, t in enumerate(TAB_LINES, 1)]) + items[77])
    final_sect = items[-1].replace('<w:headerReference w:type="first" r:id="rId18"/>', f'<w:headerReference w:type="default" r:id="{ref_hdr}"/>') \
        .replace("<w:titlePg/>", "").replace('<w:pgNumType w:start="1"/>', "")
    new_body = "".join(cover) + abstract_head + abstract + front_sect + toc + lof + body + final_sect
    (work / "word/document.xml").write_text(head + "<w:body>" + new_body + "</w:body></w:document>", encoding="utf8")

    # media, headers, relationships, content types, update-fields-on-open
    (work / "word/media").mkdir(exist_ok=True)
    for src, name in doc.media:
        shutil.copy(src, work / "word/media" / name)
    hdr_tpl = (work / "word/header1.xml").read_text(encoding="utf8")
    root_open = re.match(r"(.*?<w:hdr[^>]*>)", hdr_tpl, re.S).group(1)
    for fname, text in doc.headers:
        p = para(run(text, sz=20, i=True), jc="left", after=0).replace(
            "<w:pPr>", '<w:pPr><w:pBdr><w:bottom w:val="single" w:sz="4" w:space="1" w:color="000000"/></w:pBdr>')
        (work / "word" / fname).write_text(root_open + p + "</w:hdr>", encoding="utf8")
    rels = (work / "word/_rels/document.xml.rels").read_text(encoding="utf8")
    T = {"image": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
         "header": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/header"}
    add = "".join(f'<Relationship Id="{rid}" Type="{T[t]}" Target="{tgt}"/>' for rid, t, tgt in doc.rels)
    (work / "word/_rels/document.xml.rels").write_text(rels.replace("</Relationships>", add + "</Relationships>"), encoding="utf8")
    ct = (work / "[Content_Types].xml").read_text(encoding="utf8")
    ct_add = "".join(f'<Override PartName="/word/{f}" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>'
                     for f, _ in doc.headers)
    if 'Extension="png"' not in ct:
        ct_add += '<Default Extension="png" ContentType="image/png"/>'
    (work / "[Content_Types].xml").write_text(ct.replace("</Types>", ct_add + "</Types>"), encoding="utf8")
    st = (work / "word/settings.xml").read_text(encoding="utf8")
    if "updateFields" not in st:
        st = re.sub(r"(<w:settings[^>]*>)", r'\1<w:updateFields w:val="true"/>', st, count=1)
    (work / "word/settings.xml").write_text(st, encoding="utf8")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(work.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(work).as_posix())
    shutil.rmtree(work)
    print("wrote", out, f"({out.stat().st_size / 1e6:.1f} MB); figures {doc.pic - 1}, headers {len(doc.headers)}")


def shift_tables(body):
    """Journal table n -> report table: Table 1 (chapter 2) stays; chapter 3 adds two tables, so later ones move by 2."""
    return re.sub(r"(?<!\w)Table (\d+)(?=[\s,.:;)\]]|</w:t>)", lambda m: f"Table {int(m.group(1)) + (2 if int(m.group(1)) >= 2 else 0)}", body)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=Path, default=TEMPLATE)
    a = ap.parse_args()
    assemble(a.template, OUT)
