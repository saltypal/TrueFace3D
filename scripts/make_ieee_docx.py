"""Build an IEEE-journal-style two-column Word manuscript from Journal.md (no third-party libraries).

    python3 scripts/make_ieee_docx.py   ->  report/TrueFace3D_IEEE.docx

Layout follows the IEEE Transactions template: US Letter, 0.75 in top / 1 in bottom / 0.625 in side margins, title and
authors across the page, body in two 3.5 in columns with 0.25 in gap, Times New Roman 10 pt, abstract and index terms
9 pt bold, section heads "I. INTRODUCTION" in small capitals, subsection heads "A. Title" in italics, equations
numbered at the right margin, "TABLE I" captions above tables (8 pt), "Fig. 1." captions below figures (8 pt),
references 8 pt with hanging numbers. Wide tables and figures switch to a full-width block. The template-mapping and
reproducibility appendices of Journal.md are left out (they belong to the course report, not the journal paper).
"""
from __future__ import annotations

import re
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_report_docx import inline, latex_runs, parse, png_size, rpr, run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JOURNAL = ROOT / "Journal.md"
OUT = ROOT / "report" / "TrueFace3D_IEEE_conference.docx"
COL_TW, FULL_TW = 5040, 10440                 # column and full text width in twips (3.5 in, 7.25 in)
BODY = 20                                     # 10 pt
SKIP = ("Appendix A. Reproducibility", "Appendix B. Mapping to the Amrita project-report template", "B. Modules")


def pp(jc="both", before=0, after=0, first=0, left=None, hanging=None, keep=False, tabs="", sect=""):
    x = "<w:keepNext/>" if keep else ""
    x += tabs
    x += f'<w:spacing w:before="{before}" w:after="{after}" w:line="240" w:lineRule="auto"/>'
    if left is not None or first:
        x += "<w:ind" + (f' w:left="{left}"' if left is not None else "") + (f' w:hanging="{hanging}"' if hanging else "") \
             + (f' w:firstLine="{first}"' if first else "") + "/>"
    x += f'<w:jc w:val="{jc}"/>'
    return f"<w:pPr>{x}{sect}</w:pPr>"


def P(runs, **k):
    return f"<w:p>{pp(**k)}{runs}</w:p>"


def smallcaps(xml):
    return xml.replace("<w:rPr>", "<w:rPr><w:smallCaps/>")


def sect(cols, last=False):
    c = f'<w:cols w:num="2" w:space="360"/>' if cols == 2 else '<w:cols w:space="720"/>'
    return ('<w:sectPr>' + ("" if last else '<w:type w:val="continuous"/>') +
            '<w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1080" w:right="900" w:bottom="1440" w:left="900" '
            'w:header="720" w:footer="720" w:gutter="0"/>' + c + "</w:sectPr>")


class Doc:
    def __init__(self):
        self.body, self.media, self.cols, self.pic, self.eq = [], [], 1, 1, 0

    def add(self, x):
        self.body.append(x)

    def columns(self, n):
        """End the current section (continuous break) so that what follows uses n columns."""
        if n != self.cols:
            self.add(f"<w:p>{pp(sect=sect(self.cols))}</w:p>")
            self.cols = n

    def image(self, path, width_tw):
        w, h = png_size(path)
        cx = int(width_tw / 1440 * 914400); cy = int(cx * h / w)
        rid = f"rId{100 + self.pic}"; name = f"fig{self.pic}.png"; pid = 1000 + self.pic; self.pic += 1
        self.media.append((path, name, rid))
        a = "http://schemas.openxmlformats.org/drawingml/2006/main"; pic = "http://schemas.openxmlformats.org/drawingml/2006/picture"
        d = (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
             f'<wp:docPr id="{pid}" name="Figure {pid}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="{a}" noChangeAspect="1"/>'
             f'</wp:cNvGraphicFramePr><a:graphic xmlns:a="{a}"><a:graphicData uri="{pic}"><pic:pic xmlns:pic="{pic}">'
             f'<pic:nvPicPr><pic:cNvPr id="{pid}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/>'
             f'<a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/>'
             f'</a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
             f'</wp:inline></w:drawing></w:r>')
        self.add(P(d, jc="center", before=120, keep=True))


def width_chars(rows):
    return sum(min(max(max(len(re.sub(r"[*`$]", "", r[c])) for r in rows), 5), 45) for c in range(len(rows[0])))


def author_block(names, mails):
    """IEEE conference author block: one borderless column per author (name, affiliation, e-mail)."""
    w = FULL_TW // len(names)
    x = (f'<w:tbl><w:tblPr><w:tblW w:w="{FULL_TW}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/></w:tblPr>'
         f'<w:tblGrid>{"".join(f"<w:gridCol w:w=\"{w}\"/>" for _ in names)}</w:tblGrid><w:tr>')
    for k, n in enumerate(names):
        lines = [run(n, sz=22)] + [run(t, i=True, sz=20) for t in ("Amrita School of Artificial Intelligence", "Amrita Vishwa Vidyapeetham")] \
            + [run("Bengaluru, India", sz=20)] + [run(x, sz=16) for x in ((mails[k].split("@")[0], "@" + mails[k].split("@")[1]) if k < len(mails) else ())]
        x += f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/></w:tcPr>' + "".join(P(l, jc="center") for l in lines) + "</w:tc>"
    return x + "</w:tr></w:tbl>"


def table(rows, width, sz=16):
    ncol = len(rows[0])
    lens = [min(max(max(len(re.sub(r"[*`$]", "", r[c])) for r in rows), 5), 45) for c in range(ncol)]
    ws = [int(width * l / sum(lens)) for l in lens]
    rule = lambda s, sz=8: f'<w:{s} w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'
    x = (f'<w:tbl><w:tblPr><w:tblW w:w="{width}" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>{rule("top")}{rule("bottom")}'
         f'</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="50" w:type="dxa"/><w:right w:w="50" w:type="dxa"/>'
         f'</w:tblCellMar></w:tblPr><w:tblGrid>{"".join(f"<w:gridCol w:w=\"{w}\"/>" for w in ws)}</w:tblGrid>')
    for k, r in enumerate(rows):
        x += "<w:tr><w:trPr>" + ("<w:tblHeader/>" if k == 0 else "") + "<w:cantSplit/></w:trPr>"
        for c, cell in enumerate(r):
            b = f'<w:tcBorders>{rule("bottom", 4)}</w:tcBorders>' if k == 0 else ""
            num = k > 0 and c > 0 and re.fullmatch(r"[-+−\d.,%→ \[\]*—·]+", cell.strip() or "x")
            x += (f'<w:tc><w:tcPr><w:tcW w:w="{ws[c]}" w:type="dxa"/>{b}</w:tcPr>'
                  + P(inline(cell, sz), jc="center" if (num or k == 0) else "left", keep=k < len(rows) - 1) + "</w:tc>")
        x += "</w:tr>"
    return x + "</w:tbl>"


def build():
    S = parse(JOURNAL.read_text(encoding="utf8"))
    doc = Doc()
    front = [b[1] for b in S["_front"]]
    doc.add(P(run(next(t for t in front if t.startswith("# "))[2:], sz=48), jc="center", after=240))
    names = re.findall(r"\*\*([^*]+)\*\*", next(t for t in front if t.startswith("**Satya")))
    mails = re.findall(r"[\w.]+@[\w.]+", next(t for t in front if t.startswith("E-mail")))
    doc.add(author_block(names, mails))
    doc.add(P("", after=160))
    doc.columns(2)
    for t in front:
        if t.startswith(("**Abstract", "**Index")):
            lab, rest = re.match(r"\*\*(.+?—)\*\*\s*(.*)", t).groups()
            lab = lab.replace("Index Terms", "Keywords")
            doc.add(P(run(lab, b=True, i=True, sz=18) + inline(rest, 18, b=True), first=202, after=100))

    for head, blocks in S.items():
        if head == "_front" or head in SKIP:
            continue
        sub = re.match(r"[A-H]\.\s", head)
        if sub:
            doc.add(P(run(head, i=True, sz=BODY), jc="left", before=120, after=60, keep=True))
        else:
            doc.add(P(smallcaps(run(head.upper(), sz=BODY)), jc="center", before=200, after=100, keep=True))
        refs = head == "References"
        i = 0
        while i < len(blocks):
            kind, x = blocks[i]
            nxt = blocks[i + 1] if i + 1 < len(blocks) else (None, None)
            if kind == "p" and re.match(r"^\*\*TABLE [IVX]+\.", x):
                m = re.match(r"^\*\*TABLE ([IVX]+)\.\s*(.+?)\*\*$", x)
                rows = nxt[1] if nxt[0] == "table" else None
                wide = rows is not None and width_chars(rows) > 120
                if wide:
                    doc.columns(1)
                doc.add(P(smallcaps(run(f"TABLE {m.group(1)}", sz=16)), jc="center", before=160, keep=True))
                doc.add(P(smallcaps(inline(m.group(2), 16)), jc="center", after=60, keep=True))
                if rows:
                    doc.add(table(rows, FULL_TW if wide else COL_TW, 14 if (not wide and len(rows[0]) >= 5) else 16))
                    doc.add(P("", after=60)); i += 1
                if wide:
                    doc.columns(2)
                i += 1; continue
            if kind == "table":
                doc.add(table(x, COL_TW)); doc.add(P("", after=120)); i += 1; continue
            if kind == "img":
                path = ROOT / x
                cap = nxt[1] if nxt[0] == "p" and nxt[1].startswith("*Fig.") else None
                w, h = png_size(path); wide = any(k in x for k in ("damages_all", "architecture", "corrector_arch"))
                if wide:
                    doc.columns(1)
                doc.image(path, FULL_TW if wide else COL_TW)
                if cap:
                    m = re.match(r"^\*Fig\. (\d+)\.\s*(.+)\*$", cap)
                    doc.add(P(run(f"Fig. {m.group(1)}. ", sz=16) + inline(m.group(2), 16), jc="both", after=160))
                    i += 1
                if wide:
                    doc.columns(2)
                i += 1; continue
            if kind == "eq":
                doc.eq += 1
                tabs = '<w:tabs><w:tab w:val="center" w:pos="2520"/><w:tab w:val="right" w:pos="5040"/></w:tabs>'
                doc.add(P(run("\t", sz=BODY) + latex_runs(x, BODY) + run(f"\t({doc.eq})", sz=BODY), jc="left", before=80, after=80, tabs=tabs))
                i += 1; continue
            if kind in ("bullet", "num"):
                lab, txt = ("•", x) if kind == "bullet" else re.match(r"^(\d+\.)\s+(.*)", x).groups()
                doc.add(P(run(lab + "\t", sz=BODY) + inline(txt, BODY), left=360, hanging=200, after=40))
                i += 1; continue
            if refs:
                m = re.match(r"^(\[\d+\])\s+(.*)", x)
                if m:
                    doc.add(P(run(m.group(1) + "\t", sz=16) + inline(m.group(2), 16), left=440, hanging=440, after=30,
                              tabs='<w:tabs><w:tab w:val="left" w:pos="440"/></w:tabs>'))
                i += 1; continue
            m = re.match(r"^\*\*([^*]+?\.)\*\*\s*(.*)", x)            # run-in head -> italic, IEEE style
            if m:
                doc.add(P(run(m.group(1) + " ", i=True, sz=BODY) + inline(m.group(2), BODY), first=202))
            else:
                doc.add(P(inline(x, BODY), first=202))
            i += 1
    return doc


def write(doc):
    work = OUT.parent / "_ieee_build"; shutil.rmtree(work, ignore_errors=True)
    (work / "word/_rels").mkdir(parents=True); (work / "_rels").mkdir(); (work / "word/media").mkdir()
    W = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
         'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
         'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"')
    body = "".join(doc.body) + sect(doc.cols, last=True)
    (work / "word/document.xml").write_text(f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {W}><w:body>{body}</w:body></w:document>', encoding="utf8")
    (work / "word/styles.xml").write_text(
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles {W}><w:docDefaults><w:rPrDefault>{rpr(sz=BODY)}'
        '</w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style></w:styles>', encoding="utf8")
    (work / "word/settings.xml").write_text(
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:settings {W}><w:defaultTabStop w:val="360"/><w:compat>'
        '<w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>', encoding="utf8")
    R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    rels = [f'<Relationship Id="rIdS" Type="{R}/styles" Target="styles.xml"/>', f'<Relationship Id="rIdT" Type="{R}/settings" Target="settings.xml"/>']
    for src, name, rid in doc.media:
        shutil.copy(src, work / "word/media" / name)
        rels.append(f'<Relationship Id="{rid}" Type="{R}/image" Target="media/{name}"/>')
    (work / "word/_rels/document.xml.rels").write_text(
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships '
        f'xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{"".join(rels)}</Relationships>', encoding="utf8")
    (work / "_rels/.rels").write_text(
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'<Relationship Id="rId1" Type="{R}/officeDocument" Target="word/document.xml"/></Relationships>', encoding="utf8")
    WM = "application/vnd.openxmlformats-officedocument.wordprocessingml"
    (work / "[Content_Types].xml").write_text(
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        f'<Override PartName="/word/document.xml" ContentType="{WM}.document.main+xml"/>'
        f'<Override PartName="/word/styles.xml" ContentType="{WM}.styles+xml"/>'
        f'<Override PartName="/word/settings.xml" ContentType="{WM}.settings+xml"/></Types>', encoding="utf8")
    if OUT.exists():
        OUT.unlink()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(work.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(work).as_posix())
    shutil.rmtree(work)
    print("wrote", OUT, f"({OUT.stat().st_size / 1e6:.1f} MB); figures {doc.pic - 1}, equations {doc.eq}")


if __name__ == "__main__":
    write(build())
