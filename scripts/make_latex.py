"""Convert Journal.md into LaTeX: an IEEE conference paper and the Amrita course-report template.

    python3 scripts/make_latex.py
    -> report/latex_ieee/      main.tex + figures/        (IEEEtran, conference option; upload the folder to Overleaf)
    -> report/latex_amrita/    main.tex + chapters/ + figures/ + images/   (Amrita B.Tech project-report template)

The Amrita template is read from ~/Downloads/CourseProjectReport_LatexTemplate (front matter and page set-up kept).
Figure, table and section numbers in the text become \\ref{} links, so they follow LaTeX's own numbering.
"""
from __future__ import annotations

import re
import shutil
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOURNAL = ROOT / "Journal.md"
TEMPLATE = Path.home() / "Downloads" / "CourseProjectReport_LatexTemplate"
MONTH = "December 2026"
AUTHORS = [("Satya Srinivas Paladugu", "BL.AI.U4AID24063"), ("Roydon Vilber Rodrigues", "BL.AI.U4AID24059"), ("Prithvi S", "BL.AI.U4AID24076")]
FACULTY = [("Suja P", "p_suja@blr.amrita.edu")]   # co-author of the paper; not a student, so not on the report cover


# ------------------------------------------------------------------ markdown -> blocks
def parse(md):
    """[(level, heading, blocks)], level 1 for '##', 2 for '###'; plus front matter."""
    out, front, cur = [], [], None
    lines = md.splitlines(); i = 0
    while i < len(lines):
        ln = lines[i]
        m = re.match(r"^(#{2,3}) (.*)", ln)
        if m:
            cur = (len(m.group(1)) - 1, m.group(2).strip(), []); out.append(cur); i += 1; continue
        blocks = front if cur is None else cur[2]
        if ln.startswith("$$"):
            blocks.append(("eq", ln.strip().strip("$").strip())); i += 1; continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip().strip("|"))]
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    rows.append([c.replace("\\|", "|") for c in cells])
                i += 1
            blocks.append(("table", rows)); continue
        m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", ln)
        if m:
            blocks.append(("img", m.group(1))); i += 1; continue
        if ln.startswith("- "):
            blocks.append(("bullet", ln[2:])); i += 1; continue
        if re.match(r"^\d+\. ", ln):
            blocks.append(("num", re.sub(r"^\d+\.\s+", "", ln))); i += 1; continue
        if ln.strip() in ("", "---"):
            i += 1; continue
        blocks.append(("p", ln)); i += 1
    return front, out


# ------------------------------------------------------------------ inline text -> LaTeX
SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
UNI = [("×", r"$\times$"), ("→", r"$\rightarrow$"), ("−", r"$-$"), ("≈", r"$\approx$"), ("±", r"$\pm$"), ("≥", r"$\geq$"),
       ("≤", r"$\leq$"), ("·", r"$\cdot$"), ("°", r"$^\circ$"), ("Δ", r"$\Delta$"), ("†", r"\dag{}"), ("…", r"\ldots{}"),
       ("—", "---"), ("–", "--"), ("ℝ", r"$\mathbb{R}$"), ("θ", r"$\theta$"), ("‖", r"$\|$")]
ROMAN = "I II III IV V VI VII VIII IX X XI XII".split()


def esc(t):
    t = t.replace("\\", r"\textbackslash{}")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("~", r"\textasciitilde{}"), ("^", r"\^{}"),
                 ("{", r"\{"), ("}", r"\}")):
        t = t.replace(a, b)
    t = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: "$^{" + m.group(0).translate(SUPER) + "}$", t)
    for a, b in UNI:
        t = t.replace(a, b)
    t = re.sub(r'"([^"]*)"', r"``\1''", t)
    t = re.sub(r"(\d) \\%", r"\1~\\%", t)
    return t


def cites(t):
    """[1]–[4] -> \\cite{b1,b2,b3,b4}; [8], [9] -> \\cite{b8,b9}."""
    def one(m):
        nums, prev, sep = [], None, None
        for tok in re.finditer(r"\[(\d+)\]|(–|--|,)", m.group(0)):
            if tok.group(1):
                n = int(tok.group(1))
                nums += list(range(prev + 1, n + 1)) if sep in ("–", "--") and prev else [n]
                prev = n
            else:
                sep = tok.group(2)
        return r"\cite{" + ",".join(f"b{n}" for n in nums) + "}"
    return re.sub(r"\[\d+\](?:\s*(?:,|–|--)\s*\[\d+\])*", one, t)


def refs(t):
    t = re.sub(r"Fig\. (\d+)([ab]?)", lambda m: f"Fig.~\\ref{{fig:{m.group(1)}}}{m.group(2)}", t)
    t = re.sub(r"Table ([IVX]+)\b", lambda m: f"Table~\\ref{{tab:{m.group(1)}}}", t)
    def sec(m):
        parts = re.split(r"(, | and )", m.group(2))
        return m.group(1) + "~" + "".join(p if p in (", ", " and ") else f"\\ref{{sec:{p}}}" for p in parts)
    return re.sub(r"(Sections?) ((?:[IVX]+(?:-[A-H])?)(?:(?:, | and )[IVX]+(?:-[A-H])?)*)\b(?![a-z])", sec, t)


def inline(text):
    """**bold**, *italic*, `code`, $math$, citations and cross-references -> LaTeX."""
    out = []
    for tok in re.split(r"(\$[^$]+\$|`[^`]+`|\*\*[^*]+\*\*|\*[^*\s][^*]*\*)", text):
        if not tok:
            continue
        if tok.startswith("$"):
            out.append(tok)
        elif tok.startswith("`"):
            out.append(r"\texttt{" + esc(tok[1:-1]) + "}")
        elif tok.startswith("**"):
            out.append(r"\textbf{" + inline(tok[2:-2]) + "}")
        elif tok.startswith("*"):
            out.append(r"\emph{" + inline(tok[1:-1]) + "}")
        else:
            out.append(refs(cites(esc(tok))))
    return "".join(out)


# ------------------------------------------------------------------ blocks -> LaTeX
def png_size(path):
    with open(path, "rb") as f:
        h = f.read(24)
    return struct.unpack(">II", h[16:24])


def table_tex(rows, wide, star):
    ncol = len(rows[0])
    lens = [min(max(max(len(re.sub(r"[*`$]", "", r[c])) for r in rows), 4), 40) for c in range(ncol)]
    tot = sum(lens); avail = 0.98 - 0.012 * ncol
    spec = "".join(f">{{\\raggedright\\arraybackslash}}p{{{avail * l / tot:.3f}\\linewidth}}" for l in lens)
    body = [r"\hline", " & ".join(inline(c) for c in rows[0]) + r" \\", r"\hline"]
    body += [" & ".join(inline(c) for c in r) + r" \\" for r in rows[1:]] + [r"\hline"]
    size = r"\scriptsize" if (wide or ncol >= 5) else r"\footnotesize"
    return f"{size}\n\\setlength{{\\tabcolsep}}{{3pt}}\n\\begin{{tabular}}{{{spec}}}\n" + "\n".join(body) + "\n\\end{tabular}"


def render(blocks, ctx):
    """blocks of one section -> LaTeX. ctx: dict(mode='ieee'|'amrita', figdir=...)."""
    out, i = [], 0
    while i < len(blocks):
        kind, x = blocks[i]
        nxt = blocks[i + 1] if i + 1 < len(blocks) else (None, None)
        if kind == "p" and re.match(r"^\*\*TABLE [IVX]+\.", x):
            num, cap = re.match(r"^\*\*TABLE ([IVX]+)\.\s*(.+?)\*\*$", x).groups()
            rows = nxt[1]; note = blocks[i + 2][1] if i + 2 < len(blocks) and blocks[i + 2][0] == "p" else None
            chars = sum(min(max(max(len(r[c]) for r in rows), 5), 45) for c in range(len(rows[0])))
            wide = ctx["mode"] == "ieee" and (chars > 95 or len(rows[0]) >= 6)
            env = "table*" if wide else "table"
            t = [f"\\begin{{{env}}}[!t]", r"\centering", f"\\caption{{{inline(cap)}}}\\label{{tab:{num}}}",
                 table_tex(rows, wide, env)]
            if note:
                t.append(f"\\par\\vspace{{3pt}}\\parbox{{0.97\\linewidth}}{{\\scriptsize {inline(note)}}}")
            t.append(f"\\end{{{env}}}")
            out.append("\n".join(t)); i += 3 if note else 2; continue
        if kind == "img":
            path = ROOT / x; name = Path(x).name
            w, h = png_size(path)
            cap = nxt[1] if nxt[0] == "p" and nxt[1].startswith("*Fig.") else ""
            n, text = re.match(r"^\*Fig\. (\d+)\.\s*(.+)\*$", cap).groups()
            wide = ctx["mode"] == "ieee" and (w / h > 1.9 or "damages_all" in name)
            env = "figure*" if wide else "figure"
            width = r"0.82\linewidth" if (ctx["mode"] == "amrita" and w / h < 1.6) else r"\linewidth"
            out.append(f"\\begin{{{env}}}[!t]\n\\centering\n\\includegraphics[width={width}]{{{ctx['figdir']}/{name}}}\n"
                       f"\\caption{{{inline(text)}}}\\label{{fig:{n}}}\n\\end{{{env}}}")
            i += 2 if cap else 1; continue
        if kind == "eq":
            out.append("\\begin{equation}\n" + x.rstrip(",").strip() + "\n\\end{equation}"); i += 1; continue
        if kind in ("bullet", "num"):
            env = "itemize" if kind == "bullet" else "enumerate"; items = []
            while i < len(blocks) and blocks[i][0] == kind:
                items.append(r"\item " + inline(blocks[i][1])); i += 1
            out.append(f"\\begin{{{env}}}\n" + "\n".join(items) + f"\n\\end{{{env}}}"); continue
        m = re.match(r"^\*\*([^*]+?\.)\*\*\s*(.*)", x)
        out.append((r"\textit{" + inline(m.group(1)) + "} " + inline(m.group(2))) if m else inline(x))
        i += 1
    return "\n\n".join(out)


def heading_label(level, head, parent):
    m = re.match(r"^([IVX]+|[A-H])\.\s+(.*)", head)
    if not m:
        return head, None
    key = m.group(1) if level == 1 else f"{parent}-{m.group(1)}"
    return m.group(2), key


def bibliography(sections):
    refs_blocks = next(b for lvl, h, b in sections if h == "References")
    items = []
    for kind, x in refs_blocks:
        m = re.match(r"^\[(\d+)\]\s+(.*)", x) if kind == "p" else None
        if m:
            items.append(f"\\bibitem{{b{m.group(1)}}} " + inline(m.group(2)))
    return "\\begin{thebibliography}{00}\n" + "\n".join(items) + "\n\\end{thebibliography}"


def copy_figures(dst):
    dst.mkdir(parents=True, exist_ok=True)
    md = JOURNAL.read_text(encoding="utf8")
    for x in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md):
        shutil.copy(ROOT / x, dst / Path(x).name)


PREAMBLE_EXTRA = r"""\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{array}
\usepackage{textcomp}
"""


# ------------------------------------------------------------------ IEEE conference paper
def build_ieee():
    front, secs = parse(JOURNAL.read_text(encoding="utf8"))
    out_dir = ROOT / "report" / "latex_ieee"; shutil.rmtree(out_dir, ignore_errors=True)
    copy_figures(out_dir / "figures")
    title = next(x for k, x in front if x.startswith("# "))[2:]
    abstract = re.sub(r"^\*\*Abstract—\*\*\s*", "", next(x for k, x in front if x.startswith("**Abstract")))
    keys = re.sub(r"^\*\*Index Terms—\*\*\s*", "", next(x for k, x in front if x.startswith("**Index")))
    mails = re.findall(r"[\w.]+@[\w.]+", next(x for k, x in front if x.startswith("E-mail")))
    authors = r" \and ".join(
        f"\\IEEEauthorblockN{{{n}}}\n\\IEEEauthorblockA{{\\textit{{Amrita School of Artificial Intelligence}} \\\\\n"
        f"\\textit{{Amrita Vishwa Vidyapeetham}}\\\\\nBengaluru, India \\\\\n{{\\footnotesize {esc(mails[k].split('@')[0])}\\\\@{esc(mails[k].split('@')[1])}}}}}"
        for k, (n, _) in enumerate(AUTHORS + FACULTY))
    body, parent = [], None
    skip = {"References", "Appendix A. Reproducibility", "B. Modules"}
    for lvl, head, blocks in secs:
        if lvl == 1:
            parent = (re.match(r"^([IVX]+)\.", head) or [None, None])[1]
        if head in skip or (lvl == 1 and head.startswith("Appendix")) or (lvl == 2 and parent is None and head.startswith("B.")):
            continue
        name, key = heading_label(lvl, head, parent)
        if head == "Acknowledgment":
            body.append(r"\section*{Acknowledgment}")
        else:
            body.append(("\\section{" if lvl == 1 else "\\subsection{") + inline(name) + "}" + (f"\\label{{sec:{key}}}" if key else ""))
        body.append(render(blocks, dict(mode="ieee", figdir="figures")))
    tex = (r"\documentclass[conference]{IEEEtran}" + "\n" + r"\IEEEoverridecommandlockouts" + "\n" + PREAMBLE_EXTRA +
           r"\usepackage{cite}" + "\n" + r"\usepackage{xcolor}" + "\n\n\\begin{document}\n\n"
           f"\\title{{{inline(title)}}}\n\n\\author{{{authors}}}\n\n\\maketitle\n\n"
           f"\\begin{{abstract}}\n{inline(abstract)}\n\\end{{abstract}}\n\n\\begin{{IEEEkeywords}}\n{inline(keys)}\n\\end{{IEEEkeywords}}\n\n"
           + "\n\n".join(body) + "\n\n" + bibliography(secs) + "\n\n\\end{document}\n")
    (out_dir / "main.tex").write_text(tex, encoding="utf8")
    print("wrote", out_dir / "main.tex")


# ------------------------------------------------------------------ Amrita course report
CHAPTERS = [  # (file, chapter title, header text, [md sections]); a list of several '##' sections makes each a \section
    ("chapter1", "INTRODUCTION", "INTRODUCTION", ["I. Introduction"]),
    ("chapter2", "LITERATURE REVIEW", "LITERATURE REVIEW", ["II. Literature Review"]),
    ("chapter3", "SYSTEM SPECIFICATIONS", "SYSTEM SPECIFICATIONS", ["V/A. Hardware and software", "V/C. Compute"]),
    ("chapter4", "SYSTEM DESIGN", "SYSTEM DESIGN", ["III. Data", "IV/*. Methodology", "IV/A. Reconstruction methods",
                                                    "IV/D. What the corrector should do", "IV/E. The corrector"]),
    ("chapter5", "SYSTEM IMPLEMENTATION", "SYSTEM IMPLEMENTATION", ["V/B. Modules"]),
    ("chapter6", "SYSTEM TESTING", "SYSTEM TESTING", ["IV/B. Scoring against the scan", "IV/C. Movement from the clean mesh",
                                                      "IV/F. Restoring the photograph first", "IV/G. Photographs from outside FaceScape"]),
    ("chapter7", "RESULTS AND ANALYSIS", "RESULTS AND ANALYSIS", ["VI. Results and Analysis", "VII. Skin Colour Under Damage",
                                                                  "VIII. Discussion"]),
    ("conclusion", "CONCLUSION AND FUTURE SCOPE", "CONCLUSION", ["X. Conclusion and Future Work", "IX. Limitations and Ethical Considerations"]),
]
ABBREV = [("3DMM", "3D Morphable Model"), ("FLAME", "Faces Learned with an Articulated Model and Expressions"),
          ("ICP", "Iterative Closest Point"), ("MLP", "Multilayer Perceptron"), ("CI", "Confidence Interval"),
          ("BFR", "Blind Face Restoration"), ("BFM", "Basel Face Model"), ("ITA", "Individual Typology Angle"),
          ("GPU", "Graphics Processing Unit"), ("UV", "Texture coordinate space"), ("$\\Delta$E2000", "CIEDE2000 colour difference")]


def chapter_header(name):
    return ("\\pagestyle{fancy}\n\\fancyhf{}\n" f"\\fancyhead[L]{{{name}}}\n\\fancyhead[R]{{{MONTH}}}\n"
            "\\fancyfoot[L]{Amrita School of AI, Bengaluru}\n\\fancyfoot[R]{Page \\thepage}\n"
            "\\renewcommand{\\headrulewidth}{0pt}\n\\thispagestyle{fancy}\n\n")


def build_amrita():
    front, secs = parse(JOURNAL.read_text(encoding="utf8"))
    out_dir = ROOT / "report" / "latex_amrita"; shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / "chapters").mkdir(parents=True); (out_dir / "images").mkdir()
    shutil.copy(TEMPLATE / "images" / "univA.png", out_dir / "images" / "univA.png")
    copy_figures(out_dir / "figures")
    # index md sections: top-level by name; subsections by "ROMAN/LETTER"
    top, subs, parent = {}, {}, None
    for lvl, head, blocks in secs:
        if lvl == 1:
            parent = (re.match(r"^([IVX]+)\.", head) or [None, None])[1]; top[head] = (head, blocks, parent)
        else:
            subs.setdefault(parent, []).append((head, blocks))
    for fname, ctitle, hdr, parts in CHAPTERS:
        txt = [chapter_header(hdr) + "".join(f"\\label{{sec:{k}}}" for k in {"chapter3": ["V"], "chapter4": ["IV"]}.get(fname, []))]
        for part in parts:
            if "/" in part:                                   # one subsection of a '##' section, as a \section
                rom, rest = part.split("/", 1)
                if rest.startswith("*."):                      # the '##' section's own intro text
                    head, blocks, _ = top[next(h for h in top if h.startswith(rom + "."))]
                    txt.append("\\section{" + inline(rest[3:]) + "}\n\n" + render(blocks, dict(mode="amrita", figdir="figures")))
                    continue
                head, blocks = next((h, b) for h, b in subs[rom] if h == rest)
                name, key = heading_label(2, head, rom)
                txt.append(f"\\section{{{inline(name)}}}\\label{{sec:{key}}}\n\n" + render(blocks, dict(mode="amrita", figdir="figures")))
                continue
            head, blocks, rom = top[part]
            many = len(parts) > 1
            name, key = heading_label(1, head, None)
            intro = render(blocks, dict(mode="amrita", figdir="figures"))
            if many:
                txt.append(f"\\section{{{inline(name)}}}\\label{{sec:{key}}}\n\n" + intro)
            else:
                txt.append(f"\\label{{sec:{key}}}\n\n" + intro)
            for h, b in subs.get(rom, []):
                if rom == "V":
                    continue
                n2, k2 = heading_label(2, h, rom)
                cmd = "\\subsection{" if many else "\\section{"
                txt.append(cmd + inline(n2) + "}" + f"\\label{{sec:{k2}}}\n\n" + render(b, dict(mode="amrita", figdir="figures")))
        (out_dir / "chapters" / f"{fname}.tex").write_text("\n\n".join(txt) + "\n", encoding="utf8")
    (out_dir / "chapters" / "references.tex").write_text(chapter_header("REFERENCES") +
        "\\addcontentsline{toc}{chapter}{REFERENCES}\n\\renewcommand{\\bibname}{REFERENCES}\n" + bibliography(secs) + "\n", encoding="utf8")

    # main file: the template's front matter with our details
    t = (TEMPLATE / "ProjectReport(AID).tex").read_text(encoding="utf8")
    title = next(x for k, x in front if x.startswith("# "))[2:]
    abstract = re.sub(r"^\*\*Abstract—\*\*\s*", "", next(x for k, x in front if x.startswith("**Abstract")))
    t = t.replace(r"\usepackage{fancyhdr}", PREAMBLE_EXTRA.replace(r"\usepackage{graphicx}" + "\n", "") + r"\usepackage{fancyhdr}" + "\n\\usepackage{float}")
    t = t.replace(r"\graphicspath{{images/}}", r"\graphicspath{{images/}{figures/}}")
    t = t.replace(r"\usepackage{amsmath, amsfonts, amssymb}  % Math-related packages",
                  r"\usepackage{amsmath, amsfonts, amssymb}  % Math-related packages" + "\n\\usepackage{mathptmx}  % Times New Roman for text and maths")
    t = t.replace(r"{\Large\bfseries{\color{red}Give your Project Title}}", "{\\Large\\bfseries " + inline(title) + "}")
    t = t.replace(r"\textbf{A PROJECT REPORT \\ (23AID303 QUANTUM COMPUTING AND ALGORITHMS)}",
                  r"\textbf{A PROJECT REPORT \\ ({\color{red}COURSE CODE AND COURSE NAME})}")
    stud = "\n".join(f"        {{\\Large{{{r} \\hspace{{1cm}} {n}}}}} \\\\\n        \\vspace{{0.5cm}}" for n, r in AUTHORS)
    t = re.sub(r"        \{\\Large\{\\color\{red\}BL\.AI\.U4AID24------ \\hspace\{1cm\} Name1\}\} \\\\.*?Student 3\n",
               lambda m: stud + "\n", t, flags=re.S)
    t = t.replace(r"{December 2026} %Specify the month and year", "{" + MONTH + "}")
    t = t.replace("univa.png", "univA.png")
    t = t.replace(r"\textbf{\color{red}“Project Title”}", r"\textbf{``" + inline(title) + "''}")
    rows = "\n".join(f"            {r} & {n} \\\\" for n, r in AUTHORS)
    t = re.sub(r"            \\color\{red\}BL\.AI\.U4AID24xxx & Name1 \\\\.*?Name4 \\\\\n", lambda m: rows + "\n", t, flags=re.S)
    t = t.replace("23AID303 - Quantum Computing and Algorithms", r"{\color{red}COURSE CODE AND COURSE NAME}")
    t = t.replace(r"\textcolor{red}{One paragraph summary of the project...}", inline(abstract))
    ab = "\n".join(f"{a} ~~~~ & -- & ~~~~ {b} \\\\" for a, b in ABBREV)
    t = re.sub(r"TT ~~~~ & -- & ~~~~ Truth Table\s*\\\\\s*\nANF ~~~~ & -- & ~~~~ Algebraic Normal Form \\\\", lambda m: ab, t)
    chap = "\n\n".join(f"\\chapter{{{ct}}}\n\\input{{chapters/{f}}}" for f, ct, _, _ in CHAPTERS)
    t = re.sub(r"\\chapter\{INTRODUCTION\}.*?\\input\{chapters/conclusion\}", lambda m: chap, t, flags=re.S)
    t = re.sub(r"\\renewcommand\{\\bibname\}\{References\}\n\\bibliographystyle\{ieeetr\}\n\\addcontentsline\{toc\}\{chapter\}\{REFERENCES\}\n\\bibliography\{mybib\}",
               lambda m: r"\input{chapters/references}", t)
    t = t.replace(r"\fancyhead[R]{Month, Year}", "\\fancyhead[R]{" + MONTH + "}").replace("Dept. of CSE, ASC, Bengaluru", "Amrita School of AI, Bengaluru")
    t = t.split(r"\end{document}")[0]
    t = re.sub(r"% Header and Footer Configuration for List of Publications.*$", "", t, flags=re.S) + "\n\\end{document}\n"
    (out_dir / "main.tex").write_text(t, encoding="utf8")
    print("wrote", out_dir / "main.tex")


if __name__ == "__main__":
    build_ieee(); build_amrita()
