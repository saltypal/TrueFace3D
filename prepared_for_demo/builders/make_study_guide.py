"""Build presentation/STUDY_GUIDE.html: study_guide_src.html with every [[fig:name|caption]] embedded as a JPEG.

The output contains FaceScape face images (publishable subject 344 only) and stays out of git.
Run after make_study_figures.py: .venv-linux/bin/python prepared_for_demo/builders/make_study_guide.py
"""
import base64, io, re, sys
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
FIG = HERE / "presentation" / "figures"
src = (Path(__file__).resolve().parent / "study_guide_src.html").read_text()
missing = []

def embed(m):
    name, cap = m.group(1).strip(), m.group(2).strip()
    p = FIG / f"{name}.png"
    if not p.is_file():
        missing.append(name)
        return f'<p class="mut">[missing figure {name}]</p>'
    im = Image.open(p).convert("RGB")
    if im.width > 1500:
        im = im.resize((1500, round(im.height * 1500 / im.width)), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=80, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<figure><img loading="lazy" alt="{name}" src="data:image/jpeg;base64,{b64}"><figcaption>{cap}</figcaption></figure>'

out = re.sub(r"\[\[fig:([^|\]]+)\|([^\]]*)\]\]", embed, src)
dst = HERE / "presentation" / "STUDY_GUIDE.html"
dst.write_text(out)
print(dst, f"{dst.stat().st_size / 1e6:.1f} MB", "missing:", missing)
