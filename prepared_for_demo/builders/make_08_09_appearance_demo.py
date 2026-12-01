"""Generate the two simple appearance demo notebooks:
  08_appearance_colour.ipynb    how the skin colour is made and how good it is
  09_appearance_wrinkles.ipynb  whether DECA / EMOCA draw the person's own wrinkles

They only read the pre-rendered files in viewer/appearance/ (build_appearance_demo.py), so they run in seconds.
Pictures show subjects 340 and 344 only.

    .venv-linux/bin/python prepared_for_demo/builders/make_08_09_appearance_demo.py
    .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace prepared_for_demo/appearance/08_appearance_colour.ipynb
    .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace prepared_for_demo/appearance/09_appearance_wrinkles.ipynb
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402

SETUP = '''import json
from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt
from PIL import Image
here = next(p for p in (Path.cwd(), Path.cwd().parent, Path.cwd() / "prepared_for_demo") if (p / "viewer").is_dir())
A = here / "viewer" / "appearance"
D = json.loads((A / "data.json").read_text())
NAME = {c["id"].split("_")[0]: c["name"] for c in D["conditions"]}
plt.rcParams.update({"figure.facecolor": "white", "font.size": 10})'''


def colour():
    return [
        md("""# Appearance 1 · Skin colour

**Question:** given one photo (maybe damaged), how close can we get to the person's real skin colour on the 3D face?

**Answer key:** FaceScape's scan texture: the skin as photographed in their studio (studio lighting included).
**Score:** ΔE, the colour difference after one brightness match; below about 5 is hard to see, lower is better.
**Test set:** 3,096 photos: 6 people x 4 expressions x 3 cameras x 43 conditions (clean + 14 damages x 3 levels).
Pictures here show people 340 and 344 only."""),
        code(SETUP),
        md("""## How our colour is made (no training)

1. **Paste the photo** on SMIRK's 3D face: each point reads the photo pixel it lands on.
2. **Noise check:** grainy colours are smoothed over the face; very grainy ones blend toward TRUST's skin colour.
3. **Haze check:** washed-out colours get their saturation back.
4. **Hidden points** (the side of the face the photo can't see) take TRUST's skin colour.

The studio lighting is kept on purpose: the answer key contains it, and removing it made every score worse."""),
        md("## What it looks like"),
        code('''def strip(s, e, cond):
    key = f"{s}_{e:02d}"; P = D["photos"][f"{key}_{cond}"]
    items = [(A / "photo" / f"{key}_{cond}.jpg", "input photo"), (A / key / "gt.png", "real skin colour")]
    for k in ("photo", "ours", "trust"):
        r = P.get(k)
        items.append((A / key / f"{cond}_{k}.png", D["sources"][k] + (f"\\nΔE {r['de']:.1f}" if r else "\\nno mesh")))
    fig, ax = plt.subplots(1, 5, figsize=(14, 3.2))
    for a, (p, t) in zip(ax, items):
        if p.is_file(): a.imshow(Image.open(p))
        a.set_title(t, fontsize=9); a.axis("off")
    label = "clean" if cond == "clean" else f"{NAME[cond.split('_')[0]]}, level {cond[-1]}"
    fig.suptitle(f"{s} · {D['expressions'][str(e)]} · {label}", y=1.02); plt.show()

for cond in ["clean", "C05_s3", "R3_s3", "C04_s3", "R4_s3"]:
    strip(344, 2, cond)'''),
        md("""Grey = no colour available. Low light, haze and noise are fixed well; **hard shadow is not**: the dark
half of the face stays dark (TRUST, which ignores the photo's lighting, is closer there)."""),
        md("## All test photos"),
        code('''t = pd.DataFrame(D["summary"]["table"]).set_index("name")[["clean", "damaged", "tone"]]
t.columns = ["clean ΔE", "damaged ΔE", "skin tone error (°)"]
t'''),
        md("""- Our colour beats the pasted photo (8.9) and both learned skin-colour models (DECA 9.1, TRUST 9.1) on damaged photos.
- Face restorers (GFPGAN, CodeFormer, Real-ESRGAN) gain a little alone and **lose** once the noise check is in.
- TRUST gives the best overall skin tone; filling hidden points with it improves skin tone over the whole face."""),
        code('''p = pd.DataFrame(D["summary"]["per_damage"]).set_index("damage")
p.index = [NAME.get(i, i) for i in p.index]
p.columns = ["pasted photo", "our colour", "TRUST albedo"]
ax = p.plot.barh(figsize=(8, 6), width=0.8, color=["#bbb", "#3b6fd8", "#e0a040"])
ax.invert_yaxis(); ax.set_xlabel("ΔE (lower is better)"); ax.set_title("Colour error per damage type")
plt.tight_layout(); plt.show()'''),
        md("""## What we tried that did not help

| Idea | Result |
|---|---|
| Remove the lighting (de-lighting) | worse everywhere: the answer key keeps studio light |
| Re-light to the studio light | worse (6.9 → 7.6 on the tuning person); even a perfect smooth light fix gains only 0.2 |
| Face restorer before pasting | worse once the noise check is in (7.9 → 8.4–8.6) |
| Corrected (more accurate) SMIRK mesh | 0.04 mm closer, colour only 0.06 better (624 photos) |

## Where the remaining error is

Even on clean photos, pasting through SMIRK (7.4) is far from pasting on the true scan with the true camera (4.6).
That gap comes from where SMIRK places the face in the photo, not from damage. Fixing it is the next step."""),
    ]


def wrinkles():
    return [
        md("""# Appearance 2 · Wrinkles

**Question:** do DECA and EMOCA draw **this person's** wrinkles (2–3 mm skin detail), or generic ones?

**Answer key:** FaceScape's raw high-detail scan: how far the real skin sits above or below the smooth face
surface. **Score:** correlation between predicted and real detail (1 = same pattern, 0 = unrelated)."""),
        code(SETUP),
        md("""## Can the measure see real wrinkles at all?

Check with two real scans of the same person in different expressions (they share the person's skin)."""),
        code('''S = D["summary"]["wrinkles"]
pd.DataFrame({"same person": [S["scan_same_person"]], "different people": [S["scan_other_people"]]},
             index=["scan vs scan"]).round(3)'''),
        md("Yes: the same person's scans agree (0.24), different people's barely (0.03)."),
        md("## What the models draw (clean photo)"),
        code('''for key, title in [("344_19", "344 · brow raise"), ("340_19", "340 · brow raise"), ("344_02", "344 · smile")]:
    fig = plt.figure(figsize=(12, 4)); plt.imshow(Image.open(A / "wrinkles" / f"{key}.png")); plt.axis("off")
    w = D["wrinkle_photo"].get(key, {})
    plt.title(f"{title}   (score: DECA {w.get('deca', float('nan')):.3f}, EMOCA {w.get('emoca', float('nan')):.3f})"); plt.show()'''),
        md("Bright = skin above the smooth surface, dark = below."),
        md("## All test photos"),
        code('''pd.DataFrame({"with own scan": [S["deca_own"], S["emoca_own"]],
              "with other people's scans": [S["deca_other"], S["emoca_other"]]}, index=["DECA", "EMOCA"]).round(3)'''),
        md("""## Reading

- Both models score about 0 with the person's own scan, the same as with strangers' scans: they draw plausible
  generic folds (brow lines, smile folds), not the person's real wrinkles.
- Caveat: SMIRK's face sits about 1 mm off the real face, which alone can blur a 2–3 mm match.
- Next test (not run yet): put the models' wrinkle maps on the true scan surface. If the score stays near 0, we
  need our own wrinkle model."""),
    ]


if __name__ == "__main__":
    save(HERE / "appearance" / "08_appearance_colour.ipynb", colour())
    save(HERE / "appearance" / "09_appearance_wrinkles.ipynb", wrinkles())
    print("wrote 08 and 09")
