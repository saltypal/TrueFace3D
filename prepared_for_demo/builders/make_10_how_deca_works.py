"""Generate prepared_for_demo/appearance/10_how_deca_works.ipynb: 2D photo -> 3D face -> UV map -> albedo / lighting / texture,
explained from zero with DECA's real output for one photo of subject 344 (publishable).

    .venv-linux/bin/python prepared_for_demo/builders/make_10_how_deca_works.py
    .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace prepared_for_demo/appearance/10_how_deca_works.ipynb

Executed copies show licensed data, so they stay local (git-ignored).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402

SETUP = r'''import os, sys, pickle, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd().parent))
import demo_tools as d
if not (d.REPO / "third_party" / "DECA" / "data").is_dir():
    os.environ.setdefault("TRUEFACE3D_THIRD_PARTY", "/mnt/DataBunker/TrueFace3D/third_party")
import numpy as np, matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from PIL import Image
from src.appearance import score_vertex as sv, tu_texture as tt
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 10, "figure.facecolor": "white"})

DECA_DATA = sv.DECA_DATA
FIT = Path("/mnt/DataBunker/kaggle_outputs/tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica/fits/deca/clean/344_03_front")
crop = np.asarray(Image.open(FIT / "native" / "crop.png").convert("RGB"))
codes = dict(np.load(FIT / "native" / "native_fit.npz", allow_pickle=False))
flame = pickle.load(open(DECA_DATA / "generic_model.pkl", "rb"), encoding="latin1")
TEMPLATE = np.asarray(flame["v_template"]); SHAPEDIRS = np.asarray(flame["shapedirs"]); F = np.asarray(flame["f"])

def read_obj(p):
    return np.array([[float(x) for x in l.split()[1:4]] for l in open(p) if l.startswith("v ")])

def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)

def render(ax, v, f, face_rgb=None, yaw=0, title="", shade=True, edges=False):
    """Tiny painter's-algorithm renderer: front view (or turned by `yaw` degrees), faces sorted far -> near."""
    a = np.radians(yaw); R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    w = v @ R.T; n = normals(w, f)
    keep = n[:, 2] > 0                                   # only faces turned towards us
    col = np.full((len(f), 3), 0.8) if face_rgb is None else np.asarray(face_rgb, float)
    if shade: col = col * (0.35 + 0.65 * np.clip(n[:, 2:3], 0, 1))
    order = np.argsort(w[f, 2].mean(1)); order = order[keep[order]]
    ax.add_collection(PolyCollection(w[f[order]][:, :, :2], facecolors=np.clip(col[order], 0, 1),
                                     edgecolors="k" if edges else "face", linewidths=0.15 if edges else 0.2))
    ax.set_xlim(w[:, 0].min(), w[:, 0].max()); ax.set_ylim(w[:, 1].min(), w[:, 1].max())
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title)

# FLAME's UV layout: every triangle has 3 vertex numbers (F) and 3 UV-point numbers (FT)
_, VT, FT = sv.flame_uv()
VERT_UV = np.zeros((len(TEMPLATE), 2)); VERT_UV[F.ravel()] = VT[FT.ravel()]   # one UV per vertex (seams: pick one)

def draw_uv(ax, face_rgb, title="", valid=None):
    """Draw the flat UV map, every triangle filled with one colour."""
    keep = np.ones(len(F), bool) if valid is None else valid
    ax.add_collection(PolyCollection(VT[FT[keep]], facecolors=np.clip(face_rgb[keep], 0, 1), edgecolors="face", linewidths=0.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_title(title)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.set_xlabel("u"); ax.set_ylabel("v")

def face_mean(per_vertex):
    return per_vertex[F].mean(1)
print("FLAME template:", TEMPLATE.shape[0], "vertices,", F.shape[0], "triangles")'''


def cells():
    return [
        md("""# 10 · How a photo becomes a coloured 3D face (DECA), from zero

No prior knowledge assumed. We follow **one real photo** (person 344, mouth stretch, front camera) through
DECA, one idea at a time, with a picture for each idea.

| Part | Idea |
|---|---|
| 1 | a photo is a grid of numbers; it has no depth |
| 2 | a 3D face is a list of **points** (vertices) joined into **triangles** |
| 3 | **the trick:** the points are never invented, a fixed template is *moved* by a few numbers |
| 4 | how DECA's network gets those numbers from the photo |
| 5 | putting the face back on the photo (camera) and **landmarks** |
| 6 | the **UV map**: the face skin cut open and laid flat |
| 7 | colour: **albedo** (skin without light), **lighting**, and **texture** (photo pasted) |
| 8 | de-lighting, and why it hurt on our answer key |
| 9 | the answer key: FaceScape's **TU** scan and texture |
| 10 | glossary |"""),
        code(SETUP),

        md("""## 1 · A photo is a grid of numbers

A photo is a table of pixels; each pixel is 3 numbers (red, green, blue, 0–255). That's all a camera records:
**no depth, no 3D**. Getting 3D out of it is a guess, and the guess comes from what a network learned from
many faces. DECA first cuts a 224 x 224 square around the face (the *crop*)."""),
        code('''fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
ax[0].imshow(crop); ax[0].set_title("DECA's input: 224 x 224 crop"); ax[0].axis("off")
ax[0].add_patch(plt.Rectangle((100, 120), 8, 8, fill=False, ec="yellow", lw=1.5))
z = crop[120:128, 100:108]
ax[1].imshow(z, interpolation="nearest"); ax[1].set_title("zoom: 8 x 8 pixels of the cheek")
for i in range(8):
    for j in range(8):
        ax[1].text(j, i, str(z[i, j, 0]), ha="center", va="center", fontsize=6, color="w")
ax[1].axis("off"); plt.show()
print("numbers in this photo:", crop.size, "(224 x 224 x 3); the red value of each pixel is printed on the right")'''),

        md("""## 2 · A 3D face = points + triangles

* A **vertex** is one point in 3D: three numbers (x across, y up, z towards the camera).
* A **triangle** joins three vertices. Thousands of triangles make a continuous **surface**, like a net
  stretched over the face. Together: a **mesh**.

FLAME (the face model inside DECA, SMIRK, EMOCA, MICA, TRUST) has **5,023 vertices and 9,976 triangles**. Below:
the template (the "average" head), and a zoom on the nose with the triangles drawn."""),
        code('''fig, ax = plt.subplots(1, 3, figsize=(14, 4.8))
ax[0].scatter(TEMPLATE[:, 0], TEMPLATE[:, 1], s=0.3, c="k"); ax[0].set_aspect("equal"); ax[0].axis("off")
ax[0].set_title("just the 5,023 points")
render(ax[1], TEMPLATE, F, title="points joined into 9,976 triangles, shaded")
nose = (np.abs(TEMPLATE[:, 0]) < 0.02) & (TEMPLATE[:, 1] > -0.02) & (TEMPLATE[:, 1] < 0.02)
fz = nose[F].all(1)
render(ax[2], TEMPLATE, F[fz], edges=True, title="zoom on the nose: the triangles")
plt.show()'''),

        md("""## 3 · The trick: the points are never invented, they are *moved*

This is the key idea. Nobody (no network) decides "put a point here" for each photo. The FLAME authors built
**one template** once, from thousands of 3D scans, with a fixed list of 5,023 points in a fixed order:

* point #3526 is always near the **nose tip**, for every person, every photo, every model run;
* the triangle list never changes.

What changes is **where** the points sit. FLAME learned from the scans a small set of **directions of change**
("make the face wider", "longer nose", "open the jaw"...). A face is

`points = template + shape_1 x direction_1 + ... + shape_100 x direction_100 + expression_1 x ... (50 more)`

So a whole 3D face is described by about **150 numbers**. The network's only job is to guess those numbers.
That is also why every FLAME face can be compared point by point: same count, same order, same meaning."""),
        code('''NOSE = 3526
fig, ax = plt.subplots(1, 4, figsize=(15, 4.4))
for a, (k, val, name) in zip(ax, [(0, 0, "template (all numbers 0)"), (0, 3, "shape_1 = +3"), (0, -3, "shape_1 = -3"),
                                    (1, 3, "shape_2 = +3")]):
    beta = np.zeros(SHAPEDIRS.shape[2]); beta[k] = val
    v = TEMPLATE + SHAPEDIRS @ beta
    render(a, v, F, title=name); a.plot(v[NOSE, 0], v[NOSE, 1], "r*", ms=10)
plt.suptitle("same 5,023 points, moved by one number; the red star is point #3526 in every picture", y=1.02); plt.show()'''),
        md("""Now DECA's real numbers for our photo: 100 shape numbers (who the person is) + 50 expression numbers (what the
face is doing). We rebuild the face ourselves from them, and check it against the mesh DECA saved."""),
        code('''shape, exp = codes["shape"], codes["exp"]
v_shape = TEMPLATE + SHAPEDIRS[:, :, :100] @ shape            # identity only
v_expr = v_shape + SHAPEDIRS[:, :, 300:350] @ exp              # + expression (FLAME stores them after 300 shape slots)
saved = read_obj(FIT / "neutral.obj")
print("our rebuild vs DECA's saved neutral face: max difference", np.abs(v_shape - saved).max(), "(units: metres)")
posed = read_obj(FIT / "native" / "posed.obj")
fig, ax = plt.subplots(1, 4, figsize=(15, 4.4))
render(ax[0], TEMPLATE, F, title="template")
render(ax[1], v_shape, F, title="+ 100 shape numbers\\n(this person, neutral)")
render(ax[2], v_expr, F, title="+ 50 expression numbers")
render(ax[3], posed, F, title="+ jaw and head rotation (6 pose numbers)\\n= DECA's posed mesh")
plt.show()
print("vertices in each:", len(TEMPLATE), len(v_shape), len(posed), "- always the same 5,023")'''),

        md("""## 4 · How DECA gets the numbers

DECA's **encoder** is a ResNet-50 (a standard image network). Photo crop in, a list of numbers out:

| numbers | count | meaning |
|---|---|---|
| shape | 100 | who the person is (face shape) |
| expression | 50 | smile, open mouth, raised brows |
| pose | 6 | head rotation (3) + jaw opening (3) |
| camera | 3 | zoom + shift: where the face sits in the crop |
| albedo (`tex`) | 50 | skin colour (part 7) |
| light | 27 | lighting (part 7) |

How did it learn this with no 3D answers? **By drawing.** During training DECA builds the face from its
numbers, paints it, renders it back into a 2D picture, and compares with the photo (pixels and landmarks). The
numbers that make the drawing match the photo win. (A second network, the *detail* encoder, makes the wrinkle
map; we look at that in notebook 09.)"""),
        code('''fig, ax = plt.subplots(1, 6, figsize=(16, 2.6))
for a, k in zip(ax, ["shape", "exp", "pose", "cam", "tex", "light"]):
    a.bar(range(codes[k].size), codes[k].ravel(), color="tab:blue"); a.set_title(f"{k} ({codes[k].size})")
plt.suptitle("all 236 numbers DECA produced for this photo", y=1.08); plt.show()'''),

        md("""## 5 · Back onto the photo: camera, depth, landmarks

**Camera.** DECA uses a simple camera: drop z, multiply by a zoom `s`, add a shift. Each 3D point then lands on a
pixel of the crop. If the points land on the right parts of the face, the 3D guess is plausible.

**Depth.** Note the direction: depth is *not* measured per pixel. Each vertex already has its z (from the 150
numbers); the camera just drops it. Depth is used only to know which points are hidden behind others.

**Landmarks.** A landmark is a named spot (eye corner, nose tip, mouth corner). In FLAME a landmark is **fixed
on the mesh**: "triangle #t, at weights (a, b, c) between its three corners". So landmarks are not separate
outputs; they move with the mesh. 5,023 vertices, only 68 landmarks; every landmark is on the surface, almost
no vertex is a landmark. Landmarks are used to line things up; vertices are used to measure."""),
        code('''px, depth, facing = sv.deca_crop_projection(posed, F, codes["cam"])
vis = sv.ortho_visible(px, depth, facing, F, 224)
emb = np.load(DECA_DATA / "landmark_embedding.npy", allow_pickle=True, encoding="latin1").item()
lf = np.asarray(emb["full_lmk_faces_idx"]).ravel(); lb = np.asarray(emb["full_lmk_bary_coords"])[0]
lmk3d = np.einsum("nk,nkd->nd", lb, posed[F[lf]])
s_, tx_, ty_ = codes["cam"]; lmk_px = np.c_[(s_ * (lmk3d[:, 0] + tx_) + 1) * 112, (-s_ * (lmk3d[:, 1] + ty_) + 1) * 112]
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].imshow(crop); ax[0].scatter(px[vis, 0], px[vis, 1], s=0.4, c="cyan"); ax[0].axis("off")
ax[0].set_title("visible vertices dropped onto the photo")
ax[1].imshow(crop); sc_ = ax[1].scatter(px[:, 0], px[:, 1], s=0.5, c=depth, cmap="viridis"); ax[1].axis("off")
ax[1].set_xlim(0, 223); ax[1].set_ylim(223, 0); plt.colorbar(sc_, ax=ax[1], fraction=0.04).set_label("z: bigger = nearer the camera"); ax[1].set_title("every vertex coloured by its own depth")
ax[2].imshow(crop); ax[2].scatter(lmk_px[:, 0], lmk_px[:, 1], s=14, c="red"); ax[2].axis("off")
ax[2].set_title("68 landmarks = fixed spots on the mesh")
plt.show()
print("first landmark: triangle", lf[0], "weights", lb[0].round(3))'''),

        md("""## 6 · The UV map: the skin, cut open and laid flat

To paint a 3D face we need a place to store colour. A picture is easy to store; a curved surface is not. So the
designers did, once, by hand in 3D software, what you do with an orange peel: **cut it along a few seams and
press it flat**. Every vertex gets a second address: a 2D position **(u, v)** between 0 and 1 in that flat sheet.

* "U" and "V" are just names for the two flat axes (x, y were taken by 3D).
* It is **part of the template**, made once and stored in a file (`head_template.obj`), like the triangle list.
  Nothing is computed per photo.
* Colour then lives in an ordinary image (the **UV texture map**). To colour a 3D point, look up its (u, v).

Below: each triangle drawn at its 3D place and at its flat place, coloured by where it is on the head, so you can
match them. It looks "alien" because flattening a curved surface has to stretch it."""),
        code('''part = (TEMPLATE - TEMPLATE.min(0)) / np.ptp(TEMPLATE, 0)        # colour = 3D position (x->red, y->green, z->blue)
fc = face_mean(part)
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
render(ax[0], TEMPLATE, F, fc, title="3D, coloured by position", shade=False)
render(ax[1], TEMPLATE, F, fc, yaw=60, title="same, turned", shade=False)
draw_uv(ax[2], fc, "the same triangles laid flat (FLAME UV)")
plt.show()'''),
        md("""**Stretch.** Paint a chessboard on the flat sheet and wrap it back: squares stay square where the sheet was
flattened well, and get squashed where it was stretched. The right plot shows how much skin (mm²) each bit of
the flat sheet holds: the face gets lots of sheet (fine detail), the back of the head little."""),
        code('''uvc = VT[FT].mean(1)
board = (((uvc[:, 0] * 24).astype(int) + (uvc[:, 1] * 24).astype(int)) % 2)[:, None] * np.array([[0.9, 0.3, 0.2]]) + 0.1
def area(p): return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=-1)
a3 = area(TEMPLATE[F] * 1000); e1 = VT[FT][:, 1] - VT[FT][:, 0]; e2 = VT[FT][:, 2] - VT[FT][:, 0]; a2 = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
dens = np.log10(a3 / (a2 + 1e-12)); dn = (dens - np.percentile(dens, 2)) / np.ptp(np.percentile(dens, [2, 98]))
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
draw_uv(ax[0], board, "chessboard painted on the flat sheet")
render(ax[1], TEMPLATE, F, board, title="wrapped back onto 3D")
draw_uv(ax[2], plt.cm.magma(np.clip(dn, 0, 1))[:, :3], "skin area per bit of sheet (bright = more mm²)")
plt.show()'''),

        md("""## 7 · Colour: albedo, lighting, texture

What a camera sees on a patch of skin is roughly

**pixel colour = skin colour (albedo) x light falling on it** (plus shine and noise).

**Albedo** = the skin's own colour, as if lit evenly from everywhere: no shadows, no bright side. DECA doesn't
clean the photo to get it. It uses a **statistical skin-colour model** (from the Basel Face Model, put into
FLAME's UV layout): an *average skin UV map* plus 50 *colour patterns* (lighter/darker, redder, around the eyes...).
The 50 `tex` numbers say how much of each pattern to add. Exactly like shape, just for colour:

`albedo map = average map + tex_1 x pattern_1 + ... + tex_50 x pattern_50`

Because it can only mix those 50 patterns, the albedo is always plausible, smooth skin, and noise or a shadow in
the photo barely moves it. It is also never exactly *this* person's skin (no moles, no exact tone)."""),
        code('''mean_map = sv.deca_albedo_map(np.zeros(50)); alb_map = sv.deca_albedo_map(codes["tex"])
one = np.zeros(50); one[0] = 3; p1 = sv.deca_albedo_map(one)
alb_v = sv.sample_uv(alb_map, VERT_UV)
fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
ax[0].imshow(mean_map); ax[0].set_title("average skin (all 50 numbers 0)")
ax[1].imshow(p1); ax[1].set_title("pattern 1 pushed (+3)")
ax[2].imshow(alb_map); ax[2].set_title("DECA's albedo for this photo")
render(ax[3], posed, F, face_mean(alb_v), title="albedo painted on the 3D face")
for a in ax[:3]: a.axis("off")
plt.show()'''),
        md("""**Lighting.** DECA describes light with 27 numbers: 9 *spherical harmonics* x 3 colours. Think of 9 smooth
"brightness recipes" over directions (constant, left-right, up-down, front-back, and 5 softer mixes). For each
point, the surface direction (its *normal*) decides how much light it gets. Result: a smooth **shading** map.
DECA's guess of the photo = albedo x shading. Hard shadows can't be made from 9 smooth recipes."""),
        code('''def sh_shading(n, light):
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    c = np.array([1/np.sqrt(4*np.pi), 2*np.pi/3*np.sqrt(3/(4*np.pi)), 2*np.pi/3*np.sqrt(3/(4*np.pi)),
                  2*np.pi/3*np.sqrt(3/(4*np.pi)), np.pi/4*3*np.sqrt(5/(12*np.pi)), np.pi/4*3*np.sqrt(5/(12*np.pi)),
                  np.pi/4*3*np.sqrt(5/(12*np.pi)), np.pi/4*1.5*np.sqrt(5/(12*np.pi)), np.pi/4*0.5*np.sqrt(5/(4*np.pi))])
    B = np.stack([np.ones_like(x), x, y, z, x*y, x*z, y*z, x*x - y*y, 3*z*z - 1], 1) * c
    return B @ light.reshape(9, 3)
vn = sv._vertex_normals(posed, F) * np.array([1, -1, -1])        # DECA renders in image space (y, z flipped)
shading = sh_shading(vn, codes["light"])
fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
render(ax[0], posed, F, face_mean(alb_v), title="albedo", shade=False)
render(ax[1], posed, F, face_mean(shading / shading.max()), title="shading from the 27 light numbers", shade=False)
render(ax[2], posed, F, face_mean(alb_v * shading), title="albedo x shading = DECA's drawing", shade=False)
ax[3].imshow(crop); ax[3].axis("off"); ax[3].set_title("the real photo")
plt.show()'''),
        md("""**Texture (pasted photo).** The other way to colour the face: for every visible vertex, read the photo pixel
it lands on (part 5) and store it. Lighting, shadow and noise come along, because they are in the pixels. Hidden
points get nothing (grey). Put into the flat UV sheet, that is the photo **unwrapped**. This is what our colour
method starts from (notebook 08)."""),
        code('''tex_v = tt.sample_bilinear(crop, px) / 255.0                 # each vertex reads the pixel it lands on
seen = vis[F].all(1)
grey = np.full((len(F), 3), 0.45)
ftex = np.where(seen[:, None], face_mean(tex_v), grey)
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
render(ax[0], posed, F, ftex, title="photo pasted on the 3D face (grey = unseen)", shade=False)
render(ax[1], posed, F, ftex, yaw=50, title="turned: the far side was never seen", shade=False)
draw_uv(ax[2], ftex, "the same texture in the flat UV sheet")
plt.show()'''),

        md("""## 8 · De-lighting, and why it hurt on our answer key

**De-lighting** = texture ÷ shading: divide out the light the model thinks was there, hoping to get the albedo.
**Re-lighting** = then multiply by a *different* light (e.g. the studio's).

We did exactly this (notebook 07, part 3) and every score got worse. Two reasons:
1. The light estimate is smooth and imperfect, so dividing adds errors (and can't remove hard shadows).
2. Our answer key (part 9) is not an albedo: it is skin photographed **under studio lights**, shading included.
   Removing light moves us away from it. So we keep the photo's light and only fix noise and haze.

**TRUST** is a DECA-like model built for fair skin tone. Problem it fixes: a dark photo could be dark skin or dim
light, and DECA can't tell. TRUST also looks at the *whole scene* (background, other surfaces) to estimate the
light's colour and brightness, then decides the skin colour. Its albedo map is in the same FLAME UV layout, so it
plugs in where DECA's does. On our test it gets skin **tone** best (ITA 4.1° vs DECA 6.2°)."""),
        code('''delit = np.clip(tex_v / np.clip(shading, 0.05, None), 0, 1)
fig, ax = plt.subplots(1, 3, figsize=(14, 4.6))
render(ax[0], posed, F, ftex, title="texture (photo pasted)", shade=False)
render(ax[1], posed, F, np.where(seen[:, None], face_mean(delit), grey), title="de-lit: texture ÷ DECA's shading", shade=False)
render(ax[2], posed, F, face_mean(alb_v), title="DECA albedo, for comparison", shade=False)
plt.show()'''),

        md("""## 9 · The answer key: FaceScape's TU scan and texture

FaceScape captured each person in a studio with ~60 calibrated cameras at once, and built:

* a precise 3D scan, re-meshed into one fixed layout for everyone: the **TU** mesh (FaceScape's name: *topologically
  uniform*, i.e. same points in the same order for every person, exactly the FLAME idea from part 3, but with
  26,317 points). About 11,700 are in the face region we score;
* a **4K TU texture**: the skin from all cameras merged into that mesh's own flat UV sheet (a different cut from FLAME's).

Each scan vertex reads its true colour from the TU texture at its (u, v). Notebook 06 then finds, for each scan
vertex, the matching point on the model's surface (after lining the meshes up with 7 landmarks + ICP, notebook 05)
and compares colours there."""),
        code('''root = str(d.dataset().root); case = d.case(344, 3, "front")
tex_tu = tt._texture(str(tt.texture_path(case.subject, case.expression_name, case.expression)))
gtv = case.gt_vertices_tu(); faces_gt = d.topology()["faces"]; gcol = tt.gt_vertex_colors(case, root)
fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
ax[0].imshow(tex_tu[::4, ::4]); ax[0].axis("off"); ax[0].set_title("FaceScape TU texture (4K, shown small)")
render(ax[1], gtv, faces_gt, gcol[faces_gt].mean(1), title=f"TU scan ({len(gtv):,} points) painted from it", shade=False)
plt.show()'''),

        md("""## 10 · Glossary

| Word | Meaning |
|---|---|
| vertex | one 3D point of the mesh |
| triangle | 3 vertices joined; triangles make the surface |
| mesh | vertices + triangles |
| template / topology | the fixed list of points and triangles, made once per model (FLAME 5,023; TU 26,317) |
| shape / expression numbers | how far to move the template along learned directions (100 + 50 in DECA) |
| landmark | a named spot fixed on the mesh (triangle + weights); used for lining up |
| camera | turns 3D points into photo pixels (DECA: zoom + shift) |
| UV map | the mesh's skin cut and laid flat; every vertex has a (u, v) address; made once by hand |
| texture | colour in the UV sheet; "photo texture" = photo pixels pasted, light included |
| albedo | skin colour without light; DECA/TRUST: average skin + 50 colour patterns |
| shading / SH light | smooth light from 9 recipes x 3 colours (27 numbers) |
| de-lighting | texture ÷ shading |
| TU | FaceScape's fixed-layout scan mesh and its 4K texture (our answer key, studio light included) |
| ΔE2000 | how different two colours look (≈1 just visible, >10 a different colour) |

**Video help:** search YouTube for "UV unwrapping explained" (Blender tutorials show the orange-peel cut
live) and "3D Morphable Model explained" for part 3."""),
    ]


if __name__ == "__main__":
    save(HERE / "appearance" / "10_how_deca_works.ipynb", cells())
    print("wrote 10_how_deca_works.ipynb")
