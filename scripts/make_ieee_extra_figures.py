"""Extra figures for the IEEE manuscript (subject 344 only): all damages at all strengths, the four test
expressions, the three camera views; plus the two architecture diagrams supplied as images.

    .venv-linux/bin/python scripts/make_ieee_extra_figures.py
"""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FSC = Path("/mnt/DataBunker/facescape_c_full/subjects/344")
DAM = [("C01", "Low resolution"), ("C02", "Defocus"), ("C03", "Motion blur"), ("C04", "Sensor noise"), ("C05", "Low light"),
       ("C06", "Overexposure"), ("C07", "JPEG"), ("C08", "Messaging chain"), ("C09", "Cheap webcam"), ("C10", "Beauty filter"),
       ("R1", "Restorer-aligned BFR"), ("R2", "Real-ESRGAN 2nd order"), ("R3", "Haze"), ("R4", "Shadow")]
plt.rcParams.update({"font.family": "serif", "font.size": 9})


def img(p):
    im = Image.open(p).convert("RGB"); w, h = im.size
    return im.crop((int(w * .12), int(h * .06), int(w * .88), int(h * .9)))


def damages():
    """Compact grid: clean + 14 damages x 3 strengths, three damages per row (5 rows x 9 images)."""
    base = FSC / "1_neutral/front"
    items = [("clean", None)] + DAM
    fig, axs = plt.subplots(5, 9, figsize=(7.2, 4.9))
    for ax in axs.ravel(): ax.axis("off")
    for k, (d, name) in enumerate(items):
        r, c0 = k // 3, 3 * (k % 3)
        if d == "clean":
            axs[r, c0 + 1].imshow(img(base / "clean.png")); axs[r, c0 + 1].set_title("clean", fontsize=6.5)
            continue
        for s in (1, 2, 3):
            ax = axs[r, c0 + s - 1]; ax.imshow(img(base / f"degraded/{d}_s{s}.png"))
            ax.set_title(f"{d} {name}" if s == 2 else "", fontsize=6.2)
    plt.subplots_adjust(left=.005, right=.995, top=.965, bottom=.005, wspace=.04, hspace=.22)
    fig.savefig(FIG / "fig_damages_all_344.png", dpi=220); plt.close(fig)


def corrector_diagram():
    """Low-level design of the image-free corrector, matching the method in Section IV-E."""
    import matplotlib.patches as mp
    fig, ax = plt.subplots(figsize=(7.2, 2.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
    def box(x, y, w, h, n, title, body, fc="#ffffff"):
        ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec="black", lw=1.1))
        ax.add_patch(mp.Rectangle((x, y + h - 5.2), w, 5.2, fc="#e6e6e6", ec="black", lw=1.1))
        ax.text(x + 2.2, y + h - 2.6, n, ha="center", va="center", fontsize=7, fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="black", lw=.8))
        ax.text(x + w / 2 + 1.5, y + h - 2.6, title, ha="center", va="center", fontsize=7.2, fontweight="bold")
        ax.text(x + w / 2, y + (h - 5.2) / 2, body, ha="center", va="center", fontsize=6.3, linespacing=1.25)
    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="black"))
    box(1, 23, 17, 15, "1", "Damaged photo", "one face image\n(any damage, unknown)")
    box(1, 2, 17, 15, "2", "SMIRK (frozen)", "unchanged face\nreconstruction model")
    box(22, 23, 20, 15, "3", "Quality statistics", "sharpness, brightness,\ncontrast, noise,\nclipped white / black (6)")
    box(22, 2, 20, 15, "4", "FLAME code", "shape 300 + expression 50\n+ jaw 3 = 353 numbers")
    box(46, 9, 21, 22, "5", "Residual MLP", "input 353 + 6\n256, SiLU, 256, SiLU\noutput: change to the code\n(last layer starts at zero)\ncorrected = code + change")
    box(71, 9, 13, 22, "6", "Loss", "mesh distance to\nSMIRK on the clean\nphoto (mm), face 1,\nrest of head 0.1,\nclean pairs x4")
    box(87.5, 9, 12, 22, "7", "Mesh out", "add only the\ncorrector's change\nto SMIRK's mesh,\nthen score\nagainst the scan")
    arrow(18.5, 30.5, 21.5, 30.5); arrow(9.5, 22.5, 9.5, 17.5); arrow(18.5, 9.5, 21.5, 9.5)
    arrow(42.5, 30.5, 45.5, 24); arrow(42.5, 9.5, 45.5, 16); arrow(67.5, 20, 70.5, 20); arrow(84.5, 20, 87, 20)
    ax.text(77.5, 6.5, "training only", ha="center", fontsize=6, style="italic")
    plt.subplots_adjust(0, 0, 1, 1); fig.savefig(FIG / "fig_corrector_arch_v3.png", dpi=220); plt.close(fig)


def expressions():
    E = [("1_neutral", "neutral"), ("2_smile", "smile"), ("3_mouth_stretch", "mouth stretch"), ("19_brow_raiser", "brow raiser")]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3))
    for ax, (f, n) in zip(axs, E):
        ax.imshow(img(FSC / f / "front/clean.png")); ax.set_title(n); ax.axis("off")
    plt.tight_layout(pad=.3); fig.savefig(FIG / "fig_expressions_344.png", dpi=200); plt.close(fig)


def views():
    V = [("left45", "−45° yaw"), ("front", "frontal (0°)"), ("right45", "+45° yaw")]
    fig, axs = plt.subplots(1, 3, figsize=(5.4, 2.3))
    for ax, (v, n) in zip(axs, V):
        ax.imshow(img(FSC / "1_neutral" / v / "clean.png")); ax.set_title(n); ax.axis("off")
    plt.tight_layout(pad=.3); fig.savefig(FIG / "fig_views_344.png", dpi=200); plt.close(fig)


def diagrams(src_dir):
    for src, dst in (("1.webp", "fig_architecture_v2.png"), ("2.webp", "fig_corrector_arch_v2.png")):
        Image.open(Path(src_dir) / src).convert("RGB").save(FIG / dst)


if __name__ == "__main__":
    damages(); expressions(); views(); corrector_diagram()
    if len(sys.argv) > 1:
        diagrams(sys.argv[1])
    print("ok")
