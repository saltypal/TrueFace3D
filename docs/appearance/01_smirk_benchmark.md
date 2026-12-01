# Appearance benchmark on SMIRK's mesh (colour + wrinkles), 30 Nov – 1 Dec 2026

Measured results only. Notebook: `prepared_for_demo/07_appearance_benchmark.ipynb` (builder
`make_07_appearance_benchmark.py`; executed copy stays local). Results under `/mnt/DataBunker/appearance_full`
(not in git).

## Setup

- **Photos:** every FaceScape-C test photo: 6 people (325, 339, 340, 344, 350, 352) x 4 expressions (neutral,
  smile, mouth stretch, brow raise) x 3 cameras (front, left 45°, right 45°) x 43 conditions = **3,096 photos**.
- **Mesh:** SMIRK's posed mesh (existing fits). Where SMIRK found no face, DECA's mesh (K11) stood in, flagged.
  2,778 photos used SMIRK, 187 DECA, 131 had no mesh at all (both failed: low light s2/s3, R1 s2/s3). The
  model-based sources are scored on the 2,965 photos with a mesh.
- **Colour scoring** (`src/appearance/score_vertex.py`, `smirk_bench.py`): the mesh is aligned to the scan; each scan
  face vertex gets a FLAME UV and a photo pixel through SMIRK's camera; the colour is compared with the FaceScape TU
  texture at that vertex. Main number: **ΔE2000 after one brightness gain**. Also: drift (ΔE to the same source
  on the clean photo) and skin-tone angle error ITA after the same gain.
- **Wrinkle scoring:** DECA / EMOCA v2 detail decoders give a displacement map in FLAME UV, read at ~90k dense
  points on the scan's face. Ground truth: the **raw FaceScape multi-view scan's** offset from the TU mesh along
  its normal (`scripts/build_scan_detail.py`, ICP, outward positive). Score: Pearson r in the wrinkle band (minus
  a 64-point local mean) against the person's own scan and against the other five people's scans.
  The FaceScape TU displacement maps were *not* used: at 340 / brow raise they did not correlate with the raw
  scan's offset (r ≈ 0 with either UV orientation), so their encoding is unknown.
- **Compute:** local CPU (laptop, 2–3 processes) + Kaggle CPU notebooks (A and B) for stage 1 side views and
  GFPGAN / CodeFormer; Real-ESRGAN on Kaggle A GPU (2xT4, 74 min, ~1.2 h of quota). A Kaggle stage-1 file was
  recomputed locally and matched (colours identical, max albedo difference 2e-4).

## Colour results (2,965 photos with every source; ΔE after gain, lower is better)

| Source | Clean | Damaged | Drift | Skin tone (ITA °) |
|---|---|---|---|---|
| photo on the true scan (reference, calibrated camera) | 4.59 | 7.21 | 6.47 | 7.3 |
| photo pasted through SMIRK | 7.41 | 8.93 | 7.06 | 7.6 |
| GFPGAN, then pasted | 7.50 | 8.62 | 6.30 | 6.6 |
| CodeFormer, then pasted | 7.81 | 8.86 | 6.56 | 6.4 |
| Real-ESRGAN, then pasted | 7.58 | 8.80 | 6.95 | 7.5 |
| DECA albedo | 8.93 | 9.13 | 2.66 | 6.2 |
| TRUST albedo | 8.77 | 9.05 | 3.64 | **4.1** |
| photo + noise-gated final | 7.39 | 8.18 | 6.57 | 6.9 |
| **photo + noise-gated final + de-haze (proposed)** | **7.37** | **7.93** | 6.48 | 5.6 |
| restorer only when noisy (auto, GFPGAN) | 7.41 | 8.37 | 6.58 | 6.9 |
| proposed, with DECA albedo filling hidden vertices | 8.59 | 9.03 | 6.44 | 5.9 |

All rows except the last are scored on the vertices the photo sees (7.8k of 11.7k face vertices on average);
the albedo rows and the last row cover ~11.2k.

**Per damage type (proposed vs pasted photo vs DECA albedo):** low light 8.4 / 16.9 / 9.7; sensor noise 7.3 /
11.5 / 9.1; haze 8.7 / 11.8 / 9.3; low resolution 6.9 / 6.9 / 9.0; shadow 10.7 / 10.6 / 9.0 (not fixed);
overexposure 9.0 / 9.2 / 9.0; clean 7.4 / 7.4 / 8.9.

**Per camera:** front 7.43, right 7.85, left 8.52 (proposed). **Per person:** 6.94–9.13; 340 and 344 are hardest
for every source.

### What the proposed colour does (no training; thresholds from person 325 only)

1. Paste the photo through SMIRK's mesh and camera.
2. Noise score from the photo itself (median |colour − 3-ring mesh average| / brightness): above 0.05 smooth over
   the mesh; between 0.05 and 0.15 blend toward DECA's albedo (scaled to the photo's brightness); above 0.15 albedo.
3. De-haze: if the photo's skin saturation is below 0.66 x DECA albedo's (haze; clean ≈ 0.8), scale its chroma back
   to 0.80 x.
4. Hidden vertices: DECA albedo.

### Findings

- **The pasted photo beats both learned albedos on clean photos** (7.4 vs 8.8–8.9) and on most damage; it fails under
  low light, sensor noise and haze. Those are pixel noise and a veil, not lighting.
- **Removing lighting does not help on this ground truth:** a spherical-harmonic de-lighting against DECA's albedo
  made every condition worse on person 325 (clean 5.4 → 8.1–9.9). The TU texture keeps the studio shading; it is the
  skin as photographed, not a light-free albedo.
- **Face restorers are not the fix:** GFPGAN / CodeFormer / Real-ESRGAN help on noise and low light but shift skin colour
  on clean and blurred photos; overall they gain 0.1–0.3 ΔE, the noise-gated final gains 1.0.
- **TRUST vs DECA albedo:** almost equal ΔE (9.05 vs 9.13); TRUST better for 339, 350, 352, worse for 325, 340, 344.
  But **TRUST has the best skin tone of every source** (ITA error 4.1° vs DECA 6.2°, photo 7.6°), which is what it was built for; it beats DECA for 4 of 6 people. (On raw colours, before the gain, ITA mostly measured exposure and
  showed ~50° for DECA on two people; the 344-only benchmark used that raw version.)
- **Re-lighting to the studio light (1 Dec, person 325, 516 photos):** fit the photo's grey SH shading and swap it for
  the studio shading (fitted from 325's TU texture vs DECA albedo): worse in every condition (6.94 → 7.64; shadow
  9.90 → 10.00). Ceiling check: the best possible smooth (SH order 2) lighting fix, fitted with the scan's own
  colours, gains only 0.2 overall (6.94 → 6.74; shadow 9.90 → 9.09, R3 7.49 → 6.28). Lighting is not where most
  of the error is; the mesh/camera placement is (clean photo: 4.59 on the true scan vs 7.37 through SMIRK).
- **Restorer first + TRUST fill (1 Dec, 2,965 photos, `scripts/appearance_trust_fill.py`):** restorer -> pasted
  photo -> noise gate + de-haze, with TRUST albedo instead of DECA as blend target and hidden-vertex fill; studio
  light kept. Restorers make the proposed colour *worse* once the noise gate is in (damaged, photo vertices:
  none 7.93, GFPGAN 8.36, ESRGAN 8.46, CodeFormer 8.62); they only add colour shift. TRUST fill vs DECA fill, whole
  face: ΔE equal (damaged 9.09 vs 9.03, clean 8.59 both) but skin tone better (ITA damaged 5.2° vs 6.0°, clean
  3.1° vs 4.6°). TRUST helps shadow slightly (R4 10.70 vs 10.96), hurts R3 (10.56 vs 9.60).
- **Still failing:** hard shadow (R4, 10.7) and the 131 photos with no mesh.
- **TRUST skin tone on the proposed colour (tested, not adopted):** shifting the proposed colour's median skin chroma
  to TRUST albedo's, keeping the photo's local detail. All views (2,965 photos): damaged ΔE 7.84 vs 7.93, clean
  7.38 vs 7.37, skin tone 6.1° vs 5.6° (worse). Front views alone looked better (7.23 vs 7.43), but per person and
  per camera it is mixed (340: 9.13 → 8.54; 339, 350 slightly worse; right camera worse)
  (`scores_colour_*_trusttone.csv`).

### Gates (set before the run; damaged photos, all people)

| Gate | Value | Pass |
|---|---|---|
| proposed ΔE < 7.5 (photo vertices) | 7.93 | no (front view alone: 7.43) |
| beats pasted photo | 7.93 vs 8.93 | yes |
| beats DECA albedo | 7.93 vs 9.13 | yes |
| clean ΔE ≤ 7.8 | 7.37 | yes |
| drift < 3 | 6.48 | no: every photo-based source drifts 6–7; only albedos stay below 3 |
| ITA error < 5° after gain | 5.55 | no (TRUST alone 4.1) |
| with albedo fill < 7.5 | 9.03 | no |

## Wrinkle results

- **Positive control:** the same person's raw-scan detail across two expressions correlates r = 0.24 in the wrinkle
  band (other people: 0.035); raw offset 0.39 vs 0.14. The measurement can see person-specific detail.
- **DECA and EMOCA detail on SMIRK's mesh:** wrinkle-band r with the person's own scan ≈ 0.002–0.003 over the face,
  the same as with other people's scans; on the brow-raise forehead EMOCA reaches 0.039 (others 0.003), DECA −0.007.
  Damage barely changes these (they are near zero already).
- Reading: at the ~2–3 mm scale, neither model's predicted detail matches the person's real wrinkles; they draw
  generic brow arcs and nasolabial folds (notebook figure). Caveat: SMIRK's mesh is ~1.1 mm from the scan, which
  alone blurs fine-band agreement; a test on the true mesh would separate the two causes.

## Not done / next

- Our own trained colour and wrinkle models (need Kaggle GPU training; ask first).
- Shadow removal; photos where no model finds a face.
- A better way to use TRUST's skin tone than a global chroma shift (tested above, no clear gain).
- Wrinkle test with the true mesh (no SMIRK misplacement) to see if any detail model carries real wrinkle signal.
