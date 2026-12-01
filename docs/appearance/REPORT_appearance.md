# Appearance under real-world damage: benchmark, a training-free baseline, and where the error lies

*Report section, TrueFace3D, 1 Dec 2026. Figures: `prepared_for_demo/report_figures/appearance/` (rebuild with
`prepared_for_demo/make_report_figures_appearance.py`; git-ignored because they show FaceScape faces, people 340 /
344 only). Detailed numbers: `docs/appearance/01_smirk_benchmark.md`. Plain-language background:
`docs/appearance/00_how_appearance_works.md`. Notebooks: `prepared_for_demo/06–11`.*

## 1. Question

After geometry, a 3D face needs **colour**. Given a single photo, possibly damaged as real photos are (blur,
noise, low light, compression, messaging apps, webcams, beauty filters, haze, shadow), how close can the colour on
the 3D face get to the person's **real** skin, and which method survives the damage best?

## 2. Setup

**Data.** FaceScape-C test set: 6 people x 4 expressions (neutral, smile, mouth stretch, brow raise) x 3 cameras
(front, ±45°) x 43 conditions (clean + 14 damage types x 3 levels) = **3,096 real photos**.

**Mesh.** SMIRK's posed FLAME mesh (best geometry model in our geometry stage); DECA's mesh where SMIRK found no
face (187 photos); 131 photos had no mesh from either.

**Ground truth.** FaceScape's 4K studio texture (TU texture) on its 26,317-vertex scan; ~11,700 face vertices are
scored. It is the skin *as photographed under even studio light*, not a light-free albedo.

**Scoring (per vertex).** The predicted mesh is aligned to the scan (7 landmarks, then ICP, as in geometry
scoring). Each scan vertex finds its point on the predicted surface, hence a UV position (for albedo maps) and a
photo pixel (for pasted photos). The colour there is compared with the true colour:
* **ΔE2000** after one brightness gain (main number; ~1 just visible, 2–10 a clearly different shade, >10 a
  different colour);
* **ITA error**: skin-tone angle (light → dark), for fairness.

**Methods compared.**

| Method | What it is |
|---|---|
| Photo pasted | photo pixels projected onto SMIRK's mesh through SMIRK's camera |
| DECA albedo | DECA's statistical skin colour (50 coefficients) |
| TRUST albedo | TRUST (BalanceAlb), built for fair skin tone; reads the scene to separate skin from light |
| Restorer → paste | GFPGAN, CodeFormer or Real-ESRGAN on the photo first, then pasted |
| **Our fix** | pasted photo + noise check + de-haze; albedo fills hidden points. **No training.** |

**Our fix in four steps.** (1) Paste the photo. (2) Noise score from the photo itself (median |colour − 3-ring
mesh average| / brightness): grainy → smooth over the mesh; very grainy → blend toward the albedo. (3) De-haze: if
skin saturation is below 0.66 x the albedo's, restore chroma to 0.80 x. (4) Points the photo cannot see take the
albedo. Thresholds were set on one person (325).

## 3. Results

### 3.1 Main result (Figure 1, `fig1_main_comparison`)

| Method | Clean ΔE | Damaged ΔE | Skin-tone error |
|---|---|---|---|
| *Reference: photo on the true scan, true camera* | *4.59* | *7.21* | *7.3°* |
| Photo pasted | 7.41 | 8.93 | 7.6° |
| GFPGAN → paste | 7.50 | 8.62 | 6.6° |
| Real-ESRGAN → paste | 7.58 | 8.80 | 7.5° |
| CodeFormer → paste | 7.81 | 8.86 | 6.4° |
| DECA albedo | 8.93 | 9.13 | 6.2° |
| TRUST albedo | 8.77 | 9.05 | **4.1°** |
| **Our fix** | **7.37** | **7.93** | 5.6° |

**Our fix is the best method on damaged photos (7.93 vs 8.62–9.13) and leaves clean photos unchanged (7.37).**
TRUST gives the best skin *tone*.

### 3.2 Per damage type (Figure 2, `fig2_per_damage`)

Largest gains of our fix over the pasted photo: **low light 16.9 → 8.4**, **haze 11.8 → 8.7**, **sensor noise
11.5 → 7.3**. Damage that only blurs or compresses the photo barely changes colour; there our fix keeps the photo.
**Hard shadow is not fixed** (10.7; TRUST 8.9).

### 3.3 Visual example (Figure 3, `fig3_visual_344`)

Person 344, smile: clean, low light, sensor noise, haze, hard shadow. Pasted photos inherit grain, washed-out
colour and the shadow; albedos are smooth but generic; our fix removes grain and restores colour while keeping the
person's own skin, but keeps the shadow.

### 3.4 Restore first? (Figure 4, `fig4_restore_helps_hurts_344`; person 344, heaviest damage level)

Each method was run on the damaged photo and on its GFPGAN / CodeFormer / Real-ESRGAN restored copy (same mesh).

* **Pasted photo:** restoring helps only on noise-like damage (sensor noise **+5.8 ΔE**, webcam +1.1, JPEG +0.8,
  shadow +1.0) and **hurts** where the restorer must invent the face (low resolution −3.8, messaging chain −2.2,
  beauty filter −1.2).
* **DECA albedo:** no effect (its 50 coefficients already ignore the damage).
* **TRUST albedo:** **worse** after restoring (−4 to −6 on webcam, low resolution, messaging, classic and
  second-order degradation; skin-tone error 4.6° → 9.7°).
* **Our fix:** no gain overall; the noise check already does the useful part.

**Face restorers are not an appearance fix**; at best a narrow tool for noisy photos.

### 3.5 Where our fix excels and where it fails (Figure 5, `fig5_our_fix_rating_344`)

* **Excellent** (best of all, ≥ 1 better than the photo): sensor noise (14.4 → 8.3), cheap webcam (9.7 → 8.3).
* **Good** (best or near-best): clean, low resolution, defocus, motion blur, JPEG, beauty filter, messaging chain,
  second-order degradation.
* **Poor** (albedo better by > 1): hard shadow, overexposure, classic degradation, strong haze. These change the
  *light* or add a colour cast; our fix keeps it, while an albedo ignores the light.

### 3.6 Where the remaining error lies (Figure 7, `fig7_placement_gap`)

On **clean** photos, pasting through SMIRK gives 7.41, pasting onto the true scan with the calibrated camera 4.59.
The 2.8 gap is **placement** (SMIRK's camera and shape put pixels slightly in the wrong place), not image quality.
A more accurate, corrected SMIRK mesh (0.04–0.12 mm closer) moved colour only 0.06, so the camera is the main suspect.

### 3.7 Wrinkles (Figure 6, `fig6_wrinkles`)

Ground truth: the raw FaceScape scan's fine relief (wrinkle band, 2–3 mm) at ~90k face points. Score: correlation.
* **The test sees person-specific wrinkles:** two scans of the same person in different expressions agree at
  **r = 0.24**; different people 0.035.
* **DECA and EMOCA detail maps: r ≈ 0.002–0.003 with the person's own scan**, the same as with strangers'. They
  draw plausible, generic folds, not the person's wrinkles. Restoring the photo first changes nothing. SMIRK, MICA
  and TRUST produce no detail.

## 4. Findings

1. **A training-free fix beats every existing method** on damaged photos (7.93 vs 8.62–9.13), by repairing pixel
   damage (grain, haze) while keeping the person's own skin from the photo.
2. **Removing lighting makes colour worse** on real studio ground truth: spherical-harmonic de-lighting worsened
   every condition (clean 5.4 → 8.1–9.9 on the tuning person); re-lighting to the studio light also worsened it,
   and even an ideal smooth-light fix gains only 0.2.
3. **Face restorers are not the answer for appearance:** they help only on noise and hurt where they hallucinate.
4. **No single method wins everywhere:** pixel damage → our fix; light damage (shadow, overexposure) → albedo.
5. **The main remaining error is placement**, present even on perfect photos (7.4 vs 4.6).
6. **Off-the-shelf detail models do not recover a person's wrinkles**; our test gives future models a clear target.

## 5. Limitations

* No learned appearance model was trained (no GPU in the project window).
* Pass gates set before the run: 3 of 7 met (beats pasted photo, beats DECA albedo, clean ≤ 7.8). Not met:
  damaged < 7.5 (7.93; front views alone 7.43), drift < 3 (any photo-based method drifts 6–7), skin-tone error
  < 5° (5.6°), whole face incl. hidden points < 7.5 (9.03).
* Thresholds were tuned on person 325, who is also in the test numbers.
* Hard shadow and overexposure not fixed; 131 photos without a mesh; hidden face regions rely on generic albedo.
* Six test people; results per person range 6.9–9.1.

## 6. Next steps

1. **Placement:** refine SMIRK's camera per photo from 2D landmarks (no training); measure first with the true camera.
2. **Light-damage switch:** use the albedo when the photo is badly lit (shadow / overexposure detector).
3. **Learned colour corrector** in FLAME UV (pasted texture + visibility + albedo → true colour), trained on
   FaceScape training identities with on-the-fly damage.
4. **Wrinkles:** a detail model trained against raw-scan relief, scored with the test introduced here.
