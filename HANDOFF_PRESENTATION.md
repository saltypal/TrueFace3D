# TrueFace3D Stage 1: final handoff (geometry benchmark + code corrector)

This is the complete state of Stage 1 as of 1 Dec 2026, 03:30. Everything below is computed, cached and demo-ready. Use it to present, or to start the next step in a new chat.

## 1. What Stage 1 is
How much do the 3D face meshes of today's single-photo face models degrade when the photo is damaged (blur, low light, JPEG, messaging apps, beauty filters, and so on)? And can a small corrector undo that damage without seeing the image?
Everything is measured against **real 3D scans** (FaceScape TU scans). The inputs are **real FaceScape photos only**; no synthetic renders.

## 2. Benchmark setup
- **People:** 6 test subjects (325, 339, 340, 344, 350, 352), never used in training. Only **340 and 344** may be shown.
- **Photos:** 4 expressions (1 neutral, 2 smile, 3 mouth stretch, 19 brow raiser) × 3 views (front, left45, right45) = 72 clean photos.
- **Damage:** 14 damage types × 3 strengths (s1 mild, s2 medium, s3 strong), plus clean = 43 versions of each photo, so 3,096 images per model. Definitions are in `src/robustness/profiles.py`:
  - C01 low resolution, C02 defocus, C03 motion blur, C04 sensor noise, C05 low light;
  - C06 overexposure, C07 JPEG, C08 messaging chain, C09 cheap webcam, C10 beauty filter;
  - R1 classical face restoration (BFR), R2 Real-ESRGAN second-order, R3 haze, R4 shadow.
- **Models:**
  - DECA, EMOCA v2, MICA and SMIRK (FLAME-based);
  - HRN (BFM mesh plus a detail layer);
  - RealDenseFace ViT-S, dropped: 40% flat meshes, and the rest about 6 mm off. It is reported separately.
- **Metric** (`src/facescape/score.py`, NoW-style):
  1. Reference: the TU scan vertices inside FaceScape's facial mask (about 11,800 points).
  2. Alignment: a similarity fit on 7 landmarks, refined by similarity ICP.
  3. Score: the mean distance from scan points to the predicted surface, in mm. Median and p90 are also saved.
- **Derived numbers:**
  - Paired increase: a damaged photo's error minus the same photo's clean error, on the scan. This is the robustness number.
  - Movement vs own clean (drift): how far the damaged mesh moves from the same model's clean mesh. No scan is involved.
  - Region scores: forehead, nose, mouth, cheeks and eyes, each with whole-face alignment and with region-wise alignment.
- **Compute:** the fits and scoring ran on Kaggle (accounts A and B) and locally, with OMP_NUM_THREADS=1. Scores are in `/mnt/DataBunker/benchmark_local/` and the Kaggle outputs.

## 3. Benchmark results (vs scan; common set of 72 clean and 2,673 damaged photos per model)
| Model | Clean error (mm) | Increase from damage (mm, 95% CI) | Increase % | No mesh % | Photos > 0.5 mm worse % | Drift vs own clean (mm) |
|---|---|---|---|---|---|---|
| DECA | 1.785 | +0.040 [0.036, 0.044] | 2.2 | 4.2 | 0.7 | 0.83 |
| EMOCA v2 | 1.937 | **+0.022** [0.019, 0.025] | 1.1 | 4.2 | 0.0 | 1.12 |
| MICA | **1.360** | +0.033 [0.030, 0.036] | 2.4 | 4.1 | 0.2 | 0.70 |
| SMIRK | 1.377 | +0.096 [0.086, 0.106] | 7.0 | 10.3 | 7.9 | 1.39 |
| HRN | 1.372 | +0.084 [0.078, 0.089] | 6.1 | 8.5 | 2.7 | — (not FLAME) |

**Headlines:**
- MICA is the most accurate; EMOCA v2 is the most robust; SMIRK is the least robust.
- **Harshest damage:**
  - R1 BFR s3: +0.51 mm;
  - C08 messaging chain s3: +0.27 mm;
  - R1 s2: +0.25 mm;
  - C05 low light s2: +0.25 mm;
  - C01 low resolution s3: +0.22 mm.
- The damage is concentrated: the worst 10% of damaged photos carry 46–58% of the total increase.
- **Moving is not the same as getting worse:** drift is 0.7–1.4 mm, while the scan error rises only 0.02–0.10 mm. Much of the movement is sideways, at a similar distance from the truth.
- **By region** (whole-face alignment): the forehead is hurt most (SMIRK +15.4%, MICA +11.3%). With region-wise alignment, most of the forehead damage disappears, so it is mainly placement; the nose remains (SMIRK +9.5%).

## 4. The code corrector (our method)
- **Code:** `src/correction/deca_code_corrector.py` (training) and `deca_corrected_fits.py` (writes the corrected meshes).
- **Input:** the model's FLAME code from the damaged photo (shape, expression 50, jaw 3) plus 6 blind photo-quality measures. No image and no priors.
- **Output:** a residual correction to the code.
- **Loss:** the decoded FLAME mesh against the same model's mesh for the clean photo, weighted by face region.
- **Training:** 32 training people (28 train, 4 validation), all 42 damaged versions, clean weight 4 (tag `_cw4`).
- **Corrected meshes:** delta transfer. Only the corrector's change is added to the stored mesh.

**Results** (scan-scored, 6 test people never seen in training):
| | Photos | Clean (mm) | Damaged (mm) | Increase from damage | Increase removed | Photos improved |
|---|---|---|---|---|---|---|
| SMIRK, blind (`_cw4`) | 2,778 | 1.377 → 1.377 | 1.475 → 1.402 | +0.103 → +0.030 | **70%** | 54% |
| DECA, blind (`_cw4`) | 2,965 | 1.785 → 1.785 | 1.840 → 1.828 | +0.055 → +0.043 | **22%** | 65% |
| SMIRK, damage type given (`_cw4_dk`) | 2,778 | 1.377 → 1.377 | 1.475 → 1.406 | +0.103 → +0.034 | 67% | — |

- **Clean photos are untouched** by every corrector.
- **SMIRK** removes the most where damage hurts most:
  - R1 BFR and C01 low resolution: 83% removed;
  - C08 messaging chain: 80%;
  - C02 defocus: 80%;
  - C09 cheap webcam: 78%;
  - R2 Real-ESRGAN: 72%.
- **Corrected SMIRK** under damage (1.40 mm) roughly ties MICA under damage (about 1.40 mm).
- **Telling the corrector the damage type** (one-hot type and severity, `--damage-known`) adds nothing on average: 67% vs 70%.
  - It helps on R4 shadow (15 → 46%), C03 motion blur (39 → 57%) and C06 overexposure (−20 → +17%).
  - It hurts on C02 defocus (80 → 58%), C09 cheap webcam (78 → 57%) and C07 JPEG (65 → 32%).
  - On 340/344 it is 71.8% vs 71.3%.
  - Message: the blind corrector already recovers most of what is recoverable from the code.
  - A damage-aware DECA corrector was not trained: DECA loses little to damage.
- **Subject 344, SMIRK:** across the 42 damaged versions, 1.353 → 1.267 mm. C01 s3 (strong low resolution) goes 2.16 → 1.29 mm (−40%).
- **Out of scope** (decided by the user): corrector gating, and an HRN corrector.

## 5. Presentation material (`prepared_for_demo/`)
| File | What it shows |
|---|---|
| `benchmark_results.ipynb` (maker `make_benchmark_results.py`) | Part 1: one photo through every damage. Part 2: whole-test-set plots (§3 above), drift, no-face cases, ViT-S. Part 3: the corrector (blind DECA/SMIRK, damage-known comparison in 3.1b, subject 344 through every damage, meshes side by side). Re-ran 1 Dec 00:28 with no errors. |
| `benchmark_region_results.ipynb` | Region scores for all 5 models: whole-face vs region-wise alignment, damage × region, growth with strength. |
| `region_aware_evaluation.ipynb` | How the regions are defined, plus a 300-photo region study. It still includes ViT-S (on the left45 view); remove it if wanted. |
| `05_scoring_explained.ipynb` | How the scan metric works, step by step. |
| `06_appearance_scoring.ipynb` | Appearance; belongs to the separate appearance session (its maker is untracked). |
| `viewer/explorer.html` + `explorer_server.py` | The 3D explorer (below). |

### The explorer ("Saltypal's TrueFace3D")
- **Start:** `prepared_for_demo/Open 3D viewer.sh`, then open http://localhost:8765/.
- **Stop:** `kill $(pgrep -f "[e]xplorer_server.py")`.
- **Benchmark tab:**
  - Subject 340/344, expression, view and damage pickers.
  - Each row starts with the photo the meshes were made from, followed by the scan and every model's mesh.
  - Colour modes: "Drift from clean" (default), "Compare with ground truth" (distance to scan) and "Plain surface". The single-face view has the same switch.
  - Table: "Accuracy lost to damage", "Shape drift" or "Raw error (mm)", for Mild / Medium / Strong / All 3, with the best model per row in bold and a plain-language headline.
  - A Regions panel under the table.
- **Correction tab:** rows "Damaged input", "Damaged input, corrected" and "Clean input", for DECA (blind corrector) and SMIRK (damage-aware corrector, picked automatically because its `scores.csv` exists). The table shows "before → after".
- **Everything is pre-cached for 340/344** in `prepared_for_demo/viewer/cache/` (git-ignored, about 400 MB of small items plus the meshes):
  - model meshes: DECA 1,002, EMOCA 1,002, MICA 1,001, SMIRK 946, HRN 968;
  - corrected meshes: SMIRK-dk 946 and DECA 1,002;
  - 24 scan meshes;
  - 1,032 photo PNGs and 1,032 region overlays;
  - drift colours for every mesh.
  - Every request answers in under 0.25 s. Gaps are real failures (no face found), and the viewer explains them.
- **Rebuilding caches:**
  - `python explorer_server.py --prebuild` builds model meshes;
  - `/mnt/DataBunker/logs/prebuild_corr.py` builds corrected meshes;
  - `python explorer_server.py --prebuild-small` builds photos, overlays and drift.

### Own photos tab (added 1 Dec)
- **What it is:** SMIRK on the user's own photos (SON, Speed, Vijay, Raydon, ChurchSt, Satya; in `/mnt/DataBunker/TrueFace3D/manual_tests/photos`, git-ignored).
- **Pipeline:** `scripts/wild_photos.py prep|fit|correct`.
  - Crops each photo like the benchmark: face 480 px wide in a 768 px crop.
  - Applies SMIRK's 5 worst damage types (R1, C05, C08, R2, C01) at 3 strengths.
  - Fits SMIRK locally on CPU, then applies the damage-aware corrector.
- **Where:** data in `/mnt/DataBunker/wild_photos`, viewer files in `viewer/cache/wild` (12 MB).
- **Measure:** no scan exists for these photos, so the only measure is drift from SMIRK's mesh of the clean photo.
- **Results:**
  - SMIRK found no face on 23 of 90 damaged images (mostly strong low light and face restoration).
  - The **full** corrector made these faces worse: drift 1.12 → 1.57 mm, and it moved even the clean meshes by 0.39 mm. Its shape part pulls faces towards the 32 FaceScape training people (all from one population).
  - The code was checked: it reproduces the stored benchmark corrections exactly.
  - Correcting **expression and jaw only**: drift 1.21 → 1.09 mm (−10%), better on 48 of 67 images, and better for 5 of 6 people (Speed −18%, Satya −16%, SON −15%, ChurchSt −11%, Vijay −5%, Raydon +7%). This is what the tab shows.
  - Message: the corrector's identity (shape) part does not generalise beyond the FaceScape training people; it would need more diverse training faces.

### Restore first? (`restore_first.ipynb`, added 1 Dec)
- **Setup:** subject 344, 12 photos × (clean + SMIRK's 5 worst damage types × 3 strengths).
  - Restorers: GFPGAN v1.4 and CodeFormer (w = 0.5), with the face found on the damaged photo; Real-ESRGAN left out (155 s per photo on CPU).
  - Pipeline: restore → SMIRK → (corrector), scored against the scan.
  - Code: `scripts/restore_first.py`; data in `/mnt/DataBunker/restore_first`.
- **Faces found:** restorers rescue faces. SMIRK finds 135 of 180 damaged photos; after GFPGAN 167, after CodeFormer 168. C05 s2 low light: 0 → 12.
- **Accuracy:** restorers make it worse. On the 134 damaged photos where every pipeline has a mesh, the extra scan error vs SMIRK on the clean photo is:

  | Pipeline | Extra scan error |
  |---|---|
  | SMIRK | +0.194 mm |
  | **SMIRK + corrector** | **+0.019 mm (90% removed)** |
  | GFPGAN → SMIRK | +0.224 mm |
  | GFPGAN → SMIRK → corrector | +0.187 mm |
  | CodeFormer → SMIRK | +0.326 mm |
  | CodeFormer → SMIRK → corrector | +0.274 mm |

- **Clean control:** restoring an undamaged photo adds error (GFPGAN +0.06 mm, CodeFormer +0.16 mm). The restorers change the face, so SMIRK reconstructs a slightly different person.
- **Rescued photos:** these get a mesh, but it's about 0.68 mm worse than clean SMIRK. The corrector brings that to about 0.40 mm.
- **Message:**
  - Don't restore before reconstructing; use the code corrector.
  - Use a restorer only as a fallback when the face isn't found, then correct.
  - This is consistent with L2R's claim (CVPR 2022) that 2D pre-processing is a poor route, now measured against real scans.

## 6. Where things are
- Worktree: /mnt/DataBunker/TrueFace3D/.claude/worktrees/scoring-jobs-handoff-c37dab (branch claude/scoring-jobs-handoff-c37dab). Python: /mnt/DataBunker/TrueFace3D/.venv-linux/bin/python.
- Last commit: 4b69255.
- **Uncommitted** (the user commits; no Co-Authored-By, no "Generated with Claude"):
  - `prepared_for_demo/explorer_server.py`, `viewer/explorer.html`, `results_tools.py`, `make_benchmark_results.py`;
  - `src/correction/deca_code_corrector.py` (`--damage-known`);
  - this file.
  - The appearance files (`make_06/07_*`, `scripts/appearance_*`, `src/appearance/*`, `viewer/scenes.html`) belong to the appearance session; leave them alone.
- Scores: `/mnt/DataBunker/benchmark_local/` (k10, k10_smirk, `{deca,smirk}_corr_cw4`, `smirk_corr_cw4_dk`, `self_compare.csv`) and the Kaggle outputs (k16_scores).
- Corrector checkpoints and data: `/mnt/DataBunker/corrector_data/deca_codes`.
- Logs: `/mnt/DataBunker/logs/` (corr_dk_chain.log, prebuild_corr.log, prebuild_small.log, rerun_bench_dk.log, explorer.log).

## 7. Possible next steps
- Present Stage 1 with the explorer and `benchmark_results.ipynb`.
- Commit the deliverables (the user does this).
- Stage 2 / appearance continues in its own session. It builds on the FLAME models' UV (DECA/MICA/SMIRK).
- Corrector ideas not yet tried (the current one sees only the code and 6 quality numbers):
  - give it image features from the damaged photo;
  - add a multi-view or temporal consistency loss;
  - train on the scan directly instead of the clean-photo mesh. This would target accuracy vs the scan, not just "undo the damage". The clean-photo mesh is the ceiling of the current loss.

## 8. Rules (from the user; follow exactly)
- Real FaceScape photos only, never synthetic renders. Show only subjects 340 and 344. Don't publish FaceScape photos online.
- Commits are the user's: no Co-Authored-By, no "Generated with Claude". Never put private data, weights, tokens or heavy results in git. Never reset, clean or drop anything in git.
- Ask before downloading new files. Kaggle jobs may run on accounts A (kaggle-a, satyapaladugu) and B (kaggle-b, satyapaladuguplus); a 429 means wait and retry.
- Use OMP_NUM_THREADS=1 for scoring. Start long jobs detached (`setsid nohup … & disown`), with `timeout` on downloads. Use `python -I` on downloaded data.
- Never use pkill or grep patterns that match your own command line (use `[x]` patterns or PIDs).
- The machine has little RAM (14 GB, swap often full) and appearance work runs alongside. Run one heavy job at a time with few workers, and check long jobs about every 40 min.
- The user has usage limits: be economical, and do no heavy local work while they are away unless they ask.
