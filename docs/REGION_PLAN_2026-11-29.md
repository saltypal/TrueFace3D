# Region-aware plan (29 Nov 2026, target 03:00)

## Why
On the 6 test people (2,706 damaged photos per model) the whole-face scan error rises only 1.2-7.5 % under damage
(EMOCA +0.023 mm ... SMIRK +0.103 mm). The average hides where it happens: on subject 344 the brows/forehead rose
6-14 % and MICA's eyes 12.6 %, two to three times the face average. A corrector judged on the face average has little
to show; judged per region it can show where it helps.

## What we take from REALY (Chai et al., ECCV 2022)
- **Regions**: nose, mouth, forehead, cheeks (REALY's four), plus eyes as an extra. Defined once on the FaceScape TU
  layout from the 68 landmarks of a reference scan (`src/facescape/regions.py`); the layout is shared, so the masks
  apply to every person. The forehead comes from the full scan because FaceScape's scored face mask stops at the
  brows; the TU layout is coarse there (3.7 mm spacing, 239 points).
- **Region-wise alignment**: besides the benchmark's whole-face alignment, each region is re-aligned on its own (ICP
  with scale) before measuring. The difference between the two separates *placement* error (where the model put the
  region) from *shape* error (the region's own form).
- **Not taken**: REALY's own scans (LYHM/Headspace, 100 neutral faces, licence agreement), its HIFI3D masks and
  keypoints, and its bidirectional distance. We could add the REALY data later as a second test set; that needs a
  licence request and a download (ask first).

Example (SMIRK, 344 mouth stretch, clean): forehead 2.27 mm under whole-face alignment, 0.56 mm region-wise (mostly
placement); cheeks 1.64 / 1.86 mm (shape).

## Pipeline
1. **Region benchmark** (running on Kaggle, CPU): SMIRK (account A, `tf3d-k16-score-regsmirk-s0..4`) and DECA
   (account B, `tf3d-k16-score-regdeca-s0..4`), all 6 test people, every photo, columns `g_<region>` (whole-face
   alignment) and `r_<region>` (region-wise). Fetcher: `/mnt/DataBunker/logs/k16reg_fetch.sh`. Notebook:
   `prepared_for_demo/make_region_results.py`.
2. **Corrector training data**: SMIRK on the 32 training people (K17, account B GPU, 7,680 photos, same set as the
   ViT-S K12 priors); DECA training fits already local (`benchmark_local/train_deca`, 7,353).
3. **Region-aware code corrector** (SMIRK first, DECA second): input = the model's FLAME codes from the damaged photo +
   blind photo-quality measures (`src/correction/build_dataset.py::quality`); output = corrected codes; loss = decoded
   FLAME vertices vs the same photo's clean-photo mesh, weighted per region, plus a small code term. Region weights
   come from the **training** people (damaged-vs-clean prediction change per region), never from the test scans.
   If step 1 shows the damage is mostly placement, the corrector targets pose/scale/camera codes first.
4. **Evaluation** on the 6 test people: decode corrected codes, score with regions, report gap recovered per region
   (whole-face and region-wise), clean photos must not change, paired bootstrap CIs. Ablation: uniform vs region
   weights. Results go to `/mnt/DataBunker/corrections/*.csv` so the explorer's Correction tab fills in.

## Timeline (tonight)
| Time | Step |
|---|---|
| 21:15-22:30 | Region benchmark on Kaggle; K17 SMIRK training fits (starts when B's GPU frees) |
| 22:30 | Region results notebook (SMIRK, DECA); decide placement vs shape |
| 22:30-00:30 | DECA code corrector (data ready; FLAME decode on CPU). Ask before training. |
| after K17 | SMIRK code corrector, same recipe |
| 01:30-03:00 | Region evaluation of the correctors, notebook, explorer Correction tab |

## Status of the mesh benchmark (final)
| Model | Clean (mm) | Paired increase | Harsh conditions | No mesh |
|---|---|---|---|---|
| MICA | 1.360 | +0.036 (2.6 %) | +0.136 (10 %) | 4.1 % |
| SMIRK | 1.377 | +0.103 (7.5 %) | +0.496 (36 %) | 10.3 % |
| DECA | 1.785 | +0.042 (2.3 %) | +0.147 (8 %) | 4.2 % |
| EMOCA | 1.937 | +0.023 (1.2 %) | +0.079 (4 %) | 4.2 % |
| ViT-S | 5.96 (valid fits only) | not measurable (CI ±0.47 mm) | | 47 % invalid |

ViT-S meshes are unusable on FaceScape: its camera search (20-60 deg) cannot reach the ~9 deg lens, so 39 % of fits
collapse flat and the rest are distorted. Its priors are unaffected.
