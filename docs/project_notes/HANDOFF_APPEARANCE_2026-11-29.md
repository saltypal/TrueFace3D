# Handoff: Stage 2, appearance (Sun 29 Nov 2026, ~18:30 IST; deadline Mon 30 Nov night)

Read with `docs/project_notes/HANDOFF.md` (rules), `docs/STAGE_PLAN.md` §4 (appearance plan) and `docs/project_notes/HANDOFF_2026-11-29.md`
(Stage 1 state). Branch `facescape-c` (latest pushed commits from worktree `scoring-jobs-handoff-c37dab`; the main
checkout at /mnt/DataBunker/TrueFace3D is behind origin and has old CRLF/notebook-id noise: do not reset it).

## Rules (unchanged)
- Real FaceScape photos only; only subjects 340 and 344 may be shown. Commits are the user's: no Co-Authored-By,
  no "Generated with". No data, weights, tokens or heavy results in git. Never reset/clean/drop in git.
- Ask before downloading new files. Kaggle jobs on both accounts are authorised. **Ask before starting training.**
- Laptop: 8 cores, 15 GB RAM, no GPU. Two OOM kills today (6 scoring workers). Keep local jobs to <= 3 processes;
  put heavy work on Kaggle. Start long jobs detached (`setsid nohup ... & disown`). Keep pasted logs short.

## Why appearance now (decision 29 Nov)
Stage 1 geometry: on 4 models x 3 people, degradation costs only 2-6 % (0.04-0.08 mm) on average; the real damage is
in ~5 harsh conditions (+0.3-0.7 mm), and there the main failure is **face detection**, not reconstruction. FLAME
models fall back to the mean shape, so geometry has little headroom for a corrector. Appearance is pixel-driven:
on NoW, DECA's rendered texture moved ΔE2000 5.4 -> 10.9 and PSNR 21.9 -> 15.3 dB from face-64 to face-16
(`kaggle_outputs/appearance_summary.json`, degraded vs clean). DECA's *albedo* barely moved (ΔE 0.6-0.8): stable
because low-dimensional, but likely inaccurate; FaceScape TU textures can now measure accuracy, not only change.

## What exists
- **Ground truth colour**: `src/appearance/tu_texture.py`. `gt_vertex_colors(case)` = TU 4K texture sampled at each
  of the 26,317 GT vertices (UVs verified identical to `topology.npz`); `photo_vertex_colors(case)` = photo sampled at
  projected GT vertices + visibility. Textures: `/mnt/DataBunker/facescape_tu_textures/<sid>/models_reg/` (38 people,
  760 files). Face region: `src.facescape.score.face_mask_vertices`.
- **Methods**: `src/appearance/backends/{deca,trust,opendelight,raw_projection}.py`, `trust_worker.py`;
  metrics `src/appearance/metrics.py` (PSNR, SSIM, LPIPS, ΔE2000, ArcFace); `evaluate.py` (mode 1 clean vs photo,
  mode 2 degraded vs clean). Kaggle job lists: `src/kaggle/appearance_jobs.py`.
- **Weights** in `/mnt/DataBunker/TrueFace3D/checkpoints/`: `TRUST_models_BalanceAlb_version.zip`,
  `BalanceAlb_model.npz`, `opendelight.tar`, `GFPGANv1.4.pth`, `deca/`, `emoca/`, BFM 2017 `.h5`.
- **Geometry fits to reuse** (same 3,096 photos: 6 test people x expr 1,2,3,19 x 3 views x 43 conditions):
  DECA/EMOCA/MICA K11 (`kaggle_outputs/tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica.zip`, DECA `native_fit.npz` has
  `tex` (50) and `light` (27) codes), SMIRK (`benchmark_local/k10_smirk`), ViT-S (4 runs; 39 % flat, see below).
- **Alignment for free**: `src.facescape.score.align_and_measure` gives the similarity transform from a predicted
  mesh to the GT scan; closest point (exact, fast: `src/fast_closest.py`) gives each GT vertex a triangle +
  barycentric on the prediction -> its UV -> sample the method's UV texture/albedo. That makes any method's colour
  comparable per GT vertex with no new registration work.

## Plan (in order; measure the gap before building a corrector)
1. **Appearance scorer** (`src/appearance/score_vertex.py`): per GT face vertex, method colour vs TU GT colour.
   Metrics: ΔE2000 raw; ΔE2000 after a per-photo gain (albedo scale is unknown, as with mesh scale); ITA (skin-tone
   angle) error; also degraded-vs-clean of the same method (mode 2). Validate on 344 with a notebook like
   `showcase/builders/make_05_scoring.py` (one photo, every step plotted, checked against the batch scorer).
2. **Runs** on the 2,778 photos where every geometry model made a mesh (or a subset: clean + s2/s3, 6 people):
   DECA albedo + texture (CPU, local, 0.5 s/photo: re-run or decode `tex` codes), raw photo projection onto the GT
   mesh (upper bound of what pixels contain), TRUST (link weights from `checkpoints/`), HRN texture + de-retouched
   albedo (K15, see below).
3. **Answer**: appearance gap per method and condition (clean -> degraded, paired), vs the geometry gap.
   If it is large: appearance corrector in UV/albedo space conditioned on blind image quality (reuse the quality
   features of `src/correction/build_dataset.py`), compared with GFPGAN/CodeFormer restoration first.

## Running at handoff (check first)
- **Kaggle scoring (Stage 1 meshes)**: 10 CPU notebooks `tf3d-k16-score-vits-s0..4` (A) and
  `tf3d-k16-score-k11new-s0..4` (B; DECA/EMOCA/MICA for 325/339/340). Fetcher `/mnt/DataBunker/logs/k16_fetch.sh`
  (log `k16_fetch.log`) saves CSVs to `/mnt/DataBunker/kaggle_outputs/k16_scores/<slug>/`. Generator:
  `scripts/make_scoring_notebooks.py`. Running 1 h 20 min at 18:26, none finished (flat ViT-S fits score slowly).
- **Prior corrector v2** (ViT-S, GARD-inspired; `src/correction/train_v2.py`, data `src/correction/build_dataset.py`
  -> `/mnt/DataBunker/corrector_data`): epoch 20/25 at 18:26, val loss 0.0244 -> 0.0166 (4 held-out people); writes
  `corrector_v2.pt`, `test_summary.json`, `test_by_condition.csv`, `test_prior_errors.csv`. Log
  `/mnt/DataBunker/logs/corrector_v2.log`. Result is in prior space only (mesh refit blocked by the ViT-S solver).
- **HRN K15** on account B (`satyapaladuguplus/tf3d-k15-hrn`, NumPy 2 fix in `baseline_worker.py`): QUEUED > 2 h
  (B's GPU slot). Zip downloader `scripts/kaggle_zip_download.sh b:tf3d-k15-hrn` is waiting. Needed for HRN
  texture/albedo; optional.

## Stage 1 findings to carry into the write-up
- Scoring is exact and ~6x faster (`src/fast_closest.py`, matches trimesh to 1e-10 mm); explainer notebook
  `showcase/builders/make_05_scoring.py` reproduces `scores.csv` exactly (344_03_front DECA 1.710 mm).
- 2,778 of 3,096 photos have a mesh from all 5 models; failures are at face detection (C05_s2/s3 low light,
  R1_s2/s3, C08_s3); report failure rate separately.
- **ViT-S limitation**: 1,210 / 3,088 meshes flat (862/1,030 front views; 24/64 clean). RealDenseFace's camera
  search covers fov_y 20-60 deg (`third_party/RealDenseFace/common/config.py`); FaceScape crops are ~9 deg
  (calibrated). Priors are unaffected. Fix (not done): re-solve from saved priors with fov_y_min 5 deg (~1 s/fit on
  GPU). ViT-S also returns wrong tiny boxes instead of failing (9.6 % of training priors, flagged `bad_box`).
- Train/test protocol: random degradations for training (3 of the 42 per photo; every condition ~120-166 times),
  fixed full grid for testing, person-disjoint: same protocol as Real-ESRGAN / GFPGAN / CodeFormer.
