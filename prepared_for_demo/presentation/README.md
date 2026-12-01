# TrueFace3D · Stage 1 presentation notebooks

Open them in order. Every figure is also saved in `figures/` (used as slide material).

| # | Notebook | What it shows |
|---|---|---|
| 0 | `00_dataset_and_problem.ipynb` | the problem; FaceScape and the capture rig; what we took (FaceScape-C, 6.5 GB); subject 344's 20 expressions, the 4 test expressions and 3 angles; the ground-truth scan and its UV texture; how a parametric model (DECA + FLAME) builds a mesh from codes, including the UV albedo and light |
| 1 | `01_models_step_by_step.ipynb` | DECA (2021), EMOCA v2 (2022), MICA (2022), HRN (2023), SMIRK (2024) on the same photo: pipeline illustration, input, codes, mesh step by step, error vs scan; all five side by side |
| 2 | `02_damages.ipynb` | the 14 damages, each clean vs severity 1/2/3, with an eye-region zoom |
| 3 | `03_benchmark.ipynb` | benchmark method, the error metric, REALY regions on 344, clean accuracy, damage-induced increase per damage and model, severity curves, regions, and per-damage mesh movement maps |
| 4 | `04_smirk_corrector.ipynb` | the SMIRK code corrector: method, −70% of the damage-induced error, per damage, per photo, and 344 cases with the biggest recovery |

Rebuild: `.venv-linux/bin/python prepared_for_demo/make_presentation.py` (then run the notebooks). Helpers: `prepared_for_demo/present_tools.py`.
Only subjects 340 and 344 are shown (FaceScape publishable list). The data, caches and figures stay local.
