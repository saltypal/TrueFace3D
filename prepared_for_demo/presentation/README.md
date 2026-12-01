# Presentation notebooks (v2, 30-minute talk)

Built by `prepared_for_demo/builders/make_presentation_v2.py`; plots and damage results in `prepared_for_demo/present_tools.py`.
Only subjects 340 and 344 are shown with photos. Figures go to `figures/` (git-ignored).

| Time | Part | Notebook | Presenter |
|---|---|---|---|
| 5 min | Project poster | (poster, later) | lead |
| 3 min | Dataset, how parametric reconstruction works, the 14 × 3 damages | `01_dataset_and_damages.ipynb` | lead |
| ~5 min | The five models: pipeline, codes, mesh step by step, final mesh (DECA also skin colour + light), then each model's damage result | `02_models_and_damage.ipynb` | DECA lead · EMOCA, MICA teammate 1 · HRN, SMIRK teammate 2 |
| | RealDenseFace ViT-S (reported apart, not presented) | `03_vits.ipynb` | — |
| | Benchmark: overall, SMIRK highlighted, per model, growth, regions, failures | `04_benchmark.ipynb` | lead |
| | Appearance: albedo vs texture, answer key, ΔE, sources, our training-free colour, results, wrinkles, limits | `05_appearance.ipynb` | lead |
| | Our contribution: SMIRK code corrector (70 % of damage removed, clean unchanged), blind vs damage-known vs DECA, region-aware view, before/after on 344, restore-first baseline, own photos, limits | `06_corrector.ipynb` (built by `builders/make_06_corrector.py`) | lead |
| | Online UI (meshes for any photo and damage) | explorer | lead |

Detailed appearance notebooks (06–10, incl. 10: how DECA works from zero) are in `../appearance/`; plain-language guide: `docs/appearance/00_how_appearance_works.md`. The previous five notebooks are in `../archive/presentation_v1/` (not maintained).
