# TrueFace3D

**Robust monocular 3D face reconstruction under degraded 2D images.**

Satya Srinivas Paladugu, Roydon Vilber Rodrigues, Prithvi S and Suja P,
Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Bengaluru.

Methods that build a 3D face from one photograph are usually tested on clean images. TrueFace3D measures how much
everyday image damage (low light, noise, blur, compression, messaging apps, restoration filters) hurts five recent
methods, scored against real 3D scans, and tests cheap ways to repair the result.

## Main results

| Finding | Number |
|---|---|
| Test set | 72 FaceScape photographs of 6 people × 43 versions (clean + 14 damage types × 3 strengths) = 3,096 images |
| Most accurate on clean photographs | MICA 1.360 mm, SMIRK 1.377 mm, HRN 1.372 mm |
| Most affected by damage | SMIRK: +0.096 mm scan error, no face found on 10.3 % of damaged images |
| Our FLAME-parameter corrector (SMIRK) | removes 70 % of the damage-related error; clean photographs unchanged |
| Restoring the photograph first (GFPGAN, CodeFormer) | finds more faces but makes the 3D shape worse |
| Skin colour, training-free repair | ΔE2000 on damaged photographs 8.93 → 7.93 |

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | The library: FaceScape data access and cropping (`facescape/`), the 14 damage types (`robustness/`), reconstruction workers (`geometry/`), scan scoring, the corrector (`correction/`), appearance scoring (`appearance/`) |
| `scripts/` | Command-line steps: scoring, corrector tables, restore-first and own-photo experiments, report and figure builders |
| `showcase/` | The presentation notebooks, the interactive 3D explorer and the scripts that build them (see `showcase/README.md`) |
| `notebooks/` | Analysis notebooks and the Kaggle GPU notebooks (`notebooks/kaggle/`) used for reconstruction |
| `docs/` | Plans, method notes for geometry and appearance, the literature survey (`docs/literature/`) and dated project notes |
| `tests/` | Unit tests for the damage functions, geometry and scoring |
| `ui/` | Early mesh viewer prototype |

Data, model weights, fitted meshes and generated figures are not in this repository. FaceScape is used under its
licence, and only subjects 340 and 344, which FaceScape lists as publishable, appear in figures.

## Running

```bash
python -m venv .venv-linux && .venv-linux/bin/pip install -e ".[chapter1]"
.venv-linux/bin/python -m pytest
```

The 3D explorer (needs the precomputed cache on the project drive):

```bash
showcase/open_explorer.sh
```

Rebuild the report documents (IEEE conference paper as Word and LaTeX, and the Amrita course report in LaTeX):

```bash
python3 scripts/make_ieee_docx.py
python3 scripts/make_latex.py
```
