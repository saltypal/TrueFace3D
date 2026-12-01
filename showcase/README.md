# showcase

The notebooks that present TrueFace3D, the interactive 3D explorer, and the scripts that build both.
Only FaceScape subjects 340 and 344 (FaceScape's publishable list) are shown with photos. Executed notebooks,
figures and caches stay on the project drive; the repository keeps the scripts and READMEs.

| Folder / file | What it is |
|---|---|
| `presentation/` | The main notebooks, in order: 01 data and damages, 02 the five models, 04 benchmark, 05 skin colour, 06 our corrector (see its README) |
| `appearance/` | Detailed skin-colour and wrinkle notebooks |
| `archive/` | Earlier notebook versions, kept for reference |
| `builders/` | Scripts that write every notebook and figure |
| `present_tools.py`, `data_tools.py`, `results_tools.py` | Plotting, data-access and score helpers used by the notebooks |
| `explorer_server.py`, `serve.py`, `open_explorer.sh`, `viewer/` | The 3D explorer: every photo, damage, mesh, error map and correction |
| `sample_images/` | Folder for extra photos to run through the explorer |

Rebuild the main notebooks (from the repository root):

```bash
.venv-linux/bin/python showcase/builders/make_presentation_v2.py
.venv-linux/bin/python showcase/builders/make_06_corrector.py
```

Start the explorer:

```bash
showcase/open_explorer.sh
```
