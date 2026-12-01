# prepared_for_demo

Everything for showing TrueFace3D: the talk notebooks, the 3D explorer, and the scripts that build them.
Only FaceScape subjects 340 and 344 (publishable list) are shown with photos. Notebooks, figures and caches are
git-ignored; only the scripts and READMEs are tracked.

| Folder / file | What it is |
|---|---|
| `presentation/` | **The current talk** (5 notebooks, see its README for order and presenters) + `STUDY_GUIDE.html` |
| `appearance/` | Appearance notebooks 06–09 (skin colour, wrinkles). On hold |
| `archive/` | Older notebooks (`notebooks/`) and the first presentation (`presentation_v1/`); kept for reference, not maintained |
| `builders/` | Scripts that write every notebook and figure (`make_presentation_v2.py` for the talk) |
| `present_tools.py`, `demo_tools.py`, `results_tools.py` | Plot, data and score helpers imported by the notebooks |
| `explorer_server.py`, `serve.py`, `Open 3D viewer.sh`, `viewer/` | The online 3D explorer (meshes for any photo and damage) |
| `demo_images/` | Put your own photos here for a demo run |

Rebuild the talk (from the repository root):

```bash
.venv-linux/bin/python prepared_for_demo/builders/make_presentation_v2.py
```
