# TrueFace3D demo guide (for the team)

Side notes for presenting the project live. Numbers come from the paper and the notebooks; say them as written.

## Before the demo (10 minutes earlier)

1. Close heavy apps (the laptop has 14 GB RAM; the 3D viewer needs about 2 GB).
2. Start the viewer from the project folder:

   ```bash
   cd /mnt/DataBunker/TrueFace3D && showcase/open_explorer.sh
   ```

   It opens http://localhost:8765/. If the page looks old, press Ctrl+Shift+R once.
3. Open the notebooks in VS Code or Jupyter, already executed (do not re-run them live):
   `showcase/presentation/01`, `02`, `04`, `06`, `05`.
4. Click once through every viewer tab so the meshes are warm (the first load of a photo takes a few seconds).

## The one-minute pitch

"Single-photo 3D face methods are tested on clean photos. Real photos are dark, noisy, blurred or compressed by
WhatsApp. We took 72 real FaceScape photos with 3D scans, made 14 kinds of damage at 3 strengths, and measured five
recent methods against the real scans. SMIRK is one of the most accurate but the most fragile. We then built a small
corrector that fixes SMIRK's output numbers using six image-quality measures. It removes 70 % of the damage-related
error without touching clean photos. Restoring the photo first with GFPGAN or CodeFormer makes the 3D shape worse."

## Order and who speaks

| Time | Part | What to show | Speaker |
|---|---|---|---|
| 2 min | Problem and data | Notebook 01: the damage grid, the four expressions, the three views, the scan | Lead |
| 4 min | Five models | Notebook 02: one strip per model (photo → network → numbers → mesh) | DECA: lead; EMOCA, MICA: teammate 1; HRN, SMIRK: teammate 2 |
| 3 min | Benchmark | Notebook 04, then the viewer's Benchmark tab | Lead |
| 4 min | Our corrector | Notebook 06, then the viewer's Correction tab | Lead |
| 2 min | Skin colour | Notebook 05, then the viewer's Appearance tab | Teammate 1 or 2 |
| 2 min | Own photos and close | Viewer's Own photos tab | Teammate 2 |

## Viewer walkthrough: what to click and what to say

### Benchmark tab
- Pick Subject 344, expression "mouth stretch", the front view.
- In the damage list on the left, click **C01 Low resolution, 3**, then **C08 Messaging app, 3**, then **R1 BFR degradation, 3**.
- Say: "Top row is each model's mesh from the damaged photo, coloured by how far it moved from that model's mesh of the
  clean photo. Bottom row is the clean photo. SMIRK moves the most."
- Switch the colouring to **Compare with ground truth**: "Now the colour is the distance to the real 3D scan."
- Point at the legend: an orange dot marks SMIRK's five worst damages; a green ✓ marks damages where our corrector
  removes most of SMIRK's error.
- Below the meshes, click **All test photos**: the table and bar chart average over all 6 test people.

### Correction tab
- Keep C01, C08 or R1 at strength 3 (the corrector is strongest there).
- Say: "Damaged, damaged-and-corrected, clean, and the scan. The corrected mesh is pulled back towards the clean one."
- Use **All test photos** for numbers. On a single photo the corrector can be slightly worse (mild damages move by
  hundredths of a millimetre either way); that is expected and the average is what we report.

### Own photos tab
- Photos from outside FaceScape, so there is no scan. The colour is drift from SMIRK's mesh of the clean photo.
- Hatched strength buttons mean SMIRK found no face in that version (mostly low light).
- Say: "Here we only correct expression and jaw. The shape part learned the 32 FaceScape training faces and pulled
  other faces towards them, so we switched it off for new people."

### Appearance tab
- Pick 344, smile, then low light or sensor noise.
- Say: "Colour on the 3D face compared with FaceScape's studio texture. Our training-free repair keeps the person's own
  pixels and only removes grain and haze. It beats learned albedo models and restorers on damaged photos (7.93 vs
  8.62 to 9.13 ΔE). Hard shadow and overexposure are not fixed."

## Numbers to remember

| What | Number |
|---|---|
| Test set | 72 photos × 43 versions = 3,096 images, 6 people, 4 expressions, 3 views |
| Clean accuracy | MICA 1.360 mm, HRN 1.372, SMIRK 1.377, DECA 1.785, EMOCA v2 1.937 |
| SMIRK under damage | +0.096 mm on average; no face on 10.3 % of damaged images |
| Our corrector (SMIRK) | +0.103 → +0.031 mm, 70 % removed; clean photos change by 0.0003 mm |
| Damage known | 67 % (no better than blind) |
| DECA corrector | 22 % (DECA is hurt less) |
| Restore first (344) | GFPGAN +0.224, CodeFormer +0.326, our corrector +0.019 mm (90 %) |
| Faces found after restoring | 135 → 167 (GFPGAN), 168 (CodeFormer) of 180 |
| Drift vs accuracy | meshes move 0.7 to 1.4 mm, scan error rises only 0.02 to 0.10 mm |
| Skin colour | damaged photos 8.93 → 7.93 ΔE2000 |

## Questions faculty may ask, and short answers

- **Why 26,317 vertices when FLAME has 5,023?** The 26,317 is FaceScape's ground-truth mesh; FLAME's is 5,023. We
  measure the distance from each scan point to the predicted surface, so the counts need not match.
- **Why is the corrector's target SMIRK's clean output and not the scan?** That target exists for every training photo
  without a scan, and it teaches the corrector to undo only the damage. The limit: it cannot beat SMIRK's clean accuracy.
- **Is 0.07 mm a meaningful gain?** The scan error is dominated by what every method gets wrong on clean photos (about
  1.4 mm). The mesh itself moves much more under damage (1.5 → 1.1 mm drift after correction, −28 %).
- **Why not just restore the photo?** We tested it: restorers repaint the face with a generic prior, so the 3D shape gets
  worse, even on undamaged photos (+0.06 mm GFPGAN, +0.16 mm CodeFormer). They do help find faces.
- **Is this novel?** The benchmark against real scans with controlled, paired damage, and the correction on output
  parameters without pixels. GARD (NeurIPS 2026) does a related repair inside a network for multi-view scenes; L2R
  avoids restoring first but repairs texture. We do it for single-photo faces with a 250 k-parameter network.
- **Only 6 test people?** Yes; FaceScape scans are limited to what we downloaded. The confidence intervals are over
  images, not people, and we say so in the limitations.
- **Is the damage real?** Simulated, but modelled on real pipelines (camera noise, JPEG, messaging-app resizing, the
  exact degradations restorers are trained on). Every image is reproducible from a seed.
- **What does the corrector cost?** About 12 minutes of CPU training; under a millisecond per image.
- **What happens when no face is found?** The corrector cannot help: there is no mesh. That is 10 % of SMIRK's damaged
  images, and restoring only for detection is our suggested next step.

## Careful with these claims

- Do not say the corrector improves every photo: 54 % improve; the average gain comes from the badly damaged ones.
- Do not call own-photo results "accuracy": there is no scan, only drift.
- Do not say we trained a skin-colour model: the colour repair is training-free.
- Only subjects 340 and 344 may be shown from FaceScape. Do not open other subjects' photos.
