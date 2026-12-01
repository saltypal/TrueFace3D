# Theory study plan: TrueFace3D

Drafted 2026-11-28 (Saturday). Study-only: it summarises the existing notes and the canonical staged plan. It introduces no measured results.

Canonical sources, in order of authority:
1. `docs/STAGE_PLAN.md` (stages: geometry on FaceScape → appearance → wrinkles)
2. `docs/literature/MODULE_SELECTIONS.md` (the chosen stack and its gates)
3. `PLAN.md` (the full project; §8 is the GARD-Face corrector)
4. `docs/literature/notes/*.md` and `docs/literature/pdfs/*.pdf` (per-paper)

Read the note first, then the PDF sections it names.

---

## 0. What you must be able to explain at the end

Use these as the exam questions. Answer each without notes.

1. **The story.** Dense models (RealDenseFace ViT-S/B, Pixel3DMM) read faces at high resolution and win on good photos. They degrade quickly on small, blurred, noisy, compressed or dark photos. Older regressors (DECA, MICA) work at 224 px or 112 px, so they lose less but are coarser. We measure this trade-off on FaceScape, then correct the dense model's per-vertex priors with a small degradation-conditioned network.
2. **The NoW caveat.** On NoW, MICA (1.168 mm) beats ViT-S (1.430 mm) even on original photos, and DECA is only 0.05 mm worse than ViT-S. So "old models give poorer meshes" is not supported by mean scan error on NoW. The hypothesis H1 is that FaceScape's detail-sensitive metrics will show the trade-off. Be ready to say what happens if MICA stays best.
3. **The geometry pipeline.** Image → DINOv3 features (512 px crop) → dense UV correspondence, depth and uncertainty per vertex → Gauss-Newton FLAME fit (CUDA) → mesh, camera, crop transform.
4. **The corrector.** GARD's idea: correct the network's intermediate representation under the degradation, not the pixels. Our version maps degraded per-vertex priors to clean priors, then feeds the unchanged solver. It is not GARD itself.
5. **The controls.** Pixel restoration (Real-ESRGAN, GFPGAN, CodeFormer) is the comparison. It can sharpen and still change identity or wrinkles (hallucination).
6. **The evidence rules.** Person-disjoint splits, paired tests per person, bootstrap intervals, and reporting only measured numbers.

---

## 1. Key facts to know cold

These come from `docs/STAGE_PLAN.md` §1 (NoW, 20 people, mean scan error in mm):

| Model | Original | 64 px | 32 px | 16 px | Compound |
|---|---|---|---|---|---|
| ViT-S (RealDenseFace) | 1.430 | 1.445 | 1.599 | 2.302 | 2.149 |
| ViT-B (RealDenseFace) | 1.497 | 1.533 | 1.657 | 2.092 | 1.994 |
| DECA | 1.477 | 1.485 | 1.462 | 1.530 | 1.509 |
| MICA | 1.168 | 1.177 | 1.195 | 1.314 | 1.241 |
| Pixel3DMM | 1.159 | 1.154 | 1.176 | 1.125 | 1.304 |

Other facts:
- The stack is in `docs/literature/MODULE_SELECTIONS.md`: RealDenseFace ViT-B + FLAME2023 (geometry), OpenDelight (albedo), DECA (detail), nvdiffrast (fitting), Blender Cycles (final render).
- The default correction host is ViT-S. ViT-B is the released single-image default for the baseline. Know both; the docs say ViT-S for correction and ViT-B for baseline.
- FLAME: 5,023 vertices, shape/expression/pose parameters, linear blend skinning. The prior corrector stores per-vertex [2D position, depth, two log-variances].
- Kaggle runs all GPU work (torch 2.11, cu130, Python 3.13, T4). The second laptop has no CUDA.

---

## 2. Schedule

Assumes the list in your message (about 15 h). Adjust it to your exam date, which I do not know.

| When | Level | Hours | Output |
|---|---|---|---|
| Sat night | L1 Foundations, L2 Data | 4.5 | Can explain items 0.3 and 0.6 in your own words |
| Sun morning | L3 Mesh models | 4 | One-paragraph summary per model |
| Sun afternoon | L4 Degradation and restoration | 2 | Can list the degradation chain and the three restorers |
| Sun evening | L5 Evaluation and statistics | 1.5 | Can compute and interpret a paired Wilcoxon result |
| Mon morning | L6 Our method | 3 | Can draw the corrector's data flow from memory |
| Mon, later | L7 Appearance, wrinkles, eyes (if time) | flexible | Optional |
| Before the exam | Self-test (section 4) | 1.5 | All answers given without notes |

If time is short, cut L7 first, then the PDF sections of L3. Never cut L6 or L5.

---

## 3. The levels

Each level lists the goal, the reading, a hands-on step, self-check questions, and a done-when test.

### Level 1: Foundations (Sat night)

**Goal:** explain meshes, cameras and 3DMMs without reference.

- Mesh: vertices, faces, normals, UV coordinates, texture maps, OBJ. Hands-on: open a mesh in Blender or MeshLab. The `801/models_reg/1_neutral.obj` path from your list does not exist in this repo. Use one of the 50 fitted meshes instead (locate with `find`), or a FaceScape mesh once downloaded.
- Camera: pinhole projection, K (focal length, principal point), [R|t]. Weak vs full perspective. Source: any CV lecture on the projection matrix.
- 3DMM: mean + identity basis × coefficients + expression basis × coefficients. Source: Blanz & Vetter 1999 (concept only). **Not in `docs/literature/pdfs/`**; add it or skip the details.
- FLAME: `docs/literature/notes/02_FLAME.md`. Read the architecture section and the skinning formula.
- Displacement vs normal maps: displacement moves geometry, normal maps only change shading.

**Self-check**
- Why does a normal map not change a silhouette?
- What does a weak-perspective camera assume, and when does it fail?
- Which FLAME parameters change identity, expression, and pose?

**Done when:** you can project a 3D vertex to pixels with K and [R|t] on paper.

### Level 2: The data (Sat night)

**Goal:** explain FaceScape and NoW and why each metric is what it is.

- FaceScape: `docs/literature/notes/29_FaceScape.md`, then the PDF `29_FaceScape.pdf` §3 (TU models) and §6 (benchmark metrics: CD, MNE, CR).
- NoW: `docs/literature/notes/34_RingNet_NoW.md`. Scan-to-mesh error after landmark + ICP alignment, on a neutral, masked region.
- Rendering: rasterization, z-buffer, texture sampling, Lambert. Read `docs/literature/notes/25_Nvdiffrast.md`.

**Self-check**
- Why does NoW use ICP, and what does ICP fix or hide?
- What do the 847 FaceScape subjects let us stratify by?
- What is the difference between a multi-view image set and a TU model?

**Done when:** you can say which of our tables measure shape and which measure detail.

### Level 3: The six mesh models (Sun morning)

**Goal:** a one-paragraph summary of each model: input resolution, what it outputs, its training signal, and its limits.

| Read | Focus |
|---|---|
| `07_DECA.md` + DECA §3 | 224 px encoder, coarse + detail displacement, photometric self-supervision |
| `08_EMOCA.md` | emotion-consistency loss on top of DECA |
| `03_MICA.md` + MICA Table 1 | ArcFace identity features → metric neutral shape; robust by design |
| `06_SMIRK.md` + SMIRK §3 | analysis-by-neural-synthesis; why expressions improve |
| `09_HRN.md` + HRN §3.2 | low/mid/high-frequency hierarchy; deformation + displacement maps |
| `01_RealDenseFace.md` + paper §3, Table 4 | DINOv3 at 512 px → dense UV priors → Gauss-Newton FLAME fit; the MICA initialisation |

Also learn the basics of ViT/DINO (patches, tokens, frozen self-supervised encoders) and ArcFace (angular margin). ArcFace has **no note or PDF in this repo**; use DINOv2/v3 blog posts and the ArcFace paper.

**Self-check**
- Why is MICA more robust to degradation, and why is that not the same as more accurate?
- What does a displacement map add that FLAME alone cannot represent?
- Why does DECA's detail branch need FLAME-compatible conditioning?

**Done when:** you can say why RealDenseFace is the baseline and MICA is only an initialisation.

### Level 4: Degradation and restoration (Sun afternoon)

**Goal:** the degradation chain, restorer choices, and hallucination.

- Degradation model: blur ⊗ kernel → downsample → noise → JPEG. Read `docs/literature/notes/38_RealESRGAN.md` and `docs/literature/pdfs/38_RealESRGAN.pdf` §3 (second-order model). Config: `third_party/Real-ESRGAN/options/train_realesrgan_x4plus.yml`.
- Noise: Gaussian vs Poisson (shot) noise; why low light is noisy.
- JPEG: 8×8 blocks and quantisation; where block artefacts come from.
- Restorers: GFPGAN (`37_GFPGAN.md`, GAN prior); CodeFormer (`36_CodeFormer.md`, codebook and the fidelity knob `w`). DiffBIR and DA-CLIP: ideas only. **Neither is in the corpus.**
- Hallucination: a restored image can look sharp but carry the wrong identity or invented wrinkles.

**Self-check**
- Why does the order blur → downsample → noise → JPEG matter?
- What does the CodeFormer `w` knob trade off?
- Why can a sharper image give a worse mesh?

**Done when:** you can name where restoration sits relative to our corrector, and why they are compared.

### Level 5: Evaluation and statistics (Sun evening)

**Goal:** choose and interpret metrics and tests.

- Alignment: Procrustes / similarity transform; ICP.
- Metrics: Chamfer distance; scan-to-mesh; normal consistency; F-score / recall at a threshold; PSNR, SSIM, LPIPS (Zhang 2018); ΔE2000; ArcFace cosine.
- Robustness: ImageNet-C (Hendrycks & Dietterich, ICLR 2019): corruptions, severities, CE and mCE. Template for FaceScape-C. **Not in the corpus.**
- Statistics: paired Wilcoxon signed-rank; bootstrap intervals; why pairing by person matters.

**Self-check**
- Why is a paired test on the same person more powerful than comparing two means?
- What does a per-region error show that a mean hides?
- Why must alignment be done before the metric, and not after?

**Done when:** you can compute a paired Wilcoxon p-value from a 20-row table, by hand or with `scipy`.

### Level 6: Our method (Mon morning)

**Goal:** the corrector from first principles.

- GARD (arXiv 2605.26230, as given in your list; not verified here). Read §3 fully. Focus: feature-space denoising, why not pixels or VAE latents, where the denoiser is inserted (layer K). **The GARD PDF is not in `docs/literature/pdfs/`; download it first.**
- Flow matching: Lipman et al. 2022, intuition only. Learn a velocity field from source to target; Euler steps. Then interpolated flow matching, which starts from the degraded feature instead of noise. **Not in the corpus.**
- DiT, Peebles & Xie 2023: transformer blocks + timestep conditioning. **Not in the corpus.**
- Our corrector: read `src/correction/prior_corrector.py` alongside `PLAN.md` §8. The docstring says it is GARD-inspired, cross-validated by person, and feeds the unchanged FLAME solver through the oracle hook `src/geometry/oracle.py`.

**Self-check**
- Why correct the features and not the image?
- Where does a per-person split stop leakage between training and test?
- What is the oracle substitution, and why is it an upper bound and not a result?

**Done when:** you can draw the corrector's data flow from memory, with the splits and the hook.

### Level 7: Appearance, wrinkles, eyes (if time)

- Albedo vs shading vs texture: `12_OpenDelight.md`; TRUST paper (ITA skin-tone metric).
- Wrinkles: DECA and HRN detail sections; high-frequency energy (Fourier/Laplacian intuition).
- Eyes: FLAME eye pose and eyelid blendshapes (SMIRK); `22_ParametricEyes.md` for concept only.

---

## 4. Self-test before the exam

Answer each without notes. Then check against the sections above.

1. Draw the geometry pipeline from one image to a mesh, with the outputs at each stage.
2. Explain the NoW result table in three sentences, including why MICA is best on NoW.
3. Why is the corrector a feature-space method, and what would make its result false?
4. Name three reasons a sharper restored photo might give a worse mesh.
5. Which statistic would you use on the paired per-person errors, and why?
6. Which parts of the story are measured, and which are hypotheses? (STAGE_PLAN §1 and H1.)

---

## 5. Gaps in the corpus

Not in `docs/literature/notes/` or `docs/literature/pdfs/`. Add the PDF before reading, or skip the item and say so.

| Missing | Needed for | Action |
|---|---|---|
| GARD (arXiv 2605.26230) | L6 | Download the PDF; write a note |
| Lipman et al. 2022 (flow matching) | L6 | Download; intuition only |
| Peebles & Xie 2023 (DiT) | L6 | Download |
| Blanz & Vetter 1999 (3DMM) | L1 | Download; concept only |
| ArcFace | L3, L5 | Download |
| ImageNet-C (Hendrycks & Dietterich 2019) | L5 | Download |
| DiffBIR, DA-CLIP | L4 | Ideas only; a paragraph is enough |
| Wilcoxon / bootstrap references | L5 | Any stats text |

The corpus also has no `801/models_reg/` meshes. Use the repo's fitted meshes or FaceScape.

---

## 6. Tracking

- [ ] L1 Foundations
- [ ] L2 Data
- [ ] L3 Mesh models
- [ ] L4 Degradation and restoration
- [ ] L5 Evaluation and statistics
- [ ] L6 Our method
- [ ] L7 Appearance, wrinkles, eyes (optional)
- [ ] Self-test (section 4) passed without notes
- [ ] Gaps in section 5 added or explicitly skipped
