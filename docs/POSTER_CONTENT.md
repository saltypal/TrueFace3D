# TrueFace3D poster: contents

Layout follows the sample poster: title band on top, five columns below. Text is written to poster length; figure
files are in `report/figures/` (only FaceScape subject 344 is shown, as the licence requires).

---

## Title band

**TrueFace3D: Robust Monocular 3D Reconstruction Under Degraded 2D Images**

Satya Srinivas Paladugu, Roydon Vilber Rodrigues, Prithvi S, Suja P
Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Bengaluru

bl.ai.u4aid24063@bl.students.amrita.edu, bl.ai.u4aid24059@bl.students.amrita.edu,
bl.ai.u4aid24076@bl.students.amrita.edu, p_suja@blr.amrita.edu

---

## Column 1

### ABSTRACT

Methods that build a 3D face from one photograph are tested on clean images, but real photographs are dark, noisy,
blurred or compressed by messaging apps. We created 14 types of damage at 3 strengths on real FaceScape photographs
and scored five recent methods against the people's real 3D scans. SMIRK, one of the most accurate methods, was the
most affected by damage. A small corrector that adjusts SMIRK's FLAME parameters from six image-quality measures
removed 70 % of the damage-related error and left clean photographs unchanged. Restoring the photograph first with
GFPGAN or CodeFormer made the 3D shape worse.

### DATASET

FaceScape gives photographs from a calibrated multi-camera rig together with a registered 3D scan of the same moment.
We used 38 people: 32 for training and 6 for testing. Each test person has 4 expressions (neutral, smile, mouth
stretch, brow raiser) and 3 views (front, ±45°), giving 72 clean photographs. With the clean version and 42 damaged
versions of each, the test set has 3,096 images.

Figures: `fig_expressions_344.png` (caption "Four test expressions"), `fig_views_344.png` (caption "Three camera views").

---

## Column 2

### METHODOLOGY

1. **Crop.** Each photograph is cropped so the face is always 480 pixels wide, and the camera is updated so the scan
   lines up with the photograph.
2. **Damage.** 14 damage types at 3 strengths are applied (Column 3). Every damaged image can be recreated exactly.
3. **Reconstruct.** DECA, EMOCA v2, MICA, SMIRK and HRN are run on every image with their official code.
4. **Score.** Each mesh is aligned to the scan (7 landmarks, then ICP) and we take the mean distance from the scan's
   face points to the mesh, in millimetres. We compare each damaged image with its own clean version.
5. **Correct.** For SMIRK and DECA, our corrector adjusts the FLAME parameters, and the corrected mesh is scored the
   same way.

Figure: `fig_architecture_v2.png` (caption "Overview of the study").

### OUR CORRECTOR

A small network (two layers of 256 units, about 250 k parameters) reads SMIRK's 353 FLAME numbers and six quality
measures of the photograph: sharpness, brightness, contrast, noise, and the share of very bright and very dark pixels.
It predicts a change to the numbers. It is trained on 32 other people to match SMIRK's output on the clean photograph,
and it never looks at the image pixels. Training takes about 12 minutes on a CPU.

Figure: `fig_corrector_arch_v3.png` (caption "The corrector").

---

## Column 3: DAMAGE TYPES (one thumbnail each, like the numbered list in the sample)

1. **Low resolution:** the face shrunk to 64, 32 or 16 pixels wide.
2. **Defocus:** a lens blur.
3. **Motion blur:** a streak in a random direction.
4. **Sensor noise:** grain from a small camera sensor.
5. **Low light:** a dark exposure brightened back up, with noise and compression.
6. **Overexposure:** a strong flash that washes out the skin.
7. **JPEG:** heavy compression.
8. **Messaging app:** shrunk and compressed twice, as when a photo is forwarded.
9. **Cheap webcam:** low resolution, colour fringes, noise and over-sharpening.
10. **Beauty filter:** smoothed, brightened and warmed skin.
11. **BFR degradation:** the mix of damage face restorers are trained on.
12. **Real-ESRGAN degradation:** the two-stage damage used to train Real-ESRGAN.
13. **Haze:** a washed-out, low-contrast look.
14. **Shadow:** a hard shadow across the face.

Figure: the 14 thumbnails at strength 3 (cut from `fig_damages_all_344.png`).

---

## Column 4

### BENCHMARK RESULTS

| Method | Clean error (mm) | Extra error under damage (mm) | No face found |
|---|---|---|---|
| MICA | 1.360 | +0.033 | 4.1 % |
| HRN | 1.372 | +0.084 | 8.5 % |
| SMIRK | 1.377 | +0.096 | 10.3 % |
| DECA | 1.785 | +0.040 | 4.2 % |
| EMOCA v2 | 1.937 | +0.022 | 4.2 % |

Low light, low resolution, the messaging app and the restorer degradations hurt the most. Meshes move 0.7 to 1.4 mm
under damage, but their error against the scan rises only 0.02 to 0.10 mm, so movement alone overstates the loss.

### CORRECTOR RESULTS (6 unseen people)

| | Before | After |
|---|---|---|
| SMIRK extra error | +0.103 mm | +0.031 mm (70 % removed) |
| SMIRK clean photographs | 1.3772 mm | 1.3769 mm (unchanged) |
| SMIRK movement from clean mesh | 1.52 mm | 1.10 mm (−28 %) |
| DECA extra error | +0.055 mm | +0.043 mm (22 % removed) |

Telling the corrector which damage it is did not help (67 %), so it works on real photographs without labels.

Figure: `fig_meshes_344.png` (caption "SMIRK before and after correction; colour = distance to the scan").

---

## Column 5

### RESTORE THE PHOTO FIRST?

| Pipeline (subject 344) | Extra error | Faces found (of 180) |
|---|---|---|
| SMIRK | +0.194 mm | 135 |
| SMIRK + our corrector | +0.019 mm | 135 |
| GFPGAN → SMIRK | +0.224 mm | 167 |
| CodeFormer → SMIRK | +0.326 mm | 168 |

Restorers find more faces but change the face's shape, even on undamaged photographs.

### SKIN COLOUR

A training-free repair of the photograph pasted on the mesh lowered the colour error on damaged photographs from
8.93 to 7.93 ΔE2000, ahead of DECA's and TRUST's skin models and the restorers.

Figure (optional): `app_fig1_main_comparison.png`.

### CONCLUSION AND FUTURE WORK

TrueFace3D shows that image damage hurts the most accurate expressive face method the most, and that a small network
working only on the output parameters removes most of that loss without touching clean photographs. Restoring the
photograph first is the weaker option. Next steps: train the corrector against the 3D scans, refine the camera for
better skin colour, use a restorer only to find the face, and test on naturally damaged photographs.

### REFERENCES

1. T. Li *et al.*, "Learning a model of facial shape and expression from 4D scans," *ACM Trans. Graph.*, 2017.
2. H. Zhu *et al.*, "FaceScape: 3D facial dataset and benchmark for single-view 3D face reconstruction," *IEEE TPAMI*, 2023.
3. S. Sanyal *et al.*, "Learning to regress 3D face shape and expression from an image without 3D supervision," *CVPR*, 2019.
4. Y. Feng *et al.*, "Learning an animatable detailed 3D face model from in-the-wild images," *ACM Trans. Graph.*, 2021.
5. G. Retsinas *et al.*, "3D facial expressions through analysis-by-neural-synthesis," *CVPR*, 2024.
6. W. Zielonka *et al.*, "Towards metrical reconstruction of human faces," *ECCV*, 2022.
7. D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," *ICLR*, 2019.
8. X. Wang *et al.*, "Towards real-world blind face restoration with generative facial prior," *CVPR*, 2021.
