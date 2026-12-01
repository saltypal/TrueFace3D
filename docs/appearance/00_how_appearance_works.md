# How appearance works, end to end (plain-language guide)

Read this before notebooks 05–09. Each section answers one question, in the order the pipeline runs.

---

## 1. The building blocks: vertex, triangle, mesh, landmark

- **Vertex** = one 3D point (x, y, z in millimetres) on the face surface. A mesh is thousands of them.
- **Triangle (face)** = three vertices joined together. Triangles fill the gaps between points, so the mesh is a
  continuous *surface*, not a cloud of dots. "Closest point on the surface" can land inside a triangle, between vertices.
- **Mesh** = the vertex list + the triangle list. The triangle list is fixed per model ("topology"):
  - FaceScape scan (TU mesh): 26,317 vertices, about 11,700 of them in the scored face region.
  - FLAME (DECA, SMIRK, EMOCA, MICA, TRUST): 5,023 vertices.
  - BFM (HRN): 35,709 vertices.
  Because the layout is fixed, vertex 1,000 is always the same spot on the face (e.g. a point on the left cheek),
  for every person and every expression. That is how we compare vertex by vertex.
- **Where vertices come from:** nobody computes them per photo. The model designers made one template mesh once
  (by hand plus many scans); the network only *moves* those fixed points (shape and expression numbers).
- **Landmark** = a vertex (or surface point) with a *meaning*: eye corner, nose tip, mouth corner. A face has
  thousands of vertices but only 68 standard landmarks; the scorer uses just 7 (4 eye corners, nose tip, 2 mouth
  corners). **Every landmark is a point on the mesh, but almost no vertex is a landmark.** Landmarks are used to line
  two different meshes up; vertices are used to measure.

## 2. UV map: why it looks "alien"

A 3D surface can't be stored as an ordinary picture. So the face is **cut open and flattened**, like peeling an
orange and pressing the peel flat. Every vertex gets a 2D position **(u, v)** in that flat image.

- Paint colour into the flat image → the 3D face is coloured by looking up each point's (u, v).
- It looks alien because flattening a curved face stretches it: nose and lips spread out, the ears and neck sit at the
  sides, and each model chooses its own cut. FLAME's UV and FaceScape's UV are *different* layouts of the same idea.
- **UV texture map** = that flat image filled with colour.

So yes: it's a flattened version of the 3D face, and its layout is fixed per model.

## 3. Texture vs albedo (the most important distinction)

The colour you see in a photo = **skin colour × lighting** (+ shine, shadow, noise, camera tone).

| Name | What it is | Contains lighting? |
|---|---|---|
| **Texture** (photo-based) | the photo's own pixels copied onto the mesh | yes: whatever light/shadow/noise the photo had |
| **Albedo** | the skin's own colour, as if lit evenly from all sides | no (in theory) |

**How a model makes an albedo** (DECA, TRUST): it does *not* clean up the photo. The network looks at the crop and
outputs a few numbers (DECA: 50). Those numbers weight a **statistical skin-colour model** learned from many people:
`albedo = average face colour + Σ number_i × colour_pattern_i`. The result is a full UV map, always plausible skin.
Lighting is predicted separately (27 numbers) and thrown away.

That explains what you saw in the notebooks:
- **The albedo hardly changes under noise or shadow.** It can only output "some plausible skin" from 50 numbers;
  a noisy pixel or a dark half of the face barely moves those numbers. Stable, but never exactly *this* person.
- **The pasted photo changes a lot.** It copies the shadow, the noise, the darkness directly.

### What *our* colour does (correction to your summary)
We did **not** de-light the photo. We tried de-lighting and re-lighting: both made scores *worse* (section 6 says why).
Our colour is:
1. **Paste the photo** onto SMIRK's mesh (raw pixels, lighting kept).
2. **Noise check**: grainy → smooth over neighbouring points; very grainy → blend toward TRUST's albedo.
3. **Haze check**: washed-out colour → restore saturation.
4. **Hidden points** (side of the face the photo can't see) → TRUST's albedo.

## 4. The answer key: TU texture and the "true colour on 11,700 scan vertices"

- FaceScape scanned each person in a studio with ~60 calibrated cameras. Result: a precise 3D mesh (**TU** =
  FaceScape's "topologically uniform" mesh, the fixed 26,317-vertex layout) and a 4K **TU texture** (a UV map made
  from all those cameras).
- Every scan vertex has a UV, so every vertex reads one **true colour** from the TU texture.
- We score only the face region (`facial_mask_v10`): about 11,700 vertices. That's the "11,000 points".
- **Catch:** the TU texture is skin *as photographed under the studio lights*, shading included. It is not a pure
  albedo. That's why removing lighting from our photo moves us *away* from the key.

## 5. Lining a model's mesh up with the scan (notebook 05, reused by 06)

The model's mesh comes out in its own size, position and rotation. Before comparing anything we must put it on top
of the scan.

1. **Rough alignment from 7 landmarks.** Find one rotation + shift + uniform scale that moves the model's 7 landmarks
   as close as possible to the scan's 7. Closed-form (one SVD), cannot fail. "Prediction after step 3" = the mesh
   after this move: roughly in place, a bit off.
2. **Fine alignment: ICP (iterative closest point).** Repeat up to 16 times:
   take 3,000 scan points → find each one's closest point on the model's surface → compute the move that best brings
   those pairs together → apply it.
   - **"Error falls, then flattens"** is the ICP plot: each round the average gap shrinks, then stops improving.
     Flat = converged; further rounds can't help.
3. **Measure.** Every scan face point → distance to the model's surface. Plots:
   - **error map**: the face coloured by distance (red = far);
   - **histogram (distribution)**: how many points have each error;
   - **cumulative**: "X% of the face is within Y mm"; steep and left = good.
   Headline number = the mean (e.g. DECA 1.71 mm on that photo).

## 6. From geometry to colour: scan vertex → model surface → model UV (notebook 06)

After alignment, each scan vertex has a closest point on the model's surface: a **triangle** plus three
**barycentric weights** (how much of each corner vertex, e.g. 0.6/0.3/0.1). From that we get:

- the point's **(u, v) in the model's UV map** → read the model's albedo there;
- the point's **pixel in the photo**, through the model's camera → read the pasted-photo colour there.

So every method's colour is read **at the same physical spot** as the true colour. Then compare.

Plot meanings in notebook 06:
- **"Distance to DECA surface (mm)"**: how far each scan vertex is from DECA's aligned surface. Mostly 0–2 mm;
  large near lips, nostrils, eyelids, face edges (where DECA's shape is wrong).
- **"98.7% of vertices"**: share of scan face vertices within 5 mm of DECA's surface. Only those are scored; a vertex
  further away would be reading colour from the wrong part of the face.
- **Scatter in DECA's UV**: where the scan vertices land in DECA's flat map. Dense in some places, sparse in others
  because (a) the scan mesh itself has more vertices in detailed areas (eyes, mouth), and (b) DECA's flattening gives
  some regions more image area per mm than others. What matters is that it looks like a clean undistorted face patch.
- **The four colour panels:**
  - **True (TU)**: the answer key;
  - **Photo on scan**: the photo projected onto the *true* scan with the *true* camera. No model involved: the best a
    pasted photo can ever do (our ceiling, ΔE 4.6 clean);
  - **DECA albedo**: DECA's 50-number skin colour;
  - **DECA texture**: the photo pasted through DECA's own mesh and camera. Worse than "photo on scan" because DECA
    places the face slightly wrong, so a lip pixel lands on skin, a brow pixel on the eyelid.
    **Geometry error becomes colour error.** This is the same "placement gap" we still have with SMIRK (7.4 vs 4.6).

## 7. The colour scores

- **ΔE2000 (CIEDE2000)**: the standard "how different do two colours look to a human" number.
  ~1 just noticeable, 2–10 clearly a different shade, >10 a different colour. Computed per vertex, then averaged.
- **ΔE after gain (`de_gain`, the main number)**: first multiply the predicted colours by one brightness factor that
  fits best, then measure. Reason: an albedo has no absolute brightness (like a mesh has no absolute size), so we
  don't punish overall exposure, only colour and pattern.
- **ΔE after white balance (`de_wb`)**: one factor per channel; also removes a colour cast.
- **ITA (individual typology angle)**: places skin on a light-to-dark scale (>55° very light … <−30° dark).
  ITA error = did we get the skin *tone class* right? Important for fairness. TRUST is best here (4.1°).
- **Drift / stability**: ΔE between a method's colour on the damaged photo and on the clean photo. Albedos drift ~3,
  anything photo-based ~6–7. Stable is not the same as accurate: "always return average skin" is perfectly stable.

## 8. Wrinkles (notebooks 07, 09)

- The smooth mesh (FLAME, ~5k points) can't hold 2–3 mm creases. Wrinkles are a **displacement map**: a UV image
  saying "push this point out/in by d mm along the surface normal". DECA, EMOCA (DECA's decoder) and HRN produce one;
  SMIRK, MICA, TRUST do not.
- Answer key: the raw FaceScape scan's offset from its smooth TU mesh, in the wrinkle band.
- Score: correlation (1 = same pattern, 0 = unrelated) with the person's own scan vs with other people's scans.
  Same person's two scans: 0.24; DECA/EMOCA: ~0.003. They draw generic folds, not this person's.

## 9. The whole pipeline on one line

photo → SMIRK mesh + camera → align mesh to scan (7 landmarks, then ICP) → each scan vertex gets a SMIRK
triangle → a photo pixel + a UV point → colour (pasted / albedo / ours) → compare to the TU colour at that vertex
(ΔE after gain, ITA) → average over the face → average over 2,965 photos.

Current numbers (damaged photos): pasted photo 8.93, DECA albedo 9.13, TRUST albedo 9.05, **ours 7.93**.
Ceiling with perfect geometry and camera: 7.21 damaged / 4.59 clean. Most of what's left is **where SMIRK puts the
face in the photo**, not lighting.
