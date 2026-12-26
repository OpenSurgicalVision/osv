# Surgical Annotation Guideline v1.1

**RESEARCH USE ONLY — NOT FOR CLINICAL USE**

Guideline for annotating laparoscopic cholecystectomy video: tissue, instruments and surgical phases.

**Status.** The classes and every rule marked with a code (A1–C1) were approved by the Clinical Lead,
Egor Golovko, on 2026-12-27; the codes point to the questions in
[class list v1](clinical-review/class-list-v1.md). The boundaries in section 2.4 are still open. Until they are
answered and the classes are in CVAT, do not annotate tissue on real frames by this guideline.

## 1. Quality & Agreement Thresholds
- **Inter-rater Agreement:** Fleiss kappa >= 0.70, mean pairwise Dice >= 0.80.
- **Automation Bias Safeguards:**
  - 10% of frames presented without pre-annotation (blind control).
  - Target delta-contour Dice >= 0.90 between pre-annotated and scratch annotations.
  - Acceptance rate of SAM 2 suggestions must stay < 60%.

## 2. Classes & Rules

Use the class names exactly as written. Do not add a class yourself: propose it to the Clinical Lead.

### 2.1 Tissue: masks

| Class | Approved rule |
|---|---|
| `abdominal_wall` | |
| `liver` | Parenchyma. The gallbladder bed is not liver once the gallbladder has been dissected off it (A1). |
| `gastrointestinal_tract` | |
| `fat` | Where fat and connective tissue are mixed, use the class that covers most of the area (A2). |
| `connective_tissue` | See `fat` (A2). |
| `gallbladder` | Fundus, body and neck, up to the start of the cystic duct. If that transition is not visible, do not guess: mark the frame for review (A3). |
| `cystic_duct` | Starts where the gallbladder neck ends (A3). |
| `cystic_artery` | A class of its own (A7). |
| `blood` | Collected blood only. A thin film of blood belongs to the tissue under it (A4). |
| `hepatic_vein` | Name kept from CholecSeg8k (A5). |
| `liver_ligament` | One class for any liver ligament; do not say which one (A6). |

- An empty rule means that only the class itself is approved.
- **Do not draw the hepatocystic (Calot's) triangle.** It is a region, not a tissue, and its mask would cover
  other classes (A8). Version 1.0 listed it as a class.
- **Do not draw the black field** around the image. It can be found automatically.

### 2.2 Instruments: masks

Classes: `grasper`, `bipolar`, `hook`, `scissors`, `clipper`, `irrigator`, `specimen_bag`, `clip`.
How to tell them apart: [instrument reference](https://opensurgicalvision.org/annotation/instruments/).

- **One mask per visible instrument, drawn whole:** tip or jaws, joint and shaft together (B1). Version 1.0 asked
  for separate part labels; they are no longer used.
- **Only what is visible.** Where an edge is blurred by motion or hidden by smoke, draw the part you can see (B4).
- **`specimen_bag`** includes what shows through the film, and the thread (B3).
- **`clip`** is a clip left on tissue (B2).

### 2.3 Phases: one label per frame

The seven Cholec80 phases, unchanged (C1): `preparation`, `calot_triangle_dissection`, `clipping_and_cutting`,
`gallbladder_dissection`, `gallbladder_packaging`, `cleaning_and_coagulation`, `gallbladder_retraction`. They may
occur in a different order.

### 2.4 Boundaries still open

The questions are with the Clinical Lead: [boundary questions](clinical-review/boundary-questions-v1.md) (in Russian).
Until one is answered, treat a frame that depends on it as disputed.

## 3. Disputed Boundaries & Adjudications
In cases of severe inflammation or anatomical distortion, or when a rule above does not settle the boundary, mark as `needs-clinician` for review in `docs/adjudications.md`.
