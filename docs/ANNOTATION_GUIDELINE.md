# Surgical Annotation Guideline v1.1

**RESEARCH USE ONLY — NOT FOR CLINICAL USE**

Guideline for annotating laparoscopic cholecystectomy video: tissue, instruments and surgical phases.

**Status.** The classes and every rule marked with a code were approved by the Clinical Lead, Egor Golovko, on
2026-12-27. Codes A1–C1 point to the questions in [class list v1](clinical-review/class-list-v1.md), codes D1–D13
to the [boundary questions](clinical-review/boundary-questions-v1.md) (both in Russian). Tissue annotation on real
frames starts once these classes are in CVAT.

## 1. Quality & Agreement Thresholds
- **Inter-rater Agreement:** Fleiss kappa >= 0.70, mean pairwise Dice >= 0.80.
- **Automation Bias Safeguards:**
  - 10% of frames presented without pre-annotation (blind control).
  - Target delta-contour Dice >= 0.90 between pre-annotated and scratch annotations.
  - Acceptance rate of SAM 2 suggestions must stay < 60%.

## 2. Classes & Rules

Use the class names exactly as written. Do not add a class yourself: propose it to the Clinical Lead.

- **One class per pixel:** where structures overlap, the one nearer to the camera (D1). The film of `specimen_bag`
  is the exception (B3).
- **No class** for the gallbladder bed after dissection (D2), bile and irrigation fluid (D9), and trocars, gauze and
  other objects that are not in the lists below (D10).

### 2.1 Tissue: masks

| Class | Approved rule |
|---|---|
| `abdominal_wall` | Along the visible edge (D13). |
| `liver` | Parenchyma. The gallbladder bed is not liver once the gallbladder has been dissected off it (A1); leave the bed without a class (D2). |
| `gastrointestinal_tract` | Along the visible edge (D13). |
| `fat` | Where fat and connective tissue are mixed, use the class that covers most of the area (A2). Omentum is `fat` (D6). |
| `connective_tissue` | Mixed with fat: see `fat` (A2). Adhesions belong here (D7). |
| `gallbladder` | Fundus, body and neck, up to the start of the cystic duct. If that transition is not visible, do not guess: mark the frame for review (A3). |
| `cystic_duct` | From the gallbladder neck to where it goes under tissue or leaves the frame (D3). A stump keeps this class after the cut (D5). |
| `cystic_artery` | A class of its own (A7). Draw it only when it is dissected and clearly recognisable; otherwise mark the frame for review (D4). A stump keeps this class (D5). |
| `blood` | Collected blood only. A thin film of blood belongs to the tissue under it (A4). |
| `hepatic_vein` | Name kept from CholecSeg8k (A5). Draw it only when clearly recognisable; otherwise mark the frame for review (D8). |
| `liver_ligament` | One class for any liver ligament; do not say which one (A6). Along the visible edge (D13). |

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
- **`clip`** is a clip left on tissue (B2). A clip still held in the jaws is part of `clipper` (D11).

### 2.3 Phases: one label per frame

The seven Cholec80 phases, unchanged (C1): `preparation`, `calot_triangle_dissection`, `clipping_and_cutting`,
`gallbladder_dissection`, `gallbladder_packaging`, `cleaning_and_coagulation`, `gallbladder_retraction`. They may
occur in a different order. A phase begins with its first action; a pause belongs to the phase before it (D12).

## 3. Disputed Boundaries & Adjudications
In cases of severe inflammation or anatomical distortion, or when a rule above does not settle the boundary, mark as `needs-clinician` for review in `docs/adjudications.md`.
