# Data Card: CholecT50

**RESEARCH USE ONLY — NOT FOR CLINICAL USE**

Status: in use (M1 backgrounds, M5 clean frames). Source, licence and split are approved in
[`osv/datasets/manifests/cholect50.yaml`](../../osv/datasets/manifests/cholect50.yaml) (project
owner, 2026-10-19). The counts below were read from the label files and the file list of the archive
with the sha256 in section 1, unless another source is named.

## 1. Dataset Origin & Original Authors

- **Paper:** C.I. Nwoye, T. Yu, C. Gonzalez, B. Seeliger, P. Mascagni, D. Mutter, J. Marescaux,
  N. Padoy. *Rendezvous: Attention Mechanisms for the Recognition of Surgical Action Triplets in
  Endoscopic Videos.* Medical Image Analysis 78 (2022) 102433.
- **Splits:** C.I. Nwoye, N. Padoy. *Data Splits and Metrics for Method Benchmarking on Surgical
  Action Triplet Datasets.* arXiv:2204.05235 (2022).
- **Provider:** CAMMA, ICube, University of Strasbourg, France.
- **Base data:** 45 of the 50 videos come from Cholec80, 5 from the provider's in-house Cholec120.
- **Access:** on request, through the form linked from
  [the official repository](https://github.com/CAMMA-public/cholect50). CAMMA released the archive to
  the project owner by e-mail; the one-time password is not recorded anywhere in git.
- **Archive:** `CholecT50.zip`, sha256
  `57cf20784722f034accc7016136deb62340731bd39d594ac52be3da447ceae80`. It is read through
  `osv/datasets/cholect50.py`, which takes its path from `CHOLECT50_RAW_ZIP`.

## 2. License & Redistribution Constraints

- **License:** CC BY-NC-SA 4.0.
- **Commercial use:** not permitted. Accepted for OSV by
  [ADR 0002](../adr/0002-accepting-noncommercial-datasets.md).
- **Redistribution and added annotations:** allowed under the same licence, citing the papers above.
  Masks that OSV draws on these frames inherit CC BY-NC-SA 4.0, whatever licence the rest of the
  project has.

## 3. Modality & Clinical Scope

- **Modality:** 2D RGB laparoscopic frames sampled at 1 fps, one JSON label file per video.
- **Procedure:** laparoscopic cholecystectomy.
- **Size:** 50 videos, 100,863 frames, from 740 (VID78) to 3,946 (VID31) per video.
- **Resolution:** 854×480 in 47 videos. **VID78, VID79 and VID80 are 1920×1080** (first, middle and
  last frame of every video checked), although the official format page gives 854×480 for all.
- **Labels, per frame:** action triplets ⟨instrument, verb, target⟩ and the surgical phase: 100
  triplet classes, 6 instruments, 10 verbs, 15 targets and 7 phases; 150,927 triplet instances.
- **No masks and no boxes.** There is no pixel annotation. The official page lists instrument boxes
  for 5 videos, but every box field in this archive is empty.

Frames in which each instrument is labelled:

| Instrument | train | val | test | videos |
|---|---:|---:|---:|---:|
| grasper | 49,154 | 4,384 | 15,503 | 50 |
| hook | 38,022 | 3,733 | 11,011 | 50 |
| bipolar | 4,878 | 336 | 1,452 | 47 |
| irrigator | 3,031 | 429 | 1,497 | 36 |
| clipper | 2,494 | 242 | 693 | 50 |
| scissors | 1,555 | 122 | 457 | 50 |

No instrument is labelled in 11,061 frames.

## 4. De-identification / PHI Audit Results

- Published de-identified by the provider, which states that frames showing the outside of the body
  are blacked out.
- The OSV platform ran its own scan on the same archive: metadata stripped, OCR on every frame, and
  frames with detected text left out there.
- `osv/datasets/cholect50.py` reads the original archive and does **not** repeat that scan. No
  `osv.deid` report for this archive is recorded in this repository, so `osv/deid` remains the gate
  for anything published from OSV.

## 5. Known Biases & Demographic/Hardware Limitations

- **One city, one procedure.** All videos were recorded in Strasbourg. Nothing here shows how a model
  behaves with other hospitals, scopes or operations. The label files hold no patient demographics.
- **Strong imbalance.** The grasper is labelled in 68 % of frames and the hook in 52 %; scissors in 2 %.
  Report results per class, not only the average.
- **Rare classes and the split.** The target `adhesion` occurs in train only (228 frames), and
  `cystic_pedicle` never occurs in val. Four of the 100 triplet classes have fewer than 10 instances
  in the whole dataset. Do not quote a score for a class its split does not contain.
- **Presence, not position.** A label says that an instrument is in the frame, not where it is.
- **Neighbouring frames are nearly the same.** 100,863 frames are 50 operations, so the sample size
  for any claim about generalisation is 50.
- **Real smoke, glare and black frames are included.** See the [smoke card](smoke-m5.md) for how M5
  filters them.
- **A spelling to expect:** the second phase is called `carlot-triangle-dissection` in the files.

**Not suitable for:** training or testing segmentation without new masks; commercial products;
any conclusion about clinical safety; comparison between hospitals.

## 6. Patient Splitting Methodology

One video is one operation, so the split is by whole video (R-08). OSV uses the official `cholect50`
variant from the Rendezvous paper, copied into the manifest. The code stops on a video that the table
does not place.

| Split | Videos | Frames |
|---|---:|---:|
| train | 35 | 72,815 |
| val | 5 | 6,797 |
| test | 10 | 21,251 |

### Overlap with other datasets: read before combining

Video numbers are shared across the CAMMA datasets, and CholecSeg8k is drawn from Cholec80 too.
**The official splits do not agree with each other.**

| CholecSeg8k split in OSV | Also in CholecT50 | Not in CholecT50 |
|---|---|---|
| train | 01, 25, 26, 27, 35, 43, 48 (train); 12 (val) | 20, 28, 37, 55 |
| val | none | 09, 24 |
| test | **18, 52 (both in CholecT50 train)** | 17 |

- A model trained or pre-trained on CholecT50 train has seen the operations of CholecSeg8k **test**
  videos 18 and 52. Leave those two videos out of its training, or do not report that test score.
- Cholec80 shares 45 videos with CholecT50, and its usual split places many of them differently. CAMMA
  lists the overlaps, including Endoscapes, in
  [camma_dataset_overlaps](https://github.com/CAMMA-public/camma_dataset_overlaps).
