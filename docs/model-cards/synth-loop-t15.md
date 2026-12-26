---
license: cc-by-nc-sa-4.0
library_name: pytorch
pipeline_tag: image-segmentation
tags: [medical, surgery, laparoscopy, cholecystectomy, synthetic-data, semantic-segmentation]
---

# DeepLabV3-ResNet50 for cholecystectomy scenes, trained on synthetic frames only (turn 15)

**RESEARCH USE ONLY — NOT FOR CLINICAL USE**

A segmenter of 13 classes for laparoscopic gallbladder removal. All its surgical training frames are rendered; no real surgical frame was used to update its weights. Real validation frames guided the design of the generator. The [experiment page](https://opensurgicalvision.org/experiments/synthetic-loop/) describes the whole series.

## 1. Clinical Disclaimer

`RESEARCH USE ONLY — NOT FOR CLINICAL USE`. The scores below come from two videos and say nothing about safety or usefulness in an operation. Do not show the output to a surgeon during surgery.

## 2. Model Description & Architecture

- **Architecture:** torchvision `deeplabv3_resnet50` with an auxiliary head, 42.0 M parameters.
- **Starting weights:** torchvision `DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1`; the last layer of both heads was replaced.
- **Files:** three checkpoints that differ only in the training seed: `seed1337`, `seed1338` and `seed1339`.
- **Input:** RGB, 854×480, scaled to 0–1 and normalised with the ImageNet mean and standard deviation.
- **Output:** one of 13 classes per pixel, in this order: background, abdominal wall, liver, GI tract, fat, grasper, connective tissue, blood, cystic duct, L-hook, gallbladder, hepatic vein, liver ligament.

```python
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torchvision.models.segmentation import deeplabv3_resnet50

model = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=13, aux_loss=True)
path = hf_hub_download("opensurgicalvision/deeplabv3-resnet50-cholec-synth-t15", "seed1337.safetensors")
model.load_state_dict(load_file(path))
model.eval()

# image: float tensor, 3×480×854, RGB in 0..1
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
with torch.no_grad():
    classes = model(((image - mean) / std)[None])["out"].argmax(1)[0]
```

## 3. Training Data & Licensing Inheritance

- **Training frames:** scenes rendered in Blender by the project's generator. The anatomy comes from the CT label volumes of 20 subjects of the [TotalSegmentator dataset](https://zenodo.org/records/10047292) (CC BY 4.0). Four other subjects were used to choose the epoch.
- **Real data:** tissue colours were calibrated on statistics of CholecSeg8k training frames, and changes to the generator were kept or rejected by their score on CholecSeg8k validation videos.
- **Licence:** CC BY-NC-SA 4.0, for non-commercial use. It follows [CholecSeg8k](https://arxiv.org/abs/2012.12453), whose frames guided the generator.
- This is not the model of [osv_synth_v1](https://opensurgicalvision.org/contribute/colab/), which holds the frames of turn 13.

## 4. Quantitative Evaluation

Real CholecSeg8k validation frames: videos 09 and 24, 1,200 frames. Tissue mIoU is the mean IoU of the seven classes below.

| Class | Seed 1337 | Seed 1338 | Seed 1339 | Mean |
|---|---:|---:|---:|---:|
| Abdominal wall | 0.373 | 0.468 | 0.294 | 0.378 |
| Liver | 0.529 | 0.552 | 0.521 | 0.534 |
| GI tract | 0.743 | 0.705 | 0.705 | 0.718 |
| Fat | 0.742 | 0.704 | 0.640 | 0.695 |
| Grasper | 0.655 | 0.535 | 0.595 | 0.595 |
| Gallbladder | 0.311 | 0.285 | 0.232 | 0.276 |
| Liver ligament | 0.501 | 0.305 | 0.410 | 0.405 |
| **Tissue mIoU** | 0.551 | 0.508 | 0.485 | **0.514** |

- **Three more seeds did worse.** The same data and recipe with seeds 1340, 1341 and 1342 gave 0.376, 0.463 and 0.536. Over all six seeds the mean is **0.486**, a fairer estimate than the 0.514 of the three published here.
- **Real labels are still better.** The same architecture trained on real CholecSeg8k frames reaches 0.636 (one seed).
- **These are development scores, so they are optimistic.** The series chose its changes on these two videos. The test videos have not been used.
- **What the metric does not see:** connective tissue, blood, cystic duct, L-hook and hepatic vein do not occur in these frames, so their quality is unknown. The models put 0.25–0.35 % of labelled pixels into these classes.
- **Latency** has not been measured.

## 5. Robustness / Edge-Case Breakdown

Not measured for smoke, glare, blood or defocus. Known weak points:
- the gallbladder is often taken for fat or liver;
- large bright surfaces (abdominal wall, liver) are far behind a model trained on real frames;
- results vary strongly between seeds.

Both validation videos come from one hospital in Strasbourg. Performance elsewhere is unknown.

## 6. Intended & Prohibited Uses

- **Intended:** research on synthetic data and domain shift; a starting point for training; a baseline to compare with.
- **Prohibited:** diagnosis, surgical decisions, patient care or guidance of any device; commercial use.
