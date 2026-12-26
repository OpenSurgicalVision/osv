# Model Cards

Model documentation for all baseline and released checkpoints, published to the
[OpenSurgicalVision org on Hugging Face](https://huggingface.co/opensurgicalvision). The org is
reserved; no checkpoint has been released yet, and none will be until it has a Model Card
covering every section below plus the mandatory `RESEARCH USE ONLY — NOT FOR CLINICAL USE`
disclaimer (R-03).

Mandatory sections:
1. **Clinical Disclaimer:** `RESEARCH USE ONLY — NOT FOR CLINICAL USE`
2. Model Description & Architecture
3. Training Data & Licensing Inheritance
4. Quantitative Evaluation (mIoU, Dice, Latency p95)
5. Robustness / Edge-Case Breakdown (smoke, glare, blood)
6. Intended & Prohibited Uses

Cards:
- [M5 surgical desmoking baselines](m5-desmoke.md): residual U-Net, Pix2Pix, SRGAN. Not released (INCOMPLETE under R-25).
- [M1 instrument segmentation, synthetic against real labels](m1-synthetic.md): DeepLabV3-ResNet50, RFC 0001 arms A, B and C. Not released; H1 rejected.
- [Cholecystectomy scenes, synthetic frames only, turn 15](synth-loop-t15.md): DeepLabV3-ResNet50. Prepared, not released yet.

## How to release

1. Write the card here and describe the release in `releases/<name>.yaml`: repository, licence, checkpoints and their sha256.
2. Pack it: `uv run --with safetensors scripts/release_hf.py build releases/<name>.yaml --weights-root <dir> --out <dir>`. It stops if a hash, the licence, the disclaimer or a section is wrong.
3. A person runs the upload command it prints. The tool never uploads.
4. Check the result with `scripts/release_hf.py verify <folder>`. `scripts/release_hf.py status` lists what is described but not published.
