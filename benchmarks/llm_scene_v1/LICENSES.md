# llm_scene_v1: where the parts of the kit come from

> RESEARCH USE ONLY - NOT FOR CLINICAL USE. Version 1.

| part | made from | licence |
|---|---|---|
| `kit/anatomy/` | organ surfaces made from the segmentations of the [TotalSegmentator dataset](https://doi.org/10.5281/zenodo.10047292), version 2.0.1 (Wasserthal et al., 2023); meshes cleaned, thinned and given landmarks by us | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `kit/reference.json` | colour and size averages over the training videos of [CholecSeg8k](https://arxiv.org/abs/2012.12453) (Hong et al., 2020); no image, no single frame | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), not for commercial use |
| the texts, `bench.py`, `check.py`, `score.py`, `ballot.py` and the other files | this project | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| results: films, images and masks | the entries' programs, from the organ surfaces above and with colours set by `reference.json` | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |

The patients of the dataset are anonymous; its subject numbers are kept so that the source can be found.
