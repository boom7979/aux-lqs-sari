# Dataset and training settings

## Dataset preparation and evaluation

### AI-TOD-V2

Obtain images and revised annotations from the [official project](https://chasel-tsui.github.io/AI-TOD-v2/). The benchmark contains 28,036 images and 752,745 instances across eight categories: 11,214 training, 2,804 validation, and 14,018 test images. Merge training and validation into 14,018 trainval images for training; evaluate on the test split, following [DQ-DETR's dataset description](https://arxiv.org/html/2404.03507v3#S4.SS1).

Use [cocoapi-aitod at 44a230ae5197cb89bf9e5e62f313cac3ad30c7af](https://github.com/jwwangchn/cocoapi-aitod/tree/44a230ae5197cb89bf9e5e62f313cac3ad30c7af), subdirectory `aitodpycocotools`, with AI-TOD area bins and `maxDets=1500`.

### VisDrone

Obtain the detection dataset from the [official project](https://github.com/VisDrone/VisDrone-Dataset). Train on 6,471 images and evaluate on 548 validation images with ten detection categories. For the training annotation conversion, retain categories 1–10, discard ignored/other entries (categories 0 and 11) and entries with nonpositive annotation scores, clip boxes to image bounds, and remove invalid boxes. The retained training/validation target counts are 343,204 and 38,759.

Evaluation uses the **original TXT annotations**, including ignored regions, with the [official VisDrone2018-DET MATLAB toolkit](https://github.com/VisDrone/VisDrone2018-DET-toolkit) executed in Octave. Retain at most 500 scored detections globally per image. Apply the toolkit's ignored-region handling, image-count-weighted class AP aggregation, and precision–recall integration. Do not substitute filtered training annotations or ordinary COCO evaluation for this protocol.

AI-TOD-V2 is the main external-comparison benchmark. VisDrone provides a separately trained evaluation of the incremental configurations under another image distribution. Its values use the toolkit above rather than a mixture of unaligned published evaluation protocols.

## Shared training settings

| Setting | Value |
| --- | --- |
| Backbone | ResNet-50 |
| Feature levels / hidden dimension | 5 / 256 |
| Encoder / decoder layers | 6 / 6 |
| Training epochs | 24 |
| GPU | One NVIDIA GeForce RTX 4090, 24 GB |
| Microbatch / gradient accumulation | 1 / 3 |
| Optimizer | AdamW |
| Main / backbone learning rates | 1e-4 / 1e-5 |
| Scheduler milestones | 13 and 23 |
| Weight decay / gradient clipping | 1e-4 / 0.1 |
| Training resize | Discrete short-side targets from 480 to 800 pixels; long side capped at 1333 |
| Mixed precision | AMP |
| Inherited query-budget rule | 300, 500, 900, 1500 |
| Spatial loss weights | 0.1 each for center, dimension, offset |
| Focal alpha / gamma | 0.25 / 2 |
| LQS category / center weights | 0.5 / 0.5 |
| SARI prior bounds / blend | [0.01, 0.15] / 0.5 |
| Added learnable parameters | 396,037 in Aux; none in LQS or SARI |

The query-budget rule is inherited; different trained configurations may predict different counts for an image. It does not imply identical per-image K across independently trained models.

## Initialization and software

AI-TOD-V2 configurations initialize matching parameters from the pretrained weights used by the official DQ-DETR implementation, with newly added spatial heads initialized separately.

VisDrone configurations load matching parameters from the same existing pretrained checkpoint, share initialization values for the remaining common parameters, and initialize new spatial-head parameters separately. The reported VisDrone environment uses PyTorch 2.4.0 and CUDA 12.4. Exact checkpoint download links and hashes for the reported runs are not included in this repository.

## Integration and artifacts

The files in `configs/` define `variant`, `hidden_dim`, and `spatial_loss_weights`; they are module configurations, not complete detector training configurations. Register the adapter before creating the optimizer and add its loss weights to the detector criterion. Follow [the integration guide](INTEGRATION.md) for the required hooks.

The public repository contains standalone modules, synthetic tests, interface examples, and reported result tables. Full detector training, CUDA operators, datasets, and trained model checkpoints are external. For a new detector run, record the detector revision, checkpoint identity, annotation version, preprocessing, evaluator settings, and random seed alongside the module configuration.
