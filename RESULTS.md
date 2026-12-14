# Reported detection results

The following tables report detector experiments for the four module configurations. Standalone module tests check tensor operations separately. Each row represents one reported result, not a mean over training runs. Metric values are percentages; differences are percentage points. [results.json](results.json) contains the same values under a separate dataset entry in schema version 2.

## AI-TOD-V2: trainval → test

### Detection precision

| Method | AP | AP50 | AP75 | APvt | APtiny | APsmall | APmedium |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DQ-DETR baseline | 29.2328 | 64.9573 | 22.5241 | 15.6701 | 29.5894 | 36.4798 | 46.6243 |
| Baseline + Aux | 29.7106 | 65.2355 | 22.8469 | 15.8521 | 29.8803 | 36.5378 | 46.6802 |
| Baseline + Aux + LQS | 30.1152 | 65.6582 | 23.0238 | 15.9035 | 30.1543 | 36.5359 | 46.7205 |
| Baseline + Aux + LQS + SARI | 30.3105 | 65.8566 | 23.1581 | 15.9854 | 30.1621 | 36.5566 | 46.7352 |

### Detection recall

| Method | AR1500 | ARvt |
| --- | ---: | ---: |
| DQ-DETR baseline | 45.2475 | 25.2169 |
| Baseline + Aux | 45.5951 | 25.3125 |
| Baseline + Aux + LQS | 45.9128 | 26.2851 |
| Baseline + Aux + LQS + SARI | 46.1054 | 27.9235 |

AP averages detection precision over IoU thresholds 0.50:0.05:0.95; AP50 and AP75 use a single threshold. Evaluation uses `cocoapi-aitod` with `maxDets=1500`. APvt, APtiny, APsmall, and APmedium use nominal squared-pixel area ranges [0,64], [64,256], [256,1024], and [1024,10000000000]; boundary handling follows the evaluator. AR1500 and ARvt use the same IoU sweep and maximum detection count. These metric averages are unrelated to averaging multiple training runs.

## VisDrone: train → validation

| Method | AP | AP50 | AP75 |
| --- | ---: | ---: | ---: |
| DQ-DETR baseline | 36.8229 | 62.8905 | 36.6791 |
| Baseline + Aux | 37.3209 | 63.4549 | 37.4011 |
| Baseline + Aux + LQS | 37.7684 | 63.6852 | 38.1752 |
| Baseline + Aux + LQS + SARI | 38.1013 | 63.8547 | 38.3524 |

Evaluation uses the official VisDrone2018-DET MATLAB toolkit in Octave with at most 500 detections per image and the original TXT annotations, including ignored regions. AP averages over IoU thresholds 0.50:0.05:0.95. The toolkit weights class AP by the number of images containing that class and integrates the precision–recall curve using its VOC-style rule. These results should not be combined with COCO-style VisDrone results without aligning the conversion and evaluator.

## Incremental differences

| Increment | AI-TOD-V2 AP | AI-TOD-V2 AR1500 | AI-TOD-V2 ARvt | VisDrone AP |
| --- | ---: | ---: | ---: | ---: |
| Aux − baseline | +0.4778 | +0.3476 | +0.0956 | +0.4980 |
| Aux + LQS − Aux | +0.4046 | +0.3177 | +0.9726 | +0.4475 |
| Full − Aux + LQS | +0.1953 | +0.1926 | +1.6384 | +0.3329 |
| Full − baseline | +1.0777 | +0.8579 | +2.7066 | +1.2784 |

On AI-TOD-V2, the full method improves all listed metrics over the reproduced baseline. Very-tiny-object gains are larger in recall than precision: +2.7066 ARvt versus +0.3153 APvt. APsmall changes from 36.5378 to 36.5359 at the LQS stage; individual size-specific metrics do not all increase monotonically.

The four configurations share the settings in [reproduction guidance](docs/REPRODUCIBILITY.md). The original DQ-DETR publication's 30.2 AP is an external result, separate from the 29.2328 AP reproduced baseline used for these increments. The VisDrone experiment trains each configuration on VisDrone rather than testing an AI-TOD-V2-trained model without adaptation.
