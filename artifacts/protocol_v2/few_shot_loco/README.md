# Five-Centre LOCO Patch-Level Few-Shot Evaluation (Protocol B)

- **Protocol:** `five_centre_loco_few_shot` (separate from Protocol A fixed-split 54-run pilot and official WILDS split)
- **Runs completed:** 270 / 270
- **Predictions verified:** 64800 / 64800
- **Status:** `completed`
- **Manifest SHA-256:** `532de5ed713f082024746417db553c0323e3806234fa1263f815ed7754f83789`
- **Git commit:** `c7acd7bfb4307c9e4bd31d20f9674cd3df9d4dfd`
- **Command:** `python -m ml.experiments.few_shot_loco --include-conch`

## Aggregate Macro-Accuracy Summary (5 Held-Out Centres)

| Encoder | K | Macro Acc | SD (Centres) | Mean Seed SD | Macro AUROC | Worst Centre | Gap |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Phikon | 1 | 49.6% | 4.8 pp | 7.3 pp | 0.474 | C4 (44.6%) | 11.7 pp |
| Phikon | 2 | 75.7% | 4.0 pp | 9.7 pp | 0.876 | C4 (68.6%) | 11.8 pp |
| Phikon | 4 | 74.3% | 4.4 pp | 12.5 pp | 0.946 | C1 (68.2%) | 12.5 pp |
| Phikon | 8 | 90.4% | 3.0 pp | 3.5 pp | 0.975 | C2 (86.5%) | 7.8 pp |
| Phikon | 16 | 92.6% | 3.7 pp | 1.3 pp | 0.990 | C1 (85.8%) | 10.6 pp |
| Phikon | 32 | 94.2% | 2.2 pp | 2.2 pp | 0.993 | C1 (91.1%) | 6.5 pp |
| ResNet-50 (ImageNet) | 1 | 49.4% | 5.2 pp | 7.4 pp | 0.509 | C3 (41.5%) | 14.7 pp |
| ResNet-50 (ImageNet) | 2 | 52.2% | 4.2 pp | 9.3 pp | 0.510 | C3 (44.4%) | 12.5 pp |
| ResNet-50 (ImageNet) | 4 | 61.1% | 4.7 pp | 4.7 pp | 0.619 | C1 (54.4%) | 13.6 pp |
| ResNet-50 (ImageNet) | 8 | 69.0% | 5.4 pp | 4.5 pp | 0.708 | C1 (62.1%) | 16.4 pp |
| ResNet-50 (ImageNet) | 16 | 75.2% | 5.1 pp | 2.7 pp | 0.794 | C1 (66.2%) | 15.6 pp |
| ResNet-50 (ImageNet) | 32 | 81.2% | 5.7 pp | 3.2 pp | 0.872 | C1 (71.2%) | 16.4 pp |
| DenseNet-121 (ImageNet) | 1 | 55.9% | 3.9 pp | 8.9 pp | 0.553 | C4 (51.5%) | 9.7 pp |
| DenseNet-121 (ImageNet) | 2 | 61.1% | 5.5 pp | 8.3 pp | 0.620 | C4 (55.0%) | 13.5 pp |
| DenseNet-121 (ImageNet) | 4 | 75.7% | 5.9 pp | 4.9 pp | 0.858 | C1 (67.4%) | 14.2 pp |
| DenseNet-121 (ImageNet) | 8 | 82.1% | 7.4 pp | 3.3 pp | 0.913 | C1 (70.8%) | 19.9 pp |
| DenseNet-121 (ImageNet) | 16 | 84.5% | 6.6 pp | 2.0 pp | 0.931 | C1 (74.6%) | 16.8 pp |
| DenseNet-121 (ImageNet) | 32 | 86.0% | 5.1 pp | 2.6 pp | 0.935 | C1 (79.3%) | 11.7 pp |

## Note on Slide-Level Learning
This evaluation operates strictly at **patch level**. All 50 sampled pilot slides contain annotated tumour cells (0 negative slides), so binary whole-slide few-shot evaluation remains withheld.
