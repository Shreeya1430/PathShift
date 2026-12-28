# Five-Centre LOCO Patch-Level Few-Shot Evaluation (Protocol B)

- **Protocol:** `five_centre_loco_few_shot_conch_supplementary` (separate from Protocol A fixed-split 54-run pilot and official WILDS split)
- **Runs completed:** 90 / 90
- **Predictions verified:** 21600 / 21600
- **Status:** `completed`
- **Manifest SHA-256:** `532de5ed713f082024746417db553c0323e3806234fa1263f815ed7754f83789`
- **Git commit:** `c7acd7bfb4307c9e4bd31d20f9674cd3df9d4dfd`
- **Command:** `python -m ml.experiments.few_shot_loco --include-conch`

## Aggregate Macro-Accuracy Summary (5 Held-Out Centres)

| Encoder | K | Macro Acc | SD (Centres) | Mean Seed SD | Macro AUROC | Worst Centre | Gap |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| CONCH | 1 | 59.5% | 2.3 pp | 10.3 pp | 0.697 | C3 (56.7%) | 6.0 pp |
| CONCH | 2 | 79.3% | 6.8 pp | 6.5 pp | 0.906 | C1 (72.1%) | 19.4 pp |
| CONCH | 4 | 83.9% | 4.7 pp | 5.7 pp | 0.921 | C1 (79.0%) | 13.6 pp |
| CONCH | 8 | 87.8% | 4.7 pp | 4.1 pp | 0.946 | C2 (81.7%) | 11.8 pp |
| CONCH | 16 | 91.0% | 3.6 pp | 2.1 pp | 0.968 | C2 (85.1%) | 10.7 pp |
| CONCH | 32 | 91.9% | 2.5 pp | 1.7 pp | 0.969 | C2 (88.1%) | 7.6 pp |

## Note on Slide-Level Learning
This evaluation operates strictly at **patch level**. All 50 sampled pilot slides contain annotated tumour cells (0 negative slides), so binary whole-slide few-shot evaluation remains withheld.
