# CAMELYON17 research setup

Run commands in PowerShell from the repository root. The research dataset and model weights stay local.

## Whole slides

Check progress without starting a second downloader.

```powershell
.venv/Scripts/python.exe -m ml.data.slide_progress
Get-Content data/camelyon17/download.log -Tail 5
```

The existing downloader validates byte ranges, resumes .part files and compares MD5 to the published inventory before renaming each slide. With full WILDS extracted, it checks for 51 GiB plus 64 MiB free before each request. If it stops for space, do not lower this reserve. Only after the previous downloader has exited, resume the same cohort with `.venv/Scripts/python.exe -u -m ml.data.acquire slides`. Do not regenerate cohort.csv.

## Full patch experiments

```powershell
$env:MD6_WILDS_DIR = (Resolve-Path data/wilds_full).Path
.venv/Scripts/python.exe -m ml.data.prepare_wilds
```

The experiment loader reads the original metadata directly. The audit generates a separate index under artifacts/protocol_v2/wilds/audit. Never join the pilot and official corpus on image ID alone. File existence and nonzero size are checked for all patches. Full pixel decoding is sampled by slide, label and partition. Training and ID validation share slides by protocol. Keep test centre 2 and OOD validation centre 1 separate. LOCO results are a distinct analysis. In cross-dataset experiments exclude held-out WSI patients from all supervised fitting and stain references. The overlap flag alone does not perform this exclusion.

Use a separate shell for pilot work or clear the variable with `Remove-Item Env:MD6_WILDS_DIR`. Check the projected disk budget before extracting features. A single float32 2048-dimensional matrix takes about 3.48 GiB before temporary files or checkpoints.

## Model access

1. Verify your university address and set it as primary in [Hugging Face settings](https://huggingface.co/settings/account).
2. Review the separate conditions on [UNI](https://huggingface.co/MahmoodLab/UNI) and [CONCH](https://huggingface.co/MahmoodLab/CONCH). Use accurate identity and affiliation information. Only agree if the research and release plans comply.
3. Suggested research description if accurate

> I am conducting a non-commercial university capstone on few-shot lymph-node tumour detection across five CAMELYON17 centres. I plan to compare frozen pathology encoders and ImageNet baselines under stain variation, using official WILDS patch splits and patient-separated whole-slide experiments. I will follow the model-specific licences and will not redistribute gated weights.

4. After approval use a [read token](https://huggingface.co/settings/tokens) for the approved repositories. Enter it only at the local hidden prompt, never in source code or chat.

```powershell
.venv/Scripts/hf.exe auth login
.venv/Scripts/python.exe -m ml.models.check_access
```

Decline Git credential storage if only downloading weights. Access to each model is independent. CONCH also requires its [official library](https://github.com/mahmoodlab/CONCH). Verify code, dependency versions and release terms before model extraction or publication.

## Resumable full raw features

From the repository root, after the official audit, use the following commands to resume only if the existing worker has stopped.

```powershell
$env:MD6_WILDS_DIR=(Resolve-Path data/wilds_full).Path
$env:OMP_NUM_THREADS='3'
$env:MKL_NUM_THREADS='3'
.venv/Scripts/python.exe -u -m ml.experiments.full_raw
```

The initial background run logs to artifacts/protocol_v2/wilds/full_raw.log and full_raw.err. Check features/raw_fp16_v1/progress.json under that directory for committed rows per model and maximum relative L2 rounding errors. The worker locks its output, verifies checkpoint checksums before resuming and discards uncommitted tails. Check timestamps and logs for liveness because a stopped worker can leave a running checkpoint.

Each eight-patch batch goes to three frozen evaluation-mode models without labels, cohort-fitted preprocessing or augmentation. Inputs use each pretrained model's standard transforms. Float32 outputs are stored as little-endian float16, checked for finite values and at most 0.001 relative L2 error per vector. Budget includes the unfinished cohort and matrices, with a projected floor of 52 GiB. The job exits before writing the next batch if the budget fails. Other applications can change disk usage independently.

The experiment loader accepts only complete matrices with matching dataset, model and checksum and converts them back to float32. Rounding is irreversible. Report this storage choice. Fit scalers, classifiers and stain references only inside the appropriate training fold. Do not use full patch features to train on patients held out for whole-slide evaluation.

## UNI and CONCH private local checkpoints

Official MahmoodLab CONCH 0.1.0 source at commit 141cc09c7d4ff33d8eda562bd75169b457f71a62 was installed under .gated/packages, outside the running baseline environment. The private .gated directory is excluded from version control. Do not publish model files. The original checkpoints are stored in lossless byte-shuffled zlib blocks of 8 MiB each, with exact source SHA-256 values pinned in ml/models/gated_store.py. Download progress goes to .gated/download.log. Existing blocks are reused on restart. The downloader accounts for unfinished slides and raw feature bytes before every write, preserving 52 GiB plus 48 MiB. If a verified source changes, do not mix releases.

From the project root, only when the associated worker has stopped, resume with

```powershell
.venv/Scripts/python.exe -u -m ml.models.gated_store CONCH UNI
.venv/Scripts/python.exe -u -m ml.models.gated_test CONCH
.venv/Scripts/python.exe -u -m ml.models.gated_test UNI
```

The sample runner checks the original checkpoint checksum and loads the visual parameters strictly before testing two official WILDS training patches outside the planned whole-slide patients. It uses the unprojected CONCH image features and UNI token features. Verified reports appear under .gated/<model>/sample_test.json. No report is written by --dry, which checks only model construction and transforms. Background test workers use --wait and time out after 48 hours. Keep the active baseline extractor source unchanged to maintain its resume identity. The gated loader is separate from the baseline code, and these tests do not launch a full gated extraction.
