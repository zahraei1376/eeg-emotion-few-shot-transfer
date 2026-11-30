# FACED → SEED-VII with surprise as a new class

FACED supplies neutral, sadness, and fear stimulus trials. SEED-VII supplies the three shared classes and surprise. The model uses a source-only scaler and source class means. Each target participant receives a fourth class mean from one or two of their own labeled surprise trials. Both support candidates are removed from query for both budgets. The zero-support baseline uses the same shared query trials and returns predictions in only the three shared classes.

The audited pilot folders provide 123 FACED participant archives and a 15-participant SEED-VII archive for the shared classes. Both archives use 30 electrodes in the same fixed order, 200 Hz signals, common average referencing after channel selection, and five Gaussian DE features from each complete four-second window. The trial vector is the window mean. FACED BDF files are resampled from their header rates, which differ across recordings. The two releases can still differ in acquisition and upstream preprocessing.

With Python 3.11 and repository dependencies available, run from the repository root. Replace the two path placeholders with local paths.

```powershell
.\.venv\Scripts\python.exe experiments/faced_to_seed_vii/run.py --pilot "PATH_TO_PREVIOUS_PILOT" --output outputs/faced_to_seed_vii/provisional
.\.venv\Scripts\python.exe experiments/faced_to_seed_vii/run.py --pilot "PATH_TO_PREVIOUS_PILOT" --seed-vii "PATH_TO_SEED_VII" --output outputs/faced_to_seed_vii/full
```

The first command is a provisional three-class baseline on the already aligned SEED-VII subset. The second expects the earlier project's `EEG_preprocessed/1.mat` through `20.mat`, `Channel Order.xlsx`, and `emotion_label_and_stimuli_order.xlsx`. After matching channel names, it re-extracts one trial for each participant and shared class covered by the archive to verify compatibility. It reuses the aligned shared features only after that check, extracts all remaining target features, and runs the three- and four-class conditions on the full target cohort. If interrupted, rerun the same command with the same output path to reuse completed per-participant extractions.

The output records the feature protocol and input provenance in `input_audit.json`, metrics in `summary.json`, shared-class predictions in `baseline_predictions.csv`, and the paired support and query IDs in `episodes.csv` for a full run.

## Full run

The source model used 1,230 FACED trials from 123 participants. The target has 880 trials from 20 participants. We verified all 45 re-extracted shared-class probes against the old archive exactly, reused 480 shared trial vectors and extracted 400 other vectors directly, including all 240 surprise trials.

| Condition | Balanced accuracy | Shared macro recall | Surprise recall |
| --- | ---: | ---: | ---: |
| Three shared classes, no support | 34.58% | 34.58% | — |
| Four classes, 1 shot | 28.00% | 11.27% | 78.17% |
| Four classes, 2 shots | 28.28% | 7.98% | 89.20% |

The shared-only run scored 640 trials. The four-class runs use the same 42 query trials per pair, comprising 32 shared trials and 10 surprise trials. There are 20 pairs per participant, with 400 pairs total. The 1-shot and 2-shot recalls use participant means. The second shot raised surprise recall by 11.03 percentage points, while the fraction of shared trials predicted as surprise rose from 66.43% to 77.19%. The shared-only result evaluates a three-class task, so it is not a four-class baseline.
