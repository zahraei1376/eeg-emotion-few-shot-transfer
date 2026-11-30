# Few-shot EEG emotion recognition across datasets

Can a model trained on only some emotion classes in a source EEG dataset recognize both shared and unseen emotions in a target dataset when given one or two labeled trials per new class?

| Stage | Experiment | Status |
| --- | --- | --- |
| 1 | Supervised classification within one dataset | Implemented |
| 2 | Introduce a new emotion within one dataset | Planned |
| 3 | Transfer across datasets with shared classes and no labeled target support | Planned |
| 4 | Transfer across datasets with shared and new classes | Planned |

## Stage 1

This baseline uses SEED-VII with neutral, sad, fear, and happy stimulus labels. It uses 44 trials for each of 20 participants. We reuse the pilot's unsmoothed differential entropy (DE) features and apply multinomial logistic regression with fixed settings and no support set.

The trial-wise feature preparation applies a common average reference across 62 EEG channels, five band-pass filters, and Gaussian DE over complete, nonoverlapping four-second windows. It averages the window vectors to make one 310-value vector per trial. See [the configuration](experiments/01_within_dataset/config.yaml) and [feature preparation](experiments/01_within_dataset/prepare_seed_vii.py) for the settings.

Five folds each train on 16 participants and test on four different participants. Each person's sessions and trials stay together, and each trial receives one held-out prediction. The scaler is fitted only on each fold's training participants. The same clips are presented to different participants, so this protocol measures generalization to new people exposed to familiar stimuli.

### Setup and run on Windows

Run these commands in the repository root with Python 3.11 installed. Calling the environment's Python directly avoids needing to activate it in PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Obtain [SEED-VII from the dataset authors](https://bcmi.sjtu.edu.cn/home/seed/seed-vii.html). Place the `EEG_preprocessed` folder and `emotion_label_and_stimuli_order.xlsx` in `data/SEED-VII`, or pass the dataset's existing local path. Keep the dataset outside Git.

```powershell
.\.venv\Scripts\python.exe experiments/01_within_dataset/prepare_seed_vii.py --dataset data/SEED-VII --output data/seed_vii_trials.npz
.\.venv\Scripts\python.exe experiments/01_within_dataset/run.py --input data/seed_vii_trials.npz --output outputs/01_within_dataset
```

If you have the previous project's `pilot/common_de_results/prepared/trial_features.npz`, pass its path to `--input` and skip feature preparation. The runner reads the `target_*` arrays, which represent SEED-VII in that file.

The runner writes a `summary.json` with aggregate metrics, class recall, a confusion matrix, fold membership and input SHA-256. It also writes `predictions.csv` with one row per trial. Both are saved in the local output directory.

### Baseline result

The pilot feature archive gave **41.09% balanced accuracy** and **41.36% accuracy** on 880 held-out trial predictions. Balanced accuracy averages the four class recalls equally. A uniform four-class guess has an expected balanced accuracy of 25%.

| Metric | Score |
| --- | ---: |
| Neutral recall | 38.13% |
| Sad recall | 34.58% |
| Fear recall | 44.58% |
| Happy recall | 47.08% |
