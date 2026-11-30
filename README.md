# Few-shot EEG emotion recognition across datasets

Can a model trained on only some emotion classes in a source EEG dataset recognize both shared and unseen emotions in a target dataset when given one or two labeled trials per new class?

| Stage | Experiment | Status |
| --- | --- | --- |
| 1 | Supervised classification within one dataset | Implemented |
| 2 | Introduce a new emotion within one dataset | Implemented |
| 3 | Transfer across datasets with shared classes and no labeled target support | Implemented |
| 4 | Transfer across datasets with shared and new classes | Implemented |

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

## Stage 2

We hold out **fear** from initial training and use the same SEED-VII features and five participant folds as in Stage 1. The model uses the training participants' neutral, sad, and happy trials to fit a scaler and calculate one mean vector per class. For each test participant, one or two labeled fear trials from that participant supply the fear mean vector. The model predicts the class whose vector has the smallest Euclidean distance. This prototype classifier can add a class directly; the Stage 1 result uses logistic regression and is a separate supervised reference.

For each participant we sample 20 ordered pairs of distinct fear trials with a fixed seed. The one-shot model uses the first trial and the two-shot model uses both. Both trials are reserved in both conditions, so each pair uses exactly the same 42 query trials (32 shared and 10 fear). We average episode scores within each person and then average across the 20 participants.

```powershell
.\.venv\Scripts\python.exe experiments/02_within_dataset_new_class/run.py --input data/seed_vii_trials.npz --output outputs/02_within_dataset_new_class
```

The same pilot NPZ accepted by Stage 1 also works here. The runner saves fold and participant results in `summary.json` and the paired support and query trial IDs in `episodes.csv`.

| Metric | 1 shot | 2 shots | Change (pp) |
| --- | ---: | ---: | ---: |
| Balanced accuracy | 30.98% | 30.17% | −0.81 |
| Mean recall of shared classes | 19.04% | 13.39% | −5.66 |
| Fear recall | 66.80% | 80.53% | +13.73 |
| Shared trials predicted as fear | 55.63% | 69.20% | +13.56 |

The additional labeled trial improved fear recall and also increased false fear predictions on shared emotions. This is a descriptive result for one held-out emotion and same-participant support. The 400 paired episodes reuse trials and come from 20 participants.

## Stage 3

We fit the prototype classifier on 640 SEED-VII trials from 20 participants and evaluate it on 810 SEED-IV trials from 15 participants. Both use neutral, sad, and happy. Only SEED-VII training trials fit the scaler and class means. SEED-IV labels are used to select the shared classes for evaluation and to score predictions. There is no target support or target normalization. Fear is reserved for Stage 4, where it will be novel to the trained model.

The pilot archive holds both datasets and can be passed as `--source` on its own. The archive's `target_*` arrays contain SEED-VII and its `source_*` arrays contain SEED-IV, reflecting their roles in the older pilot.

```powershell
.\.venv\Scripts\python.exe experiments/03_cross_dataset_shared_classes/run.py --source "PATH_TO_PILOT_TRIAL_FEATURES.npz" --output outputs/03_cross_dataset_shared_classes
```

For a fresh extraction, prepare the SEED-VII NPZ as in Stage 1. Obtain [SEED-IV from the dataset authors](https://bcmi.sjtu.edu.cn/home/seed/seed-iv.html) and pass the directories for both releases so the SEED-IV preparation script can verify the 62-channel order. It uses the same trial feature extractor as SEED-VII.

```powershell
.\.venv\Scripts\python.exe experiments/03_cross_dataset_shared_classes/prepare_seed_iv.py --dataset data/SEED-IV --seed-vii-dataset data/SEED-VII --output data/seed_iv_trials.npz
.\.venv\Scripts\python.exe experiments/03_cross_dataset_shared_classes/run.py --source data/seed_vii_trials.npz --target data/seed_iv_trials.npz --output outputs/03_cross_dataset_shared_classes
```

| Metric | Score |
| --- | ---: |
| Balanced accuracy | 38.02% |
| Accuracy | 38.02% |
| Neutral recall | 20.00% |
| Sad recall | 70.37% |
| Happy recall | 23.70% |

The target classes are balanced at 270 trials each. The expected balanced accuracy of a uniform three-class guess is 33.33%. This run used the previously prepared features. The pilot verified channel order, with possible upstream processing and physical-unit differences between releases. Clip overlap between the two releases was not audited for this run.

## Stage 4

We reuse the Stage 3 source training code and configuration. The scaler and the neutral, sad, and happy prototypes are fitted only on 640 SEED-VII trials and remain fixed. Fear is novel to this model because all SEED-VII fear trials were excluded before fitting. At test time, one or two labeled SEED-IV fear trials from the person being evaluated supply a fourth prototype. The model then predicts among all four classes.

For each of 15 SEED-IV participants, we draw 20 ordered pairs of distinct fear trials from the three available sessions. Both trials in each pair are reserved before scoring. The one-shot model uses the first trial and the two-shot model uses both. Each condition is tested on the same 70 separate trials, including 54 shared and 16 fear trials. Support and query can come from the same session. Scores are averaged within each participant, then across participants. These 300 paired episodes reuse recordings and represent 15 participants.

```powershell
.\.venv\Scripts\python.exe experiments/04_cross_dataset_new_classes/run.py --source "PATH_TO_PILOT_TRIAL_FEATURES.npz" --output outputs/04_cross_dataset_new_classes
```

For separate feature archives, pass the SEED-VII NPZ to `--source` and the SEED-IV NPZ to `--target`. The runner writes aggregate and participant scores to `summary.json` and pair membership to `episodes.csv`.

| Metric | 1 shot | 2 shots | Change (pp) |
| --- | ---: | ---: | ---: |
| Balanced accuracy over four classes | 28.71% | 27.95% | −0.76 |
| Mean recall of shared classes | 14.61% | 10.33% | −4.28 |
| Fear recall | 71.00% | 80.79% | +9.79 |
| Shared trials predicted as fear | 61.79% | 73.11% | +11.32 |

The three-class model from Stage 3 scored 38.02% on the same shared trials with only three possible outputs. The second support trial improved fear recall in the four-class classifier, while more shared trials were predicted as fear and overall balanced accuracy decreased slightly. These descriptive results apply to this prototype classifier, one held-out emotion and same-participant support. The working protocol has not yet been confirmed by the supervisor.

### Stage 4 follow-up: support from other participants

For each of the 300 original Stage 4 episodes, we keep the exact same SEED-IV query participant and 70 query trials. We use the same SEED-VII scaler and class prototypes, and form the fear prototype with the same mean-vector method and one- or two-trial budgets. In the other-person condition, a different SEED-IV participant supplies recordings for the same reserved clips and sessions. Both support trials in a pair come from the same donor. A fixed seed breaks ties among the least used eligible donors for each test participant. The test participant's EEG is used only for scoring in the other-person condition. All 15 participants and 300 episodes had both matched support trials, so no episodes were dropped.

First run Stage 4 as above, then pass its output directory and the same feature archive to the comparison script:

```powershell
.\.venv\Scripts\python.exe experiments/04_cross_dataset_new_classes/compare_support_origin.py --source "PATH_TO_PILOT_TRIAL_FEATURES.npz" --stage4-output outputs/04_cross_dataset_new_classes --output outputs/04_support_origin
```

If Stage 4 used separate archives, also pass the same SEED-IV NPZ to `--target`. The comparison writes `summary.json` and `episodes.csv` with the matched query IDs, donor IDs, and support IDs. If no donor can supply both reserved trials, that episode is reported and excluded from both conditions and budgets.

| Metric | 1 shot, self | 1 shot, other | 2 shots, self | 2 shots, other |
| --- | ---: | ---: | ---: | ---: |
| Balanced accuracy over four classes | 28.71% | 28.77% | 27.95% | 28.96% |
| Mean recall of shared classes | 14.61% | 30.89% | 10.33% | 29.80% |
| Fear recall | 71.00% | 22.40% | 80.79% | 26.44% |
| Shared trials predicted as fear | 61.79% | 19.08% | 73.11% | 22.25% |

Other-person support led to fewer false fear predictions and better shared-class recall, alongside much lower fear recall. The four-class balanced accuracy was close in the two conditions. This comparison is descriptive and uses the same original cohort with matched support stimuli.
