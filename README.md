# VitalSync Experiments

Reproducible fall-detection and health-risk prediction experiments for the VitalSync project.

## Overview

This repository contains the final training and evaluation notebooks used in the student return package. All reported numbers map directly to the CSV outputs produced by these scripts.

## Datasets

| Task | Dataset | Access |
|------|---------|--------|
| Fall detection | [SisFall](https://www.kaggle.com/datasets/thevman/sisfall-dataset) | Public |
| Health-risk prediction | [cStick](https://www.kaggle.com/datasets/nasirayub2/elderly-fall-prediction-and-detection-cstick) | Public |

Fall-detection experiments use a subject-wise split (30 training subjects / 8 test subjects). Risk-prediction experiments use stratified train/validation/test splits over five fixed seeds.

## Repository contents

```
├── notebooks/
│   ├── vitalsync-fall-detection-final-v2.ipynb
│   └── vitalsync-risk-prediction-model.ipynb
├── scripts/
│   └── generate_risk_synthetic.py          # regenerates synthetic sensitivity samples
├── evidence/                               # optional: final CSV outputs
│   ├── fall_runs_5seeds.csv
│   ├── fall_runs_ORIGINAL_thr0.5.csv
│   ├── fall_test_preds_ORIGINAL_thr0.5.csv
│   ├── fall_test_preds_IMPROVED_tuned_thr.csv
│   ├── risk_runs.csv
│   ├── risk_test_preds.csv
│   └── risk_synthetic_preds.csv
└── README.md
```

## How to run

### Requirements

- Python 3.10+
- Packages: `numpy`, `pandas`, `scikit-learn`, `xgboost`, `tensorflow`, `seaborn`, `tqdm`, `joblib`

Or simply open the notebooks on [Kaggle](https://www.kaggle.com) with GPU enabled and attach the corresponding dataset.

### Fall detection

1. Attach the SisFall dataset.
2. Open `vitalsync-fall-detection-final-v2.ipynb`.
3. Run all cells.
4. Outputs written to the working directory:
   - `fall_runs_5seeds.csv`
   - `fall_runs_ORIGINAL_thr0.5.csv`
   - `fall_test_preds_ORIGINAL_thr0.5.csv`
   - `fall_test_preds_IMPROVED_tuned_thr.csv`
   - `fall_confusion_ORIGINAL.png`
   - `fall_confusion_IMPROVED.png`

### Risk prediction

1. Attach the cStick dataset.
2. Open `vitalsync-risk-prediction-model.ipynb`.
3. Run all cells.
4. Outputs:
   - `risk_runs.csv` (in-distribution, 5 seeds)
   - `risk_test_preds.csv`
   - `risk_synthetic_preds.csv` (sensitivity analysis)
   - `risk_confusion_matrix.png`

### Regenerating the synthetic sensitivity set

The synthetic samples used for the risk sensitivity analysis can be regenerated with:

```bash
python scripts/generate_risk_synthetic.py
```

or by re-running the final cells of the risk notebook (noise_scale = 1.8, n_per_class = 400, seed = 99).

## Key experimental settings

### Fall detection (SisFall)

- Window: 3 s @ 200 Hz (600 samples), 50 % overlap
- Models: XGBoost (n_estimators=200, max_depth=6, lr=0.1) + LSTM (2×64 units)
- Ensemble: average of probabilities
- ORIGINAL threshold = 0.5; IMPROVED = validation-tuned F1 threshold
- Seeds: 1–5

### Risk prediction (cStick)

- Features: HRV, Sugar level, SpO2 only
- Models: XGBoost (n_estimators=300, max_depth=5, lr=0.08), Logistic Regression, Random Forest
- Seeds: 1–5
- Synthetic sensitivity: Gaussian noise × 1.8 on class-conditional statistics

Full hyperparameter lists are documented in the notebooks and in the accompanying verification note.

## Availability statement

The source code is available in this repository.  
Fall-detection experiments use the publicly available SisFall dataset.  
The cStick risk dataset is publicly available.  
The synthetic sensitivity-analysis samples can be regenerated using the released script.

## Notes on reported claims

- Fall-detection metrics are taken exclusively from the CSV files listed above.
- Risk in-distribution performance reaches 100 % because the three retained features separate the classes by construction; this claim is withdrawn in the manuscript. The synthetic run (≈ 87.5 % accuracy) is reported only as a sensitivity analysis.
- System-level metrics that were not measured (guardrail 120/120, integrity percentages, replay speed-up, alert latency, availability) have been removed from the manuscript.

## Contact

Student return package – VitalSync project.
