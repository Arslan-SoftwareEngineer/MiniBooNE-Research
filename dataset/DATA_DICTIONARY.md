# MiniBooNE data dictionary

Source: MiniBooNE Particle Identification dataset (UCI Machine Learning Repository / OpenML; Kaggle copy `MiniBooNE_PID.csv`).

| Item | Value |
|---|---|
| Events used for training and testing | 129,596 (after removing events that contain the `-999` missing-value code) |
| Features | 50 numeric particle-identification variables |
| Target | `signal`: electron-neutrino event = 1 (signal), muon-neutrino event = 0 (background) |
| Split | 80/20 stratified, random_state=42: train 103,676 / test 25,920 |
| Scaling | z-score, fitted on the training split, inside the MLP pipeline only (tree models need none) |

## Features

The 50 variables are anonymised in the public file, so they are named `ParticleID_0` ... `ParticleID_49`. The statistics below were computed on the cleaned data; *importance* is XGBoost gain (baseline model), *rank* 1 = most important. They are read from `frontend/public/model_info.json`, which `ml-service/train.py` regenerates.

| Feature | Min | Max | Mean | Std | Importance | Rank |
|---|---:|---:|---:|---:|---:|---:|
| ParticleID_0 | 0 | 17.1 | 4.864 | 1.161 | 0.2245 | 1 |
| ParticleID_1 | 0.0597 | 8.8 | 1.494 | 0.8615 | 0.0563 | 4 |
| ParticleID_2 | 0.0124 | 4620 | 127.7 | 182.7 | 0.0734 | 3 |
| ParticleID_3 | 0.105 | 0.737 | 0.2832 | 0.0596 | 0.0257 | 8 |
| ParticleID_4 | -0.137 | 0.179 | 0.009324 | 0.01254 | 0.0105 | 22 |
| ParticleID_5 | 0 | 0.704 | 0.1608 | 0.1229 | 0.0129 | 13 |
| ParticleID_6 | 0 | 6.24 | 0.9703 | 0.3424 | 0.0105 | 24 |
| ParticleID_7 | 0.0335 | 0.99 | 0.824 | 0.07037 | 0.0041 | 49 |
| ParticleID_8 | 2.38 | 7.17 | 3.452 | 0.2592 | 0.0065 | 36 |
| ParticleID_9 | 0.0334 | 0.525 | 0.1739 | 0.0438 | 0.0111 | 19 |
| ParticleID_10 | 2.76 | 9.56 | 4.32 | 0.341 | 0.0087 | 28 |
| ParticleID_11 | -6.96 | 535 | 165.7 | 114.9 | 0.0163 | 11 |
| ParticleID_12 | -1 | 1 | 0.4507 | 0.5229 | 0.0290 | 7 |
| ParticleID_13 | 0 | 1 | 0.3102 | 0.242 | 0.0128 | 14 |
| ParticleID_14 | 0.959 | 11.3 | 2.25 | 0.7008 | 0.0057 | 41 |
| ParticleID_15 | 135 | 6540 | 939.8 | 641.9 | 0.0224 | 10 |
| ParticleID_16 | 0.00254 | 3.9 | 0.4551 | 0.4163 | 0.1425 | 2 |
| ParticleID_17 | 0.628 | 1020 | 27.04 | 30.11 | 0.0117 | 17 |
| ParticleID_18 | 0.0574 | 0.759 | 0.2683 | 0.05207 | 0.0060 | 40 |
| ParticleID_19 | -1.73e+04 | 6.22 | 0.4038 | 73.28 | 0.0075 | 31 |
| ParticleID_20 | -23.6 | 22.4 | -0.09628 | 1.879 | 0.0122 | 15 |
| ParticleID_21 | 0.0486 | 0.597 | 0.3086 | 0.04811 | 0.0042 | 48 |
| ParticleID_22 | 0 | 1430 | 84.55 | 85.12 | 0.0230 | 9 |
| ParticleID_23 | 1.18 | 78.4 | 3.849 | 1.816 | 0.0105 | 23 |
| ParticleID_24 | 0 | 0.5 | 0.4406 | 0.05805 | 0.0106 | 20 |
| ParticleID_25 | -39.6 | 4.71 | -0.5996 | 2.082 | 0.0112 | 18 |
| ParticleID_26 | 0 | 1020 | 101.4 | 73.06 | 0.0327 | 6 |
| ParticleID_27 | 0.756 | 3.65 | 1.566 | 0.259 | 0.0137 | 12 |
| ParticleID_28 | 0 | 0.647 | 0.1737 | 0.05525 | 0.0069 | 34 |
| ParticleID_29 | -3.35 | 5.87 | -0.3062 | 0.597 | 0.0118 | 16 |
| ParticleID_30 | 2.39 | 23.4 | 7.575 | 2.314 | 0.0061 | 37 |
| ParticleID_31 | -1.55 | 4.13 | 1.014 | 0.3886 | 0.0378 | 5 |
| ParticleID_32 | 0.00285 | 7.99 | 1.218 | 0.7577 | 0.0060 | 38 |
| ParticleID_33 | 6.34 | 500 | 366.9 | 96.51 | 0.0074 | 32 |
| ParticleID_34 | 0 | 0.403 | 0.07319 | 0.04259 | 0.0050 | 45 |
| ParticleID_35 | 0.0429 | 0.897 | 0.2957 | 0.06877 | 0.0053 | 43 |
| ParticleID_36 | -1.59 | 8.19 | 0.3918 | 0.8544 | 0.0087 | 27 |
| ParticleID_37 | -13.2 | 0.67 | -2.779 | 0.9974 | 0.0088 | 26 |
| ParticleID_38 | 0.144 | 6.06 | 1.281 | 0.2878 | 0.0094 | 25 |
| ParticleID_39 | 0 | 0.43 | 0.09144 | 0.04089 | 0.0072 | 33 |
| ParticleID_40 | 33.9 | 321 | 145.2 | 31.75 | 0.0049 | 46 |
| ParticleID_41 | -388 | 161 | -21.78 | 33.95 | 0.0060 | 39 |
| ParticleID_42 | -1.69 | 43.7 | 0.7343 | 1.231 | 0.0105 | 21 |
| ParticleID_43 | 0.249 | 85.8 | 6.009 | 4.551 | 0.0043 | 47 |
| ParticleID_44 | 0 | 0.447 | 0.009068 | 0.02962 | 0.0081 | 30 |
| ParticleID_45 | 0 | 0.606 | 0.1788 | 0.0805 | 0.0083 | 29 |
| ParticleID_46 | -27.5 | 1.93 | -0.1591 | 0.9783 | 0.0056 | 42 |
| ParticleID_47 | -13.5 | 18.6 | 2.86 | 1.92 | 0.0068 | 35 |
| ParticleID_48 | -16 | 25.4 | 1.613 | 1.965 | 0.0039 | 50 |
| ParticleID_49 | 0 | 0.625 | 0.2306 | 0.05288 | 0.0050 | 44 |

## Preprocessing

1. Load `dataset/MiniBooNE_PID.csv` (layout detected automatically: header + boolean `signal` column, headerless, or UCI text).
2. Drop events with the `-999` missing-value code (`train.drop_missing_code`).
3. Stratified 80/20 split, `random_state=42`.
4. Fit models on the training split only; scaling statistics, importance ranking and mean-imputation values are all computed from the training split.

Run `python dataset/preprocess.py` for a printed summary of the file.
