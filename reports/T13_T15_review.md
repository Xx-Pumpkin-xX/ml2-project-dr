# T-13 and T-15: cross-review before the gate (24/12/2026)

Code reviewed: `classical/run.py`, `classical/handcrafted.py` at commit 72be5d8. Files reviewed: the
preds, threshold sidecars, grid logs and scalers on the Kaggle dataset `ml2-dr-shared` (24/12).

## T-13: `python -m review.check_classical` (Nhóm 1 reviews Nhóm 2)

| Check | svm | rf | svm_hc | rf_hc |
|---|---|---|---|---|
| R1 preds pass `check_preds --strict` | PASS | PASS | PASS | PASS |
| R2 scaler fitted on the 2,565 train rows only | PASS | PASS | PASS | PASS |
| R3 grid log: no test column, selected = val-RMSE minimum, board grid covered | PASS | PASS | PASS | PASS |
| R4 val RMSE of the preds file = val RMSE of the selected grid row | 0.5386 | 0.5329 | 0.7987 | 0.7920 |
| R5 features: 3,662 rows in split order, finite | 2560 cols | 2560 cols | 59 cols | 59 cols |
| S1–S3 static: scaler fit on train (`run.py:79`), no CV on test, no test metric or label | PASS | PASS | PASS | PASS |

One WARN per method, expected: `handcrafted.py` has no scaler because scaling is done in `run.py`
(fit on train rows only, R2). Selected configs: svm C=10, eps=0.1; rf sqrt, leaf 1; svm_hc C=10, eps=0.1;
rf_hc max_features 0.3, leaf 1. Val QWK of the hand-crafted runs matches the numbers reported by Dat
(svm_hc 0.7906, rf_hc 0.7629).

## T-15: prediction files

`python -m eval.check_preds --strict` on svm, rf, b7_finetune, svm_hc, rf_hc: PASS for all five
(549 val + 548 test rows each, split order, finite scores, thresholds = val refit).

`splits/all_ids.csv` regenerated from the competition `train.csv`: sha256 b07fa2e8…7248, equal to
`splits/split_report.json`. `python -m gate.open_gate --dry-run`: all checks pass.
