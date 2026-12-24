# T-18 cost (one machine)

| method | needs_gpu | train_total_h | tuning_s | refit_s | feature_ms | predict_one_ms | infer_ms_per_image |
|---|---|---|---|---|---|---|---|
| svm | True | 0.176 | 55.2 | 7.05 | 183.68 | 3.85 | 326.4 |
| rf | True | 0.172 | 46.7 | 1.13 | 183.68 | 61.62 | 384.1 |
| svm_hc | False | 0.058 | 2.3 | 0.23 | 65.96 | 0.09 | 204.9 |
| rf_hc | False | 0.059 | 5.5 | 0.58 | 65.96 | 63.27 | 268.1 |
| b7_finetune | True | 7.14 |  |  | 188.5 |  | 327.3 |

Same machine for every number (GPU NVIDIA GB10, 20 CPU cores). train_total_h = feature extraction for the 3114 train+val images + grid tuning + refit (B7: logged training wall-clock, 20 epochs). infer_ms_per_image = preprocessing + features or network + regressor, one image at a time. Stage-1 EyePACS pretraining is an upstream cost shared by svm, rf and b7_finetune, not counted.
