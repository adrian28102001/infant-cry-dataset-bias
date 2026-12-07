# Fresh run vs. published results

| Quantity | Published | Fresh run | Difference |
|---|---|---|---|
| PR-AUC pooled, svm | 0.99 | 0.99 | +0.000 |
| PR-AUC pooled, rf | 0.991 | 0.991 | +0.000 |
| PR-AUC pooled, cnn | 0.986 | 0.992 | +0.006 |
| PR-AUC pooled, yamnet_lr | 0.977 | 0.977 | +0.000 |
| PR-AUC pooled, yamnet_zero | 0.87 | 0.87 | +0.000 |
| PR-AUC ESC-50 subset, svm | 0.436 | 0.436 | +0.000 |
| PR-AUC ESC-50 subset, rf | 0.363 | 0.363 | +0.000 |
| PR-AUC ESC-50 subset, cnn | 0.308 | 0.389 | +0.081 |
| PR-AUC ESC-50 subset, yamnet_lr | 0.756 | 0.756 | +0.000 |
| PR-AUC ESC-50 subset, yamnet_zero | 0.75 | 0.75 | +0.000 |
| PR-AUC Donate-a-cry at 2%, svm | 0.99 | 0.99 | +0.000 |
| PR-AUC Donate-a-cry at 2%, rf | 0.986 | 0.986 | +0.000 |
| PR-AUC Donate-a-cry at 2%, cnn | 0.967 | 0.979 | +0.012 |
| PR-AUC Donate-a-cry at 2%, yamnet_lr | 0.835 | 0.836 | +0.001 |
| PR-AUC Donate-a-cry at 2%, yamnet_zero | 0.508 | 0.508 | +0.000 |
| Source probe ROC-AUC, MFCC | 1.0 | 1.0 | +0.000 |
| Source probe ROC-AUC, YAMNet | 0.921 | 0.921 | +0.000 |
| Equal bandwidth, PR-AUC ESC-50 subset, svm | 0.231 | 0.231 | +0.000 |
| Equal bandwidth, PR-AUC ESC-50 subset, rf | 0.309 | 0.309 | +0.000 |
| Equal bandwidth, PR-AUC ESC-50 subset, cnn | 0.249 | 0.297 | +0.048 |
| Equal bandwidth, PR-AUC ESC-50 subset, yamnet_lr | 0.742 | 0.742 | +0.000 |
| ICSD real, PR-AUC, svm | 0.648 | 0.648 | +0.000 |
| ICSD real, PR-AUC, rf | 0.656 | 0.656 | +0.000 |
| ICSD real, PR-AUC, cnn | 0.479 | 0.522 | +0.043 |
| ICSD real, PR-AUC, yamnet_lr | 0.787 | 0.787 | +0.000 |
| ICSD real, PR-AUC, yamnet_zero | 0.803 | 0.803 | +0.000 |
| ICSD real, missed episodes % (0.9), svm | 83.9 | 83.9 | +0.000 |
| ICSD real, missed episodes % (0.9), rf | 91.1 | 91.1 | +0.000 |
| ICSD real, missed episodes % (0.9), cnn | 73.2 | 55.4 | -17.800 |
| ICSD real, missed episodes % (0.9), yamnet_lr | 19.6 | 19.6 | +0.000 |

## All numbers, per file

| File | Numbers compared | Identical | Largest absolute difference (key) |
|---|---|---|---|
| main/eval.json | 1269 | 939 | 206 (models.cnn.events.t0.3_k1of1.fa) |
| main/extra.json | 47 | 33 | 0.129 (noise.snr_db.20.cnn) |
| main/prevalence.json | 44 | 36 | 0.081 (models.cnn.pr_auc_esc_subset) |
| bandlimited/eval.json | 1942 | 1517 | 57 (models.cnn.events.t0.5_k1of1.fa) |
| icsd/icsd.json | 357 | 303 | 25.1 (models.cnn.real.events.t0.7.fa_h) |
