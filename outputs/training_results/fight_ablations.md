# Fight detector – ablations (all numbers from actual runs; selection rule = validation score only)

| Run | Training data | Selected (val) | Val score | Test clip ROC-AUC | Test acc | Test FPR | UCSD normal-crowd windows flagged CRITICAL |
|---|---|---|---|---|---|---|---|
| A | SCFD + AIRTLab, raw count features | ensemble(mlp_fusion, lr_cnn) | 0.927 | 0.890 | 0.800 | 0.116 | **97 %** (MLP extrapolated on crowd counts) |
| A+aug | A + flip/lighting augmentation | ensemble(gru_seq, lr_cnn) | 0.913 | 0.873 | 0.768 | 0.279 | not measured |
| B | + density-capped counts, ±6σ input clipping, UCSD Ped2 crowds as non-fight | gru_seq | 0.929 | 0.878 | 0.794 | 0.255 | see risk metrics |
| **B+aug (shipped)** | B + augmentation | **mlp_fusion** | **0.9305** | **0.905** | **0.832** | **0.073** | 0 / 12 UCSD test videos (clip level) |

Run A exposed a shortcut: crowd size (number of people / close pairs) acted as fight evidence on dense pedestrian scenes.
Runs B fix this by construction (capped counts) and with data (dense calm crowds as negatives).
Test metrics in the table include the 12 UCSD Ped2 test videos as non-fight clips for runs B (107 test clips) and exclude them for runs A (95 test clips).
