# Results summary (auto-generated)

- Best validation model (log-RMSE): **XGBoost** (0.7259); best test model among train-only models: **Gradient Boosting** (0.8775).
- XGBoost train+val refit on test: log-RMSE 0.8783, dollar MAE $1,603,796, median % error 23.2%, within 20%: 43.4%.
- XGBoost refinement (stage 1 -> stage 2) validation log-RMSE: 0.7836 -> 0.7259.

## Test results

```
                              Model  Log MAE  Log RMSE  Log R2   Dollar MAE  Dollar RMSE  Dollar R2  MdAPE  Within 10%  Within 20%
                  Gradient Boosting   0.4650    0.8775  0.4040 1658953.4935 1.427520e+07     0.1284 0.2490      0.2021      0.4085
                            XGBoost   0.4454    0.8776  0.4039 1598641.0915 1.390805e+07     0.1726 0.2271      0.2234      0.4461
          XGBoost (train+val refit)   0.4479    0.8783  0.4029 1603796.3266 1.404258e+07     0.1565 0.2319      0.2117      0.4342
Gradient Boosting (train+val refit)   0.4658    0.8801  0.4005 1640379.3955 1.398684e+07     0.1632 0.2507      0.1968      0.4027
         AdaBoost (train+val refit)   0.5548    0.9298  0.3309 1771191.3391 1.452378e+07     0.0977 0.3269      0.1331      0.2868
                           AdaBoost   0.5560    0.9305  0.3298 1785777.3488 1.458508e+07     0.0901 0.3277      0.1358      0.2867
```

## Top-5 permutation features per model
- XGBoost: unitstotal, gross_square_feet, unitsres, property_lon, bldgarea
- AdaBoost: gross_square_feet, policeprct, unitstotal, unitsres, property_lon
- Gradient Boosting: unitstotal, unitsres, gross_square_feet, resarea, property_lon

## Group ablation: most useful group per model (largest increase in log-RMSE when removed)
- XGBoost: Size and capacity (+0.0430)
- AdaBoost: Size and capacity (+0.0258)
- Gradient Boosting: Size and capacity (+0.0509)

## PCA: best representation per model (validation log-RMSE)
- XGBoost: Numeric (53) (0.7857)
- AdaBoost: Numeric (53) (0.8530)
- Gradient Boosting: Numeric (53) (0.7950)

## Efficiency

```
            Model  Full-train fit (s)  Predict 5,000 rows (s)  Inference (ms / row)  Serialized size (MB)
          XGBoost             43.4928                  0.0596                0.0119               11.2778
         AdaBoost             49.2905                  0.0071                0.0014                0.3023
Gradient Boosting           1051.7464                  0.0544                0.0109                1.2973
```