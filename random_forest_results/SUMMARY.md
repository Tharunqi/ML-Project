# Results summary (auto-generated)

- Random Forest validation log-RMSE 0.7404 (best baseline: Ridge (53 numeric), 0.9248); test log-RMSE 0.8844 (best baseline: Ridge (53 numeric), 1.0074).
- Random Forest train+val refit on test: log-RMSE 0.8834, dollar MAE $1,628,547, median % error 23.8%, within 20%: 42.3%.
- Stage 1 -> stage 2 (tuning subsample -> full train) validation log-RMSE: 0.7960 -> 0.7404.

## Test results (with baselines)

```
                          Model  Log MAE  Log RMSE  Log R2   Dollar MAE  Dollar RMSE  Dollar R2  MdAPE  Within 10%  Within 20%
Random Forest (train+val refit)   0.4550    0.8834  0.3960 1628546.7452 1.409999e+07     0.1496 0.2382      0.2045      0.4228
                  Random Forest   0.4595    0.8844  0.3946 1629248.3234 1.402904e+07     0.1582 0.2397      0.2009      0.4188
             Ridge (53 numeric)   0.6475    1.0074  0.2146 1999716.8370 1.576361e+07    -0.0629 0.4272      0.1327      0.2570
            ZIP-median baseline   0.6927    1.0558  0.1373 1994214.4398 1.526673e+07     0.0031 0.4229      0.1115      0.2310
               Median predictor   0.7761    1.1645 -0.0495 2078670.5452 1.540382e+07    -0.0149 0.4656      0.1183      0.2333
```

## Top-5 permutation features per model
- Random Forest: gross_square_feet, unitsres, policeprct, unitstotal, zip_code

## Group ablation: most useful group per model (largest increase in log-RMSE when removed)
- Random Forest: Size and capacity (+0.0424)

## PCA: best representation per model (validation log-RMSE)
- Random Forest: Numeric (53) (0.7977)

## Efficiency

```
        Model  Full-train fit (s)  Predict 5,000 rows (s)  Inference (ms / row)  Serialized size (MB)
Random Forest           1379.0547                  0.6399                 0.128              481.9111
```

## Complexity

```
        Model  Fitted trees  Total tree nodes  Mean nodes per tree  Mean tree depth
Random Forest           300           7017020              23390.1             20.0
```