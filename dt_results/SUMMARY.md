# Decision Tree – Results Summary
- Selected model: **DT Original-53**
- Best hyper-parameters: `{'min_samples_split': 100, 'min_samples_leaf': 20, 'max_features': 0.7, 'max_depth': 18}`
- PCA components (≥95 % var): 30

## Validation comparison
         Model  Log RMSE  Log MAE   Log R2   Dollar MAE  Dollar RMSE  Dollar R2    MdAPE  Within 10%  Within 20%  Fit time (s)  Nodes
DT Original-53  0.788469 0.443491 0.438283 9.810916e+05 6.021271e+06   0.268394 0.241607    0.221430    0.426786     14.329258   8101
        DT PCA  0.868658 0.518304 0.318217 1.198007e+06 6.780754e+06   0.072195 0.291130    0.186298    0.363375     39.058394   7109

## Test results
          Setting  Log RMSE  Log MAE   Log R2   Dollar MAE  Dollar RMSE  Dollar R2    MdAPE  Within 10%  Within 20%
Train only → Test  0.926547 0.496836 0.335562 1.741759e+06 1.448541e+07   0.102492 0.260107    0.191246    0.388867
 Train+Val → Test  0.915887 0.492137 0.350762 1.711415e+06 1.449170e+07   0.101713 0.258201    0.195582    0.392578

## Notes
- All metrics for log models are shown both in log space and after expm1.
- Final numbers come from the train+val refit (Section 11).
- One-hot categoricals were intentionally excluded so that results are comparable with the boosting notebook that also uses only the 53 numeric features.