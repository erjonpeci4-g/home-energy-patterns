| perturbation                    |   ari_vs_primary |   n_clusters |   n_households |   silhouette |   davies_bouldin |   calinski_harabasz |
|:--------------------------------|-----------------:|-------------:|---------------:|-------------:|-----------------:|--------------------:|
| PRIMARY (reference)             |           1      |            4 |           5526 |       0.1538 |           1.7583 |              1014.4 |
| Representation: R1              |           0.9954 |            4 |           5526 |       0.1541 |           1.7572 |              1014.4 |
| Representation: R2              |           0.6086 |            4 |           5526 |       0.1246 |           1.9457 |               871.3 |
| Representation: R3_unweighted   |           0.1368 |            4 |           5526 |       0.0348 |           3.3323 |               293.1 |
| Representation: R3_weighted     |           0.1247 |            4 |           5526 |       0.0302 |           3.613  |               263.8 |
| min_valid_days = 90             |           0.9954 |            4 |           5526 |       0.1541 |           1.7572 |              1014.4 |
| min_valid_days = 365            |           0.87   |            4 |           5356 |       0.1545 |           1.7563 |               986.5 |
| Median profiles instead of mean |           0.3724 |            4 |           5526 |       0.0758 |           2.3633 |               568.1 |