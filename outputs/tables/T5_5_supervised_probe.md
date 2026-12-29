| representation   | model               |   macro_f1 |   balanced_accuracy |   macro_f1_over_baseline |   relative_gain_pct |
|:-----------------|:--------------------|-----------:|--------------------:|-------------------------:|--------------------:|
| R1               | stratified_baseline |     0.3281 |              0.3281 |                   0      |                0    |
| R1               | logistic            |     0.3692 |              0.4006 |                   0.0411 |               12.53 |
| R1               | gradient_boosting   |     0.3935 |              0.3989 |                   0.0654 |               19.93 |
| R3               | stratified_baseline |     0.3281 |              0.3281 |                   0      |                0    |
| R3               | logistic            |     0.426  |              0.4457 |                   0.0979 |               29.84 |
| R3               | gradient_boosting   |     0.4368 |              0.4431 |                   0.1087 |               33.13 |