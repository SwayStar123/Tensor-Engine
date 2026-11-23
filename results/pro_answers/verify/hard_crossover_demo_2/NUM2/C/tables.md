
## ema_val_loss


width 64

| log2 lr | s1 | s2 |
|---|---|---|
| -8.75 | 7.4509 | 7.4689 |
| -8.5 | 7.4511 | 7.4225 |
| -8.25 | 7.4330 | 7.4093 |
| -8 | 7.4036 | 7.3854 |
| -7.75 | 7.4037 | 7.3877 |
| -7.5 | 7.4175 | 7.4233 |
| -7.25 | 7.4251 | 7.4555 |

width 256

| log2 lr | s1 | s2 |
|---|---|---|
| -9 | 7.3661 | 7.3629 |
| -8.75 | 7.3755 | 7.3502 |
| -8.5 | 7.3232 | 7.3248 |
| -8.25 | 7.3189 | 7.3330 |
| -8 | 7.3009 | 7.3382 |
| -7.75 | 7.3024 | 7.3089 |
| -7.5 | 7.3236 | 7.3767 |

### ema_val_loss, fit par (parabola_fit, min±1)

| width | per-seed optima | mean | s.e. | n |
|---|---|---|---|---|
| 64 | -7.876, -7.897 | -7.887 | 0.011 | 2 |
| 256 | -7.894, -7.800 | -7.847 | 0.047 | 2 |

| pair | drift per doubling (mean over seeds) | s.e. (paired) | n |
|---|---|---|---|
| 64→256 | +0.020 | 0.029 | 2 |

LS slope (pooled): +0.020 ± 0.024 oct/doubling (n=4, dof=2); 2σ interval [-0.028, +0.068]

LS slope (seed fixed effects): +0.020 ± 0.029 oct/doubling (n=4, dof=1); 2σ interval [-0.038, +0.078]

### ema_val_loss, fit all (quadratic, 7 points)

| width | per-seed optima | mean | s.e. | n |
|---|---|---|---|---|
| 64 | -7.744, -7.967 | -7.856 | 0.111 | 2 |
| 256 | -7.881, -8.222 | -8.051 | 0.171 | 2 |

| pair | drift per doubling (mean over seeds) | s.e. (paired) | n |
|---|---|---|---|
| 64→256 | -0.098 | 0.030 | 2 |

LS slope (pooled): -0.098 ± 0.102 oct/doubling (n=4, dof=2); 2σ interval [-0.302, +0.106]

LS slope (seed fixed effects): -0.098 ± 0.030 oct/doubling (n=4, dof=1); 2σ interval [-0.157, -0.038]

## raw_val_loss


width 64

| log2 lr | s1 | s2 |
|---|---|---|
| -8.75 | 7.4353 | 7.4518 |
| -8.5 | 7.4378 | 7.4079 |
| -8.25 | 7.4184 | 7.3948 |
| -8 | 7.3906 | 7.3700 |
| -7.75 | 7.3912 | 7.3742 |
| -7.5 | 7.4025 | 7.4061 |
| -7.25 | 7.4092 | 7.4369 |

width 256

| log2 lr | s1 | s2 |
|---|---|---|
| -9 | 7.3508 | 7.3462 |
| -8.75 | 7.3610 | 7.3319 |
| -8.5 | 7.3085 | 7.3080 |
| -8.25 | 7.3061 | 7.3173 |
| -8 | 7.2888 | 7.3219 |
| -7.75 | 7.2873 | 7.2888 |
| -7.5 | 7.3072 | 7.3567 |

### raw_val_loss, fit par (parabola_fit, min±1)

| width | per-seed optima | mean | s.e. | n |
|---|---|---|---|---|
| 64 | -7.880, -7.911 | -7.896 | 0.016 | 2 |
| 256 | -7.857, -7.793 | -7.825 | 0.032 | 2 |

| pair | drift per doubling (mean over seeds) | s.e. (paired) | n |
|---|---|---|---|
| 64→256 | +0.035 | 0.024 | 2 |

LS slope (pooled): +0.035 ± 0.018 oct/doubling (n=4, dof=2); 2σ interval [-0.000, +0.071]

LS slope (seed fixed effects): +0.035 ± 0.024 oct/doubling (n=4, dof=1); 2σ interval [-0.012, +0.083]

### raw_val_loss, fit all (quadratic, 7 points)

| width | per-seed optima | mean | s.e. | n |
|---|---|---|---|---|
| 64 | -7.715, -7.961 | -7.838 | 0.123 | 2 |
| 256 | -7.841, -8.207 | -8.024 | 0.183 | 2 |

| pair | drift per doubling (mean over seeds) | s.e. (paired) | n |
|---|---|---|---|
| 64→256 | -0.093 | 0.030 | 2 |

LS slope (pooled): -0.093 ± 0.110 oct/doubling (n=4, dof=2); 2σ interval [-0.313, +0.127]

LS slope (seed fixed effects): -0.093 ± 0.030 oct/doubling (n=4, dof=1); 2σ interval [-0.153, -0.034]
