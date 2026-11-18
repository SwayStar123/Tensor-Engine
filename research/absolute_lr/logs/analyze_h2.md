| arch | family | best grid lr / D | parabola optimum | best loss (mean +- SE) |
|---|---|---|---|---|
| dense | uniform | 0.002 | 0.002157 | 0.2655 +- 0.0045 |
| dense | kappa | 0.025 | 0.02253 | 0.2710 +- 0.0070 |
| dense | engine | 0.0007071 | 0.0007874 | 0.2717 +- 0.0060 |
| gdn | uniform | 0.00283 | 0.00296 | 0.2544 +- 0.0034 |
| gdn | kappa | 0.03536 | 0.0399 | 0.2588 +- 0.0114 |
| gdn | engine | 0.0007071 | 0.0007253 | 0.2769 +- 0.0034 |
| kda | uniform | 0.00283 | 0.002885 | 0.2477 +- 0.0044 |
| kda | kappa | 0.05 | 0.05486 | 0.2681 +- 0.0104 |
| kda | engine | 0.0007071 | 0.0006816 | 0.2788 +- 0.0010 |

| arch | free reference (best of all configurations) | loss | regret of best D (paired) | uniform | engine |
|---|---|---|---|---|---|
| dense | {"embed": 4, "head": 0.5} | 0.2589 | +0.0121 +- 0.0018 | +0.0066 +- 0.0078 | +0.0128 +- 0.0080 |
| gdn | {"embed": 4} | 0.2512 | +0.0076 +- 0.0037 | +0.0032 +- 0.0090 | +0.0257 +- 0.0134 |
| kda | uniform at 0.00283 | 0.2477 | +0.0204 +- 0.0148 | +0.0000 +- 0.0000 | +0.0311 +- 0.0037 |

| family | hybrid | transferred value (dense best grid point) | regret vs own best (paired) | vs free reference (paired) | own best octaves away |
|---|---|---|---|---|---|
| uniform | gdn | 0.002 | +0.0047 +- 0.0021 | +0.0079 +- 0.0110 | +0.46 |
| uniform | kda | 0.002 | +0.0106 +- 0.0039 | +0.0106 +- 0.0039 | +0.42 |
| kappa | gdn | 0.025 | +0.0093 +- 0.0080 | +0.0169 +- 0.0107 | +0.82 |
| kappa | kda | 0.025 | +0.0500 +- 0.0564 | +0.0705 +- 0.0688 | +1.28 |
| engine | gdn | 0.0007071 | +0.0000 +- 0.0000 | +0.0257 +- 0.0134 | -0.12 |
| engine | kda | 0.0007071 | +0.0000 +- 0.0000 | +0.0311 +- 0.0037 | -0.21 |
