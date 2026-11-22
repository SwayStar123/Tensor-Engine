
## MlpPositionsAdam solve 1 (axis width): 19 variables, 37 common rows (35 engine rows), 3 disjunctions (arms 15), 6 stages, 0 pins, enforced=False; 9 fields; 1 components among the stages; nominal cold solve 0.01s

- seed 0: A: rows [6, 12] in [-1/2, 1/2]; B: rows [2, 19] in [-1/2, 0]; C: rows [33] in [-1, 1/2]; D: rows [11, 17] in [-1/2, 1/2]. Grid 108 points, modes ['union']; full box 50 cells / 0 open / 15 pieces; 7 of 9 fields move on the full box; oracle notes: none; 3.4s
- seed 1: A: rows [12] in [0, 1/2]; B: rows [19] in [0, 1/2]; C: rows [10, 26] in [-1, 1/2]; D: rows [25, 27, 13] in [-1/2, 1/2]. Grid 108 points, modes ['union']; full box 8 cells / 0 open / 6 pieces; 4 of 9 fields move on the full box; oracle notes: none; 0.7s
- seed 2: A: rows [30, 31, 6] in [0, 1/2]; B: rows [4] in [-1/2, 1/2]; C: rows [28, 11] in [-1/2, 1/2]; D: rows [8, 25, 15] in [0, 1/2]. Grid 81 points, modes ['union']; full box 4 cells / 0 open / 4 pieces; 5 of 9 fields move on the full box; oracle notes: none; 0.8s
- seed 3: A: rows [25, 6] in [-1, 1/2]; B: rows [17, 33, 19] in [0, 1/2]; C: rows [27, 0] in [-1/2, 0]; D: rows [12, 4, 15] in [-1/2, 0]. Grid 108 points, modes ['union']; full box 20 cells / 0 open / 9 pieces; 8 of 9 fields move on the full box; oracle notes: none; 1.7s

| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | none | 207 / 356 | 149 | 2.5 | 0.0 | 0.0 | 0.002 |
| (c2) I2 stored bounds + tight-corner witness | none | 155 / 356 | 201 | 1.0 | 0.0 | 0.0 | 0.001 |
| (b) I1 one cell | none | 158 / 356 | 198 | 1.7 | 3.2 | 1.0 | 0.002 |
| (d) I4 split | none | 356 / 356 | 0 | 16.3 | 88.2 | 7.7 | 0.042 |
| (f) component + guard | none | 36 / 356 | 320 | 2.5 | 0.0 | 0.0 | 0.002 |
| CONTROL dual-support-only (unsound) | 110 | 222 / 356 | 134 | 0.0 | 0.0 | 0.0 | 0.000 |
  - violations e.g. [(0, 'A', 'mu[W_in]'), (0, 'A', 'sigma[W_in]'), (0, 'B', 'sigma[W_in]'), (1, 'C', 'mu[W_h]')]

## PrenormTanhHalfSgd solve 1 (axis width): 28 variables, 67 common rows (62 engine rows), 3 disjunctions (arms 7), 6 stages, 0 pins, enforced=True; 9 fields; 1 components among the stages; nominal cold solve 0.01s

- seed 0: A: rows [9, 34] in [-1/2, 1/2]; B: rows [4, 54] in [-1/2, 0]; C: rows [60] in [-1, 1/2]; D: rows [21, 29] in [-1/2, 1/2]. Grid 108 points, modes ['infeasible', 'union']; full box 9 cells / 2 open / 6 pieces; 9 of 9 fields move on the full box; oracle notes: {('A',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('D',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('A', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('B', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}}; 2.0s
- seed 1: A: rows [21] in [0, 1/2]; B: rows [57] in [0, 1/2]; C: rows [17, 37] in [-1, 1/2]; D: rows [36, 41, 27] in [-1/2, 1/2]. Grid 108 points, modes ['fallback', 'union']; full box 49 cells / 0 open / 8 pieces; 9 of 9 fields move on the full box; oracle notes: none; 8.4s
- seed 2: A: rows [59, 36, 25] in [0, 1/2]; B: rows [15] in [-1/2, 1/2]; C: rows [56, 17] in [-1/2, 1/2]; D: rows [4, 41, 29] in [0, 1/2]. Grid 81 points, modes ['fallback', 'union']; full box 61 cells / 0 open / 3 pieces; 9 of 9 fields move on the full box; oracle notes: none; 5.9s
- seed 3: A: rows [56, 33] in [0, 1/2]; B: rows [41] in [-1, 1/2]; C: rows [59, 52] in [-1, 1/2]; D: rows [0, 31] in [0, 1/2]. Grid 144 points, modes ['union']; full box 9 cells / 0 open / 6 pieces; 7 of 9 fields move on the full box; oracle notes: none; 1.8s

| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | none | 147 / 180 | 33 | 3.1 | 0.0 | 0.0 | 0.003 |
| (c2) I2 stored bounds + tight-corner witness | none | 114 / 180 | 66 | 2.1 | 0.0 | 0.0 | 0.002 |
| (b) I1 one cell | none | 120 / 180 | 60 | 2.3 | 3.4 | 1.0 | 0.005 |
| (d) I4 split | none | 180 / 180 | 0 | 33.3 | 199.8 | 10.6 | 0.115 |
| (f) component + guard | none | 36 / 180 | 144 | 2.5 | 0.0 | 0.0 | 0.002 |
| CONTROL dual-support-only (unsound) | 294 | 150 / 180 | 30 | 0.0 | 0.0 | 0.0 | 0.000 |
  - violations e.g. [(0, 'A', 'mu[U]'), (0, 'A', 'mu[v]'), (0, 'A', 'sigma[U]'), (1, 'C', 'mu[U]')]

## AdapterPinnedAdam solve 1 (axis width): 81 variables, 192 common rows (186 engine rows), 12 disjunctions (arms 34), 4 stages, 7 pins, enforced=False; 4 fields; 1 components among the stages; nominal cold solve 0.02s

- seed 0: A: rows [29, 112] in [-1/2, 1/2]; B: rows [17, 130] in [-1/2, 0]; C: rows [125] in [-1, 1/2]; D: rows [32, 51] in [-1/2, 1/2]. Grid 108 points, modes ['fallback', 'infeasible', 'union']; full box 6 cells / 2 open / 2 pieces; 4 of 4 fields move on the full box; oracle notes: {('A',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('D',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('A', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('B', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}}; 4.6s
- seed 1: A: rows [56] in [-1, 1/2]; B: rows [151] in [-1/2, 1/2]; C: rows [35, 96] in [0, 1/2]; D: rows [89, 132, 149] in [0, 1/2]. Grid 108 points, modes ['infeasible', 'union']; full box 2 cells / 1 open / 1 pieces; 4 of 4 fields move on the full box; oracle notes: {('A',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}}; 1.6s
- seed 2: A: rows [170, 117, 61] in [-1, 1/2]; B: rows [35] in [0, 1/2]; C: rows [112, 29] in [-1/2, 1/2]; D: rows [138, 146, 21] in [-1/2, 1/2]. Grid 108 points, modes ['infeasible', 'union']; full box 2 cells / 2 open / 2 pieces; 4 of 4 fields move on the full box; oracle notes: {('A',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('C',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('A', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('B', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('A', 'B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('B', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}}; 2.3s

| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | none | 53 / 53 | 0 | 3.8 | 0.0 | 0.0 | 0.008 |
| (c2) I2 stored bounds + tight-corner witness | none | 53 / 53 | 0 | 2.0 | 0.0 | 0.0 | 0.005 |
| (b) I1 one cell | none | 28 / 53 | 25 | 2.2 | 3.6 | 1.0 | 0.006 |
| (d) I4 split | none | 53 / 53 | 0 | 11.3 | 65.6 | 4.2 | 0.050 |
| (f) component + guard | none | 12 / 53 | 41 | 2.5 | 0.0 | 0.0 | 0.005 |
| CONTROL dual-support-only (unsound) | 123 | 53 / 53 | 0 | 0.0 | 0.0 | 0.0 | 0.000 |
  - violations e.g. [(0, 'A', 'mu[W_down_A]'), (0, 'A', 'mu[W_down_B]'), (0, 'A', 'mu[W_up_A]'), (1, 'A', 'mu[W_down_A]')]

## AttentionScaledAdam solve 1 (axis width): 59 variables, 109 common rows (108 engine rows), 17 disjunctions (arms 63), 17 stages, 1 pins, enforced=True; 25 fields; 1 components among the stages; nominal cold solve 0.04s

- seed 0: A: rows [77, 85] in [-1, 1/2]; B: rows [48] in [-1/2, 1/2]; C: rows [9, 56] in [-1/2, 1/2]; D: rows [67] in [-1/2, 1/2]. Grid 108 points, modes ['union']; full box 30 cells / 0 open / 16 pieces; 9 of 25 fields move on the full box; oracle notes: none; 7.7s
- seed 1: A: rows [85] in [-1, 1/2]; B: rows [101] in [-1/2, 0]; C: rows [63] in [-1, 1/2]; D: rows [92, 20] in [-1/2, 1/2]. Grid 144 points, modes ['union']; full box 15 cells / 0 open / 12 pieces; 10 of 25 fields move on the full box; oracle notes: none; 4.4s
- seed 2: A: rows [69, 50, 102] in [0, 1/2]; B: rows [18] in [-1, 1/2]; C: rows [34] in [0, 1/2]; D: rows [16, 80] in [-1/2, 1/2]. Grid 108 points, modes ['union']; full box 4 cells / 0 open / 4 pieces; 6 of 25 fields move on the full box; oracle notes: none; 2.8s

| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | none | 525 / 996 | 471 | 3.2 | 0.0 | 0.0 | 0.008 |
| (c2) I2 stored bounds + tight-corner witness | none | 507 / 996 | 489 | 2.2 | 0.0 | 0.0 | 0.004 |
| (b) I1 one cell | none | 173 / 996 | 823 | 2.3 | 3.6 | 1.0 | 0.007 |
| (d) I4 split | none | 996 / 996 | 0 | 25.7 | 100.0 | 7.8 | 0.105 |
| (f) component + guard | none | 75 / 996 | 921 | 3.2 | 0.0 | 0.0 | 0.008 |
| CONTROL dual-support-only (unsound) | 122 | 902 / 996 | 94 | 0.0 | 0.0 | 0.0 | 0.000 |
  - violations e.g. [(0, 'A', 'mu[W_o]'), (0, 'A', 'sigma[W_o]'), (0, 'B', 'mu[W_k]'), (1, 'A', 'sigma[W_o]')]

## TransformerAdam solve 0 (axis width): 138 variables, 275 common rows (274 engine rows), 41 disjunctions (arms 167), 40 stages, 0 pins, enforced=True; 59 fields; 1 components among the stages; nominal cold solve 0.41s

- seed 0: A: rows [187, 20] in [-1/2, 1/2]; B: rows [227, 217] in [-1/2, 0]; C: rows [137, 210] in [-1/2, 1/2]; D: rows [263, 98] in [0, 1/2]. Grid 81 points, modes ['union']; full box 4 cells / 0 open / 4 pieces; 10 of 59 fields move on the full box; oracle notes: none; 20.1s
- seed 1: A: rows [250] in [-1/2, 1/2]; B: rows [117] in [0, 1/2]; C: rows [215] in [-1, 1/2]; D: rows [206, 166] in [0, 1/2]. Grid 108 points, modes ['union']; full box 5 cells / 0 open / 4 pieces; 4 of 59 fields move on the full box; oracle notes: none; 4.9s

| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | none | 1202 / 1776 | 574 | 3.8 | 0.0 | 0.0 | 0.039 |
| (c2) I2 stored bounds + tight-corner witness | none | 1127 / 1776 | 649 | 2.8 | 0.0 | 0.0 | 0.031 |
| (b) I1 one cell | none | 468 / 1776 | 1308 | 3.0 | 3.4 | 1.0 | 0.039 |
| (d) I4 split | none | 1776 / 1776 | 0 | 14.0 | 30.7 | 3.8 | 0.207 |
| (f) component + guard | none | 118 / 1776 | 1658 | 3.8 | 0.0 | 0.0 | 0.039 |
| CONTROL dual-support-only (unsound) | 88 | 1752 / 1776 | 24 | 0.0 | 0.0 | 0.0 | 0.000 |
  - violations e.g. [(0, 'A', 'mu[W_k0]'), (0, 'A', 'sigma[W_v1]'), (0, 'A', 'unit_lr[W_k0]'), (1, 'A', 'sigma[W_down1]')]

## DeepTransformerAdam solve 1 (axis width): 132 variables, 288 common rows (284 engine rows), 30 disjunctions (arms 98), 29 stages, 0 pins, enforced=True; 42 fields; 1 components among the stages; nominal cold solve 0.05s


## LlamaDense solve 0 (axis width): 402 variables, 835 common rows (834 engine rows), 127 disjunctions (arms 457), 78 stages, 0 pins, enforced=True; 117 fields; 1 components among the stages; nominal cold solve 2.82s

- seed 0: A: rows [679, 796] in [-1/2, 1/2]; B: rows [39, 240] in [-1/2, 1/2]; C: rows [441, 378, 825] in [-1/2, 0]; D: rows [437, 337] in [-1/2, 1/2]. Grid 81 points, modes ['infeasible', 'union']; full box 4 cells / 1 open / 4 pieces; 117 of 117 fields move on the full box; oracle notes: {('A',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}}; 23.0s
- seed 1: A: rows [519] in [-1, 1/2]; B: rows [237] in [-1/2, 1/2]; C: rows [449] in [0, 1/2]; D: rows [428, 593] in [-1, 1/2]. Grid 144 points, modes ['union']; full box 12 cells / 0 open / 8 pieces; 8 of 117 fields move on the full box; oracle notes: none; 67.8s

| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | none | 1207 / 2698 | 1491 | 2.2 | 0.0 | 0.0 | 0.128 |
| (b) I1 one cell | none | 464 / 2698 | 2234 | 1.4 | 3.6 | 1.0 | 0.067 |
| (d) I4 split | none | 2698 / 2698 | 0 | 9.5 | 51.5 | 5.7 | 0.745 |
| (f) component + guard | none | 234 / 2698 | 2464 | 2.0 | 0.0 | 0.0 | 0.126 |

## DeepTransformerAdam solve 1 (axis width): 132 variables, 288 common rows (284 engine rows), 30 disjunctions (arms 98), 29 stages, 0 pins, enforced=True; 42 fields; 1 components among the stages; nominal cold solve 0.05s

