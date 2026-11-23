# B.jsonl, steps 128

## width 64
| log2 lr | seed 1 | seed 2 | mean |
|---|---|---|---|
| -9.5 | 7.6375 | 7.6021 | 7.6198 |
| -9 | 7.5759 | 7.5426 | 7.5593 |
| -8.5 | 7.5206 | 7.4686 | 7.4946 |
| -8 | 7.4650 | 7.4252 | 7.4451 |
| -7.5 | 7.4843 | 7.4543 | 7.4693 |
| -7 | 7.5105 | 7.4546 | 7.4825 |
| -6.5 | 7.5614 | 7.5261 | 7.5437 |
optimum (1): log2 lr* = -7.879 (offset +0.121 from best grid point)
optimum (2): log2 lr* = -7.951 (offset +0.049 from best grid point)
optimum (mean): log2 lr* = -7.914 (offset +0.086 from best grid point)

## width 128
| log2 lr | seed 1 | seed 2 | mean |
|---|---|---|---|
| -9.5 | 7.5314 | 7.5059 | 7.5186 |
| -9 | 7.4901 | 7.4477 | 7.4689 |
| -8.5 | 7.4308 | 7.4347 | 7.4328 |
| -8 | 7.4142 | 7.3987 | 7.4065 |
| -7.5 | 7.4202 | 7.4388 | 7.4295 |
| -7 | 7.4464 | 7.4046 | 7.4255 |
| -6.5 | 7.6693 | 7.6034 | 7.6364 |
optimum (1): log2 lr* = -7.883 (offset +0.117 from best grid point)
optimum (2): log2 lr* = -8.013 (offset -0.013 from best grid point)
optimum (mean): log2 lr* = -7.984 (offset +0.016 from best grid point)

## width 256
| log2 lr | seed 1 | seed 2 | mean |
|---|---|---|---|
| -9.5 | 7.4926 | 7.4585 | 7.4756 |
| -9 | 7.4388 | 7.4158 | 7.4273 |
| -8.5 | 7.3857 | 7.3673 | 7.3765 |
| -8 | 7.3613 | 7.3670 | 7.3642 |
| -7.5 | 7.3804 | 7.4466 | 7.4135 |
| -7 | 7.4832 | 7.5750 | 7.5291 |
| -6.5 | 7.5436 | 7.4613 | 7.5024 |
optimum (1): log2 lr* = -7.970 (offset +0.030 from best grid point)
optimum (2): log2 lr* = -8.248 (offset -0.248 from best grid point)
optimum (mean): log2 lr* = -8.150 (offset -0.150 from best grid point)

## width 512
| log2 lr | seed 1 | seed 2 | mean |
|---|---|---|---|
| -9 | 7.4173 | nan | nan |
| -8.5 | 7.4550 | nan | nan |
| -8 | 7.3692 | nan | nan |
| -7.5 | 7.3818 | nan | nan |
| -7 | 7.4739 | nan | nan |
optimum (1): log2 lr* = -7.814 (offset +0.186 from best grid point)
optimum (2): min() iterable argument is empty; best grid point None
optimum (mean): min() iterable argument is empty; best grid point None

## drift (octaves of log2 lr* per width doubling; positive = optimum rises with width)
| pair | seed 1 | seed 2 | seed-mean curve | spread (sd over seeds) |
|---|---|---|---|---|
| 64->128 | -0.004 | -0.062 | -0.069 | 0.041 |
| 64->256 | -0.045 | -0.148 | -0.118 | 0.073 |
| 64->512 | +0.022 | n/a | n/a | nan |
| 128->256 | -0.086 | -0.234 | -0.166 | 0.105 |
| 128->512 | +0.035 | n/a | n/a | nan |
| 256->512 | +0.156 | n/a | n/a | nan |

## seed-to-seed spread of each width's optimum (sd over seeds, octaves)
width 64: optima [-7.879, -7.951], sd 0.051
width 128: optima [-7.883, -8.013], sd 0.092
width 256: optima [-7.97, -8.248], sd 0.197
width 512: optima [-7.814], sd nan

tolerance tau = 0.083 octaves per doubling
