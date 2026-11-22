fields: sigma[W_in], mu[W_in], mu[b_in], sigma[W_h1], mu[W_h1], mu[b_h1], sigma[W_out], mu[W_out], mu[b_out], unit_lr[W_in], unit_lr[W_h1], unit_lr[W_out]
grid oracle: 18750 points, 21.9s; modes ['union']
grid vs formula (3): 0 mismatches on 18750 points

### MLP-Adam solve 0, box: one-sided E, T (P166's box)

Oracle disagreements (grid vs cells) or open cells: none

| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | SOUND | 37 | 431 | 128 | 264 | 0 | 0 | 0.12 |
| (a0) corner, no guard | SOUND | 37 | 431 | 128 | 264 | 0 | 0 | 0.12 |
| (c1) I2 stored cert, const witness | SOUND | 12 | 456 | 0 | 0 | 0 | 0 | 0.00 |
| (c2) I2 stored bounds + tight-corner witness | SOUND | 25 | 443 | 64 | 64 | 0 | 0 | 0.05 |
| (b) I1 one cell | SOUND | 38 | 430 | 68 | 196 | 246 | 64 | 0.20 |
| (d) I4 split | SOUND | 468 | 0 | 908 | 2832 | 4184 | 584 | 3.17 |
| (e) I4 per prefix | SOUND | 468 | 0 | 15801 | 44105 | 42568 | 6248 | 44.51 |
| (f) component + guard | SOUND | 12 | 456 | 128 | 264 | 0 | 0 | 0.12 |
| CONTROL dual-support-only (unsound) | **120 VIOLATIONS** | 344 | 124 | 0 | 0 | 0 | 0 | 0.00 |

(pairs = (O, field) over 64 subsets O and 12 fields; the oracle has 468 invariant pairs.)

Inclusion-minimal supports (R such that the field is certified with every group outside R free); `-` = never certified:

| field | ORACLE | (a) corner + guard | (a0) corner, no guard | (c1) I2 stored cert, const witness | (c2) I2 stored bounds + tight-corner witness | (b) I1 one cell | (d) I4 split | (e) I4 per prefix | (f) component + guard | CONTROL dual-support-only (unsound) |
|---|---|---|---|---|---|---|---|---|---|---|
| sigma[W_in] | PB | PB | PB | PBETUV | PBET | PBUV | PB | PB | PBETUV | ET |
| mu[W_in] | ET | PBET | PBET | PBETUV | PBET | PBETUV | ET | ET | PBETUV | ET |
| sigma[W_h1] | TV | PBETV | PBETV | PBETUV | PBETV | PBTUV | TV | TV | PBETUV | P |
| mu[W_h1] | TU | PBETUV | PBETUV | PBETUV | PBETUV | PBTUV | TU | TU | PBETUV | {} |
| unit_lr[W_in] | PBET | PBET | PBET | PBETUV | PBET | PBETUV | PBET | PBET | PBETUV | ET |
| unit_lr[W_h1] | UV | PBETUV | PBETUV | PBETUV | PBETUV | PBUV | UV | UV | PBETUV | P |
| sigma[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBUV | {} | {} | PBETUV | {} |
| mu[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBUV | {} | {} | PBETUV | V |

Per O: fields certified invariant (by index: 0=sigma[W_in], 1=mu[W_in], 2=sigma[W_h1], 3=mu[W_h1], 4=unit_lr[W_in], 5=unit_lr[W_h1], 6=sigma[W_out], 7=mu[W_out]); cells = certified cells / distinct affine pieces of the exact solution on the box of O.

| O (free groups) | cells/pieces | ORACLE | (a) | (a0) | (c1) | (c2) | (b) | (d) | (e) | (f) | CONTROL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| {} | 1/1 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 |
| P | 2/2 | 123567 | - | - | - | - | - | 123567 | 123567 | - | 013467 |
| B | 2/2 | 123567 | - | - | - | - | - | 123567 | 123567 | - | 01234567 |
| E | 1/1 | 023567 | 0 | 0 | - | - | 023567 | 023567 | 023567 | - | 23567 |
| T | 1/1 | 0567 | 0 | 0 | - | - | 0567 | 0567 | 0567 | - | 23567 |
| U | 2/2 | 012467 | 0124 | 0124 | - | 0124 | - | 012467 | 012467 | - | 01234567 |
| V | 2/2 | 013467 | 014 | 014 | - | 014 | - | 013467 | 013467 | - | 0123456 |
| PB | 4/3 | 123567 | - | - | - | - | - | 123567 | 123567 | - | 013467 |
| PE | 2/2 | 23567 | - | - | - | - | - | 23567 | 23567 | - | 367 |
| PT | 2/2 | 567 | - | - | - | - | - | 567 | 567 | - | 367 |
| PU | 4/4 | 1267 | - | - | - | - | - | 1267 | 1267 | - | 013467 |
| PV | 4/4 | 1367 | - | - | - | - | - | 1367 | 1367 | - | 01346 |
| BE | 2/2 | 23567 | - | - | - | - | - | 23567 | 23567 | - | 23567 |
| BT | 2/2 | 567 | - | - | - | - | - | 567 | 567 | - | 23567 |
| BU | 4/4 | 1267 | - | - | - | - | - | 1267 | 1267 | - | 01234567 |
| BV | 4/4 | 1367 | - | - | - | - | - | 1367 | 1367 | - | 0123456 |
| ET | 1/1 | 0567 | 0 | 0 | - | - | 0567 | 0567 | 0567 | - | 23567 |
| EU | 2/2 | 0267 | 0 | 0 | - | - | - | 0267 | 0267 | - | 23567 |
| EV | 2/2 | 0367 | 0 | 0 | - | - | - | 0367 | 0367 | - | 2356 |
| TU | 2/2 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 23567 |
| TV | 2/2 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 2356 |
| UV | 4/4 | 01467 | 014 | 014 | - | 014 | - | 01467 | 01467 | - | 0123456 |
| PBE | 4/3 | 23567 | - | - | - | - | - | 23567 | 23567 | - | 367 |
| PBT | 4/3 | 567 | - | - | - | - | - | 567 | 567 | - | 367 |
| PBU | 8/6 | 1267 | - | - | - | - | - | 1267 | 1267 | - | 013467 |
| PBV | 8/6 | 1367 | - | - | - | - | - | 1367 | 1367 | - | 01346 |
| PET | 2/2 | 567 | - | - | - | - | - | 567 | 567 | - | 367 |
| PEU | 4/4 | 267 | - | - | - | - | - | 267 | 267 | - | 367 |
| PEV | 4/4 | 367 | - | - | - | - | - | 367 | 367 | - | 36 |
| PTU | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 367 |
| PTV | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PUV | 8/8 | 167 | - | - | - | - | - | 167 | 167 | - | 01346 |
| BET | 2/2 | 567 | - | - | - | - | - | 567 | 567 | - | 23567 |
| BEU | 4/4 | 267 | - | - | - | - | - | 267 | 267 | - | 23567 |
| BEV | 4/4 | 367 | - | - | - | - | - | 367 | 367 | - | 2356 |
| BTU | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 23567 |
| BTV | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 2356 |
| BUV | 8/8 | 167 | - | - | - | - | - | 167 | 167 | - | 0123456 |
| ETU | 2/2 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 23567 |
| ETV | 2/2 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 2356 |
| EUV | 4/4 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 2356 |
| TUV | 4/4 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 2356 |
| PBET | 4/3 | 567 | - | - | - | - | - | 567 | 567 | - | 367 |
| PBEU | 8/6 | 267 | - | - | - | - | - | 267 | 267 | - | 367 |
| PBEV | 8/6 | 367 | - | - | - | - | - | 367 | 367 | - | 36 |
| PBTU | 8/6 | 67 | - | - | - | - | - | 67 | 67 | - | 367 |
| PBTV | 8/6 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PBUV | 16/12 | 167 | - | - | - | - | - | 167 | 167 | - | 01346 |
| PETU | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 367 |
| PETV | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PEUV | 8/8 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PTUV | 8/8 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| BETU | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 23567 |
| BETV | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 2356 |
| BEUV | 8/8 | 67 | - | - | - | - | - | 67 | 67 | - | 2356 |
| BTUV | 8/8 | 67 | - | - | - | - | - | 67 | 67 | - | 2356 |
| ETUV | 4/4 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 2356 |
| PBETU | 8/6 | 67 | - | - | - | - | - | 67 | 67 | - | 367 |
| PBETV | 8/6 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PBEUV | 16/12 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PBTUV | 16/12 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PETUV | 8/8 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| BETUV | 8/8 | 67 | - | - | - | - | - | 67 | 67 | - | 2356 |
| PBETUV | 16/12 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |

Negative controls on this box:
- row 16 at -2 (O = U): oracle moves mu[W_h1]: True; the dual-support-only control certifies it: True; real tests certifying it: none
- rows 3/9/13 at +1/2 (O = T): oracle moves sigma[W_h1]: True; the control certifies it: True; real tests certifying it: none

Full box: 16 certified cells, 0 open, 12 distinct affine pieces. Wall 74.0s.
grid oracle: 18750 points, 22.4s; modes ['union']

### MLP-Adam solve 0, box: T two-sided [-1/2, 1/2]

Oracle disagreements (grid vs cells) or open cells: none

| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | SOUND | 29 | 399 | 128 | 328 | 0 | 0 | 0.12 |
| (a0) corner, no guard | SOUND | 29 | 399 | 128 | 328 | 0 | 0 | 0.12 |
| (c1) I2 stored cert, const witness | SOUND | 12 | 416 | 0 | 0 | 0 | 0 | 0.00 |
| (c2) I2 stored bounds + tight-corner witness | SOUND | 25 | 403 | 64 | 128 | 0 | 0 | 0.06 |
| (b) I1 one cell | SOUND | 22 | 406 | 66 | 154 | 250 | 64 | 0.16 |
| (d) I4 split | SOUND | 428 | 0 | 1763 | 7251 | 8377 | 1154 | 7.96 |
| (f) component + guard | SOUND | 12 | 416 | 128 | 328 | 0 | 0 | 0.13 |
| CONTROL dual-support-only (unsound) | **120 VIOLATIONS** | 344 | 84 | 0 | 0 | 0 | 0 | 0.00 |

(pairs = (O, field) over 64 subsets O and 12 fields; the oracle has 428 invariant pairs.)

Inclusion-minimal supports (R such that the field is certified with every group outside R free); `-` = never certified:

| field | ORACLE | (a) corner + guard | (a0) corner, no guard | (c1) I2 stored cert, const witness | (c2) I2 stored bounds + tight-corner witness | (b) I1 one cell | (d) I4 split | (f) component + guard | CONTROL dual-support-only (unsound) |
|---|---|---|---|---|---|---|---|---|---|
| sigma[W_in] | PBT | PBT | PBT | PBETUV | PBET | PBTUV | PBT | PBETUV | ET |
| mu[W_in] | ET | PBET | PBET | PBETUV | PBET | PBETUV | ET | PBETUV | ET |
| sigma[W_h1] | TV | PBETV | PBETV | PBETUV | PBETV | PBTUV | TV | PBETUV | P |
| mu[W_h1] | TU | PBETUV | PBETUV | PBETUV | PBETUV | PBTUV | TU | PBETUV | {} |
| unit_lr[W_in] | PBET | PBET | PBET | PBETUV | PBET | PBETUV | PBET | PBETUV | ET |
| unit_lr[W_h1] | UV | PBETUV | PBETUV | PBETUV | PBETUV | PBTUV | UV | PBETUV | P |
| sigma[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBTUV | {} | PBETUV | {} |
| mu[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBTUV | {} | PBETUV | V |

Negative controls on this box:
- row 16 at -2 (O = U): oracle moves mu[W_h1]: True; the dual-support-only control certifies it: True; real tests certifying it: none
- rows 3/9/13 at +1/2 (O = T): oracle moves sigma[W_h1]: True; the control certifies it: True; real tests certifying it: none

Full box: 58 certified cells, 0 open, 24 distinct affine pieces. Wall 39.4s.
grid oracle: 18750 points, 27.4s; modes ['union']

### MLP-Adam solve 0, box: E two-sided [-1/2, 1/2]

Oracle disagreements (grid vs cells) or open cells: none

| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | SOUND | 29 | 431 | 128 | 272 | 0 | 0 | 0.11 |
| (a0) corner, no guard | SOUND | 29 | 431 | 128 | 272 | 0 | 0 | 0.11 |
| (c1) I2 stored cert, const witness | SOUND | 12 | 448 | 0 | 0 | 0 | 0 | 0.00 |
| (c2) I2 stored bounds + tight-corner witness | SOUND | 25 | 435 | 64 | 72 | 0 | 0 | 0.05 |
| (b) I1 one cell | SOUND | 20 | 440 | 66 | 195 | 250 | 64 | 0.18 |
| (d) I4 split | SOUND | 460 | 0 | 1070 | 3409 | 4950 | 692 | 3.53 |
| (f) component + guard | SOUND | 12 | 448 | 128 | 272 | 0 | 0 | 0.11 |
| CONTROL dual-support-only (unsound) | **120 VIOLATIONS** | 344 | 116 | 0 | 0 | 0 | 0 | 0.00 |

(pairs = (O, field) over 64 subsets O and 12 fields; the oracle has 460 invariant pairs.)

Inclusion-minimal supports (R such that the field is certified with every group outside R free); `-` = never certified:

| field | ORACLE | (a) corner + guard | (a0) corner, no guard | (c1) I2 stored cert, const witness | (c2) I2 stored bounds + tight-corner witness | (b) I1 one cell | (d) I4 split | (f) component + guard | CONTROL dual-support-only (unsound) |
|---|---|---|---|---|---|---|---|---|---|
| sigma[W_in] | PBE | PBE | PBE | PBETUV | PBET | PBEUV | PBE | PBETUV | ET |
| mu[W_in] | ET | PBET | PBET | PBETUV | PBET | PBETUV | ET | PBETUV | ET |
| sigma[W_h1] | TV | PBETV | PBETV | PBETUV | PBETV | PBETUV | TV | PBETUV | P |
| mu[W_h1] | TU | PBETUV | PBETUV | PBETUV | PBETUV | PBETUV | TU | PBETUV | {} |
| unit_lr[W_in] | PBET | PBET | PBET | PBETUV | PBET | PBETUV | PBET | PBETUV | ET |
| unit_lr[W_h1] | UV | PBETUV | PBETUV | PBETUV | PBETUV | PBEUV | UV | PBETUV | P |
| sigma[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBEUV | {} | PBETUV | {} |
| mu[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBEUV | {} | PBETUV | V |

Negative controls on this box:
- row 16 at -2 (O = U): oracle moves mu[W_h1]: True; the dual-support-only control certifies it: True; real tests certifying it: none
- rows 3/9/13 at +1/2 (O = T): oracle moves sigma[W_h1]: True; the control certifies it: True; real tests certifying it: none

Full box: 16 certified cells, 0 open, 12 distinct affine pieces. Wall 35.5s.
grid oracle: 18750 points, 22.9s; modes ['union']

### MLP-Adam solve 0, box: E and T two-sided

Oracle disagreements (grid vs cells) or open cells: none

| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | SOUND | 25 | 399 | 128 | 340 | 0 | 0 | 0.12 |
| (a0) corner, no guard | SOUND | 25 | 399 | 128 | 340 | 0 | 0 | 0.12 |
| (c1) I2 stored cert, const witness | SOUND | 12 | 412 | 0 | 0 | 0 | 0 | 0.00 |
| (c2) I2 stored bounds + tight-corner witness | SOUND | 25 | 399 | 64 | 140 | 0 | 0 | 0.06 |
| (b) I1 one cell | SOUND | 12 | 412 | 65 | 162 | 252 | 64 | 0.15 |
| (d) I4 split | SOUND | 424 | 0 | 2096 | 8851 | 9932 | 1376 | 7.12 |
| (f) component + guard | SOUND | 12 | 412 | 128 | 340 | 0 | 0 | 0.12 |
| CONTROL dual-support-only (unsound) | **120 VIOLATIONS** | 344 | 80 | 0 | 0 | 0 | 0 | 0.00 |

(pairs = (O, field) over 64 subsets O and 12 fields; the oracle has 424 invariant pairs.)

Inclusion-minimal supports (R such that the field is certified with every group outside R free); `-` = never certified:

| field | ORACLE | (a) corner + guard | (a0) corner, no guard | (c1) I2 stored cert, const witness | (c2) I2 stored bounds + tight-corner witness | (b) I1 one cell | (d) I4 split | (f) component + guard | CONTROL dual-support-only (unsound) |
|---|---|---|---|---|---|---|---|---|---|
| sigma[W_in] | PBET | PBET | PBET | PBETUV | PBET | PBETUV | PBET | PBETUV | ET |
| mu[W_in] | ET | PBET | PBET | PBETUV | PBET | PBETUV | ET | PBETUV | ET |
| sigma[W_h1] | TV | PBETV | PBETV | PBETUV | PBETV | PBETUV | TV | PBETUV | P |
| mu[W_h1] | TU | PBETUV | PBETUV | PBETUV | PBETUV | PBETUV | TU | PBETUV | {} |
| unit_lr[W_in] | PBET | PBET | PBET | PBETUV | PBET | PBETUV | PBET | PBETUV | ET |
| unit_lr[W_h1] | UV | PBETUV | PBETUV | PBETUV | PBETUV | PBETUV | UV | PBETUV | P |
| sigma[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBETUV | {} | PBETUV | {} |
| mu[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBETUV | {} | PBETUV | V |

Per O: fields certified invariant (by index: 0=sigma[W_in], 1=mu[W_in], 2=sigma[W_h1], 3=mu[W_h1], 4=unit_lr[W_in], 5=unit_lr[W_h1], 6=sigma[W_out], 7=mu[W_out]); cells = certified cells / distinct affine pieces of the exact solution on the box of O.

| O (free groups) | cells/pieces | ORACLE | (a) | (a0) | (c1) | (c2) | (b) | (d) | (f) | CONTROL |
|---|---|---|---|---|---|---|---|---|---|---|
| {} | 1/1 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 |
| P | 2/2 | 123567 | - | - | - | - | - | 123567 | - | 013467 |
| B | 2/2 | 123567 | - | - | - | - | - | 123567 | - | 01234567 |
| E | 2/2 | 23567 | - | - | - | - | - | 23567 | - | 23567 |
| T | 2/2 | 567 | - | - | - | - | - | 567 | - | 23567 |
| U | 2/2 | 012467 | 0124 | 0124 | - | 0124 | - | 012467 | - | 01234567 |
| V | 2/2 | 013467 | 014 | 014 | - | 014 | - | 013467 | - | 0123456 |
| PB | 4/3 | 123567 | - | - | - | - | - | 123567 | - | 013467 |
| PE | 2/2 | 23567 | - | - | - | - | - | 23567 | - | 367 |
| PT | 4/4 | 567 | - | - | - | - | - | 567 | - | 367 |
| PU | 4/4 | 1267 | - | - | - | - | - | 1267 | - | 013467 |
| PV | 4/4 | 1367 | - | - | - | - | - | 1367 | - | 01346 |
| BE | 4/3 | 23567 | - | - | - | - | - | 23567 | - | 23567 |
| BT | 5/4 | 567 | - | - | - | - | - | 567 | - | 23567 |
| BU | 4/4 | 1267 | - | - | - | - | - | 1267 | - | 01234567 |
| BV | 4/4 | 1367 | - | - | - | - | - | 1367 | - | 0123456 |
| ET | 5/4 | 567 | - | - | - | - | - | 567 | - | 23567 |
| EU | 4/4 | 267 | - | - | - | - | - | 267 | - | 23567 |
| EV | 4/4 | 367 | - | - | - | - | - | 367 | - | 2356 |
| TU | 4/4 | 67 | - | - | - | - | - | 67 | - | 23567 |
| TV | 4/4 | 67 | - | - | - | - | - | 67 | - | 2356 |
| UV | 4/4 | 01467 | 014 | 014 | - | 014 | - | 01467 | - | 0123456 |
| PBE | 4/3 | 23567 | - | - | - | - | - | 23567 | - | 367 |
| PBT | 10/6 | 567 | - | - | - | - | - | 567 | - | 367 |
| PBU | 8/6 | 1267 | - | - | - | - | - | 1267 | - | 013467 |
| PBV | 8/6 | 1367 | - | - | - | - | - | 1367 | - | 01346 |
| PET | 4/4 | 567 | - | - | - | - | - | 567 | - | 367 |
| PEU | 4/4 | 267 | - | - | - | - | - | 267 | - | 367 |
| PEV | 4/4 | 367 | - | - | - | - | - | 367 | - | 36 |
| PTU | 8/8 | 67 | - | - | - | - | - | 67 | - | 367 |
| PTV | 8/8 | 67 | - | - | - | - | - | 67 | - | 36 |
| PUV | 8/8 | 167 | - | - | - | - | - | 167 | - | 01346 |
| BET | 10/6 | 567 | - | - | - | - | - | 567 | - | 23567 |
| BEU | 8/6 | 267 | - | - | - | - | - | 267 | - | 23567 |
| BEV | 8/6 | 367 | - | - | - | - | - | 367 | - | 2356 |
| BTU | 10/8 | 67 | - | - | - | - | - | 67 | - | 23567 |
| BTV | 10/8 | 67 | - | - | - | - | - | 67 | - | 2356 |
| BUV | 8/8 | 167 | - | - | - | - | - | 167 | - | 0123456 |
| ETU | 10/8 | 67 | - | - | - | - | - | 67 | - | 23567 |
| ETV | 10/8 | 67 | - | - | - | - | - | 67 | - | 2356 |
| EUV | 8/8 | 67 | - | - | - | - | - | 67 | - | 2356 |
| TUV | 11/8 | 67 | - | - | - | - | - | 67 | - | 2356 |
| PBET | 10/6 | 567 | - | - | - | - | - | 567 | - | 367 |
| PBEU | 8/6 | 267 | - | - | - | - | - | 267 | - | 367 |
| PBEV | 8/6 | 367 | - | - | - | - | - | 367 | - | 36 |
| PBTU | 20/12 | 67 | - | - | - | - | - | 67 | - | 367 |
| PBTV | 20/12 | 67 | - | - | - | - | - | 67 | - | 36 |
| PBUV | 16/12 | 167 | - | - | - | - | - | 167 | - | 01346 |
| PETU | 8/8 | 67 | - | - | - | - | - | 67 | - | 367 |
| PETV | 8/8 | 67 | - | - | - | - | - | 67 | - | 36 |
| PEUV | 8/8 | 67 | - | - | - | - | - | 67 | - | 36 |
| PTUV | 22/16 | 67 | - | - | - | - | - | 67 | - | 36 |
| BETU | 20/12 | 67 | - | - | - | - | - | 67 | - | 23567 |
| BETV | 20/12 | 67 | - | - | - | - | - | 67 | - | 2356 |
| BEUV | 16/12 | 67 | - | - | - | - | - | 67 | - | 2356 |
| BTUV | 26/16 | 67 | - | - | - | - | - | 67 | - | 2356 |
| ETUV | 26/16 | 67 | - | - | - | - | - | 67 | - | 2356 |
| PBETU | 20/12 | 67 | - | - | - | - | - | 67 | - | 367 |
| PBETV | 20/12 | 67 | - | - | - | - | - | 67 | - | 36 |
| PBEUV | 16/12 | 67 | - | - | - | - | - | 67 | - | 36 |
| PBTUV | 58/24 | 67 | - | - | - | - | - | 67 | - | 36 |
| PETUV | 22/16 | 67 | - | - | - | - | - | 67 | - | 36 |
| BETUV | 58/24 | 67 | - | - | - | - | - | 67 | - | 2356 |
| PBETUV | 58/24 | 67 | - | - | - | - | - | 67 | - | 36 |

Negative controls on this box:
- row 16 at -2 (O = U): oracle moves mu[W_h1]: True; the dual-support-only control certifies it: True; real tests certifying it: none
- rows 3/9/13 at +1/2 (O = T): oracle moves sigma[W_h1]: True; the control certifies it: True; real tests certifying it: none

Full box: 58 certified cells, 0 open, 24 distinct affine pieces. Wall 38.2s.

### Violations by test (expected: only the two unsound controls)

- one-sided E, T (P166's box): CONTROL dual-support-only (unsound): 120; e.g. O=P sigma[W_in]; O=P unit_lr[W_in]; O=B sigma[W_in]; O=B unit_lr[W_in]; O=T mu[W_h1]; O=T sigma[W_h1]
- T two-sided [-1/2, 1/2]: CONTROL dual-support-only (unsound): 120; e.g. O=P sigma[W_in]; O=P unit_lr[W_in]; O=B sigma[W_in]; O=B unit_lr[W_in]; O=T mu[W_h1]; O=T sigma[W_h1]
- E two-sided [-1/2, 1/2]: CONTROL dual-support-only (unsound): 120; e.g. O=P sigma[W_in]; O=P unit_lr[W_in]; O=B sigma[W_in]; O=B unit_lr[W_in]; O=T mu[W_h1]; O=T sigma[W_h1]
- E and T two-sided: CONTROL dual-support-only (unsound): 120; e.g. O=P sigma[W_in]; O=P unit_lr[W_in]; O=B sigma[W_in]; O=B unit_lr[W_in]; O=T mu[W_h1]; O=T sigma[W_h1]
