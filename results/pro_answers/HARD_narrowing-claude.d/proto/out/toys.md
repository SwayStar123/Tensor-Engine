### Toy: unbounded losing leaf (P305 c)

- x <= 0, {y <= 0 | x <= -1}: lex max over the union = ['0', '0']; modelled engine outcome = rejected (executed on the engine through `solve._solve_axis`: raises `Unbounded` in both cases)
- control x <= 0, {y <= 0 | x <= 0}: lex max over the union = ['0', 'inf']; modelled engine outcome = rejected (executed on the engine through `solve._solve_axis`: raises `Unbounded` in both cases)

### Toy: fallback (P166 b)

Oracle disagreements (grid vs cells) or open cells: none

| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | SOUND | 1 | 0 | 5 | 1 | 0 | 0 | 0.00 |
| (a0) corner, no guard | **1 VIOLATIONS** | 1 | 0 | 5 | 1 | 0 | 0 | 0.00 |
| (b) I1 one cell | SOUND | 1 | 0 | 3 | 1 | 4 | 2 | 0.00 |
| (d) I4 split | SOUND | 1 | 0 | 10 | 7 | 21 | 5 | 0.00 |
| (e) I4 per prefix | SOUND | 1 | 0 | 14 | 11 | 21 | 5 | 0.00 |
| (f) component + guard | SOUND | 1 | 0 | 4 | 1 | 0 | 0 | 0.00 |
| CONTROL endpoint-field (unsound) | **1 VIOLATIONS** | 1 | 0 | 5 | 1 | 0 | 0 | 0.00 |
| CONTROL single-toggle (unsound) | **1 VIOLATIONS** | 1 | 0 | 3 | 1 | 0 | 0 | 0.00 |

(pairs = (O, field) over 2 subsets O and 1 fields; the oracle has 1 invariant pairs.)

Inclusion-minimal supports (R such that the field is certified with every group outside R free); `-` = never certified:

| field | ORACLE | (a) corner + guard | (a0) corner, no guard | (b) I1 one cell | (d) I4 split | (e) I4 per prefix | (f) component + guard | CONTROL endpoint-field (unsound) | CONTROL single-toggle (unsound) |
|---|---|---|---|---|---|---|---|---|---|
| minus_x | Z | Z | {} | Z | Z | Z | Z | {} | {} |

Per O: fields certified invariant (by index: 0=minus_x); cells = certified cells / distinct affine pieces of the exact solution on the box of O.

| O (free groups) | cells/pieces | ORACLE | (a) | (a0) | (b) | (d) | (e) | (f) | CONTROL | CONTROL |
|---|---|---|---|---|---|---|---|---|---|---|
| {} | 1/1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Z | 3/2 | - | - | 0 | - | - | - | - | 0 | 0 |

nominal union ['0']; full box: 3 cells, 0 open, 2 pieces

### Toy: endpoints miss (P166 v6)

Oracle disagreements (grid vs cells) or open cells: none

| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | SOUND | 2 | 0 | 4 | 1 | 0 | 0 | 0.00 |
| (a0) corner, no guard | SOUND | 2 | 0 | 4 | 1 | 0 | 0 | 0.00 |
| (b) I1 one cell | SOUND | 2 | 0 | 3 | 0 | 4 | 2 | 0.00 |
| (d) I4 split | SOUND | 2 | 0 | 7 | 2 | 10 | 4 | 0.00 |
| (e) I4 per prefix | SOUND | 2 | 0 | 15 | 5 | 11 | 6 | 0.00 |
| (f) component + guard | SOUND | 2 | 0 | 4 | 1 | 0 | 0 | 0.00 |
| CONTROL endpoint-field (unsound) | **1 VIOLATIONS** | 2 | 0 | 4 | 1 | 0 | 0 | 0.00 |
| CONTROL single-toggle (unsound) | **1 VIOLATIONS** | 2 | 0 | 2 | 1 | 0 | 0 | 0.00 |

(pairs = (O, field) over 2 subsets O and 2 fields; the oracle has 2 invariant pairs.)

Inclusion-minimal supports (R such that the field is certified with every group outside R free); `-` = never certified:

| field | ORACLE | (a) corner + guard | (a0) corner, no guard | (b) I1 one cell | (d) I4 split | (e) I4 per prefix | (f) component + guard | CONTROL endpoint-field (unsound) | CONTROL single-toggle (unsound) |
|---|---|---|---|---|---|---|---|---|---|
| x | T | T | T | T | T | T | T | T | T |
| y | T | T | T | T | T | T | T | {} | {} |

Per O: fields certified invariant (by index: 0=x, 1=y); cells = certified cells / distinct affine pieces of the exact solution on the box of O.

| O (free groups) | cells/pieces | ORACLE | (a) | (a0) | (b) | (d) | (e) | (f) | CONTROL | CONTROL |
|---|---|---|---|---|---|---|---|---|---|---|
| {} | 1/1 | 01 | 01 | 01 | 01 | 01 | 01 | 01 | 01 | 01 |
| T | 2/2 | - | - | - | - | - | - | - | 1 | 1 |

nominal union ['0', '0']; full box: 2 cells, 0 open, 2 pieces

### Toy: coupling x<=a, x+y<=1, y<=1 (P153)

Oracle disagreements (grid vs cells) or open cells: none

| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | SOUND | 2 | 0 | 4 | 0 | 0 | 0 | 0.00 |
| (a0) corner, no guard | SOUND | 2 | 0 | 4 | 0 | 0 | 0 | 0.00 |
| (b) I1 one cell | SOUND | 2 | 0 | 4 | 0 | 2 | 2 | 0.00 |
| (d) I4 split | SOUND | 2 | 0 | 4 | 0 | 2 | 2 | 0.00 |
| (e) I4 per prefix | SOUND | 2 | 0 | 12 | 3 | 4 | 4 | 0.00 |
| (f) component + guard | SOUND | 2 | 0 | 4 | 0 | 0 | 0 | 0.00 |
| CONTROL endpoint-field (unsound) | SOUND | 2 | 0 | 4 | 0 | 0 | 0 | 0.00 |
| CONTROL single-toggle (unsound) | SOUND | 2 | 0 | 2 | 0 | 0 | 0 | 0.00 |

(pairs = (O, field) over 2 subsets O and 2 fields; the oracle has 2 invariant pairs.)

Inclusion-minimal supports (R such that the field is certified with every group outside R free); `-` = never certified:

| field | ORACLE | (a) corner + guard | (a0) corner, no guard | (b) I1 one cell | (d) I4 split | (e) I4 per prefix | (f) component + guard | CONTROL endpoint-field (unsound) | CONTROL single-toggle (unsound) |
|---|---|---|---|---|---|---|---|---|---|
| x | A | A | A | A | A | A | A | A | A |
| y | A | A | A | A | A | A | A | A | A |

Per O: fields certified invariant (by index: 0=x, 1=y); cells = certified cells / distinct affine pieces of the exact solution on the box of O.

| O (free groups) | cells/pieces | ORACLE | (a) | (a0) | (b) | (d) | (e) | (f) | CONTROL | CONTROL |
|---|---|---|---|---|---|---|---|---|---|---|
| {} | 1/1 | 01 | 01 | 01 | 01 | 01 | 01 | 01 | 01 | 01 |
| A | 1/1 | - | - | - | - | - | - | - | - | - |

nominal union ['0', '1']; full box: 1 cells, 0 open, 1 pieces

### Toy: duplicate rows (joint dependence)

Oracle disagreements (grid vs cells) or open cells: none

| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | SOUND | 6 | 1 | 8 | 1 | 0 | 0 | 0.00 |
| (a0) corner, no guard | SOUND | 6 | 1 | 8 | 1 | 0 | 0 | 0.00 |
| (b) I1 one cell | SOUND | 6 | 1 | 7 | 2 | 8 | 4 | 0.00 |
| (d) I4 split | SOUND | 7 | 0 | 11 | 4 | 13 | 6 | 0.00 |
| (e) I4 per prefix | SOUND | 7 | 0 | 26 | 11 | 25 | 12 | 0.01 |
| (f) component + guard | SOUND | 5 | 2 | 8 | 1 | 0 | 0 | 0.00 |
| CONTROL endpoint-field (unsound) | SOUND | 7 | 0 | 8 | 1 | 0 | 0 | 0.00 |
| CONTROL single-toggle (unsound) | **1 VIOLATIONS** | 7 | 0 | 8 | 2 | 0 | 0 | 0.00 |

(pairs = (O, field) over 4 subsets O and 2 fields; the oracle has 7 invariant pairs.)

Inclusion-minimal supports (R such that the field is certified with every group outside R free); `-` = never certified:

| field | ORACLE | (a) corner + guard | (a0) corner, no guard | (b) I1 one cell | (d) I4 split | (e) I4 per prefix | (f) component + guard | CONTROL endpoint-field (unsound) | CONTROL single-toggle (unsound) |
|---|---|---|---|---|---|---|---|---|---|
| x | A, B | A, B | A, B | A, B | A, B | A, B | AB | A, B | {} |
| z | {} | A, B | A, B | A, B | {} | {} | {} | {} | {} |

Per O: fields certified invariant (by index: 0=x, 1=z); cells = certified cells / distinct affine pieces of the exact solution on the box of O.

| O (free groups) | cells/pieces | ORACLE | (a) | (a0) | (b) | (d) | (e) | (f) | CONTROL | CONTROL |
|---|---|---|---|---|---|---|---|---|---|---|
| {} | 1/1 | 01 | 01 | 01 | 01 | 01 | 01 | 01 | 01 | 01 |
| A | 1/1 | 01 | 01 | 01 | 01 | 01 | 01 | 1 | 01 | 01 |
| B | 1/1 | 01 | 01 | 01 | 01 | 01 | 01 | 1 | 01 | 01 |
| AB | 2/2 | 1 | - | - | - | 1 | 1 | 1 | 1 | 01 |

nominal union ['0', '0']; full box: 2 cells, 0 open, 2 pieces

### Toy: union jump (P305 v5)

Oracle disagreements (grid vs cells) or open cells: none

| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | SOUND | 2 | 0 | 6 | 2 | 0 | 0 | 0.00 |
| (a0) corner, no guard | SOUND | 2 | 0 | 6 | 2 | 0 | 0 | 0.00 |
| (b) I1 one cell | SOUND | 2 | 0 | 3 | 0 | 4 | 2 | 0.00 |
| (d) I4 split | SOUND | 2 | 0 | 13 | 4 | 21 | 5 | 0.00 |
| (e) I4 per prefix | SOUND | 2 | 0 | 21 | 7 | 22 | 7 | 0.00 |
| (f) component + guard | SOUND | 2 | 0 | 6 | 2 | 0 | 0 | 0.00 |
| CONTROL endpoint-field (unsound) | SOUND | 2 | 0 | 6 | 2 | 0 | 0 | 0.00 |
| CONTROL single-toggle (unsound) | SOUND | 2 | 0 | 4 | 2 | 0 | 0 | 0.00 |

(pairs = (O, field) over 2 subsets O and 2 fields; the oracle has 2 invariant pairs.)

Inclusion-minimal supports (R such that the field is certified with every group outside R free); `-` = never certified:

| field | ORACLE | (a) corner + guard | (a0) corner, no guard | (b) I1 one cell | (d) I4 split | (e) I4 per prefix | (f) component + guard | CONTROL endpoint-field (unsound) | CONTROL single-toggle (unsound) |
|---|---|---|---|---|---|---|---|---|---|
| x | T | T | T | T | T | T | T | T | T |
| y | T | T | T | T | T | T | T | T | T |

Per O: fields certified invariant (by index: 0=x, 1=y); cells = certified cells / distinct affine pieces of the exact solution on the box of O.

| O (free groups) | cells/pieces | ORACLE | (a) | (a0) | (b) | (d) | (e) | (f) | CONTROL | CONTROL |
|---|---|---|---|---|---|---|---|---|---|---|
| {} | 1/1 | 01 | 01 | 01 | 01 | 01 | 01 | 01 | 01 | 01 |
| T | 3/2 | - | - | - | - | - | - | - | - | - |

nominal union ['0', '1']; full box: 3 cells, 0 open, 2 pieces

### Tent-map chain (P305 verdict 4): cells against k

| k | pieces of the full solution | certified cells | open | cell attempts | exact LPs | theta-LPs | s | I4 budget 16 certifies | component test certifies |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 2 | 2 | 0 | 6 | 12 | 22 | 0.00 | ['z'] | ['z'] |
| 2 | 4 | 4 | 0 | 14 | 24 | 79 | 0.01 | ['z'] | ['z'] |
| 3 | 8 | 8 | 0 | 30 | 48 | 224 | 0.02 | ['z'] | ['z'] |
| 4 | 16 | 16 | 0 | 47 | 73 | 431 | 0.07 | - | ['z'] |
| 5 | 32 | 32 | 0 | 79 | 120 | 873 | 0.16 | - | ['z'] |
| 6 | 64 | 64 | 0 | 143 | 215 | 1857 | 0.42 | - | ['z'] |
| 7 | 128 | 128 | 0 | 271 | 407 | 4053 | 1.15 | - | ['z'] |

### Violations on the toys (expected: only unguarded / control tests)

- fallback (P166 b): (a0) corner, no guard: O=Z minus_x
- fallback (P166 b): CONTROL endpoint-field (unsound): O=Z minus_x
- fallback (P166 b): CONTROL single-toggle (unsound): O=Z minus_x
- endpoints miss (P166 v6): CONTROL endpoint-field (unsound): O=T y
- endpoints miss (P166 v6): CONTROL single-toggle (unsound): O=T y
- duplicate rows (joint dependence): CONTROL single-toggle (unsound): O=AB x
