# F200-V21: computational check of the coincidence theorem

`F200-V21 | NEGATIVE | the stage-dual sign test is not a sound criterion-free classifier: 34 of 152 "criterion-free" coefficients move under bounded exact re-solves; where the feasible set has a greatest element nothing moves`

Master bbf02df, verified core built (elan 4.34.1, GMP 6.3.0). No engine edits.

## Method (`coincidence.py`, `run_all.sh`, `summarise.py`; raw output in `results/`, table in `summary.txt`)

- Units: every maximised variable of every `_solve_axis` call logged (`solve.solve_log`) in the final solve of 10 zoo
  derivations (23 calls, 326 coefficients). Desiderata calls are classified on the branch of the union that reproduces
  the logged solution.
- Sign test: the engine's exact stage dual of v gives v <= beta - sum g_u x_u over earlier-maximised u.
  g = 0: criterion-free (the value is v's unconditional maximum; checked by LP on every one). All g_u < 0:
  free given upstream-first. Some g_u > 0: order-dependent.
- Re-solves: the engine's `_solve_axis_unlogged` on the reversed order and 6 random orders (exact), 2 shuffles of the
  desiderata tuple, and two strictly monotone rivals (sum; position-weighted sum) by float LP, a coefficient moving if
  its range over the optimal face is not its value (1e-6).
- Hard move: a bounded order, a desiderata shuffle or an unboxed rival. Soft: only through an unbounded order's ray or
  a rival boxed 10 below the solution (no rival optimum exists on the set).

## Counts

| class | n | hard-moved | soft only | never moved |
|---|---|---|---|---|
| criterion-free | 152 | 34 | 55 | 63 |
| free given upstream-first | 0 | - | - | - |
| order-dependent | 174 | 41 | 106 | 27 |

- **Kill: 34** (DeepTransformerAdam 12, DeepTiedAdam 12, MlpPositionsAdam 8, PrenormTanhHalfSgd 2). 26 are exact
  permuted-order solves; the 8 MlpPositions ones are non-unique sum optima.
- Excluding coefficients a later stage's dual trades against (g > 0): 70, of which 15 still hard-move. One dual per
  stage does not see every trade (degenerate duals).
- Whole-set test: in the 5 calls where every coefficient sits at its unconditional maximum (a greatest element; 23
  coefficients) none moved, hard or soft. This is the statement the data supports.
- **Control fails for 27** order-dependent coefficients (13 on GptAdam width): there every order tried was unbounded
  and the rivals boxed, and the ray did not include them. No bounded rival existed to move them.
- Desiderata shuffles: 18 runs, nothing moved.
- No stage dual had a favourable sign: the upstream-first class is empty on these graphs.

## Limits

- 7 orders per call; the two rivals are float LPs; 55 permuted solves were unbounded and give no rival value.
- "Criterion-free" here is the per-coefficient reading (absolute stage dual). The kill is of that reading, not of the
  whole-set statement.
