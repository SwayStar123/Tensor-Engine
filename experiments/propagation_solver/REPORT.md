# Propagation solver: measurements and design (research, master bbf02df)

Question: can a propagation solver with dual emission replace a large part of `solve.py` and make certification
cover far more coefficients, lr / eps / wd included, by construction?

**Answer: no to both as posed; one part of the idea is worth building.**

- It cannot replace the LP: it is incomplete on the engine's own LPs, wrong on 91 of 1,175 solvable LPs of the grid
  and 128 of 1,371 of the replicas, none of 76 on the zoo ("Where it fails").
- It would not shrink `solve.py`: the LP engine is 139 of its 11,465 lines.
- It does not raise the strict count: the count is limited by row justification in the checker, not by duals.
- lr and wd need no solver at all: under Adam (the only optimizer measured for this) they read only exponents the chain already
  certifies. eps reads the backward gradient, which is a least fixed point, the one place propagation is the
  natural (and complete) solver.

## Prototype

`solver.py` (about 200 lines): bound propagation over the rows of `solve._lexicographic_solve`'s LP. Each row
bounds any one coordinate from bounds on the others; a bound records its row and parents, so each stage's maximum
comes with its dual. A cycle of rows that tightens a bound through itself is solved in closed form. The point takes
the auxiliary coordinates at their lower bounds. Output: an `lp.Certificate`, checked by `lp.verify`; the solver
is untrusted, as HiGHS is. `measure.py` runs it, `report.py` prints the tables (`results/propagation_solver*/`).

## Measurements

Strict baseline on this master: **71 of 353** solved coefficients (2 more given), not 15 of 355.

### Every LP the engine solves (probes and case-split branches included)

| set | LPs | LP solved, propagation solved | LP solved, propagation wrong | infeasible both | unbounded both |
|---|---|---|---|---|---|
| zoo + llama-dense (8 models) | 76 | 76 (990 / 990 exponents) | 0 | 0 | 0 |
| derivation grid + propagation cases (44 graphs) | 1,954 | 1,084 (17,316 exponents) | 91 | 569 | 210 |
| release replicas (6 of 9) | 1,782 | 1,243 (44,879 exponents) | 128 | 411 | 0 |

Replicas measured: K3 adam, dual, muon, moonlight; DeepSeek-V4.1 dual, headwise. Not run for time on a 4-core
session: K3 hyperp, DeepSeek-V4.1 adam and muon.

A wrong outcome is always detected: a maximum fixed too high makes the bounds cross later (`Incomplete`), so a
caller can fall back to the LP. "Infeasible both" counts outcomes only; the crossing chains were not checked as
Farkas witnesses.

### Final solves (the selected piece, `solver_certificates.certify`)

Zoo + llama-dense, 14 solves: 326 / 326 ordered exponents equal, the whole point equal on every solve, 14 / 14
certificates pass `lp.verify`. Dual support is about the LP's (transformer 138 rows against 170, mlp 37 against 28).
On the 13 single-axis zoo solves the point's forward bounds equal `Derivation.forward` on 181 / 181 tensors and its
largest change bound equals `Derivation.delta` on 171 / 171.
Replicas: none. `certificate.emit` did not finish on K3 adam or DeepSeek-V4.1 adam in 30 minutes (inside
`graph_lines`), so no replica has a final-solve, checker or lr / eps / wd row below.

### The Lean checker (`certificate.check`, strict)

The chain format needs no change: the duals go in the `step` lines.

| step duals | certified |
|---|---|
| shipped (`certificate.redual`, HiGHS) | 71 / 353 |
| propagation, raw (all base rows, all earlier targets held) | 68 / 353 |
| propagation in `redual`'s loop (rows not rejected, justified pins) | 71 / 353 |

First blockers, identical for the first and third rows: across overlap 78, depth tying 74, desideratum coverage 57,
depth 38, unstated premise 29, credit `init_coherent=#averaged` 5, other 1. All are row-justification families
(`Core/Cert.lean`, `Core/Linear.lean`, `Core/CertData.lean`); `redual` already searches every dual over the rows the
checker accepts, so no dual choice can beat it.

### lr, eps, wd (per final solve and stepped parameter, zoo + llama-dense under Adam: 177)

| coefficient | reads the gradient | its mu and sigma certified today | blocked only upstream |
|---|---|---|---|
| lr | 0 / 177 | 35 | 142 |
| wd | 0 / 177 | 35 | 142 |
| eps | 177 / 177 | 35 | 142 |

lr and wd reading no gradient is measured under Adam only; the replicas' other optimizers are unmeasured.

### Run time

HiGHS is 0.65 s of 132 s of derivation on the zoo, 13 s of 222 s on the grid and 127 s of 1,850 s on the six
replicas; propagation (pure Python, `Fraction`) takes 1.2 s, 16 s and 157 s. Neither matters: at most 7 % of a
derivation is LP time.

## Where it fails

The grid's 91 misses are in four graphs (`deep_alpha_half`, `deep_normalized_alpha_half`,
`case:transformer_head_dim_unembed`, `case:gqa_head_dim`); on the replicas every K3 case misses 31 to 33 of about 200
solvable LPs and both DeepSeek-V4.1 cases none of 282. The three inspected (one per set) have one shape: a lower-bound row on a **sum of
later exponents**.

    mu[q_norm] + sigma[k_norm] + alpha[scores] <= -1     (chain of term rows to "scores changes by O(1)")
    alpha[scores] + sigma[k_norm] >= -1/2                (scores is Theta(1) in training)

The LP adds the two rows and gets mu <= -1/2. Propagation needs a lower bound on each later exponent alone, has
none, and leaves mu at 0. The imposed residual product (`sigma[W_o] + sigma[W_v] >= 0`, `deep_alpha_half`) and K3's
router read (`sigma[norm2.weight] + sigma[router.weight] >= -1/2`) are the same shape. The other misses were not
inspected. Closing this needs elimination of several variables by one row, which is LP duality
again, not propagation. A hand-made case of the second gap (one target feeding two operands of a product) is also
unbounded for propagation; no engine LP measured hit it.

## Line counts (`tensor_engine/solve.py`, 11,465 lines)

| part | lines | with a propagation solver |
|---|---|---|
| LP engine (`_lexicographic_solve`, `_highs_model`, `_undecided`, `_certify_infeasible`) | 139 | stays: the fallback |
| conflict naming (`_minimal_conflict` .. `_infeasible`) | 154 | stays |
| `_solve_axis`, memo, row entries, `_certify_branches` | 292 | stays |
| row build (`_LPContext` .. before `_objective_order`) | 1,631 | stays: it is the rules' linear reading, which the checker replays |
| lexicographic order, exchanges (`_objective_order` .. `_deferred_params`) | 386 | stays |
| `_solve_rows`, couplings, cones, envelopes | 908 | stays |
| evaluation (`_EvalContext` to the end: sweeps, fixed points, backward, crossovers, premises) | 3,763 | stays |
| the rest (results, `derive` orchestration, eps sizing, stated premises) | 4,192 | stays |

Deleted by replacing HiGHS with propagation: **0**, because the fallback keeps every LP line (and `lp.py`'s float to
exact reconstruction, about 120 lines, which `uniqueness`, `desiderata`, `parametric_explore` and
`solver_certificates` also call). Added: about 200.

The only real duplication the measurements point at is the forward and change sweeps (`_sweep` ..
`_trained_deviations` 370 lines, `_propagate` .. `_propagate_noise` 255): the LP point already equals what they
recompute on every single-axis solve checked. Not a deletion candidate yet: the evaluator works in `Mono` over all
axes with envelopes and is the independent check of the LP; the equality is unmeasured on rays and replicas.

## Design

1. **Keep the LP and `_build_rows`.** Lexicographic order, exchanges, desiderata case splits, envelopes, couplings
   and crossovers are untouched.
2. **Certify lr and wd as rule instances on the chain** (no solver). `Optimizer.lr` is `mu - alpha - step_entry`,
   and `weight_decay` reads lr and the mu - sigma ratio; neither read the gradient in any of the 177 Adam cases. Emit
   one `coef` line per stepped parameter and field: the form over the solve's variables and the transform entry
   it instances. The core already reads the `xf` descriptor and decides update structure and rank
   (`Core/Structure.lean`, `Core/Rank.lean`); a `Coef` check replays the entry exponent, requires the read
   exponents settled (`chain_sound`'s settled set) and the entry's claim credited, and reports the coefficient
   certified or its upstream blocker. By construction lr and wd then certify exactly when their mu and sigma do.
3. **Certify the gradient by propagation, then eps and gradient-sized steps.** At fixed x* the gradient exponents
   are the least solution of `G[input] >= G[output] + backward gain`: no maximum, no lower-bound rows on sums, one
   negative coefficient per row. Lower-bound propagation is exact there and its chain is the witness path, the shape
   `Core/Gradient.lean` already proves reached (`updateAttained_sound`). Needed: backward term rows in the chain
   (`_backward` is concrete `Mono` today; no row exists), a `G` variable kind, the checker's backward replay
   producing bounds and not only attainment. eps (`ADAM_DAMPING.exponent(grad=g)`) is then a `coef` line reading
   `G`. Not prototyped: there are no backward rows to run on.
4. **The R0 blockers stay R0 work.** Across overlap, depth tying, desideratum coverage, depth and unstated premises
   block 282 of 353; nothing above touches them.

## How the checker accepts propagation certificates

Measured: unchanged, as `step` duals, with identical verdicts once run in `redual`'s loop. Since any dual is
re-checked, a propagation solver inside the core would need no soundness proof and would buy nothing.

## Risks

- Incompleteness (above): a propagation-only engine silently depends on a fallback; removing HiGHS is not on offer.
- lr / wd `coef` lines: a transform whose entry reads the gradient (SGD family, weight-relative steps, clipped
  steps) falls under step 3, not 2; the `Undetermined` returns need a refusal verdict. The transform entry's claim
  must be Lean-credited or every `coef` is blocked on one credit family.
- Gradient rows: a symbolic backward build mirrors part of `_build_rows`; stream gradients are a fixed point across
  blocks (`_backward_sweep`), and `eps_gradient`, `grad_peak` and `layer_grads` are further readings of it.
- Replica emission is listed as unfinished in `docs/todo.md` (R0) and did not complete here: every chain-side
  number above is zoo-only.

## First step

Design item 2 for lr under scale-invariant transforms: `coef lr` lines in `certificate.emit`, the `Coef` check in
the core, `tools/cert_whatif.py --strict` counting them. Expected on the zoo: 35 lr coefficients certified at once
and 142 reported with their mu / sigma blocker; wd follows with the same check.
