# Referee: HARD_rho_dynamics (claude answer, branch `claude/sweet-hypatia-bju5ag` @ 10d3cc7)

Refereed 2026-11-21 in a cloud VM. Independent of the answer's own referee (`.d/referee/REFEREE.md`), which I did not
rely on.

**Inputs I could not read.** `results/` is gitignored. `results/pro_prompts/HARD_rho_dynamics.md`, `verify/P162.md`
and the P301 files are on no remote branch (searched master, the answer branch, `cl-train-v42/v43`, all `cl-*`
heads). The problem and its givens are taken from the answer's own restatement (sections 1, 2.2-2.6, 6). Every
verdict about P162 / P301 below is therefore "not checked". Please push them (`git add -f`).

**Where the premises live.** `RUN_DEPTH_COHERENCE`, `DEPTH_FREE_MAKEUP`, `TRAINED_DEPTH_COHERENCE` are not on
master (3e44c25). File:line below is `origin/cl-train-v43` (1d72aaf) unless marked master.

## What I ran

| Check | Result |
|---|---|
| `lake env lean RhoDynamics.lean` from `formal/`, Lean 4.34.1, Mathlib cache | exit 0, 10 s, no warnings, no `sorry`; 27 `#print axioms`, all `[propext, Classical.choice, Quot.sound]` |
| `referee/sim.py 2500` (real weight update + forward, L = 6, c = 6^-1/2) | recursion .1415; backprop .1394, .1435, .1474 (as claimed) |
| `limit/limit_t1.py 3000` | rho_1 .1411 vs .1410, .1409, .1372; off-diag Gram 7.19 vs 7.12 ± .13; init/trained cross 1.011 vs 1.020 ± .05; init/init .214 vs .138 ± .136 (not resolved) |
| `attention/mlpsim.py 2000` | reproduces `mlpsim.out` to the digit; ODE vs finite-n mean: 2.1 %, 3.1 %, 2.6 %, 2.0 % |
| `attention/mixed.py 1500` | reproduces `mixed.out` to the digit; limit vs finite-n mean: 1.6, 1.3, 3.7, 4.4, 0.1, 2.2 % |
| Mine, out of sample: `referee/sim.py` backprop vs both recursions, n = 2000, 3 seeds | L = 8, c = 3: .1072 vs .1067, .1003, .1162. L = 8, c = .02: .1610 vs .1642, .1478, .1557. eta2 = 0, c = 3: .0286 vs .0248, .0249, .0377. eta = (.05, .05): .0020 vs .0020, -.0036, -.0004 (below the null) |
| `depth_factors(derive_for(deep_transformer(), ADAM), ADAM, 4, 32, RunCoherence(1/10, 0))` on v43 | hidden `lr`, `init_std`, `multiplier`, `weight_decay`: (e_ind, e_coh) = (0, 0); `res_* op multiplier` and every hidden `eps`: (-1/2, -1). "Law E" confirmed by a derive call (the answer had it from goldens only) |
| Hand re-derivation | recursion LIMIT.md 2.1 (i)-(iv); Theorem A Lemmas 1-3 and (a)-(d); MLP small-lr term rho_2; uniform-attention c0 -> 0 closed form |

Not rerun: the T = 5 / 20 loops (`numerics/exps.py`, 276 loops, n = 256, L <= 256), `record.py`, `mixed32.py`,
`asym.py` / `volterra.py`. `mlpsim.py` does not run as shipped (`sys.path` points at a `../th1` that does not exist;
needs `PYTHONPATH=../limit`).

## Verdict table

| # | Claim | Verdict | Basis |
|---|---|---|---|
| 1 | Theorem A: rho_1 >= c1 > 0 for every L >= 2, c > 0 (ReLU MLP, one sign step, width first) | **Correct for the limit recursion. Open for networks.** | Every step checked by hand, including the one the write-up skips (Lemma 3 needs E[1{zeta>0} Zhat1 f(uhat)] = 0, true by oddness of f). c1 = 4.72e-4 recomputed. See "Theorem A" below |
| 2a | Bounded makeup under the engine's Adam law forces c = Theta(1/L) | **Correct in Theorem A's class at T = 1.** Elsewhere a premise | Follows from 1 plus Lemma 3's energy bounds; algebra is Lean's `multiplier_bound_pooled` / `ratio_floor_pooled` |
| 2b | The engine's rho = 0 end has makeup growing like sqrt(L) | **Correct, same scope.** Already a published claim | The rho = 0 end under Adam is (alpha, gamma) = (1/2, 0): TP VI's "scaling only the blocks" (`docs/papers/tp6.md:102`), unstable by Claim 7.2 (`tp6.md:147`, alpha + gamma < 1). The answer cites tp6 only to exclude Depth-muP and misses this |
| 3 | T = 1, L -> infinity: 2-D ODE (MLP), closed form (uniform attention), quadrature (mixed); 0.5-4.5 % agreement | **Supported as a heuristic limit.** Range reproduced: 0.1-4.4 % | Two cases re-derived by hand, both match. The 3.7-4.4 % rows exceed the 1-3 % seed scatter: finite-L bias at L = 16, not noise. The 0.5 % (L = 32) figure not rerun |
| 4 | "Today's premise is wrong at T = 1" | **Mathematics correct, attribution wrong.** No shipped premise is refuted, no coefficient moves | See "Which premise" below |
| 5 | rho depends on base constants and the branch factor | **Correct at T = 1** (rho_1 is a function of (e1, e2, A); c enters through A). P162 part not checked | Scan: rho_1 from .163 to .0645 over c at L = 32. Reporting rho from tuned constants: **no**, see below |
| 6 | T >> 1 premise P+ plus drift-share floor | **Not well-posed as a shipped premise; evidence partial** | See "T >> 1" below |
| 7 | 27 Lean theorems | **Compile; non-vacuous; verify nothing the engine computes** | See "Lean" below |

## Theorem A (item 1)

Checked: the recursion (Stein form of Zdot, the single `W1_l^T` and `W2_l^T` images, theta = sqrt(2/pi) omega, the zero
projection coefficient at init); sign structure by induction; kappa_l >= sigma1 (1 + omega_l) / (2 sqrt(2 pi)) by Jensen
(E[1{x>0} y_+] is linear in the correlation by Price's theorem; checked at omega = -1, 0, 1); r_ll' >= sqrt(l / l');
sum_{l<l'} sqrt(l / l') >= L (L - 1) / (3 sqrt 2); the diagonal bound C_d.

Limits of the statement:
- B = 1, probe = the training input, frozen embedding, independent frozen scalar readout with f_0 -> 0, eps = 0,
  eta2 > 0. Each is used.
- c1 is not informative. At eta = (.5, .7) it is 4.7e-4 against a true minimum of about .064. At eta = (.05, .05) it is
  4.2e-6 and the true value (.002) is already below the finite-width null at n = 2000 (my run: -.0036, -.0004, .0020).
- Existence of the law-E fixed point "by continuity of rho_1 in c" is asserted, not written. Uniqueness is not
  addressed: where rho_1 falls with c (larger lr) the map c -> c_hat (L J(c))^-1/2 is increasing in c.

**The open exchange, precisely.** The T = 1, B = 1 program applies four functions that TP IVb Assumption 2.3.2
(`docs/papers/tp4b.md:142`: phi', Q pseudo-Lipschitz) excludes: sgn on delta_{l+1}, sgn on b_l, sgn on v_l^0, and the
step phi' = 1{z > 0}. Open is: lim_n of the exact network = lim_eps lim_n of the smoothed network. Remark 2.8.4
(`tp4b.md:152`) only expects it. Two things the answer underplays:
- The eps-limit of the limit object is not unique. A softplus-type smoothing gives sgn(phi(z^0)) = 1 on dead units and
  a different recursion. The claim must be stated for the exact ReLU zero set (b_l = 0 exactly, sgn(0) = 0), which is
  also what holds at finite n.
- So "PROVED*" is "proved for a recursion, conjectured for the network, confirmed by simulation at L <= 32, n <= 3000".

**Can it be closed?** For T = 1, B = 1, likely yes, without new theory:
- The update is exactly rank one, sgn(a) (x) sgn(b): no entrywise nonlinearity on n^2 entries.
- Each sgn argument has a nondegenerate Gaussian limit law (variances p_{l+1}, sigma2^2 p_{l+1}, 1), or is exactly zero
  on the dead set at finite n too.
- So: sandwich sgn by Lipschitz sgn_eps; the fraction of coordinates in the eps-band is <= C eps + o(1); the error
  propagates through O(1) operator norms as O(sqrt eps) in RMS. A finite induction over 2L sign vectors.
- It needs the init-time forward/backward limit with the ReLU step as its base case. Check that against the TP sources
  in `docs/papers/`, not from memory. `claims/adam_relu.py` / `Proofs/AdamRelu` may already hold the pattern.

Not closable this way: B >= 2 (entrywise sgn of a sum of outer products), T >= 2, and exact-sign attention Q/K, where
the answer itself shows the exchange fails (4.5).

## Which premise (item 4)

The refuted sentence, "init parts of the writes are orthogonal on the trained stream", is the prompt's conjecture (C1 in
`numerics/RESULTS.md`), not an engine `Stated`:

| Engine text | Says | Touched? |
|---|---|---|
| `INIT_STREAM_BRANCH_ORTHOGONALITY`, `assumptions.py:1735` master / `:1827` v43 | stream/branch cross moment 0 **at init**, width first | No. LIMIT.md 1.1 re-derives it |
| `DEPTH_COHERENCE`, `assumptions.py:876` master / `:906` v43: HORTH | branch orthogonal to incoming stream **at init** (`ThmHalf.lean:57`, "base point") | No |
| same: HDEPTH | prop-channel depth sum <= kappa x diagonal (`ThmHalf.lean:60-62`) | No. kappa > 1 is allowed; the result says kappa - 1 = Theta(1) at c ~ lr ~ L^-1/2 |
| same: "a sign-flip symmetric init map given history gives both" (kappa = 1) | conditional on a history invariant under the flip | Not false. `Sym.lean:14-17` already says it does not hold for real training. The answer quantifies the failure |
| `TRAINED_DEPTH_COHERENCE` `:923`, `RUN_DEPTH_COHERENCE` `depth_law.py:28`, `DEPTH_FREE_MAKEUP` `depth_law.py:40` | U_l is the whole write, init included; no split | No |

The "9 / 47 / 77 %" are small-lr continuum quadratures at c ~ lr ~ L^-1/2, B = 1, probe = train. Not simulated. The one
simulated point (L = 6, a = 1.2) gives (0.21 + 2.02) / 7.19 = 31 %, and its init/init term is not resolved. The answer's
own T >= 2 runs show the init/trained cross term **negative** (-0.39 of the trained term at T = 5, width-independent)
and unresolved at T = 1 with B = 256 on a held-out probe (0.24 ± 0.44). The percentages say nothing about a tuning
horizon.

## Reporting rho from tuned base constants (item 5)

No, not as an engine output. A theory-derived constant would be allowed (unit-scaling constants are quadratures), but:
- The only derived value is T = 1, B = 1, probe = train, sign, frozen embedding, scalar read. The law needs rho at the
  tuning horizon, and the answer's numerics show it moves with T (trained-part coherence .52 -> .39), teacher, batch
  history (3-5x at B = 1) and optimizer.
- A = (cL)^2 sigma1^2 sigma2^2 / q0 contains the branch constant being transferred: a closed loop with no uniqueness
  proof, and one seed with two fixed points.
- It would be constant estimation at the wrong horizon.

What is consistent with "the job ends at coefficients": keep (rho_0, g) asserted; say in `RUN_DEPTH_COHERENCE` that
rho_0 belongs to the base constants (retune them, re-assert it); keep rho_1(e, A) as a test oracle only.

One consequence the answer does not draw. `depth_law`'s factor differs from a pure exponent only for L near
L* = (1 - rho) / rho, and that is where rho is least constant: `record.out`, eta = (.3, .3), c_hat = 3 has rho .053 ->
.031 over L = 4 -> 64, a 20 % error in the branch factor at L = 64 if g = 0 is asserted at L0 = 4. Past L* only the
exponent matters. This is inside "(rho_0, g) asserted", so nothing moves.

## T >> 1 (item 6)

Well-posedness:
- "Drift" and "noise" are defined by the Tensor Programs decomposition, so only in the width limit. At finite n the
  runs measure the init-map split, which "coincides with noise/drift only as cL stays bounded".
- The implication P+ => J = Theta(L) needs the pooled noise/drift sum to vanish (`hNA`). The answer's own F7 says it
  does not for T >= 2 unless c = Theta(1/L): the conclusion is assumed on the way in. The replacement text's "assumed
  negligible" sits beside a measured -0.38..-0.40.
- Since Q - D = off(U, U) with no hypothesis, P+ plus the share floor plus `hNA = 0` is rho_T >= k / B. That is
  `TRAINED_DEPTH_COHERENCE` (`assumptions.py:923`) with more parts, each unmeasurable. The answer concedes this (V5).

Evidence at T = 5 / 20:
- c* slope reaches -0.96 ± 0.08 / -0.93 ± 0.03 only in the two eta = 1 rows (rho about 0.3, J = 23 at L = 64). The other
  five rows are at -0.51..-0.76: J ~ 1, not yet asymptotic. They are consistent with the claim and do not test it.
- n = 256 with L <= 256, one teacher, sign only, three seeds, null not calibrated at these operating points.
- The 6 non-converged loops (one period-2 cycle .041 <-> .069, five near tolerance) and the two-fixed-point seed
  (.036 apart at rho about .076) all sit at eta = 0.3, in the crossover. They do not threaten the exponent. They do show
  the closed-loop value of rho is not single-valued per realisation, which is fatal for "rho as a function of the
  constants" (item 5).
- The open loop (eta depth-free, c = L^-1/2: stream norm^2 x373 at L = 64) is the strongest evidence in the folder,
  and it is the engine's rho = 0 end. It was run on a reimplementation, not the shipped path.

Verdict: supports "J grows, the rho = 0 end is unstable" at T = 5, 20 for this family. Does not support a
depth-constant rho_T (slope +0.10 ± 0.01 at fixed cL). Not enough for a findings entry beyond T = 1.

## Engine work items

1. **Shipped-path test of the rho = 0 end** (the next step, see end).
   - Code: `depth_law.py:136-174` (`depth_factors`), `_solution` at `Coherence.INDEPENDENT`.
   - Test: new `tests/test_depth_write_gram.py`. ReLU-MLP stack as a `GraphModel` from a traced module, coefficients
     from `derive(..., depth_coherence=INDEPENDENT)` under Adam, `EngineOptimizer`, L in {4, 16, 64}, T in {1, 5, 20},
     Q and D from executed residual outputs. Prediction from the derivation: makeup depth-free. Theorem A predicts
     growth and rho_1 >= the recursion's value.
   - Oracle at T = 1: the deterministic recursion (`attention/mlp.py`), band from >= 10 seeds at the operating point.
   - Negative controls: the coherent end (makeup flat, c slope -1); random-sign updates (rho stays at init); zero-init
     last map at T = 1, B = 1 (rho = 1); a linear unit (no floor claimed).
   - The shipped Adam has eps > 0: show eps / |g| small, or the test validates the sign path only.
2. **Say what the rho = 0 assertion contradicts.** `depth_law.py:28-38` and `ASSERTED_DEPTH_COHERENCE`
   (`assumptions.py:933`): under a scale-invariant step with depth-free hidden lr at both ends, independent summing is
   TP VI's (1/2, 0), unstable by Claim 7.2, and false after one sign step for dense ReLU two-matrix units (limit
   recursion, exchange open). Add after item 1 confirms it. Read the condition from the law's own exponents (hidden
   `lr`: e_ind = e_coh = 0), never from names.
   - Test: `tests/test_depth_law.py`, "prenorm adam" with `RunCoherence(0, 0)` carries the statement.
   - Negative control: "prenorm sgd" (lr (1/2, 1), step linear in the gradient) and `deep_alpha_half` (lr moves with
     depth) do not.
3. **Record it in `tests/references.py:425-458`.** Every recorded reference has "own" aligned. Add: the engine's
   independent end under Adam = (alpha, gamma) = (1/2, 0), against TP VI Claim 7.2 (`tp6.md:147`) and Complete(d)P's
   hidden lr m_L^(alpha - 1) (`complete_d_p.md:122`). Fix the docstring at `tests/test_desiderata.py:1408-1418`
   ("Complete(d)P's side": only the multiplier matches, the lr does not).
4. **`RunCoherence` refuses a negative drift** (`depth_law.py:65-66`). Rising rho occurs: +0.10 ± 0.01 at T = 5, fixed
   cL; law-E rows of `record.out` have g(4 -> 32) from -0.13 to +0.16; the T = 1 cusp term gives g < 0 asymptotically.
   Allow g < 0 (the rho <= 1 check at `:71-72` already guards it) and fix "max(1/2, 1 - g/2)" at `:36-37`.
   - Test: ratio equals the formula for g = -1/10. Negative control: a g that pushes rho past 1 raises.
5. **`RUN_DEPTH_COHERENCE` text** (`depth_law.py:28-38`): add "and of the base constants" to "a property of the run".
   Do not adopt the answer's longer replacement.
6. **`DEPTH_COHERENCE` text** (`assumptions.py:906-921`): after "a sign-flip symmetric init map given history gives
   both", add that real training is not such a history (as `Sym.lean:14-17`). One clause.

Not to adopt: `FRESH_LAST_MAP`, `POSITIVE_DRIFT_KERNEL`, rules R3 / R4 as derivation inputs (per-primitive "floor"
flags proved for ReLU only, at one step), and the refusal list of section 6.

## Lean items

Statement review (quality bar, `docs/cloud_tasks.md:44-53`):

| Theorems | Bounds what | Hypotheses that can fail | Nondegenerate? | Prose overstates? |
|---|---|---|---|---|
| `Q_sub_D`, `rho_mul`, `Q_le`, `rho_bounds` | a closed form: any finite family in an inner product space | none (L > 1, D > 0 for the bounds) | yes | no |
| `split_pooled`, `split`, `rho_mul_split`, `rho_eq_drift_mul_share(')`, `D_add` | closed form | `hNA` (pooled noise/drift = 0): false for T >= 2 by the answer's own F7 | yes | yes: "the observable `RUN_DEPTH_COHERENCE` names" has no Lean object behind it |
| `lift`, `lift_ratio` | closed form (P301's two channels) | cross sums zero | yes | P301 is not shipped |
| `offdiag_floor_pooled` | closed form | `hpos` | **near-vacuous**: given `hNN`, `hNA`, the hypothesis `hpos` is the conclusion (`rw; exact hpos`) | yes, as "positivity forces the floor" |
| `ratio_floor_pooled`, `multiplier_bound_pooled` | closed form | `hpos`, `hB`, `hmk` are Theorem A's content and the makeup premise, all assumed | yes | "forces c = Theta(1/L)": only the upper bound c <= s / sqrt(k L (L - 1)) |
| `offdiag_floor`, `Q_floor`, `D_add_le`, `ratio_floor`, `multiplier_bound` | closed form, pairwise | pairwise positivity, false at T = 20 (far pairs -0.13) | yes | duplicates of the pooled ones under a stronger hypothesis |
| `transfer_bounds`, `profile_div_tendsto`, `sqrt_profile_linear` | closed form of J(L) | none | yes (junk sqrt at b < 0 noted) | no |
| `sqrt_profile_flat` | a constant function | none | **trivial** (`0 * (x - 1)` in the statement) | yes |
| `lag_sum`, `ar1_offdiag`, `ar1_bound`, `ar1_offdiag_le` | P162's lattice kernel | none | yes | not an engine object |
| `loop_root_exists`, `loop_unique`, `loop_root_le` | a quadratic of a law the engine does not ship | none | yes | the answer says "not for merging". Agreed |

None bounds the executed network, the engine's model or a limit. `tensor_engine/claims/` has no claim for `depth_law`
at all, so there is nothing for them to verify yet. Theorem A itself is not formalised.

Bridging to `formal/TensorEngine/Proofs/TrainedDeep/`:
1. A claim first (`tensor_engine/claims/`, generated into `Generated/`): `DepthFactor.at` and `.bounds`
   (`depth_law.py:88-90, 162-163`). Then `transfer_bounds` plus `Real.rpow` monotonicity proves the bounds for either
   sign of e_coh - e_ind, and `profile_div_tendsto` the asymptotic exponent that
   `test_a_positive_rho_recovers_the_coherent_exponent_asymptotically` checks numerically. This is the only route by
   which these theorems verify an engine computation.
2. Instantiate the Gram identity on `PNNet`: U_l = `kres` * `b` l, with `xs j = xs 0 + kres * sum b` (`Net.lean:139,
   147`), so Q = n * `ms`(xs L - xs 0). Needs `ms` / `crossN` (`TrainedDeep/Basic.lean:63`) as norm and inner product
   on `EuclideanSpace ℝ (Fin n)`, `Fin L` against `range`, and pooling over ω with E = L^2(Ω; R^n) against
   `integral_norm_sum_sq` (`DepthRay/Prefix.lean:74`, PR #372).
3. HDEPTH is then `Q <= kappa * D` on the prop channel: `rho_mul` gives kappa - 1 = (L - 1) rho_prop. That ties the
   answer's 3.3 to an existing hypothesis and is the one statement here with engine content.
4. Theorem A in Lean (arcsine law, E[1{x>0} y_+], the sqrt(l / l') sum, the recursion) is a theorem about a separate
   model until a width-limit theorem ties the recursion to `PNNet`: the open exchange above. Do not start it before 1-3.

Drop before any merge: `loop_*`, `ar1_*` / `lag_sum*`, `lift*`, `sqrt_profile_flat`, the five pairwise variants,
`offdiag_floor_pooled` as a headline.

## Rejected claims

- F1 as "today's premise is wrong": no shipped premise says it (table above).
- "D2 discharges `TRAINED_DEPTH_COHERENCE`'s exponent": only at T = 1, B = 1, in the limit recursion. At the horizon it
  is the same assumption split into unmeasurable parts.
- The four replacement `Stated` texts and rules R1-R4 as an engine rule.
- "PROVED*" read as a theorem about networks. Also "the limit object": it depends on the smoothing.
- "9 / 47 / 77 % of the coherence" as a fact about trained runs.
- "(2.1)-(2.4) are about the observable `RUN_DEPTH_COHERENCE` names" as a tie to the engine.
- "rho* -> a positive constant" from the loops: two of seven rows reach J >> 1; rho rises with L where resolved.
- Attention under law E ("rho_1 ~ 1/(cL), coherent exponent the only self-consistent one"): heuristic, not checked,
  not accepted.
- rho_1(e, A) as anything but a test oracle.
- Not checked, so neither accepted nor rejected: everything attributed to P162 / P301; LOOP.md; the cusp coefficient;
  large-lr corners; the uniform-attention closed form at A > 0; the Q/K exact-sign non-self-averaging claim.

## Report

- **Overall:** accept the T = 1 core (Theorem A for the limit recursion, the makeup consequence, the T = 1 depth
  limits, the dependence on base constants). Reject its extension to the tuning horizon and its proposed engine rule.
  The Lean file is sound and disconnected from the engine.
- **Engine premise or coefficient that changes:** no coefficient. No shipped premise is refuted. What changes is the
  status of the asserted rho = 0 end under a scale-invariant optimizer (`Coherence.INDEPENDENT`,
  `RunCoherence(0, ·)`, `DepthFactor.bounds[0]`): it is TP VI's (1/2, 0), and one sign step already contradicts it for
  dense ReLU units. Plus two small ones: `RunCoherence` must admit g < 0; `RUN_DEPTH_COHERENCE` should name the base
  constants.
- **Most valuable next step:** work item 1. Run the engine's own rho = 0 coefficients under Adam on the shipped path
  (`GraphModel` + `EngineOptimizer`) over depth, with the T = 1 recursion as oracle and the four negative controls.
  It decides whether an end the engine ships is ever a valid transfer rule, using the shipped code rather than the
  answer's reimplementation.
