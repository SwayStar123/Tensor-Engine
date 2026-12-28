# Adam eps along batch and duration: preregistration (round 3), 2026-11-23

Script `experiments/eps_duration.py` (criteria in `REGISTERED`, K = 3 SE, 5 seeds = 4 dof). All outcomes are reported,
failures included. The engine's eps ~ B^-1/2 D^0 (`sde.schedule`) and Complete(d)P's sqrt(D/B) share lr, betas, steps
and "eps tracks sqrt(v)"; they differ in the premise of how sqrt(v) moves along D.

**What is and is not tested.** On the engine's weak family (`WEAK`: mean gradient ~ D^-1/2 at fixed one-sample noise)
Adam's law is invariant under the engine's eps. The same runs with the loss times sqrt(D) form the family on which the
paper's eps is the invariant one (Adam's exact scale gauge; the planted G1 control). So weak-family results verify the
invariance at finite size and that eps* tracks sqrt(v_hat). They do not decide between the rules. The premise is
tested on a fixed loss (F1).

**Primary F1 (fixed problem, family-independent).** One loss at every D (c = 1, label noise 4), rho = eps/sqrt(v_hat)
~ 1 at base. B x1 and x4, D x{1,4,16}, each rule's own run at (LR0, EPS0). Statistic: least-squares D-slope of log2
sqrt(v_hat) (median over entries, mean over run fractions 0.8..1) per seed. Prediction: a fixed loss gives no growth
(<= 0 as the state improves). The paper's factor is exact only at slope = its eps tokens exponent 1/2
(`COMPLETE_D_P_SCHEDULE["eps"]`). Pass: slope <= 3 SE above 0 and 1/2 excluded at >= 3 SE. F2 (detector): the B-slope
of the same observable equals the engine's eps batch exponent -1/2 within 3 SE.

**F3 (descriptive).** B x1, D x{1,4,16}: paper - engine log loss at the pinned D^-1/2 lr (theory: paper ahead, an lr
cut), and with lr retuned per rule and cell (grid log2 lr/LR0 in [-3, 1], tuned on design seeds 100..105, evaluated on
new seeds; every optimum must be interior). The retuned-lr shift is compared with the lr-cut factor
(1 + rho_b sqrt(m_D))/(1 + rho_b) (a per-entry step lr / (sqrt(v) + eps)). That factor assumes a homogeneous group,
which this task is not.

**C (weak family, finite size).** B x1 and x4, D x{1,4,16,64}, eps grid log2(eps/EPS0) in [-2, 3]. Round 2's departures
(eps* slope +0.001/+0.035/+0.068 at B x1/x2/x4; loss residual -0.028) are attributed to discretisation. Weak error ~
eta^2 ~ 1/K predicts them ~4x smaller over D x{4,16,64} than over D x{1,4,16}. C1: per B, a departure resolved at 3 SE
must at least halve, and both departures must lie within 3 SE at D x{4,16,64}. All per-(B, seed) slopes are reported
(range). C2: engine-shift collapse excess (mean + 3 SE) < 1/10 of the paper-shift excess. C3: rho D-slope within 3 SE of 0.
Stated approximation: only the label-noise part of the per-sample noise is fixed. The input-sampling part (W-W*) x x^T
scales like the mean gradient: ~4.6% of the label-noise variance at D x1, 0.3% at x16, so <= 0.033 octave on sqrt(v)
over D x1..16 (<= 0.008 per doubling). It is 4x smaller over D x{4,16,64}.

**Gates.** G1 (exact): loss x4 with eps x4 gives a bitwise trajectory; loss x4 moves eps* by log2 4; the planted
PAPER_EPS adds its tokens exponent (|err| < 1e-9).

**Seeds and null.** Evaluation seeds 300..304, disjoint from 0..4 (round 1), 200..204 (round 2) and 100..105
(design). Teacher seeded at seed + 50000, independent of the init. Each run is averaged over two independent data
streams. Null = the stream split at every cell used (sd of a two-stream mean = sd(a - b)/2 over seeds), propagated to
each slope or residual. SE = max(seed se, null se).

## Results (round 3; preregistration committed at 0195dcc before the run)

`python -m experiments.eps_duration --stage all --workers 4`: 769 s. Seeds 300..304; SE as registered, 4 dof.
- G1 PASS: bitwise trajectory (max diff 0.0); eps* shift 2.000000000000 (x3); planted slope +0.500000000000 (x3).
- F1 PASS (all four): sqrt(v_hat) D-slope on the fixed loss: B x1 -0.0011 (SE 0.0019) under both rules; B x4 +0.0033
  (SE 0.0013, +2.5 SE) under both. |slope| <= 0.004 against the 1/2 required (267-376 SE; 4 dof). The B x4 sign is
  positive where <= 0 was registered (unexplained). Label noise dominates this toy's gradient, so the result confirms
  the a-priori D^0; it is not evidence about a second moment that drifts in training.
- F2 PASS: B-slope -0.5014 +- 0.0013 (predicted -1/2). SE amended (see Amendment).
- F3 (descriptive), paper - engine log loss: pinned lr: D x4 -0.067 +- 0.009, D x16 -0.310 +- 0.016 (paper ahead, as
  theory says; wording amended, see Amendment); lr retuned: D x4 +0.063 +- 0.005, D x16 +0.156 +- 0.006 (engine
  ahead). All optima interior: engine log2 lr -0.5 / -1.0, paper 0 / 0. The lr shift between the rules is 0.5 / 1.0
  octave. The homogeneous-group lr-cut factor at measured rho_b = 2^0.65 gives 0.69 / 1.50; the premise does not hold
  here, so this is descriptive.
- C1 B x1 PASS: eps* slope +0.041 (SE 0.021; unresolved) -> +0.005 (SE 0.013); residual -0.014 -> +0.031 (SE 0.022).
- C1 B x4 FAIL: slope +0.061 (SE 0.019) -> +0.032 (SE 0.012, +2.6 SE). It shrank 1.9x against the registered >= 2x
  (predicted ~4x). Residual -0.072 (SE 0.019) -> +0.006 (SE 0.017). Range of all 20 per-(B, seed) slopes:
  [-0.016, +0.131]. Over D x{4,16,64} the slopes are [-0.016, +0.061].
- C2 PASS: engine-shift collapse excess -0.0010 +- 0.0012 (B1), -0.0011 +- 0.0004 (B4); paper shift +0.090, +0.087.
- C3 PASS: rho D-slope +0.0042 +- 0.0018 (B1), +0.0002 +- 0.0009 (B4).
Rounds 1-2 (exploratory, superseded): round 1 (seeds 0..4) was underpowered (gate G2 failed; loss-level test could
not fire). Round 2 (seeds 200..204): eps* slope +0.035 (2.9 SE from 0, 39 SE from 1/2); its loss-residual exactness
test failed (-3.0 SE). Its framing as a discrimination of the rules was gauge-circular (see above).
Caveats: one toy (linear regression, one group, 64 rows sharing x); weak family constructed; F3 is 5 seeds with
lr chosen on design seeds; the B x4 finite-size departure shrinks more slowly than eta^2 predicts.

## Amendment after review (2026-11-23)

The changes below were made after the registered run. The criteria are in `AMENDED`. The rerun used the same seeds
(300..304), torch 2.14.1 (registered run: 2.15.0), `spawn` workers (registered: `fork`) and 3 workers. All 212 stored
numbers reproduced bit for bit.
- Wording (F3): "theory: paper ahead, an lr cut" overstated what theory says. A larger eps cuts the per-entry effective
  lr at a common state. Whether that lowers the loss is an empirical question. Here it did at the pinned lr.
- G1, C1 bracketing: the eps* fits had kept edge and extrapolated optima. Now every eps* a gate uses must be bracketed:
  stream means, plus the per-stream fits behind the split null. If one is not, the gate is INVALID. None of the
  registered optima was unbracketed (G1: 4 curves x 3 seeds; C: 2 B x 4 D x 5 seeds, mean and both streams). G1 and C1
  are unchanged.
- F2: the registered SE pooled 15 slopes (5 seeds x 3 D, pseudo-replicated) and left out the null. Now there is one
  B-slope per seed (the mean over D), the stream-split null goes through the same statistic, SE = max(seed, null), and
  the slope must also lie >= 3 SE from 0. Result: -0.5014 +- 0.0013 becomes -0.5014, SE 0.0018 (seed 0.0010, null
  0.0018). That is -0.8 SE from -1/2 and 284 SE from 0. PASS.
- C1, C3: these gates now also require >= 3 SE from the paper premise's slope, so that a large SE cannot pass them.
  For eps* that slope is +1/2: C1 long is -37.0 SE (B x1) and -38.4 SE (B x4) from it. For rho it is -1/2: C3 is 280
  and 531 SE from it. C1 B x1 still passes, C1 B x4 still FAILS, and C3 still passes.
  C1's residual clause has no derived alternative: unresolved, it passes. So a C1 pass means the eps* slope is resolved
  from the paper premise and the departures are not resolved from the engine's values, not that they are zero.

## Amendment 2 after the second review (2026-11-23; criteria in `AMENDED_2`)

- Null SE: the D-slopes' stream-split null (C1 eps*, C3 rho, F1) had twice the variance of the least-squares slope
  (divided by Sxx, not Sxx^2, endpoints only). One helper (`_null_slope`) now takes, per seed, the slope of half the
  stream difference over every cell. That is sum_dd' w_d w_d' Cov_dd' with w_d = (x_d - mean x)/Sxx. It keeps the
  cross-cell covariance, which is not zero: a stream's data seed is the same at every cell. Point estimates are
  unchanged; SEs change. Rerun of round 3 on seeds 300..304 (`--stage all`, 1075 s): every point estimate
  reproduces. One gate flips: C3 B x1 now FAILS (rho D-slope +0.0042, SE 0.0014, 3.0 SE from 0; 0.004 octave per
  doubling). C1 B x4 still FAILS and its long-run slope is now resolved from the engine's 0: +0.032 (SE 0.008, +4.3
  SE; 62 SE from the paper's). C1 B x1 passes (+0.005, SE 0.008). F1 is unchanged (-0.0011, SE 0.0015; +0.0033, SE
  0.0013, +2.5 SE). So on the weak family at finite size the engine's invariance holds to 0.03 octave per doubling,
  not exactly.
- C1's residual null took the two cells as independent; it is now the stream split of the residual contrast itself
  (third review). `--stage finite` rerun (795 s): no gate changes; the residual SEs move 0.031 -> 0.021 and 0.022 ->
  0.020 (B x1), 0.017 -> 0.011 (B x4; the long-run residual +0.006 stays unresolved).
- G1's planted part was Adam's loss-scale gauge again. It is replaced by G2: the loss times PAPER_EPS across D
  x{1,4,16} on the weak family (B x1, seeds 300..302, both streams) through `weak_verdicts` must add exactly PAPER_EPS's
  tokens exponent to every seed's eps* slope. Result: PASS, added +0.5 on each seed (planted slope +0.549, SE 0.019).
- F3's retuned lr is the argmin on a 0.5-octave grid. It can be off by up to 1/4 octave per rule, so "more than an lr
  cut" is not resolved at this resolution. Round 4's J fits the vertex.
- Framing: the paper's eps is Malladi's batch rule with kappa = m_B/m_D, a differing assumption. It is not "eps tracks
  sqrt(v)". F1 is a bias check of the EMA and clocks on a state-independent second moment; round 4's N tests a drifting
  one. Steps are read from `SCHEDULE.steps` (no number changes). From here on the criteria live only in the script's
  dicts; this file states the rationale and the outcomes.

## Amendment 3 after the PR #423 review (2026-11-23; criteria in `AMENDED_3`)

Registered text above and below is kept as registered; where it differs from this section, this section is current.
- Theory statements superseded by a later derivation (not formalised), which replaces the "(ii)", "T4", "T4a", "T4d"
  cited in Round 4: no loss-optimal eps* or lr* along D is derived (the quadratic-toy rates are withdrawn); the paper
  rule's ODE* value (the loss of its D -> infinity limit, a bias-corrected heavy-ball gradient flow independent of D, B
  and sigma) is not a predicted plateau at these sizes; sqrt(v_hat) ~ D^0 needs the path-averaged second moment to carry
  no D power.
- The weak family is realised approximately (only the label-noise part of the toy's noise is held fixed), and the
  invariance along D at fixed B is a limit statement. So "verify the invariance" and "the invariance holds" above
  read: C measures the finite-size departure from it on an approximate family.
- C2's null pooled within-cell distances (no cross-duration covariance, the unshifted window for the paper shift) and
  put an SE on the engine side only. C2 stays as registered: PASS at B x1 (engine excess -0.00100 +- 0.00120, paper
  +0.09049) and B x4 (-0.00108 +- 0.00039, paper +0.08663). Beside it, C2a gates the per-seed contrast (engine excess
  minus a tenth of the paper's, each with its own shifted stream-split null): B x1 -0.0108 (SE 0.0024), B x4 -0.0090
  (SE 0.0009), both PASS. `--stage finite` rerun, 823 s; every other number reproduces.

## Round 4 (preregistered 2026-11-23, before any evaluation run; criteria in `REGISTERED_R4`)

Evaluation seeds 400..404. The MLP tasks' base (lr, eps) was chosen on design seeds 110..115 only
(`--stage design_nonlinear`, B x1, D x1, 1-octave grid):
- Label noise: lr 2^-7, eps 2^-2.519. This is the grid minimum, which is interior. The 3x3 vertex fit is not a bowl
  (lr-eps ridge), so the grid point is used. log2 rho per group (W1, b1, W2) is 0.74 / -0.96 / -1.64.
- Label-free: lr 2^-6, eps 2^-3.579, a stated operating point, not a tuned optimum. Its loss is a ridge that rises to
  the lr-grid edge (lr x2 with eps x4 changes it by < 0.005); this cell is within 0.005 of the best. N reports this
  task's drift only, so no optimum is needed. Its measured rho is reported.

The constants are committed before the evaluation stages run. The null is the stream split through the same statistic (`_null_slope`), with SE =
max(seed, null). Decisions are at K = 3 SE (4 dof). Unbracketed optima and unresolved SEs make a gate INVALID. Theory:
the referee derivation's (ii), T4 and its prediction table.

- **J (joint optimum, fixed problem).** This is what a transfer rule must get right: where the tuned eps* goes. Theory
  (T4d, frozen-v quadratic, constant lr): eps* ~ D^0, with a log-slow drift, and lr* ~ D^-1 log D. So neither rule's
  D^-1/2 lr is the loss optimum on a fixed loss, and the lr* slope is descriptive. Fit: a 2-D quadratic in log loss on
  the 3x3 cells around the grid minimum, not 1-D profiles. The cross term follows the lr-eps ridge, and the fit is
  exact on a log-quadratic bowl, so J2's planted shift comes back exactly. Outcomes: engine (eps* D-free) supports the
  engine's rule. Paper (eps* ~ D^1/2) counts **against the engine's rule**. Neither (a resolved slope at another rate)
  also counts against the engine's D^0, though not for the paper.
- **N (MLP teacher-student, W1 / b1 / W2 groups).** One task has label noise (a noise floor). The other has none: it
  interpolates, its per-sample noise shrinks with the loss, and sqrt(v_hat) can drift. Theory (T4a): sqrt(v_hat) ~ D^0
  under both rules if the visited noise scale does not drift with D. Then rho ~ D^0 under the engine and D^1/2 under the
  paper. N1 tests this on the label-noise task. A slope resolved within 3 SE of +1/2 there means the paper's premise
  holds and counts **against the engine's rule**. A resolved positive slope below that means the state's noise grows
  with D (partial). For the label-free task, theory expects a slope <= 0 and never +1/2. That slope is reported as the
  measured drift, not as a pass or fail on the engine. A negative drift means the engine's rho grows with D (eps binds
  more), the opposite direction from the paper's factor.
- **P (eps binding hard).** The linear task with eps x 16, so rho_b >> 1 (measured rho_b reported), at the pinned
  transferred (lr, eps). Theory: the paper rule tends to (ODE*), a deterministic heavy-ball flow of fixed total time
  eta0/e_b. Its tail loss plateaus (D-slope -> 0) and its stream spread falls ~D^-1. The engine rule is SGD-momentum
  with gradient-flow time ~ D^1/2, so its loss keeps falling. Failure meanings: P1 FAIL means the paper's loss keeps
  improving, so ODE* is not reached at this rho. P2 FAIL means the statistic cannot resolve a falling loss, so P1 is
  uninterpretable. P3 FAIL means the runs move away from ODE*, which contradicts the limit, or the constants map
  (betas -> c1, steps x lr/eps) is wrong. This is rho >> 1 only. It says nothing at rho << 1, where the rules cannot be
  told apart.
- Detectors: J2 and N3 put PAPER_EPS across the D cells through the same fit or slope (exact). N2 checks the B-slope
  where label noise dominates. P2 is P's detector. The MLP's J is not run: at the measured 1.4 ms per step it would take
  about 45 min.

## Round 4 results (preregistration and constants committed at 0760435 before the runs)

`--stage eps_dominant`, `nonlinear`, `joint`: 164 s, 136 s, 1070 s. Seeds 400..404, 4 dof, SE = max(seed, null). The
later derivation of Amendment 3 replaces the "(ii)" and "T4" of this section. Every gate is
reported as registered. Eight did not pass: P1, N1 (one of 12), N2 (three groups), J1 (B x1, B x4) and J2 (INVALID).
- **P1 FAIL, P2 PASS, P3 PASS** (linear, eps x 16, measured log2 rho_b +4.64). Tail-loss D-slope over D x{4,16,64}:
  paper -0.062 (SE 0.002), resolved from the registered 0; engine -0.913 (SE 0.011). log2 (paper loss / ODE*'s) at D
  x1, 4, 16, 64: +0.631, +0.323, +0.156, +0.076 (halving per D x4). P1 and P3 are separate results: the paper
  rule's loss still falls with D at these sizes (P1 FAIL as registered; no plateau is shown), and its distance from
  the ODE* value shrinks (P3). Stream-split sd of the paper rule's log2 loss: 0.012, 0.009,
  0.007, 0.003: about D^-1/3, slower than the registered ~D^-1 (unexplained).
- **N1** (label-noise MLP; sqrt(v_hat) D-slope, B x1 / B x4). Engine rule: W1 -0.010 / -0.010 (SE 0.004), b1 -0.020 /
  -0.040 (SE 0.007 / 0.009), W2 +0.001 / -0.024 (SE 0.003 / 0.004). Paper rule: W1 -0.020 / -0.020, b1 -0.029 / -0.053,
  W2 +0.035 / -0.000 (SE 0.003 to 0.007). 11 of 12 PASS; W2 under the paper rule at B x1 FAILS the "<= 3 SE above 0"
  clause (+0.035, SE 0.005). Every slope is >= 60 SE from the +1/2 the paper's factor needs. Several are resolved
  below 0 (to -0.05): the longer run sits at a slightly lower-noise state.
- **N2 FAIL** (all three groups): B-slope -0.492 (SE 0.002), -0.458 (SE 0.005), -0.453 (SE 0.003), resolved from the
  registered -1/2 by 0.01 to 0.05 (unexplained; a mean-gradient share of the second moment would give this sign,
  not tested). The slope is resolved from 0 by > 90 SE. N3 PASSES (planted +1/2 returned exactly, all groups, both
  tasks): it shows the statistic carries a sqrt(D) scaling of the gradient through, not its sensitivity at the noise
  level; the SEs above (<= 0.009) show that.
- **N4** (descriptive). Label noise: rho D-slope under the engine +0.010 to +0.040 at W1, b1, -0.001 / +0.024 at W2;
  under the paper +0.465 to +0.553. Label-free (interpolating) MLP: sqrt(v_hat) FALLS with D, slope -0.29 to -0.38
  under the engine and -0.20 to -0.37 under the paper (SE <= 0.02), so rho grows by +0.29 to +0.38 per D doubling
  under the engine and +0.70 to +0.87 under the paper. Its B-slope is -0.23 to -0.43.
- **J1 INVALID, J2 INVALID, J3 descriptive** (linear). The 3x3 fits are not bowls at most cells (the lr-eps ridge), so
  the registered optimum is not bracketed and J decides nothing. The numbers, as descriptive only: eps* D-slope
  -0.21 (SE 0.09, B x1) and -0.38 (SE 0.09, B x4), 8 and 10 SE from the paper's +1/2 and 2.4 and 4.4 SE below the
  engine's 0 (were the B x4 fit valid, the registered map would count it against the engine's D^0, and not for the
  paper); lr* D-slope -0.787 (SE 0.014) and -0.822 (SE 0.012) against the shared -1/2. Regret of the transferred
  (lr, eps) over the grid minimum, log loss at D x4 / x16: engine 0.142 / 0.495, paper 0.068 / 0.177 (B x1; B x4 alike).
  J2's planted shift returned +0.500000000000 but on unbracketed fits.

What round 4 measured, over D x1..16 (P: x1..64) on these tasks. sqrt(v_hat) on a fixed loss did not grow as the
paper's factor needs in any cell. With label noise rho moved -0.001 to +0.040 per doubling under the engine's eps
(several cells resolved from 0) and +0.465 to +0.553 under the paper's. Where the loss interpolates rho grew under
both, +0.29 to +0.38 and +0.70 to +0.87. With eps binding hard the paper rule's loss kept falling slowly (-0.062 per
doubling) while its distance from the ODE* value shrank; the engine rule's fell at -0.913. At rho ~ 1 and the pinned
D^-1/2 lr the paper's transferred grid point had the lower loss. J is INVALID: the loss-optimal (lr*, eps*) is not
resolved, and the unbracketed estimates above are not results.
