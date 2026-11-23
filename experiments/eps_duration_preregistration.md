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
