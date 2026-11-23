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
(1 + rho_b sqrt(m_D))/(1 + rho_b) (theory.md E5). That factor assumes a homogeneous group, which this task is not.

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
