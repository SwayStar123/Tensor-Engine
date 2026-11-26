# tok.weight kappa on real tokens at 256 x 32: three Gram passes in place of per-id two-row problems

**Gauss-Newton kappa_tok (dense proxy, FineWeb-Edu stream, actual next tokens as held targets) = 1.03e-3 +- 5.5% (6
batches).** b is the engine's Gauss-Newton curvature, which assumes the decay's second-order term cancels. It does not:
on a B = 1 replica that term is 21x b and of the opposite sign at wd 0.1 (`kappa_tok_jvp.md` §2). Real batches: not
measured. A projection, assuming the replica's paired ratio to 2 lam a (1.46-1.67) carries from B = 1 to B = 256 and from
its a = 1.8e-3 to real batches' a = 0.62: the full curvature would be about -0.17 to -0.21 against b = 6.4e-4.
Each 256 x 32 batch with 32 held rows takes 20 min and 3.2 GB on one core; the per-id route took ~4 CPU-days per held
row.

Builds on `kappa_tok_jvp.md` (its formula, units, hypotheses and the referee's verdict). Scripts and logs:
`kappa_tok_real.d/` (`joint.py` the method). Labels: P proved, N numerical (error source given), H heuristic.

## 1. The reduction (P, given kappa_tok_jvp.md's limit formula)

The formula needs, per coincident id v, w_v = h(e_v) / sqrt(V'_v) with V'_v = <R, Pi^v> (R = [y = y'] - 1/K on the step
positions), and x_ac = eta omega sum_v w_v sum_{tau: y_tau = c} Pi^v(a, tau). Pi^v = L(o_v o_v^T): the final tangent
Gram of the recursion started from the tangent Gram o_v o_v^T (xi on every occurrence of v).

- **L is linear (P).** The primal x tangent Gram is 0 at every layer: it starts at 0 (xi independent of the
  embedding), RMSNorm and SwiGLU map 0 to 0, and attention's cross term E[A C dA^T] vanishes because dA is linear in the
  tangent draw, mean 0 given the primal. With that cross Gram 0, each layer maps the tangent Gram linearly:
  Omega -> D Omega D (norm), Omega + g'(C) o (D Omega D) (SwiGLU, g(c) = f c S(c), so g' is the Mehler series'
  derivative), Omega + f_o [E dA (g_v C) dA^T + g_v E A (D Omega D) A^T] (attention: a quadratic form of a Gaussian of
  covariance D Omega D has a mean linear in it).
- **All ids in one tangent pass (P).** sum_v w_v Pi^v = L(Omega_0), Omega_0 = sum_v w_v o_v o_v^T: one recursion with
  independent tangents of variance w_v on each coincident id. A single shared tangent along the whole update (candidate
  1) is not the formula: it adds cross-id terms tr(J_{a,v}^T J_{tau,w}) / n that Stein excludes (coordinate i of row v's
  Adam step pairs only with row v's Jacobian). The per-id split was needed only for the weights w_v.
- **All V'_v in one adjoint pass (P).** V'_v = <R, L(o_v o_v^T)> = o_v^T L*(R) o_v, so one backward Gram
  Gamma_0 = L*(R) gives every id's V' (sum of Gamma_0 over v's occurrence pairs, cross-row pairs included). L* layer by
  layer: D Gamma D; Gamma + D (g'(C) o Gamma) D; Gamma + D [f_o g_v E A^T Gamma A + f_o E(dq dq^T + dk dk^T)] D, with
  dq, dk the VJP of beta . A(q, k) v / sqrt(D) at fresh beta ~ N(0, Gamma), v ~ N(0, g_v C) per head channel:
  E_t[(beta^T dA v)^2] = sum_{uu'} Omega(u, u') (dq_u . dq_u' + dk_u . dk_u'). This is the exact adjoint of the forward
  tangent map, not a gradient-independence assumption.
- **Which blocks each pass needs (P, pairwise structure).** A block (r, r') depends only on rows r, r' (refereed).
  Pass 3 (tangent) needs held x step blocks only: it draws the held rows jointly and each step row jointly with them,
  cost linear in the rows. Pass 2 needs step x step blocks of every row pair (frequent ids sit in most rows): joint
  draws over the whole step batch, as is pass 1 (the primal, `gram.py`'s recursion over all positions, kept per
  sublayer).
  Pass 2 does not depend on the held rows and pass 3 takes them all at once, so H held rows per step batch add only
  their positions to pass 1 and their share of pass 3.
- Candidates 2 and 3: pairwise Gaussian closed forms exist only at the embedding layer (deeper layers mix through
  attention), so they cannot replace the recursion; stratifying by the held id's count is unnecessary once the batch is
  evaluated jointly (per-position a, b and its count can be read off x afterwards).

## 2. What is exact, what is approximate

- Exact given the formula and its hypotheses (Gaussian centred readout, seeds at r0, Master Theorem: H as before): the
  three reductions above, the cross-row step x step blocks (previously dropped for an id in several rows; refereed at
  +0.17% / +0.11% at uniform B = 256, large for Zipf ids), Adam's eps via h(e), the class contractions.
- **N, Monte Carlo of the attention expectations only** (S1, S2, S3 draws per layer in passes 1, 2, 3; one query head
  of a fresh KV group per draw). Passes 2 and 3 are linear in their Gram given pass 1, hence unbiased given it; pass 1
  propagates nonlinearly (bias O(1/S1)); b and 1/sqrt(V') add second-order noise bias. Measured below: MC seeds on one
  real batch move a, b, kappa by <= 0.06% (per held row sd 0.18% / 0.13%, per-id V' sd 0.6%); S = 64 vs 256 and the
  per-id reference agree within 0.3% (small case); S = 64 vs 256 (S3 256 vs 1024) on a real 64 x 32 batch with 8 held
  rows: a +0.10%, b +0.03%, kappa -0.07% (`cmp_runs.log`). So the MC error is ~0.1%, far below data sampling.
- Cholesky jitter (relative 1e-10, escalating) and float32 Grams: below 1e-5.

## 3. Validation (dense proxy: width 256 base, depth 4, head dim 64, K = 50304, P = 32, eps 1e-8)

| check | result | label |
|---|---|---|
| **Gold standard** (independent referee, `kappa_tok_real_referee.md`): materialised dense Llama at n = 256..2048, independent per-id tangents, vs joint.ab on a 3-row batch (cross-row, three-row, repeated and single ids) | cross Gram x sqrt(n) flat at 1.00-1.04 (claim 1); a, b within 1.5% / 1.0% and x within 0.7-0.9% at every n, inside seed noise (claim 2); per-id V' within -1.3..+1.6% (claim 3); a shared tangent is off by +200% (a); end to end (actual Adam step on the summed gradient, sampled readout, n = 512, 300 seeds): a +2.3% +- 2.6%, b +0.27% +- 0.5% | N |
| Small batch (3 step rows: an id in two rows, a within-row repeat, a single), joint vs `limit_tok.ab` (one recursion per id over every row holding it, S = 2048) | a 4.5634e-3 vs 4.5783e-3 (-0.3%), b 8.5689e-5 vs 8.5678e-5 (+0.01%), V' 2.321 / 2.137 / 1.124 vs 2.315 / 2.137 / 1.125, x rel. diff 7.5e-4; S = 64 seeds within 0.2% (`check_small.log`) | N |
| Several held rows jointly vs one at a time | per row a, b within 0.13% / 0.25% (`check_multi.log`) | N |
| B = 1 pattern library (64 patterns, one Zipf target draw each, paired) | a +0.08% +- 0.06%, b -0.01% +- 0.04% (per pattern rms 0.9% / 0.4%); kappa 9.173e-3 vs 9.181e-3 (`check_b1.log`) | N |
| Uniform tokens, B = 256 x 32, 32 held rows, vs the library's B = 256 strata at each row's m | a ratio 1.001 +- 12% (a's per-row CV is 0.7, so this constrains a only weakly), b 0.988 +- 1.2%, kappa 7.761e-3 vs 7.858e-3 at these m (library law 7.848e-3) (`check_uniform.log`) | N |
| Same real batch, held row 0 alone (S3 = 1024, float64) vs in 32 held rows (S3 = 256, float32) | a +0.08%, b +0.08% | N |

## 4. Real tokens (FineWeb-Edu GPT-2 ids, random 33-token windows; 256 step rows, 32 held rows; S = 64, 64, 256)

**Headline: Gauss-Newton kappa_tok = 1.03e-3 +- 5.5%** (batch jackknife over 6 batches, distinct seeds) under `DataLaw.stream`:
targets are the inputs shifted, so the held targets are the held rows' actual next tokens (a_real).

| batch seed | a_real | b | kappa_real (held-row se) | a_int | kappa_int (hybrid) |
|---|---|---|---|---|---|
| 0 | 0.6867 | 6.396e-4 | 9.31e-4 (n/a) | 0.14393 | 4.44e-3 |
| 1 | 0.6019 | 6.107e-4 | 1.015e-3 (n/a) | 0.14171 | 4.31e-3 |
| 2 | 0.7484 | 6.407e-4 | 8.56e-4 (8.9%) | 0.14836 | 4.32e-3 |
| 3 | 0.5629 | 6.350e-4 | 1.128e-3 (11.2%) | 0.14351 | 4.43e-3 |
| 4 | 0.5186 | 5.990e-4 | 1.155e-3 (9.8%) | 0.13914 | 4.31e-3 |
| 5 | 0.5722 | 6.704e-4 | 1.172e-3 (6.3%) | 0.15112 | 4.44e-3 |
| pooled (sum b / sum a) | | | **1.028e-3 +- 5.7e-5** | | 4.374e-3 +- 0.6% |

(`kappa_real.log`; x per batch on disk in `kappa_tok_real.d/x/`, not committed.) The spread is in a_real. Per batch, kappa_real varies by 12.5% (sd). The held-row se is 6-11% per
batch: per-row a_real was saved from seed 2 on; seeds 0-1 predate it and enter only at batch level. So 32 held rows
already explain most of the batch spread. b is stable: per held row CV 0.17, per batch sd 4.0%. A second MC seed on
batch 0 moved every number by <= 0.06%. 68% of held positions coincide with a step id; under uniform tokens it is 15%.

- **kappa_int is a diagnostic, not a kappa.** It is a hybrid: actual next tokens as step targets, held targets
  integrated over the unigram law. It matches neither `DataLaw.stream` nor an i.i.d. `from_counts` law. It is 4.3x
  kappa_real because of the bigram correlation: a held position's next token is often a target that follows the same
  id in the step rows, and this dominates a_real.
- **The derivation is unchanged.** The readout is untied and independent of the held targets, so Stein's identity and
  r0 = 1/K - e_y still hold for targets that depend on the input; b does not depend on the held targets.

## 5. Cost

- Per batch (256 x 32 step, 32 held rows, one core): pass 1 ~7 min, pass 2 ~8 min, pass 3 ~4.5 min; 20 min, 3.2 GB RSS
  (`real_0_h32.log`). Pass 1 and 2 scale as (positions)^2 x S; pass 3 as rows x held rows x S3. The previous route:
  ~4 CPU-days per replica (one held row).
- Six batches: 19-20 min each, 3.1-3.2 GB, two at a time on one core each.
- Production price: kappa_real's error falls as 13% / sqrt(batches). +-2% needs ~40 batches, about 13 CPU-hours.
  +-1% needs ~160 batches (~53 CPU-hours), or proportionally more held rows per batch. Held rows cost pass 3
  (~8 s each) and pass 1 (positions^2), not pass 2.
- The first real run (`real_0_64.log`, one held row, S3 = 1024, float64 pass 3 of an earlier draft) took 32 min, 15 of
  them in that pass 3; the shipped pass 3 is float32 and draws all held rows at once.
