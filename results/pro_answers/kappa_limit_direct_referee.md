# Referee of HARD_kappa_certificate (branch `claude/adoring-fermi-al1swc`): which claims survive

Four independent Opus referees received the swarm's statements only (no proofs, no scripts) and ran their own checks
on master `36fae2e`. Numbers are for the swarm's probe, B = 1, P = 32, K = 50304, unless stated; the demo's default
is `batch_seqs` = 4 at vocabulary 64. Verdicts, scripts and logs: `kappa_limit_direct_referee.d/{limit_direct,tok,strata,gaps}/`.
Labels: P proved, N numerical, C code reading, H heuristic.

## Survives

- **Exact zero, `tok.weight`** (T1): off the event "held row shares no id with the step row" the held logits do not
  depend on c, on dense, GDN and KDA (C: every op acts within one batch row, untied readout, held seeds 0, psi(0) = 0;
  N: change exactly 0.0 in float64 at c = 1e-3, 1, 10 on all three). On the engine's tape it is round-off (1e-14..6e-12).
- **Vacuous pilot** (T2, C + run on dense): `rms <= ZERO_TOL * rms` fires only at exactly 0; id-disjoint pilots give
  h ~ 2.5e18 and refuse. (Fix is PR #446's.)
- **Exact strata at B = 1, K = 50304** (P, exact rationals): P_c = 0.0201506410578; the Prop S table; 1024 clean single coincidences of
  probability 1.912183e-5 each; the B table (B = 1, 2, 4, 16, 256). Zipf target moments E sum_C pi = 0.192757553,
  E D = 28.213916680 (N, mp40). Prop T (targets enter a_out only through I_c) and its omega_m (C + N).
- **Theorem Z** (dense limit: id-disjoint held x step block of every limit Gram is 0; P from A0(c) per the
  limit-direct referee, H + N per the strata referee). Finite width: block rms
  0.124, 0.061, 0.032, 0.022 at n = 64..2048 (n^-1/2); a shared id stays flat at 0.94 (N).
- **Hybrid common mode**: nonzero, width-flat cross-row kernel of the GDN mixer (N, 0.00368 +- 0.00016 at width 2048,
  N(0, 1/fan_in) init); mechanism silu(v)'s mean through the delta rule times the sigmoid gate's mean (ablation).
- **Limit recursion = the engine's dense limit** (pieces P; Theorem L a sketch, H; N against real `LlamaBlock`s at
  n = 1024, 4096), at the default
  base init constants only. SwiGLU coefficients a_0^2 = 0.0426922228229, a_1^2 = 1/4, a_2^2 = 0.0615462629016,
  E silu^2 = 0.355775519817352, c* = -0.0882620563454 (verified enclosures, mpmath.iv).
- **Lemmas A0 (a)-(e), A1 (Price form; forward-mode check, rms z 1.075 over 133 entries), A3 (a)(b)** (P/N).
  A2: the referee had no definition of c_32 (UNVERIFIED); the lead checked the swarm's definition
  c_32 = min_p (32 E(64/chi^2_64)^p)^(1/p) = 1.68961 at p ~ 12.6 (E max_a X_a <= (sum_a E X_a^p)^(1/p) needs no
  independence), so A2's arithmetic stands; not independently refereed.
- **E[a_out | pattern (15, 0)] ~ 2.24e-3** as a number: independent recursion 2.2395e-3 +- 1e-5 (N).
- **T5** (readout and Adam's kink integrated in closed form): Monte Carlo ratios 0.99999 / 0.99959 / 0.99937
  (dense / GDN / KDA), under two hypotheses it must state: seeds at the limit readout's r0 and a Gaussian readout.

## Narrowed

- **Theorem 1 (enclosure)**: the skeleton is valid; it needs (i) failure probability 2 x 4 x 2080 delta' (Bernstein
  per side), (ii) the normaliser interval intersected with K >= 0 where K^ - E < 0, (iii) gamma with its series
  tail, (iv) every sampled quantity in the budget (z, E Z^2 in theta, targets, strata), (v) the truncated-pattern
  remainder written out.
- **Prop F**: wrong as written. Correct: X_ac = sqrt(2/pi)(rho_a(1_S) - rho_a(1_S/K - s_c)) (written form gives
  6.40e-4, correct 2.2433e-3; second referee with exact targets: 2.2483e-3 +- 4e-7; the swarm's code used the correct one).
- **The first run's radius 5.8e-5 is not an enclosure** (no law-coverage factor; it excludes the particle value).
  Only the rerun's 7.1% interval is a candidate, still subject to the gaps below.
- **F3 (`norm.weight` E[b] = 0.99941925 eta^2 +- 0.33%)**: matches finite width up to n = 2048 (12 trunks, inside the
  bound), but "at every width and in the limit" is open: in coincidence replicas a coherent class term may grow like
  n/K (H). Holds at B = 1, K = 50304 only (at vocab 64 its bound is 2.5, vacuous). **Not certified until proved.**
- **|E a_out| <= 0.3085** -> 0.30697 from the stated facts. T3's replica saving is 57x (a), 100x (b), not 50x.
- **T6** ("a by one backward") holds per position at the embedding output, not on the summed `tok.weight` gradient.
  **T7** ("every draw") is almost every draw (`F.normalize` clamp, `bounded_decay` min). T8's "exactly Wishart" and
  T9's KDA count are unverified (C, not run).

## Fails

- "Only three gaps": see below. "The demo is at B = 1, K = 50304": `kappa_ratios` defaults to `batch_seqs` = 4 and
  vocabulary 64 unless `--vocab 50304`; at B = 4, P_c = 0.278.

## Gaps between the limit-direct run and a theorem

| gap | status | blocks release? |
|---|---|---|
| 1. confidence bound for E Z (`results/pro_prompts/kappa_enclosure_gap_1.md`) | **PROVED, refereed**: B(rho) = 26 rho + 56 rho^2 (C^ PSD), sqrt(M2) = 11.229 rho + 23.489 rho^2, P(G^c) <= 4.254e-8, N_J >= 21240 + 45745 rho | no (closed) |
| 2. linear-in-e tube coverage (`..._gap_2.md`) | OPEN, CTO | no: the chi-square coverage (A3(b)) is valid; gap 2 only cuts the sample count (~4e7 groups for the universal block) |
| 3. rigorous arithmetic (`..._gap_3.md`) | **PROVED, refereed**; G3c narrowed: the sampler law is a stated assumption (Box-Muller from exact uniforms is unrealisable; real 53-bit uniforms add ~1.5e-8 per normal) | no (closed), one Stated |
| Theorem 1 fixes (i)-(v), Prop F sign | **closed**: `kappa_enclosure_theorem1.md` §1-3 | no (closed) |
| Adam eps != 0 (limit-direct referee gap 8) | **closed** (P): exact factor 1 - r(eps/s) in the Gaussian limit, no density bound; at base eps 1e-8: a_out <= 0.09%, a_norm ~0.3%, norm b drop <= 0.134% (theorem1 §4) | no (closed) |
| limit-direct referee's other gaps 6, 7, 10 | closed (gap 1; c_32 = 1.68961 needs no independence; non-monotonicity restated with its C) (theorem1 §6) | no |
| base init constants (referee gap 9) | `results/pro_prompts/kappa_enclosure_gap_4.md` + the init-law fix (one source) | **yes** |
| a_norm final functional | `results/pro_prompts/kappa_enclosure_gap_5.md`; not run | **yes** |
| b_out | theory closed (theorem1 §2-3: functional, targets, strata to excess 4); not run | **yes** (run) |
| hybrids: no limit-direct recursion (swarm's open item: the first-order constant through the delta output RMSNorm) | not built | **yes** |
| `tok.weight` on the event: the TP tape has no JVP; the kernel recursion is the swarm's unverified proposal | not implemented | **yes** |
| F3 in the limit (n/K concern) | **closed for X_inf** (P given E2): 0 <= b0 <= 3.25e-3 eta^2 by Jensen (theorem1 §5); finite width open, not needed | no |
