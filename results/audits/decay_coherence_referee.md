# Referee: decay coherence and depth write coherence (results/research/decay_coherence/RESULT.md)

Read-only, nothing run. Code read at origin/master 8c5f56541d (RESULT anchors 878daeeac3; the cited lines still match).
Verdicts: CONFIRMED / GAP (with fix) / WRONG (with counterexample).

## 1. Exact identities — CONFIRMED, two GAPs in scope

- K_a = s(1+a)/(1-a) + (1-s)K_fl: CONFIRMED (C(d) = s + (1-s)Gamma(d)/Gamma(0); 1 + 2 sum a^d = (1+a)/(1-a)).
- = (1-s)K_fl(1+Rr): CONFIRMED at q -> 0 only (then Rr = r_u(1+a)/((1-a)K_fl)). GAP: Rr is defined on L_T, so T1(b)
  must say "T -> infinity"; at finite T the q-factor of (c) enters.
- (1-q)/(1+q): exact for white fluctuations (spread Gamma(0)(1-q^2)/(1-a^2)); for correlated Gamma the truncated sum has
  edge terms O(eps tau_corr). GAP: say so. The eps -> 0 limit 2|m|^2/(eps S_u) is CONFIRMED (K_fl Gamma(0) -> S_u).
- E W = -lr E u/(lr wd) = -m/wd: CONFIRMED (stationary; finite T adds a^T E W_0). (d) theta in [0,1] by |C| <= 1;
  {0,2} check K_a = 1/(1-a): CONFIRMED.
- T2: CONFIRMED (s/(1-s) = r_f exactly; EMA K_fl = (1+a beta)/(1-a beta); the closed EMA form equals
  r_1(1+beta)(1+a)(1-a beta)/((1-beta)(1-a)(1+a beta)), checked). Rr > 1 <=> B/(lr wd) > B_P/2: CONFIRMED in the
  summable-filter, q -> 0 limit (SGD exactly (1+a)N_s/B_simple).
- T5 factor (h + wd)/wd: CONFIRMED on the SGD quadratic (wbar = h w*/(h+lam), OU variance lr sigma^2/(2B(h+lam)),
  mu_eq = -lam wbar; T2 at mu_eq is smaller by lam/(h+lam)); the W = 0 overstatement ((h+lam)/lam)^2 also.
- T6(d): band [sqrt(Rr_0/(1+Rr_0)), 1] and eps^2 - zeta(1-s)K_fl eps/2 - zeta s = 0: CONFIRMED to leading order in eps.

## 2. Sign/Lion; `decay_correlation_factor` — CONFIRMED, one GAP

- (a) erf(sqrt(r_f/2)), s = erf^2: CONFIRMED under H5 (Lion taps match c_t = b1 m + (1-b1) g).
- (b) CONFIRMED by Gaussian integration by parts: for f(x) = sign(x+m), a_n = E f^(n) = 2(-1)^(n-1) He_{n-1}(m) phi(m),
  so a_n^2 = (2/pi) e^{-m^2} He_{n-1}(m)^2; at m = 0 it is (2/pi) arcsin. (d) CONFIRMED (coordinate-averaged C(d)).
- (c) First threshold CONFIRMED. GAP: the clause "r_1 >~ 2 ln(1/eps) ... mean-dominated at any eps" is true but
  vacuous (mean-dominance needs only s >~ eps/2, already given); delete.
- (e) Omission real: `step_correlation.py:50-68` applies f(rho_d) to the zero-mean filter autocorrelation, no plateau.
  But the docstring states the domain ("i.i.d. mean zero gradients (a mean adds a lag-independent rho_d, and K_a grows
  like 1/(1-a))"); its only non-test caller is `experiments/wd_momentum_equilibrium.py` (zero-mean noise). Coefficients
  read K_a only via the premise `DECAY_EQUILIBRIUM` (`calculus.Optimizer.weight_decay` uses ratio = 1), whose text
  already lists the mean case. Changes no coefficient and no emitted constant: a documented domain limit, not a defect.

## 3. Muon — CONFIRMED

- E polar(G+E) = sum g_i u_i v_i^T, |g_i| <= 1: CONFIRMED. Bi-orthogonal invariance makes E polar commute with G's
  stabiliser (paired sign flips of (u_i, v_i), independent null-space rotations), killing all off-diagonal and null
  blocks; |u_i^T Q v_i| <= 1. Full-rank noise: ||Q||_F^2 = min(n,m), so s <= rank(G)/min(n,m).
- 64/(9 pi^2): CONFIRMED via Stein (valid for bounded polar; derivative on the density): dE Q/dG =
  E<Q(E),E>/(sigma_E^2 nm) Id = mu_1/(sigma_E sqrt m) Id, mu_1 = 8/(3 pi) (quarter circle), so f(rho) ~ mu_1^2 rho.
  Caution for the open test: the smooth Frechet part E[1/(sigma_i+sigma_j)] misses the square det = 0 jump; compare
  `shape_map` with Stein. s -> k/n, n* = 2kN/K_fl: arithmetic CONFIRMED given the APPROX inputs.

## 4. Depth — algebra CONFIRMED; GAP in which family it describes

- rho_T = rho_V beta/(1+beta): CONFIRMED under rho_II = 0, H7 and <I_l, V_l> = 0. beta ~ L^-2(1-alpha) and
  L_x = L0 beta_0^{1/(2(1-alpha))} ~ L0 beta_0,nd^{1/(2(1-alpha))} e^{c/(1-alpha)}: CONFIRMED (e^6 ~ 403). GAP: "~400"
  drops L0 beta_0,nd^{1/(2(1-alpha))}.
- GAP (load-bearing): beta ~ L^{2 e_s} needs init and learned writes with different depth factors: a graph-fixed branch
  multiplier L^-alpha under the engine's ALIGNED lr. Along `depth_law`'s output with a derived multiplier (`OP_FACTOR`)
  both ends put I_l and V_l at one per-block factor (L^-1/2 and L^-1), so beta is depth-free and rho_T has rho_V's shape
  (g ~ 0), as logged (coherent end g ~ -0.06..-0.02; flat rho_T at T = 20, findings_log 2026-11-23/21).
- T8(a) "(2/pi)-1 times" is garbled: sign contracts small correlations by 2/pi.

## 5. F1 — REAL but narrower than stated (GAP)

Code description accurate: `depth_factors` gives every coefficient L^e_ind (1+(L-1)rho_T)^(e_coh-e_ind) from one
whole-write rho_T (`depth_law.py:158-183, 216-222`); the ends differ only in `Assumptions.depth_coherence`, which
`rules.depth_coherence` (rules.py:275-284) applies only to update-built channels (SHARED, LOCAL, PROP_GROWN, DEVIATION).

- **Derived multiplier (e.g. the 2026-11-21 stack): no exponent bug.** Every write carries the factor, beta is
  depth-free, Q_T = |sum U|^2 exactly, makeup held. |sum V|^2 drifts by (1+(L-1)rho_V)/(1+(L-1)rho_T) <= (1+beta)/beta:
  a constant. Only defect: rho_0 = 0 or g > 0 asserts rho_V -> 0, against T8(a) (APPROX): premise wording.
- **Graph-fixed branch multiplier, alpha < 1 (e.g. `deep_transformer(branch_scale=Mono.of(depth="-1/2"))`,
  `experiments/decay_regime.py`), Adam: a real bug.** Init e_ind = e_coh = 0; hidden lr e_ind = 0, e_coh = -1/2 (step
  share 1 at one end, L^-1/2 at the other). The factor scales only V_l, so factor = Q_T^-1/2 no longer holds the makeup,
  and with rho_V = Theta(1) no assertion satisfies RUN_DEPTH_COHERENCE and DEPTH_FREE_MAKEUP together:
  - g = 0 gives lr ~ L^-1/2, whose run has rho_T ~ L^-1;
  - the truthful g = 1 gives lr ~ L^0 (TP VI's unstable (1/2, 0), tp6.md:147);
  - the self-consistent rho_T ~ L^-1/2 gives lr ~ L^-1/4 and |sum V| ~ L^1/4.
- Wrong coefficients: the hidden matrices' (and pre-norm gains') lr. It should take the coherent end's exponent
  (CompleteP L^(alpha-1) in the multiplier gauge); the law gives e_ind + (1-g)(e_coh - e_ind). The horizon-reading wd
  (mirrors lr) and any eps whose ends differ are wrong too. Multiplier and init are unaffected. No release model calls
  `depth_factors`.
- RESULT §0.6/§4 evidence: GAP. The 2026-11-21 failure asserted rho = 0 against measured rho_T 0.07-0.43, and the log
  explains the growth by 1+(L-1)rho_T: it does not discriminate F1. The proposed check ("lr factor at alpha = 1/2") is
  ill-posed: `depth_factors` takes no alpha.
- **Minimal falsifying executed check.**
  - (i) Computation: d = derive_for(decay_regime's graph, ADAM); `depth_factors(d, ADAM, 4, 64, RunCoherence(rho_0, 1))`.
    Expect init e_ind = e_coh, lr (0, -1/2), lr ratio -> const.
  - (ii) Shipped path, `test_depth_write_gram` protocol (frozen embed/readout, 10 seeds, L = 4/16/64, T = 5, 20), with
    ALIGNED coefficients, logging I_l and V_l apart. F1 predicts rho_T ~ L^-1, rho_V flat, beta ~ L^-1.
  - (iii) Rerun with the law's lr at (ii)'s fitted (rho_0, g). F1 predicts growing learned makeup |sum V|/|h_0| (z
    against the random-sign null).
  - Refuted if (ii) shows flat rho_T or (iii) a flat learned makeup.

## 6. Release claim — CONFIRMED, wrong reason

`experiments/release/arms.py:449` calls `parameterize(derivation, ADAM, MultiplierFree(), training=engine_training(...))`,
and `_rendered` refuses `run` with `training`, so `readings` and the bool are unreachable; lazy groups state
(DECAY_BOX, DECAY_HORIZON). `RunCoherence`/`depth_factors` are used only in tests and `depth_law.py`. True by API and
call graph, independent of alpha = 1 (MoE `W_down` along granularity may still have share < 1; the bool is unread
anyway). Fix §7's justification.

## 7. Literature — RESULT's citations CONFIRMED; literature.md has non-verbatim "quotes"

- RESULT anchors check out: adamw_wd TeX 956, 964, 1544, 1612; mccandlish.md tex:185-194; tp6.md:147 (Claim 7.2);
  dmft.md D:267, D:1423-1435, D:1766-1773.
- Verbatim vs `references/papers` TeX (modulo macros and marked ellipses): W&A L:429, 431, 956, 957, 964, 1544 (L:1612
  silently drops "~\citep{balles2018dissecting}"); Kosson main:196, 201, 308; Power Lines lam:168, 174, 212,
  limitations:8, cbs:310-313; critical batch appendix:156, sweep caption, 3-methods:58; CompleteP app:184, 332, 349;
  Complete(d)P cdp:99, 109, 131; Malladi appendix_experiments:16.
- NOT verbatim but quoted (fix or de-quote):
  - Kosson "acts as additional weight decay" (TeX 341: "acts like an additional weight decay");
  - Kosson "lambda_u grows late in training" (TeX 1258: "growing larger in the later phases");
  - Kosson "By symmetry ..." (self-flagged paraphrase);
  - critical batch "weight decay disabled" (TeX: "We disable weight decay in Adam"), and 5-theory:54 (TeX: "depends on
    the batch size $B$ and the learning rate $\gamma$ only through their ratio");
  - Complete(d)P cdp:90, cdp:173 (TeX: "dominated by noise -- $\sigma \gg \|g\|$"; "We expect this transfer to break
    at larger batch-sizes");
  - Malladi "Noise dominates gradient ... is needed".
- UNVERIFIED (no local TeX; a WebFetch digest cannot certify verbatim, so not re-fetched): McCandlish (checked only
  against docs/papers), Straight-to-Zero, Andriushchenko et al., Li-Lyu-Arora, Defazio. RESULT rests no claim on these.

## Engine changes justified now (no release coefficient moves)

1. `TRAINED_DEPTH_COHERENCE` (assumptions.py:977): its premise reads whole writes, but the ALIGNED reading needs only
   update-built changes, and at graph-fixed alpha < 1 the stated premise is false on the engine's own run. Replace the
   first sentence and the L* sentence with:
   "For each residual stream, at the tuning horizon T, the changes the blocks' own updates build (each depth unit's
   write minus its init write, V_l, in the stream metric before the final norm) have a Gram ratio rho_V
   (sum_{l != l'} <V_l, V_l'> = (L - 1) rho_V sum_l ||V_l||^2) bounded below uniformly in L. ... The whole writes'
   ratio rho_T is smaller by the learned share e_V / (e_I + e_V) and tends to 0 at alpha < 1; `depth_law`'s
   finite-depth factor reads rho_T only where every write carries the depth factor."
2. `depth_factors`: refuse a parameter whose depth step share (`decay_reading.step_shares`) differs between the ends,
   which is section 5's structural signature. Reason: "Undetermined: the ends scale this group's learned change and its
   init write differently, so one whole-write ratio rho_T does not govern its learned change (the learned writes'
   ratio rho_V does)." Conservative, general (no role names), until the rho_V split is derived.
3. Append to `RUN_DEPTH_COHERENCE`: "Along the law each block's init and learned writes carry one depth factor, so
   rho_T has the depth shape of the learned writes' Gram ratio rho_V; rho_0 = 0 or a drift g > 0 asserts that the
   learned writes decorrelate over depth."
4. `DECAY_FIXED_POINT`: replace "is a coherent mean step of size U over the decay's memory 1 / (lr wd)" with:
   "is mean-dominated at every transferred size (|E L|^2 / E|L - E L|^2 >> 1 for the learned part L = W_T - a^T W_0),
   with the mean step's share s = |E u|^2 / E|u|^2 the same at every size; it then holds lr |E u| / (lr wd) = s^1/2
   times the box, within a factor (1 + 1 / Rr)^-1/2". Follows from T1 and T6(d). Keep the bool's API until P1 lands.
5. Not justified yet:
   - P1's numeric Rr_0: it contradicts `noise_dominated`'s implied Rr = 1/(2c); reconcile first.
   - P4 replacing `RunCoherence`: rests on T8 APPROX and H7, and is coherent only with item 2's split.
   - Any change to `decay_correlation_factor`: none needed.
