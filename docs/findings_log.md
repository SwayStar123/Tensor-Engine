# Findings log

The full dated entries, newest first. The summary of current beliefs and the index are in
[`findings.md`](findings.md). Add new entries at the top.

## 2026-11-24 — Metamorphic gap (d) is closed on master: a conv bias before BatchNorm stays unstepped through a double transpose

On train v44 (master 36fae2e31 + #420) `cnn` / `identity_transpose2` finds no mismatch: the rewritten conv biases read
`UNSTEPPED` like the original's, so the pinned entry is gone from `tests/metamorphic_known.json`. At #420's own head
(base 10bb50fd5) the pair still mismatched; a master change after that base closed it.

## 2026-11-24 — A multi-stream mixing's own gradient is a bound on every stream, not only from exact copies

DeepSeek-V4.1's decoder rows `grad sinkhorn_2`, `grad sinkhorn_3` (depth, init reading) were asserted L^0 two-sided.
Measured on the shipped release path, 16 seeds, depths 4..32: pooled −0.50 ± 0.02, middle block −0.44 .. −0.47 ± 0.02,
last decoder block −0.98 (`results/pro_answers/verify/v41_rows/sinkhorn_depth.md`, branch `inv-sinkhorn`).
- Cause: `COEFFICIENT_GRADIENT` reads dM_jk = <X_j, g'_k> as independent factors. Exactly, <M, dM> = <X', g'> − c · dc
  (X' = MᵀX + c b), and every other later reader being degree 0 in the stream, <M_l, dM_l> = −Σ_{l' ≥ l} c_l' · dc_l'.
  With streams and cotangents in consensus dM is one constant, that sum over n: orthogonal at init (Θ(L^-1) terms:
  L^-1/2 in the bulk, L^-1 in the last blocks before the stream's end).
- `HyperResidual.unattained_inputs` cut the edge only where the stream starts as an exact broadcast, so a stack
  continuing another's streams was asserted. It now cuts it for every multi-stream residual: on a graph input per
  stream the bound is not attained either. `hyper_residual.conformance_graph(copied=False)` through
  `validate.measure`, 16 seeds, depths 4..64, d 32, base depth 2: −0.50 ± 0.01 (d 64: −0.52 ± 0.01; on copies
  −0.50 ± 0.02), the doublings −0.43 .. −0.57 ± 0.1 without a trend.
- The slope is finite-size in the write's base constant (the depth the rules' constants sit at): a linear-branch
  variant reads −0.49 ± 0.02 at base depth 1, −0.44 ± 0.02 at 2, −0.30 ± 0.02 at 4 (doublings −0.11 .. −0.44); the
  write's own gradient (engine L^-1, two-sided) reads −0.98, −0.92, −0.77 there, the same bend. No reading is at L^0.
  Script and raw data: `results/pro_answers/verify/v41_rows/streams_apart.py`, `data/streams_*`.
- The telescoping needs degree-0 readers, which a norm at a finite eps supplies only approximately.
- The mark is per reading (`bounds._independence_reading`): `upper` where the exponent is the full count's
  Cauchy-Schwarz bound (depth; every axis in the training reading); along the feature count's axes the init reading is
  sqrt(count) under `COEFFICIENT_GRADIENT_INDEPENDENCE`, no bound (aligned features sum linearly), and stays two-sided.
  There the identity agrees with it: the mixing's and the write's init gradients have the same width exponent.
- Moved: bound marks only (`unattained_grads`, `grad` of the mixing); no rule, gradient or change exponent.
- Open (todo, "Frontier primitives"): the exponent itself; the coherent training reading (L^0) is unmeasured.

## 2026-11-24 — Pooled parameter rows averaged blocks the derivation calls null

The second cause of V4.1's `alpha_pre` depth row (previous entry): its pooled mean square averaged block 0, whose
pre-gate gradient cancels (the block reads exact copies: `onset.block_null`), adding about +0.2 over depths 2 to 8
(the law's own model with block 0 zero read −1.80 through the new `fit`, −1.40 through the old). Both executors now
pool a parameter's row over the blocks the derivation leaves live at the measured pass (`onset.null_blocks`: per
block of `_blocks`, the last standing for every later one; at later steps `invariant_layers`), and check each one left
out: re-measured in float64, its RMS over the live blocks' must be at most √eps64 (measured 2e-12 to 1.2e-11 on the
mHC graph and the traced mHC module), else measurement raises. The float64 re-measure covers the first seed only
(`NullCheck.seeds`); the other seeds' left-out blocks are checked finite only (their float32 residues reach 2.5e-3 of
the live blocks', above √eps32, so no float32 check holds). Extending the same per-block reading to tensor
gradients failed that check: at mHC's first block the mixing B's gradient is live (1.3 to 1.6 of the live blocks'),
the copy invariance only zeroing its projection onto the Sinkhorn tangent, so tensor rows stay pooled.

## 2026-11-24 — The conformance slope moved with the entries a seed averages over

V4.1's `('depth', 'param', 'enc.0.attn.hc.alpha_pre')` row read −1.05 against the engine's −2, which holds per block
(−1.92 to −2.12 at depths 8 → 32; `results/pro_answers/verify/v41_rows/`). One cause: `validate.fit` averaged per-seed
log-slopes. A seed holding the mean square of one Gaussian scalar per block over L blocks is χ²_L / L, and E log of it
moves with L: the law's own model (L^-2, 48 seeds, depths 2, 4, 8) read −1.84 and failed the gate at no allowance in
59% of runs at a nominal 5%. The log of the seeds' mean square is centred there (−2.00, 5.1%), but a seed scale shared
across ratios weighs it, and its jackknife-t ran to 0.08-0.10 at log-sd 1 (review). No estimator does both: one that
cancels a seed's scale reads ratios within a seed, whose expectation moves with the seed's law along the axis
(normalising by a seed's own geometric mean kept 70% of the bias). So `fit` reads by structure: the paired log-slope
(exact under a shared scale: 0.043-0.054) unless the row pools a copy count that varies along the axis
(`Executed.varying`: block rows along depth), which takes the jackknifed mean square on Kish's effective df (χ²_L
0.046-0.051; under a log-sd-1 shared scale 0.039-0.062, at n = 5-48). At the gate's split levels (60000 runs) it runs
above them: χ²_L 1.05-1.38x at 0.001, under the log-sd-1 scale 1.65x at 0.001 and 1.9x at 1.25e-4 (n = 48); the
paired reading under that scale stays at or below its level (200000 runs, pooled: 1.6x at 0.001, 1.7x at 1.25e-4), so
a pooled row's verdict is marked tails-uncalibrated (`Check.pooled`, `validate.POOLED_TAILS`; the fuzz gate's
`calibrated=False`, outside its family-wise bound). Real rows (conformance, module, recurrence,
mhc, routing files): seed log-sd of the mean square median 0.11, 90% 0.46, 99% 1.6. The second cause, pooled null
blocks, is the next entry.
## 2026-11-24 — HF Llama / ViT engine vs tuned SP restated as paired differences; the "within tolerance" verdict used the removed range rule

Correction to 2026-10-31 (HF Llama and timm ViT) and 2026-11-01 (per-role lr), under `experiments/verdicts.py`'s paired
rule (one-sided 95% t bound on the mean paired difference; Δ = `tolerance(κ)`, κ's lower bound from the Engine's proxy
anchor). The run JSONs and proxy anchor tables are not in the repo, so Δ is not computable and no non-inferiority
verdict is given, nor d in units of Δ; the bounds come from the logged values. d = Engine − tuned SP test loss (the
loss's own units; in brackets as a fraction of tuned SP's loss, 1.214 Llama, 1.632 ViT), d 512, matched, 3 seeds.

| | mean d | one-sided 95% bound | d / Δ | verdict |
|---|---|---|---|---|
| Llama | +0.016 (1.3%) | +0.034 to +0.038 (2.8-3.1%) | n/a | non-inferior iff Δ above the bound; Δ undetermined |
| ViT | +0.089 (5.5%) | not recorded (3/3 seeds > 0) | n/a | non-inferior only if Δ > +0.089; Δ undetermined |
| Llama C_P (2026-11-01) | −0.074 (−6.1%) | −0.052 (−4.3%) | n/a | below 0: non-inferior at any Δ ≥ 0 (post hoc constants) |

- Llama's bound spans every per-seed triple consistent with the logged rounded min / mean / max (+0.002, +0.016,
  +0.023), to rounding; its lower bound is −0.005 to −0.003, so it is not shown worse either. C_P from its logged per-seed −0.0869,
  −0.0618, −0.0725.
- "Within the registered tolerance (+0.016 < 0.022)" compared the gap with tuned SP's seed range, the removed rule: a
  seed offset shared by both arms widens the range without changing d
  (`test_shared_seed_offset_leaves_paired_verdict_and_flips_range_rule`). The same applies to 2026-10-31's "within
  tolerance" against μP-transfer (per-seed d pooled over models, not computable), tuned engine vs tuned μP, the
  diagnostic's "matching the engine (+0.002)" and 2026-11-01's "on ViT it ties": withdrawn, no paired statistic.

## 2026-11-24 — The understate gate's held-out over fires were derived crossover biases read as exponent errors

With the known misses out of calibration, (0.08, 0.12) fired 4 of 20 held-out runs *over* (-0.13 to -0.17), identically
on master 7c594789e and v43 36fae2e. Each fired row (changes of `head`, `unembed`, `W_router`, `scores`, `routed`) is
reached by identity crossovers lowering it (`sign_update_coherence`, `propagation_split`); its local slopes fade (head
-0.40 -> -0.04 over 32x). The gates now judge such a row beyond the range its crossovers' dropped terms can add to the
slope on the gate's own grid (`crossover.slope_shift`: each term's coefficient between 0 and its crossover value;
`PATH_MIX` atoms for a path mix), both sides still closed, and an underived range unresolved. Known misses leave both
halves (`gate.null`). Bands from the calibration half: understate (0.08, 0.09), mismatch 0.14 (frozen before the
held-out run). Held-out at seeds 48-71: understate 0 under, 2 over of 20 (the ceiling; a pass, not a calibration
claim, with runs sharing graphs), mismatch 0 of 20. The 2 over fires (`feature_softmax/width`: forward `routed`, the
experts' gradients) are the top-k softmax weights' first-order term in the logit scale n^-1/2: the gate's statistic on
its grid (mean of per-seed slopes; 32 positions, top 2 of 4, logits N(0, 1/r)) gives -0.1185, measured -0.11 to -0.13;
every expert gradient carries the selected weight as a factor. Open: Muon's `W_router` and `scores` changes sit ~0.12
below their derived range (-0.015): Muon has no positions crossover. The same reading closes the 2026-11-07 candidate
(fuzz seed 30, `W_probe_out` -0.33, inside its range -0.89).
## 2026-11-24 — Paper-error audit corrections: several recorded "paper errors" were ours

The source-quote audit (`results/paper_audit/AUDIT.md` on `cl-paper-audit`: 605 claims, 72 papers, arXiv TeX) is
applied to `docs/papers/*` §9a, `tests/references.py`, `docs/research/complete_d_p.md` and `docs/findings.md`. Earlier
entries stay as written; read them through these corrections:
- 2026-10-29 (Complete(d)P's ε ∝ √(D/B) "a paper error"): underived and in tension with the paper's own
  ε-matches-gradient principle, from holding every hyperparameter fixed as B and D grow together (cdp-ref-schedule_eps).
- 2026-09-30 (final-norm ε): an inconsistency with the paper's own ε rule, reading "norms" in its output row as the final
  norm; CompleteP's reference code was never checked (cdp-ref-ln_f_eps).
- Complete(d)P's "ε × m_N" and μnit's "∝ 1/k" are right (our misreadings); CompleteP's embedding-ε row was a v2-v3 table
  typo, fixed in v4.
- 2026-11-10 (AdEMAMix defaults "unbounded"): at ε = 0 over worst-case gradient histories; the paper reports early
  divergence at large β3. A differing assumption, not a paper error.
- The mup_lr_proof finding ("the TeX itself was not re-read"): re-read; the footnote (arxiv/setup.tex:8) gives no SP
  learning rate for W₀ and V, so the contradiction stays conditional on our reading (an ambiguity).
- TP4's SGD symmetry, TP2 #21 and TP2b #7 are ambiguities; TP2 #14 is not an error. By the audit's own summary, about 45
  rows are our misreadings or not errors and about 55 differing assumptions or conventions.
- Genuine errors keep their entries with the audit row and arXiv version.
## 2026-11-24 — Arm (d)'s GDN κ: ShortConv and kept pass values were the cost; at V/2 GDN refuses at every batch

On PR #430's head, one GDN replica at V/2 (B = 1, P = 32, 4 cores) spent most of its time in `short_conv`'s depthwise
`conv1d` (122 ms per float64 call at V/2; K shifted products: 3 ms, equal to 2 ulp) and kept every stencil forward's
values alive through the logits' lazy noise closures. Now: init forward 295 → 26 s, a stepped forward 579 → 62 s, peak
9.5 → 6.3 GB at the first stepped forward; dense V/2 B = 2 13.1 → 9.8 GB, its row bit-identical. Rank: the gates'
4·v-particle side fills at 2·B·P columns (both probe batches), so B = 2 saturates at V/2 (P410 counted B·P); B = 1
refuses on the q/k L2 normalisers (selection noise not tracked through a Gaussian product). V = 64 runs out of 15 GB.

## 2026-11-22 — The fuzzer's two-sided band re-pinned to the calibrated 0.18; on train v43 both bands re-select far wider

On master 3e44c256d `gate.calibrate` selects the two-sided band 0.18 (stored 0.23) and `understate.reselect` the over band
0.13 (stored 0.19), identically on Linux and the Windows reference machine (#389): not platform numerics. Train v43
stores 0.18, whose held-out false-positive test passes. At 0.13 the over band's held-out test fails on v43 (3 of 20 runs
fire, 2 admitted), so it stays 0.19. On v43 (its base 10bb50fd5 too) the re-selections are 0.49 and under 0.17 / over
0.54: some v42/v43 change moves a calibration run's excess. Open: which run, and whether its derivation or the run
moved.
## 2026-11-23 — ρ's horizon floor ρ_t ≥ ρ_1 is vacuous on engine builds; executed ρ_T rose with T in every cell

P401 (`results/pro_answers/verify/P401.md`, refereed), on the pre-norm ReLU-MLP stack of `tests/test_depth_write_gram.py`:
- The positive horizon theorem ρ_t ≥ ρ_1 holds only with W_1 frozen, width first and branch strength a = cL ≤ 2·10⁻⁵ at
  damping ε̂ = 0.5 (about 10⁻¹⁵ at the shipped ε̂ ≈ 10⁻¹¹), and refuses at any a once W_1 trains at the engine's rate.
  An engine build has a = 1.26: the theorem is vacuous there. No `Stated`, certificate or derived label follows.
- Its a → 0 reference ρ°_t = V_t / (H_0 + V_t) is executed on the shipped path (`test_rho_t_follows_the_horizon_reference`,
  with Adam-cancelling, all-horizon-cancelling, unequal-schedule and strong-branch negative controls). It overshoots a
  tuned run (P401's run, not asserted by a test: 0.56 against 0.42 at T = 5, 0.95 against 0.52 at T = 20, coherent
  end, L = 4): not a horizon estimate.
- Observed, not proved: ρ_T rose from T = 1 to 5 to 20 in every executed cell, both ends at L = 4, 16, 64 (this PR's
  sweep and P401's re-run; the g values are P401's, not asserted by a test). At the coherent end ρ rises with depth
  (g ≈ −0.06, −0.02 at T = 5; −0.07, −0.02 at T = 20, 4 → 16 → 64), which `RunCoherence` admits.
- Open: monotonicity at a tuned branch factor with one shared schedule and one-signed slopes.

## 2026-11-21 — The depth law's ρ = 0 end fails for a pre-norm ReLU-MLP stack under Adam at T = 1, 5, 20

`tests/test_depth_write_gram.py`: one traced pre-norm ReLU-MLP stack, `GraphModel` + `EngineOptimizer` with the
`Coherence.INDEPENDENT` Adam coefficients (the run consumes `depth_factors`' ρ = 0 ratios, checked per physical copy),
batch 1, probe = train, frozen embedding and readout, width 512, 10 seeds, each draw on a depth-stable stream. The
end predicts a depth-free makeup ‖h_L − h_0‖ / ‖h_0‖. Measured (means; makeup ratio and z of the per-seed log contrast
against L0 = 4, z against an independent random-sign null; values measured, the test pins the detectors):

| T | ρ_T at L = 4 / 16 / 64 | D / ‖h_0‖² at L = 4 / 16 / 64 | makeup ratio L = 16 / 64 | z |
|---|---|---|---|---|
| 0 | −0.01 / 0.00 / 0.00 | 1.61 / 1.62 / 1.61 | 1.02 / 1.02 | 0.8 / 0.6 |
| 1 | 0.099 / 0.093 / 0.066 | 2.14 / 2.06 / 1.87 | 1.33 / 1.87 | 16 / 31 |
| 5 | 0.32 / 0.24 / 0.18 | 4.98 / 3.65 / 2.95 | 1.33 / 1.95 | 15 / 28 |
| 20 | 0.43 / 0.42 / 0.39 | 14.5 / 9.7 / 7.4 | 1.46 / 2.37 | 18 / 40 |

- The diagonal D / ‖h_0‖² falls with depth; the growth is the off-diagonal factor 1 + (L − 1)ρ_T (makeup² = D (1 +
  (L − 1)ρ) / ‖h_0‖²); the makeup contrast is above 0 at every L and T ≥ 1. An earlier side run at L = 8 (previous
  draws, not calibrated) grew it ×1.11 / 1.10 / 1.16.
- ρ_1 against the refereed limit recursion (`tests/relu_sign_recursion.py`, Theorem A's object; the sign step's exchange
  with the limit is open), executed with Adam at base eps 1e-300 (every entry within 1e-10 lr of the sign step), 40
  seeds: the rms gap is smaller at width 1024 than at 256 (0.0136 / 0.0040 / 0.0022 against 0.023 / 0.0086 / 0.0041) and
  no mean gap is detected at 1024; a linear unit is rejected there. Neither convergence nor a bias bound is claimed. The
  shipped Adam at the base eps moves all but under 1e-4 of the entries by lr sign(g) to within 1e-3 lr (checked at seed
  0, width 1024). The ρ = 0 end's exponents under Adam (branch multiplier L^-½, depth-free hidden lr) are those TP VI
  calls "scaling only the blocks", (α, γ) = (½, 0), which its Claim 7.2 classifies as unstable for its block-depth-1
  residual networks (one perceptron layer per block; `docs/papers/tp6.md:11, 102, 147`). This stack has two maps per
  block, which TP VI covers by argument and experiment only (its Section 9, `tp6.md:175`).
- Controls: an independent random-sign null replicate is silent against the reference (|z| ≤ 2.2); the coherent end
  (branch L^-1) falls from L = 4 to 16 and grows by less than the prespecified 5 % from 16 to 64 (the 16 → 64
  ratio ×0.87 / 0.97 / 0.98 at T = 1 / 5 / 20);
  a zero-init last map writes the damped sign step, parallel to within 1e-6.
- No coefficient changes. The asserted ρ = 0 (`RunCoherence(0, ·)`; `DepthFactor.ratio` at ρ = 0, not `bounds[0]`:
  the bounds are sorted) is not a transfer rule for this stack at L = 16 or 64 from L0 = 4 at T = 1, 5, 20. Other
  architectures, tasks, batches and optimizers are untested.
## 2026-11-23 — Adam eps along duration: Complete(d)P's sqrt(D) is Malladi's batch rule, a differing assumption

- **Theory** (`docs/research/adam_eps_duration.md`, with each part's hypotheses and proof status; no engine exponent
  changes).
  - Adam's gauge (claim adam_sde_scale_invariance) reduces the run to one chain that reads eps as eps sqrt(B):
    exact for runs from the same start with zero moments and a noise law that does not move with B.
  - Along B at fixed D both rules are Malladi's B^-1/2: his theorem needs states matched at a positive time (a warm
    start); from zero moments the limit is P47 item 1's, under its oracle hypotheses.
  - On the iso-horizon family (mean gradient ~ D^-1/2 at fixed one-sample noise) the engine's eps is exact along
    B ~ D (same hypotheses) and is the eps of P47's limit along D; the paper's sqrt(D) freezes the run (sketch).
    With one-sample noise ~ D^1/2 instead (the same family rescaled) the roles swap, so neither family says which
    rule suits a fixed loss.
  - On a fixed loss, sqrt(v_hat) averages the path's second moments; if that average has no D power (an
    assumption: constant noise scale, noise-dominated), the engine's eps keeps rho = eps / sqrt(v) and the paper's
    raises it by sqrt(m_D). As D grows the paper's run tends to a heavy-ball gradient flow of D-independent time
    and loss (sketch; `FIXED_DOMINANT` at gamma_D = -1); its rate of approach is not derived. No loss optimum of
    eps along D is derived for either rule.
  - The paper's cell follows from its stated "B and D together need no change" plus the batch rule: a differing
    assumption, not an error. At an identical state the steps differ by at most rho (sqrt(m_D) - 1) relative.
- **Engine.** An emitted eps states its response, generated from the step's grade records: `co-scaled eps` or
  `dominant eps` (unchecked range; only lr * eps^p determined, p read off the records).
- **Experiment** (`experiments/eps_duration.py`, shipped `param_groups` + `EngineOptimizer`, 5 seeds per round, null
  = stream split, registered in `experiments/eps_duration_preregistration.md`). Gates that did not pass: round 3's
  C1 (B x4) and C3 (B x1); round 4's P1, N1 (one of 12), N2 (all groups), J1 and J2 (INVALID).
  - sqrt(v_hat) along D on a fixed loss, per doubling (the paper's factor keeps rho only at +1/2): linear toy
    -0.001 +- 0.002 and +0.003 +- 0.001; label-noise MLP, three groups, -0.05 to +0.04 (SE <= 0.009; several
    resolved from 0), each >= 60 SE from +1/2. So rho moves -0.003 to +0.040 per doubling under the engine's eps and
    +0.46 to +0.55 under the paper's, over D x1..16 on these two tasks.
  - Interpolating MLP (no label noise): sqrt(v_hat) falls -0.29 to -0.38 per doubling, so rho grows under the
    engine's eps too (and +0.70 to +0.87 under the paper's): neither rule keeps rho where the noise shrinks with
    the loss.
  - eps binding hard (rho ~ 25, linear toy, pinned constants): the paper rule's loss approaches the derived
    gradient-flow value (log2 ratio +0.63, +0.32, +0.16, +0.08 at D x1, 4, 16, 64); the engine rule's loss falls
    at -0.91 per doubling. Separately, the paper rule's loss D-slope over D x4..64 is -0.062 +- 0.002: the
    registered "within 3 SE of 0" failed, so a plateau is not shown at these sizes.
  - rho ~ 1, pinned D^-1/2 lr: on the (lr, eps) grid the paper's transferred point has the lower loss (0.18
    against 0.50 log units above the grid minimum at D x16). The joint optimum is not resolved (fits not bracketed, gate INVALID). Its unbracketed numbers,
    descriptive only: lr* falls as D^-0.79 +- 0.01, faster than the shared D^-1/2; eps* moves -0.21 +- 0.09 (B x1)
    and -0.38 +- 0.09 (B x4) per doubling.
  - Iso-horizon family, realised approximately (only the label-noise part of the toy's noise is held fixed; it
    cannot separate the rules): loss-optimal eps moves
    +0.005 +- 0.008 (B x1) and +0.032 +- 0.008 (B x4, resolved from the engine's 0; gate failed) per doubling over D x4..64, 62 SE from
    the paper's. The gauge control's trajectory is bitwise exact.
## 2026-11-23 — Metamorphic rewrites: seven structure-reading gaps, fused slices equal up to exact rescalings

`tests/metamorphic.py` rewrites a module into the same function written another way (22 rewrites: Linear forms,
hand-written norms, row splits and sibling fusions, renames, residual-sum forms, identity ops, reordering, slicing and
view forms, explicit weight sharing) and compares the rules parameter by parameter, each gauge read in multiplier-free
coordinates, up to the loss's exact rescalings (`rescaling.Rescalings.exact`, rules moved by `rescaling.moved_rule`).
Each rendered split must be its gauge's, on both sides. A fused rule's eps must be its smallest trained slice's, each
slice's eps its own gradient's; a slice is compared at init only if the engine finds the loss exactly invariant to it
(`onset.invariant_params`) and an executed float64 move of it does not disprove that. An accepted move is executed
(one AdamW step stays covariant), and perturbed rules are shown to mismatch.
- Sweep: zoo, release Llama / DeepSeek and cl-blind-w6's P420 cases (12 run). Blind: 208 pairs, 141 agree, 66
  refused, 0 mismatch. Release Llama: 19 pairs, 14 agree, 5 refused. DeepSeek: 7 pairs, 5 agree, 1 mismatch (g), 1
  refused. DeepSeek's sublayers unpack a child's tuple, so only its module rewrites apply.
- Fixed: einsum ellipses and implicit outputs, `torch.narrow`, `unflatten`, a stack-sum residual, the hand-written
  layer norm, a constant-extent concat read as a runtime position, a `free` name that is no module.
- Fixed: a piece of a feature concat that is exactly one operand in every build, at literal sizes (q, k, v split back
  out), now reads as that operand; a split at a runtime size (``x.size(1)``) keeps the concat. Before, the concat gave
  every part the largest slice's gradient (eps off).
- Fixed: an untrained parameter the loss ignores (a key bias) was pinned before being projected out, which pinned the
  weight it is tied to and lost q -> c q, k -> k / c from `rescaling.gauges` and the solver's exact moves. No
  derivation golden changes (all 26 shards, slow ones included).
- Fixed: a concat's layout crashed on an axis beyond its parts' layouts (Mamba, interleaved split). A stack's sum
  written as additions is refused where the sum promotes or accumulates wider (integers, mixed or reduced-precision
  dtypes: fp16 65504 + 65504 - 65504 sums to 65504, adds to inf).

Open (pinned in `tests/metamorphic_known.json`, which only shrinks from the merge base with origin/master on):
- (a) An op on the stream inside a block (`x * 1` first) loses the residual. One between stacked blocks breaks the
  stack.
- (b) `torch.stack([a, b], -1).flatten(-2)` of features beside positions: the stacked axis enters as a position, and
  the graph check refuses the trace.
- (c) GPT with LayerNorm written out inits the residual-branch biases at L^-1/2. The module form inits them at L^-1.
- (d) A conv bias before BatchNorm is stepped once the conv output is transposed twice: the conv output records no
  executed layout.
- (e) A feature regroup after a conv is refused.
- (f) A fused projection of width and fixed rows (GQA's fused qkv, Mamba's dt / B / C) is refused: its rows are not one
  power law.
- (g) DeepSeek's mHC `fn` (rows pre | post | res) as row blocks that straddle the slices: a slice of the concat spans
  blocks. The slice analysis states "row-block step unchecked" and puts eps at each block's gradient (L^-1 n^-1/2),
  not at pre's L^-2.
- Also refused: `torch.finfo(x.dtype).eps` as a norm eps, `x.var(...)` in a layer norm, rope table products summed as a
  list.

Fusing q, k, v whose own rules differ is not a bug (GPT, two width-growing heads). The fused rule serves every slice.
Split and fused differ by an exact rescaling of v against the output projection, with the fused eps at the smallest
slice's gradient (`parts.row_block_steps`).

## 2026-11-24 — At c = 10 the horizon reading's loss-optimal decay is flat over depth, the fixed-point one's drifts (descriptive)

`experiments/decay_regime.py`: alpha = 1/2 pre-norm transformer on the shipped path, every group decayed, arms built
through the engine: horizon = no declared run (the default, `decay horizon` stated), fixed point = a run declared
coherent at each grid point (`DecayRun(..., coherent=True)`, chosen for all six step-share-L^-1/2 groups at every
cell; with coherent=False every cell is undetermined in c and `param_groups` refuses). A sparse Markov chain with half
the training labels resampled each step keeps a loss floor (training loss 1.56-1.85 at every depth); that does not
establish incoherence over the decay window. 3 seeds, wd grid 0.1..1.6 a factor 2 apart, wd* from a quadratic fit in
log wd; the bracketed ranges are seed-bootstrap percentiles over only 10 distinct resamples (paired across arms; 0 of
2000 lost an interior optimum or a depth), not calibrated 95% intervals. Slopes are descriptive: the contrast has no
calibrated null.

| (c, steps) | arm | wd* at depth ratio 1, 2, 4, 8 | slope [bootstrap range] |
|---|---|---|---|
| (2, 500) | horizon | 0.306, 0.327, 0.360, 0.371 | 0.096 [0.091, 0.101] |
| (2, 500) | fixed point | 0.306, 0.342, 0.399, 0.399 | 0.137 [0.114, 0.167] |
| (10, 2500) | horizon | 0.457, 0.472, 0.459 (to 4) | 0.003 [-0.020, 0.026] |
| (10, 2500) | fixed point | 0.457, 0.526, 0.577 (to 4) | 0.167 [0.117, 0.250] |

Paired contrast (fixed point minus horizon): +0.040 [0.023, 0.069] at (2, 500), +0.165 [0.092, 0.245] at (10, 2500).
Detector (an extra L^1/2 on those groups' wd, horizon arm): -0.155 against an expected -0.152 at (2, 500); -0.117
against -0.199 at (10, 2500), an under-response that weakens the (10, 2500) contrast. The expectation comes from
curvatures measured on the same runs, so the two are not independent. c = 40 had no interior optimum within
affordable steps. Reading: declared coherent, the fixed-point arm's optimum was not depth-free on this task; nothing
here shows the horizon reading loss-optimal in general.

## 2026-11-24 — A decayed group's radius fell twice as fast as its box; a learnable teacher is the plausible cause

HARD_decay_objective 6.2 measured the alpha = 1/2 pre-norm gains' radius under the horizon rule at L^-1.19 (box
L^-1/2; post-norm gains L^-2 for L^-1). Not a bug (lr, wd, eps, init, betas and grouping checked). A plausible
diagnosis, not an independent prediction: the script's token teacher is learned to loss ~1e-3, so the gains' gradient
vanishes faster at depth (L^-1.32 at step 399 against L^-0.57 at step 0) while Adam's sqrt(v) remembers older,
larger gradients (L^-0.71). Those instantaneous exponents give -1.32 + 0.71 = -0.61 for the step, against a measured
time-mean step slope of -0.69 (Adam steps the filtered first moment, and the radius reads the decay-weighted history),
and -1/2 - 0.69 = -1.19 matches the radius only through that measured step slope. The measured coherent part
lr |mean u| / (lr wd) (the stationary mean displacement) matches the radius within 10%; a zero-mean step would add an
RMS fluctuation instead. Interventions predicted to restore -1/2 and met (3 seeds, ratios 1..8): half the labels
random (a loss floor, stationary gradient) -0.40 +- 0.00; beta2 = 0.9 -0.60 +- 0.02; eps x 1e-3 leaves the radii
unchanged at 400 steps. So 6.2's c = 40 rows do not test the box exponent and support the per-copy rule less than
stated. The post-norm rows were not rerun. Side observation, not split per parameter: under label noise the gains'
gradient falls as L^-0.98, not the L^-1/2 their eps rule is sized at.
## 2026-11-23 — Conformance coverage map: identifying checks catch post-norm depth; a loss-invariant class is caught

`experiments/conformance_coverage.py` (`validate.verify`: a pilot sizes a fresh confirmation, at most 32 seeds, for
power 0.8 at a 1/4 exponent departure, judged at the pilot's frozen level), the zoo and P420's measurable cases (3089
coefficient x axis cells), cl-train-v43 -> this change: passed 240 -> 1102, bounded 55 -> 49, consistent 0 -> 661,
underpowered 6 -> 136, failed 21 -> 90, undetermined 0 -> 58, unchecked 1160 -> 993 (each listed with its reason in
`docs/coverage_unchecked.md`), refused 1607 -> 0. A side passes or is bounded only through a check whose derived
exponent moves by at least the allowance plus 1/4 when the coefficient's is off by 1/2 (`coverage.identified`); init /
eps / decay / step checks read consistency at best. Not in the count: `llama_soap` (its derivation refuses the
declared spread), nGPT (no traced module), the DeepSeek-V4.1 replica (its 32-seed map did not finish in 100 min).

- P420 B1 fails BERT's attn_norm / ffn_norm / fc1 / fc2 lr and decay along depth (own step L^0.82 .. 0.85 vs L^0).
- P157 (a bias before BatchNorm given coefficients): a class's float64 gradient over its float32 rounding is ~1e6
  for real classes, ~1e-9 for these; below sqrt(eps64 / eps32) fails its step coefficients.
- Not caught: B2 (eps is consistency at best: its statistic is not measured), B3 (underpowered); NeoX's fused qkv rule
  is an exact gauge of the split one, so nothing fails, correctly.
- Undiagnosed (listed misses, `tests/test_coverage_misses.py`): the Llama q / k gradients through rope along width
  (n^-1.94 vs n^-1, on v43 too); BERT's attention-score gradients along width (q / k params n^-1.3 vs n^-0.75, at
  seeds 4 .. 35; at 0 .. 15 within the band); vitmoe's k and expert steps along depth.
## 2026-11-23 — Coverage failures diagnosed: a gradient compared at the wrong reading; the replica's width misses open

The zoo and the DeepSeek-V4.1 replica at 8 seeds (P420's case directory is not in the repo: its cells are not
re-measured).

- **Llama q / k gradients along width (measurement).** Grouped keys and values start at n^-1/2 and train to 1, so the
  training reading of the q / k gradients (n^-1, 1) sits n above the init reading (n^-2, n^-1), which the eps is sized
  at. `module_conformance` measures the first step's gradient and compared it with the training reading. Against the
  init reading, fresh seeds 100 .. 107: wq -2.05 ± 0.04, wk -1.01 ± 0.04, wv -0.54 ± 0.05, scores -1.52 ± 0.04. The
  default is now the init reading; an eps check's side is read from the eps law at its sizing gradient along the
  tested axis. No coefficient changes. Llama's failed cells 1 -> 0. The replica's `collapse.fn.weight` multiplier cell
  failed on its gradient row alone (forward -0.50 ± 0.01 against -1/2): -0.97 ± 0.07, training reading 0, init reading
  -1 (no longer failing; underpowered at 8 seeds).
- **Coverage reports the regime (review).** Every check observes the init or the first step, so an lr, eps or decay
  cell is at best `onset`, its trained regime unchecked; a wrong trained-gradient law passes every onset check.
- **mHC's alpha along width (7 lr cells; a hypothesis, open).** The use is alpha m with m = fn(x) ~ n^-1/2 at init
  and alpha_0 = 0.01; its change is alpha_0 dm + m dalpha + dalpha dm. Hypothesis: the n^-1/2 term m dalpha leads at
  these widths because alpha_0 is small. Shipped path, the same gate at alpha_0 = 1: -0.03 ± 0.04 and -0.05 ± 0.06
  (engine 0; alpha_0 = 0.01: -0.32 ± 0.05, -0.37 ± 0.08; two seed sets of 8), so the base constant matters. Not
  derived: the terms' base amplitudes (so the crossover's place) and the replica's seven slopes (-0.40 .. -0.51). The
  cells stay failed.
- **The replica's decoder router along width (1 lr cell, open).** -0.43 ± 0.02 against 0. The derived sign-coherence
  crossover (128 uses per step, 3.1x the base width) gives -0.30; the remaining -0.13 is not derived (todo O21).
- **Grouped-query score change along width (no coefficient cell).** -0.45 at widths 32 .. 128, -0.13 at 256 .. 1024,
  the same at 8 .. 512 positions per step (two seed sets each): not an n^-1/2 exponent, and not the positions'
  crossover. A two-term estimate (dq k_0 against q dk) gives -0.28 and -0.07: the direction, not the size. Open.
- **A bias before BatchNorm behind a position merge:** the entry below (engine bug, fixed).
- **Post-norm depth (P420 B1, 11 cells):** the entry below (engine bug; #421 derives the rules).
- **vitmoe's k / expert lr along depth:** a reconstruction (pre-norm ViT, separate q / k / v, top-2 of 4 routed
  experts) conforms on every key and expert row at 8 seeds. Not reproduced without the case.

## 2026-11-23 — A bias before BatchNorm behind a position merge is loss-invariant

The flatten merging a conv's two position axes is a reshape with a physical shape over the channel-first layout, which
`_keeps_positions` reads as moving positions, so `Reshape.invariance` stopped the bias's shift there and the bias kept
lr, eps and decay. A regroup now passes the shift whenever its executed axis links carry every feature axis whole
(`_executed_order`, as its lineage does): each output entry then has its input entry's features, so a vector the same at
every position stays one. This is exact shift invariance: training-mode BatchNorm subtracts the per-channel constant
whatever its eps (a scale invariance would not do). A regroup mixing the channel into the positions still stops it.
The regroup records the layout it read on its own op (`source_shape`; a conv output's is unrecorded). The signal
check's fault is now a class the data (an input the same in every example) makes the loss ignore; the signal is
evidence below the probe's resolution, not a proof of invariance.

## 2026-11-23 — Post-norm stacks along depth: the norm after a block's last add is read once; its gain needs lr L^-1

P420 B1's cause on cl-train-v43: `roles.blocks` ends the repeated block at its last residual add, so in
`x = N2(y + f2(y)), y = N1(x + f1(x))` the norm N2 (applied in every block) is read once, after the stack, and its
gain keeps Adam lr L^0 (both adds are read as residual writes). Validation of #421's in-stream gain lr L^-1, plain
torch (`experiments/post_norm_depth.py`), L = 2 .. 16, 5 seeds: a sign step of every block's gains at lr L^0 moves the
logits with slope +1.02 ± 0.03, at lr L^-1 +0.02 ± 0.03. Not fixed here (#421 derives the rules); the stack's class
checks stay listed misses.

## 2026-11-23 — One-step conformance is blind to a misread residual; a class's own step sees it

P420 B1 (post-norm BERT: only the first add read as a residual write) passes every forward / grad / delta check along
depth: the derivation predicts its own rules' one-step scales (attn.o's change L^-1, fc2's L^0, both measured), and
at L = 2 .. 8 the misread classes are a small share of the whole step (+0.19). Stepping one class alone (`validate`
"step", bounded by the whole step's change of the loss inputs) moves BERT's logits like L for the attn_norm and
ffn_norm gains (+0.93 ± 0.03, 4 seeds). `tests/test_conformance_coverage.py`'s post-norm stack, 6 seeds: post-add gain
+1.10 ± 0.045, the first branch's gradient (so its eps) -2.21 ± 0.08 and -1.27 ± 0.10 against -1 and 0 (listed
misses); its pre-norm twin fires nothing. A class's own step (`own`) reads its lr on both sides; its decay is
bounded from above only. Coverage before / after: `experiments/conformance_coverage.py` on cl-train-v43 and on this
change (README section 2).

## 2026-11-20 — A plain norm stack's final gain and small vocabularies miss the executed first step

`tests/test_first_step_mhc.py` `norm_stack` (embed → norm → MLP → norm → head, no streams), 48 hashed seeds: ln_f's
predicted / measured gain is 0.41 (8x16) / 0.56 (2x32) under Adam and 0.18 / 0.31 under SGD, every other gain within
budget: the final norm's statistic read at the mean (`NORM_STATISTIC_AT_MEAN`) is engine-wide, not mHC's. At vocab 4
every gain misses (Adam 0.60-0.73, SGD 0.27-0.46: token collisions); at vocab 2 the mHC stack's W_up / W_down read
1.40 / 1.55. All pinned in `tests/known_misses.py`. Not diagnosed.
## 2026-11-20 — The Sinkhorn-balanced step is a position sum, not a flat spectrum

P156 DIFF 1 (blind referee): V4.1's balanced `head.weight` (vocab 256, width 32 .. 512) moves its target logit by
n^1.001 ± 0.005 per unit lr, so lr ∝ n^-1 (wd ∝ n), where the engine read n^-1/2. Cause: `Balanced` was read as Muon's
flat spectrum at the rank the counts read (r ~ width under the vocab), but its step D_r G D_c keeps the gradient's
spectrum, and an input's own term x^T D_c x sums coherently over the fan-in. It now reads as a normalised sum over
positions (`Structure.SIGN`, `update_norms.BALANCED_POSITION_SUM`), as Adafactor's factored D_r G D_c already did.
Measured through the shipped path (`tests/test_balanced_measured.py`): the head under a fixed vocab n^1.03 per unit lr,
a hidden matrix below its uses on correlated inputs n^0.95-0.99 (the flat reading: n^1/2 for both), where Muon, whose
polar factor is flat by construction, follows its own flat reading. Open: on inputs spanning the fan-in below the
uses the balanced hidden step measures n^0.63 per unit lr and Adam's n^0.59 (both read P fixed, n), Muon n^0 at its
flat reading; a whitening readout under the vocab measures n^0.75 per class against its flat reading's n^1/2.
## 2026-11-20 — The unit gauge ran muP on the traced path; it now executes unit scaling there

Chief Scientist's P152 referee (d): `Traced.init_plan` drew the module's own std and
`parameter_multipliers` read only `rule.multiplier`. Base gains and op constants existed only in `GraphModel(unit=True)`,
so README's `PRESETS["unit"]` trained the muP arm at base, with no error.
- A unit gauge's rules (`Rule.unit`) now execute unit scaling on the user's module: unit stored entries; each torch name's
  multiplier carries its use's base gain and the op constants. The constants move exactly into parameter multipliers by
  the ops' rescaling rules (`rescaling.absorbed`); a constant with no exact move (into a residual add, a norm's eps, a
  returned tensor) is refused.
- Equal to `GraphModel(unit=True)` to 1e-12 (logits and an AdamW step) on MLP, tied GPT, depth-stacked GPT and a
  SwiGLU block (`tests/test_unit_traced.py`); with the rules marked non-unit (the old path) the logits differ. Llama is
  refused, as by `GraphModel(unit=True, seq_len=...)`: no init statistics for RoPE's fixed tables.
- The per-group base ratios this fixes (lr in effective-weight units ∝ a, eps ∝ 1/a) are a choice, stated
  (`UNIT_BASE_RATIOS`), not derived; `rules_data` exports the base gains.
## 2026-11-20 — At a fixed eps a normaliser's sub-eps heads are draws of the eps-regularised law

P151 (refereed, `results/pro_answers/verify/P151.md`): at a width-free statistic the TP limit keeps the executed eps,
so ||DF|| <= eps^-1/2 and the tail guard's own criterion (finite particle variance) holds at every vanishing order.
- `_degenerate`'s multiplicity veto fired with probability -> 1 in N at the delta rule's first positions (~13% of
  position-0 heads below eps 1e-2 in the delta readout; 0.106 at the shipped head) and refused every group whose step
  moved a delta output: removed at order 0.
- The guard now refuses only where eps vanishes in the limit (in practice eps = 0: a growing RMS input saturates
  first); at order 0 a low-order input is read under `FIXED_EPS_PARTICLES` (finite, uncertified moments). In the
  delta readout at eps 1e-2 W_q stays undetermined for other reasons: its step takes sub-eps heads past their
  singularity on some replicas (rho 1.04, R3), and its particle bias bound is ~1e3 times kappa on others.
- A screen: the paired replicas' mean log(d0^2 / d1^2) must sit in [log 2, log 4] within a Chernoff bound (each term
  log 2 + 2 log|Cauchy| under the nested Gaussian null). Calibrated on Gaussian, bias-dominated and heteroskedastic
  nulls (observed <= 0.05%, asserted <= 1%); fires on ~30% of eps-free order-1 tails at R = 12. The variance-ratio (F) form misfired on
  8-10% under replica scales spread by e, a normal-approximation threshold at R = 2: both dropped.
- Erasing beta is radial (P141 §3). A norm with eps no longer claims an infinite vanishing order (|y| ~ |x| / sqrt(eps)
  near 0), and a centred normaliser reads no input as radial (centring can cancel the O(|x|) bound).
## 2026-11-20 — A fixed count is the rank's limit even where a growing fan is below it at the trace sizes

P157 blind (llama-precond): Llama's wk / wv (n / 4 rows) at 256 tokens per step read r = fan-out at the trace widths,
where n / 4 < 256, so Shampoo's eps took n^-1 L^-2. As n grows r saturates at the token count: eps L^-2, as at wq.
The referee's probes agreed (top eigenvalues flat in n; the base reading's eps grew the between-refresh update's
spectral norm like n^0.24-0.41). Fixed:
- `read_rank` reads r as the terms' min on every ray: one term's size where it is smallest along every axis, an
  envelope where terms are smallest along different axes (a weight tied across depth: min(L T, n)).
- Along each axis the finite-size side is an "above" crossover (wk / wv: 4x the base width).
- `full_rank_reading` refuses a distinct-input cap that binds in the limit.
- Measured past the crossover (Shampoo's first-step L on the zoo transformer's W_up1, T = 64 tokens per step, widths
  128-2048, 12 seeds): trace / rank slope +0.001 and top eigenvalue -0.08, against the derived 0 and the full-rank
  -1. The median rises toward flat only slowly (local slopes 0.53, 0.21, 0.16, 0.06): the flat-spectrum premise is
  pre-asymptotic at n / T = 2-8. The test's 24 seeds
  (trace / rank slope over the widths, derived / finite-size side):
  - T = 64 at 4-16x, past the 2x crossover: Shampoo -0.002 +- 0.007 (0 / -1), SOAP +0.089 +- 0.004 (0 / -1/2);
  - T = 512 at 1-4x, below the 16x crossover: Shampoo -0.97 +- 0.02, SOAP -0.51 +- 0.01, the finite-size side.
- Open: at n / T <= 8 the flat-spectrum premise (`FLAT_GRADIENT_SPECTRUM`) is not met (the median above), and SOAP's
  +0.089 +- 0.004 against the derived 0 is about 22 standard errors off: unexplained (pre-asymptotic or the
  rotated statistic's own law), not counted as agreement.
- The MoE case's router (`route`): its "scores" deviation under Muon (+0.26 to +0.28 against the reading N) is gone.
  The limit reads the fixed 32 positions per step, and the fast tier conforms. feature_softmax's W_router deviation
  is a different case and stays declared.
- Consequence: where a trace has more tokens per step than its widths (the release models at 1024 or more), every
  rank-reading optimizer's hidden rows take the fixed-rank limit, the full-rank regime only below the reported
  crossover (about tokens / width). AdamW, Muon and Moonlight read no rank: their rules, the demos', are unchanged.
## 2026-11-21 — A source each term shares with boundedly many others keeps a product sum CLT

Odd mean-zero terms each correlated with boundedly many others sum at the CLT size. `product_coherence` dropped every
source two terms read one entry of, so rope's paired pieces (0d33e8120) made q·k over a growing head dim coherent and
the corpus rope models lost their `vanishing` lint finding; shifted overlapping slices were over-stated the same way.
`lineage.bounded_along` keeps such sources (backstop of 3e44c256d). Same run: #283's eps (the run's smallest gradient)
damps no zero-init adapter step, reads mHC's init copy defect, and puts the TP limit's unproved block-0 zero inside
Adam's step window; the tests were restated to the derivation.
## 2026-11-23 — A depth read's query gradient counted its sources twice

`depth_read`'s query gradient sum_s alpha_s (g . (v_s - h)) u_s read each source at the stack's scale and summed the
n sources again (n^1/2 at init, n in training). The stack's scale is its state, the sources' own depth sum, so that
count is already in it: the gradient is the adjoint of the op's `logit_read` and carries its gains, weight 1/n × g ×
the sources' sum × the features' gain. General rule: a sum over a stream's entries of terms linear in them is their
depth sum, never a second count gain.
- Behind a scale-invariant consumer (a norm after the read) g ⟂ h, the state's direction, and v_0 = S - B gives
  P v_0 = -P B: the start enters only through the writes. A trained query of such a read then sees the writes' depth
  sum B, not the state (`STATE_DIRECTION`, `solve.state_reads`: the push's own `depth_share`, its init sum, in
  training its change's too). Only the inputs a read declares the projection removes (`Primitive.state_projection`:
  the stack, and a partial sum that is its start); they read minus what the projection keeps, the writes and the
  read's other inputs. Where the loss sees the read's scale, the state. A read no source survives the projection of
  is refused (a one-entry stack without a partial: no gradient).
- The init gradient is the keys' matrix on its own transpose's product, U U^T g (claims.PROPAGATION_SPLIT,
  `ORTHOGONAL_KEYS`): per |g|^2 (N - 1) sum r_s^2 + (sum r_s)^2 for unit keys, a CLT part and the keys' mean term
  ((N + 1) sum r_s^2 + (sum r_s)^2 for Gaussian keys before normalisation). The terms cross at L ~ N (the record's
  constant is read at 1).
- AttnRes (`tests/golden/derivation/attnres.txt`): the queries' init gradients are max(L^-1/2 n^-1/2, n^-1)
  (`read_out`) and max(L^-3/2 n^-1/2, L^-1 n^-1) (in-block): along depth at a fixed width 0 and -1, with the
  crossover below which -1/2 and -3/2 hold (`Derivation.crossovers`, "param" rows); in training at most 1 and L^-1
  (attained once the writes grow to the start with a non-cancelling part orthogonal to the read). SGD lr follows the
  training gradient; Adam / Muon eps is sized at the smallest reading (`eps_readings`), the init one.
- Finite depth (`depth_read.key_share`, `query_moments`, from the predicted RMS): given the keys the gradient's
  second moment is (tr M^2 - |M h|^2 / |h|^2), M = sum_s r_s u_s u_s^T, h = sum_s r_s u_s; its mean over independent
  spherical keys by quadrature (the trace's exact mean its control variate; relative SE 0.002), valid at any n and N
  (two equal sources: (1 + 1/N) / 2, the orthogonal keys' 1 - Σ r_s^4 / (Σ r_s^2)^2 the n << N limit). A query's
  blocks pool by their consumers' gradients, a backward recursion over the reads (a branch's backward gain read as
  its forward one: exact for a linear branch, not derived for an attention or a nonlinearity).
- A read at block l sees the l writes so far: the representative reading over-states the early queries by up to
  (L / l)^1/2 at init, L / l in coherent training; without a norm the early queries' gradients are up to L / l
  larger (`EARLY_READS`).
- `sum_rule` counted the sources inside the weight gradient's uses; the query gradient's sum over them is its own
  accumulation, read as the other backward sums (independent at init, aligned in training; no exponent moved).

Executed (`validate.measure` on `attnres_graph`, Adam, gradients at init, 24 seeds; depth slopes of the queries'
gradients, `read_out` then the in-block range):
- 2-8 blocks, d_model 32 (the conformance case): +0.15 ± 0.04; -0.32 to -0.80.
- 2-64 blocks, three held-out seed sets: -0.10; -0.86 to -1.06. #350's +1/2 and -1/2 fail all five rows there.
- d_model 128, local slope 64 -> 128 blocks: -0.42 ± 0.04; -1.32 to -1.38. The finite-depth predictions
  (`state_direction_bends` at those depths plus the exponent, nothing fitted) give -0.33; -1.35 to -1.37.
- d_model 32, local slope 64 -> 128 blocks (n past N, where `key_share` holds): -0.04 ± 0.06; -1.13 to -1.20. The
  predictions give -0.18; -1.21 to -1.23: the in-block rows agree, `read_out` sits 0.14 above (open, todo O7b: not
  the keys' moment, exact there).
- Conformance rows against the finite-depth predictions: `read_mlp0` +0.05, `read_mlp1` +0.03, `read_out` +0.10
  (three seed sets: +0.10 / -0.02 / +0.04), `read_attn1` +0.19, `read_attn0` +0.31 ± 0.06 (were +0.26, +0.33, +0.11,
  +0.38, +0.50 with equal block weights; the exact keys' moment moved none by 0.01). The attention reads' consumer
  gradients are up to 3x the recursion's at block 0 (todo O7b): the case's depth `Miss` stays for `read_attn0` and
  `read_attn1` and the block rows, and the fuzz band stays calibrated without its two runs. The bends are derived
  offsets (`Deviation.derived`, premises `STATE_DIRECTION`, `ORTHOGONAL_KEYS`): valid only where the run states
  them, not asked to be seen; every other deviation still must be (`validate.stale`).

## 2026-11-19 — V4.1's own step on mHC's projection is UnitRMS, which declares no row-block share

With #340, V4.1's preset steps `hc.fn` by RMS-matched Muon (`UnitRMS` over `Orthogonal`), not Balanced, so #334's
Balanced reading (read slice zeroed by tau) no longer applies to V4.1's own optimizer. `Wrapper` does not forward its
inner's `row_blocks`, so the projection keeps the "declares no share (`RowBlocks`)" refusal (`test_mhc_depth`
`MHC_ROW_STEPS`). A positive scalar multiple of Muon's step keeps its slice ratios, so forwarding the share for
`scalar_multiple` wrappers would derive it in Muon's band (todo).

## 2026-11-19 — P60b and P60c certify product scales by shape or within a query budget, which realistic runs exceed

P60b, P60c (refereed: `results/pro_answers/verify/p60b.md`, `p60c.md`; on paper) for a Gaussian source W0, checked per
use by `backward_scale`:
- **Tall, any training:** ‖W0ᵀg‖² stays within [(1 − √ρ)², (1 + √ρ)²] of its CLT size for every g. Only the whole
  vector's scale: a slice, mask or coordinate stays stated (`product scale coefficient`). Wide forward scale from shape
  is not used: it under-states at dependent wide uses.
- **Query budget:** read only through causal products, Q = uses per step × (T + 1) fixed along every scaling axis
  (duration or batch moving T refuses) and d* ≥ 4Q − 2: within the sharp band of P60c.
- **Past it, ρ ≥ 1, refuted in general** (constructed losses); natural training stayed in [0.58, 3.6] (B = 128,
  T = 2000, Q ≈ 2.6e5 ≫ d), so stated as "query budget exceeded" at realistic scale.
- The old "SGD lifts it to 1 + ρ(1 + η)²t" was the trained matrix's drift; the init product stays 1 + ρ. Removed.

## 2026-11-19 — Sinkhorn's backward is two-sided off the gauge; its defects cross over per mode; row-coupled slice shares are derived

From gpt-6.2-astra and -sol (independent, in agreement, unformalised); each point checked on the executed ops:
- **Sinkhorn (gaps 7, 8).** At eps = 0, J^T M = S ⊙ M on the S-weighted gauge complement at every K; gauge parts pass
  only through the sums' defects, eps (σ_l² + eps)^(K−1) per nonconstant balanced mode (`tests/test_streammix.py`). The
  defect is Θ(eps) for a fixed draw only once eps ≪ σ_l², a crossover the logits' law sets: mHC's init sits in the
  eps^K branch, below fp64. Reading it as 0 would claim that branch's exponent, false past the crossover, so the
  mixing-only gradients stay upper bounds (`Assumptions.sinkhorn_defect_decay` declares a regime).
- **Row-coupled steps (gap 9).** Fixed-K Newton-Schulz moves a slice a power below the largest by its gradient ratio
  (two-sided, any rank) once its singular values leave the band (~1.4e-3 of the largest's), at its own rule before.
  Muon is read in its declared regime: polar, the rule under `ROW_BLOCK_SATURATION`; linear, the ratio. Through
  `validate` along depth 2–16, width growing, mHC's read slice sits at the rule and rejects the ratio end. Balanced
  zeroes rows below τ × the mean row RMS: a slice a power below takes no step in the limit, and at mHC's α = 0.01 it
  already leaves the rule in that range. The exact polar factor's SVD cutoff drops weak rows: bracketed.
- **Gate init (gap 10).** The engine's α init is Θ(1) along width and depth; whether that is the maximal stable init is
  not verified, and 0.01 is a base constant. The uniform-init-mixing premise is dropped (no rule reads it); fixed-mixing
  assumes the gate's correlation with earlier writes away at any gate scale.

## 2026-11-19 — Top-k swaps at init: beta = 1 uniformly in N and k for Gaussian scores

For i.i.d. Gaussian scores and a step independent of them with RMS r, E(entrants) / k ~ min(1, (N - k) / k,
(r / sigma) phi(tau_q) / q), q = k / N, with absolute constants (upper by counting cutoff crossings along a Gaussian
rotation, lower by disjoint boundary pairs and uniform spacings): beta = 1 up to sqrt(log(N / k)); near-full selection
(N - k fixed) adds (N - k) / k, so the rule over-reads there. A score-dependent step bounded in sup norm by r keeps the
linear upper side; under an RMS budget alone the worst case is a^(2/3), a = N phi(tau_q) sqrt(N) r / sigma (beta = 2/3).
After training nothing structural certifies a modulus (p22 Counterexample A, p25 Counterexample 11). gpt-6.2-astra,
unformalised; Lean target: `gaussian_expected_entrantFraction` on `Ops.routeSel` (two-sided, c = Phi-bar(2^-1/2)/204800),
via planar Gaussian rotation, the Beta(k, N - k) cutoff law and disjoint-pair reversals.

## 2026-11-19 — A polar router step concentrates on its selected rows: the unsplit-router refusal was a missing (N/k)^1/2

Selected RMS is at most sqrt(N / k) times the all-row RMS, with equality iff the change vanishes off the selection
(`SELECTED_RMS`); the flat gain is an all-row energy identity. For G = sum_p delta_p x_p^T (k-sparse delta_p, Gaussian
x_p) two independent derivations (gpt-6.2-sol, -astra; unformalised) give the coherent coefficient exactly,
c s = eta E||G||_* / (P k s) > 0, of order u D / sqrt(m), m = P k / N, with no floor at m = 1, and the selected mean
square ~ eta^2 (min(N, D) / N)(1 + D / m): the bound is attained at init iff P <~ min(N, D) (Monte Carlo 0.93-0.98),
below it otherwise; under `rank = "full"` alone the exponent is undetermined (it needs P k / N against D). At fixed k
with 16 positions and 32 seeds, Muon's router-only routed slope was -0.065 +- 0.02 against the selected-row reading 0
(the all-row reading 0.5 lower); with only a projection upstream of the frozen router trained, routed and score slopes
were +0.030 (band 0.063) and +0.007 for Muon, +0.038 and +0.007 for Adam, against 0. Open: the router logits' delta row
now carries the selected reading while validation measures all entries; the grown backward keeps the spread reading.

## 2026-11-19 — A fixed rank above one is flat, not rank one

`read_rank` read every fixed r as "one" (`ALIGNED`), so Muon over 16 fixed positions escaped the unsplit-router
refusal. A rank-R polar step has R unit singular values (RMS sqrt(R / (m n))): flat, not a multiple of G. "One" now
needs one term per step that no momentum lag lifts; else a fixed r reads `ExactRank(ONE)`, same exponents. Executed
(`EngineOptimizer`, widths 32-512): 16 position terms give 16 singular values in the Newton-Schulz band.

## 2026-11-19 — DeepSeek-V4.1's own optimizer by structure: head-wise queries, Muon on every non-table matrix

`geometry.DEEPSEEK_V41` assigned by fan growth, so every fixed-fan matrix (the one K = V head, `wkv_c`, the indexer,
the mHC projections) took the Sinkhorn-balanced update the paper reserves for tables and the head (§4), and wq_b was
orthogonalised whole although the paper splits Query and Key by head. Now: AdamW on vectors, Balanced on id-read
tables and class readouts (`ParamGeometry.lookup_side` / `class_readout_side`), RMS-matched Muon on every other matrix;
the replica's `headwise_muon` writes the queries (the indexer's too: the paper's "Query" read literally) as per-head
stacks; every key here has one head. Executed: each member's shipped step is gamma sqrt(max(rows, cols)) NS(M_h).
On the default replica the refusals are unchanged (router rows, hc.fn's row-coupled step); the head-wise replica's
full derivation does not finish (todo).

## 2026-11-19 — Top-k attention's selected-set boundary and auxiliary loss

The zero-valued sink defines every row. The flip is bounded by the post-step value diameter. With fixed top-k and
attended counts, the held change gives the upper exponent when it reaches the value scale. For dependent selectors,
the diameter's scale relies on stated exchangeability and RMS premises. Attainment requires noncancellation.
The auxiliary cross-entropy unit seed requires a fixed, nondegenerate visible count under its stated target law.

## 2026-11-19 — Pool's shared input at random logits

With normalized input Gram C and softmax Jacobian P, the logit-map energy factor is the row-summed ratio of
E tr(PCPC) at conditional logits to E tr(P²) at i.i.d. logits at the rounded score RMS. The law requires fresh Gaussian
maps of one dense Gaussian chain and equal-variance independent cotangents, independent of the forward draw. It uses
20,000 fixed-seed draws per layout with a 3% relative SE limit. A uniform block gives a + r b. Output moments and the
other gradients keep the independent reading.

## 2026-11-19 — Attention's realised query Gram

For Gaussian key and value maps of one Gaussian chain with normalized position Gram R, Isserlis gives E tr(J_t R J_u R) =
(a + b) tr(J_t J_u) + b tr(J_t) tr(J_u) for fixed Jacobians and an independent cotangent. Here
a = E[(tr Sigma)^2] / (E tr Sigma)^2 and b = E[tr(Sigma^2)] / (E tr Sigma)^2. The uniform query rule
requires zero between-sequence cotangent covariance and gives same-row factor a + b m. At random scores the query
rule drops the frozen-weight relative contribution (a - 1) + c b with row-dependent c >= 0.
## 2026-11-19 — Stream gradients' least fixed point is solved exactly; V4.1's coupled router rules diverge; its mHC jump is real

`solve._backward` stopped the streams' gradients at "the same growth twice in a row" (observed, not proved). Wrong both
ways: max(x, min(x + w, 5w)) grows by w twice and settles at 5w; near a face a growth repeats k times for any k. The
gradients are now solved as the changes are (free axes, `fixpoint`): settled, derived divergence or jump, or refused.
On the V4.1 replica (Adam, width / depth / experts / granularity) every coefficient is unchanged; the routers' held
inits now rest on a derived divergence: at the coupled rules dec.stream's gradient gains
min(L^-1 (experts granularity)^(1/2), L^-1 (n / granularity)^(1/2)) per sweep with no cap, unbounded on rays such as
experts = 2, width = 3 (no depth-uniform exponent there). The derivation takes 795 s against 647 s.

The mHC jump max(lower, min(x + (n - L)/2, cap)) is cap where n > L and lower where n <= L, and no least scale lies
above it (max(lower, cap - M (L - n)_+) is a pre-fixed scale for every M): two independent attempts (astra, sol)
agree that the exact object is a value per relatively open cell of the ray cone, faces included, carried through every
downstream rule and LP. The face value lower is sound under the stack's near-identity premise (per-block increments
K/L give e^K), not for a Theta(1) per-block multiplier. An SP arm's derived divergence at fixed depth is the same
statement (no depth-uniform exponent); a finite depth's exponent needs the causal unroll (F^(D+1)(0) bounds it only
where the sweep dominates each block, and can be loose). `fixpoint` fixes found on the way: a divergence after a
bounded substitution was reported as derived (x = min(x + y, w), y = x + y has least fixed point 0); a witness ray
rounded onto a face. Still open: mutual waits refuse representable systems (min(x + y, w), min(y + x, w): 0).
The one-equation rule and Bekić's principle are Lean claims (`fixpoint_least_candidate`, `fixpoint_bekic`).

## 2026-11-19 — The duration lr's token power is an asserted exponent γ_D; the batch power needs only noise dominance

Refereed theory P135 (`pro_answers/verify/p135.md` on `pro-answers`): with the engine's clocks and noise dominance at
both ends, Adam sees (η, B, K) only through T = η√B·K and τ = η/√B, so η* = B^(1−a) g(D) (a = ½ Adam, 0 SGD). γ_D =
d ln g / d ln D is not graph-determined, and loss or noise-growth power laws do not identify it.
- Engine: `TrainingScale.duration_exponent` (exact rational) replaces `MATCHED_HORIZON` and `iso_horizon`. A joint
  drift-diffusion match keeps its batch power and takes D^γ_D (`asserted_duration_exponent`).
- γ_D moves lr, step RMS, step diffusion, decay and coupled L2; ε ∝ B^-½, 1 − β ∝ B/D and per-step decay ∝ B/D do not.
- Unasserted, the first group is undetermined, naming the derived batch power and D^[−1, 0] (constant or floored
  schedule).
- The matched horizon is each transform's own exponent: −½ for Adam (all memory classes) and SGD (heavy ball as lr ×
  gain), so −½ reproduces the old coefficients; a sign step on a slow clock (B^1) matches at −1.
- A mean-dominated drift-only rule and a declared response read their own D power: no premise, and an asserted γ_D is
  refused (`UNREAD_DURATION_EXPONENT`). Open: O19.

## 2026-11-18 — The duration lr rests on a run premise (matched D / B_simple) that measured runs violate; √B holds inside its regime

Refines the entry below. Pre-registered regime test, `cl-batch-duration-regime`, `research/batch_duration_regime/REPORT.md`
(same setup, 3 seeds, B_simple = tr Σ / |G|² from a global-norm probe, an indicator for Adam's per-coordinate premise).
- **Duration:** the actual optimum moves as D^-0.37, D^-0.20, D^-0.11 over ×4 steps from 100 to 6400, against the engine's
  D^-½; the miss (+0.25, +0.60, +0.78 ± 0.22 octave) does not close with K, nor with a constant lr. D / B_simple grows
  ×1.3–4 per ×4 tokens on every pair, two probe seeds: no run is on the iso-horizon family.
- **Batch at fixed tokens:** √B holds while B < B_simple at both ends (T1, T2 and its schedule variants), and fails
  once the target is mean-dominated (T3: B / B_simple 2.5–3). The fixed-step batch miss (+0.85) is the duration miss
  (+0.60) plus a passing √B step (+0.25).
- **Cause:** no derivation step. `TrainingScale.weak_force` asserted A ∝ σ D^-½ for every run, which is the premise
  D / B_simple matched; real runs violate it, and the engine arm (`ER`, `arms.engine_training`) applied it to every run,
  so the engine's fixed-force refusal was never reached.

Belief: the batch rule is right inside its regime; the duration rule is undetermined at CPU scale (no run on the family)
and wrong as applied off it. The engine now says so (`cl-weak-force-premise`): the convention is `TrainingScale.iso_horizon`,
an assertion; every determined schedule states `MATCHED_HORIZON` ("matched D / B_simple runs", `sde.py`), and two-moment
dominance names B_simple and which end is only asserted. A scale off the family, the default included, is refused
(`NO_ISO_HORIZON_FAMILY`), now before the missing A / σ hid it. Undetermined, not conditional, without the assertion:
A's law along D is a property of the runs, which graph structure cannot fix. The 1 − β clocks still move off the
family: they are the memory class's trajectory-matching choice (`BETA_CLOCK_KEPT`), not read from A. Open: a derived duration law off the family
(O18).

## 2026-11-18 — Adam's batch and duration lr optima miss the engine's rule at the tiny-model operating point; the cause is open

Pre-registered replication, `cl-model-kappa-replication`, `research/model_kappa_replication/REPORT.md`. Adam (0.9, 0.95),
Llama width 128, depth 4, char TinyShakespeare, 400 steps, batch 16, 3 seeds, CPU. The engine arm applies its rules at
the target's sizes. The rule is `TrainingScale.weak_force` (`sde.py:311`): A ∝ σ D^-½ with noise dominant at the base
point, "a convention asserted there, not derived". Under it lr ∝ √B · tokens^-½.
- **Batch ×4 at fixed steps (tokens ×4):** the engine gives lr ×1; the optimum of the engine base moved +0.85 ± 0.10
  octave (global lr +0.55 ± 0.05): both arms miss a √B-type term, cause open.
- **Duration ×4 (400 → 1600 steps):** the engine gives lr ×½ (tokens^-½, with its β and wd clocks); the engine-arm actual lr
  optimum moved −0.40 against the predicted −1, an error of +0.60 ± 0.07 (global lr: −0.32 ± 0.24).
- **Depth (d8 vs d2):** the engine's rules transferred within +0.16 ± 0.16, against −0.68 ± 0.21 for one global lr.

Not a verdict on the SDE rule: the operating point may sit outside the regime its assumptions describe. Candidates, none
tested:
1. **Too few steps.** `ISO_HORIZON` (`sde.py:114`) needs the normalised force, noise covariance and clocks to have
   converged. The Lean frozen-parameter bounds (Gaussian innovations, Θ only) are explicit for K ≥ φ², at β_min = 0.999:
   drift from K ≈ 2.4·10⁴ and diffusion from 1.4·10⁷ at φ = 1 (findings 2026-10-31). These runs have β2 = 0.95 and
   K = 400 steps (2 % warmup, cosine to 10 %), so those thresholds do not apply directly.
2. **Force convention.** A ∝ D^-½ with A/σ = ½ at the base is asserted. Optimum-transfer
   (`OPTIMUM_TRANSFER`, `sde.py:129`) is stated for the matched lr, not shown at this scale.
3. **Batch against the critical batch.** `weak_force` asserts A/σ = ½ at the base point (`mean_noise_ratio`,
   `sde.py:317`; checked in `moments`, `sde.py:369`). If B = 16 is already above this model's critical batch, that
   assertion fails.

Operating point: tiny width, 400 steps, 3 seeds (open item O18).

## 2026-11-18 — A model-level loss-rate κ does not predict optimal-lr shifts

Two tests, same setup (Adam, width 128, depth 4, 400 steps, batch 16, 3 seeds). κ is the first-step loss rate at the
source's operating lr; the predictor is lr_g(B) = r_g(B) · c*_A · κ_A / κ_B (engine rules × 1/κ_model).
- **First test, `cl-rules-model-kappa`, `research/rules_model_kappa/REPORT.md`:** 11/12 pairs within ½ octave, rms 0.31;
  κ alone also 11/12. Both κ definitions were written before any result; the headline was chosen after seeing both.
- **Pre-registered replication, `cl-model-kappa-replication`, `research/model_kappa_replication/REPORT.md`:** 9 new pairs.
  Engine rules × 1/κ passes 3/9 (rms 0.62); one global lr passes 5/9 (rms 0.46); the engine rules alone 5/9. The
  shuffled-prediction null gives p = 0.92 for rules × κ (0.33 against 0.44). All five registered hypotheses fail as registered (H3: C2 passes, C1 fires at the wrong size).
- **Where κ misreads:** tying (the optimum drops 0.6 octave while κ rises), logit multipliers
  (out2 / out4 / out8: κ overshoots by 0.6–1.1 octave, the truth is about 35–60 % of log₂(1/m)), and an Adam
  bias-correction change (the control moves κ 0.83–0.88 octave, the optimum not at all). The registered curvature
  correction f has the wrong sign at init.
- **Controls:** a ×4 lr-unit change moves κ only 0.54–0.62 octave, ×16 0.07 (global) and 0.41 (engine), and ×64 gives
  κ ≤ 0 (undetermined). κ is not an exact lr-unit invariant at the registered step.

Belief: a model-level loss-rate κ is not a predictor of optimal-lr shifts. The first test's 11/12 most likely mixed the
post-hoc choice of definition with a pair set dominated by common-Jacobian rescalings (width, res4, the mixers), which κ
absorbs by construction; this is argued, not tested. Rules × κ passes depth (+0.10), fails batch (+0.85), duration (+0.60), tying and the logit multipliers, and passes
mostly the small-shift pairs. The engine has no whole-model κ path, and none should be added. Operating point: tiny width,
short runs, 3 seeds.
## 2026-11-19 — SOAP's flat reading needs a diagonal gradient above eigh's roundoff; Sign(M) of fixed terms is rank Θ(1)

Matrix-optimizer referee (`pro_answers/verify/matrixopt.md`), on the executed optimizers at the engine's eps and betas
(`tests/test_soap_premises.py`, `tests/test_update_norms.py`):
- **SOAP.** Step one is U diag(s/(s+ε)) Vᵀ for any spectrum (‖·‖_op ≤ 1 + 5e-6 at ε = 1e-8 s_typ, n ≤ 2048), so
  `flat_gradient_spectrum` now sizes only the eps (Shampoo too, at e_l + e_r = ½). The 2026-11 excess (1.05 → 2.05)
  is eigh roundoff: C u n s_max / ε, product-gradient C ∈ [1, 2.5] (median of 8 seeds), ∝ 1/ε, < 0.02 in an SVD basis;
  float32 saturates (> 2 at n = 512 even at 1e-8). `damping_above_roundoff` now covers every rank as an undetermined
  width crossover. A stale or noisy eigenbasis makes step 2 dense, entries ±√(1+β₂)/(1+β₁) exactly (‖·‖_op 19 / 38
  at n = 128 / 512); 10% noise does it at steps 2–5. Stated as `eigenbasis_diagonal_gradient` (SOAP, Shampoo); the
  noisy regime is not derived.
- **AdaMuon.** σ₁(Sign M)/n → Γ(k/2)/(√π Γ((k+1)/2)) for k terms (within 3n^-½, k ≤ 6); Newton-Schulz lifts R_K(k)
  modes (within 15% at K = 2, 3); step 2 is 0.6–0.75 of rank one (σ₁(sgn step) = σ₁(Sign M₂) within 2%); step 3 is
  flat at n ≤ 1024 and not at 4096 (0.98), ∝ √n at K = 2. `sign_full_rank` is deleted: "auto" is the gradient's
  reading (full only under `full_rank_gradient`), its crossover undetermined (`sign_term_count`).
  `entry_moments_spread` needs an incoherent sign pattern: an exact polar of Sign(M₂) is flat with sgn = Sign(M₂).
## 2026-11-19 — A broadcast stack's change rule over-read its built term by G^1/2

A broadcast `grouped` use read claims.PROPAGATION_SPLIT at a member's fan-out, while its built part was seeded through
the stacked backward (G·out). Since W_h Σ_g W_g^T dy_g = W_h W_h^T dy_h + CLT cross terms, the split belongs to the
stacked matrix: on the rows dy reaches, k·out for a route's k active members. Read that way:
- stacked per-head q gets the fused matrix's init n^-1/2 (it was n^-3/4), and Kimi K3's per-head q / k / v stacks get
  n^-1/2 (they were n^-1);
- MoE expert gate / up inits lose their granularity factor: g^-1/4 in the grid (as with #325), g^-1/2 on the DeepSeek
  and K3 replicas. This now agrees with Complete-μE's backbone-width rule (`docs/papers/complete_mue.md:35`).

Head-wise V4.1 under `DEEPSEEK_V41` used to spend over 60 min in its first `derive_propagation`, in `built_parts`'
`fixpoint._Cells._split` on the live `wq_b` share. It now derives in 368 s.
## 2026-11-19 — The finite-K readout term b_⊥: zero behind the final norm, the gain's κ; the in-span share is missing

`kappa._perp` adds b_⊥ = (K−1−D)v/(2K)·∂²_c‖z‖² (refereed kappaexact §2). On x → W_in → tanh → W → ε-free RMSNorm →
out at n = 32, σ² = 1, Adam (`tests/test_kappa_radial.py`):

- W, out: ∂²(‖z‖²/n) is ~1e-15, b_⊥ = 0; W's b matches the executed one. Gain: ∂²(‖z‖²/n) = 2η², b_⊥ > 90% of b;
  without it the executed b is missed by 140–560 se.
- Missing: the executed gain b reads (K−1)/K·σ²η²/n, not (K−1−D)/K. The D in-span directions carry the same random
  energy at finite n, which the limit drops (−28% at K = 64 with 32 step rows, −5% at K = 512; same at n = 8, 32, 128).
- out.weight's executed b exceeds the limit's 1.5–2.1× at n = 32 (not b_⊥: z fixed); it closes with width.
- A readout input moving off any sphere, not affine in c, now refuses κ (a norm-free MLP's hidden groups).
- The step constants' first-order gain for W_in (two tanh layers below the readout, SGD) is ~5% below the limit's:
  E[a]_W_in / E[a]_W_out = 0.0783 ± 0.0007 here, 0.0777 ± 0.0021 on master's estimator, against 0.0743. Master's
  wider se hid it (1.6 se); #291's variance reduction shows 6 se. W_h agrees (1.061 ± 0.009 against 1.046). Open:
  which step-constants reading (tanh statistics, independence) is off.
## 2026-11-19 — The depth factor is the finite-depth law Q(L)^-1/2 at a run-stated rho

Refereed (P134 / P134b / P134c on `pro-answers`, the makeup note `pro_answers/verify/makeup.md`) and an owner decision,
superseding the selector reading of the entry below.
- **ρ_T is the horizon write coherence, a property of the run.** It is the Gram ratio of the blocks' accumulated writes
  U_l (each depth unit's whole write, init writes included) at the tuning horizon, in the stream metric before the
  final norm: Q_T = Σ‖U_l‖²(1 + (L − 1)ρ_T), with Σ‖U_l‖² ∝ L (each unit's write norm depth-free). It is not a mean
  pair cosine and not a per-step coherence, and it is never reused along the duration axis. The maximal update puts
  the per-block change at Q_T^-½.
- **The engine ships that as a closed-form factor on top of the exponent solution** (`depth_law.depth_factors`, as
  `sde` sits on top for batch and duration).
  - Each coefficient's factor is L^e_ind (1 + (L − 1)ρ_T)^(e_coh − e_ind). The ends e_ind and e_coh are the
    derivations summing the blocks' changes independently and coherently. Affinity in the sum's exponent is checked at
    β = ¼, ½ and ¾, so the split between multiplier, init, lr, eps and decay is the derivation's. A coefficient absent
    at every end has no factor; one absent at some ends is refused. The re-derived ends' premises and issues are
    carried.
  - ρ_T is asserted on the target run and assumed equal on the base run (`run depth coherence`), drifting as
    ρ_0 (L/L_0)^-g with g ≥ 0 (asymptotic sum exponent max(½, 1 − g/2)). There is no default.
  - With no assertion the report is the ρ = 0 and ρ = 1 ratios (α ∈ [½, 1]), resting like the factor on the makeup
    premise below; the bracket [κ², ½ + κ²] is not reported (its union over unknown ρ is (0, 3/2)).
  - `depth-free stream makeup`: at the tuned factor and the tuning horizon the stream's branch : embedding makeup is
    the same at every depth. Under normed reads the factor is then Q_T^-½ exactly (an identity of the gauge). It is an
    unproved premise with a known counterexample class: no Gram statistic implies it, and it fails in solvable
    models, pre-norm stacks with a normed read in every block under Adam included (P142: at one Gram the task sets the
    factor, L^-½ or L^0). Without it the factor is undetermined.
  - The exact relation is c* = s*‖E_T‖ / (d̃ Q_T^½), d̃ the raw per-unit-factor write RMS, so the run premise also
    holds each unit's write norm per unit factor, over the trained embedding norm, depth-free (#351: ‖E_T‖ 185.8 /
    191.8 / 192.1 / 183.4).
  - The premise without ρ_T, `trained depth coherence` (ρ_T bounded below, α + γ = 1), is the L ≫ L* limit.
- **Zero-query Block AttnRes and pre-norm get the same factor at every ρ_T** (identical ends,
  `test_depth_law`): the read's re-weighting is its own change rule's, at the queries' actual logit change.
- **The referee's "refuse a saturated normaliser input" was tried and not shipped.**
  - A requirement against the input's init scale de-maximalises ordinary μP readout → norm networks: emb lr n^-½
    instead of 1.
  - The AttnRes overshoot it targeted is gone at its source: the read now counts its change and its forward at one
    scale.
- **Per-step ρ is a different quantity.** PR #349 measures it at 0.28–0.43 on pre-norm Adam, but only after
  transporting to the logits; in the stream metric per-step ρ ≈ ρ_T (PR #351). It belongs only to a per-step movement
  / base-lr bound, valid while the embedding dominates the stream. That bound is not built (open).
- **Executed, pre-registered (PR #351, `cl-stream-share-depth`).** The E0 gauge swap is exact (1.6e-13). The per-step
  closed form is rejected (AttnRes at 100 steps, 4.9 SE off). On pre-norm the measured ρ_T falls from 0.072 (L = 4) to
  0.043 (L = 32), fit ρ_0 = 0.068, g = 0.22: the law gives −0.66 (−0.73 at g = 0) against −0.69 ± 0.18 measured there
  and −0.66 ± 0.12 in the earlier scan. ρ_T depends on the horizon (AttnRes: ≈ 0.3 at 100 steps, ≈ 0.1 at 400). E1 on
  pre-norm was underpowered, so the makeup premise stays unchecked.
- **This study's ρ** is a mean pair cosine of cumulative block-output changes, not the Gram ratio: 0.045 / 0.08 / 0.12
  at n = 32 / 64 / 128, with D = −0.032 ± 0.006.
- **User-side check, not in the engine:** Π = λ°·s (the held-out-optimal rescale of the branch outputs times their
  share) flat in L supports the makeup premise; measuring it is a λ scan, a tuning helper the engine does not ship.
- **One degree of freedom.** Under normed reads the (init, lr) base constants of the stream's start and of its writes
  are one: L^-α on the writes is L^+α on the start. The lint's stream gauge says so.
- **Open:**
  - A fixed per-block channel (scalar gate × init branch) is incoherent by structure. The `hyper_residual` /
    `residual` fix belongs to the mHC-gated lead. Until then, a learned scalar branch gate makes the factor soft.
  - Those files' grown-response check reads only the coherent end, so a user-asserted fractional coherence leaves it
    unchecked (stated).
  - The loss-scan width contrast is not run.

## 2026-11-19 — The depth exponent is selected by the blocks' common share: a stated family, a finite-depth crossover

AttnRes (−0.74, −0.67), pre-norm (−0.66 to −0.83 val) and mHC (drift-free ≈ L^-0.4) all want branch factors
shallower than the engine's L^-1. Derived (`assumptions.DEPTH_COHERENCE`):
- Each block's per-step change keeps a common share: ρ, the norm-weighted mean pairwise cosine. L of them sum as
  c (ρ L² + (1 − ρ) L)^1/2, so the per-block change is c ∝ (ρ L² + (1 − ρ) L)^-1/2.
- **The selector is ρ's depth exponent β.** With ρ ∝ L^-β the branch outputs' init and lr are L^-(1 − β/2), a family
  over [½, 1]. β = 0 (a Θ(1) common share, the depth-continuum reading) is α = 1.
- Depth-μP's α = ½ is not the β = 1 end. It also assumes correlated Θ(1/L) per-block updates (β = 0) and splits the
  branch's init and inner lr differently (`docs/papers/tp6.md` [main:98]). The pre-registration's wording said
  otherwise.
- **At a fixed ρ the sum crosses over at L* = (1 − ρ) / ρ.** Below it the local exponent nears ½. A departure with ρ
  flat in L is a base-constant effect, not an exponent.

**Engine.**
- `Assumptions.depth_coherence` (default aligned, β = 0) is read by every update-built depth channel and by the
  gradients the transposed grown maps carry back. That second part (`_repeated_reads`) is what made AttnRes converge
  at β > 0.
- The grown-response check sums with the stated coherence. The forced-response claim is used only when aligned.
- Default coefficients are unchanged. The golden gains a `depth_half` set on deep and attnres.

**Executed, pre-registered** (harness `research/depth_coherence` at tag `pr350-harnesses`, 66 runs, 3 seeds):
- ρ ≈ 0.05–0.17 on all three models, so L* ≈ 6–18, inside every study's L = 4…32.
- β̂ at the end of training:
  - pre-norm +0.24 ± 0.02 (fails; α_∞ ≈ 0.88; a single step is flat);
  - AttnRes +0.05 ± 0.05 (holds);
  - mHC −0.40 ± 0.14 (the share grows).
- Post hoc, the crossover from measured ρ predicts −0.68 (pre-norm) and −0.79 (AttnRes) over L = 4…32, against the
  measured −0.66 to −0.83 and −0.67 to −0.74. It predicts −0.99 for mHC, whose departure is not this mechanism (write
  gate, mixing).
- Pre-norm's optimum shift 32 → 64 agrees with the crossover's +0.23, but at an SE of 0.97 it has no power.

Open:
- ρ is an O(1) constant the theory leaves undetermined.
- Whether pre-norm's weak fall (β ≈ 0.24) persists past L = 64.
- mHC's departure.

## 2026-11-19 — A depth stack is a residual stream read over n: Block AttnRes takes its pre-norm twin's depth rule

An AttnRes branch-output scan (harness `research/branch_depth_exponent` at tag `pr350-harnesses`) measured the
branch-output (wo, w2) factor at L^-0.74 ± 0.06 against the engine's L^0 (13 SE). Cause, derived:
- A zero-query read is exactly its sources' sum over n (`depthmix_uniform_weights`). So the stack's state (start plus
  entries) is a residual stream with factor 1, and one-layer AttnRes is its pre-norm twin up to the reads' 1/n, which
  the norms remove.
- The old rule counted the stack's change at 1/n per entry but bounded it by the entries' scale. The start (the
  embedding) faded as 1/L in training, and nothing checked that.

The stack is now read as its state (`depth_stack`, `depth_push`: the residual's depth bound, coherent change sum and
grown-response check; `depth_read`: the state over n). Further changes:
- The entries' init sum is a CLT sum within the start (coherent where depth-tied). A read's re-weighting of them is its
  own change rule's, at the queries' actual logit change.
- A random query's read is the state over n by the operator-norm bound over near-orthogonal entries, n ≲ width
  (`random depth query`, stated).
- AttnRes derives its twin's init and lr exactly (`test_attnres_residual_reading`).
- Its reads are L^-1 at a fixed embedding, so each norm reading one is reported degenerate along depth.
- `depthmix_mean` and `depthmix_convex_bound` are read by no rule and were removed.
- `depth_read`'s AbsInt soundness is re-proved at depth value 0 only; the general case is the open `depth_read_state`.
- #287's earliest-entry gradient (2026-11-15 'A depth stack's gradients'): a norm after each read cancels the read's
  1/l at block l, so every later read sends an entry the same per-copy gradient and the earliest entries' sum is
  within the representative's. AttnRes's entries get L^0 at init, #287's measured value, with the correction idle.
  It stays for a read whose scale the loss sees (no norm after it, `solve.profiled_reads`, `depth stack early
  reads`), whose early blocks' forward is stated, not derived. `depth entries below the first` is gone: the state
  reading reads max(x / n, e n^-½) exactly where the push's requirement holds.
- This explains 2026-11-06 'A wrong rule of a primitive's own' (the first entry's gradient) and the AttnRes
  conformance case's whitelisted depth transients: both are gone.

Executed check, pre-registered (harness `research/attnres_depth_rule` at tag `pr350-harnesses`, fresh seeds, 3 each):
- AttnRes measures −0.67 ± 0.15 against the engine's −1 (2.2 SE), pre-norm −0.83 ± 0.18 (pass); the planted control
  recovers the pre-norm arm's exponent.
- The two models share one exponent (+0.16 ± 0.24). Each matches α = 1 − s, the family member its blocks' measured
  change coherence s selects (|Σ Δw_b| / Σ |Δw_b| ∝ L^-0.20 and L^-0.32).
- The L = 4 optimum carried by the new rule is the L = 32 grid argmin; the old rule lost 0.11 nats there.

Open:
- The engine's α = 1 is the coherent, stable end of [½, 1]. At L ≤ 32 the changes add less than coherently, and
  deriving that coherence is open.
- The AttnRes conformance case cannot see the push's summed change, because the embedding's O(1) change hides it
  (`UNSEEN_MUTATIONS`). No executed check covers it yet (todo O7b).
- The derived gauge puts the branch's L^-1 into the branch init, so each read is L^-1 and its norm degenerates; the
  stream gauge could move that factor onto the start. Why the derived gauge is the degenerating one is open.
## 2026-11-20 — Adam eps read gates zero at init as random (blind test P155)

HDiT's init-scale readings treated zero-init gates as random. Every block's zero AdaRMSNorm linear reads the
conditioning, and its depth sum was read as CLT (`solve._repeated_reads`). The zero readout was read as a Stein
readout, which zeroes fac's mean over width (`provenance.read_out`). A zero matrix is its updates, built from what it
reads. So eps was `max(D_o, D_m)^-1/2 n^-1` for the mapping network (correct: n^-1) and n^-1/2 for fac (correct: 1,
which rests on the stated broadcast mean).

Fixed: a read into a per-block zero gate through no random parameter is coherent at init too
(`BUILT_READ_COHERENCE`), and a zero or constant matrix is no readout. Still open: a random matrix before the gate
keeps the CLT reading, which is not derived; the referee's control fell as D^-0.38 while its later ratios fit a ~0.24
coherent share.
## 2026-11-21 — A bias before training-mode BatchNorm got coefficients (blind test P157, cnn)

BatchNorm centres each channel over batch and positions, which removes a conv bias before it exactly. The gradient is
rounding residue, yet the engine sized eps n^-1, lr and decay for `conv1.bias` and `conv2.bias`. Fixed: a centred norm
whose statistic spans no feature dim is invariant to a shift the same at every position, so the bias is a
loss-invariant parameter.

The review found two maps that wrongly passed such a shift upstream: a zero-padded conv (border taps) and a reshape
laying features out over positions. Both now stop it. Reshapes merging positions stop it too; that is conservative,
and those biases keep their coefficients.
## 2026-11-21 — HORTH holds at Gaussian init for the pre-norm ReLU MLP

HORTH (E[1_E ⟨x_l, b_l⟩/n] = 0) follows from the joint init law alone: negating block l's last init matrix fixes the
stream entering block l and the operator-norm event and negates the branch, so any law invariant under that flip
gives it; the jointly iid Gaussian law independent of the input is one (`horth_of_gauss`). It needs no symmetry of the
history. So `prenorm_adam_trained_alpha_half_gauss` assumes only `PNBase0`, that joint law and measurability, and
concludes the α = ½ exponents and HDEPTH for any Adam history (upper bounds, exponents only). Per-matrix laws do not
suffice: an embedding equal to a block's last matrix breaks HORTH (referee Monte Carlo, t ≈ 600).

## 2026-11-20 — HDEPTH holds for any Adam history at Gaussian init for the pre-norm ReLU MLP

The init-only Hölder bound (entry below) is proved at jointly iid Gaussian block init (`pnInitHolder_of_blockLaw`:
shifted-Gaussian moments per fresh matrix and a ball-average chaining, ε > 0, k² L, m/n, n (kf sd)² = O(1)). So the
gain-free pre-norm ReLU MLP at α = ½ has the engine's exponents as upper bounds (in the Lean model's channel
decomposition) for ANY Adam history, gradient-based included, with HORTH (init-only) the one remaining hypothesis
(`prenorm_adam_trained_alpha_half_gauss`); a witness whose
history depends on the draw and breaks the sign symmetry satisfies it. The constant is about e^(5.6·10⁵) at the witness
and grows like e^(O(1/ε)): exponents only.

## 2026-11-20 — HDEPTH reduces to an init-only Hölder bound; HS1 is false for ReLU

P137 (refereed, `verify/P137.md`): the gain-free pre-norm ReLU MLP at α = ½ satisfies HDEPTH in additive form (κ = 0)
for every history whose steps have the α = ½ gains, through a random-flow (sewing) estimate whose constant K depends
on the init blocks only. Lean (`hdepth_of_flow`) now proves this given the init maps' dyadic Hölder bound (7) with
E(1 + K)^12 = O(1); that moment bound at Gaussian init is open. HS1 (a Malliavin bound uniform in depth) is false for
ReLU at every width: ReLU gates make the trained hidden change jump in an init entry (P137 §2, checked at n = 8).
The Skorokhod / Theorem D route is closed for ReLU.

## 2026-11-18 — SGD's normaliser-tail threshold refuses gradients read only once

`norm._tail_guard` (#277) refuses the gradient through a normaliser of vanishing order ≤ 8 whenever any group's step
is linear in the gradient, because SGD's κ coefficient b reads that gradient twice (E ||x||^-4, estimate variance
E ||x||^-8). The step-0 gradient's own RMS needs only order > 4, and gradients feeding only Adam groups never read it
twice: GQA's block-0 W_k / W_v through q_norm@1 (head_dim 8) are refused although well defined
(`test_expand_repeating_a_fixed_kv_dim_sums_the_gradient_over_the_growing_heads`). Sound but too broad; open.

## 2026-11-18 — A product of two copied streams misses the executed Adam step

`tests/test_first_step_mhc.py` `_gated_mix`: copies mixed by a Sinkhorn, times copies of a second embedding, read out.
Under Adam the predicted gains miss the executed step at 48 seeds (predicted / measured): E_gate 1.23, embed 1.22,
head 0.85 (standard errors about 1.5%); SGD is within budget, and so are the mix's own weights (zero). Not diagnosed;
possibly the sign step reading copies along the head's fan-in as independent (2026-11-16, cause 4).

## 2026-11-16 — The routed product's ρ is derived in three regimes (P = 1); the fitted 1/16 is retracted

P106, P107 and P117 (round 2; referees `cl-referee-p78`, `cl-referee-routed-r2`) derive ρ at one position (P = 1):
- **Trained stream, fixed width, k → ∞:** ρ → ρ∞ > 0 (P117 Thm 6B), so the count grows as k. P78 §7's example
  (D = P = F = 1, V = 2) has r* = 𝒜/ℬ = 0.021477 by quadrature of (56).
- **Frozen stream, k → ∞:** count → 1 + C, C ∈ [−1, DT − 1] (P107).
- **Wide, fixed k:** under μP rates with F/D fixed, ρ → K/(K+J)·T_V > 0 (P117 4A/4B). Equal steps give c(F)/D,
  c(F) = F c₁ + O(1) (P106), with c₁ of either sign (< 0 at A = V = P = 2, numerically). c(F)/D holds only for equal
  steps at fixed F. At F = D with a frozen stream equal steps match μP (P117 Thm 2). μP at fixed F is not derived (4A
  needs F → ∞): at F = 8, D = 128 two runs give 0.0106 and 0.0139 (± 0.0016) against 4A's γ = 1/16 limit 0.0149;
  equal steps give 0.002.

The fitted c ≈ 1/16 was a D = 2, finite-η slope. No coefficient moves. Regression: `tests/test_routed_product_rho.py`.

The quadrature's r* = 0.021477 stands; reproducer `experiments/routed_rstar.py`:
- **Monte Carlo agrees.** 8·10⁸ samples give 0.021442 ± 0.000077. The referee's 0.0221 ± 0.0002 came from three seeds
  of 4000 x-draws, but each such seed has sd 0.00069 (heavy x tail).
- **ρ₀(k) reaches r* at k^-½, but only from k ≈ 512.** Sampling only the j terms, ρ₀ − r* = 0.00385 / 0.00201 /
  0.00103 / 0.00052 at k = 512 … 32768. So a c₀ + c₁k^-½ fit of ρ₀ over k = 32…2048 is biased high: over 120 replays
  it gives 0.0225 ± 0.0009. The PR review's 0.0238 ± 0.0007 was such a fit, with seeds shared across k and the
  delta-method errors understated.
- **P78 (60)'s bound is vacuous at reachable k.** δ_d ≥ ℬ up to k ≈ 6000, and the bound falls below r* only past
  k ≈ 1.6·10⁵. The test checks r* > 0 and a count growing faster than √k.
## 2026-11-16 — Copies' gradients and updates are read as independent, and softmax without keys: five live under-statements

The under-statement fuzzer (O1) on 300 op-level graphs under Adam along width confirmed 149 quantities (13 minimal
reproducers re-confirmed, all still firing with growing bases raised to 8). Root causes, none fixed on `cl-114a-p39`:
1. a weight applied along a copy axis: copies counted as independent positions (`Linear.gradient_positions`,
   `Graph._parameter_uses`), so its parameter gradient (-2 vs -0.89) and Adam step (lr n^-1/2, change +0.51) are short;
2. `expand`'s backward sums copies whose cotangents are equal at init (a later mean or a shared weight) as CLT
   (`BROADCAST_BACKWARD_SUM`, `provenance.copy_common`): -1.5 vs -1.03;
3. a zero-init bias broadcast along a growing axis, then a mean over it: its gradient is read CLT (-0.5 vs 0;
   `broadcast_parameter_means` marks the mean training-only);
4. copies along a weight's fan-in with growing positions: the sign step's P_eff dilution assumes independent fan-in
   pairs (`update_gains`, `SIGN_UPDATE_COHERENCE`): change 0 vs +0.25;
5. `softmax` on a tensor without a key axis: the rules read implicit keys, the executor normalises feature dim 2
   (gradient -1 vs -0.49 through an l2 norm).
Mechanisms are derived: each confirmed tensor is where exactly one positional pattern places a bug
(`controls.weight_along_copies` (1), `copies_read_alike` (2), `weight_over_copies` (4)); ops seed 2, first labelled
(1), is (4). One group (a gradient through saturated `feature_softmax` logits) was a finite-size crossover, agreeing
at ratios 16-128; float32 rounding of an exact zero (a centred norm's mean, ops seed 58) is now unobservable
(`gate.rounded`, a float64 re-measurement). The 300-seed counts are at the first bands (0.09 / 0.14, an unstable
split). On the hash split (`gate.split`) the bands re-select as 0.24 / 0.19 (set by `depth_push` / `depth_stack`
along depth) and ops seeds 0:60 confirm the same set but seed 58. Held-out at 32x: 0 of 20 runs fire either side
(Clopper-Pearson upper 0.17); the pipeline 0 of 20 (no candidates). Dividing alpha by the candidates bounds seed noise
per hunt, not finite-size bias: a graph is falsely confirmed at about the pipeline's per-run rate, so a 300-graph
hunt expects up to 300 x 0.17 = 50 false confirmations at that bound (15 at a rate of alpha).
`tests/test_fuzz_understate.py`, `tests/test_fuzz_controls.py`.

## 2026-11-16 — ε's init reading is the shipped network's; Shampoo's spike and Muon's momentum coherence are not ε

A standalone init-scale derivation reads hourglass's W_b (Adam) and merge (HyperP) below their shipped ε, but it picks
other inits (merge's σ outer^-3/4, split's inner^-1): another network. At the shipped scales the init reading is ε
exactly (`test_eps_damped_onset.py`); KDA's f_up likewise (f_down re-initialised). Closed: ε reads the shipped run.
Two sections beyond the 74 moved ε: `transformer / hyperp` (the Sphere wrapper's W_q / W_k ε sat silently at Θ(1),
above their n^-1/2 init gradient; now n^-1/2) and `hourglass / hyperp`. `EPS_BELOW_TRAINED_GRADIENT` is stated on
every ε sized below the trained gradient: its share falls as n^(e_min − e_trained) in training, so a base ε tuned
there does not transfer (a stated departure from recipe 5).

Shampoo's executed ε/Q slopes of −0.72..−0.90 (W_down, W_v, W_o) were the metric: L's largest eigenvalue is a step-1
spike n^0.4..0.9 above tr(L)/rank(L), the flat-spectrum eigenvalue the rule reads (`FLAT_GRADIENT_SPECTRUM`, so a
measured departure from it). Against tr(L)/rank(L) the transformers' matrices read −0.13..+0.27 (3 seeds); their
embed / unembed / layer-0 projections lie past a rank crossing within the widths and are not predicted
(`eps_onset_check.py`). Open: KDA's matrices read −0.47..+0.82 (W_in +0.69, f_up +0.82, W_beta −0.47).

Muon's ε/Q on mlp2 drifts by step 10 (12 seeds): W_h1 +0.23 ± 0.05 (sem), W_out +0.21 ± 0.09, step 1 flat; the same at
lr 1e-4, so not training. Narrow nets' fresh-batch gradients are more coherent across steps, and ‖M_k‖_F lies between
the incoherent and aligned sums, a width-free factor ≈ 3.1 at k = 10 (β = 0.95); W_h1's per-octave slope flattens
(0.33, 0.30, 0.13). A bounded finite-width crossover, not an exponent: recorded.

## 2026-11-16 — mHC's first-step copy deficit was Adam's eps damping

hyper_residual's recorded W_res change deficit along width (Adam -0.31, -0.30 at held-out seeds) was the training-sized
eps damping the first step: with eps re-sized at the training gradient the case reproduces it (-0.31 / -0.30), with
eps at the run's smallest reading (`solve.size_eps`) Adam's error is -0.11 / -0.10 and Muon's -0.06 either way, inside
the allowance. The deviation and its 0.4 cap are removed.

## 2026-11-16 — A gradient order resting on the training-built alignment is read beyond the rules

The entry below dropped "attainment step undetermined" where only a parameter's gradient rests on the alignment,
on the claim that no rule reads that order. A break-it review refuted it: `compounding.exponents` reads it into v's
flush onset (W_q / W_k under Adam: executed stored gradients at n^-1.5 to n^-1.65 for steps 1-4 against the n^-1 the
flush reads), and the range rows and validation checks read the derivation's gradient orders. Every reader now states
it (`onset.gradient_rests`); the golden's stated lists are back to 125, while a rule carries it only where it reads
such an order (its update, op change, or a coupled L2 decay). The range table also missed W_r's step-2 peak behind a
zero-init readout (n^1/2): its gradient rows now cover the run's largest and smallest readings.

## 2026-11-16 — SGD's lr sized at the onset recurrence's peak: the "at init" gaps are onsets, measured short

SGD's lr is now sized at its run's peak P (`onset.peak_gradients`: raised from the training gradient to every step's
gradient that over-steps in either bracket of the recurrence), not at the init-scale reading at the steady grown parts
(a state at no one time). The derivation golden's 86 "at init" `NotMaximal` gaps become onset records; the 5 "in
training" ones (`readout_stack_final_norm`) stay, mid.up's among them: behind the final norm the unaligned bracket's
step-2 gradient is above the aligned one (the bracket order inverts where a normaliser's gradient falls as its input
grows, P59 Q1), so the stable peak keeps it; no rule changes. "attainment step undetermined" goes from 125 lists to 33
(SGD's, and the readout stacks'): a scale-invariant step's update is mu at every step, its gradient alone read by no
rule. Executed (`experiments/sgd_onset_check.py`, transformer, plain SGD, widths 1-8x, 3 seeds, 4 steps): no
parameter over-steps; W_q / W_k's step 1 is at its exact onset (-1.51 to -1.65 against -1.5; the steady -1.0 rejected)
and steps 2-4 stay at the unaligned bracket (-1.53 to -1.69) at lr 0.05: the alignment is not built within 4 steps
there, so the attainment step stays undetermined. Under Adam (lr 0.003) W_q / W_k move at mu from step 1 (-1.001 to
-1.046 against -1.0, steps 1-4), as dropping the statement on their gradient-only rests claims. Pre-existing, outside
the change: ln_f's step is n^-1/2 below its
derived order at every step (-0.50 to -0.53 against 0; the null parameters sit at -0.0 to -0.3).

## 2026-11-16 — Channel-law review: a stream start passed its input's law, and few nodes missed many fan-ins

A break-it review found two errors in the gate channel law. A stream start is its input only at its first layer, but
the base `channel_law` default passed every value-preserving input's law: a gate reading layer 1 of a stream with a
rank-2 write was 3% (10 bands) off with nothing stated. Only rules whose output is their input at every instance
(reshape, stop_gradient, identity acts, a zero-init bias) now pass it. The per-factor Gauss rule capped at 1024 atoms
kept 2-4 nodes per factor at 5-6 fan-ins, 3-27% off Monte Carlo; 32 nodes on the convolved density of log S meet it
within sampling. Also stated now: `independent scan inputs` (q, k, v and gates independent per position, keys
isotropic) unless the graph decides it (`mixer(True)` keys from in = 2: +2.9%, 2 bands). The growth guard is the
coupled step's spectral radius, and the gate's act input moments come from the prediction pass (`ctx.moments`).

## 2026-11-15 — A norm on a gate's chain passes its channel law as a sphere projection

Over a growing statistic whose maps since a dense source of dim n0 widen, ||M x||^2 / n -> std^2 ||x||^2 (LLN), so
a normed chain's channels read the source's direction: z_c = s_c sqrt(n0) u_1, u uniform on the sphere, s_c^2 the
same chi^2 product (`Norm.channel_law`, `channel_law.sphere_moment`). The width-limit pieces (the statistic's
fluctuation, O(n0 / n); LayerNorm centring and eps, O(1 / n); two gates sharing a widening map) are stated
(`norm statistic limit`). This derives `mixer(True)`, `mixer(False)` and `DeltaRule.conformance_graph`. Executed
(64 runs, ratio 8): a KDA chain behind a norm at pre-activation RMS 4, derived +0.02% / -0.02%, pooled +1.6% / +2.0%
(erasing / not); a per-head decay behind a norm, derived +0.1% / +0.03%, pooled -0.07% / -0.26% (the sphere's light
tails offset the chi^2_n0 spread). `mixer(True)` at its own init has pre-activation RMS ~1: derived and pooled agree
to 0.05% and both sit within the 1.8% band of the measured (-0.9%), so it does not separate them. Not derived: a
one-hot embedding (per channel the gate takes V table values, an empirical law of V draws with a nonzero mean, and
tokens repeat across positions) and a bias table, so the traced LMs stay `pooled gate energy`.

## 2026-11-15 — Fixed-rank keys' erasure horizon is r/h; it explains neither delta-rule shortfall

P54 Thm 10 holds on the shipped scan: centred i.i.d. keys of rank r hold E||R_T||^2 → r/h at every dk (rank 4, θ = 1,
T = 64, 3 seeds of 500: 3.86–4.10, se 0.10, at dk = 16, 64, 256 against 4.00, slope along dk −0.01; full-rank keys
0.46). `test_i_*`: Haar keys exact by (26), Gaussian maps of a fixed-size input inside (25), full-rank control rejected. It does not explain the shortfalls:
- the fixed-memory control (−0.33 to −0.42 per tensor at seq ~ n, W_out −1.10, reproduced) does not erase;
- KDA's dk is fixed (8), so its erasure horizon is Θ(1) under either reading;
- the erasing growing-memory graph's keys (in = 256 → d → norm → dk) have rank min(in, dk) = dk at the measured
  sizes; at T = dk their horizon's slope is 0.93 vs 0.99 for isotropic keys (anisotropy near dk = in), against the
  value change's 0.61 miss (W_v over control). Only with in = 16 does the cap bind (0.26).
The engine reads dk, which over-estimates the horizon only where it refuses (an erasing growing memory), so no
coefficient is wrong; stated in `effective memory`. Both misses remain open.

## 2026-11-15 — ε sized at its run's smallest gradient: KDA's decay path agrees with the TP limit

Every step with an ε (normalised sphere steps included) has it sized at the smallest gradient of its run: both
gradient scales, where ε is per entry its row slices' at both scales and at each step of the split graph's recurrence,
and each step of the undamped onset recurrence, aligned and not (`solve.size_eps`). The init scale is a state at no
one time (KDA's f_up: n^-3/2 read at the trained derivation's scales, as at step 1 and the unaligned fixed point; a
standalone init-scale derivation reads n^-5/4 at other inits, the hourglass alike: closed 2026-11-16); an extra reading only lowers ε. With every ε at or below each reading, the damped recurrence is the
undamped one, so no step is damped. ε is a function of the gradient's entry scale for every damped transform, so Adam,
Muon, Shampoo, SOAP and Adafactor move together. KDA's f_down / f_up ε fall n^-1/2 below the trained gradient and
every limit row agrees over three steps; ε re-sized at the trained gradient brings the decay path's rows back, each
short by that gap (`tests/test_delta_mixers_gate.py`). The tied qk-norm gains' first step is full, as the limit has it
(`test_tp_limit.py`; the untied gains are not compared there). `eps-damped onset` stays where ε may still damp: a
reading refused, unsettled or exactly zero; a falling step (degree < 0, Shampoo2), which keeps ε at its sizing
gradient where it caps it (`FALLING_STEP`); a weight reading a feature concat whose parts' scales differ (its column
blocks are not read, `tests/test_eps_sizes_breakit.py`); or a step lowered by one still damped. Where ε sits below the
trained gradient, premises reading ε against it (roundoff, cancellation) and the batch law's ε factor are stated.
MSSP's router ε (faithfulness at the trained gradient) and Complete(d)P's width-free QK-norm ε (their init gradient
sums over heads as a CLT sum, n^-1/2 below) are recorded disagreements. `parameterize` sizes the ε of a derivation made
without an optimizer for its own. The damping-regime predictions P2.1 / P2.4 are not re-measured at registered sizes
under this sizing. With ε at their r^-1/2 init gradient the tied qk-norm gains' steps are undamped, and the TP limit
needs orders kept 3/2 below each lead to decide step 4 (`LimitModel(window=...)`).

## 2026-11-15 — A gate's channel law moves the delta rule's init energy, also for a per-head decay

A gate made by weights fixed across positions has persistent, unequal channel laws. Through a chain of Gaussian maps
from an isotropic dense input a channel's variance over positions is the pooled one times prod_j chi^2_n_j / n_j over
the maps' fan-ins (exact at every width), concentrating only where every fan-in grows. `DeltaRule.predict` now averages
the per-channel energies over that law (Gauss-Laguerre per factor; `channel_law`, `gate_laws`). Executed scan, T = 16,
pre-activation RMS 4, 64 runs (`tests/test_delta_rule_gate_laws.py`), mean square derived / pooled vs measured: KDA's
rank-4 bottleneck +0.2% / +3.3% (erasing), +0.2% / +4.0% (not); a per-head decay of fan-in 8 +0.2% / +1.3%, +0.2% /
+1.5%; a per-channel decay of fan-in 128 0.0% / +0.1%. The pooled reading was high (the channels' scale mixture lowers
E[alpha^2] by more than Jensen raises the geometric sum), and the old "exact for a scalar decay" was false for a per-head
decay of fixed fan-in. Stated now: `pooled gate energy` where no law is derived (a norm, a bias or an embedding on the
chain: every repo KDA / GDN graph, so their constants are unchanged), and with erasure also for an undrived write
strength; `isotropic gate source` where one is; `erasure channel coupling` (the head's cross-channel term read at the
law's mean) for an erasing per-channel decay.
## 2026-11-17 — A pool's logit maps carry its bias's init-noise deviation: not a finite-size bend

- `pool/compression` W_z2's init gradient grew past the engine's 0 (fuzz excess 0.31). Measured out to ratio 128
  (r = 256, T = 1024): ms ∝ r at width 32 and 128, so it is not a transient. Feeding the values an independent
  draw of the input makes it flat: the block sum ∑_j h_j p_j (v_j − v̄) g is coherent through Cov(h, v).
- That coherent part is the engine's reading (`rules.param_activation`). At init its mean over the B·T/r blocks is
  noise, P_eff^-½ above it: the case's documented bias deviation, which it gave only the pool's own parameter. The
  logits' maps are asymptotically +½ too, approached from below (an incoherent within-block term competes up to
  n ≈ rank(h), 16 feats here). Master's case folded it into a hand-set offset of 1 (W_z +1.29): it exists there.
- The case now derives the deviation for every parameter reaching the loss only through a pool's logits, measured
  over a span of 16 (the default span sees the maps at +0.24). Gate excess 0.15 / 0.13 (adam / muon), so
  `calibrate` selects 0.16 (0.32 with the pool's 0.31; 0.23 is stored). At 0.16 the held-out rate fails its
  ceiling (2 of 23 runs, upper 0.28) and a planted finite-size bias stays unresolved, so the band stays 0.23 and
  `test_the_band_is_the_one_calibration_selects` stays red as on the base: one run sets the 25th of 26 excesses.
- Break-it: W_z ms × B·T is constant over B·T 256–4096 (noise); local slopes +0.45 to +0.50 to r = 128; under a
  mean-building loss after 20 Adam steps every weight is flat (the engine's 0). The path selection is not the whole
  set: a bias after the pool reads +0.51, and with random logits W_in / W_v / W_out grow (todo).

## 2026-11-16 — A mean over positions reads the data's parity

- Positions sharing a nonzero mean are coherent (E[y_t y_s] ≥ E[y]²). A weight is one draw every position shares, so
  only data flips can zero that mean; distinct positions are orthogonal only if no upstream op mixes them.
- Executed (engine was −½): position mean of relu(x) 0; attend / pool over relu(W x) +0.01 / +0.11; delta rule over
  relu(W_k y), relu(W_v x) −0.15. Attend of an attend of tanh(x) is T^-½ (−0.47), not the CLT T^-1. Now read so.
- Undeclared inputs (ids, position indices, fixed maps) stay with the stated readings: position_reduce coherent (tanh
  of position indices: 0 against −½, an over-statement; master read −½), attend / pool `value_independence`, delta
  rule `UNCORRELATED_SCORES`. A feature sum of a constant of no source read CLT; now coherent.
- Over-statements left: zero means through a sum of mixed parity (x + tanh(z), relu(x) − relu(−x)); ops declaring no
  position map (rope, shortconv's fixed window, grouped, dropout) read as mixing; a user β < 1 on zero-mean values;
  independent draws (tanh(W x) tanh(V x)); an odd factor times a mix of the same data, tanh(x) attend(tanh(x)) (even:
  attended at −½, executed −0.94).
- Spatial pools and scans sum fixed counts; short convolutions sum independent random taps (CLT whatever the input's
  mean).
- Feature sums need no mixing condition: lineage tracks feature coordinates (`repeated_along`).
- Attention at unscaled scores (sd √8) is pre-asymptotic over 64..1024 positions (tanh −0.17; −0.47 spread).
- The coherent position_reduce branch has no Lean soundness obligation (no engine credit). Golden unchanged: its models
  average over positions only from token ids.
- A count reads coherence as a dim (`Primitive.count_dims`): position_reduce's summed `#summed` enters the coherent
  size, an average's `#averaged` its coherent read; one `init_coherent` entry per op holds both (a delta rule's keys
  and memory stay independent verdicts).
- Break-it: a random bias shares one draw across positions, so tanh(x + b) / W x + b under attend, pool or the delta
  rule keep its mean (executed ~0, read −½). The data parity holds parameters fixed (`Sweep.data`): a bias draw
  shifts there. Traced attention with a random value bias (nn.Linear's default) is then a coherent average: its
  first-step constants refuse.
## 2026-11-17 — Kimi K3's frozen rows hid three issue kinds; a case split's memory was its memo

The K3 prereg rows, last regenerated 2026-10-16 and checked only by a slow-tier run that was OOM-killed, froze
`issues: []` (Adam) and the routers' degenerate reads (Muon). The reduced replica, bisected over master's engine
commits: ed320f8b (Task 110) holds the routers' crossed inits (the coupled rules' evaluation does not settle: the
stream's gradients grow every sweep) and, under Muon, refuses each route's flat upstream update (`route._unsplit`);
#190 refutes the experts' w_in / w_gate sign-update gain (`solve._grown_operator_issues`). #251 changes none of them.
The memory: one desiderata case split (4659 LPs of ~5400 rows on a coupled ray of `kimi_k3_residual/adam`) kept every
node's memo key and certificate with private copies of rows, names and pins (~1 MB, plus 2 MB per certificate copy),
and every completed leaf's certificate, which its caller then discards. Shared, read-only row data bounds it: peak
over 12 GB (killed at 11.7 GB after 30 min) -> 4.5 GB in 60 min, no rule changed.

## 2026-11-16 — A fused qkv bias's key slice has no gradient: dense gradient support is refuted there

`validate.dense_gradient_support` (todo O11) refutes `DENSE_GRADIENT_SUPPORT` on GPT-2's `c_attn.bias` and timm ViT's
`qkv.bias`: coordinates 8–15 of 24 (the key slice) are exactly zero at every seed, above the float rounding witness.
A key bias adds q·b_k to every score of a row, which softmax removes, so its gradient is structurally zero for every
input. The engine states dense support for the whole fused bias; its batch-law, range and onset reads count those
coordinates as receiving signal. Not yet resolved in theory: per-slice gradient support of a fused parameter.
## 2026-11-16 — Any sum into no growing dim dilutes its reads, not only a contract

The same score summed as `(q * k).sum(-1)` read k undiluted (derived 1 vs executed 0.49): dilution lived in
`Contract.lineage`. `provenance.summed_reads` now marks it for every op from its summed links (`rules.summed_links`)
and output dims, before the op's lineage rule: a feature reduction and a mix as a contract (each entry in O(1) terms
of a linear or bilinear sum, mean or sum alike); a linear map's input is read only through its norm, its weight's use
is a new source. Reads through a fixed-size input's norm are not diluted (one entry moves every term). The premise
missed a common factor: `z · (z sum(z))` = sum(z)|z|² is odd under z's source only through the diluted sum(z), so it
read CLT (n vs the true n^3/2, `test_claims_attention`). `product_coherence` now reads the oddness with the diluted
factors held fixed: even in a source an operand reads only diluted, mixed in one it also reads otherwise. Derivation
golden unchanged.

## 2026-11-15 — A hand demand rule placed OLMoE's dead padding row on the wrong entries

`linear.demand` zeroed the padding entry of a column lookup through its stored layout; on OLMoE's traced embedding
(`execution_transpose`, a parameter view) it called 8 live entries of column 1 dead and the padding row live: an
unsound zero in `lint`'s dead finding. The demand derived from the executed definition (`structural`, O13 phase 2)
finds the padding row exactly, as autograd does at generic points (`tests/test_lint_demo.py`, `OLMOE_PADDING`).

## 2026-11-15 — A read through a fixed number of width sums does not make a product coherent

`first = softmax(q·k) source` reads k only through scores summed over the width, yet `product_coherence` counted that
spread read as k shared along the width and read `first · k` coherent (0 vs executed −0.53; master's −½ was right).
One entry of k moves such a sum, and any non-saturating function of a fixed number of them, by O(n^-1/2) relative, so
its terms' mean adds at most N·m^-1/2 ≤ √N (m ≥ N summed terms): the CLT size. The non-saturating premise is
stated where a dilution leaves a dim CLT (`DILUTED_READS`, `Contraction.diluted`). `Contract.lineage` marks the sources
a fixed-count contract reads at distinct entries along its growing dims (`lineage.diluted`, the summed width
exponent); `product_coherence` leaves those pieces out of its shared test when they cover all its summed terms. Not
a re-concentration: a sum over a growing count of statistics is not diluted (spread pieces are repeated along it).
The first-step constant still refuses (`correlated_operands` reads the meeting); derivation golden unchanged.

## 2026-11-15 — A product's per-dim CLT needs a source no two terms differing along the dim share

The per-dim verdict of a contract or mix (`provenance.product_coherence`) reads a dim CLT only where the product is
odd under a source whose entries no two terms differing along it read: a flip of one term's entries then fixes the
other. Three under-statements of the per-axis verdict (break-it review), each now executed-bounded:
- copies only counted repeats of a fixed-size frame axis: a repeat of a growing frame (k ~ √n entries over n) read CLT
  (½ vs executed ¾). The dropped set is now everything `lineage.repeated_along` finds along the dim, over both
  operands' lineages together (a spread piece too); `apart`'s renamed sources are renamed in the lineage where the two
  read disjoint entries, so a packed projection's halves stay CLT.
- `Bias.init_parity` records W x + β (β read once, broadcast along c) odd under W by a joint flip with β; dropping β
  as a copy along c left "odd under W" (0 vs ~½). An operand whose lineage reads a source shared along the dim that
  its parity omits is no longer read odd along it.
- mix factorised E[w_i x_i w_j x_j] = E[w_i w_j] E[x_i x_j], valid only for independent sides: weights T and values
  T·R (R copied along b) read c and b CLT (1 vs 1.5). Sides sharing an unnormed source take the product test alone.
Also: z · (z Σz) (`test_a_contract_of_one_source_keeps_its_unproved_moments_stated`) was read CLT (1 vs its true 3/2,
under premises); it now reads coherent, exact. A partly coherent contract keeps its CLT part's premises
(`CONTRACT_FORWARD_*`, `GIVEN_INPUT`); a contract or mix over a fixed dim alone had dropped them (and
`ORTHOGONAL_TERMS`) since the per-axis change (ONE == ONE). A supplied `init_coherent` names summed dims
(`rules.summed_dims`, from `axis_links`, each as often as summed), all growing ones for a linear or delta rule. The
derivation golden is unchanged.

## 2026-11-15 — Rope reads each entry and its pair, not its whole input

Executed rope (rotate-half) makes entry i of the rotary dim read i and i ± d/2 at its own coordinates elsewhere.
`lineage.paired` says so (own pieces: halves placed onto each other; spread pieces widened to their pair's region),
replacing the spread. `repeated_along` no longer counts two own pieces of one frame read along the axis by one map, or
two spread pieces of one region and coupling, as a repetition (each alone reads distinct entries / reads as one does).
Rope over independent heads, a fixed-head norm, then a sum over heads: 0.5 (executed 0.5; was 1); rotated copies stay
1, a rotated self product over the rotary dim stays coherent, x + rope(x) still meets. Derivation golden unchanged.

## 2026-11-15 — A sum's init coherence is per summed dim: C√B sums derive, a copied weight's contract no longer under-states

A summed dim is read CLT only where any two terms differing along it (whatever their other summed coordinates) are
uncorrelated; a shared nonzero mean makes every dim coherent; then Var(Σ) ≤ σ² Π_coh n² Π_CLT n. Each `Contraction`
records its coherent dims and the rules read an aligned sum over them of CLT sums over the rest. Executed over (c, b)
growing together, terms copied along c and distinct along b (`test_a_sum_over_a_copy_axis_and_a_clt_axis_...`):
feature_reduce and mix 2 → 3/2, contract (relative) 1 → 1/2, all = executed; controls (copies along both, a relu's
shared mean, distinct entries) unchanged. Two findings on the way:
- `lineage.repeated_along` required off-axis overlap on every other axis; for a multi-dim sum the other summed axes
  are free (pairs differ along them too): now a parameter.
- a `contract` of `W u` with `u` copied along c read c CLT through `u`'s source, which `W u`'s lineage does not record
  (a Gaussian product reads its input only through its Gram): under-stated 0 vs executed ½. A source no operand's
  lineage reads no longer certifies CLT along any dim. Cost: `Wx · Wy` of one W on inputs of odd product is read
  coherent (an over-statement; its CLT comes from the Gaussian rows).
- a linear's weight entries are independent: its terms correlate only through a shared mean, so its verdict is uniform
  (the premise that a linear over a copy in-dim is C√B is wrong: it is √(C B), executed).
## 2026-11-16 — Coarsened built sweeps need a work bound

With ratios read within a budget (`provenance._relative`), DeepSeek-V4.1's over-cap expert built sweeps ran (master
refused them at the ratio): one normal-form search ran for hours, the others 0.3-2.7M steps before the cap, repeated at
every iterate. Each built sweep now has a step budget (`BUILT_SEARCH_STEPS`; cached searches and `rule_memo` replays
charge theirs), past which its use is refused as past the cap, and a refused ratio budget is not retried in the
derivation (`built_ceilings`). On both replicas the routers' and expert inputs' sweeps are now read with ratios within 1
monomial, nothing pinned, rules master's. V4.1 / Adam: hours to 463 s (master 383 s); V4 830 s to about 340 s.

## 2026-11-15 — Held inits under-read joint built shares

A held init keeps its per-axis rules on joint rays, so the solve reads its use's share at the share's per-axis product;
fine-grained experts' shares (min(1, (n/g)^1/4)) are above it where n and g grow together. The returned rules are
evaluated at the share itself on every ray: where a failed requirement rests on the use's change by the engine's
dependency closure (`solve.rests_on`; the regression test's expert stack), `solve.under_read` pins the share at the
bound; where none does (`moe_block`), it is kept, noted `Checked.KEPT`.

## 2026-11-15 — The training-reading routed change along MoE granularity: a base-constant mix and unattained alignment

Todo O9. **The −0.32 row.** `moe_block("sqrt_softplus", shared_act=None)` along g (Adam, training reading, step 51,
g = 1..32, 6 seeds): the routed change measures g^−0.46 ± 0.015 (−0.48 with the softplus shared expert). The engine's
0 is the weights' change summed aligned (`route.WEIGHTS`; ablating the rule's terms moves it only with WEIGHTS); the
members' own changes add uncorrelated (local channel, g^−½). Measured at the route: the members' term is 7–18× the
weights' and goes as g^−0.49, so it sets the slope. Two causes, neither recorded by the derivation:
- the terms' ratio at the base is a base constant: W_router's lr ×10 / ×30 / ×100 gives −0.33 / −0.27 / −0.22 to
  −0.29 (the recorded −0.32, settings not logged, matches ×10); ×1000 diverges;
- the weights' term itself goes as g^−0.2 to −0.3, not g^0, even where it dominates: its off-gradient part (5–7× the
  along part) adds nearly uncorrelated, and ⟨ĝ, v_e⟩²/(|v_e|²/D) = 1.0 (random labels build no alignment), so the
  training reading's aligned weights are unattained.
No exponent bug (`test_training_routed_change_along_granularity_is_below_its_unattained_reading`, slow).

**c.** The routed product's cross-member correlation ρ (count 1 + ρ (k − 1)), unnormalised, init reading, lr 0.1, 8
seeds (held-out seeds 5000+, 16): D = 2: 0.12 ± 0.04 / 0.052 ± 0.015 at k = 8 / 32 (0.11 / 0.061); D = 8:
0.027 ± 0.014 / 0.012 ± 0.003 (0.013 / 0.013); D = 32: 0.017 ± 0.006 / 0.0071 ± 0.0009 (0.012 / 0.0087). Dρ at
k = 32 is 0.12 / 0.10 / 0.28 (held-out; D = 32 vs 8 differ by 7σ): no one c fits ρ = c/D. At D = 2 the shared stream's
change carries it (embedding and norm frozen: ρ ≈ 0). c ≈ 1/16 (the law 1 + c k / D fitted to the count's slope
over k = 2..64 at D = 2; the direct ρ above gives c = 0.10–0.24 under that law) is marked fitted, pending derivation
in `ALIGNED_ROUTED_PRODUCT`; no rule reads it. Posed to gpt-6-pro (P59).
## 2026-11-15 — A per-copy weight the loss reads through does not separate copies; a readout does

#208 review. Copies nothing separates (expand -> tanh -> loss) have identical gradients: E's gradient grows n^1
executed (1.00), read CLT before. A per-copy weight alone does not separate them: expand -> W_c -> tanh -> loss grows
0.94, not 1/2 (W^T f(W x) is even in W; its Stein term over W_c's growing output is common). A readout (a contraction
into fixed outputs, any weight: the separator's own, a tied head; then a tanh or a norm) gives mean-zero copies:
-0.51, -0.47 against -1/2, a norm 0.03 against 0; the sum's ratio to a copy K^0.50, K^0.49, K^0.51 (separator readout,
tied head, tied through a residual). Without one an expand sum is read coherent (a stated upper bound: a mix over
copies by sigmoid weights 1.07), a broadcast parameter's mean read (stated).
Data alone gives no zero mean: expand -> tanh(x_c d) -> loss grows 1.01 (zero target), not the CLT 1/2 read before
(d f(x d) is even in d); with a readout -0.01 against the engine's 0. Data-separated copies now need a readout too.

## 2026-11-15 — A cancellation onto pruned orders read as a decided zero

The TP limit's series dropped orders below their window (and unrepresented CLTs, Taylor orders beyond the expansion)
without a trace, so a later cancellation of the kept orders read as an exact zero against an executed nonzero. A series
now carries a floor (`series.Floor`: the highest order that lost a contribution, with its parity), propagated by each
op's exponent and parity rule; a series with no term above its floor is undetermined and refused. Master read mHC's `S_res@1`
gradient at r^-3/2 with an incomplete coefficient (finite width: r^-1.43 from r = 8 to 128); it is now refused, as are
the copy-exchangeability zeros the floor cannot prove (todo P0.5). `tests/test_tp_review_regressions.py`.
Merged with the TP-gaps stack: the per-coordinate prune records its cut as a floor on the cut coordinates
(`Floor.support`; a deeper coordinate stays decided alone), and unrepresented CLTs are floors where nonzero, replacing
`Series.reaches` (2026-11-10 below): the SGD LoRA stack's trained tokens / stream gradients are decided again (their
r^-3/2 coordinate lies above the r^-2 floor). A clamp branch or pool winner decided only at or below a floor is refused.

## 2026-11-15 — A depth stack's gradients: every entry was read at the typical entry's

`solve._repeated_reads` gave every entry the typical one's gradient, but the read at block l weighs an entry 1/l, so
the early entries' grow as (L/s)^(K/2). Now every gradient is read at the earliest entries' (`EARLY_READS`): AttnRes's
embedding and block 1's parameters L^0 at init, measured flat; training an upper bound. Stated, not derived: entries
below the first (`SMALLER_ENTRIES`), random queries (`RANDOM_QUERY`). Pre-existing: at the training reading the
typical entry measures -0.43 at step 3 against the engine's -1.
## 2026-11-15 — A parameter's gradient is its uses' mean times their positions over the loss's

Each loss input is its own mean over its positions, so a use's gradient is the mean over its own positions times
their count over the loss's: before an r-fold pool, compression^0 (executed), not compression^-1; joined along the
positions with T more, 1 / (r + 1) (executed exactly). `counts.position_counts` derives the counts (a pairwise tensor's
is its queries'); `solve.mean_shares` applies them and states `USE_POSITIONS` for a pairwise use, losses at different
counts, or a count not derived. Gradients through a pool's logits are centred per block: at init their mean over the
T / r blocks is noise, P_eff^-1/2 above the coherent reading (biases +0.5 to +0.7, logit weights +0.3).
Open: the logit weights' +1/2 is approached from below at the case's sizes (undeclared); pooled-KV attention's W_z
reads -1, measures -0.21 (as on master).
Traced inputs' layouts name each position axis by its recorded extent, one entry per extent
(`frontend.extent_entry`: dense, embedded and arange ids, BTF as TBF); a BTF input had read the graph's default
seq = 1 against its downstream layouts' seq. A use at a count some op broadcasts over another is not derived.

## 2026-11-15 — Totality is derived from the Lean statement: most undeclared read claims are not total

The map reads each claim theorem's statement in Lean (`lean_decl_deps.lean`: `hypothesis` / `conclusion` lines) and
credits an undeclared claim as exact when it is total: no binder restricts an input (a `Prop`, a `Subtype`, a project
structure with a `Prop` field, a library type outside a proof-free list such as `ℝ≥0` or `ℝˣ`, a class on a term, an
unused index `i : Fin n` or `i : ι`, which only assumes it is nonempty), and each conclusion is an equation, an equivalence whose
sides are themselves total, or a derivative. Total means no restricted input, not that the conclusion pins the
engine's reading. The one allowed hypothesis is the scaling reading's `0 < N` on its scale (the first binder of its
first telescope), when `N` is only the base of real powers. Each restriction a review found is a fixture that was total under an earlier classifier (`ClassifierFixtures.lean`,
`tests/test_formalization_map.py`).
Measured: 29 undeclared claims are total (unchanged by those checks); 11 read by the engine take the `rule` bridge
(`rope_rotation`, `add_backward`, `residual_backward`, `weighted_sum_vjp`, the two delta-rule backward claims,
`route_backward_values`, and four `sde_*` identities that are exponent algebra only: `sde_transform_response`,
`sde_fixed_matching`, `sde_decay_displacement`, `sde_step_rms`), so credit is 28 of 179 read claims (17 before). Four
total claims rest on a `Stated` (conditional); `prenorm_prop_alpha` takes the rule model. The rest assume something of
their inputs (probability measures, integrability, independence, positive counts, orthogonality). No coefficient
changes.

## 2026-11-15 — κ's bound covers the limit, not a finite width whose logits are saturated; refusals per dependency

Task 134 final review. After master's per-dependency refusals, κ refuses a group only where its stepped logits read
a refusal (`Node.refused`); a Gaussian product reads the other side's refused vectors only through a Z-dot (an
unstepped matrix that saw a refused gradient no longer refused every group). Break-it (Adam, `MLP_BASE`, executed at
width ratio 16, 64 seeds): tied weights, kinks without breakpoints, LayerNorm of a particle-noise mean all refused or
covered. Outside the bound by construction: a frozen readout times 100 added to the logits (μP r^-1/2, init logits RMS
13 at ratio 16) saturates the executed softmax, κ 0.19 ± 0.02 against the limit's 4.07 ± 3.47, the same for every
factor; the bound has no finite-width term. Not bounded either: kink crossings rare enough that no replica samples one
(`s·|A x|` on fixed dims, s = 3: executed E[b] < 0 from a few crossing seeds, limit 1.33 ± 1.01).

## 2026-11-15 — κ's stencil must stay analytic; the particle bias is 1/V from V = 4
## 2026-11-16 — κ's particle bias is a series in K/N; paired ratios across architectures

Arm (d) precision lead (`cl-kappa-variance`). A κ that reads a readout Gram as a particle average carries 1 + K/N
(P77b's Wishart law; N the readout's particle count). Measured on a two-layer tanh MLP (SGD, W_h, Zipf targets, 24
replicas; κ_V Richardson-extrapolated, against κ_128): (κ_V/κ_128 − 1)·N/K ≈ 1.2, 1.5, 1.2 at K = 64 and V = 4, 8, 16,
and 0.8, 0.9, 0.6 at K = 512 (3.5 κ at V = 8); at K = 2 the bias is within noise. So `KAPPA_PARTICLE_BIAS` is
restated: the bias is solved from V/2, V, 2V (1/V and 1/V² terms, the next bounded by the last), and a readout with
K/N ≥ 1/2 at V/2 is refused (two widths alone were not a bound, P79).
- The delta rule's v and per-head decay are radial on its degenerate positions (O(|o|) changes): W_v of token →
  delta rule → norm → readout gets limit κ 13.1 ± 5.9 against executed 11.8 ± 0.9 / 12.1 ± 0.6 (width 1 / 4),
  unmoved by the norm's ε from 10⁻¹² to 10⁻³, while W_q's executed κ is 1250 ± 1180 at 10⁻¹² and 13 ± 52 at 10⁻³
  (refused). In the demos those groups' first step does not move the logits (a → 0, as dense's q, k, v).
- With a dense input the delta output is odd in it, so a Zipf skew never reaches a: the old delta test model had
  E a → 0 for every group (executed W_v κ 17 → 43 from width 1 to 4).
- Arm (d), dense / 3:1 GDN κ ratio (tiny depth 4, V 16, 16 replicas, Zipf), before (#233's two-width bound,
  independent sides) → after (paired, three widths): out.weight 0.90 [0.22, 6.63] → 0.94 [0.59, 1.29]; block 3 w2
  refused → 0.87 [0.24, 1.50] (both sides refused alone by their particle bias); block 3 wo, block 2 w2 / wo, blocks
  0–1 refused both times (block 2 w2: 0.94 within its bound 0.99). The delta layers' radial groups reach a → 0;
  everything upstream of q / k stays refused. 3:1 KDA: every computed group (out.weight, block 3) needs over 15 GB at
  2V = 32, before and after; the rest are refused alike.
## 2026-11-16 — a normalised read of several streams loses a direction no share carries

Break-it on O2(a). A read y = Σ_o w_o x_o, normalised, hands each stream w_o g with g ⊥ y: dx loses W ŷ ∝ (W Wᵀ x),
x's own direction only over one stream. A read of dx along V loses (2a − a²) cos²(ŷ, V) of its mean square, all of it
as V nears ŷ; its energy moves O(1/rest), a directed read does not. dx was read as independent (radial 1) and a 1e-9
guard refused exact scaled copies only: streams X_j = C_j b + s e gave W_post 4.1×, 41×, 408× of executed at s = 0.1,
0.01, 0.001 (O(1/s)). No share of the stream sum bounds it, so over several streams dx's share is not derived and every
directed read after it refuses (the guard is gone). `multi_stream` (2 and 3 blocks) and `hyper` now refuse: their
within-budget match at 48 seeds bounds nothing. The latent still derives the gated writes, the shifted tanh read, the
biased read and the Sinkhorn stack read whole. A one-iteration Sinkhorn annihilates a cotangent constant along a
column's rows exactly at eps = 0 and up to an O(eps) gradient at eps (~2 eps² of its terms' energy), which crossed γ_n
near eps 6e-8: refused at 1e-6 by a straddle, derived at 1e-3 (W_res0 2.38×, S_res0 2.65×). Executed ops are now also
run at eps = 0: an entry annihilated there but kept beyond rounding at its eps carries a gradient of eps alone,
refused; the rounding test reads only entries zero without eps (`multi_stream` at 20 iterations, eps 1e-3, refused so).

## 2026-11-15 — mHC's gated norms derive conditioned on the gates' latent

Todo O2(a), the route of the entry below. A norm whose statistic carries per-use factors is read conditioned on their
fixed-size Gaussian sources upstream of it (`latent`): each composition sets the gate pre-activations to one
scrambled-Sobol draw, executes the ops on values (sigmoid, Sinkhorn, zero-init bias: `run` and its Jacobian) and
composes the rest by the rules. A source is a part every use shares (its input's across-sequence use correlation) plus
a per-use part; draws come in groups of 8 per-use draws sharing one common draw, 8 to 64 groups per scrambling. Per
group a row's S = K m + (K_eff - K) a^2 (a^2 the unbiased amplitude product of distinct draws, each draw's K_eff
weighted by its energy), E sqrt(S) Gamma-matched as the at-mean rule matches K_eff uses and jackknifed; identical
draws reproduce the at-mean rule exactly. Error: a standard-error estimate of the gains over 8 scramblings drawn fresh
after a pilot set the points (pilot target 0.7 of 3%), refused above 3% or NaN; not a bound, itself ~27% uncertain, and
blind to the mixed law's bias. Function-space factors of the uses' coherence (1 + s^2 (R - 1), template overlaps,
action ratios) are averaged per draw, weighted by gradient energy; reading them at the blended coherence moved the
function-space rms by 1.2% (`multi_stream`) and 0.03% (`written_shared`). A cotangent the executed Jacobian annihilates
(Sinkhorn on copies) and a normalised read's weight gradient on copies cancel to within Higham's rounding bound of their
terms: exactly 0, so `hyper`'s W_res0 / W_pre0 have no step (was a 64 eps floor against the largest gradient).
A normalised read of copies of unequal scales (X_j = C_j b; a one-iteration Sinkhorn of copies) is orthogonal per
stream, beyond one radial share: refused (its gates' executed gain is exactly 0; predicted 4.10 before). One-iteration
Sinkhorn mHC is refused elsewhere: its column normalisation annihilates the copies' cotangent only up to eps, a residue
that straddles the rounding bound, so W_res0 vanishes at some draws only. (Both superseded 2026-11-16, above.)
- `multi_stream` (blocks=2) and `hyper` derive under Adam and SGD, every gain within budget at 48 seeds (refused since
  2026-11-16: the omission behind it is unbounded).
- Sharpened sigmoid gates (pre-activation x4): within budget, against 0.60 (SGD) / 0.79 (Adam) at mean.
- First pass gave W_res1 0.66: a cotangent's diagonal spread was counted again at each executed op. Carried once, 1.08.
- Gates reading norm(embedding + 3) share the weight draw on the shift's direction at every use (use correlation
  0.90): read as independent draws, Adam's W_post was 1.32x of measured; two-level Gamma match 1.18x at 1024 seeds;
  the grouped reading above 1.004x (S_post 1.005x; relative SE 1.1%).
- The `Stat.oblique` guard has no executed negative control: with it off, W_pre on sigmoid copies shifted by -0.5 is
  1.06x of measured under Adam (384 seeds, SE 6.5%); SGD's 0.97x (192 seeds, SE 35%) discriminates nothing. The 2.5x
  reported earlier was 48 heavy-tailed seeds (0.29 ± 0.08). The refusal stays (its share is not derived), conservative.
- Still refused: factors that can cancel (`Primitive.noncancelling`: tanh, relu, linear or shifted gates, kv copies), a
  conservative guard on the conditioned statistic's inverse moments; executed values whose fluctuations' use
  correlations differ. `parallel_block` refuses at the guard; with it off its contract refuses.
- Vocab 2: `multi_stream` no longer crashes (it raised `ValueError`); every weight misses (W_res1 2.0x), before and
  after these changes, as small vocabularies miss engine-wide (todo O2).
- ln_f's gain is the same with or without the latent (0.88 Adam, 0.73 SGD): its miss is not a gate effect.
- RQMC converges at about the Monte Carlo rate over 52 coordinates (multi_stream SGD W_res1: per-draw CV 1.27).

## 2026-11-15 — mHC's gated norms need a joint law, not the gate law

Todo O2(a). The closed-form step constants of `multi_stream` (blocks=2) and `hyper` refuse at every norm after the embedding's
(`Stat.gated`), `parallel_block` at `ln_f` (its fixed kv head copied over growing heads; no gate).
- The gate law alone does not give the step. A read of copies G e, G = Σ A_j: the norm's backward carries 1/G, the
  mix's backward A_j, so the step reads E[A_j A_k / G²]. The ratio of expectations (at-mean) sums to 1 exactly; E[1/G²]
  against the mix's E[A_j A_k] gives E[1/G²] E[G²] = 1.2173 (engine's gate law at the base shape, Gauss–Hermite 40 vs
  80 nodes per gate agree to 1e-10). Later norms depend on more gate coordinates (ln1: 8 under Sinkhorn mixing, A1 and
  C0; 24 under sigmoid mixing; 44 deepest at 3 blocks), so the exact step needs first-step composition conditioned on
  that latent through mix / mul / add / expand.
- Under μP the gates' pre-activations scale as width^-1/2 (executed std halves at 4x width): the factors are a
  finite-width effect. The TP limit agrees: κ of W_post0 and W_head_pre is undetermined because their first step does
  not move the logits (a → 0).
- At-mean reading (refusal off), `multi_stream`, 48 seeds, d = 32: every gain within budget; worst S_head_pre 0.664
  (SGD, relative SE 0.28), W_head_pre 0.68, ln_f 0.74 (SGD) / 0.88 (Adam). S_head_pre and W_head_pre pass only on their
  2-SE allowances. The refusal stays: at the shape the factors are not small (sharpened sigmoid gates miss at-mean by up
  to 40%, `test_the_at_mean_reading_of_a_gated_statistic_misses_the_executed_step`).

## 2026-11-15 — attend gates where its weights' noise or the values' Gram stays random

O2(b). Claim: the attention output's row mean square per head, p^T G p ms(v), is a per-use factor that concentrates
only when the weights' noise and the values' Gram G both average out. Mechanism: heads growing on fixed value dims
average independent factors and μP's vanishing scores give uniform weights; Θ(1) scores (1/√d at standard q / k init)
shared along a growing head_dim keep a Θ(1) spread, and so does a G or q / k Gram read from a fixed-size draw
(`Stat.random_gram`, set by any op whose drawn parameter is fixed-size or maps onto fixed-size outputs, kept by every op
but weights and vanishing sum parts).
Executed CV, 200 inits, width 8 → 64: heads 0.233 → 0.080, head_dim (μP) 0.242 → 0.084, 1/√d control 0.330 → 0.268;
at width 1, 4, 16 (64): ALBERT bottleneck (vocab → 4 → norm → d_model) 0.75, 0.57, 0.60 (0.62); a sigmoid or softmax
of a vanishing draw before a centring norm 0.768, 0.617, 0.607 and 0.706, 0.560, 0.573; a draw summed with a zero-init
part 0.755, 0.615, 0.606; μP soft MoE before attention 0.597, 0.313, 0.182 (ungated); q / k from a fixed-size
embedding, heads growing, a floor near 0.05 (0.092 at 64, 0.063 at 256; sqrt(c² + a²/w) fits c ≈ 0.048). Break-it:
a drawn bias over head_dim shared by growing heads was read ungated (only a linear set the flag): on v the CV stays
0.49–0.51 at width 8–64 (unbiased null 0.22 → 0.077); on q 0.63, 0.24, 0.13 at 1, 8, 64 (a floor c ≈ 0.10). Rule: attend gates on a random-Gram value, on
random-Gram logits at a non-vanishing scale, and on logits not vanishing along a growing value axis; mix weights that
are a softmax of vanishing logits no longer gate; a growing key count at Θ(1) scores is refused earlier.

## 2026-11-14 — κ from the TP limit: held-out, bounded; the delta rule's output norm refuses the gradient through it

Task 134 lead. κ = E[b]/E[a] is computed in the width limit (`tp.kappa`), superseding the rescale certificate.
- In-sample κ was the batch fitting its own labels; held-out, a μP init under random targets has E[a] ≈ 0, so κ needs
  a declared data law with signal. A held-out forward after the step drew a kink in c (E[b] −97 vs executed +0.01);
  one joint forward fixes it: mlp W_h limit 0.198, executed 0.206 ± 0.014 at width 256 (SGD).
- The bound (t-quantile SEs, the V → 2V bias with its SE, the step error) is wide: Adam's particle bias moves κ 28%
  from V = 64 to 128 on the mlp; at V = 8 on the tiny GDN, bounds are 10–100× κ.
- The delta rule's output vanishes with order 1 (q_0 · k_0 = 0; measured 1.0 on the executed op), so its per-head
  RMS norm's backward reads E‖o‖⁻² (ε-dominated) and the particles' estimate of it: the mechanism of the first
  step's up-to-14× under-prediction. Every group whose gradient crosses it is refused; the order is derived along
  the producers (break-it: 8 hidden low-order inputs), refused where underived.
- Attention (one pre-norm layer, heads growing): the limit runs it exactly (no refusal), but at V = 64 → 128 its
  particle bias keeps every q/k/v/o bound at or above κ. SGD point estimates vs executed at width 256: W_v 0.194 vs
  0.245 ± 0.031, W_o 0.192 vs 0.233 ± 0.025, W_q 0.034 vs 0.063 ± 0.034. The closed form's softmax weights need no
  gate under μP: the output's row mean square concentrates over inits (CV 0.43 → 0.06 at width ratio 64) with heads
  or head_dim growing.
- Tiny dense vs 3:1 GDN (depth 4, V = 16, 16 replicas, Zipf data): κ_dense / κ_gdn for the head 1.04 [0.47, 2.49],
  the last block's W_2 1.11 [0.25, 10.2] and W_o 1.78 [0.26, 13.3]; the final norm's gain is refused on both sides;
  every group upstream of a delta layer is refused.

## 2026-11-14 — One rule for a norm's statistic: per-use factors and atoms at 0 are refused

PR #233 break-it. Gates and atoms evaded the old guard (measured pred/meas: tanh writes shifted by 0.05, SGD W_post 0.49;
sharper sigmoid gates 0.60; dropout into a head norm 0.65, with a random bias after it 0.50). The norm now reads m at its
mean only over a growing group free of per-use factors (`Stat.gated`) and of atoms floored below E m − eps (`Stat.atom`),
else refuses (`Norm._concentrates`). This refuses `multi_stream`, `hyper_residual`, `parallel_block` and a dense input's
linear map into a norm; a linear map turns an atom of mass q into a row atom of mass q^fan_in, read only within the
Jensen gap; a LayerNorm reads an atom at floor 0.

## 2026-11-14 — κ is b / a of the loss's quadratic model; ratios only under a Jacobian-only rescale

PR #233 review. The first-step κ was the aligned-gain ratio, off by the groups' alignment factor. κ = b / a (Gauss-Newton
model of the loss along the group's step). A ratio κ_g / κ_h is given only where `_rescale_map` certifies the models one
function at init up to multipliers on tensors zero there; elsewhere undetermined (exact ||Δf|| is open: use
correlations). So no ratios between different architectures, and deep models (even identical ones) lose per-layer
matching. d-init as registered does not run on Llama → DeepSeek.

## 2026-11-14 — A norm statistic scaled by gates reaching 0 is refused, not read at its mean

PR #233 review. A row law of m alone does not fix the at-mean reading: the backward factors share each use's draw
(silu rows, n = 8: E[f'(z)^2 / m] = 1.72x E f'^2 / E m; m's own law 2.29x). Gates whose law reaches 0 (zero-mean, an
activation with a real root: tanh, biased tanh, relu) scaling a norm's statistic are refused, through any op that keeps
the law reaching 0 (`Stat.vanishing` defaults to any input's). At their mean they had read (pred/meas): tanh writes
W_post 0.47 SGD / 0.74 Adam, relu writes 0.37 / 0.80, a relu after a tanh write 0.41 / 0.71. Kept at the mean,
stated: sigmoid-gated writes (W_post 0.89 SGD, 0.95 Adam), an offset or an independent summand (0.83–1.10). At most two
Gaussian entries refuse below eps = E m. A whole norm reads its output gradient's radial share (norm into a damped
norm: 0.98; read as 1: 0.86).

## 2026-11-14 — Pool's shared input derived: the logit map's energy is a + b · paired / energy

PR #233 review. Values and logits Gaussian / linear maps of one input h at uniform weights: by Isserlis (h Gaussian
given Σ), W_z's gradient energy is F = a + b · paired/energy times the independent reading's (a + r b at r uniform
slots, b ≈ 1/D_eff), a, b composed through Gaussian maps by Wishart moments from an i.i.d. Gaussian input
(`pool._shared_input`, `Stat.coupled`); F matches the executed op's sampled energy ratio (depth 1 and 2, r = 2–8,
overlap). Test graph (rank-16 h, r = 4): F = 1.387; SGD W_z 0.733 ± 0.033 → 1.016 ± 0.033. A sign step reads √F, high
by the entries' Jensen gap (numpy 1.178 against 1.139): with the Gamma root's 1.076, Adam W_z predicts 1.117 against
1.119 ± 0.013. Refused: random logits, a shared input or weight not reached through Gaussian maps (h's RMS norm: SGD
W_z 0.83 read as independent), spectral steps (Muon) on a coupled gradient, a coupled path merged with others.
Open: SGD's W_v, W_in and W_out read 0.92–0.96 on every variant, shared or not (not derived).

## 2026-11-13 — Gate 2.1's seeds: weighted-Bonferroni looks beat a blinded pilot; shape-reading estimators fail the double well

Task 131 (`experiments/demos/seed_design.py`, the demos' width design, the release's calibration laws, noise × f). At f
= 1 the fixed gate at 40 seeds has power 0.87–0.97. A per-seed interpolant-optimum t needs 15–31 but passes 0.74 of the
double well's ±τ draws; one parabola per width with a delta-method t on the vertex slope never passes the cubic law at
drift 0 and always passes the double well at ±τ (the vertex's shape bias). Blinded re-estimation from P's three seeds
keeps the level by construction (compared seeds disjoint from the pilot) but its count cannot see what drives the
divergence laws (22–42 seeds at any noise, the sign tests) or the double well: power 0.55 / 0.65 / 0.08 at f = 0.5.
Looks at 8 / 16 / 24 / 40 seeds with level shares 1 / 3 / 6 / 10 twentieths (a weighted Bonferroni, simulated at 300
draws through the shipped `plan.look`) spend about 16–29 seeds at f = 0.5 at nearly the fixed design's power and lose up
to 9 points of power at f = 1, the double well and the divergence law staying below 0.95; equal shares lose more. Level
≤ 0.05 by the union bound; no conditional null pass under the looks, while the double well passes 0.07–0.09 of its ±τ
draws, all with their block estimand inside ±τ. Registered; numbers in PROTOCOL "Seeds"' generated block.

## 2026-11-12 — The demo qk pair's κ ratios match the measured first step; the final norm gain's κ is 0.41 of it

Task 134 (demo arm (d), `experiments/demos/architecture_part.py`). On the demo's qk / noqk Llama at CPU sizes (width 32,
one block, head dim 8, 4 × 32 tokens, 16 paired seeds), every group's κ_qk / κ_noqk is within 2.4 SE of the measured
paired first-step ratio, W_q 1.080 vs 1.072 ± 0.024 and W_k 1.080 vs 1.044 ± 0.029 (pinned with W_v and W_1 in
`tests/test_demos_dryrun.py`). Before the norm row law they pointed the other way (0.935): the cause and the fix are
[QK-norm's κ sign flip](#2026-11-12--qk-norms-κ-sign-flip-a-norms-backward-read-1e-m-for-e-1m). The absolute κ is
within 0.88–1.03 of the measurement except the final norm gain's, 0.41 on both variants (the MLP norm gain's 0.88–0.90):
the stream sum that norm reads is at its mean (that entry's open item). Ratios across one structure cancel it; a
conversion between architectures that differ before a norm would not, unpinned.

## 2026-11-12 — mHC first steps: copied streams as second moments along fixed axes; Sinkhorn by quadrature

Task 134. `Stat.along` carries a tensor's mean and covariance over its fixed-size axes (copies, mixed streams, a gate's
mean); a normalisation's input gradient carries its orthogonality as a radial share (`Stat.radial`). The share is exact
through scalings, gains, streams, feature reshapes, a product's factors, positively homogeneous activations
((g o f'(x)) . x = g . f(x)), one summand of a sum (by its squared cosine) and a sum over copies along growing axes. It
is refused where a read uses it for another activation, a second split after a cross term, a normalisation over some
fixed axes only and a broadcast factor. A norm reads its statistic m by its row law (`Stat.row`), else at its mean
(stated, `NORM_STATISTIC_AT_MEAN`); where m varies per use with a few gates that Jensen gap is not O(1/n): about 2x for
tanh-gated writes over four streams, refused since (2026-11-14). Over at most two zero-mean gates E 1/m is infinite and the norm
refuses (tanh over two streams had read W_post 0.16 SGD, 0.49 Adam). Where a gate sum reaches 0 the eps share of the
radial part is not carried (stated; refused since 2026-11-14). A quadrature of E[1 / m] over the gates' law was removed: the
backward's downstream factors carry the same per-use draw, so reading 1 / m independently was off by up to ~10^4.
Sinkhorn's moments and Jacobian are scrambled-Sobol expectations through the executed op over the logits' Gaussian law
(init logit RMS ≈ 0.95 in `multi_stream`), shift-averaged (an exact symmetry).

Block 0 is exact: the read gate and the Sinkhorn logits (a source-constant cotangent) get no gradient, measured 0 to
rounding. Measured / predicted (24 seeds): `multi_stream(blocks=3)` Adam 0.77–1.25, SGD 0.63–1.50; `blocks=4` Adam
0.81–1.19, SGD 0.62–1.39 (later blocks' gates low: 11 of 37 groups below 0.85); independent streams SGD 0.62–1.41;
gates times a branch, normalised over streams and features: sigmoid 0.78 SGD / 0.89 Adam, tanh 0.55 / 0.82 (the stated
gap); streams mixed with a random bias and a write: 1.22 / 1.12. The later gates' misses are statistics read at their
mean and the ratio-of-expectations reading of a normalised read. Not mHC's: `ln_f` (0.73 ± 0.06 under SGD), Adam's
readout of a normalised nonzero-mean tensor (1.25), the GQA embedding under Muon (1.25, on master too).
An unbounded (sigmoid) mixing was ×2–8 off and is refused. Entrywise steps read only each entry's marginal; steps that
are not entrywise refuse correlated or underived entries, which refuses Muon on heads repeated along a fixed axis (a
deliberate tightening: the independent reading had measured W_o 1.03, W_v 0.83).

## 2026-11-12 — QK-norm's κ sign flip: a norm's backward read 1/E m for E 1/m

Task 134. On Llama (width 32, head_dim 8, seq 32, batch 4, Adam, 16 paired seeds) the engine put W_q's and W_k's κ
0.935× lower with QK-norm than without; measured 1.072 ± 0.023 and 1.044 ± 0.028. `Norm.first_step` read the
backward's 1/(m + eps) at m's mean. Over n i.i.d. Gaussian entries m ~ chi²_n / n and E 1/m = n/(n − 2) / E m (the
Jensen gap of claim `rms_norm_backward_lower_init`): a third more at n = 8, so the radial loss (7/8) is a net gain
(7/6). The norm now reads m by a row law derived from structure (`Stat.row`). I.i.d. Gaussian rows: a dense input, or
a Gaussian-init linear map of a one-hot row or of a row with a fixed statistic; m is averaged over chi² (`chi2_mean`,
n − 1 for LayerNorm via `centred_mean_square`; E 1/m = ∞ refused). A norm's output has a fixed statistic while
eps ≤ 1e-3 ms (`FIXED_EPS`), read exactly. Anything else reads m at its mean, stated (`NORM_STATISTIC_AT_MEAN`):
sums, gates, products, and a Gaussian linear of a dense input (a chi² scale mixture). A norm's signal has no radial
part along its input (`Stat.removed`), so a norm of a norm projects once (SGD gain 0.98 of measured; twice: 0.86).
Llama κ A/B is now 1.080 for W_q and W_k (W_q 47.90 / 44.35 vs measured 50.87 / 47.46; was 41.48 / 44.34); W_v and
w1 stay at 1.000. Zoo `mlp`, `gpt` unchanged; `transformer` moves where its first norm reads the embedding (+1–2%).
Open: the stream before the mlp / final norms is a sum of independent Gaussian rows in a GPT at init; averaging there
brought `gpt(1)`'s gradient mean squares to 0.98–1.02 of measured (from 0.91–0.96), but a sum's row law is not derived,
so it reads at the mean, and Llama's W_q / W_k sit 6% below measured from it. With QK-norm and no positional signal
(zoo `transformer`, vocab 32 = seq) the query-side signal is 17% low (4% at vocab 1024): repeated tokens' keys make it
coherent. The radial share at q̂ / k̂ is not 1/n (W_q passes 4% more, W_k 6% less than an uncorrelated cotangent).

## 2026-11-12 — A sink's first-step gradient is mostly its population part; feature and sink softmaxes get κ

Task 134. `feature_softmax` and `sink_softmax` now have first-step rules (`step_constants`); measured gains are within
10-25% by configuration (Adam, SGD; `TOLERANCES` in tests/test_first_step_softmaxes.py). The sink logit's gradient -Σ_t p_sink <p_t, dP_t> has a
population part: the sink shrinks every weight, which lowers the expected loss at init, coherently over all K uses. Read
as zero-mean signals only, SGD's sink gain was predicted at half the measurement (0.52 at 4 × 8 uses, 0.27 at 16 × 8);
with the part (`population_gradient`, as lerp's weight) 1.02–1.09. Open: sink rows over keys or values correlated across
positions (token inputs: their common part moves against the sink logit) and a drawn sink are refused.

## 2026-11-12 — Pool's first step: block rows hold; one input's values and logits break gradient independence by (r − 1)/D_eff

Task 134. `Pool.first_step` reads each output as a softmax row over its block's slots (overlap: two channel halves,
block 0 over r slots, the last block's first half unread) and carries the attend's and the score rows' transports.
With values and logits from independent inputs (`tests/test_first_step_pool.py`, d = 32, r = 4, T = 16, 120 seeds)
every gain is within 0.95–1.09 of execution for Adam and SGD, plain, overlapped, biased, random or zero logits; the
overlap's per-position gradient profiles within 2% (block 0 of the logits' 5% low). Adam's W_v, W_z and bias read
+5 to +8% at uniform weights: `expected_l1`'s Gamma root takes one use's kurtosis while a block's r uses share one
signal (open, in `step_constants`). Values and logits as maps of one input h break two stated independences at
finite width: the output's mean square is 8% high (h's per-position scale and the maps' row overlap), and the logits'
gradient p (v − out) g carries v = W_v h, correlated with W_z's input h: W_z's SGD gradient energy is 1 + (r − 1)/D_eff
times the rule's, D_eff the participation ratio of h, not the head dim (numpy, uniform weights, full-rank h: d_in 128
r 32 1.24 vs 1.24, d_in 512 r 32 1.06 vs 1.06, d_in 1024 r 128 1.13 vs 1.12; small d_in runs above it, d_in 32 r 4
1.13–1.16 vs 1.09). The test's 1.33× has h = W_in x of rank 16 (D_eff ≈ 10, simulated 1.37–1.42). DeepSeek-V4's
compressor maps the full-width stream (the transformers reference: `kv_proj`, `gate_proj` from `hidden_size`, 4096;
`docs/papers/deepseek_v4.md` does not record the width), so at HCA (r = 128) it is ≈ 127/D_eff, a few percent for a full-rank stream; O(1) only for a stream whose participation
ratio is O(r) or whose positions are correlated. The rule states it (`pool.POOLED_SHARED_INPUT`) when the values and
logits read one graph input. `function_space` refuses parameters used at different position extents (a pool's bias,
or parameters on both sides of a pool: every real pooled model); group constants read the gains alone. The kurtoses
read each slot's value variance and count every key (an unread one's gradient is exactly zero).

## 2026-11-12 — A feature slice's zero padding is a per-row law: the diluted mean square alone doubles Adam's gain

Task 134. A slice's backward is the scatter (`reshape_backward_scatter`: mean square times the kept fraction f), but
its zeros sit on the same rows at every use, so a linear whose output keeps a quarter has 3/4 zero gradient rows and
its sign-step gain is √f times a flat signal's of that mean square (Adam, 30 seeds, 1 and 16 uses: predicted over
executed 1.89-2.01 with the profile dropped, 0.94-1.00 with it). The first step now carries a per-coordinate
scale profile (`Stat.profile`); each primitive declares its map (`first_step_profile`), else refuses it. A norm's
projection fills the zero rows with a floor r²/n (LayerNorm (1 + r²)/n): kept at zero, W_in's Adam gain is 0.80 of
executed (review), with it 0.95-0.98 at widths 64-256. Rope pairs straddling the slice mix by position: refused.
`concat.predict` reads feature parts unweighted although `concat_forward` is size-weighted (todo).

## 2026-11-15 — A sum over a non-odd map of dense data is coherent

`mean_sources` dropped graph inputs and data carried no parity, so a mean over a growing feature axis of relu(x), x·x,
relu(x + B) or x + B[b] (B constant) on dense data x derived −½ against an executed 0. `init_provenance` now carries a
data parity (`InitProvenance.data_parity`): dense data inputs are sources of it, the same `init_parity` rules propagate
it, and a sum's data part has mean zero only where it is odd (`INDEPENDENT_DATA` now states the sign symmetry). Ids and
fixed maps stay unseeded (coherent). Derivation golden unchanged.
`tests/test_lineage.py::test_a_mean_over_a_map_of_dense_data_is_coherent_unless_the_map_is_odd`.

## 2026-11-14 — A refused limit decided rows; refusals are now scoped to the rows reading them

PR #173 review: the shared-matrix CLT refusal (`tape.UNREPRESENTED`), `UNTRACKED` and `SATURATED` went to
`Trace.issues`, which no verdict read, so a refused trace still gave "agree" rows. Refusals now taint the value or
gradient being computed (`Tape.refuse`, `Node.refused`), flow through the tape, gradients and updates
(`Trace.refused`), and `compare` marks open ("refused") exactly the rows reading one (`test_a_refusal_opens_only_the_rows_reading_it`);
the first cut refused every row of the run. An unrepresented CLT below the window its series keeps is no refusal (the
SGD LoRA stack's sits at r^-2 under a lead of r^-1/2). Saturation (`GaussianMatrix.side_fill`) refuses the products
of the saturated side only; a replica's refusals only untest its rows. A random init's fixed-axis slices get one parity
source each at any count (the law is invariant under flipping one slice; the former cap of 16 was bookkeeping). The
mHC comparisons ran at 4 particles per unit, where W_up / W_down saturate; at 16 and 32 the residual gate's step-1
gradient is r^-1/2, not the r^-1 the saturated run read. A drop that is no sum is refused
(`Layout.keeps_unmapped_axes`); an expand repeating a growing axis into another maps its sources (a segment).
A gradient's unrepresented CLT is checked against its whole cotangent (`Tape._settle`); a product of a matrix reads every
vector its Gaussian conditioned on; a selection's gradient reads its scores (`Tape.linear_map`'s ``data``). Slices past
`MAX_PARTS` in one order merge to mixed parity, so their cross-slice moments are sampled and null-tested, as any merge's;
the bookkeeping holds one part per slice, memory slices x the init (1.7 GB at 1024; a real vocabulary is out of reach).
`LimitModel(momentum=...)` that no transform takes (SGD: betas[0]) is refused instead of ignored.

## 2026-11-13 — The share certificate rests on a nested-share premise; the descent can return the largest fixed point

Task 132, gpt-6-pro P65 / P66 (refereed: `results/pro_answers/verify/`). The built sweep reads a built part passing
its own use again at the same share, h + d - c, which is not monotone in the change c
(test_a_built_part_of_a_built_part_read_at_the_same_share_is_not_monotone_and_the_bound_states_it). So T(s) <= s, a
fixed point included, certifies the system with those nested parts held at s: an upper bound of the true sizes only
where the true nested share is at most s (stated `nested built share` on every derivation reading a share below 1,
and in the pre-fixed verdict). Fixed points can fill an interval, and the descent from the whole change built returns its
largest: where every contraction's input changes alike with nothing built and with the whole change built, the map
is monotone between them at fixed scales and the ascent from nothing built reaches the least one, now taken first
(`solve._derived_propagation`; with the parameterization re-derived per step the monotonicity is not proved). No
budgeted reading of a ratio is canonical or monotone, and exact comparison of a compact dual form is coNP-complete:
the greedy fold stays, `_floor` is the optimal monomial below a group and equals it on every axis ray, so a
truncated ratio is exact on the axis rays a kept group leads on (noted).

## 2026-11-12 — A built share is certified by T(s) <= s, not by the side the iteration starts from

Task 132. c(s), b(s): the changes and built parts evaluated at shares s (both nondecreasing in s); T(s) = min(1,
b(s) / c(s)). The system in absolute sizes reads a use's built size as min(c, b): W's action on a change is at most
its coherent gain on the whole change (the operator-norm bound), which is what the clip at 1 states; b <= c itself is
checked where the share is formed and stated where it fails (`BuiltPart.exceeds`). If T(s) <= s, then c(s) is
also the least fixed point with the built sizes held at c(s) s, and min(c(s), b(s)) <= c(s) s: the sizes read are a
pre-fixed point of that system, so (Knaster-Tarski) at least its least fixed point, the sizes reached from no change.
The fixed-point test `_derived_propagation` already makes is that certificate, from either start. Shares are not
order-preserving (a lower share is read against a smaller change), so T is not monotone: an iterate that is not a
fixed point is not certified, no start is proved to reach the least fixed point (open, P65), and a stream led by its
coherent built term has no finite fixed point in shares (c = max(c0, gain s c): the truth s = 1/gain reads c0).
What refuses task 131's moe1 / moe4 is the scale cap, not the start (read off the code, not re-run): a capped use is
pinned and the derivation at the bound is returned; the overflow is `through - grad`, a negated envelope gradient.
It is now read at a sound upper bound (`provenance._relative`), stated `built shares bounded`. Shares that do not settle
are read at the last iterate with T(s) <= s (`solve._implied_at_most`), not at the whole change; an iterate below the
shares it implies is never accepted.

## 2026-11-12 — A jumping built share has no envelope; the per-axis product under-read it, a pre-fixed point bounds it

Task 132. A built-part evaluation scales every update by its share (<= 0), which can turn a block's gain on its stream
from above 1 to one whose sign changes inside the cone: its least fixed point jumps (the whole change where the gain
exceeds 1, less elsewhere), so no envelope is it and only continuous upper bounds exist. The per-axis product shipped
before under-read it (`tests/test_propagation.py` jumping_stream: n^-5/16 at dd690b8; on the ray depth = width/2 the
share that ray's own evaluation implies is 0). The built sweeps now read such a stream at a pre-fixed point
(`fixpoint.bounded`: the undecided group's threshold, in a final solve only; where the solve is refused or outgrows
the cap, the derivation's own streams, used only above the last iterate on a map checked monotone, its sweep checked
below them): sound by Knaster–Tarski and monotonicity in shares, stated (`built shares bounded`), maximality
unchecked. Not yet checked through the shipped ops (open). Task 131's Llama-MoE still caps in the upstream shares
`through - grad` (negating an envelope gradient: 34 monomials).

## 2026-11-12 — Engine credit counts only claims shown to cover the engine's reads; undeclared bounds no longer count

The formalisation map credits a claim (`rule` / `executor`: engine code computes from it and its Lean conclusion covers
that reading) only when its `bounds` are declared and no `Stated`, `conditional_on` or degenerate witness conditions it
(PR #210); current counts are in [the generated map](formalization_map.md). Most claims declare no bounds, so most
read claims earn no credit. Why: an undeclared claim was read as exact although nothing showed its conclusion covers
the inputs the engine reads it at. Two credited claims did not: `act_sigmoid_forward` and `act_softplus_forward`
proved their lower bounds for entrywise-bounded inputs only, while the rule reads exponent 0 for any input of RMS
exponent <= 0 (an RMS-1 input with a growing max entry). Both now also prove an RMS-only bound (Markov on the mean
square: fewer than half the entries exceed 2M + 1). A one-sided claim whose `terms_kind` declares its side is read as
that bound and keeps its credit. Follow-up (filed separately): derive from each claim's Lean statement whether it is
total (no domain hypotheses on its inputs). No coefficient changes.
On master's measurable certificates (#179) linear's forward readings and the contraction product law are discharged by
`measurable.independent_of_weight`, so a pretrained weight (no random draw) now keeps the product law stated (10
pretrained derivations). `act_hardsigmoid_forward` declares EXACT, conditional on its symmetric input law. `sde`'s
runtime claim reads equal its static reads over every schedule branch (`test_sde_computes_from_exactly_the_claims_it_reads_statically`).

## 2026-11-12 ? TP update cancellation and uncertainty states

PR #173 source review found that pruning cumulative updates before adding initialization could delete the entire
leading parameter value after cancellation. Explicit update accumulators now retain every supplied order until
combined with initialization (`test_initialization_cancellation_preserves_later_subwindow_updates`).
No shipped producer certified a numeric noise magnitude: the tape now tracks only Exact or named Unknown states,
including through softplus at its execution threshold. The nonlinear reader comparison uses HC3 studentization
and a conditional permutation null with an explicit cross-path exchangeability assumption; it establishes no
finite-width or particle remainder bound. Regressions were written; no runtime checks ran locally.

## 2026-11-12 — TP selector uncertainty needs more than first-order errors

Source review of PR #173 found three unsupported readings: squaring a sampled zero erased its uncertainty;
expand's repetitions within one growing axis were counted as independent samples; asymmetric dropout means
were judged with the independent, sign-symmetric null threshold. The tape now refuses product errors without
joint moments (`bilinear_noise_product_unproved`) and LLN contraction errors without a coordinate covariance
certificate (`sampled_contraction_covariance`). This includes ordinary independent LLN contractions: the tape
does not encode their certificate. A selector whose noise is not tracked is refused whatever the gap
(`select.UNTRACKED`; the per-pair `selector_noise_law_unproved` count was never reachable and is removed).
Deterministic regressions are in `tests/test_tp_selector_uncertainty.py`; no tests or measurements ran locally.

## 2026-11-12 — Particle-noise flags have no established calibration boundary

PR #173 review: 11/120 boundary calls at 128 particles per unit has upper-tail probability 0.038 under nominal 0.05;
neither that draw nor a larger particle count bounds the unidentified u/N^2 remainder or establishes the seed law.
The former 128-per-unit cutoff is removed. `compare` retains the diagnostic statistics and flags, but every flag
is `unresolved (particle_noise_uncalibrated: ...)`. Regressions: `test_particle_noise_calls_remain_unresolved_without_a_remainder_bound`
and `test_a_positive_limit_term_with_two_count_bias_is_not_certified_as_noise`. No new measurements were run locally.

## 2026-11-11 — The particle-noise test is anti-conservative at 64 per unit: its O(1/N^2) term

With the loss seeded over the logits' full series (p33) the boundary dropout row's level is 14 of 120 calls at 64 per
unit (nominal 0.05) and 11 of 120 at 128. `particle_t`'s E D carries (lam + 1 - 2 lam^2) u / N^2 = -27 u / N^2, not
identifiable from two counts (at the boundary E D is that term). On 200 + 200 held-out seeds at 64 per unit
u / N^2 = 4.9e-5 +- 2.7e-5 against w / N = 1.7e-3 (2.8%, against master's 0.6-1.8%): a t shift of about -0.9 residue-only
standard errors, falling like 1 / N. These measurements do not establish a supported domain; the former
128-per-unit cutoff was withdrawn on review (2026-11-12 entry above).
## 2026-11-13 — Copy-axis under-states removed: a broadcast bias, a fixed-head norm of copies, a contract of copies

Each read a sum over an axis its terms copy as CLT; each now derives its executed size:
- a random bias broadcast along a prefix axis (+½ vs +1.01): `Bias.lineage` gives it the copy axis;
- an rms norm over a fixed head of copies (+½ vs +1.0): the norm's "scaled" coupling no longer hides the repetition
  that "normed" (read only through a norm) does (`lineage.Coupling`);
- a `contract` over copies (0 vs +0.47): its odd test drops the sources every operand reads only as copies (or
  repeats of a fixed axis) along a growing contracted dim; over two such dims it is an upper bound (k_c · q_c2: 1 vs 0).
`expand` keeps copy and repeat axes; a repeat's sliced image is read as the whole entries it lies in
(`lineage.read_entries`), so unbound GQA heads of one group meet; an unbind keeps own pieces. Open: rope before a
fixed-head norm over-states a sum over heads (1 vs 0.5); a const-init bias on a dense input under-states (−½ vs 0); a
once-read random bias on an empty input is marked deterministic (todo). Derivation golden unchanged.

## 2026-11-12 — Stored gradient sums keep RBI everywhere: Theorem 1A discharges nothing
PR #208 review (r2): a parameter shared by two uses sums their transposed vectors in its stored gradient, and
Wᵀ(softmax(a) − softmax(−a)) cancels to Θ(n⁻²) against a CLT Θ(n⁻¹). Every stored gradient also sums batch and
positions, so W^T g of any transposed use reaches a sum: Theorem 1A's per-vector band discharges RBI at no use. The
per-use guard (`chronology`, the `transpose program bridge` premise) was removed from the engine and kept on
`cl-208-chronology` for task 129's sum lemma.
## 2026-11-12 — One weight along a prefix axis is a copy where its input correlates; the binary coherence verdict leaves open cases

y[h,m] = Σ_i W[m,i] x[h,i] with one W along h: Cov(y[h1,m], y[h2,m]) = σ² E⟨x_h1, x_h2⟩, so a sum over h is coherent
where x correlates along h. Master framed W over (h, m) and read it CLT (+½ instead of +1, executed: copies, a relu's
shared mean, a mix). `Linear.lineage` now makes h a copy axis of W where x's terms along h may correlate
(`provenance.summed_terms`).
Break-it, executed, still open (`tests/test_lineage.py` holds the fixed cases):
- under-stated on master and branch: `contract` over an axis both operands copy along (−1 vs −½: Contract reads parity
  only); an rms norm over a fixed head of copies (`coupled("scaled")` hides the repetition); a random bias broadcast
  along a prefix axis (no copy piece);
- over-stated by the branch (master right): a prefix axis only part of which correlates (the copy axis is decided for
  the whole axis); expand copies along h1 making W a copy along h2 (expand is a spread piece); a copy times an
  independent centred factor; relu means that cancel exactly (`zero_mean`'s parity heuristic);
- a sum over a copy axis and W's own axis together is C√B (truth 1.5): master under-stated it (+1); the branch
  over-states it (+2), the binary verdict's upper bound.

## 2026-11-12 — KDA's decay bottleneck takes μP's rules; Adam's ε leaves it lazy in the limit (open)

Task 133. Kimi Delta Attention's decay passes a fixed rank (f_down: width → r, f_up: r → heads·dk): the engine derives
the readout and input rules for them (init n^-1 / 1), equal to the same graph's head and embedding, not #174's cut
reading (n^-1/2, which applies to a reader past a frozen bottleneck). Against the TP limit the cut's f_down saturates the
decay at step 1 (h's change is built through f_down^T); the engine's rules agree on every forward row. Under Adam the
limit's delta rows of f_down, f_up and the decay sit n^-1/2 below the engine's at steps 1–3: their init gradients are
n^-1/2 below the trained ones that set ε, so the first steps are ε-damped and stay so (the LoRA class; SGD reports it
as `peak_sized_step`). ε at the init-time order agrees on every row (`tests/test_delta_mixers_gate.py`); stated (`eps-damped onset`).
At finite width with small ε that trap measures only −0.08 / −0.13; the decay chain's measured −0.3 to −0.4 at widths
16–64 (−0.15 at 64–256) is a finite-size miss of unidentified cause (`test_delta_mixers.py`).
Gated DeltaNet's per-head gate is hidden-class and agrees with the limit.
At fixed sequence both mixers pass module conformance and coord along width at the release levels; the ~0.4 shortfall
along a sequence tied to width does not reach that demo beyond the decay chain's finite-size miss above.

## 2026-11-12 — Along MoE granularity the routed sum's coherence moves no coefficient; dw·dv is not uncorrelated

Task 132. On the g-scaled MoE (N, k ∝ g, expert hidden ∝ 1/g; normalised sigmoid or softmax router, shared expert or
not, depth 1-2, Adam / SGD, init and training readings) reading every routed sum as sqrt(k) or every one aligned gives
the same inits and lrs: each expert's own maximal update sets them, not the routed sum; only the routed change row
moves. That row measures below the engine's 0 at CPU sizes (init -0.48 ± 0.01, 12 seeds, covered by the k ~ D
crossover; after 50 trained Adam steps -0.32 ± 0.02, 6 seeds, no crossover recorded at the training reading: open).
Reading the members' own changes times the weights' changes (dw_e dv_e) as sqrt(k) was refuted: on unnormalised
weights their cross-member correlation is O(1/D), so the effective count rises like 1 + c k / D (d_model 2: count
1.0 -> 3.0 over k = 2..64, slope 0.15 ± 0.01, 24 seeds; randomly signed terms read -0.007 ± 0.009) and along g (D
fixed) the term adds as k; it moved W_down's lr in 34 of 784 derivations. The aligned upper bound stays
(test_unnormalised_routed_product_is_not_uncorrelated). The "6 DeepSeek experts-axis misses" (#49, train 10) are 3-seed
mHC scalar-gate param rows whose set changes with the seeds (8 at seeds 1-3, 7 at 0-2); none fails the gate's se-aware
check.

## 2026-11-12 — Gaussian attention moments need a head bound; finite-window gates remain uncalibrated

P36's Gaussian comparison E o²/E v² ≍ m + λP requires lambda <= s_0 and head_dim > 32 s_0 eventually
(`results/pro_checks/p36_check.md`, section 3). Fixed scalar heads at score factor 100 can violate the predicted
N^-1 mean-square ratio through rare concentrated rows. `Gaussian score moment regime` now explicitly states this
unverified hypothesis on every overlap read; structure certifies the Gram, not the Gaussian remainder. The
bounded-score Lean theorem does not prove the Gaussian case.

The fixed-vocabulary Lean examples now encode the collision floor: m ≍ π, P ≍ max(π, 1/d), with a nonshrinking
common part even for shrinking scores. Their common-part hypotheses use effective count 1. The trained theorem's
stronger q_v / T base-point bound remains an explicit assumption, not a consequence for a fixed vocabulary.

All affected finite-window slope measurements are measurement-only: causal/window bias, the finite-window null
and operating-point rejection rates remain underived. The inherited 0.15 separation gates are withdrawn;
`Check` refuses gates on explicitly uncalibrated measurements. No coefficient agreement or separation is claimed.
The changed branch is gated exactly instead, on the executed output linearised about zero scores: T = d², weight
designs with the init's second moments and designed lookup tables give m, P = 1/d and E|attend(back(z), v)|² = λA|v|²
in closed form; vocab ~ d² separates P's 1/d rows floor from the collision chance, head_dim ~ d makes the
collision-capped common part set the read. The derived exponents match; the coherent read and an uncapped common part
fail. The output at Θ(1) scores is not executed: it rests on the stated score regime.

## 2026-11-12 — Exact polar has a rank-independent operator bound

PR #190 review, by inspection: ||P(M)||_op <= 1 for every rank, including zero, independently of momentum history.
An explicit per-primitive certificate restores the square nominal-full-rank operator bound, equal-transform grafts
and clipping only, at matching stored/use fans and no manifold or raw steps. Undeclared compositions refuse by
default; entry formulas confer no certificate. Coefficient/attainment conditions, decay, retraction and grown-map
near identity remain stated. Regression:
`test_exact_square_polar_operator_bound_needs_no_rank_premise` checks the emitted-lr rank-one step and histories.
This refines the blanket operator-premise retention below without restoring entry-based rank discharge.

## 2026-11-12 — Cached Gram roots refute entry-based rank discharge

PR #190 review, by inspection: quarter-power Kronecker with r = sqrt(n) and cached roots maps a flat rank-r
gradient followed by a flat rank-one gradient (both Frobenius norm g n) to Q2 = sqrt(r/2) u v^T at damping
eps = (g n)^2/r. Its entry RMS is attained, but the emitted step exceeds the counted-rank budget by sqrt(r/2).
Removed the entry-based discharge entirely, including its rank probes and descriptor premise deletion. All flat
readings retain their counted-rank and spectrum premises; even exact polar loses the assumption-free shortcut.
Graph-read ranks and rank-one/aligned readings keep their existing scope. Regression:
`test_cached_quarter_power_roots_keep_the_capped_rank_premise` executes both gradients through `torch_ops.linear`
and `EngineOptimizer`. This supersedes the earlier probe guard below.

## 2026-11-12 — Rank probes must reduce the counted rank

PR #190 review, by inspection: at resolved block fans a^(1/10), the cap a^(1/3)b^(1/5) leaves the counted rank
unchanged. Equality of the entry readings then gave no evidence for dropping `full_rank_gradient`. Exact polar
with actual-RMS matching on a rank-one gradient has operator scale mu n, exceeding the full-rank budget mu sqrt(n).
`pins_flat_rank` now requires a provably lower counted rank before comparing entries; it tries another accepted
probe or retains the premise. Superseded by the cached-Gram-roots entry above (probes removed);
`test_rank_retention_is_independent_of_axis_names_and_entry_normalization` keeps the premise at these fans.


## 2026-11-12 — The desiderata are never derived: four break-it rounds refuted the absorbed-change reading

Task 110. Recording non-lazy tensors / nondegenerate reads derived rested on `absorption` knowing every change an op
ignores. Each break-it round found more (a key bias under softmax; a gate, gain or per-head gain a norm absorbs; shifts
into a feature or group softmax; lerp of equal operands; attend over key-constant values), each measured still at
float32 rounding while recorded derived, one with a wrong scores factor (n^-1). Both are now stated wherever they
apply, every member named open where none is shown; failures stay FAILED.

## 2026-11-12 — A feature sum over a shared source reads coherent and states it; lineage follows the executed axes

A sum whose entries read one source at several coordinates has unknown pair covariance: a broadcast drawn b over n
gives n + n² (coherent, attained), a shared b times an independent zero-mean V gives 2n (CLT). The coherent reading
is a Cauchy-Schwarz upper bound in both, so it is kept and stated (`feature-reduction init mean`, upper_only), sharing
along only some of several reduced axes included. Refusing every shared source (a P39 review round) dropped 52
suite tests, most through false sharing: lineage now carries a broadcast (`expand`, a bias) along its own axes, a
table read at fixed rows as a gathered frame (`Frame.gathered`), a position selection unchanged, and an order or physical shape as the
feature bijection its executed links give.

## 2026-11-11 — A lookup's overlap is max(vocab^-1/2, d^-1/2): a fixed vocabulary keeps the values' scale

Break-it pass on #205. The lookup branch read P^½ = d^-½, ignoring the ids: one-hot ids share an id with chance
π ≥ 1/vocab, so P ≥ max(π, 1/d) (p36 3(b)). Raw torch at vocab 8: rms(attn)/rms(v) 0.50, 0.48, 0.48 at d = 32, 128,
512 against the old read 0.18, 0.09, 0.04. Now P^½ = max(vocab^-½, d^-½) (`LookupLaw.collision`, None where unordered):
`attention_block`'s fixed vocabulary reads Θ(1). The same collision floors m at π, even with shrinking scores.
Also refused now: ids with an unconsumed slot axis (repeated rows, P = Θ(1)) and norms over batch or positions.
The 4096-id measurements (V ≫ d) are uncalibrated; on the joint ray they sit near the d^-½ pre-asymptote,
so those tests grow the vocab.

## 2026-11-11 — The P36 overlap: per contracted Gram, at corresponding positions; one joint read unresolved

Review of #205. P is the Gram over the coordinates the q, k, v maps contract (heads kept apart: d^-1/2, not
(heads·d)^-1/2), the norm over exactly those; q, k, v must read H at the same positions (keys with batch and
position swapped meet the values nowhere). Paired slope differences to the own-values control are uncalibrated:
shared finite-window bias cancellation is underived. Token ids measured -0.02 ± 0.02; normed 2-feature dense
inputs +0.12 ± 0.03 (held-out +0.13 ± 0.03). These establish no agreement; the operating-point null remains open.

## 2026-11-11 — Three readings were unstated: copy sums, fixed-fan-out readouts, Gaussian gradient laws

Task 123's break-it passes. Three readings rested on no Stated (RBI stated upstream had hidden them): a sum over
copies read as a CLT sum at init (identical copies, x -> expand -> tanh -> quadratic loss: K^2 s^2, not K s^2; derived
coherent since, 2026-11-15), a
fixed-fan-out readout's W^T g (no Stated at all; a repeated gather cancels it, ratio ~ 1/n), and step constants
reading a formed gradient as a Gaussian law. Now stated at every use: `uncorrelated copy gradients`, RBI at any
fan-out, `gaussian backward law`.

## 2026-11-11 — Theorem 1A bounds per-vector norms, not sums

Task 123. Lean `event_program`: iid Gaussian sources read by counted `Ops.linear`/`Ops.linearT` uses,
inputs any measurable function of earlier outputs (norms, moments, the loss gradient), each certified source used
forward first: every transposed vector has (1-eps) rho Q <= R <= (1+rho+eps) rho Q with probability >= 1-delta once
u >= cap, |Wc| 4 9^cap e^-u <= delta and u/d <= eps^2/(64(1+rho)) (P51: 1024). Five break-it passes: the band bounds each vector's norm only. Sums of
transposed vectors (copies by expand or mix, conv folds, two uses of one source meeting at a fan-in, a repeated gather)
add their Z-dot parts (along W's input) coherently or cancel them (ratios ~ copies, ~ 1/n); a scalar gain's gradient
<h, W^T g> reads the Z-dot direction (n, not n^1/2). Every stored parameter gradient also sums over batch/positions, so
all keep the statement until the sum bound (P51 4.5 / 1B) is in Lean (PR #208 correction, 2026-11-12).

## 2026-11-11 — The norm backward is conditional at init: parity certificates are unsound through contractions

P39 gated `rms_norm_backward_lower_init` / `l2_norm_backward_lower_init` per norm by a flip certificate (u x odd under a
zero-mean draw's slice reaching the reduced dim coordinate-wise). Three re-reviews broke it: a gain's forward parity
dropped its draw (x = relu(W h) g, share → 1/π); a bias read once flips with W only globally, not per slice (share
b²/(b² + ms(W h))); and a contraction over a growing dim keeps no parity, though it carries dependence along an
untouched dim (x = (|a|²/n) w read by n⁻² w: u ∥ x, the l2 VJP keeps (ε/(S + ε))² = Θ(n⁻²) of the certified bound).
Init parities are a limit bookkeeping, not an exact symmetry, so every norm backward term now reads `conditional` on
the stated `bounded radial share` (basis: the exact-in-exponent `{kind}_norm_backward`, never the 1/n init constant;
the witness violates the share) and the certificate, its hooks and `zero-mean init draws` are gone. A drawn gain's sign
parity (`param_parity`, added for the certificate) is reverted too: a broadcast draw also needs its sharing tracked, and
the sweep lost it through a norm over a fixed group and through linear maps (review r4/r5: four false CLT verdicts). A
drawn parameter again adds no parity, so a sum over a per-coordinate drawn gain reads coherent (an overestimate). Kept:
a drawn bias's entries in the lineage, spread where broadcast: sum_i (W x)_i + n b was read CLT before P39 too. Open:
the coefficient certificates and first-step constant still read the uncorrelated kept fraction 1 − r(2 − r)/n.

## 2026-11-11 — A lookup's overlap is max(vocab^-1/2, d^-1/2): a fixed vocabulary keeps the values' scale

Break-it pass on #205. The lookup branch read P^½ = d^-½, ignoring the ids: one-hot ids share an id with chance
π ≥ 1/vocab, so P ≥ max(π, 1/d) (p36 3(b)). Raw torch at vocab 8: rms(attn)/rms(v) 0.50, 0.48, 0.48 at d = 32, 128,
512 against the old read 0.18, 0.09, 0.04. Now P^½ = max(vocab^-½, d^-½) (`LookupLaw.collision`, None where unordered):
`attention_block`'s fixed vocabulary reads Θ(1). The same collision floors m at π, even with shrinking scores.
Also refused now: ids with an unconsumed slot axis (repeated rows, P = Θ(1)) and norms over batch or positions.
The 4096-id measurements (V ≫ d) are uncalibrated; on the joint ray they sit near the d^-½ pre-asymptote,
so those tests grow the vocab.

## 2026-11-11 — The P36 overlap: per contracted Gram, at corresponding positions; one joint read unresolved

Review of #205. P is the Gram over the coordinates the q, k, v maps contract (heads kept apart: d^-1/2, not
(heads·d)^-1/2), the norm over exactly those; q, k, v must read H at the same positions (keys with batch and
position swapped meet the values nowhere). Paired slope differences to the own-values control are uncalibrated:
shared finite-window bias cancellation is underived. Token ids measured -0.02 ± 0.02; normed 2-feature dense
inputs +0.12 ± 0.03 (held-out +0.13 ± 0.03). These establish no agreement; the operating-point null remains open.

## 2026-11-10 — The Lean ordered sandwich reaches no engine graph

Task 121. `transpose_sandwich_limit` proves P39's ordered sandwich on VardimReal's limit row map, at finite width too,
for a moment-free pseudo-Lipschitz program whose classes all grow. Every graph fails it at the loss: a fixed-size loss
input is a moment read whose gradient feeds back (ratio 0), a growing one has no gradient the IR gives. So random
backward independence stays stated on all 195 models (1867 uses), as do the trained reading (P48 §6.4, 2/5) and the
radial share (P51 Theorem 1B unformalised). P51's tied embedding/unembedding (T, Tᵀ, T, Tᵀ: ratios 5/2, 14/5 above the
ordered end 2) and P39's alternation (2/terms) are executed controls (`tests/test_backward_chronology.py`). The
route to the engine is a separate GenX route (task 123): P51 (gpt-6-pro, refereed, unverified until formalised) Theorem 1A, whose §1.1 allows
moment reads and claims finite-width coverage of the loss end and norms.

## 2026-11-10 — A transposed use's Z-dot term can exceed its CLT term and, out of order, cancel it

P39 (reconciled): under per-matrix ordering (every forward use of W0 before every transposed one) a transposed use has
E Z² = ρQ + ρ²P, 0 ≤ P ≤ Q, so its mean square is within [1, 1 + ρ] of the CLT size (ρ = fan_out / fan_in); in any
order within [(1 − √ρ)₊², (1 + √ρ)²] (P39, unverified; its sharpness claim untested). `RANDOM_BACKWARD_INDEPENDENCE` said the Z-dot term neither exceeds
nor cancels the CLT term and was proved only for single use: the ordered upper end has it exceed the CLT term for ρ > 1,
and a square W used transposed in the forward pass (a tied use) then forward, loss |h − c|²/2, cancels it to 1/2 at
c = 2 (5/2 at c = 0). Executed (32 draws, width 512): 3.014 vs the exact finite-width mean 1 + ρ − 1/n = 2.998 at ρ = 2; 0.506 vs 1/2; 2.510 vs 5/2
(`tests/test_transpose_bounds.py`). The statement is corrected; Lean proves the ordered algebraic core
(`transpose_sandwich`; `transpose_unordered` is the triangle inequality), not the limit row map's form, so nothing is
discharged.

## 2026-11-10 — A norm's output gradient at init can have a Theta(1) radial share, not 1 over n

P39: y feeding a fixed set of matrices each used forward before transposed has radial share s ≤ 1 − Π_w (1 + ρ_w)⁻¹,
attained in the measured examples (one square consumer 1/2, two 3/4; a cubic loss on A y, whose backward h² is built from the output but has
E[ξ h²] = 0, keeps it ~1/n); the sum bound R/(1 + R) needs every consumer's forward directions independent of every
consumer's transpose Gaussians. `claims.norm` said "init: ~1/n" and `rms_norm_backward_lower_init` gave u = W^T δ as
its uncorrelated example even when δ is built from W y. Executed RMSNorm (32 draws, width 512): share 0.495 / 0.746
against 1/2 / 3/4 (sum bound 2/3 rejected), the norm backward keeping 0.505 / 0.254 of its bound against 1 − 1/n. The
exponent reading stands (the gap Π_w (1 + ρ_w)⁻¹ is Θ(1) for fixed consumers); the statements are corrected and
`radial_share_bound` proves the Hilbert-space core. (The per-norm attainment gate added here was withdrawn on
2026-11-11: the norm backward is conditional on its stated share at init.)

## 2026-11-10 — A nonzero Z-dot coefficient does not make the limit non-Gaussian

Several limit claims (`netsor_transpose_master_theorem`, `netsor_general_master_theorem`, the block, pre-norm and
residual limits) said the limit is not jointly Gaussian when a Ż coefficient is nonzero. P39's upper-equality witness
has Z₁ = ρ + √ρ ξ₁ with a nonzero correction and jointly Gaussian rows. Now "in general not jointly Gaussian". The
engine does not assert P39's other refuted reading (an unregularised RMS frozen at a zero limiting denominator): its
norm limits exclude ε = 0 with ms* = 0.


## 2026-11-10 — Two unsound discharges: a fixed member count under a biased selection, and slices without spread energy

Codex review of #179 (and of #167, independently). (1) Over a fixed member count the spread-routing bracket
s_max / RMS(scores) >= 1 needs the selected maximum to be the global one: under a selection bias, scores (1/n, 1/n, 1)
with bias (2, 2, 0) select S = 2/n and the normalised route's score gradient grows as n (5, 50, 500 at n = 10, 100,
1000, executed); signed scores rank a small top the same way. It is now dropped only for an unbiased selection of
scores with a derived nonnegative floor. (2) A growing count of slice flips does not spread the energy: a random gain
on a one-hot position input is one draw, and hardswish of it is all zero with probability Phi(-3) at every width. The
symmetry certificate now needs entries alike in law along the sliced axis (a linear map's rows). Re-review: a
nonnegative floor does not give S > 0 (and, found by the break-it pass, a positive floor alone does not bound the
ratio: sigmoid(tanh) + relu(u) with u growing sharpens the weights, so the scores must also be capped) (relu scores of two members, both selected, are both 0 with probability 1/4,
measured 0.248; the executed route returns NaN), so the bracket needs a floor at a positive constant; and a shared
parameter's value covers every use that can draw a storage copy (its first use, and, the depths unknown, every use in
a repeated block: a deeper stream draws further layers), checked against GraphModel.initial_params at 1-3 blocks per
stream: copies of differing laws are an atom but no flip. Count 6696 → 6698: Mixtral and Qwen3-MoE's
softmax routers have no constant floor.

## 2026-11-09 — A dependence analysis discharges 0.56 assumptions per model, not the estimated 1.1–1.25

Task 113, `tools/assumption_reach.py` over 195 models. Symmetric activation input 123 → 13 models (110 instances; the
rest read pretrained weights, a fused gate/up split by a reshape, or a random bias). Not dischargeable from init facts:
uncorrelated selected members (22) and LayerNorm uncorrelated coordinates (7) are also read at trained scale (the
route's forward sum and flip, LayerNorm's mean accumulation), and the LayerNorm inputs are residual streams or group /
batch statistics anyway. Vanishing Z-dot stays at 26: every remaining use reads a tied, depth-tied or pretrained
weight. Symmetry must hold entry by entry along a growing axis: a flip reaching an activation through a scalar (s = w·x
gating a nonnegative h) leaves the width average conditional on s, which the pairing bound does not cover.
## 2026-11-11 — A Muon router is refused at every reading; a mean-zero write through a per-layer buffer is stated

Task 110 break-it. The unsplit-router refusal fired only at the init reading on member-private values: at the training
reading (the weights' change summed aligned over k) or with values through an identity activation, Muon's router-only
routed change along N still measured N^0.44 (32 seeds) above the reading's ceiling 0.32; Adam 0.05 conforms. It now
fires at every reading wherever the selection is not fixed. A write odd in its block's own draw but computed from a
per-layer buffer was read mean zero (√L) with nothing stated; a buffer set from the block's weights (sign of W_l's first
column) adds coherently (slope +0.48 at L = 16–256). Such writes now state `writes mean zero over depth`.

## 2026-11-11 — A refused desideratum reading a held divisor is met from a lower start

Task 117. `attention_block` (Adam, independent activations, value_independence 1/2) with embed (init seq^-1/2), W_o
(n^-1/2) and ln_f's gain frozen has two fixed points. From res's read 1, ln_f's non-lazy bound asks res's change
seq^-1/4 to reach 1: stability refuses the desiderata on seq and the order's point stays (W_v n^-1/2, res 1). From
res = seq^-1/4 they hold (W_v seq^-1/4 n^-1/2, res seq^-1/4), every desideratum met. `frozen_reads.greatest` had
certified the rows and dropped the statement; the refused conflict was outside it. Now a refused solve keeps the
statement unless its named conflict pins only given inits and each of its desiderata is a formal one that tightens
as a read falls (`stays_refused`). Stated where the conflict pins per-axis inits a lower read moves: `moe_block` and
`readout_into_stack` (Adam, nGPT, ...; the same rules). Executed: merge's forward under the two rules differs by
exactly seq^-1/4 (`tests/test_frozen_reads.py`). Within the certified class (rows and, where a desiderata solve was
refused, its conflict monotone in the reads) no such pair exists: lower reads only tighten the rows and the conflict.

## 2026-11-11 — p29–p35 triage: two silent tp bugs, the rest stated-assumption fixes

gpt-6-pro's unverified p29–p35, verdicts checked on the shipped code (task 106; repros in the PRs). Status:

- **B, #173 pending (p33):** the TP limit seeds the loss with order-0 logits only, so a balanced-target trained
  reader keeps slope 1 where `TRAINED_READER_TRANSCRIPT` proves 1 − (η_u+η_v)g·ℓ''(0), and damping-free Adam gives an
  r^-1/2 Gaussian where execution is r^0 (Thm 5.2). Per-matrix parity leaves a shared-matrix pair's Monte-Carlo mean
  (variance 2 + 1/d, Thm 3); its refusal and moment proof are pending too.
- **B, #163 pending (p34):** unseen one-hot rows and never-selected router rows carry an r^0 Monte-Carlo mean;
  the limit's top-k orders ties by it. Noise-decided selections and ordered-scales top-k are pending.
- **C, #160 pending (p29):** `COHERENT_AVERAGE`'s mechanism (E[(q·k_s)v_s] is 0; coherence is the across-position
  fourth moment, for independent random maps only), `UNCORRELATED_SCORES` where the position Gram is Θ(1), and
  position sums cancelling under every optimizer (11A). #220 uses P52/P53 to refine the delta-rule memory statements;
  it does not close #160's diffuse-read and per-use work.
- **C, #162 (p30):** trained keys can lengthen memory (Thm 10). The erasure horizon reads the state cap (any keys,
  energy only); the decay horizon reads the decay weights, proved for either erase flag and a per-channel decay (over
  the reals; not a float32 bound at the 2^-24 cap). #220 uses P54's init memory law, not a trained-key lower bound.
- **C, #163 (p34):** the default router's coarse margin is surely 0 (Thm 8, only where the graph keeps unselected rows
  at init); two-scale selection is stated beside boundary avoidance, its replacement recorded failed until Thm 8 is in
  Lean.
- **C, #157 shipped (p35):** no balancer establishes balanced exposure (Thms 1–2).
- **C, #158 shipped (p32):** stream transport remains stated along executed streams; see its own entry.

A: p31 (init transport tight at fixed n), the delta-rule state cap for any keys (p30 Thm 8), γ = Θ(1) bias steps (p35).

## 2026-11-11 — LayerNorm's backward was read as attained through an RMS claim that does not cover centring

The norm rule read LayerNorm's (BatchNorm's, GroupNorm's) backward through `rms_norm_backward` and its init lower
bound, while centring also annihilates a cotangent constant over the entries: executed, |dx| / (|u| / RMS_c) is at
rounding level for that cotangent at d = 64..1024, and master stated nothing covering it. Now `layer_norm_backward`
(Lean, on `Ops.layernormVjp`) and the stated `bounded centred share`. Every norm backward's init attainment is
`conditional` on its stated share (no graph check establishes the uncorrelated cotangent the lower bounds need), and
needs ≥ 3 entries; no coefficient changes. Break-it and review: a gain zero at init cut the gradient the engine read as
live (fixed: a structural zero that never changes; learned, selections included: now refused). Tests: tests/test_centred_norm_backward.py, tests/test_norm_zero_gain.py.
## 2026-11-10 — The held reads' fixed point is exact only on the axes after coupled rules

Task 117. `readout_into_stack(final_norm=True)` (Adam, Muon, HyperP, nGPT) reads mid.res at outer^-1/2 while the
coupled rules give min(1, inner^1/2 outer^-1/2): equal on each axis, larger inside the cone; the stated fixed point
names it. Caveat of `frozen_reads.greatest`: the returned point is the greatest fixed point only under the final
solve's other pins (stream lowering, exchange and symmetric rows, coupled rules); lower ones can exist.

## 2026-11-10 — tied_roundtrip's R init is 1 since #142

R reads a = Wᵀc ~ n^-1/2, so init 1 keeps z3 = Σ R a Θ(1) (before #142 it was n^-1/2); W's rules are unchanged. The frozen posthoc data is updated.

## 2026-11-10 — Attention reads its score-value covariance, m + lambda P, exponents only

Task 105 (gpt-6-pro p36, checked: `results/pro_checks/p36_check.md`). Over one exactly normed input of fresh Gaussian
q, k, v maps, lambda <= s_0 and head_dim > 32 s_0 eventually, E o²/E v² ≍ m + λP, m = wᵀCw, P = wᵀ(C∘C)w.
Lean covers the linearised moment and an exact upper bound under bounded scores and remainder domination;
the Gaussian comparison is cited under the stated head bound. Through a normed d-wide lookup m ≍ π, P ≍ max(π, 1/d),
so β is a stated data law. `attend` reads exponents only (constants too loose: at ζ = 0 the output is no function of
(m, P)); elsewhere the coherent read and its issue stay.

Open: below the crossover T^-β ≍ var(scores)·P (undetermined constant) measurement falls under the read, unreported:
4096 ids, d = 32, seq 64..1024 derived 0, measured -0.219 ± 0.010; β = ½, d = 64 -0.193 ± 0.006 (strict xfail); joint
ray -0.370 vs -½; unnormed dense keeps its issue (-0.384).

## 2026-11-10 — Independent gradients hold the decay radius only when centred

Review of P46. `weight_decay_equilibrium` claimed K_a = Theta(1) for W-independent i.i.d. gradients through a
fixed-beta filter; a mean mu adds the lag-independent rho = mu^2 / E g^2, so {0, 2} under SGD (beta1 = 0) gives
K_a = 1/(1-a), exact on the shipped step (`test_iid_gradients_hold_the_radius_only_when_centred`). Restricted to mean
zero gradients; `decay_correlation_factor` (white input) already assumed it and now says so.

## 2026-11-10 — Centring does not make Adam's susceptibility positive: a centred three-point law makes it negative

P47 5(a). X in {1, 10, -1000}, p ~ (8990, 1001, 19), betas (1/5, 1e-5), eps 1e-3: J < -2/25 (executed: -0.0823).
Positive under sign symmetry or equal betas. `CENTRED_RESPONSE_SUSCEPTIBILITY`, `NONDEGENERATE_INNOVATIONS` corrected.

## 2026-11-10 — Sign's susceptibility exists iff the filtered state's law has a positive density at zero

P47 5(b)-(c). R(r) = 1 - F(-r) - F(-r-): an atom at 0 makes R jump, a gap (Rademacher under Lion's argument at beta1 <
1/2) makes it flat, a singular law has no universal exponent; a lattice batch mean recovers the Gaussian slope once
B/sqrt(D) -> inf. Both failures reproduced on executed Lion; `SIGN_SUSCEPTIBILITY` reads Gaussian laws only.

## 2026-11-10 — A readout's homogeneity does not fix its response degree

P47 4. cos(3 arg x) of a 2-d Gaussian state is centred and degree 0 with a cubic response. `CENTRED_RESPONSE_LAW` is
now conditional exponent algebra.

## 2026-11-10 — Fixed-memory and fast-state limits carry a nonzero Poisson-corrector drift

P47 3(b), (C). F = 0, Rademacher noise of scale 2 + tanh theta, fixed Adam at betas (1/2, 1/2), e = 1, lr sqrt(h):
drift B(0) = -8/243 per unit time although each frozen step is centred (executed: within 1e-4). Uniform fourth moments
do not make J, Gamma converge across scales. Fast-state diffusion is proved on paper only for Gaussian fast sign
(constant force and covariance), bounded-force Rademacher fast Adam (P47 4), and Rademacher Adam under a moving noise
scale on one clock (B/D)^a: a < 1/4 in P47 (FV), every 0 < a < 1 in external answer P47 item 2; general fast Adam
fails (skewed noise escapes, item 3). That the exponents stand (B bounded, zero allowed) is assumed.

## 2026-11-10 — A run-clock tail carrying the filter's DC gain blocks a parameter-only diffusion

P47 4. Lion with 1 - b1 = c1 h^p1 (p1 < 1/2), 1 - b2 = c2 h has v = 2 p1 < 1, yet d theta = -(c/c1) sqrt(2/pi) M dt
with M an OU on the run's clock. `schedule` now refuses any fast readout whose DC gain rides a tail as slow as the run
(previously lr = (B/D)^(1/2 + p1)); beyond that proved case (p2 > 1, other filters) the refusal is for an unproved
limit, not a refuted one.

## 2026-11-10 — A converging Adam run can have a divergent terminal eighth moment

P47 7. zeta = 0 w.p. 1/2 else Pareto(5) +-Y, betas (0.9, 0.1), e = 1: E theta_K^8 >= C K^-4 6.8^K on the executed
steps. `OPTIMUM_TRANSFER` now requires uniformly integrable losses, an identified minimiser and a tuning tolerance.
The optimum's slope between K1 < K2 is then within (d1 + d2)/log(K2/K1) of alpha, d_i = sqrt((2 eps_Ki + delta_Ki)/m);
a local lower bound alone does not locate the global minimiser, and a sharpness ratio does not certify the hypotheses.

## 2026-11-10 — Slow and hybrid limits read the second moment over its bias correction

P47 1-2. Hybrid's denominator is sqrt(V/g2(t)) + e (executed divisor sigma + e from step one under constant-magnitude
noise); slow Adam's limit includes its entrance and e = 0 with 0/0 = 0; slow sign's holds under moving Lipschitz
covariance with Sigma_ii >= lambda > 0 (external answer P47 item 1). Slow limit: d theta = -c (M/g1)/(sqrt(V/g2) + e)
dt - l theta dt, dM = c1 (F - M) dt + c1 Sigma^1/2 dW, dV = c2 (diag Sigma - V) dt, g_i = 1 - exp(-c_i t), M0 = V0 =
0; sign replaces the drift by -c sign(M) dt.

## 2026-11-10 — Step RMS, step diffusion and the beta clock are readings, not identities

P47 6(d)-(e). State RMS does not substitute into a nonlinear readout; a sign step's pathwise innovation derivative
vanishes while its statistical response does not; the EMA lifetime weight is exp(c1 t) log((1 - e^-c1)/(1 - e^-c1 t)).
The two clock renderings differ by O(h^(2a)) in beta and O(h^a) in kernel l1, but no nonlinear weak-error rate is
established, a clock constant can survive at a < 1 (P47 (FV)), and a Borel homogeneous readout gets different limits
under them (external answer P47 item 4). Exact: E|d theta + lr lambda theta|^2 = lr^2 E|u|^2 and, for a frozen mean
through a linear filter, E m^2 = mean^2 + sigma^2 sum a^2. A fixed-memory corrector drift moves the mean, not the step
RMS. No single theorem covers every memory class and readout (`ISO_HORIZON`): slow and hybrid Adam on paper, fast
clocks in subclasses.

## 2026-11-10 — Decay equilibrium's K_a = Theta(1) holds for tangent linear momentum, not for unbiased noise or sign steps

P46 (reconciled). `DECAY_EQUILIBRIUM`'s <W_t,u_t> = 0 is narrowed to K_a = Theta(1) (equivalently c_eff = O(sqrt(1-a))),
which frozen, alternating and biased-sign updates break: K_a in [(1-a)/(1+a), (1+a)/(1-a)], both ends attained, and the
unbiased-noise sign teacher gives K_a = (N+1)/2 through the shipped Lion step (`decay_coherence_certificate`). Proved
for an unweighted one-pole linear step on an exactly scale-invariant weight (`decay_tangent_momentum`, discharged per
use as `DECAY_EQUILIBRIUM_TANGENT`); the executed heavy ball's K equals `decay_correlation_factor`'s: one correction.

## 2026-11-10 — Adam's worst-case step is clock-uniform only on stable beta pairs; AdEMAMix's defaults are unbounded

P45 (reconciled); the Lean claims `adam_clock_bound` and `ademamix_slow_moment` hold the bounds and the refutations, and
`tests/test_adam_clock_bound.py` runs each on the executed step. Adam's worst case is bounded over t iff b1² < b2; the
first-posed C0 box and monotone warmups to safe targets admit unbounded steps; on one clock with κ ≤ 1 the step is ≤ κ^-½.
AdEMAMix's slow term needs β3² < β2, which the paper's defaults break; its α/β3 warmups do not restore uniformity in T
(R6, tested numerically only). Executed Adam bounds also retain `representable second moment`: a base-betas eps
floor misses underflow after clock transfer (R8: bf16, base betas (0.5, 0.75), eps 2^-60, gaps scaled by 2^-40,
g = 2^-49 gives step 2048 > sqrt(2)). The numerical premise is stated at rendered betas, eps and state dtype.
## 2026-11-10 — A fixed offset or scalar scale on the scores kept the key bias live

TP reference sweep. `completep_transformer`'s key bias has an exactly zero gradient (q . b_k is constant along the keys),
but its ALiBi `offset` between the scores and the softmax passed no invariance, so the engine stepped b_k (SGD lr L n^2)
where the TP limit's update is exactly 0 (one `real` row, now gone). `Offset` now passes every shift (identity
Jacobian). `Scale` passed a position shift through any table, unsound for one varying over positions ((k + b) c_j: b's
shift varies along the keys; a bias froze that trains); it now passes it only for a table the same at every position, and
a key shift for a scalar factor. b_k is frozen under SGD, Adam and Muon. CompleteP's Table 1 gives b_k a learning rate
that never acts: now a recorded disagreement at alpha = 1/2 and 1 (`tests/references.py`, engine None), which also
fixes the traced fixture's two b_k failures on master.

## 2026-11-10 — The series window is per coordinate: a coordinate zero at the top order keeps its own leading terms

TP limit (gap G2). `Series.prune` dropped every order more than `WINDOW` below the series' overall leading order, so a
coordinate exactly zero at the top order lost its own leading terms (fixed-axis prefix products: row j first appears at
order -j). The window now runs below each coordinate's own leading order (exactly: deeper orders are zeroed per
coordinate). An unrepresented CLT refuses where it is nonzero inside any coordinate's kept window or on a coordinate the
series is zero on (`Series.reaches`), not only inside the leading one: the SGD LoRA stack's trained tokens / stream
gradients are now refused (a coordinate first at r^-3/2 reaches W_up_A's r^-2 CLT).

## 2026-11-10 — Trained attention at the critical keys rate concentrates after three updates; score convergence for every fixed T

P49 (gpt-6-pro; referee: 14 correct, one gap repaired by sigma_0 = 1),
folded into `SPREAD_ATTENTION`.
- **Refuted: spread at the critical rate for all T.** beta = 2/3 (keys^-1/3 at the sum loss, which normalises the
  two-step scores), equicorrelated tokens (rho = 1/2), squared targets equal to 1 (zero targets keep the trajectory
  at 0), eta = 1/100. In the deterministic limit the third update's simultaneous query/key cross term gives the last
  row a nonconstant score profile of scale keys^(59/3), so K_eff / keys -> 0 and keys P_max -> infinity on every row
  p + 1 >= delta keys (fixed 0 < delta <= 1), while those rows spread through t = 2. At finite width, for every
  T >= 3, the final executed row concentrates in probability along keys = n^(3 / (8 zeta_T)), where the scores converge.
  The engine stated no such discharge; the keys^-1/3 normalisation (P42) holds for two steps only.
  Tests: the shipped plain SGD (momentum off: the engine's SGD executes heavy-ball at base_betas[0], which the first
  harness left at 0.9) resolves the limit's third update at width 8192 (paired increment: present, its sign; its
  coefficient only to 1.04 +- 0.18, so not x0.8 vs x1.25), and at S = 8, theta = 1.6 its final row's K_eff drops after the third update,
  not the second, on every seed: a finite-size drop, not an executed refutation of asymptotic spread.
- **Comparison theorem for every fixed T.** At beta = 2/3, over realizable normalised Grams (PSD, unit diagonal,
  rank <= width) and losses with |l'(0)| <= 1 and a common Lipschitz constant L on l', the scores' error after T
  steps is O_P((1 + theta)^zeta_T sqrt(log(S + 1) / n)) in probability under P49's (57), theta = eta keys^(2/3),
  zeta_T = (15 (5^T - 1) - 8 T^2 - 52 T + 16) / 16 (zeta_2 = 15; P42's e_2 = 146 stays for other beta), so
  gamma < 3 / (4 zeta_T) suffices, without the log for boundedly many distinct tokens. A theorem over the whole loss
  class needs both: l_S(f) = -e^S f (L = 0) has unbounded steps, and P42's explosive-curvature losses need the common
  L. Sufficient only: antipodal tokens
  fail from gamma >= 3 / (4 T); the sharp thresholds stay open.
- **Not discharged:** repeated-key spread and the one-token case need token facts the graph does not decide.
Tests: tests/test_spread_attention.py. Lean: `softmax_score_comparison`, `softmax_concentration`.

## 2026-11-10 — Spread attention's derivative needs an exact noncancellation condition; uniformly over realizable Grams, one-step convergence over keys <= width^gamma holds iff gamma < 1/(2 beta)

P42's open-item answers (external answer P42; referee: no WRONG or GAP), folded into `SPREAD_ATTENTION`.
- **Noncancellation.** With every weight in [a/k, b/k], a/k |v - mean v| <= |J v| <= b/k |v - mean v|, so the
  two-sided derivative needs |v - mean v| >= eps |v| exactly. Spread does not give it (constant v), nor does
  repeated-key spread replace the weight bounds (two types: ratio 4 delta (1 - delta)). Replaces the old clause.
- **Premise.** K_eff = Theta(keys) supports only the aggregate reading; the per-entry derivative v - keys (softmax,
  sink_softmax rules) needs every weight in [a/keys, b/keys] (p_1 = keys^-1/2, the rest uniform: K_eff ~ keys / 2,
  |J e_1| ~ keys^-1/2). `SPREAD_ATTENTION` tied v - keys to K_eff; it now names these bounds.
- **Uniform convergence.** For beta > 0 (the averaged-loss score rate, 1 at the derived rate), after T = 1 SGD step
  the fixed-keys limits hold uniformly over realizable normalised Grams and over losses with |l'(0)| <= 1 and
  a common Lipschitz constant L on l', over keys <= width^gamma, iff gamma < 1/(2 beta), the boundary excluded
  (antipodal tokens). Sharp over that class, not for each model; beta <= 0 is not covered. For T >= 2 only
  gamma < 1/(2 beta e_T) is proved, with e_T = T + (8T+2)(7^T-1)/6 (e_2 = 146).
- **Conditional tail, refuted:** two steps at the equicorrelated critical rate give conditional score variance
  Omega(S/n), not polylog(n)/n (not stated by the engine).

## 2026-11-10 — No lr exponent along the keys holds for every token Gram and loss; Gaussian scores spread without C / keys

P42 (external comparison P42) against the engine's attention readings over a growing key count.
- **Score rate (F1-F2).** One causal head on frozen tokens, two SGD steps, sum loss: at the engine's derived lr
  (keys^0 on every weight) equicorrelated tokens move the scores Theta(1) under a linear loss and Theta(keys) under
  squared targets (keys^-1/3 normalises them); orthogonal tokens need keys^1/3 (ln keys)^-1/2, repeated vocabulary
  tokens keys^-1. `KEY_COUNT_SCORE_RATE` (any softmax whose count grows; grid: attn_plain / attn_scaled /
  attn_norm_unit) states the rate undetermined in general.
- **Max weight (F7).** `SPREAD_ATTENTION` read K_eff = Theta(keys) as every weight ~1/keys. Theta(1) Gaussian scores
  give K_eff / keys -> e^(-sigma^2) but a largest weight keys^(-1+o(1)); the text now asks a bounded score range for
  that. Per-weight exponents are unchanged (the gap is keys^o(1)).
- **Not stated by the engine, so unchanged:** an unconditional discharge of spread from the Gram (F4) and its
  persistence from a spread init (F8).
Tests: tests/test_spread_attention.py.

## 2026-11-10 — Fully trained head-score maxima are polylogarithmic at every fixed step; stable queries are not automatic

external answer P43 (refereed CORRECT) sets in `HEAD_AVERAGED_SCORES`, for
fully trained SGD at t ≥ 3, the unconditional power k_t = 3(5^(t-1)+1)/2 (2t+1 under SG or frozen output layers).
Its new counterexample: SG is not automatic, a raw query-history Gram eigenvalue is positive but O_P(1/n)
(`test_stable_query_hypothesis_is_not_automatic`). Powers 3 and 5 at t = 1, 2 are attained by examples (t = 1 at a
bounded initial readout norm; S = 2 gives 2 at t = 1); 39 and 189 at t = 3, 4 are not known sharp. Open: the optimal powers (5 ≤ k_t* ≤ k_t) and tail orders.

## 2026-11-10 — Uniform head scores are refuted as stated: head averages converge, maxima over heads grow polylogarithmically

P43 (external comparison P43, task 114c) refutes `UNIFORM_HEAD_SCORES` (now `HEAD_AVERAGED_SCORES`) literally:
maxima over heads of scores, score changes and shares grow polylogarithmically, also from changes alone with a linear
backward signal. The smallest weight over heads in row p is, at init, H^(-beta_p + o_P(1)), not H^-o(1); after t
steps it is at least (p + 1)^-1 exp(-O_P(ln^k_t H)), with -log P_min = Theta_P(ln^3 H) at t = 1 and Theta_P(ln^5 H) at
t = 2 in the attaining examples. All at fixed positions S, d and T, on frozen tokens, under canonical-rate SGD. `trained_attention_heads_finding`'s
√(2 ln HT) init maximum was wrong (a product of Gaussians). Head averages, what the exponents read, converge; the
assumption now states that and the maxima (`tests/test_head_score_tails.py`). `rule_model_attn_plain_adam_trained`
(+ natural, `head_share_sup`) keep N-independent `HeadSup`, M0, M1: refuted at growing heads, so no longer cited as
this assumption; their polylog-in-H restatement is open. Not stated by the engine: exact
conditional independence of head blocks, one-hot equivalence including P_00; maximality of a_X = 1 rests on the stated
`unit loss gradient per coordinate`, which P43's a_X = 5/4 example (ℓ'(f_0) → 0) violates. Open: the positions axis.

## 2026-11-10 — Step-one attainment is tr(A B_x) > 0, not a nonzero gradient; the rank window is non-strict

P40 (task 114b). Step-one entry attainment is tr(A B_x) > 0, strictly between spectral (m^T A m > 0) and Frobenius
(tr(A B) > 0); a nonzero gradient on a training input can have zero share, and the shipped Adam step's response is then
exactly 0 (`entry_attainment_criterion`, finite form; `tests/test_claims_step_share.py`). `solve.unattained_gradients`
is Frobenius-level only, so `attained step magnitude` stays stated. Muon's rank window: `rank_window` (non-strict,
balanced spectrum), `rank_fraction_spread`, `damping_floor_limit`.

## 2026-11-10 — The sign update's coherence is its actual response; tested-use noncancellation held on no draw-by-draw reading

P41 (task 114b). `TESTED_USE_NONCANCELLATION` claimed a fixed fraction on every draw: independent Rademacher inputs at
c = 0, n = 2 cancel with probability 1/2. It now holds in root second moment and with fixed probability under the
hypotheses its statement names. Covariance P_eff misreads activated coordinates (tanh, ReLU, exact GELU) by any factor
and in sign; the governing quantity is the response mu, E y^2 = n + n(n-1) mu^2. `positions_stein`, the probes and
`declared_positions` said otherwise; corrected. The rule's exponent is unchanged. Lean area SignStein;
`tests/test_sign_response.py`.
## 2026-11-10 — Gate 2.1's cost: a joint t across widths and a local estimand cut the seeds for 0.95 power 2–4×, at the double well's expense

Task 104 (PROTOCOL change log 2026-11-10, local estimand and joint drift test). 1000 draws per cell through the
collector, size ≤ 0.007 on six laws. The per-width Bonferroni box summed across widths had size ≈ 0.000 at 0.05: a
one-sided joint t on Σ σa_k S′_k(m_k) over the box (0.015 of the level) raises the cubic law's 16-seed pass 0.12 →
0.60 on the not-a-knot spline. The not-a-knot spline is global, so one diverged loss removed its seed from every test
at its width; the local C⁰ piecewise cubic (4-point stencils) confines it to the tests reading it: 0.95 at 31 (mnar)
and 58 (diverge) seeds, which no count reached before (> 256). Its price: a minimum near a knot (the double well,
interpolation error 0.097 against 0.029 octave) needs 42 seeds instead of 28. No protocol-certified bound on a diverged
run's latent loss exists (the run is marked at its first non-finite training loss). Open: P50.

## 2026-11-10 — Structure alone certifies no refutation of boundary avoidance

#177 tried to state boundary avoidance refuted on a vanishing-margin ray with N - k >= 2, no selection bias and the
route its ranking's only mover. Two independent reviews found graphs meeting every guard whose cutoff stays uncontested: an
auxiliary loss on the scores (gap >= 4.7 eta), fixed member values on sigmoid scores (gap >= eta/4 for every initial
selection), a `feature_softmax` denominator (the selection flips after one step), and a loss on the pre-bias logits
behind a trained bias. So boundary avoidance stays stated on every route, with task 95's tie (slopes -0.46 / -0.50 vs
-1/2) as evidence on p25's model only; `tests/test_routing.py` executes each counterexample. Also p25's items:
ROUTE_MARGIN's beta = 1 is an init reading; RESONANT_BASE_CONSTANTS states lr lambda = 1, G4A's resonant contrast and
the stream collapse (not refused). The exact-copy ranking refusal is `Onset.copied` (#150).
## 2026-11-09 — Executed optimizer state survives step normalisation; rank bounds read gain rules

Task 108 group 3 (PR #175). Normalising a step preserves its retained state. Grafts read bias correction per component;
raw spheres keep their inner schedule. Adafactor stores fan sums, including eps on every stored term when it enters
g^2. Compounding reads damping placement; block flush laws refuse intermediate rounding. Running moments have no
calibrated range window: even one spatial square averages squares over time, whose law and clock are not derived.
Instantaneous statistic exponents remain stated. Sparse batch support and conditional
gradient/statistic scales remain undetermined, as do post-moment and Gram scales.

Rank-one bounds compare the optimizer's total action gain and require one gradient-contributing use, including
broadcast copies and depth-tied layers along the requested ray; parameter-detached applications add no terms.
Primitives refuse outer-product certificates by default; ordinary ungrouped linear applications opt in. Known
multiple uses need no control or rank exemption; eligible controls change only their selected assignment branch.
Measurements verify proposed lifts from recorded inputs. Unknown counts, overlapping stream blocks and undeclared
layouts refuse even an unchanged action; mismatched executions, coupled L2 or changed damping regimes refuse a lift.
Constrained steps need a primitive declaration to read transform
gains: raw/normalised manifolds retain it; tangent and undeclared constraints refuse first-step certificates.
Slow-memory lag response needs emitted beta1. Evidence and remaining limits: `generality_audit_detail.md`, O-1a and A2-2;
`test_bounds_rank.py`, `test_precision_range.py`, `test_compounding_bias.py`, `test_beta_clocks.py`.

## 2026-11-10 — The grown-map near-identity is not given by tested update gains

P44 (`pro_answers_compare/P44.md`, `pro_answers_open/P44.md`). `grown-map near identity` read ||A_l − I|| at the
block's tested update scale. Refuted: (1) the full Jacobian change carries the sandwiched gate term W2⁰(D − D0)W1⁰
and init factors; with tanh, balanced Gaussian blocks and an aligned rank-one update of gain·lr = 1/L at N = L²,
||J_full|| ≥ 0.13 w.p. → 1; (2) a tested gain is an operator bound deterministically for aligned (n) and flat (n/√r)
updates; Gaussian sign ones are ≍ n/√min(P_*, m, n) w.p. ≥ 1 − 6e^(−min(m,n)/(128π²)), P_* ≤ P_eff (rank-one sign
update: P_eff(e_p) = P, ||S||_R = n vs gain √n), so certified iff (E) t = O(P_*), t = O(m); independent (Rademacher)
ones √n(1 + √(n/m))(1 + o_P(1)), within a constant iff n = O(m). Not necessary: with unchanged gates (linear φ) a 1/L
update operator gives an O(1/L) change. A flat step whose own norm pins its entries (graft, unit RMS, relative,
normalised sphere) carries its actual rank: at rank one its operator is √(r_counted) above the flat gain, so its
counted rank is a premise (`full_rank_gradient` / `capped_rank_gradient`), read where counts are declared. Stated
flat readings measured off: AdaMuon at step 2 with one use (∝ √N, against `sign_full_rank`) and SOAP at a full-rank
batch (1.05 / 1.30 / 2.05 at n = 128 / 512 / 2048). Now: the assumption states the K/L hypothesis on one event;
sufficient certificates in Lean (`grown_step_certificate`: first layer 1/(L√h), second 1/L;
`grown_depth_certificate`); operator readings stated per structure, refuted gains reported as issues. Open: Bai–Yin
and sign asymptotics, init factors and the gate term on a common event (needs width ≳ log L over independent
layers), hyper_residual / depth_push's missing L⁻¹ check.

## 2026-11-09 — A router under an unsplit (Muon) update is not derived, no longer stated

Task 110. `unsplit router update` stated a reading the 2026-10-31 entry measures failing (Muon's router-only change
above the rule beyond its finite-size factors; `test_muon_router_change_exceeds_its_rises`). The route now reports
those parameters' coefficients `NotDerived` unless the route selects a fixed k of fixed N members: there the split
is the coherent sum over k, a bound, stated `fixed-count router update`. Along a growing N at fixed k Muon's routed
change measures N^0.44 above the reading (unnormalised 0.52, NorMuon 0.48; Adam conforms), so that is refused too. Golden: moe / muon and
moe / hyperp at init_grads; no rule changes.

## 2026-11-09 — A parameter zero only by a cancellation in one use and cut in another was stepped

Task 110. `onset._live_gradients` dropped invariant uses only when every use was invariant, so a key bias also read
detached was stepped on a cancellation zero (a ~u residue Adam makes full-size). Invariant uses now drop per use: it
is not stepped, stated `gradient-cut parameter`; a structural cut alone states nothing. (No unstepped residue is read.)

## 2026-11-09 — The multi-stream residual now checks its grown response near identity; a depth stack's push states it

Task 110. hyper_residual now carries the residual's L^-1 row (nonexpansive transport in l1, Gronwall, unformalised;
it binds nowhere in the zoo). depth_push's uniform mixture compounds an action a as L^(a - 1), so it, and any update
whose row does not fire (a non-aligned grown sum), states `grown response unchecked`.

## 2026-11-09 — Per-layer buffers were read as a CLT sum over depth, an under-estimate where their values coincide

Task 110. Writes differing only through a per-layer buffer (values not in the graph) were read as √L; coinciding
buffers add as L. They are now read coherently, the stability bound: `NotMaximal` for the loss, stated `per-layer
buffers coincide` where a divisor or nondegenerate / non-lazy row reads the sum as attained. A write mixing such a
buffer with a random branch is tracked too (`roles.buffered_parts`); `depth_share` reads its attained init with the
buffers differing, so frozen blocks writing L^-1 (r_l + b_l) report their fading (executed: L^-1/2, L^0 if they
coincide). A write left out of `depth_tied` keeps the part identical in every block whatever the buffers hold (and a
wholly identical one stays coherent): before, `norm(c)` + b_l, or `norm(c)` alone, derived L^-1/2 and grew L^1/2. A buffer in what weighs the writes (a hyper-residual's write weights) counts the same way.

## 2026-11-09 — Gemma 3's sandwich norms run eps-dominated at a width-constant moment: base constants, not exponents

Task 110. `validate.norm_eps_dominance` refutes `norm eps dominance` on hf_gemma3 at `rms_norm_3` / `rms_norm_5`
(after o_proj, down_proj; smallest row moment / eps 0.76, 0.004). The derivation reads both inputs Θ(1) (exponent 0,
no crossover); the module's absolute init std 0.02 at width 8 gives fan_in σ² = 3.2e-3 per unnormalised linear, so
v → o lands at ms ≈ 7e-6 and gelu(gate)·up → down at ≈ 2e-8 (measured). The engine keeps σ·√fan_in, so the regime is
the same at every width of the family; with the moment's exponent 0, ms/(ms + eps) and 1/(ms + eps) are width
constants: every exponent holds on both branches, only the attained readings' constant (eps ≤ ms) fails. At Gemma's
own widths (fan_in σ² ≈ 0.46) the moments clear eps. The check stays refuted; the assumption stays stated.
Proved since (`rms_norm_output_lower`, `rms_norm_backward_lower_init`): ms(out) ≥ (lo/2)·min(1, ms/eps) per draw,
lo·m² ≤ (M + eps·m)·E ms(out) for a random input (m = E ms, M = E ms²), and 1 ≤ (E ms + eps)·E[1/(ms + eps)]. So at a
moment of exponent 0 the backward's attained reading needs only the moment's upper bound, not dominance. The forward's
does not move: attained bounds are expectations (the rule model's `Lower` on E ms), and E ms alone bounds
E[ms/(ms + eps)] by nothing (ms ∈ {0, m/p} gives ≤ p). It needs M ≤ κm² with κ width-uniform, which the engine does
not state, and the input attained, which the norm's term (no x) does not read; `InitStructure`'s per-draw
renormalisation needs a per-draw bound. Every norm keeps the forward reading, so every norm still states it.

## 2026-11-09 — Three bounds the assumption triage tightened: eps above the noise, route crossings, the peak convention

`adam_eps_above_noise` is a case of `exact zero products`. A route crossing and an expert contrast bound only the flip
term's lower side, which `route_flip` never reads (`upper_only` rows): neither is stated. The SGD peak convention
over-steps nothing; a step below its derived update is a `NotMaximal` (`solve.peak_sized_step`), and only a trained step
below its attained reading rests on `SGD_PEAK`.

## 2026-11-09 — Step damping and SGD's lr sizing read a state at no one time; a true-init step-1 gradient alone does not fix damping

Task 102 item 4. `ParamResult.grad_init` reads every parameter at its steady grown part with activations at init. SGD's
lr (`step_gradient` -> `grad_peak`) and `step_damping` (step 1's gradient G0 and each step's evaluation, a zero-init
writer at its grown stand-in) rest on it. On `readout_into_stack`, with or without the final norm, under Adam, Muon and
the Muon-hidden / Adam-edges mix it does not settle (stream gradient max(1, L^-1 (outer/inner)^1/2) per sweep), so
damping refuses; SGD settles. G0 from onset's step 1 (zero-init parameters exactly zero) equals the init-scale gradient
of every step-1 parameter where both settle (`readout_into_stack`, `mlp_zero_readout`, `gpt`; four optimizers) and lets
damping derive without the final norm, but with it step 1's damped evaluation fails the same way. Reading every damped
step at onset's state is a redesign of damping's recurrence: not done (todo).

## 2026-11-09 — A built gradient stops at a fixed-size tensor; a DeepSeek use whose built share outgrows the cap is pinned

Task 102 item 1, on #142's cut in `solve._backward_sweep`. A tensor with no growing dim holds finitely many sums over
the width: in the limit deterministic scalars, so nothing downstream of it carries a coordinate of W^T g (the Z-dot's
E[dZ/dZ-hat]) and W acts on what it changes as a CLT sum. Checked against the limit on a fixed-size bottleneck
(`test_a_gradient_through_a_fixed_size_tensor_builds_nothing_through_the_weight`, SGD and Adam): with the cut the readout
init is n^-1/2 and its output change agrees; without it n^-1 and the change disagrees (0 vs −1/2). The cut touches only
the built-part sweep (`provenance.built_parts`), never the gradient. On the replicas: V4.1's router at reference k = 1
is refused by #142's `_check_gradient_free_rays` (top-1 renormalised gate, gradient zero where k stays 1), not by the
cut; V4 / DUAL and HyperP: the router's built share now settles (g^-1/2), so its per-axis product is named by the axis
group failing on the degenerate ray, rules unchanged; V4.1 / Adam: at the experts' joint share min(1, (n/g)^1/2) the
built-part evaluations of nine uses (both routers, the experts' gate / up, `enc_collapse`, the two `wkv`s) exceed 32
monomials. Each such use alone is read as the whole change built for good (an issue naming it,
`Derivation.capped_shares`) and the rest iterate to their fixed point: sound, as every size is monotone in a share;
pinned for good, as a capped use re-read at the bound implies the capped share again (a cycle); a pin taken at a
transient iterate is kept, so the fixed point can depend on the path. Indexers keep n^-1/2, expert inputs g^-1/2 n^-1/2.
V4 / Adam pins six uses (routers, experts) the same way; its expert inputs go n^-1/2 -> g^-1/2 n^-1/2 (the per-axis
read was unsafe at n = g).
Also `tied_roundtrip`'s R (reads W^T c, c fixed-size): init n^-1/2 -> 1, every limit row agreeing under SGD and Adam
(without the cut V1's step-1 gradient disagrees;
`test_a_reader_of_a_transpose_onto_a_fixed_size_code_takes_the_clt_init`).
## 2026-11-09 — Vanishing Z-dot was over-stated; spread routing is decided only over fixed members with positive, unbiased-selected scores

Task 110. The CLT reading of W x at init is exact where W is drawn independently of x, so `vanishing Z-dot` is stated
only where x may depend on W (pretrained, tied upstream, or depth-tied reading a stream its block writes). Spread
routing weights are size-independent at fixed member count N for positive scores selected without a bias (S / s_max in
[1, k], s_max / s_RMS in [1, N^1/2], sqrt(sum w^2) in [k^-1/2, 1]), so the route states them unless all three hold: a
bias can select scores far below their RMS (score gradient ~ n), signed scores' sum can cancel (weights ~ n); the
per-position weight-ratio premise of P_eff = Theta(M) moved into `routed sign coherence` (stated where M grows), and
`selected-mean centering` carries its own uniformity premise. Non-lazy tensors whose attained change reaches their natural scale now state `attained change not cancelled`.
A desideratum the derived point violates (a lazy tensor, a read vanishing on a ray: the half-depth stacks' softmax
scores) stays stated, its members named `failed`, never dropped as derived.


## 2026-11-09 — Stream transport is stated along the executed streams, not the whole sphere

Refines 2026-10-29 "Init transport is proved at fixed width ...". `NORMALIZED_STREAM_TRANSPORT` is evaluated at the
streams the training inputs execute. It can fail over the whole sphere: φ = sin(x^k), k ≥ 2, gives a single block a
spherical Jacobian norm of order c n^((k−1)/2), c = L^-α, any α > 0 (p32 Thm 4.1, Cor 4.2, a single-block lower bound).
For ReLU, p31 Thm 3 gives the whole-sphere bound in probability as L → ∞ at fixed n, qualitatively: no useful quantile
at ρ = 1e-6, init only. At init along a fixed number N of training inputs (initial streams independent of the init), α ≥
½, L ≥ L_* independent of n, activation derivative of polynomial growth: sup_{L≥L_*} P(Z > n^ε) → 0 (p32 Thm 2.1); its
constant B_q is exp(poly(1/ρ)). The transported-source identity (p32 Lemma 8.1) needs only the executed streams.
Trained: with one fixed input, an auxiliary deterministic loss and one Adam step at fixed large L, log Z / log n →
(k−1)/2 in probability (p32 Thm 5.1, (5.1)); for α ∈ [½, 1), L = n^β, 0 < β < a/(k−1+α), a block's gain is
n^(a−β(k−1+α)) (5.2). A loss that is a prescribed function of the output is not covered (p32); the clause for bounded-
derivative activations stays a stated assumption.

## 2026-11-09 — Exact gate nulls: the two-cone lack of fit halves DeepSeek's gate-1a.1 seeds; Llama's count is set by its pilot; the divergence-valid drift gate is valid but powerless under divergence at 16 seeds

Task 104 (gpt-6-pro's P37, P38; PROTOCOL change log 2026-11-09, exact gate null and divergence-valid drift gate).
P37 and P38 checked in exact rationals / outward intervals (`python -m experiments.p37_checks`, `p38_checks`): none
refuted. #148's widened box was valid, only loose. Gate 1a.1, same CPU pilots, #148 → now: Llama 95 % count 274 → 260
(plug-in 28 → 24); DeepSeek's expected count 17419 → 8599 at an 1800-seed pilot (plug-in 9304 → 4596). The
two-cone statistic does not depend on the normaliser, so the pilot serves a's t-test and the count only. At Llama's
7-seed pilot the 95 % bound is ~10× the plug-in: χ² and delta-method bounds on the pilot's covariance and curve set the
count (14 / 28 / 56-seed pilots: 84 / 52 / 40), so each registered pilot now minimises pilot + count (Llama 46 + 66 = 112, DeepSeek 55920 + 6758 = 62 678 under the exact count bound of 2026-11-10). Gate 2.1: P38's own Bonferroni contrast-box gate passes 0 / 500
drift-0 draws at 16 seeds where the t reach passes 0.12–0.33, and its joint sign-flip refinement's critical count at
the true means equals Bonferroni's 15 / 16 in every draw (no gain). Shipped instead: P38's certified signs on #148's
reach tests, OR-ed per width with the t reach at (0.045, 0.005); level ≤ 0.05 under any divergence (measured 0.000 at
±τ on six laws including loss-dependent divergence). Power under divergence is ≈ 0 at 16 seeds (mnar 0.01, diverge
0.00): the not-a-knot spline is global, so one missing loss uncertifies its seed at every m of its width and leaves
only a slope sign test needing 15 / 15. Power there needs a local estimand or certified bounds on diverged losses.
## 2026-11-09 — Attention's across meeting is in its init moment's rho term; refusing it dropped unit-gauge attention

fdfe0a445 recorded attend's (probabilities, values) meeting across positions through one input's Gram as a dependent
pair, so `GraphModel.unpredicted` refused every attention block over raw ids in the unit gauge and in the predicted-RMS
check (execution golden: attn_unit, 103 lines; grid: attn_plain / attn_scaled / attn_norm_unit; corpus: 0 of 30 ops).
attend's and pool's init moment already carries it: E|o|^2 = |v|^2 ((1 - rho) E sum p^2 + rho E m^2), rho the values'
position correlation (ids: 1/vocab). Unit constant at width x2/x4, 400 seeds: executed 0.9956 +- 0.0024 / 0.9994 +-
0.0015 against 1; without the rho term 0.9817 (12 SE off). `Dependence.across_moment` (attend, pool) exempts a meeting
only across positions; the delta rule's moment reads it as 0 and still refuses; first-step constants still refuse
(`tests/test_attention_block_grid.py`).

## 2026-11-08 — Conformance's cross-entropy does not execute the engine's loss seed

`Graph.loss` seeds every loss input with an O(1) gradient per entry (`solve._backward_sweep`). Cross-entropy at
uniform random labels (the graph path's objective) gives a C^-1/2 entry over C growing classes (a width-channel conv
measured grad slope −1/2 against 0), no row mean (`broadcast_parameter_means` states one in training), and a logits
term (`depth_read.FINAL_GAIN_MEAN`'s bend); the module path's sum loss gives a rank-one head gradient (F-1). A squared
error is no fix: its gradient carries y, O(1) at small widths (pool W_out −0.47 against 0). The linear loss −Σ t·y,
t ~ N(μ, 1) per entry (μ = 0 at the init scale, 1 at the training scale) executes the seed exactly on both paths
(pool W_out −0.02, ln_f −0.95 / −1.01 against −1 with no bend). Open (branch `cl-audit-frontend-f1`): 33 checks
calibrated under cross-entropy flip: ~29 lack seed power only (slopes inside the allowance), the rest are the pool
W_z lineage offset (+0.39 against its hand +1 offset; +0.29 under cross-entropy), three known deviations no longer
seen, and the fuzz gate's band.

## 2026-11-08 — A coherent attention read is an upper bound where its logits shrink

The across read o ~ v needs Θ(1) logits: o ~ max(T^-½, sd(z)·rank^-½) v. Dense fixed-feature input, 2 features, derived
μP score multiplier (scores n^-½), seq ~ width (T = 64..1024), 12 seeds: o / W_v −0.37 ± 0.02 (law −½, read 0), values
of their own −0.50 ± 0.04 (engine −½); along seq at a fixed width it stays flat. So attend and pool declare their logits
(`Dependence.logits`, `Primitive.logits`: a softmax's input, kept through dropout and value-preserving ops) and the
derivation reports an issue on every ray where the logits' derived exponent is negative while the count grows
(`exponents.vanishes_where_grows`), whatever the input kind. No golden line changes. The Lean rule model now declares
attend's coherent average (`Attn.assumptions`) and its `Attn.vals` / `AttnHd.vals` read attn, merge and W_o at 1.

## 2026-11-08 — Attention over one input's maps reads its values' scale; an issue through ids

attend declares `Dependence.across` (probabilities, values), as pool and the delta rule: weights and values reading one
graph input are read coherent (o ~ v). Golden: only `attention_block` changes (no other grid graph averages over a
growing count). Measured through `validate.measure` (GraphModel + EngineOptimizer), slope of attn / W_v, 6 seeds:

| ray, data | shared input | own-input values | engine (new / old) |
|---|---|---|---|
| seq, dense 2 features, d = 16 (8 seeds) | flat (gate passes) | T^-½ (gate passes) | 0 / −½ |
| seq, 4096 ids, d = 16, T = 256..4096 | −0.076 ± 0.004 | −0.38 ± 0.02 | 0 / −½ |
| seq, 4096 ids, d = 32, T = 64..1024 | −0.22 ± 0.003 | −0.37 ± 0.01 | 0 / −½ |
| seq, 16 ids, d = 32, T = 64..1024 | −0.07 ± 0.007 | −0.15 ± 0.02 (ids repeat) | 0 / −½ |
| seq ~ d, 4096 ids, T = 64..1024 | −0.39 ± 0.02 | −0.36 ± 0.01 | 0 / −½ |
| seq ~ d, 16 ids | −0.08 ± 0.02 | −0.15 ± 0.03 | 0 / −½ |
| width, T = 256 | −0.06 / −0.02 | 0.00 | 0 / 0 |
| seq, seq^½ ids (β = ½ data), d = 64, 4 seeds | −0.21 ± 0.01 | — | 0 / −¼ |

Theory: o²/v² ≈ wᵀCw + var(z)·wᵀ(C̃∘C)w. Over ids C∘C = C, their own mean (T^-β), so past it the floor is the maps'
random overlap var(z)/d: Θ(1) along seq at a fixed width once T^-β < var(z)/d, shrinking where d grows with T. Kept:
the seq ray (asymptotically) and dense fixed-feature inputs. Not kept (issue from structure: an across meeting through
lookup inputs only, unless value_independence is 0 with repeating ids; strict xfails): joint rays seq ~ d and below the
crossover, including the β = ½ coefficients (W_v init now seq^-¼, measured attn −0.46 against −¼). The fix needs the
scores' scale and the Gram's width part: P36 (#143). Consequences in the golden: forward attn / merge / W_o (and
attn_scale) seq^-½ → 1; at init gradients W_o's lr / eps / wd lose seq^±½; attn_norm's eps crossover note goes; under β = ½
W_v's init / multiplier take seq^-¼ (lr seq^¼). Outside the golden: init moments and first-step constants of such
attentions now refuse (correlated operands), so tests of other properties use values of their own input; the Lean rule
model's `Attn.vals` (attn seq^-½) is stale (strict xfail; its theorems grow width only).

## 2026-11-08 — A write repeated in every block adds coherently; its mean-zero rest does not

Task 101. A residual write w_l = c + v_l with c the same in every block and v_l mean zero given the earlier blocks
sums to L c + O(sqrt L |v|) (claims.SUM_OF_MEAN_PLUS_NOISE). Master read every non-identical write as a CLT sum: for
w = E[token] + W norm(stream) it derived σ(E) = L^-1/2 and a unit stream, while the stream grows as L^1/2. Measured at
init on width = depth = r (r = 4..64, held-out seeds 1000-1005, `tests/test_coherent_writes_finite.py`): at the
engine's σ(E) = L^-1 RMS(stream) slope 0.006 ± 0.005 (derived 0), its component along the rows −0.004 ± 0.003; at
master's σ(E) the stream grows 0.512 ± 0.004 (rows 0.499 ± 0.002), rejecting the unit stream master derived. Through a
per-block sign-symmetric gate the writes are mean zero: a random gain 0.068 ± 0.053, a random scalar gate
0.009 ± 0.015 against 0, both rejecting the coherent +1/2. A plain log-log fit rejected the derived slope at these
sizes on seeds 0-5 (−0.017 ± 0.003, the varying writes' √L sum still decaying beneath); the fit carries the next part
as an independent correction. Not derived (stated): writes reading the stream directly, nonlinear ops of varying
inputs (relu(W x) keeps a mean), identical parts through tied matrices or hyper-residual write weights, per-layer
buffers, pretrained per-block values (read coherently, the bound).

## 2026-11-08 — A tied head's own fraction fixes Gemma's init logits; its embedding init is set by non_lazy

Task 97. The coherent reading of a tied head now takes its own component's derived scale (through the sqrt(d) factor,
the stream and the final norm: fraction n^-1/2 on Gemma) beside the remainder's CLT sum: init logits r^-1/2, agreeing
with the limit (hf_gemma, hf_gemma3, SGD and Adam) and finite width (`tests/test_own_fraction_finite.py`, Gemma's shape,
r = 2..256, held-out seeds 1000-1005: own logit's mean −0.514 ± 0.010, other logits −0.501 ± 0.004). The own logit's fit
carries the final norm's divisor as B sqrt(1 + c r^(2e)), e the derived fraction's exponent (an approximation: B and the
own part independent, log of the mean read as mean of the log), a form chosen on seeds 0-5 after a plain and a
first-order fit failed there; the held-out default slope sits 1.4 se below −1/2, the side its leading term's neglected
curvature would push it (not shown). tp_calculator's σ n^-1 → n^-3/4 does not happen: `non_lazy` holds the embedding's
init at its update, n^-1 by the head's coherent update. At stability alone σ = n^-3/4 with the coherent term active
(logits Θ(1); own logit −0.021 ± 0.018, others −0.252 ± 0.004 against −1/4). Rows written into a stream by its blocks
add over its depth: L aligned copies where every block writes the same rows (`tied_depth_writes`, width = depth = r: own
logit −0.001 ± 0.008 against 0; review found it missing: fraction L^-1, logits max(L^-1, n^-1/2) against Θ(1)). Rows a
block looks up itself are a copy per block: a use in that block reads its block's one write; uses reading copies from
different blocks are left underived (the full-scale reading, reported; a path-by-path count proved unsound where writes
mix copies). Where the residual's forward reads such a write as a CLT sum (it also varies per block), the own component
exceeds its tensor's scale: a violation where its path's rules are exact (attained), the forward under-read (open);
through a random gate or a gain whose value is not known at init (random, pretrained) the rows' coefficient is not
certified: the aligned sum is an upper bound only, reported as undetermined. Found on the way: the LP proved a term row
reading a forward scale negatively through its own variable (circular), so the norm's divisor was never held; on a
scaled-down block the derived parameterization then violated O(1) logits
(`test_a_norm_divisor_inside_an_own_row_term_is_held_at_the_term_it_attains`).

## 2026-11-08 — Copy axes are positions; a row-constant Sinkhorn is constant only at eps = 0

Task 99. #135 read logits constant along one index as a constant Sinkhorn matrix. Executed (`torch_ops.sinkhorn`,
softmax over columns first, last a column normalisation): column-constant logits give a constant matrix at any eps
(1/n at eps = 0; ≈ 0.2250008 at n = 4, eps = 0.1, 3 iterations); row-constant logits z_jk = v_k give 1/n at eps = 0
but a column-dependent matrix for eps > 0 (spread ~3e-4 at eps = 0.1), so a hyper-residual's target k reads m_k sum_j X_j: no
consensus. The positional rule (`Sinkhorn.copy_flow`) matches the executed projection axis by axis
(`test_sinkhorn_copy_rule_matches_the_executed_projection`). Name-keyed sets also claimed a repeated axis (kv heads ->
heads) as copies (zoo `parallel_block`'s k_rep / v_rep); no other zoo, corpus or replica copy set, cancellation or flow
changed.

## 2026-11-08 — The stream sweep's least fixed point is solved exactly where the threshold rule decides it; DeepSeek-V4.1's unsettled sweeps are jumps

The sweep's map on stream changes, read off one swept pass, is a monotone max-min of affine pieces in the state
(slopes seen: 1/4, 1/2, 1; `fixpoint`). Route-flip streams (slope 1/2) and random routed variants are solved exactly,
at the plain sweeps' limit. Every DeepSeek-V4.1 (reduced) unsettled run stays refused: the swept pass outgrows the
scale cap, or a slope-1 piece min(s + (n/L)^(1/2), cap) or min(s + n^(1/2), cap) leaves the least fixed point at the
cap inside the cone and lower on a face, a jump no exponent is (task 98 expected slow approaches). Its derivations
still settle and pay one swept pass per such run. The rule is sufficient, not a characterisation of representable
least fixed points: x = max(0, min(x + w, 2w)) in exponents has the least fixed point 2w but is refused.

## 2026-11-08 — A random linear map of a sub-Gaussian input is not sub-Gaussian at every size

The sub-Gaussian induction behind `subgaussian_input` accepted a Gaussian linear map of a sub-Gaussian input over a
growing fan-in, "for each fixed lambda, eventually in width". The Lean links need the MGF bound at every size with one
v, and for W2 W1 x, E e^(lambda W2 W1 x) = E e^(lambda^2 sigma^2 |W1 x|^2 / 2) is infinite at small widths; for
W3 W2 W1 x (exp of a cubic in Gaussians) at every width, so no v exists. Entry tails now carry a psi2 bound at every
size: a random linear map or gain is sub-Gaussian only of a bounded input; exp of stacked linear maps is refused, exp
of W2 tanh(W1 x) still derives (refines the 2026-11-06 exp entry).

## 2026-11-07 — A grid-read optimum's shape bias makes per-seed drift tests over-pass more as seeds grow; a score t on spline optima can test the wrong well

Task 96, gate 2.1 (PROTOCOL "Gate 2.1, size and power", change log 2026-11-07, drift test); corrected 2026-11-08 after
an independent review. A three-point vertex at an anchor seed 1 picks is off the argmin by ≈ t(3u₀² − h²)/(6κ) on a
curve with third derivative t, u₀ the anchor's offset: it differs across widths and seeds do not shrink it, so its
per-seed TOST declared a ±τ drift fixed at 0.054 → 0.53 (toy) and 0.038 → 0.72 (cubics) from 2 to 256 compared seeds.
Held-out anchors, best ± 2 with a cubic fit and the derivative test at a fixed point all grow too (the toy's per-seed
fourth differences reach t = 14 at 32 seeds: its curves are not locally polynomial, so no data bound on the bias exists
without a shape assumption). The minimum of the not-a-knot spline through the expected grid losses is a fixed
functional of observable means (exact for curves cubic over the grid; ≤ 0.035 octave off a smooth curve on the toy).
A score t on it (Newton steps at the seed-mean optima moved onto ±τ) held 0.041–0.056 on the toy and cubics, but is
not a test of the argmin: it reads the slope where the seed means put it, so on a double well whose deeper well jumps
across widths (spline drift 0.946, τ 0.125, noise sd 1e-6) it declared fixed in 400 / 400 draws at 2, 16 and 256
seeds. Shipped instead: per-width reaches of the argmin from exact one-sided t's (the slope, and the loss gap to every grid
point), Bonferroni over widths: level ≤ 0.05 at any curve and covariance (Gaussian seeds), measured through the
collector ≤ 0.003 on the toy, cubic, double-well, grid-edge and divergence laws at 2–256 seeds; it never passes the
counterexample. Its price is power: a drift-0 toy engine passes 0.81 at 8 compared seeds (the score t 0.96 at 4). The rejected candidates' rates and the fourth differences come from scratch drivers only.

## 2026-11-07 — Gate 1a.1's confidence-bounded seed count covers the shipped gate's count but needs a pilot of about 48 seeds

Task 96, CPU. Truth: Llama's 32-seed registered record (its mean put on each row's law); the true count is measured on
the shipped gate (`seed_options.gate_rates`: `coord.low_side` and the gate's decision on draws from the truth, each
normaliser from its own pilot, every rate ≥ 0.95): 1553 / 1009 / 946 / 885 seeds with 6 / 12 / 24 / 48-seed pilots
(a larger pilot widens K less). Over 400 pilots each, the upper 95 % bound (PROTOCOL change log 2026-11-07, count
bound) reaches the truth in ≥ 0.993 of pilots, but is finite in 7 / 24 / 58 / 94 % (median ×29 / 15 / 14 / 8.1 the
truth); the plug-in reaches it in 30–49 %. A first version exempted a decay test wherever the pilot's decayed mean lay
in K; a review's case (K just inside the true decayed residual) then gave finite bounds of 3–6 seeds where no count
within 2²⁴ seeds suffices, in about half of 6-seed pilots; the region rule gives none. A synthetic truth
(`test_release_seeds`) agrees: coverage ≥ 0.95, plug-in below.

## 2026-11-07 — Gate 1a.1's lack of fit is exact only with a normaliser independent of its seeds; its plug-in count moves up to 15×

Task 96, CPU Llama (registered design, 32 seeds, 128–2048) and 6-seed pilots. The distance-to-K Hotelling test (PROTOCOL
change log 2026-11-07, lack of fit) first normalised each seed's residual by the gate's own seed means, whose variance S
omits: a review's probe (a tie at K's extreme corner, almost all noise common across widths, 100 seeds) rejected 0.50 at
nominal 0.05 and at 1.15·10⁻⁴ (on Llama's covariance it had measured 0.021–0.032 at K's corners: no proof). Normalised
by a disjoint pilot's mean, with K widened by that mean's error bound and the level split, the probe rejects 0.0018 / 0,
and on Llama's covariance ≤ 0.007 on the law and 0.001–0.013 at K's corners at level 0.05 (3 to 1000 seeds); it fires on
n^−0.3 and n^−0.15 at different counts on every row. The widening costs power where a decayed mean sits near K: μP's
logit change needs 1476 seeds against n^−0.3 (774 before). The plug-in count is set by the binding row's decayed-mean
distance to K, which the pilot's law estimate sets: at the 32-seed covariance it was 443 / 774 / 6780 with the law from
the 6-seed pilot / 32 seeds / the 3-seed pilot (up to 15×, seed-mean normaliser). A signed or β-union K is invalid or
gains nothing on Llama's multi-claim rows; a positive-semidefinite path Gram would shrink K by 1 − 1/N, but N is not
stated for them.

## 2026-11-07 — The toy's engine optimum drift shrinks with width and decays above 128 at 800 steps; weight decay explains it only partly

Task 96 Goal 2, CPU, the gate-2.1 toy (`coupled_optimum`: Llama depth 2, vocab 256, registered design), 3–4 seeds, every
seed-mean vertex interior; `python -m experiments.toy_optimum_drift run ...` (`--tag=-nowd --set '{"weight_decay":
0.0}'` for wd 0), then `analyse` prints the vertices, slopes and wd decomposition. Local slopes (octave per doubling)
over 32→64→128→256→512:
- Engine 200 steps: −0.58 / −0.39 / −0.22 / −0.16. 100 steps: +0.09 / −0.07 / −0.26 / −0.11. 800 steps: −0.52 / −0.51 /
  −0.20 [−0.23, −0.18] / −0.08 [−0.09, −0.07]: the drift decays above 128.
- μP (`arms.predicted` derives the same width rows) 200 steps: flat over 64–512 (−0.03 [−0.07, 0.005]); SP −1.26 (≈ −1).
- Engine, weight decay 0: 200 steps −0.31 / −0.15 / −0.08 / −0.08; 800 steps −0.54 / −0.45 / −0.33 / −0.26.
The arms differ along width only in weight decay (the engine's wd ∝ n keeps lr·wd fixed; μP's falls as 1/n) and in base
constants. Weight decay's part of the drift (engine − wd 0) is −0.25 / −0.25 / −0.13 / −0.05 at 200 steps, shrinking but
inside every 3-seed CI, and −0.06 to +0.18 at 800 steps (the 256→512 CI, [+0.06, +0.32], excludes 0, with the opposite
sign), where it lowers the optimum 1.0–1.3 octaves at every width; so at 800 steps the drift is not weight decay, and
the wd = 0 drift's limit is unsettled. The derivation's width crossovers all predict an upward drift: the opposite sign.
The 200-step schedule violates the stated "decay equilibrium" (1/(ηλ) ≈ 135 steps). No exponent defect found: μP shares
every width exponent and does not drift. Settling the rest: wd 0 at 200 and 800 steps with 6–8 seeds at widths 256 / 512
on a quarter-octave grid, wd 0 at width 1024, μP at 800 steps. Open: why `crossed_along("width", ...)` reports no
crossing at the ratio-12.6 coherence crossover inside 32–512.

## 2026-11-07 — The transport clause's raw branch RMS fails at fixed width; the floored normaliser carries it

Corrects the clause of 2026-10-29 "Trained transport is open" (gpt-6-pro p27). A ReLU branch's raw output
is exactly 0 with probability 2^−d_ff per block, so the raw block average of the inverse RMS is infinite with
probability 1 − (1 − 2^−d_ff)^L (closed form); with
the normaliser's floor, 1/sqrt(ms + ε_b) ≤ 1/sqrt(ε_b). The Jacobian part is read as the Lipschitz constant where it
fails to exist: ReLU kinks are crossed along the interpolation.
`NORMALIZED_STREAM_TRANSPORT` now says both, and `Residual.issues` reports a branch not ended by a norm with ε > 0.
p27's discharge conditions (α = ½ at fixed n: C³ activations, ε_b > 0; α = 1 jointly: Lipschitz activations, ε_b > 0)
stay unverified (`normalized_stream.md`).

## 2026-11-07 — Attention's read of one input keeps a score-scale floor; pool's is coherent

Theory (checked numerically to a few %, n = 64 / 256, T = 64..4096, 3 seeds): with q, k, v maps of one input, at
small scores o = v̄ + Σ_s w_s (z_s − z̄) v_s + O(z²), w = 1/T. Over the maps E[o²]/E[v²] = wᵀCw + var(z) wᵀ(C̃∘C)w
(C the input's Gram across positions; the cross term is odd in W_k): the mean part is value_independence's, the
bilinear part is the delta rule's (C∘C) meeting (p26 Thm 9) at the scores' variance, ≥ var(z)/r over rank r. So
o ~ max(T^-½, sd(z)·r^-½) v; for Gaussian inputs o → Cov(z, v) at any score scale (Stein). At μP init sd(z) ~ n^-½.
- attend: the engine reads T^-½ through a norm (lineage drops the input), coherent (Θ(1)) without one. T^-½ is an
  unreported under-estimate along seq at a fixed width (executed +0.00, T = 64..1024, d = 16, 2 features; W_o's init
  seq^{β/2} correction rests on it), exact along seq ~ d; Θ(1) is exact on the seq and width rays, an over-estimate
  (stable side) along seq ~ d; the crossover is T ≍ n·r, large for token inputs of high effective rank.
  `Dependence.across` would read Θ(1) for every pre-norm LM (behaviour golden and `test_sequence` muS results flip), so it is not
  declared: the rule needs the scores' scale (strict xfail `test_attention_over_maps_of_one_normed_input_keeps_a_score_scale_floor`; P36 (#143)); superseded 2026-11-08.
- pool: the logits are an input of Θ(1) scale, so Cov(z, v) is Θ(1): `across` declared, read coherent (executed
  −0.04 ± 0.01 along the block, was read −½; own values −0.51).
- position_reduce: a growing count admits no trainable map up or downstream, so no C∘C meeting can be built; but
  relu(x) of the data has mean Θ(1) (executed −0.01) where INDEPENDENT_POSITIONS reads T^-½ (strict xfail; derived 2026-11-15).

## 2026-11-07 — A delta rule's keys and values of one input meet across positions; a self-query's own score is aligned

Closes the delta-rule part of the 2026-11-03 entry's open item ("lineage drops the input"); gpt-6-pro p26 Theorems 7
and 9, checked here (claims.DELTA_RULE_SHARED_PROJECTION, DELTA_RULE_SELF_READ, proved in Lean; the Gaussian
factorisation is cited, not proved).
- Keys and values mapped independently from one stream give the state's second moment w^T (C∘C) w over the positions'
  Gram C, between (Σw)²/r (C of rank r) and (Σw)². The scan read the memory sum CLT whenever a growing contraction
  dropped the input's lineage. Over a fixed-size input r is fixed, so the sum is coherent: `Dependence.across` records
  the meeting through the graph inputs both operands read, and the read is now seq n^-½ (was seq^½ n^-½). Measured at
  seq ~ n over 4 input features, 13 seeds: o/W_v slope +0.43 ± 0.02 (engine ½; was 0); own-input values −0.07 ± 0.04
  (engine 0). Through inputs whose features grow, C is the data law's: an issue, read coherent (an upper bound).
  Reads through a zero-init map count nothing at init. Through a nonlinear map the rank is not bounded by the input:
  the coherent reading rests on a stated kernel assumption, E[K(x_s, x_r)²] = Θ(1) (GRAM_ACROSS_POSITIONS).
- p26's "truth" max(T^½, T d^-½) assumed i.i.d. inputs on the growing-d sphere. Over a fixed-size input the read grows
  like T, q is k included: k_t · k_s → C_ts by the LLN, so its aligned key sum on every position is right there
  (q is k, seq = n = 64..1024, 16 features: o/v slope 0.67 → 0.98; the triage's Θ(1) holds on the growing-d sphere
  only). It is an upper bound only when every input the keys read grows (stated in UNCORRELATED_SCORES).
- q is k: the own position's score is |k|², aligned (exactly kᵀS_t = (1 − eθ) kᵀ D S_(t−1) + θ v_t, θ = β‖k‖²). The
  backward read the key sum at the gradient's coherence, so the value and write-strength gradients at init were dk^-½
  low. Now it is aligned, as in the forward: W_v/o slope −0.04 ± 0.01 (engine 0; was −½), own query −0.51 ± 0.03
  (engine −½); β/o +0.42 ± 0.02 (engine ½; was 0), own query −0.05 ± 0.04 (engine 0).
  The triage's "erasing key path n^-½ lower" is that value gradient: the key gradient's exponent is the
  independent-query one (measured).
- θ ≡ 1 (erasure, no β, a gainless L2 key, q is k) gives o_t = v_t and a zero key gradient: stated in
  WRITE_ERASURE_NONCANCELLATION and reported as an issue (`Primitive.unit_l2_over` certifies the unit key).
- Attention has the analogue: o/v along T at n = 64, keys and values of a 4-feature input, μP scores. Slopes over
  T = 1024..4096 were −0.04/−0.12/−0.10, against −0.48/−0.48/−0.23 with own values (engine −½). Score fluctuations
  correlated through C give o ~ max(T^-½, n^-½) (next entry).
- `contract` sums over a feature suffix, not positions, so Kᵀ V over seq is not buildable with it. A position mean of
  per-position k vᵀ products (`position_reduce`) would meet the same way; it reads positions as orthogonal under the
  stated INDEPENDENT_POSITIONS (buildability not checked; open).

## 2026-11-07 — Fuzzer C1 / C2: a loss over a scaled dim is not Θ(1) per coordinate; a trace's example sets the rank

C1 (A13 without the sigmoid) is A13 plus finite size: at d = 32 its rows match A13's, and delta W_out follows the
engine's sign-coherence crossover under Adam (−0.265 vs −0.262; the report's −1.36 came from base widths 2–16). C2
(loss on the mix): cross-entropy over m ~ width classes has gradient RMS m^-1/2 (l1 ≤ 2), not the seed's Θ(1) per
coordinate, so SGD's Δ falls as m^-1 (measured −0.99). Stated (`UNIT_LOSS_GRADIENT`); not reachable with one exponent
per tensor (`research/theory_fuzzer.md`). Rules resting on a full rank (HyperP, Shampoo, SOAP, Balanced) now read a
trace's example as uses per step: a traced GPT at example (2, 8) gets HyperP hidden lr n^-1/2, not 1; trace with the
training step's shape.

## 2026-11-07 — The TP limit reads dims per index space, not per name

TP limit, attnres (heads merged into d_model, read by W_o of d_model x d_model): with keys read by dim name, mapping
the gradient's keys back through the merge put W_o's output-side keys (the residual's) on heads, and the limit's
attention gradients fell 7-13 % below finite width (`test_gradients_match_finite_width[attnres]`); merged into a fresh
dim it matched. Linking the merge's dims graph-wide instead misread an unrelated branch (a reshape read by a square
b x b matrix flipped `sum_b expand(U[a])` to a false r^-1/2). The limit now gives every index space its own dim
(`spaces.split`), spaces linked only by each primitive's positional declaration (`Primitive.axis_links`; a name is a
label: copies named like a weight's output rows stay apart), and every regroup carries keys per tensor both ways.
A reshape's links come from its executed index map on the recorded layout; an unrecorded one is read as the canonical
(batch, position, *dims) only where that keeps every (distinct) feature, else refused (a conv's output may execute as
(batch, channel, *positions)): hf_vit, timm-ViT and the UNet, out of the limit's reach before too.
Zoo sweep (steps 3, V 32, 120 s cap) against 23f9436: of the 168 runs both completed, 12 rows moved, all q/k-norm gain
updates under Adam and Muon in deep_transformer_alpha_half and deep_transformer_biases, from nondegeneracy (r^-1/2) to
agree (r^0): the graph-wide heads ~ d_model link read residual sources as varying along heads in the gains' sums over
heads, hiding their mean. Limit runs on transformers take 1.1-1.6x longer (mostly `series.smooth`, cause not isolated).

## 2026-11-07 — A one-source depth read's query takes no step; the engine reads it nonzero

TP reference, fuzz 34 under Adam (`experiments/onset_attainment.py`'s recipe, `limit_reference`, steps 1-6): the depth
read `read3` reads a stack holding one source, so its query's gradient is exactly zero (a softmax over one entry) and
the limit's update of `read3` is exactly zero at every step; the engine derives n^-1 and onset predicts it nonzero from
step 1 (r^-3/2, then r^-1). An exact zero the structure fixes, which onset misses: an engine finding, open (the rows
stay real).

## 2026-11-07 — The q/k-norm gains' common part is attained under SGD, not shown under Adam

`python -m experiments.tied_knorm --case untied --steps 1|2 --optimizer sgd|adam` (8 seeds, r = 1..64). SGD: the k-norm
gain's coherent part over heads is flat over r = 16..64 (layer 0, step 1: 2.0e-5 ± 1.4e-6, per-head mean ≈ 0.2 sd at
r = 64), the incoherent part falls ∝ r^-1: attained, below the limit's 0.81 sd floor (`tests/test_knorm_attained.py`,
slow: 24 seeds at r = 16, 64; the incoherent part fails the same gate, init has no coherent part). Adam (lr 0.02):
consistent with 0 up to r = 64 (≲ 0.06 sd), not shown either way: a candidate eps fault (eps sized for the r^0 gradient). The training-built
means (`broadcast gradient mean`, `common part of copy sum`) now state their gradient order as an upper bound. The TP
sweep had left these rows real: the floor lookup missed a broadcast gain's tape node `p__layer` (and `p.map`).

## 2026-11-07 — p24 triage: engine readouts are p24's K = 0 case; the TP limit's trained-step fluctuation is now stated

gpt-6-pro's unverified answer p24 (origin/pro-answers): μP readouts have init std n^-1, so p24's Gaussian kernel is
K = 0 and the engine's readouts agree. Conditioning the reader on its training history is false (p24 Prop 3.1) and not
used; the affine-projection certificate is sufficient, not necessary, for a Gaussian limit (p24 Prop 9.1, reproduced
numerically). `tp/`'s fluctuation contraction runs at every step but its theorem covers
fresh readers only: stated in `claim_bridge.TRAINED_READER_OPEN`, trained readers open.

## 2026-11-07 — Coupled widths: the shared data stream gives most of the seed-noise cut; nesting gives no gate-level gain

Task 94, CPU, Llama, 32 seeds (`experiments/coupled_widths.py`, `coupled_optimum.py`, `coupling_stats.py`,
`nested_init.py`; theory: gpt-6-pro's P28 answer, unverified). Designs: independent (own seed per width and lr),
registered (seed s everywhere: data and per-width init already shared; the design in force), coupled (registered plus
nested init, exact marginals). Every level, power and count below is conditional on the measured covariance (Gaussian
simulation, not held out); counts are on the 20 seeds after a 12-seed control pilot and move by up to ×2 with the seed
set; simulated counts are estimates (Monte Carlo bands within about ±10 %, five non-monotone near the count;
`results/*/analysis.md`).

Gate 1a.1 (widths 128–2048, 10 steps; the four low-side rows are mixed, remainder 2.3e-5, 1 lack-of-fit df). Variance
ratio independent / coupled (registered / coupled) on the delta rows: successive differences 3.2–11.9 (1.7–2.0), lack-
of-fit numerator 8.1–20.5 (1.5–3.2), log-slope 0.7–2.6 (0.7–1.0); P28 eq. 12's nested prediction is within ×3.5. At
level 0.05 on the law the shipped F rejects ≈ 0 and a Hotelling F on per-seed residuals 0.044–0.053 (exact given the
seed-mean weights at remainder 0; a plug-in null at a remainder); against PROTOCOL's n^-0.3 decay at 32 seeds Hotelling
fires at 0.90–0.99 on the engine rows, the shipped F at 0.002–0.39. Gate counts at the family level with Llama's 204
conformance checks (shipped F simulated through `coord.low_side`, / Hotelling): independent 3403 / 4558, registered 1908
/ 1064, coupled 6881 / 2253. Best: registered + Hotelling (×3.2 fewer seeds than independent + shipped); every count is
set by the mixed-row remainder null, not noise. Nesting raises the shipped count; controls (init role norms, token χ²,
exact means) help the independent design and the coupled design's shipped count (6881 → 3386) and hurt the registered
one.

Gate 2.1 (toy: widths 32 / 64 / 128, 200 steps, a synthetic Markov source, 7-point half-octave grid). The drift
statistic's variance falls 11.8× from independent to registered; nesting raises it 2.3× (the shipped count, limited by
its 1 residual df, is unchanged). The shipped pipeline's simulated count (all 32 seeds' covariance, zero drift assumed,
every seed on the full grid) is 78 / 12 / 11 seeds; its residual SE has 1 df at 3 widths. It over-passes at +τ on the
measured covariance (0.067 registered, 0.073 coupled, at 0.05); the per-seed slope TOST holds (0.046–0.053) and needs 10
/ 3 / 4 seeds; the derivative contrast (eq. 66, h = 2 steps) 7 / 4 / 4. P28 Thm 21's ratio-free test (and its common-
optimum rejection): no certified decision in floating point at 3 widths, affirmative or negative (a near-collinear probe
gives a witness margin 4.53 where 70-digit evaluation gives T² ≈ 4.9e17 against 8.0); it would need verified evaluation
of its pencil, so it is not in the code. Init controls never help. The toy's engine optimum drifts −0.47 octave per
doubling: open, toy-specific until shown otherwise (task 96).

## 2026-11-07 — The first test of the engine's weak-force duration rule: 0.33 against one half, unresolved between p23's cap and spectrum law

**What it tests.** The 2026-10-02 γ = 0.36 was HyperP (`experiments/peak_horizon.py` at 424818eea, removed in #58
(300de25e7)), whose duration lr the engine leaves undetermined on its hidden matrices and unembed (weak force), so it
tested nothing. Here mup Adam with fixed betas
(0.9, 0.99) gets B^½ D^-½ on every parameter (`duration_gamma.engine_gamma`). That rule rests on the weak-force
convention A ∝ σ D^-½, which the engine asserts rather than derives. γ therefore tests that convention, against p23's
alternatives: a cap, or a residual spectrum. A signal profile A/σ ∝ D^-ω is another candidate.

**Setup.** Task 93, CPU, shipped path. d_model 32 with 5 seeds (d_model 64 with 3), seq 32, batch 16. The estimand is the
optimum of the seed-median val curve (the typical run). The seed-mean curve's optimum (the expected loss, which p23
Thms 5 and 7 concern) is reported alongside. A verdict "excludes" a value only when the percentile, basic and
jackknife-t 95% intervals all do.
- **γ (median / mean curve):** cosine 0.327 / 0.332 over 1k–32k; linear 0.414 / 0.318 and constant 0.566 / 0.395 over
  1k–16k. Every slope excludes 0 and none excludes ½. For cosine the bootstrap percentile interval [0.065, 0.337] has the
  point at its top (bias −0.05) and the basic interval [0.318, 0.590] holds ½. d_model 64: 0.17, not distinguishable.
- **Spectrum law (Thm 5) not excluded.** q is the bias decay L∞ + C t^-q of a constant-lr run, over the sweep's own lr
  time t = 2^k I_s T at the tuned peaks k, for T = 1k–16k (t = 9–67).
  - Batch 16: q = 0.46 [0.31, 0.61] at lr 2^-10 and 0.39 [0.08, 0.71] at lr 2^-9 (5 seeds each). The two lrs differ by
    0.02 in L(t) against a 0.13 drop.
  - Batch 256, lr 2^-9: q = 0.55 [0.28, 0.82] (5 seeds), excluding the 59/48 that Thm 5 needs for γ = 0.36. But at
    q's upper end Thm 5 allows cosine γ up to 0.13, which overlaps the percentile interval [0.065, 0.337]. Its L(t)
    sits 0.10–0.12 below batch 16's, so noise build-up dominates the batch-16 curves. Whether batch 256 is noise-free
    is unchecked (one batch size).
  - A single-seed GGN heat-trace q at step 800 (0.09 [−0.20, 0.37], mostly unconverged) does not settle it.
- **Cap (Cor. 4.1) not excluded.** The optimum is flat over 1k–4k and the cap fit breaks at 2.9k. The bend test (p 0.26)
  rejects a true cap 34% of the time at 5 seeds and 83% at 40, in a simulator at the measured operating point. That
  simulator does not reproduce the real bootstrap bias, so its calibration is approximate. The edge ratio is a lower
  bound (seed 0) and cannot exclude a cap.
- **Slow mode:** some (init, data) pairs train about 0.1 nats worse from early on, at some lrs. This separates the median
  and mean estimands.

## 2026-11-07 — Task-80 probe reruns contradict the engine on GCN's readout, CLIP's logit_scale, GAT and Swin's score path (open)

Reruns at 62b6d2ca8 (`results/arch_probe_r1/summary.txt` on `cl-reach-r1-probe`), before 17 later engine commits
(incl. #138: trained readouts, aligned readout exponent), so the probe numbers below are not at the current engine;
`validate.conformance` at width, exponents measured vs engine. The GCN readout was remeasured at 6332766e0 (below).
- GCN (4a / 4b, nodes as positions, 54 seeds): readout `head.bias` forward −0.48 ± 0.06 vs 0; a finite-size
  crossover, not an exponent miss (below).
- CLIP (12, 153 seeds): `logit_scale` param −0.45 ± 0.08 vs 0 (still underpowered: needs ~201 seeds); suspect S4, a
  learned log-temperature.
- GAT (4c, 113 seeds): 3 underpowered, no failures: `att` param −0.33 ± 0.09 vs 0, gathered gradients `getitem` −1.36
  and `getitem_2` −1.34 vs −1 (±0.08).
- Swin custom without the shifted mask (6a, 79 seeds): 7 failing, all the score path (`matmul`, `add`, `softmax`
  gradients −0.41 / −0.42 vs 0, query / key gradients −1.22 vs −0.75, `matmul` / `add` deltas −0.38 / −0.36 vs 0).
  Token-layout controls show the same misses.
- timm Swin (6b at 16, 65 seeds): 27 failing, score path (softmax / matmul / add gradients −0.46 to −0.48 and deltas
  −0.50 to −0.58 vs 0), `relative_position_bias_table` −0.53 / −0.56 vs 0, `head_flatten` forward −0.44 vs 0.
- Fuzzer seed 30 (after task 80's registry change): `W_probe_out` delta −0.33 ± 0.09 vs 0 under Adam / width (band
  0.23); not shrunk (todo).

None other is attributed; the engine's rules for these paths are not yet shown wrong or right.

Calibrated at `tests/test_conformance.py` (`GRAPH_SIZES` 0.3 -> 0.15, powered seeds, widths 32-128; held-out seeds
1000+):
- GCN node maps (all four aggregates, seeds 0-63): max |slope - exponent| 0.06 / 0.08 (seeds 0-63 / held-out), all
  powered and passing. GAT at init scale (seeds 0-612): 0.15 / 0.11, `att` param -0.51 / -0.44 vs -0.50 (the probe's
  -0.33 vs 0 was at training scale, not tested); `delta gelu` -0.15 sits at the allowance; a third set (2000+) gives
  -0.135, pooled 0.133 se 0.011, under it. The tests run the powered counts, 63 and 613 seeds.
- Biased readout (`MessagePassing(bias=True, outputs=2)`, index_add) at 6332766e0 (after #138, which leaves head.bias's
  derived forward at n^0; its delta passes): `head.bias` forward -0.46 se 0.055 (seeds 0-62), -0.43 se 0.06
  (1000-1062), vs 0. Attributed: a finite-size crossover. The output is W h (engine n^-1/2) plus the bias
  (n^0); the bias's base std is read from torch's draw of its two entries (`init_law.base_law`, a 1-df sample std:
  5-95 % range 0.005-0.19 around the law's 0.10) and came out 0.008, against W h's 0.086 at width 32, so W h leads up
  to width ~4000 (direct init: W h 0.086 / 0.061 / 0.039 / 0.020 / 0.011 at widths 32-2048, bias 0.007). The bias-free
  readout's forward measures -0.38 / -0.47 (engine -1/2). Same without the aggregation (`aggregate="none"`) and with 8
  outputs, where the read bias std is 0.092: sqrt(B^2 + C^2 / r) from the width-32 terms predicts -0.14, measured
  -0.14 se 0.03 / -0.17 se 0.03. With the bias drawn at std 1 (leading) every check passes at 250 seeds (`head.bias`
  forward -0.09 se 0.04 / +0.05 se 0.04, held-out); its init lowered by n^-1/2 fires (-0.61 / -0.44). Tests: that
  pass, its mutant, and the default bias tracking head.weight's derived n^-1/2. Open: the 2-entry read is a 1-df
  estimate of a base constant (pooling both draws' RMS, zero-mean by the F test, would give 4 df).

## 2026-11-06 — Step-0 forward rows are judged against the init-time forward

`Derivation.forward` reads a zero-init parameter at its grown size, an upper bound at init downstream. `tp.compare` now
judges step-0 forward rows against `onset.init_forward` (`_forward_at` with every zero-init parameter zero, an untrained
one included: it stays zero, no stand-in growth, also in `onset.orders`); a too-small init downstream of a zero-init bias
is real again (it was an open "bound" row). "bound" remains only where the zeta limit refuses.

## 2026-11-06 — A norm's eps crossover is carried per row; a change built through a fixed-size update is not built

TP sweep F4 (hf_gemma / hf_gemma3, 1074 rows): the tied embedding's readout init n^-1 with Gemma's sqrt(d) factor
puts the first RMSNorm's input at n^-1/2, so its eps (1e-6) outgrows the moment; the limit (r -> oo) is eps-dominated
(ln n^-1/2), the engine's exponents hold below r ~ eps^(1/e) = 1e6 (moment read at 1). Both right in their regime;
the LP cannot avoid it (the tied readout's stability fixes sigma; nondegeneracy already reports the vanishing read).
The eps note is now a "below" `Crossover` (claim `norm eps dominance`, magnitude only: the moment's base value is read
at 1) at the norm's forward row, closed over the rows reading it. The reference limit runs in the derivation's regime:
a norm's eps is held at its derived moment's scale (`LimitModel.eps_moments`), so those rows are judged (hf_gemma: 319
agree / 1 real under SGD), and planted faults on either side of the norm stay real; "crossover" is left for below
crossovers no limit rule holds. Exposed: hf_gemma's init `logits` (engine r^0, TP r^-1/2), open. TP side, open: the
limit's regime choice for a fixed eps is `program.symmetry`'s homogeneity probe (rtol 1e-9, so any eps above ~1e-9 of
the moment dominates), not `REACH`. F7 (copy_sum frozen, 9 rows): not activation alignment (no op reads it) but the built-part
approximation: a W^T-built gradient summed into a fixed-size tensor (V's update) carries W only through moments (Z-dot
of a scalar), so W_out's share is now none; W_out's init rises to n^-1/2 and TP agrees on every row. That moves V's
CLT gradient order from n^-1/2 to n^0 but builds no common part (the iff of the copy-sum finding stands): finite
width, 3 seeds, Adam / SGD, r = 4 .. 128: slope -0.04 at init and after two steps, mean fraction x sqrt r flat
(1.05 -> 0.89), against 1.4 -> 7.2 with trained consumers. `tests/test_copy_sum.py` now derives its orders from the
engine (`gradient_scale` init / training) instead of writing them.

## 2026-11-06 — Onset read every step at the grown forward; a zero-init parameter is zero at step 1

Sweep F1: `onset.orders` read every step's forward at the derivation's (each zero-init parameter at its grown size,
`LINEAR_ZERO_INIT_GROWN`), but at step k the forward is theta_(k-1)'s. On `x → W_in → relu → W_h1 (1/n init) → zero
bias → relu → W_out` the readout's input is W_h1's alone at step 1 (n^-1/2), so TP's step-1 readout update is n^-3/2
where onset said n^-1 (SGD and Adam). Fixed: step k reads the forward at the parameters' grown parts so far; one still
zero is read as its limit (its grown part times ζ^-1 on a fresh axis, one forward pass, then ζ → ∞ faster than every
axis; refused where a forward rises), a tensor still zero keeps its upper bound. The fixed point is the
derivation's; orders now match TP on that row and stay ≥ TP on its step-1..3 rows. The same limit is an init-time
forward reading downstream of a zero-init parameter (the "bound" rows of the entry below).

## 2026-11-06 — The engine's init forward is an upper bound downstream of an exact zero or a grown size

Sweep F1 / F10 (`tp.compare`): exponents have no additive zero, so the engine reads an exactly zero tensor (a `zero`
op, a zero-init linear) at its source's size and a zero-init parameter at its grown size, and every forward computed
from them is an upper bound at init (`compare.init_bounds`). TP smaller there at step 0 is a convention at the zero or
grown op itself; downstream it is an open "bound" row, checked from above only: a too-small init there shows only in
later gradient / delta / update rows (a planted W_out init r^-1 too small: its forward row is "bound", grad h1 is
real). The engine has no init-time forward reading downstream; one would close these rows. Step-1 updates that read
the grown forward (`onset.orders` via `solve.state`) are a separate onset bug. A cancelled parameter's update (b_k,
softmax shift) is onset only where `EXACT_CANCELLATION` is stated (Adam); under SGD its steady r^0 claim stays real.

## 2026-11-06 — A sum over a growing dim conditions on fixed-size sources: W (Wᵀ c) is coherent

Sweep F2 (zoo `tied_roundtrip`): W (n -> fixed code) applied to Wᵀ c, c = V1 x fixed-size, read forward n^-3/2 where TP
has n^-1 (logits diverge under SGD). Given c, Σ_i W_ki W_ji c_j has the LLN diagonal n σ² c_k; the coherence verdicts
read the parity of the whole product, so c's source V1 made it odd (CLT), and "vanishing Z-dot" was stated wrongly.
Fixed: linear, contract, mix and delta_rule verdicts drop the fixed-size parameters' keys (`provenance.without_fixed`):
such a draw is shared by every term whatever reshapes follow. No Z-dot machinery is needed for a one-sided matrix: its
rows are initial vectors and the diagonal is their moment. The same bug hit contract / mix / delta_rule on
Wᵀc1 · Wᵀc2 (all now agree with TP; derivation golden unchanged). Dropping by the summed dims' names (TP's
`Layout.along`) is unsafe: a reshape merging growing `heads` into `d_model` makes independent q, k scores read coherent.
TP had that flaw (r^0 merged, r^-1/2 unmerged); its sums now read a summed dim as every growing dim a reshape's factor
segment links it to (`Layout.linked`; a scale or permutation links none). The links are graph-wide by dim name
(conservative: one heads -> d_model merge makes every d_model sum read heads sources as varying).

## 2026-11-06 — Hyper-connections under Muon (F11): an init copy deviation the transient orders read as trained

Fuzz 28 (embed → expand → stream → W_res → sinkhorn(eps 0) → hyper_residual → mix → W_out): W_res's init gradient TP
r^-3/2, engine r^-1 at step 1. Not a nondegeneracy (no expectation is small by accident; the deficits are exact orders,
and `tp.compare` leaves every row real). The first block's W_res gradient is exactly zero (identical copies,
`first_block_null`); in block 2 the copies differ only by the write weights p = W_pre·stream, a fixed-size readout
whose mean is exactly zero by W_pre's sign symmetry (r^-1/2), so the centred mixing gradient is r^-1/2 below what the
transient orders read with the trained copy deviation (`Derivation.deviation`, W_pre@copies 1). After step 1, dL/dp's
common part needs W_out aligned with x, built through collapse ∝ p: a product of two initially small factors, so the
deficit may close only after a width-dependent number of steps (not verified). Open: transient orders with step-k copy
deviations and propagation shares.

## 2026-11-06 — A gate's training-built common part is real but below the limit's particle floor (F3)

Sweep family F3 (TP smaller after step 1: a scalar gate / router / head-shared gain read against a growing vector).
Minimal case `h + expand(sigmoid(W_gate h)) · W_f h → ln_f → head` (`tests/test_tp_reference.scalar_gate`). The
gate's gradient is δ_c = g_y,c · f_c (an inner product over width); at init its LLN mean is exactly zero (the head's
sign symmetry), n^-1/2 (engine and TP agree). After step 1, to first order in the step: δ_c ⊃ g_c·Δf_c with
Δf_c = -η Σ_b s_b K^h_bc g_b, whose mean has the b = c term ∝ (1 - 1/K) tr(J J^T) > 0; plus Δg_c·f_c through
Δhead = -η Σ_b e_b z_b^T, where ln_f's radial identity J_c^T z_c = 0 removes exactly the b = c term (only that one). No
identity cancels the rest: the expectation is nonzero, not a missing precondition. Measured: at finite width (16 seeds)
the seed-mean of δ at θ1 is 0.020 rms, flat over widths 256..4096, while the seed spread falls ∝ r^-1/2; the limit
reads r^0 (0.017) at 1024 particles and r^-1/2 at 32. The mean is about 0.04 of the per-coordinate spread at width 16,
below the 32-particle floor (0.26 sd), so `_split_null` takes the sum as zero-mean. Without ln_f the b = c head term
survives and the limit resolves it (the controls). Not certifiable by low-dimensional quadrature (a joint law over the
batch through softmax, norm and sigmoid, data- and lr-dependent): stated per sum on the parameters whose gradient order
it sets (`solve._copy_stated`), and `tp.compare` marks a TP-smaller row "nondegeneracy" (open, not agreement) where the
engine's orders with that stated mean zero give the limit's order and the limit tested the sum against zero at that
step (`onset.common_parts`, `orders(reading=)`; floors are now per training state). The q/k-norm gains are the same
class through their stated broadcast gradient mean (zoo transformer, Adam: all four non-agree rows become open, floor
0.81 sd); their mean is open: at finite width (SGD, 8 seeds) a seed-mean above the seed noise shows only at width ratio
16 (layer 0, step 2: 0.0023 against a spread of 0.0033), too few widths for an exponent. Left real: the step-1
`delta W_gate` rows (r^0 vs r^-1/2) read the steady propagation share of Δh along W_gate^T, built from a gate gradient
still at its init scale (`TRANSIENT_PROPAGATION`), not this part.

## 2026-11-06 — Normalised top-1 routing gives the router no gradient; the zoo's top-k MoE had a dead router

TP sweep F9: `topk_moe` (sigmoid gates renormalised over k = 1 selected expert) read its router's gradient exactly zero
while the engine derived an lr (45 rows). The weight s_e / s_e is the constant 1, so the scores' gradient cancels for
any N (in floats a rounding residue, `exact cancellation`); k = N > 1 normalised is live (only the scores' scale is
invisible). `Route.invariance` gives the scores `ALL` where its (projected) k is fixed at 1 (`route.constant_weight`);
a tensor the loss ignores carries no gradient in onset and the derivation (`onset.loss_ignored`). A parameter the loss
reads but no gradient reaches (this router, a stop-gradient or detached use, a parameter the loss is invariant to
such as gpt's key biases, which had an lr: `onset.untrained`) is held at its init like a frozen one: init rule, no lr,
no update variable (since task 77's merge `solve.unstepped_graph` freezes it, a zero-init one's identity op dropped). TP then agrees on every row
(SGD, Adam, Muon), the key-bias graph included. A reference
k = 1 with k growing is an issue; where k does not grow on some axis (moe_block's old reference, experts ray) the
router has no single rule and derive refuses, so moe_block's reference is now `MOE_BASE`'s k = 2. The zoo model now
weights by the gates themselves (MSSP's, `docs/papers/moe_mss.md`; μP-MoE's top-k of a softmax), with the same router
rules; Complete-μE renormalises, so its comparison runs at a reference k = 2 (same rules). Left: on the unnormalised
model, step-1 `delta gate/scores` r^0 vs TP n^-1/2 (transient orders read the steady propagation share).

## 2026-11-06 — A feature reduction's coherence is per summed dim; the engine reads it for all of them

Fuzz V3: the TP limit of `feature_reduce` mapped the particles (no count factor, a centred sum's Monte Carlo residue
kept at O(1)). Fixed: a sum is LLN along the summed growing dims and CLT along those an odd source of the part varies
along (`Layout.sum_of`, shared by every TP moment and gradient sum), and a centred sum that is roundoff of an exact
zero (layer norm, then a mean over its features) reads as zero. The engine's `FeatureReduce.init_parity` gives one
coherence flag for the whole reduction: a centred W x copied along a second growing dim (expand) and summed over both
reads coherent (LLN) over both, so the engine derives forward n^0 where TP and finite width give n^-1/2 (an upper
bound, not exact). Splitting it needs a per-dim size in the rule (`linear_reduction` takes one), not a small change;
open. Conversely a reduction of an exactly centred tensor (a layer norm's mean) reads as CLT, and its sum over width
makes the derivation infeasible ("sum is O(1) at init") though the sum is exactly zero. `predict` and `run` also
dropped a fused constant (`x.mean(-1) * c`, `x.sum(-1) / width`; position reductions alike): one multiplier now.

## 2026-11-06 — Onset's step-1 attention-score change: a layer-0 deficit no derived condition isolates

Fuzz V4: on a 1-layer transformer (SGD and Adam) the TP limit's step-1 `delta scores0/probs0` is n^-1/2, onset's r^0;
from step 2 they agree. Δq0 is Θ(1) from the input's change through W_q0's init, independent of k = W_k0 a (CLT);
only the part built through the scores' own backward (dq = Σ dS k) carries k, and that backward is at its init scale
(n^-1/2) at step 1. Reading only that part aligned (`provenance.aligned_parts`, reverted) matched layer 0 but read
layer 1 of a 2-layer transformer at n^-1/2 where TP has r^0 at step 1 (robust at 128 / 512 particles), although the
layers' TP gradients and updates have the same orders. So the rest of Δq is not independent of k in general, and
lineage does not separate the layers (in both, Δq's rest and k share the embedding's and earlier blocks' sources).
Open: why layer 1 is aligned at step 1. Onset keeps the aligned reading, an upper bound; a test pins onset ≥ TP on
every step-1 change of 1- and 2-layer transformers.

## 2026-11-07 — p24 triage: engine readouts are p24's K = 0 case; the TP limit's trained-step fluctuation is now stated

gpt-6-pro's unverified answer p24 (origin/pro-answers): μP readouts have init std n^-1, so p24's Gaussian kernel is
K = 0 and the engine's readouts agree. Conditioning the reader on its training history is false (p24 Prop 3.1) and not
used; the affine-projection certificate is sufficient, not necessary, for a Gaussian limit (p24 Prop 9.1, reproduced
numerically). `tp/`'s fluctuation contraction runs at every step but its theorem covers
fresh readers only: stated in `claim_bridge.TRAINED_READER_OPEN`, trained readers open.

## 2026-11-06 — Measured slopes sit off their exponents at small sizes beyond the seed-set band

Gated by the calibrated seed-set band (`tests/slope_null.py`), these slopes miss the engine's exponent by more than
seed noise. Each offset is measured on held-out seed sets disjoint from the gated ones (the range is stated beside it)
and recorded with its standard error (`slope_null.misses`: gated around engine + offset at the two-sample band, failing
when stale): a regression tripwire that bounds nothing, not a test of the exponent. Where held-out and gated sets
disagree on whether an offset is beyond the band, it is gated apart as a strict expected miss
(`slope_null.expected_miss`; the `*_EDGE` sets). The source is subleading terms at the sizes run unless named; none is
derived. The offsets live in each test's table:
- `test_depth_tied` `FORWARD_OFFSETS`; `test_hyper_depth_tied` `TIED_OFFSET`.
- `test_propagation_measured` `RESPONSE_OFFSETS` (untied at L^-1: the decaying sum is still being added).
- `test_depthmix` `ZERO_QUERY_OFFSETS` (tied reads reach the entries' scale by L = 256).
- `test_muon_rank` `K_OFFSET`, `RAY_OFFSETS` (rank's finite-K terms).
- `test_second_moment` `ROWS_OFFSET`; the sign estimator follows claims.SIGN_UPDATE_COHERENCE's exact finite-P law;
  the factored estimator's limit is unverified (no remainder bound).
- `test_precision_accumulation` `OFFSETS`, `BAND_EDGE`.
- `test_dropout` `MLP_OFFSETS`, `MLP_EDGE`, `STACK_HALF`, `STACK_ONE` (open).
- `test_gain_lr` `LOGIT_NORM`, `TRAINED_OFFSETS`, `TRAINED_EDGE`.
- `test_rule_findings`: score-parameter steps on spread attention under Adam (open).
- `test_lipschitz` `GROWING_EDGE`, `NORM_OFFSETS`, `NORM_EDGE`; certified constants' convergence to their exponents
  is unverified: no bound on their subleading terms is derived.

Precision: the standard rounding-error model on the same terms' exact partial sums predicts each fp16 and fp32 error
slope (paired per seed set), except stochastic rounding of positive sums (+0.017, the u K stagnation regime) and the
route normaliser (+0.03 to +0.04, open); round to nearest's error of squares exceeds u√K at K = 2048.

Not finite-size, and not gated at the allowance:
- Gradient peak (`test_gradient_peak`): without the peak rule W_r's first-step slope is 0.47 ± 0.011; the engine's
  exponent for that lr is a worst-case bound, 1.0, not attained by W_r (strict expected miss); embed attains it.
- Dropout on attention probabilities along seq 16..128 (shipped path, init): -0.124 ± 0.008 against 0. A differing
  assumption: nearby positions' values are correlated (`Assumptions.value_independence` beta < 1); beta is not
  measured, so the slope is not derived (open; strict expected miss).
- The gain step's second-order remainders (`test_gain_lr`): their exponents are not derived (open); the test checks
  only that they fall below the first-order term, with no power check.

## 2026-11-06 — A wrong rule of a primitive's own fails its case except in seven directions, one of which is an engine error

`test_primitive_case_fires_on_a_mutated_own_rule` shifts each rule (forward, delta, backward, parameter gradient) of
each case's primitive by n^±1/2 along the case's axes and requires a refusal, a failing gate in some run, or an explained
silence (equivalent mutant, only identically zero outputs changed, or a derived bound open on the side moved to, in the
baseline too). Seven directions stay silent unexplained (strict expected misses, `UNSEEN_MUTATIONS`):
- sinkhorn delta up: the raised rule re-derives a self-consistent init (forward W_logits engine = measured), so the case
  cannot tell the shipped rule from √n larger. `claims.SINKHORN_STEP_DERIVATIVE`, the rule's source, is an upper bound
  (`Sinkhorn.first_step_excluded`), but no derived bound (`bounds`) covers that check.
- depth_stack backward, both signs: the case's declared deviation on the embedding's gradient (open above, measured
  about 0.5 above the engine) is the size of the +1/2 shift, and also hides the -1/2 one. It is an engine error, not a
  profile. At init, with uniform read weights (zero queries), same-scale sources (no branch multiplier) and a norm
  after each read, entry s at depth L gets G_s^2 = G_out^2 / (rho^2 (L+1)) + sum over reads r at l > s of
  G_r^2 / (rho^2 |sources_r|) (rho the sources' RMS: the norm multiplies by |sources|^1/2 / rho, the block's sublayers
  restore rho), so G_s ~ G_typ (L/s)^1/2. This assumes K = sum c_r^2 / sum f_r^2 = 1, the sublayers' backward over
  forward mean-square gain; GELU gives K <= 1.07, an extra L^((K-1)/2) <= L^0.036 on the first entry. Measured (Muon,
  8 seeds, 2-128 blocks): embed gradient 0.22-0.26, slope +0.036 (consistent), local slopes -0.11 to +0.24 with no
  drift; its parameter gradient +0.02. Fix: depth_stack's backward for an entry at position s is the stack's gradient
  times (L/s)^1/2: G L^1/2 for the first entry, G for s ~ L. Not a one-line change: the stack's backward has no
  per-position profile. The training (coherent) reading is not derived. The executor records the stack as its first
  entry, so the stack's deviation stays after the fix. Strict xfail:
  `test_the_first_entrys_gradient_is_set_by_the_early_reads`. Fixed: 2026-11-15 'A depth stack's gradients'.
- feature_reduce backward down (W_in's gradient) and sink_softmax parameter gradient down: the shifted exponent stays
  within the allowance plus the margin, so those cases are underpowered at n^1/2 (about 400 and 55 seeds needed).
- score_bias delta down and depth_read delta down: the derivation changes (depth_read: its own-change exponents) but no
  checked exponent does.

## 2026-11-06 — Attention-mask nulls: 213 of 240 powered, 17 unresolved and stated by their rules, none contradicted

Refines 2026-11-03. Nulls of `test_attention_mask_signals` inside the budget were skipped as powerless; each now also
reads `_nearer`, the execution's signed distance from the midpoint of the shipped and mutant predictions, counted only
where half the mutant's displacement exceeds the shipped prediction's measured residual. The coherence family gains an
identity-covariance mutant and, on the zero-slot cases, the slot mutant (the zero key read as a Gaussian key).
- Unresolved, each stated unconfirmed by its rule where it fires (`softmax.ScoreRows.unconfirmed`):
  - the zero slot's key-slot mean square at T = 4 and its effects on W_k's RMS and W_k / W_v step coherence;
  - the mask's effect on W_v's step coherence and on W_q's RMS over 8 windowed keys;
  - the query gradient's cross-row correlation on unmasked keys at i.i.d. targets (resolved at the skewed law).
- Equal (no null; asserted, with the rule's statement): W_q's step coherence on fully visible rows is the identity's
  and the Gaussian-key reading's value exactly (at an identity Jacobian Gram matrix the formula reads only the kernel's
  diagonal).
- None contradicted.
The budgets stay unverified (`UNVERIFIED_SIGNAL_BUDGET`, `UNVERIFIED_RMS_BUDGET`; todo "Bound SCORE_ROWS's error"): the
law's error is a term beyond the row law, not identified, and the measured deficit grows with T.

## 2026-11-06 — The release "write" role was gauge-dependent: under unit scaling the lr-sign rule called residual writes "hidden"

`experiments.release.arms.engine_roles` read "write" from a negative depth exponent of the derived lr. The unit gauge
moves the depth factor into the multiplier, so there the residual writes (Llama `wo`, `w2`; DeepSeek `wo_b`, MoE
`w_down`, `shared_down`) had no lr depth exponent and were labelled "hidden". The role is now structural: the output
is carried into the residual stream (`roles.stream_contacts == {out}`). Checked on the tiny llama and deepseek configs:
the μP gauge's roles are identical to the old rule's, the unit gauge's differ exactly in those parameters. No recorded
result is affected: no golden, test fixture or committed result holds unit-gauge role scans (the xroles stage had not
run).

## 2026-11-06 — The positions-incoherent SGD step's P^-1/2 is not derived

An SGD step of the use mean over P positions on incoherent gradients (noise targets) moves h1 like P^-1/2 (the
step's noise; test_rule_findings `test_sgd_lr_holds_for_the_use_mean_step`). The engine's init-scale reading
(`ParamResult.grad_init`) gives this on attention, where the positions are a tensor dim (seq^-1/2), but keeps P^0 on the
`Graph.positions` axis, so there it is pinned, not derived. Open.

## 2026-11-06 — A readout after a prefix sum over a growing width moves n^-1/2 below the aligned reading (exact under sign updates)

Measured (`validate.conformance`, W_in -> cumsum over the width -> W_out, widths 32-512, 24-40 seeds, init gradient
scale): the prefix sum's own change follows the aligned reading (slope -0.06 to -0.10, engine 0), but the readout's
change is n^-1/2 below the engine's Theta(1) (Adam -0.60 se 0.04, Muon -0.54 se 0.02; -0.61 at step 8, so not a
first-step effect). Each row of a width prefix sum is the feature-reduce sum the aligned reading (ALIGNED_CHANGES)
covers, but W_out's init map reads the change dy = C dh, built through C^T W_out^T, and the prefix-sum matrix C is far
from orthogonal: the backprop alignment that makes W dx Theta(1) for a matrix's input does not pass through it, and no
rule derives what does. Closed form under sign updates Δh = η sign(C^T w) (w's entries n^-1/2): the readout moves by
η ||C^T w||_1 ~ n (each partial sum (C^T w)_j is a random walk of size ((n - j)/n)^1/2), while the aligned reading
adds those sums coherently, n^3/2: exactly n^-1/2, so -0.60 +- 0.04 against -0.5 is a small-width correction. `scan`
therefore refuses a cumsum along a growing feature dim (it now rules fixed extents only).

## 2026-11-06 — exp of an unbounded input is Theta(1) in expectation, its typical value only past width ~e^(2v)

`exp`'s rules are proved on a bounded input range. Per op the derivation states that range where the graph bounds the
input (`bounded_input_range`), else a sub-Gaussian law at init (`subgaussian_input`: a linear map of a bounded input,
or of a sub-Gaussian one over a growing fan-in; dense data bounded under `bounded_data`), and refuses heavier inputs
(exp of an exp, of h·h, of a loaded buffer). For Gaussian x of variance v, E e^(2x) = e^(2v) is Θ(1), but the mean
square over N entries reaches it only past N ≈ e^(2v) (the random-energy threshold); below, it is ≈ e^(2√(2v log N))/N.
The zoo `mlp(act="exp")` (v ≈ 7.4) measured +0.76 ± 0.13 against 0 and is now refused; v = 1 and exp ∘ tanh are
measured as derived, and v ≈ 9 fires the gate with a v ≈ 1 null clean. v is a base constant, so the crossover is
stated, not derived.

## 2026-11-06 — One coordinate of a width-scaling axis is a readout, not a hidden coordinate: refused

`h.unbind(-1)[k]` (or `h[..., k]`) of a width-n axis traced since 2026-10-22 (the injective scatter backward gives
the right gradient RMS, n^-1/2) and derived `mid` in `y = (mid relu(up x))[k]` as a hidden matrix: init n^-1/2, Adam
lr n^-1, and `up` at lr 1. But only row k of `mid` reads into y, so it is a readout of fan-in n, and `up`'s update
is aligned with that row: Δy = mid[k]·Δh ~ n^-1/2·n = √n under the derived rules. The per-tensor exponent cannot say
that one row of a parameter is a readout. Selecting 1 of n width-scaling coordinates is now refused at trace time;
a fixed-extent axis (q / k / v) and a fixed fraction (slice, split) stay supported.

## 2026-11-06 — Top-k flips set the routed change where the score step vanishes over a fixed margin

Task 86 (p22). A top-k step is H (selection held) plus J (re-selection). Through the public API
(`experiments/route_flips.py`: sigmoid router, 8 experts, top-2; 6 seeds, 99.7% t bands, FPR on 10 held-out seeds,
power >= 0.99 against the competing exponent):
- tokens: the duration schedule shrinks the router's step r as D^-1/2 over a fixed margin; H follows r (-0.500), the
  flip fraction r / G (-0.509), J and the routed change its root (-0.252, -0.256), not the held -1/2; β 1.02;
- width: the margin is n^-1/2 (-0.472) against a Θ(1) step, so the flip fraction rises ("vanishing fraction" was
  false); the routed change (+0.085) and step (-0.21) miss the derived 0 at widths 32-256 (preasymptotic, xfail).
The route's change now adds J at the stated margin law's β, an upper reading (the Gram hypothesis is unchecked); only
the routed change along tokens moves. A normalised one-member route's router has an identically zero gradient
(float64 5.7e-20 vs 1.0e-3 at k = 2). Boundary avoidance on a vanishing-margin ray with N - k >= 2 stays stated, with
task 95's measured caveat (the tie survives on the engine's own router, slopes -0.46 / -0.50 against -½); not
certified: biases or a common update keep the margin, a task-loss probe separated it.

## 2026-11-06 — The gain-1 cycle's mixture bounds a feedback expansion's RMS

Refines the gain-1-cycle entry below (HyperFeedback claims, p18). Two executed stacks of hyper-residual blocks differ by
Σ_k z^k V_k at z = 1, z a marker on the mixer feedback and V_k the part with k feedback passes. In z, the state's RMS²
is (1/(nd)) Σ_(i,j) ⟨V_i, V_j⟩ z^(i+j), with cross terms of either sign, and RMS ≤ Σ_k |z|^k RMS(V_k), equal for
z ≥ 0 when the V_k lie on a common ray; at z = 1 this bounds the executed stacks' difference
(`executed_stack_rms`). This concerns the expansion in z, not the engine's row, a law in y; z is not
identified with y^(μ/p). The conclusion (law undetermined, fit the tied row directly) stands.

## 2026-11-06 — Executed Sinkhorn's column sums converge to 1 − ε, with proved n-free sensitivity ε C ρ^(K−1)

gpt-6-pro's p19, formalised on `Ops.sinkhorn` (claims.SINKHORN_COLUMN_SENSITIVITY, task 83), says three things.
- The executed column sums tend to 1 − ε, not 1: the defect from one tends to ε. This lies inside SINKHORN_EXECUTED's
  defect band [ε/(T+ε), ε/(m+ε)], since m ≤ 1 − ε ≤ T, and refines it: |c_K − (1 − ε)| ≤ ε D/(h+ε) q^(K−2).
- The column sums' logit gradient is ≤ ε C ρ^(K−1) in ℓ1 (sup over |E| ≤ 1), with C, ρ < 1 independent of n and K,
  and of ε on ε ≤ 1/2. So the copy rule's fixed-count hypothesis is a theorem, under bounded logits. Read per entry
  (the rules' RMS exponents) the bound loses a factor n: a declared iteration growth still allows C a matrix-size
  factor.
- The derivative is nonzero at every finite K, even at uniform logits (p19's closed form, checked against autograd but
  not formalised): the defect is small, not zero.

The proof route differs from p19's. The rate is proved at H + 1 by Taylor interpolation of a K-uniform second-derivative
bound, not at H through the fixed point's derivative. Real arithmetic: float rounding is not covered.

## 2026-11-06 — Ties are nearly everywhere: almost every row a crossover reaches mixes a claim-free path with a claim-reading one

Probing every crossover of both release models (engine and μP arms), the lowered small probe leaves almost every reached
row unmoved while the raised one moves it (down 0, up 1): llama's logit and stream changes, DeepSeek's head, keymask_1
and mix_5 (engine) and its stream changes, which also sit on a gain-1 cycle. So the rows are not pure powers of the
claim, and `Reach.law`'s single power was exact for almost none of them. Such a row sums paths: RMS² =
Σᵢⱼ⟨Vᵢ,Vⱼ⟩z^{i+j}, a polynomial in the paths' claim factor with a Gram matrix (paths can cancel) that the
initialization, optimizer and exponents do not determine (gpt-6-pro P18, Theorems 3 and 5; unverified). A two-path
tie with z² = 1 + βu has RMS² = A + B + 2C + (B + C)βu − Cβ²u²/4 + Cβ³u³/8 − 5Cβ⁴u⁴/64 + …: it departs from a pure
power only through the correlation C, which is free, so a truncation's bias on the leading term has no derived sign.

## 2026-11-06 — Gate 1a.1's mixed-row null must carry its law's remainder: Llama needs a sixth width, DeepSeek's decoder stream cannot be shown free of slow decay

Gate 1a.1 fits a mixed row's RMS² as a series in u to the highest order the widths identify (third at 128–2048) and
derives its seed count so the lack-of-fit F sees an n^−0.3 decay. The truncation remainder is a fixed misfit whose F
noncentrality grows with the seeds just as the decay's does, so at the derived counts the F failed correct mixes (an
independent review: 19× the level at 1912 seeds). No measured quantity bounds the remainder (paths can cancel), and a
pilot-estimated bound would absorb a real decay, so the null now rests on a stated family: nonnegative path correlations
and β at most the crossover's own reading, ratio^(p·gap). The tighter β ≤ 1 (the series' radius) is contradicted by
Llama's logit slopes (−0.17, −0.23 against a family maximum of −0.11). Within the family the F is tested at the
noncentral quantile of its remainder bound, calibrated at any seed count. The cost: at 128–2048 the μP logit change's
decay residual barely exceeds the bound (2.5 vs 2.3·10⁻⁵), so Llama needs 108 258 seeds; with 4096 added and the order
held at third, 59 (measured pilot). DeepSeek's decoder stream (a 4-mixer cycle, crossover ratios up to 25) has a bound
(0.03–0.13) far above its decay residual (≤ 3·10⁻⁴) under every option, so it cannot be shown free of a slow decay at
any count; a narrower family would not come from the derivation, so the row keeps its other tests, unpowered against
slow decay, and DeepSeek's count (15 555; 318 projected with 4096) comes from the rest. Pilot plug-ins give a count a
90% range of about ×0.3–8.7.

## 2026-11-06 — mHC depth rules match p21; mixing-only gradients are upper bounds; Sinkhorn ε reads at depth scale

Against gpt-6-pro p21 (unverified), on the mHC conformance graph and DeepSeek-V4 (reduced):
- Writes L^-1 (coherent); gate α, mixer projection and bias: init and Adam / Muon lr L^0, SGD lr L (p21 Lemma 15).
- Fixed: for ε > 0 the Sinkhorn copy rule kept the logits' whole gradient. SINKHORN_EXECUTED bounds the copies'
  source-constant logit cotangent at fixed n, K by ε times a 4^K-type constant, so a depth-transferred ε ~ L^-1 reads
  as ε = 0: W_res / S_res (V4 `hc.alpha_res` / `base_res`) SGD lr 1 → L, Adam ε 1 → L^-1; the mHC `fn` slice
  gradients bracketing Muon go [L^-2, L^-1, 1] → [L^-2, L^-1, L^-1].
- The mixing contracts the streams' disagreement, so parameters whose every path to the loss enters it act on the
  output through the sums' defects only. One Adam step of these alone, each arm on `conformance_graph(random_biases)`
  with its own derivation: output slope −0.93 ± 0.17, stream −0.94 ± 0.09 in L = 4..32 (3 seeds; permutation null
  ±0.63; engine 0); branch-only and all-parameter arms inside their nulls. Their gradient is already an upper bound
  (`SINKHORN_STEP_DERIVATIVE.unattained`), so SGD's lr and ε for them are bounds, now stated on their rules
  ("one-sided gradient coefficients"); Adam / Muon lr are pinned by the logits' bounded change.
- Leak: per block the consensus keeps ≤ n/(n+ε) (K ≥ 2), ~1 − ε near double stochasticity; loss ≤ 4e^(8H)·L·ε.
  L·ε/n ≪ 1 is only necessary. Exact for identical copies, leading order with disagreement.
`experiments/mhc_depth_checks.py` (CPU).

## 2026-11-06 — One-step changes along a sequence tied to width fall below the engine, even at fixed memory (open)

A decayed delta-rule scan (memory 1) with its sequence growing with width, Adam, one step: every change measures below
the engine's exponent, by 0.36–0.47 per tensor at seq ~ n (o −0.64, W_out −1.11) and 0.21–0.27 at seq ~ n^1/2. Neither
the CLT reading nor `Graph(positions=seq)` removes it, and it is not Adam's ε: at ε = 1e-16 ~0.35 remains (ε reaches
only the β / decay input chains at the largest width, ≤ 0.12). The input layers' miss tracks the fixed input dim (ε
1e-16, seq ~ n): −0.07 / −0.35 / −0.47 at in = 16 / 256 / 2048, as if Adam's sign-like step of a gradient summed over
T ~ n positions aligned with each position's input like T^-1/2 down to an input-dim floor, a crossover the engine
does not model; o and W_out keep a further part (−0.43, −0.93 at in = 16). Open. Gated as stated deviations with caps
from held-out seeds (`test_a_growing_memory_along_width`).

## 2026-11-06 — A scan's memory is min(sequence, decay horizon, erasure horizon); an erasing scan's growing memory is refused

GA2-P-2: the delta rule's memory defaulted to fixed with neither decay nor erasure, where S_t sums every s <= t. It is
now one structural rule, min(seq, Θ(1) with a decay, dk with erasure), the erasure's init horizon being
dk / (β‖k‖²(2 − β‖k‖²)); the init read follows it (measured against `predict`'s exact value, seq = dk² included).
Prediction change: unerased, undecayed linear attention gets W_v seq^-1 n^-1/2, lr seq^-1 n^-1 (was n^-1/2, n^-1); along
width with seq tied to width it conforms up to the common miss above. An erasing scan whose memory grows does not: over
that miss its value change is 0.65 (seq ~ n) and 0.39 (seq ~ n^1/2) below the rule, its read change 0.87 below even
the CLT reading at seq ~ n. It is refused, decay or not (in=256, own inputs; the earlier in=16 misses were the shared
input's coherent part). Why the erasing change rules miss is open; their memory factors are unreachable meanwhile.
GA2-P-7: `predict` capped the decay's RMS at 1. Under independent, i.i.d. keys and gates and a fixed key length the
init moments are exact, erasure included; a fluctuating key length or an associated decay reads low, a geometrically
growing state or an impossible gate law is refused.

## 2026-11-06 — Sign's K0 = 512 excess is attributed to finite memory; fixed Lion and Muon are consistent on heavy ball's fixed-class null

The sign rule lr ∝ (B/D)^((1+a)/2) is p16's λ = hK → ∞ limit (h = 1 − β; unverified answer). For Gaussian innovations
B cancels exactly (p16 §2), so the fuzzer's B path at K0 is its K path over K0/4..K0 (+0.790 [0.763, 0.817] vs
+0.795 [0.769, 0.821]). The excess is consistent with an O(H~²/λ) finite-memory effect (H~ = H√D/σ; the CIs overlap and no SDE variant fits every row): the EMA's mean-to-noise ratio
(0.5–0.9 at K0 = 512, a = 1/2) saturates the readout. An SDE keeping only the drift's saturation
(`experiments/fuzz/sign_sde.py`) reproduces the λ ≥ 11 slopes, but same-order corrections (covariance saturation,
EMA lag, zero start) are dropped and move the prediction by up to ~0.08 (0.15 at the strongest force). The evidence
the rule stands is the measured trend at fixed H~ = 2.26: K slope −0.795 → −0.773 → −0.765, K0 = 2048's CI covering
−3/4; heavy ball's band does not cover this term (now stated in `FAST_STATE_DIFFUSION_LIMIT`). Fixed β = 0.5 on heavy
ball's fixed-class null (band 0.0066; slow-class SD inflation; no held-out FPR for this null), 64 seeds: Lion
K^−0.509 / B^+0.514, exact-polar Muon K^−0.482 / B^+0.520, consistent to ±0.04 (B cancels, so the B columns repeat the K path over K0/4..K0, not a second check); A10's K^−0.57 was within 16-seed noise.
Tables and commands: `docs/research/optimizer_calculus.md`.

## 2026-11-06 — The shipped quintic Newton-Schulz is not monotone; the exact polar factor is

Monotonicity, <O(A) − O(B), A − B> ≥ 0, makes Muon's mean response under any noise positive semidefinite. The exact
polar factor is monotone (a subgradient of the nuclear norm; pro answer p9 Theorem 9, proof checked). The executed
quintic (5 steps) is not: p'(1/160) < 0 exactly, and diag(1, 1/200), diag(1, 1/125) give <NS(A) − NS(B), A − B> =
−1.24e-3 through `orthogonalise` (1/200 maps to 1.154, 1/125 to 0.741). So the 2x2 susceptibility sign change of
2026-10-31 belongs to the quintic, not to orthogonalisation. A monotone scale-invariant map is the gradient of a convex
1-homogeneous spectral function; a Frobenius-normalised Newton-Schulz polynomial need not be one even with an
increasing scalar map (one cubic step: <M, J M> = −21/800, p9 Lemma 11, checked numerically), so none is offered.
`Orthogonal(orthogonaliser="exact_polar")` runs the SVD polar factor, whose float rank cut (τ = max(m, n)·u·s_max)
can break monotonicity by at most 2·min(m, n)·|τ_A − τ_B|; it cites none of the `Ops.orthogonalise` claims (capture and
first-step certificates do not apply). `Transform.monotonicity` records each; AdaMuon's P(Sign(G)) declares none.

## 2026-11-06 — Grade records: a dominant eps read Shampoo, Adafactor and grafts wrong; one shared-damping rule for NorMuon and grafts

Per-state grade records (`grades.py`, p15 §3.1) replace the (first, root-second) homogeneity tuples; every executed
step scales with its derived grade to float64 roundoff (tests/test_grades.py). (1) A fixed dominant eps added the
damping tuple to the output's, right only where the damped quantity enters with power −1 (Adam's sqrt(v) + eps):
Shampoo's (L + eps I)^−1/4, eps on g^2 and a damped graft direction (sgd#adam) read (1, 1) for (1, 0); the records
replace damped nodes by constants, and the step and its damped nodes come off one resolved transform
(`Optimizer.records_for`). (2) One eps added to quantities of different scales tracks the smallest
(`calculus.SHARED_DAMPING`): NorMuon's eps takes the smaller of ||M||_F's and sqrt(V)'s scales, and adam#shampoo,
adam#muon derive where they were refused. No derivation-golden change. Stated, not changed: SOAP's basis is grade 0
only up to eigh's choice in a degenerate eigenspace (`DEGENERATE_EIGENBASIS`). The raw quintic has grades 1, 3, 5;
the normalised seed makes it grade 0, which certifies no nonzero response.

## 2026-11-06 — An EMA clock between fixed and slow sets the lr through its accumulated covariance; Lion's β1 decides its class

p15 Lemma 4's balance r = (1+α)/2 − u (unverified answer; the balance checked by hand), α the readout filter's
accumulated-covariance exponent, measured through the shipped `EngineOptimizer` on the frozen quadratic (`python -m
experiments.fuzz.optim grades`, 16 seeds, K0 = 128, null moved to the planted clock on heavy ball's closed form). At
1 − β ∝ (B/D)^1/2: sign K^−0.785 [−0.855, −0.715] (predicted −3/4; the fixed −1/2 and slow −1 rejected), Adam K^−0.530
(−1/2: a normalised linear readout ignores α; the sign rule rejected), heavy ball K^−1.030 (−1); along B +0.79, +0.48,
+1.52 (0.75, 0.5, 1.5). Lion with β1 = 0.5 fixed and β2 slow measures (B/D)^1/2 (K^−0.545), not the slow class's B/D:
its argument is dominated by the fresh gradient, α = min(2a1, a2) = 0. a = 1/4 and 3/4 agree but separate only one
rival each. At K0 = 512 with 64 seeds sign keeps an excess (+0.06 along B, a mismatch against the 0.023 band) that
Adam, heavy ball and Lion do not show; open. The engine derives intermediate clocks (task 79); Lion with β1 fixed and
β2 slow still cannot be declared. p15 §7's certificates prove ODE limits (lr ∝ 1/K at fixed force), not the weak-force diffusion limit the
fixed-memory rule needs; that stays stated. Note: `docs/research/optimizer_calculus.md` (task 79).

## 2026-11-06 — Keeping a beta's clock exactly would drop heavy ball's gain; the linear rendering stays a convention

Rendering beta' = beta^f (f = r'/r, p15 eq. 4.1, unverified) in place of 1 - beta' = f (1 - beta): they agree to first
order in 1 - beta. The power form keeps the memory beta^k exactly, but heavy ball's lr absorbs the gain 1/(1 - beta),
which it keeps only to first order: the gain drifts by f(1 - beta)/(1 - beta^f) (1.16 at f = 4, 1 - beta1 = 0.1). The
linear form keeps the gain exactly and the rate -log beta within 1/beta (claim `sde_beta_clock`), but leaves (0, 1) at
large f (f (1 - beta) > 1: `param_groups` raises), which the power form never does. Tried, the power form also moved
fuzzer tests (the SCG paper states its alpha as 1 - beta). So the linear rendering stays, a stated convention
("beta clock kept"); neither form is the finite-K optimum. A clock beyond the horizon (a > 1) has a = 1's grade (p15
Lemma 3, unverified) and derives; only an uncorrected running second moment under it is refused.

## 2026-11-06 — Witness rows cite by dataflow; shortconv's change through random taps was wrongly "exact"

Nondegeneracy rows now cite the ATTAINS keys of the rule terms they are (`attainment.Symbolic` tags every claim
output and helper gain, so a term's factors are what it was built from, all needed): uncited rows over the
positivity graphs plus a dropout attention block and a transformer went from 3202 to 0; of the rows origin/master
also builds, none went from upper_only to attained. The value-matching attribution it replaces cited one of several
claims by OR (a route's weight change and the product rule, constant outputs "near" any term). Two rule terms of a
row's value now stand in for each other only as summands of one claim reading. Shortconv's `dx0+sigma` change term
was "exact" (shortconv_window (1)); the identity needs taps independent of the window, which a training change
breaks, as for linear's `W_random @ dx`: now upper_only (two shortconv change rows attained -> upper_only). Also
upper_only: `routed_effective_positions` (only M's law is proved, P_eff = Theta(M) is stated) and `linear_lookup`
on an input change or gradient (a one-hot graph input has neither).

## 2026-11-06 — Executed softplus is not Lipschitz: a 2e-9 jump at torch's threshold; [dx] rests on rare straddles

`F.softplus` (threshold 20) returns x above 20 and log1p(e^x) at 20, a jump of τ = log(1 + e^-20) ≈ 2.06e-9 over ℝ
and in float64 (in float32 log1p(e^20) rounds to 20.0: no jump); sqrt_softplus jumps by at most 2.3e-10.
ACT_SOFTPLUS_LIPSCHITZ proves ms(Δ) ≤ 2c² ms(d) + 2τ_f² s, s the fraction of entries straddling 20. The delta rule's
[dx] reads it with E s = O(E ms(d)) (`assumptions.SOFTPLUS_RARE_STRADDLE`, the Lean link's hypothesis, stated by every
softplus act op). With an unbounded input (a Gaussian pre-activation, a nonzero change) entries straddle with
positive probability at every N: E s ≈ p_X(20) E|d| ~ N^δ, so the hypothesis fails for δ < 0 and [dx] drops a floor
τ² p_X(20) E|d| (~2e-105 E|d| at unit variance): the exponent rests on that approximation. The backward maps
(`Ops.softplusVjp` / `sqrtSoftplusVjp`, ATen's formula) keep |vjp| ≤ |dy|, |dy| / 2. In float64 torch,
softplus(−745) can underflow to 0, making sqrt_softplus' gradient inf there (the ℝ claims do not see it).

## 2026-11-06 — Attainment no longer borrows other roles' rows: relu6 / hardswish / hardsigmoid networks derive

`attainment` used to fall back to every ATTAINS row of a claim term when none matched the row's role. With the
fallback removed (GA2 L-2) and the lower-moment claims (L-3): (a) pre-norm transformers with relu6, hardswish or
hardsigmoid used to raise `DerivationError: … 0 matching positivity classifications` and now derive (exponents as for
gelu); (b) gelu_tanh before a norm no longer states `attained divisors` (ACT_GELU_TANH_LOWER; exponents unchanged); (c)
nondegeneracy rows that were "attained" / "upper_only" only through a borrowed entry lost that status, and a
trained-scale row T[x] is a definition.

## 2026-11-06 — A gain-1 cycle leaves a row's law undetermined: DeepSeek's stream rows have no 1a.1 verdict

DeepSeek's stream changes were undetermined in gate 1a.1: the raised probe of the hc mixers' crossovers never
settled. Cause: hyper_residual's change rule reads the mixing's change acting on the stream's own change
(FIXED_SUM_ANNIHILATION), exponent gain 0 at the derived point; the raised claim lifts it, so the cycle has no fixed
point. Hopped from the derived fixed point (one sweep of every loop per hop), the streams rise by exactly one probe
step per hop after 1–2 hops (both arms; the small mHC graph alike), recorded as the coefficient by convention
(`crossover.CYCLE_RATE`). That is not the row's law. With y = claim^p (the claim's two-term power-p sum), the row is
RMS = Σ_k w_k y^(kμ/p), path k passing the cycle k times, w_k ≥ 0 set by the cycle's O(1) constant (∝ the mHC gate
α), not derived. A sum of distinct powers of y is no single power of y, so no law RMS^q = a + b n^(−p·gap) is exact
for it, and its best-fit q moves with the weights without bound (→ ∞ as w_0 dominates). No theory-only bound fixes
the weights: the mixing's change has operator norm ≤ 2 (an upper bound on deep paths only), and α → 0 removes the
cycle. So the row's law and its 1a.1 verdict are undetermined. The same mixture holds for any tie of a claim-free part
with a claim-reading one (not only a cycle): `Reach.law`'s power is exact only for a row that is a pure power of the
claim. Decided (user): fit the mixture directly, for every tied row (todo 27).

## 2026-11-06 — Copy deviations capped silently at 200 sweeps, and the probe read the cap as a coefficient

`copies.deviations` iterated a stream's copy deviation (it feeds its own blocks) up to `MAX_STREAM_ITERATIONS` and,
on running out, only appended an issue: the derivation stayed "settled". A raised crossover probe lifting a gain-1
cycle through it rose by one probe step per iteration, so the cap read as a coefficient: 198 on the mHC conformance
graph's W_res deviation crossover, and DeepSeek's "~200 probe-steps per sweep". Non-convergence now unsettles the
derivation. No golden derivation hit the cap.

## 2026-11-06 — Under held selections far-seed trimming cuts nothing; it and the full-mean tier are removed

Instrumented `validate.fit` / `full_mean_gate` over every test calling conformance, module_conformance, compare or
`_checks` (slow included, 4144 passed): of 427 far-side fits on real graphs (1-268 seeds), 4 cut a seed, all in the
fuzzer's 8-seed calibration runs, by <= 0.013 (MAD on tight spreads); the MoE cases, granularity tests and 268-seed
runs cut nothing and the full-mean gate failed nothing. `HeldSelection` keeps re-selection jumps (~2) out of the
measured passes; a step past the first re-selects only through its earlier steps (the one such MoE run, step 2, cut
nothing) and is now gated untrimmed, so a jump fails instead of hiding. The release gate's 10-step rows never used
trimming (coord fits the seed-mean RMS). Supersedes 2026-11-05's far-seed and bootstrap-t entries.

## 2026-11-06 — The fuzzer's band moved to 0.23 with the AttnRes case's narrowed deviations, not with any measurement

The fuzzer's calibration band (`experiments/fuzz/gate.py`, `calibrate`) re-selects to 0.23 at train 11 (0.20 at
#114). Its quantile run, depth_stack / depth / Muon, went from excess 0.104 to 0.221; feature_softmax / experts / Muon
stays at 0.190. Cause: the fuzzer leaves out each case's documented deviations, and #113 (87d597edc) narrowed the
AttnRes case's from every depth-axis block gradient and parameter gradient (`_PROFILE`, ~105 entries) to the 10
beyond its 0.3 allowance (`PROFILED`). The ~56 rows inside it (X +0.2 to +0.3: a read at layer l weighs entries 1/l,
so the layer average sits above the typical layer's slope) now enter the fuzzer's null. Swapping only the deviation
lists between the two branches reproduces 0.104 and 0.221 exactly; every row's X and h is identical. Layer-averaged
parameter mean squares, the derivation at the measured counts, one-sided bounds, held selections and the port each
move this run by 0. The band thus absorbs a documented mechanism the gate admits through its allowance: a faithful
reading of the fuzzer's null as defined (cases passing the repo's gate), wider by 0.03 for every run.

## 2026-11-05 — Task 72: the local AbsInt obligations, five corrected and one framework gap

The 35 local queue entries are proved in Lean, each against its generated rule, or corrected:
- `act_offset` (sigmoid, softplus, ...): N0 = 1 is false; a certificate binds only beyond N0_x (x ≡ −M below it gives
  σ(−M)² < 1/8). The lower constants are 4× the queue's by symmetry.
- Lookup: a growing one-hot input e_J has ms = 1/V, so its honest certificate (width^-1/2) puts the rule's
  σ + ξ + κ below E ms(y) ~ N^(2(σ+κ)): the gap is the index encoding's certificate, not LINEAR_LOOKUP; proved for a
  fixed one-hot size (`linear_fresh_gaussian`), open for a growing one (an index-input certificate).
- keymask: "exact on the visible set, any law" is false (visible ≡ 0, masked ≡ 1); upper `a·hi` with d ≤ a·od.
- concat_step: the rule scales part i by N^(k(s_i−t)/2), the change by N^(s_i−t); k = 4, a size-1 part changed by 1
  beside an unchanged size-N part gives 1/(N+1) against the rule's N^-2. Exact at k = 2 or full-size parts; else the
  step transfer is UNKNOWN (`StepNode.orderGap`).
- mul / contract: a = b = X, Student-t(3) (E X² = 1, E X⁴ = ∞) has a valid certificate but ms(X²) is not integrable;
  the init transfer could not refuse it. `Node.missingFact` (UNKNOWN when a needed law fact is absent) closes it.
- sinkhorn: lower 1/(4n²) for every draw when 2 eps (n + eps) ≤ 1 (column sums ≥ 1/2), against the queue's
  e^(−16 H)-sized Markov constant.
- relu6 / sin: m(T) positive for every T (no T < 12 / T < 1 restriction).
- Causal softmax over T growing keys: row q has Σ_j p_j² ≥ 1/(q+1) for any scores, so ms(P) ≥ H_T/T², log T above
  the rule's T⁻²: the exponent is right, but no certificate of polynomial scale holds (a log factor the exponent
  calculus drops). Fixed keys: two-sided [1/CK², 1/cK] from structure alone.

## 2026-11-05 — Under held selections the MoE cases' switching is gone; the routed change is the routed-positions term

Train 11 joined #113's gate to train 10's measurement, which holds top-k selections across the passes before and after
the measured step (`validate.HeldSelection`). Re-measured (tests/test_routing.py, tests/test_feature_softmax.py,
`Route` / `FeatureSoftmax` conformance cases; gate seeds and held-out 1000+): no seed re-selects, so #113's
`SWITCHING` deviation (re-selection jumps of about 2) is never seen; far-seed trimming cuts at most 1 seed of 37-44,
by under 0.01, on tight spreads, and none at the re-powered counts (route 20, feature softmax 17 seeds, down from 29
and 35). Route's routed change along experts is train 10's routed-positions reading (`ROUTED_POSITIONS`): Adam +0.26
(gate and held-out), Muon +0.10; its crossovers raise and lower it, so no side is derived and the deviation stays,
capped at 0.3 (a tripwire). Feature softmax's routed change is +0.79 (`ROUTED_CHANGE`: the order-statistic factor
and a rest not derived). Kept and seen: member change on W_down / glu (Muon -0.25 to -0.31), the router's Muon rank
(+0.26 / +0.28; `read_rank` refuses the MoE block at rank "auto" and reads the router at its full fan-out), ln_f's
final-gain offset. Granularity Muon's expert changes now pass (W_down -0.19, glu -0.15, gate -0.08; routed -0.51,
moe and res on the side their derived crossovers lower), so #113's `EXPERT_CHANGE` caps are gone. This supersedes the
far-seed entry below; whether far-seed trimming and the slow full-mean tier still guard anything is open (todo).

## 2026-11-05 — An exchange tie is split at its midpoint, not by operand spelling

Task 68 review. `contract(u, w)` and `contract(w, u)` derived swapped rules (U n^-1/2 / W n^-3/2 and back): the
walk over operands ranked an exact exchange. Where every ordering of a tie class is one exact rescaling of the loss,
the engine now takes the orbit's midpoint (separate q / k in softmax attention: n^-3/4 each, the fused qkv rule;
deep_alpha_half's QK-norm gains: L^-1/4 each, was 1 / L^-1/2); any other walk-decided or read-count-decided tie is
stated as a selection. The growing-memory W_v seq^-2 is the desiderata's point (non-laziness or nondegeneracy alone
excludes the lazy gate); without desiderata the read-count rule picks it and says so.

## 2026-11-05 — Three standard errors from four seed sets is a 94% band

Task 68 review. The slope tests' band 3·s/√k with k = 4 covers about 94%, not 99.7%; two delta-rule detectors
passed only because of it (power 0.69; a mixer-output offset inside the t-band). Bands are now Student-t at 99.7%
and every detector asserts power ≥ 0.99 against the competing exponent the derivation predicts for the wrong rule
(8 seed sets, 16 for SGD's temperature). BatchNorm's one remaining miss is the derived n^-1/2 W₀dh term (offset ratio
1.92 against 2 at n/4).

## 2026-11-05 — The slow tier gates routed changes' full mean by a bootstrap-t interval

The trimmed gate cannot see a re-selection share that grows (40% of seeds at +2 passes it). The slow tier now gates the
untrimmed mean of the changes a re-selection reaches (route, feature_softmax, granularity; five per run;
`validate.full_mean_gate`) two-sided at 0.05 over those checks by a bootstrap-t interval, 50 draws beyond each tail,
at 268 seeds (its power rule: 214 on route experts / Muon). Bootstrap-t over the percentile interval: at 128 seeds and
0.05/61 it fired 0.0013 (MoE law) and 0.0007 (Gaussian), the percentile 0.0016 and 0.0009. At 268 seeds, the band's
two edges together: nominal 0.05, Gaussian 0.056, MoE law 0.046 (3000 runs); 0.05/5 (nominal 0.01), 0.0080 and 0.0096
(5000 runs); 0.05/61, 0.0007 and 0.0011 (8000 runs). Power at 0.05/5: 40% of seeds at +2 1.00, 20% at +2 0.78, the
measured share doubled (+0.34, just beyond the allowance) 0.12. The ten routed runs add ~7-24 CPU-minutes.

## 2026-11-05 — Far seeds trimmed where re-selection is stated

Routed-MoE changes are a bulk plus seeds whose step re-selects an expert (slope jump ~2, 15-21% under Muon, more often
at more members). Their mean needed 70-130 seeds and its t gate fired up to 6x its level on bootstraps of them. Now a
derivation stating `route.FIXED_SELECTION` (`Stated.far_seeds`) gates the mean of the seeds within 5 robust sd of the
median (t, h - 1 df) and the untrimmed mean one-sided from below; elsewhere nothing is trimmed. Null centred at the
bulk, 0.05: Gaussian 0.046-0.056, the measured law (+2 in 17%, -2 in 3%) 0.049-0.055 at 16-48 seeds; at 0.05/61
0.0007-0.0016 (nominal 0.0008). Power vs ±0.5: ≥ 0.995. Partial-seed mutants at 48 seeds: 40% at +2 fires 0.98 with
no stated mechanism, passes (0.10, from samples where jumps reach half) with it; 40% at -2 fires 0.99 either way;
20% at -2 fires 0.31 through the untrimmed gate (0.18 untrimmed). Bootstraps of the measured slopes: 0.045-0.08,
granularity Muon `moe` / `res` 0.08-0.11 (a re-selection at the threshold). Route now needs 29 seeds, not 96; its
SWITCHING deviation stays on the routed change only (Adam, experts: +0.29 trimmed), `moe` / `res` / `ln_f` are
within the allowance once trimmed. Granularity Muon's `moe` and `res` sit at -0.36 to -0.38 without a re-selection,
beyond the allowance (`EXPERT_CHANGE`); Adam's routed change, -0.38, is restored as a deviation.
The mean of per-seed log-slopes replaced the log of the seed-mean value on 2026-11-04; Jensen moves it by half the
log variance's slope. Over the suite's fits (re-selection changes apart) the two differ by 0.001 median, 0.034 at the
99th percentile; most, hyper_residual depth's `S_pre` gradient (+0.15, 3.4 se) and an L2 case at 3 seeds (+0.32).

## 2026-11-05 — The final gain's gradient mean bends its width slope at B T >= 32, n 32

`depth_read.FINAL_GAIN_MEAN`: its ms ratio to the CLT part, R = B T l^2 (1 - 1/V) / n, is O(1) from B T >= 32 at n 32,
where the slope bends toward 2x the exponent (`test_final_gain_gradient_mean_bends_its_width_slope`).

## 2026-11-05 — SCG's batch rules against the engine: decay and lr powers agree, the momentum clock does not

arXiv 2603.21191 (`docs/papers/scg_batch.md`) against `sde.schedule` (`docs/research/scg_batch.md`):
- **Agree, slow class only:** lr·wd = β ~ 1/steps (the engine's `weight_decay_decoupled` B/D); wd fixed (w = 0, up to
  the paper's log; the full theorem admits every w ≥ 0 only under its literal global A3, which leaves constant f; A3 on
  the iterate ball forces w = 0, by an unreviewed argument that also leaves only vanishing-Δ problems in the class). At
  the paper's own point (fixed memory, BS ~ T^2/3) the engine refuses (A10): an engine gap.
- **Same power, different clocks:** the paper's lr ~ K^-1 holds at its own momentum clock (fixed force saturates the
  response); the engine's K^-1 holds only at the slow clock under weak force (p9 Thm 14).
- **Differing assumption:** momentum 1 − β1: paper B·D^-2/3 (constant at BS ~ T^2/3, and with full constants exactly
  1), engine slow B/D. The paper minimises a worst-case bound for a fixed problem as T → ∞; the engine matches
  trajectories under weak force. Each is inapplicable in the other's family.
- **Paper errors:** A1 + A3 globally force constant f; on the iterate ball the theorem needs μη ≥ 3e·log(2Δ/ε) (derived
  here, unreviewed: then Δ ≲ ε^0.8 for ‖x0‖ ≤ η/2, ε^0.89 from x0 = 0, so no fixed problem qualifies as ε → 0). No
  manifold variant exists in either paper.
- **Engine gaps / bug:** fixed-memory Lion / Muon refused (A10); the β1 check sits inside the gain test
  (sde.py:558), so a slow step without one is derived unchecked (slow Muon / `Dual` executed a constant 0.95 momentum
  until fixed: they now execute β1).

**β-clock measurement** (`python -m experiments.fuzz.clocks {calibrate,bias,measure,transfer}`; EMA-then-sign,
β1 = β2: SCG's sign step without the FW decay; 128 seeds). Gates: heavy ball's closed-form null per base (B = 1, K = 1024:
FP 0/60, coverage 60/60, power 20/20 at ±1/4, ±1/3; B = 64: no power, so no "consistent" verdicts); Lion's own bias
from a brute-force optimum (4096 seeds) gives its band (0.048 at B = 1, K = 1024; 0.038 at K = 4096; |bias| ≤ 0.04
at B = 1); Holm (0.05) over all verdicts.
- force family (the engine's assumption): K^-1.02 [−1.07, −0.97] (brute force −0.99), consistent with B/D; along B
  both clocks predict 0 (B^+0.01), so the data cannot separate them there.
- fixed problem (the paper's setting): K^-0.55 [−0.59, −0.51] (brute −0.50) and B^+0.44 (brute +0.49): along K the
  engine's −1 and the paper's −2/3 both mismatch (residual 0.12 > Lion band 0.048), surviving Holm; along B the
  paper's constant-sensitive 0 / 1/3 are both rejected (residual ≥ 0.109; Holm only at K = 4096, 0.172 > 0.038). On
  the BST ray (B ∝ T^2/3, K ∝ T^1/3): T^0.175 [0.163, 0.188] (brute 0.183), the fit's T^1/6; engine T^-1/3 and both
  of the paper's constant forms (O −2/9, full 0) rejected, surviving Holm. Transfer by 16×: the paper's clock ends
  19–36% lower than the engine's; both undershoot the far optimum.
- fixed tokens at B = 1: B^+0.99 (engine 1, consistent).
- B = 64 (brute force; the estimator has no shown power there): fixed K^−0.52, B^+0.36, fixed tokens B^−0.80 (both
  families); at fixed tokens the paper's +1 is rejected (Holm) against the Lion band 0.227, and so is the engine's
  own slow clock B/D (also +1; its rule is Undetermined at this base, so the residual 1.8 is not a gated verdict).
- β optima are measured at the engine's slow lr (B/D), which A3 flags in the fixed family. With the paper's full
  constants only its fixed-token exponent stays constant-sensitive (2/3 vs 1); its K-path −2/3 is robust in the fixed problem.
A test of the clocks as loss-optimal rules, not of the paper's theorem. The fixed-problem ≈ B^1/2 K^-1/2 at B = 1 is an
open engine finding beside A3 / A5. Slow Muon was not measured.

## 2026-11-05 — The AbsInt law and sources components: entry fourth moments, false convexity bounds, and lineage is not dependence

Task 71 added a law (m4: E (1/d) Σ x_j⁴ ≤ M N^(4ξ); gmix: Gaussian-scale-mixture entries, E_ρ v² ≤ T N^(2ξ) E_ρ v) and
a sources component to the AbsInt certificate. (1) A first version carried q4 = E ms(x)², which bounds no single
entry (x concentrated on one entry), so entrywise products, per-position norms and contract diagonals could not read
it; the entry fourth moment m4 implies it (Jensen) and propagates as cheaply. (2) add's fourth moment: Minkowski in L⁴
gives (M_a^¼ + M_b^¼)⁴, tight at a = b; the tempting (√Q_a + √Q_b)² for E ms(a+b)² is false (a = b: 16 Q vs 4 Q).
With it the composed witness's propagated tanh lower constant is 1/11258 (8(Q_a + Q_b): 1/37016; hand proof
1/1304). (3) Three queued upper bounds "by convexity, any law" (attend_coherent, pool_fixed_block, depth_read_convex:
hi = max_k hi_k) are false when the weights depend on the values: X, Y iid uniform on {0, √2}, p the indicator of
the larger, E (pX + (1−p)Y)² = 3/2 > 1; Jensen gives Σ_k hi_k for any law, max_k under a.s. bounds. (4) The engine's
lineage is a correlation record, not dependence: a linear output's lineage is its weight plus its input's norm, a
zero-init writer is named by the updates it builds. So it cannot generate measurable sources; on the derivation grid
every lineage source is in the Lean sources but for zero-init writers (`tests/test_absint_deps.py`). (5) Positions are
implicit in the IR, so position_reduce's orthogonality still rests on INDEPENDENT_POSITIONS.

## 2026-11-05 — The lag lift moves a crossover as derived; drifting inputs lift the input-set cap; Muon's L_2 can fall below 1

`tests/test_rank_regime_measured.py` (shipped `EngineOptimizer`, float64). Dense W_in under Muon: step-one crossover 64,
lifted 128 (its 128 input fan caps the lifted R). Training W_in alone, the lines meet at 70 at step 1 and 142 at step 3
(6-seed probe: 124–147 over steps 2–40); each is accepted against the other at α/18, so the mutant reading step one's
crossover at step k fails. W_h's real lags lift less than fresh ones: 2.5x, 3.0x, 5.4x, 6.1x at steps 2, 3, 10, 30
against fresh-lag 2.49, 3.62, 23.6 and stationary 127; the engine's crossings bound them. The location decision
(delta-method se, bootstrap-calibrated) resolves 2x for Shampoo / SOAP (lines meet at 64.0) and only 4x for Muon / Dual
(55, 57: the quintic's share ratio, not derived). The input-set cap is exact for fixed inputs (σ_{V+1}/σ_1 ≈ 6e-14 at
every step); when W_h's inputs tanh(W_in E[tok]) drift because W_in trains, Newton–Schulz lifts the drift directions:
‖O‖²_F over the frozen-input update ×1.002 at base lr 1e-3, ×1.42 at 2e-2, ×2.96 at 0.1 (48-step horizon, width 4V). The
engine now marks such caps drifting (`input_set.drifting`, `INPUT_SET_DRIFT`): unknown past step one, exact for lookups
through parameter-free ops. Muon's partial lift lies in [1, L] for R ≥ 5.9e4 (proved: p(x)/x is non-increasing on [0,
f^-4(y_f)]), but L_2 < 1 for R ≈ [2.28, 2.38] and [10.4, 11.8] (min 0.880; 0.871 at R = 11, executed): the reading now
carries the interval [min(1, inf_t L_t), sup_t L_t] (`lag_bounds`) and keeps the most conservative end per side.
On real gradients Muon's executed Frobenius lift ‖O_3‖²/‖O_1‖² is 1.00–1.17x the fresh-lag L_3 (inputs 512, R = 32,
widths 420–1680) but grows with width and keeps rising in t (4.2–7.0 at t = 4–6 against an L_t plateau of 3.8–3.9),
inside `lag_bounds`: the fresh-lag L_t approximates the partial lift and does not bound it.

## 2026-11-04 — A fused projection's one exponent is maximal only where an exchange reconciles its slices

Task 68 S1. Fused qkv with an output projection is the separate rule's exact gauge image (q, v ×n^-1/4; k, o
×n^1/4; lr / eps / wd moved by the optimizer's descriptor): fused minus separate, widths 16-128, q -0.250, k +0.250,
v -0.250 (nulls ≤ 0.11), branch and stream ±0.001. Without o the one exponent starves v: its write is n^-1/4
(measured -0.251 forward, -0.267 change), and master reported nothing (maximality was certified by one binding
slice). `parts` now reports a slice below its own maximum (`NotMaximal`). Row-block steps: an own-row step shifts a
slice by its gradient deficit (SGD measured -1.96 against -2); a damped step's eps is sized at the smallest slice, so
Adam keeps every slice at the rule (eps at the largest slice measured -1.91 at base eps 10); Muon / Shampoo over
unequal slices land between g_i/g_D and their own step, set by the dominant slice's gradient spectrum (measured at
both ends), so they are reported, not derived. Unit rows do not save it: exact polar would hold every slice, but
fixed-K Newton-Schulz leaves a slice a power of n or L below the others out of its band (mHC's coefficient
projection, slices L^-2, L^-1, 1 under Muon: bracketed).

## 2026-11-04 — The delta rule's readout-like v is a q↔v gauge point, and its erasure is derived

Task 68 S2. The read is bilinear in (q, v), so W_q·c, W_v/c is exact (every erase / beta / decay / gate
variant); lint now reports it (`DeltaRule.rescaling`). v forward -0.505, change -0.52 (engine -1/2), mixer change
-0.08 ± 0.14 (engine 0); a hidden-rule v reads +0.42. Two defects fixed: erasing scans bounded β‖k‖² at init only
(an unnormalised key grew to ‖k‖² ~ n), and an unnormalised key projected after q and v made the erasure vanish. The
second was a frozen negative read (a divisor without an exact affine form took the previous solve's value) plus
unenforced erasure reads; forward divisors are now held at one of their terms and the reads are desiderata, so
β‖k‖² = Θ(1) at any order and depth (deep key: slope -0.49 ± 0.03, engine -1/2; the order's point -0.99).

## 2026-11-04 — A tied head's n^-1 in the final norm gain is an exact placement

Task 68 S3. With lr / eps / wd moved by each optimizer's descriptor (checked for Adam, Muon, SGD, Lion,
Shampoo, SOAP, LAMB), the absorbed rule equals the `free=` rule: logits slopes seed-identical, widths 16-128; the
wrong rule lands ~25 bands out. Lint reports such fixed-multiplier placements as gauges (also SDPA's 1/√d with a
growing head, T5, Whisper, MoE routed writes). Found: `derive_for` depended on op order (a tied weight maximised at
whichever use came first; head-first was degenerate). The lexicographic order is now structural
(`Graph.canonical_ops`: depth from the inputs, then the scale's regime reads and reads with carrier ops contracted,
then the operand walk, a spelling: a tie it decides is fixed at the mean over the tie's orders where they differ by an
exact rescaling (q·k, delta-rule q·v: both n^-3/4 init under Adam), else stated, as is a read-count choice between
points no rescaling relates), so rules are invariant over random topological orders, inserted carriers and swapped
commutative operands.

## 2026-11-04 — A parameter read through a value map keeps its traced constant

Task 68 S4. A learned log-temperature is correct as written (logits change -0.024 ± 0.034, engine 0). But a
map f(p) reads p as a power law only with p at its traced constant and an O(1) step, which nothing enforced: a
(1 + g) residual gain got init L^-1 (executed as 1; measured +0.15 against -1) and frozen-tower CLIP's s got init and
lr n^1/2. Now σ = 1 and μ ≤ 0 for every value-mapped parameter (-1.01 ± 0.14 after).

## 2026-11-04 — BatchNorm's batch rules hold at leading order in B

Task 68 S5. Per-channel statistics over B·T entries leave the width calculus unchanged (MLP 512-2048 and CNN
64-256 in band). The SDE rules assume per-example gradients; batch statistics add O(1/B) cross-covariances and an
O(1/(B·T)) mean bias, so the rules hold at leading order in B: stated (`batch-coupled statistics`, by any op whose
reduction covers the batch). Found: `module_conformance` probed in eval mode and stepped in train mode (BatchNorm
measured with running statistics, readout change -0.33 against 0); `GroupNorm(1, C)` failed its graph check.

## 2026-11-05 — The slow tier gates routed changes' full mean by a bootstrap-t interval

The trimmed gate cannot see a re-selection share that grows (40% of seeds at +2 passes it). The slow tier now gates the
untrimmed mean of the changes a re-selection reaches (route, feature_softmax, granularity; five per run;
`validate.full_mean_gate`) two-sided at 0.05 over those checks by a bootstrap-t interval, 50 draws beyond each tail,
at 268 seeds (its power rule: 214 on route experts / Muon). Bootstrap-t over the percentile interval: at 128 seeds and
0.05/61 it fired 0.0013 (MoE law) and 0.0007 (Gaussian), the percentile 0.0016 and 0.0009. At 268 seeds, the band's
two edges together: nominal 0.05, Gaussian 0.056, MoE law 0.046 (3000 runs); 0.05/5 (nominal 0.01), 0.0080 and 0.0096
(5000 runs); 0.05/61, 0.0007 and 0.0011 (8000 runs). Power at 0.05/5: 40% of seeds at +2 1.00, 20% at +2 0.78, the
measured share doubled (+0.34, just beyond the allowance) 0.12. The ten routed runs add ~7-24 CPU-minutes.

## 2026-11-05 — Far seeds trimmed where re-selection is stated

Routed-MoE changes are a bulk plus seeds whose step re-selects an expert (slope jump ~2, 15-21% under Muon, more often
at more members). Their mean needed 70-130 seeds and its t gate fired up to 6x its level on bootstraps of them. Now a
derivation stating `route.FIXED_SELECTION` (`Stated.far_seeds`) gates the mean of the seeds within 5 robust sd of the
median (t, h - 1 df) and the untrimmed mean one-sided from below; elsewhere nothing is trimmed. Null centred at the
bulk, 0.05: Gaussian 0.046-0.056, the measured law (+2 in 17%, -2 in 3%) 0.049-0.055 at 16-48 seeds; at 0.05/61
0.0007-0.0016 (nominal 0.0008). Power vs ±0.5: ≥ 0.995. Partial-seed mutants at 48 seeds: 40% at +2 fires 0.98 with
no stated mechanism, passes (0.10, from samples where jumps reach half) with it; 40% at -2 fires 0.99 either way;
20% at -2 fires 0.31 through the untrimmed gate (0.18 untrimmed). Bootstraps of the measured slopes: 0.045-0.08,
granularity Muon `moe` / `res` 0.08-0.11 (a re-selection at the threshold). Route now needs 29 seeds, not 96; its
SWITCHING deviation stays on the routed change only (Adam, experts: +0.29 trimmed), `moe` / `res` / `ln_f` are
within the allowance once trimmed. Granularity Muon's `moe` and `res` sit at -0.36 to -0.38 without a re-selection,
beyond the allowance (`EXPERT_CHANGE`); Adam's routed change, -0.38, is restored as a deviation.
The mean of per-seed log-slopes replaced the log of the seed-mean value on 2026-11-04; Jensen moves it by half the
log variance's slope. Over the suite's fits (re-selection changes apart) the two differ by 0.001 median, 0.034 at the
99th percentile; most, hyper_residual depth's `S_pre` gradient (+0.15, 3.4 se) and an L2 case at 3 seeds (+0.32).

## 2026-11-05 — The final gain's gradient mean bends its width slope at B T >= 32, n 32

`depth_read.FINAL_GAIN_MEAN`: its ms ratio to the CLT part, R = B T l^2 (1 - 1/V) / n, is O(1) from B T >= 32 at n 32,
where the slope bends toward 2x the exponent (`test_final_gain_gradient_mean_bends_its_width_slope`).

## 2026-11-04 — Adam-mini's one-use block step has a closed form; Adafactor's 8-use gap is the draw's too-uniform rows

Both pinned first-step gaps (mlp depth 2, gelu, 32/128/10) are the drawn step's i.i.d. Gaussian entries. Adam-mini
batch 1: row blocks on G = k delta x^T step sign(delta_i) x sqrt(n) / ||x||, so the gain is |k| ||delta||_1 sqrt(n)
||x||_2 exactly; the draw read ||delta||_1 / ||delta||_2 on 10 Gaussian entries where the readout's softmax residual
has E|delta| / rms 0.60, not 0.80. Now a closed form (`step_constants.block_rank_one_step`): held-out seeds 100-169,
`W_out` 1.26 -> 0.99, `W_h1` 1.21 -> 1.00, `W_in` (lookup columns) 1.01 -> 1.00 (se ≤ 0.023). Adafactor batch 8
`W_h1`: ||G||_F is right (predicted E||G||^2 within 4%); the gain per ||G||_F is 118 drawn, 97 measured. For K <<
rows, cols the factored gain is ~ sqrt(mn) rho_r rho_c ||G||_F, rho = E||a|| / sqrt(E||a||^2) of a row's (column's)
8-use vector: 0.97 each for Gaussian entries, measured 0.89 (signals) and 0.88 (inputs), giving 101 against 97 (4%
finite size, as the Gaussian draw's 118 against 120). Entry kurtosis alone (5.9, 7.3, Gamma-matched) gives 0.93 and
0.91; the rest is a scale each row and column shares across uses (fixed weights, gelu's mean), which the law does
not carry. Stated in `DRAWN_STEP` with its size; the pin stays.

## 2026-11-04 — Most named conformance opt-outs were seed noise

Conformance now gates each slope (the mean per-seed log-slope, paired se) at a named finite-size allowance plus k se
(k at a run's 0.05 Bonferroni level, `validate.off`) and fails a check whose k se exceeds its allowance. With seeds
set by that power rule (6-96 instead of 3-4), many hand-named deviations sat within the allowance in every run:
keymask's first steps, most of attnres's block profile, route's `W_router` entries, sink_softmax `W_out`, hyper_residual's
head_pre entries. The old seed-mean estimator at the new seeds agrees within 0.03 on each, so seeds, not the estimator,
removed them. The real ones are one-sided: derived (unattained claims, coherent depth sums, `rank_one_lift` first
steps: `bounds.py`) or explicit `Deviation`s, open in every run of their case and seen in at least one. Open:
routed-MoE changes under Muon are too heavy-tailed to power at affordable seeds (~80-150 needed; see 2026-11-05, far
seeds trimmed where a mechanism is stated). At power-rule seeds
two first-step gain predictions miss by 20-26% (Adam-mini batch 1 `W_out` 1.26, Adafactor batch 8 `W_h1` 1.20; se ≤
0.02), which the old 3·se band hid; open (todo, generality audit item 2).

## 2026-11-05 — SCG's batch rules against the engine: decay and lr powers agree, the momentum clock does not

arXiv 2603.21191 (`docs/papers/scg_batch.md`) against `sde.schedule` (`docs/research/scg_batch.md`):
- **Agree, slow class only:** lr·wd = β ~ 1/steps (the engine's `weight_decay_decoupled` B/D); wd fixed (w = 0, up to
  the paper's log; the full theorem admits every w ≥ 0 only under its literal global A3, which leaves constant f; A3 on
  the iterate ball forces w = 0, by an unreviewed argument that also leaves only vanishing-Δ problems in the class). At
  the paper's own point (fixed memory, BS ~ T^2/3) the engine refuses (A10): an engine gap.
- **Same power, different clocks:** the paper's lr ~ K^-1 holds at its own momentum clock (fixed force saturates the
  response); the engine's K^-1 holds only at the slow clock under weak force (p9 Thm 14).
- **Differing assumption:** momentum 1 − β1: paper B·D^-2/3 (constant at BS ~ T^2/3, and with full constants exactly
  1), engine slow B/D. The paper minimises a worst-case bound for a fixed problem as T → ∞; the engine matches
  trajectories under weak force. Each is inapplicable in the other's family.
- **Paper errors:** A1 + A3 globally force constant f; on the iterate ball the theorem needs μη ≥ 3e·log(2Δ/ε) (derived
  here, unreviewed: then Δ ≲ ε^0.8 for ‖x0‖ ≤ η/2, ε^0.89 from x0 = 0, so no fixed problem qualifies as ε → 0). No
  manifold variant exists in either paper.
- **Engine gaps / bug:** fixed-memory Lion / Muon refused (A10); the β1 check sits inside the gain test
  (sde.py:558), so a slow step without one is derived unchecked (slow Muon / `Dual` executed a constant 0.95 momentum
  until fixed: they now execute β1).

**β-clock measurement** (`python -m experiments.fuzz.clocks {calibrate,bias,measure,transfer}`; EMA-then-sign,
β1 = β2: SCG's sign step without the FW decay; 128 seeds). Gates: heavy ball's closed-form null per base (B = 1, K = 1024:
FP 0/60, coverage 60/60, power 20/20 at ±1/4, ±1/3; B = 64: no power, so no "consistent" verdicts); Lion's own bias
from a brute-force optimum (4096 seeds) gives its band (0.048 at B = 1, K = 1024; 0.038 at K = 4096; |bias| ≤ 0.04
at B = 1); Holm (0.05) over all verdicts.
- force family (the engine's assumption): K^-1.02 [−1.07, −0.97] (brute force −0.99), consistent with B/D; along B
  both clocks predict 0 (B^+0.01), so the data cannot separate them there.
- fixed problem (the paper's setting): K^-0.55 [−0.59, −0.51] (brute −0.50) and B^+0.44 (brute +0.49): along K the
  engine's −1 and the paper's −2/3 both mismatch (residual 0.12 > Lion band 0.048), surviving Holm; along B the
  paper's constant-sensitive 0 / 1/3 are both rejected (residual ≥ 0.109; Holm only at K = 4096, 0.172 > 0.038). On
  the BST ray (B ∝ T^2/3, K ∝ T^1/3): T^0.175 [0.163, 0.188] (brute 0.183), the fit's T^1/6; engine T^-1/3 and both
  of the paper's constant forms (O −2/9, full 0) rejected, surviving Holm. Transfer by 16×: the paper's clock ends
  19–36% lower than the engine's; both undershoot the far optimum.
- fixed tokens at B = 1: B^+0.99 (engine 1, consistent).
- B = 64 (brute force; the estimator has no shown power there): fixed K^−0.52, B^+0.36, fixed tokens B^−0.80 (both
  families); at fixed tokens the paper's +1 is rejected (Holm) against the Lion band 0.227, and so is the engine's
  own slow clock B/D (also +1; its rule is Undetermined at this base, so the residual 1.8 is not a gated verdict).
- β optima are measured at the engine's slow lr (B/D), which A3 flags in the fixed family. With the paper's full
  constants only its fixed-token exponent stays constant-sensitive (2/3 vs 1); its K-path −2/3 is robust in the fixed problem.
A test of the clocks as loss-optimal rules, not of the paper's theorem. The fixed-problem ≈ B^1/2 K^-1/2 at B = 1 is an
open engine finding beside A3 / A5. Slow Muon was not measured.

## 2026-11-04 — Sign after a slow EMA needs lr ∝ K^-1: measured −1.00

The undamped sign step (Lion's) with slow memory, β1 = β2, on a frozen quadratic with force, fixed B along K: the
loss-optimal lr exponent is −1.002 [−1.081, −0.923] (16 seeds, K0 = 128; `python -m experiments.fuzz.optim cases`). The
engine's −1 agrees with the unverified p9 Thm 14, a related zero-force tightness statement (`tests/references.py`
`PRO_ANSWER_CLAIMS`, checked by `tests/test_fuzz_optim.py`). With unequal betas (0.9, 0.99) the residual is still −0.13 at K0 = 1024.

## 2026-11-04 — One-step lr scales as B^((d+1)/2); the engine's slow-memory rule gets it wrong

One step on a frozen quadratic with fixed mean force: η* measures B^1.008 [0.960, 1.056] (SGD), B^0.507 (Adam, Lion)
and B^0.518 (Muon), as p11 Thm 5.1 (unverified) states for Gaussian noise and an odd update
homogeneous of degree d: B^((d+1)/2).
The engine gives B^1/2 (SGD), B^0 (Adam), Undetermined (Lion, Muon). Root cause: the slow branch of `sde.py` lacks the
joint-scaling check the fixed branch has (finding A3). Inside the weak-force family the engine is right: at K = 1 its
B^0.500 matches. Reproduce: `python -m experiments.fuzz.optim cases`.

## 2026-11-04 — The theory fuzzer finds two coefficient bugs, an unchecked batch rule and a validator artefact

Random graphs (40 seeds, all primitive kinds, four optimizers, width / depth / seq) and optimizer chains on frozen
quadratics against the derivation, TP and closed forms (`docs/research/fuzz_report.md`; per-item cases in `docs/todo.md`):
- A learned position table's gradient is seq^-1, not seq^0; a scalar gain before a norm has a zero gradient.
- HyperP's sphere step assumes a full-rank gradient it does not state (width^+0.5 at vocab 64).
- Fixed-memory Lion / Muon measure the (B/D)^½ the engine derives only for fixed-β Adam (open, Q1).
- `validate.measure` redrew dropout masks after the step (fixed); that explained the dropout seeds' depth-axis
  `delta` rows. The α = 1 stream `delta` decay along depth (≈ 76 rows, X −0.35…−0.5) persists with and without
  dropout and is unexplained (todo, Q2's depth question).

## 2026-11-04 — The momentum lift of a counted rank is one formula; Muon's grows with the horizon, Shampoo's does not

On fresh orthonormal lags (L R below the fan it meets) every rank-reading transform's step after t steps is Σ_k a_k U_k
V_kᵀ, so its counted rank is L R with L = Σ_k a_k(t)² / a_0(1)² (`calculus.LAG_LIFT`, `lag_count`).
`tests/test_lag_count.py` drives the shipped `execute` on Haar-random lags: within 10x the seed spread (1e-14–1e-12;
observed ≤ 1e-11) plus Shampoo's damping bias; the mutant L = 1 misses by > 100x that. Muon at momentum 0.95 (quintic of
its filter): L = 6.98 at t = 3, 186.9 stationary at R = 1, 71.4 at R = 2, 127 at R = 64, 30.6 at R = 1024; it grows with
the horizon until R / (1 − μ) passes a^(2K). Shampoo (h_k w_k^-(e_l+e_r) at refresh steps, a test oracle: its betas are
base constants): L = (1 − β1)² / ((1 − β2)(1 − β1²/β2)), 1.357 at (0.9, 0.95), constant under joint slow clocks. SOAP
has no per-lag response as executed: its Adam v stays in pre-refresh coordinates and divides older lags by ~eps
(1e3–1e6x at step 11). The old "at most 1/(1 − μ)" was wrong (polar Newton–Schulz lifts lags down to a^-K). The reading
keeps step one's regime and exponents; per axis and side each rank crossover is the more conservative of the step-one
and lifted readings (the lift can add one: R = 16 under a fan of 64 lifts past it), L read at the base R and
undetermined along R's own axes; only the outermost transform's declared response lifts (wrappers and grafts other than
`UnitRMS(by="shape")` none). A counted rank under non-fixed memory (slow or hybrid) is refused in
`sde.parameter_schedules`: the moving clocks move its lift, which the schedule does not derive; this replaces
Orthogonal's construction-time refusal. The 3-step network probe (2–2.7 R) sits below the fresh-lag 3.6: real lags share
directions.

## 2026-11-04 — Muon's rank crossover meets at 55–57, not 64: a readout spike in the gradient, not Marchenko–Pastur

Executed Muon is U p5(S / ‖G‖_F) Vᵀ (observed to 1e-11; eps negligible), so RMS(ΔW) = √(share · min(R, n)) / n with share = mean
p5(t)²; p5 oscillates in [0.68, 1.20], so the share depends on where the spectrum sits. Measured shares 0.76–0.89 below,
0.835–0.909 above; lines meet at 54.6 (95% CI 49.6–60.3, dense) and 57.1 (52.1–63.6, vocab). Gaussian factors
(free-product quadrature / Monte Carlo of the Marchenko–Pastur law, and `step_constants`' ensemble) predict slopes
−0.519 / −1.076 and a meeting at 70–76: the wrong sign. The backward signals lie in the 7-dim span of the readout (OUT −
1), so G is a rank-7 spike carrying ~93% of ‖G‖²; its t ≈ 0.26–0.46 straddles p5's peak and concentrates there with n. A
stated spiked law (no fit) gives meetings at 60.7 / 60.9 and above-side slopes 3–6 SE off: right mechanism, not a gate.
Shampoo / SOAP execute U Vᵀ (share 1) and meet at 64.0 ± 0.1. Gaps: `step_constants`' gradient law has a flat δ spectrum
(Muon's step above R 10–30% low) and ignores the input-set cap.

## 2026-11-04 — NorMuon's hidden lr is the full-rank n^-1/2 under the default rank, not Adam's n^-1

With every rank-reading default "full" (task 64), NorMuon (`NORMUON_STEP`, which wrapped `Orthogonal(rank="auto")`) on
`deep_transformer` with Depth-μP branches derives a hidden lr of L^-1/2 n^-1/2 (master: L^-1/2 n^-1, Adam's, from
reading the graph's growing use count as a rank below the fans). At rank one it is still Adam's
(`tests/test_optimizer_references.py`); with declared counts "auto" reads the regime the counts give. The depth part
(the paper's L^-1/2) is unchanged. AdaMuon's hidden lr is unchanged (n^-1/2): Sign(M) with momentum already read full
rank.

## 2026-11-04 — The rank regime's crossover is sharp at step one; Shampoo, SOAP and Muon leave it after

`tests/test_rank_regime_measured.py` (shipped `EngineOptimizer`, one step, float64): RMS(ΔW_h)/lr of a hidden matrix
along width, R = batch × positions = 64 (dense) or a one-hot vocab V = 64 under R = 4096, fits on c/16..c/4 and 4c..16c.
Predicted −1/2 below, −1 above (the auto reading and its crossover). Shampoo and SOAP: −0.500 / −1.000 to ~1e-3, the
fitted lines meet at 63.9–64.1 (they execute U Vᵀ, so ‖ΔW/lr‖²_F = min(R, n) exactly: the crossover has constant 1 and
no width). Muon (= Dual at square fans): −0.48 / −0.47 below, −0.986 / −0.977 above (dense / vocab), lines meeting at 58
/ 56 (smallest t 28, Bonferroni threshold 3.2): a readout spike, not a flat spectrum (entry below). The vocab case
confirms the input-set cap: the use count alone predicts full rank at every tested width. Past step one the lag lift
applies (entry below). Also: the engine reads a graft's action from its direction's structure and rank cap, so Q1#Q2's
lr holds at any stable rank; at full rank it is outside Qiu et al.'s "lr as Q1" premise
(`docs/papers/precond_transfer.md` L:428, L:1127) and is the srank undershoot the paper itself predicts (L:1732-1738).
Its stable-rank appendix [L:1733-1738] reports Adam-grafted Shampoo losing lr transfer as the update's stable rank grows
in late training: the graft keeps Q1's step size (Frobenius) while its action falls like srank^-1/2. That agrees with
the engine (action read from Q2's rank, not step size from Q1's); it is not a disagreement, so it is not in
`KNOWN_DISAGREEMENTS`. A graft's lr is still taken at one rank for all of training, so it transfers only while the
counted rank stays in the regime derived at the base (`Derivation.crossovers`).

## 2026-11-04 — Square attention signal checks on hashed seeds: W_k's RMS is high on correlated operands

`step_constants_cases`' 1,800-seed square checks (and the 600-seed selection check) now draw hashed seeds
(`hashed_seeds`, `SeedSequence` blocks 2 and 3), as the mask file does: consecutive torch seeds understate their SE
(2026-11-02). Every kernel and coherence check passes with similar slack. The RMS pins, the executed ratio at the pool
(old -> new, SE 0.02-0.08): T = 8, a recorded deficit pinning every projection, W_q / W_k / W_v 0.799 / 0.980 / 0.853
-> 0.807 / 0.980 / 0.837; two layers W_q 0.749 -> 0.740. Each moved about one SE: cells at the budget's edge are not
resolved at 1,800 seeds, so `OPEN_RMS` pins a cell outside the 0.20 budget or within 3 SE of its edge (the budget's
check would pass a regression of that size there): W_k on two layers 1.147 -> 1.212 and on a lookup 1.157 -> 1.214
join it, W_q under a random key bias stays pinned (0.796 -> 0.831, 1.3 SE inside the edge), and W_q dense at T = 4
(0.846, 1.5 SE inside) is newly pinned.

## 2026-11-04 — The composition theorem's per-tensor reading: depth_stack's and depth_push's change rules certify the read share

The abstract interpreter (task 70) reads each tensor's change certificate as a bound on that executed tensor. Two
rules do not fit it: depth_stack's delta is `change 0 + UNIFORM_WEIGHT` (sources^-1 times the input's change) and
depth_push's carries the same mixture weight, while the executed ops (`x.unsqueeze(2)`, an append) keep the entry's
change. So the rule certifies the share a later uniform depth_read sees, not the stacked tensor: a step obligation
for these kinds must be stated over the stack and its read together. No engine change: the composed exponent at the
read is unaffected. A soundness gap in the step bookkeeping was also found and fixed before any proof used it: an
input change certificate of another moment order than the node needs was accepted (`StepNode.missing`).

## 2026-11-04 — A crossover's direction is derived: P_eff's raises the rows reading it, and the gate's premise was wrong

Gate 1a.1 and tests/test_routing.py read every crossover row one-sided above ("an identity claim's dropped term only
lowers the slope"). That holds only where the rule reads the claim's value with a positive coefficient. A sign
update's coherent part reads P_eff (claims.ROUTED_EFFECTIVE_POSITIONS) as fan_in²/P_eff, coefficient −½: its dropped
term P k / N, leading at the base, raises the members' changes along experts (the entry below: routed +0.27).
`Derivation.crossover_reach` now re-runs the derivation's sweep on the ray with each crossover's claim value probed
and reads, per row, whether the slope moves, which way, and with what coefficient. On `moe_block` (Adam, init) every member's
change along experts is raised (−½) and the routed change is raised by P_eff and lowered by the router's propagation
split: undetermined. The precise reach also drops rows the closure over-included (ln_f's change). At the release
configs: Llama, no gated row changes; DeepSeek (Engine, μP), the two streams' changes become undetermined: the
hyper-connection mixers' crossovers lower them but sit tied in the streams' grown channel (a gain-1 fixed point,
where a raised probe never settles), so their coefficient and law are not derived (open). Along granularity the routed change's joint law
(RMS² = a + b₁/k + b₂/k²) fits, but its leading term is not resolved at k ≤ 16 (a/se ≈ 0.3 at 12 seeds).

## 2026-11-04 — The selected-mean centering's rise was overstated: one factor per part, not one per degree

The engine read the centering's RMS factor as ((k − 1)/k)^((1 + degree)/2), a root per weights' change and once more
per unit of the update's degree. claims.ROUTE_WEIGHTS_SPLIT's centred moments (Isserlis on i.i.d. Gaussian values,
uniform weights, the per-position descent step) say otherwise: the weights' change reads only M ds (M = I − J/k,
idempotent), so relative to raw values its part off ĝ carries (k − 1)/k in mean square whatever the update, and an
update linear in the gradient carries (k² − 1)/(k² + 2k) along ĝ. The engine now reads the root of the smaller
proved factor: unchanged for degree 0 (Adam, Muon), 0.61 for 0.50 at k = 2 and 0.89 for 0.88 at k = 8 under SGD.
The rise-based router-only tests (Adam, SGD, Muon; fresh) still pass.

## 2026-11-04 — The MoE block's routed change along experts sits above the engine under Adam, below P_eff's crossover

`moe_block` (sqrt-softplus router, normalised, batch 2 × seq 16, k = 2, N = 4-16, init reading, 12 seeds): the routed
change measures +0.27 ± 0.02 (Adam) and +0.09 ± 0.02 (Muon) against the engine's 0. At P k / N = 16-4 positions per
member the routed count's dropped term leads (claims.ROUTED_EFFECTIVE_POSITIONS's crossover along experts, recorded in
`Derivation.crossovers`): P_eff falls with N, so a sign update's coherent part (fan_in² / P_eff) rises faster than the
engine's P_eff → 1 reads; Muon's flat update has no P_eff. The earlier figures in `route.MOE_EXPECTED` (+0.12 at
16-64, +0.09 at P = 4) were not in the findings and are dropped.
Correction (same day, entry above): the gate's one-sided rule read this row as lowered; P_eff's crossover raises it.

## 2026-11-04 — A raw softmax top-k's routed change along experts is not selection switching

With the selection held through the measured passes (task 34), the routed change of the raw softmax top-k case still
measures -0.16 (Adam) and -0.28 (Muon) for the engine's -1, as unheld: switching contributes nothing. The
order-statistic factor (about +0.5) leaves +0.3 to +0.4 underived (`feature_softmax.ROUTED_CHANGE`, was `SWITCHING`).

## 2026-11-04 — A Welch test on the mismatch family calls the dropout residue in 56 of 60

The 16-pair t over every row with an order had power 10/60 on the dropout logits' residue: Bonferroni over the
49-row family (t_15 at 0.05 / 49) and the fewer-particle side's spread, which carries most of the variance, killed it.
Two changes: the family is the rows read larger than the engine's order (where a particle error makes a mismatch),
chosen on the run's own rows and tested on replicas only; and Welch's t over independent sides, the 1/4-count side
twice the seeds (16 + 32, about 1.5x the old cost), degrees of freedom the smaller side's. On the shipped path at the
dropout test's operating point, held-out draws (inputs and seeds 200-259): family 1 in every draw, called in 56 of 60
(mean t -3.94, sd 1.16), nothing else flagged. Level at the shipped one-row threshold at the null's boundary (a term of
mean square w/N added per entry to the residue, w by Richardson on 320 held-out seed pairs; held-out seeds and inputs):
6 of 120 at nominal 0.05 (mean t -0.09, sd 0.97). Residue-level proxy (same residues): the whole-family Welch test at
16 + 64 seeds still reached only 47/60. Agreements are no longer tested: a residue at the engine's order over a
smaller true term reads as "agree".

## 2026-11-04 — The router score sum is consistent with its null under Muon at the joint-ray init

#84 solves crossed fans on joint rays: on the experiment's experts = width ray the router gets n^-1/2 (was the
per-axis product n^-1), and Adam's embed eps follows. Re-measured on the shipped path (`router_gradient_alignment`,
widths 8-24, 3 seeds): Adam's excess slope is +0.019 inside its null interval [-0.160, +0.192]; Muon's is +0.123
inside [-0.171, +0.163] (was +0.167 above [-0.154, +0.164], unresolved). Both are consistent with their nulls (the
derived init reading) and below the aligned training reading's derived +1/2 by more than the null's lower bracket. The
earlier Muon boundary reading came from the per-axis init, a rule this model no longer gets. The score and shuffle slopes
themselves are pre-asymptotic: the output gradient follows its derived n^-1 (slopes -0.93 Adam, -1.00 Muon) but the
selected members' value differences, derived Theta(1), grow (+0.27, +0.13); the contrast cancels them.

## 2026-11-04 — The particle-noise test's power on the dropout residue is 10 of 60 under the hashed replica seeds

`compare(robust=16)` at the dropout test's operating point (64 particles per unit, a 256-coordinate sample) flags the
logits' fresh-mask residue in 10 of 60 held-out draws (inputs and seeds 100-159), against 27 of 60 recorded under the
earlier replica-seed layout; nothing else is flagged, no replica leads a row at a larger order, and the family is the
49 rows with an order in every draw (none untested). At 4 pairs the per-row quantile is t_3 at 0.05 / 100 = 12.9: a
call needs L's seed mean beyond ~6.5 seed sd (`nulltest.particle_threshold`). The level at the shipped per-row quantile
stays unmeasured, so no family-wise level is claimed. The continuous statistic separates the residue cleanly where
the call does not: its t is -2.94 on average over draws 100-129 (sd 0.98), against -0.18 (sd 0.82, the 60 trials of
its level test) at the null's boundary.

## 2026-11-03 — Adam's finite-width terms explain gate 1a.1's logit-change slope

Gate 1a.1's logits' change since init measured −0.21 (Engine) / −0.27 (μP) against the derived 0 (Llama, widths
128–1024, vocab 320, 10 Adam steps on one batch of 8 × 128 tokens, 3 seeds; DeepSeek 128–512: −0.29 / −0.23).
Δlogits = A + B + C with A = ΔW·h₀, B = W₀·Δh, C = ΔW·Δh (Engine RMS at n = 128 / 256 / 512 / 1024):
- A 0.463 / 0.372 / 0.314 / 0.281, fits A² = 0.049 + 0.149·(128/n): `SIGN_UPDATE_COHERENCE`'s n²/P_eff + n with the
  n term dropped; crossover ≈ 390, P_eff ≈ 250 < T. Slope −0.02 / −0.06 / −0.16 / −0.24 / −0.26 at T = 16 / 64 / 256 /
  1024 / 8192 tokens per step (P_eff saturates below T for random tokens).
- B 0.507 / 0.373 / 0.296 / 0.251, fits B² = 0.035 + 0.222·(128/n): `PROPAGATION_SPLIT`'s coherent (fan_in − fan_out/2)
  over CLT (fan_in/2) term, fan_out = vocab; crossover ≈ 800 ≥ V, independent of T (−0.31 at T = 16).
- C subleading (−0.48). Stream changes pass because the embedding's lookup update (fan-in 1, no crossover) leads Δh.
So the derived exponent is right and the widths sit below the crossovers its own claims imply (base sizes: uses per
step, the vocabulary). The engine now records these as `Derivation.crossovers`. The base constants are not derived,
and a constant-free worst-case composition of the dropped terms' slope errors exceeds 0.15 at every feasible width,
so gate 1a.1 compares a change row one-sided (identity claims' dropped terms only lower the slope). Scripts and data:
PR into #47 (`cl-gate1a1`).

## 2026-11-03 — Attention-mask zero parts not consistent with zero: W_v's between-sequence part at i.i.d. targets

`test_attention_mask_signals` now decides its pins by rule from the calibration block (10,000 hashed seeds), checked on
the independent test block. A part the engine predicts exactly zero is open where max |entry| / sd has a Bonferroni
p-value under `_open_level` (1.0-1.6% for 3-136 entries: the level equalising the two misclassifications, an exact zero
called open and a nonzero part passing calibration then failing the zero check). Open (p calibration / test block):
- W_v's between-sequence part at i.i.d. targets: T = 16 (3.2e-3 / 4.7e-3; 1.46% of the within-sequence norm), a window
  of 3 over 8 keys (1.9e-3 / 2.9e-2; 0.70%) and the 4 x 6 window (7.4e-3 / 0.68, 0.95%: not confirmed; may be an exact zero the
  rule pins). Its norm over the within part is 2.6-6.8 sd in most W_v cases on both blocks, against 2.5 at most for W_k's
  i.i.d. parts (the jackknifed norm is not a calibrated test at zero): a hint, not a claim, that W_v's part is
  generically nonzero, like W_k's at the skewed law.
- W_k's at the skewed law for the window over 8 keys (7.7e-6 / 5.9e-6; 0.46%), as before; T = 16's stays checked (0.28 /
  0.013).
A zero part is pinned by its entries (each a linear statistic): the jackknifed norm near zero is not normal-tailed
(review simulation: P(z > 5.2) = 2.8e-4 at m = 6, against 2e-7 normal), so a pin on it had no stated rate.
A d or r is open where it is over its budget (`_over`: equal worst-case misclassification 2.2e-5); pinning only cells
failing the budget check at z = 5.2 would leave cross 4 x 6's and its zero slot's W_q RMS checked, and the test block
fails them (z 5.59, 5.20). Budget-checked on the calibration / test block: 91 d parts z <= -1.6 / -1.3, 23 RMS z <=
-0.10 / 1.78, 45 coherences z <= -19.0 / -17.2. Nulls tested at calibration z >= 9.57 (predictive power 0.999): kernels
99 / 102 (z >= 28.6), RMS 16 / 18 (13.7), coherence 18 / 30 (9.75, power 0.9994), slot 5 / 10 (11.0), centring 18 / 18
(48), scale 12 / 12 (20.0); the rest skip, naming their z (`POWERLESS`).

## 2026-11-03 — A tied head's own-row term is derived; its coherent exponent holds only once d ≳ V

A linear use whose input carries its weight's own rows from the weight's other-orientation use (a tied head on a stream
holding its token's embedding) adds, per output, `claims.LINEAR_INIT_COHERENT`'s own term c² (n m4 + n(n−1)s⁴) to the
CLT sum: d / V of the mean square over a one-hot vocab (`own_rows`, stated `own-row readout`); `predicted_rms` and unit
scaling derive it (#61 refused both). `deep_transformer(tied=True)`, Adam, base d = 16, 16 seeds:
- μP gauge, (V, d) = (512, 32) / (32, 64) / (16, 128) / (64, 256): predicted 2.86 / 2.67 / 2.84 / 1.60, executed
  2.86 / 2.69 / 2.87 / 1.61, the CLT term alone 2.83 / 2.00 / 1.41 / 1.00;
- unit gauge: the head's constant is 1 / its predicted RMS at the base shape (width-independent; the derived n⁻¹
  multiplier carries the width): (V, d) = (512, 16) / (512, 128) / (16, 16) / (16, 128) predicted 1.0 / 0.361 / 1.0 /
  0.519, executed 1.0 / 0.362 / 0.979 / 0.526. Recomputed at every shape it would grow like √n below d ~ V and run the
  effective multiplier at n^-½.
A vocabulary growing with width (an n × n embedding, Z-dot path) was silently predicted CLT: V = d = 64 / 256 predicted
9.82 / 4.90 against 9.63 / 4.89 executed (CLT 8.0 / 4.0). A dense fixed-size code read back through its weight,
W (Wᵀc), derives: n = 512 predicted 16.08, executed 16.12, CLT 1.41 (`tied_roundtrip` holds one and refuses at its
`logits` sum).
Exponents unchanged: coherent is right along width at a fixed V, CLT on the joint ray (own part a fixed fraction). At
V ≫ d it holds only past d ~ V: fixed V = 256, d = 16 / 256 / 1024 executes 4.04 / 1.22 / 0.87 (predicted
4.07 / 1.23 / 0.87, CLT 4.0 / 1.0 / 0.5), so below the crossover the init logits fall as n^-½ (a derivation note,
`Derivation.assumed`). First-step constants of a tied head still refuse (its weight's two-use gradient law is not
derived). One own-component rule per primitive (`Primitive.own_gains`) serves exponent and coefficient; exponent-only
rules (an activation's slope at 0, a normalised residual, a norm over a fixed count) refuse the coefficient.

## 2026-11-03 — An average over a growing count whose operands meet is a coherent sum

Refines the entry below. For o = Σ_s w_s v_s over T positions whose weights (softmax weights, a delta rule's q·k_s) and
values read one source at the same coordinates, the cross moment E[w_s v_s | weights] at one position is generically
nonzero and does not shrink with T (E[o²] ⊃ T² |E[w v | W]|²): a law-of-large-numbers sum. A normalised average keeps
the values' scale (count^0, not count^-½), an unnormalised one gains the count (T, not T^½). The engine reads every
such average coherent (`Assumptions.coherent_averages`, from `provenance.correlated_operands`; `COHERENT_AVERAGE`
stated): the Cauchy–Schwarz / convexity bound (claims ATTEND_COHERENT_BOUND, WEIGHTED_SUM_COHERENT,
DELTA_RULE_READOUT_MOMENT (1), DEPTHMIX_CONVEX_BOUND), which holds on every draw. In expectation it needs weights
O(1/T), i.e. logits within O(1) on every draw (attention, pool, route, a depth read with a non-zero (pseudo-)query;
weights ≤ 1 alone give only T² ms(P) ≤ T; the link `fwdHyp_attend_coherent_of_claim` proves it for a causal softmax of
scores within 2M, the row condition T ≤ c (q + 1) (the first ~T/c rows excluded) and any joint law with the values; pool
has no link); a fourth-moment reading for the delta rule's scores; nothing for a zero-query depth read. The derived
multipliers and lrs are on the stable side. Attained while the cross moment is Θ(1) and the effective count is the
declared one (a decayed memory averages O(1) positions: the read executes T^-1 below the engine's). Its size is a data /
init statistic: `predicted_rms`, first-step constants and unit scaling refuse. At the init gradient scale the backward's
sums through such an average are still read CLT (executed flatter: attention's W_q / W_k / W_v gradients about
−0.05 ± 0.05 (re-run −0.07 / −0.04 / −0.05) against −½ along T); the default training scale reads them aligned.
Executed under the derived parameterization (float64, 4 seeds, 4 input features, d = 64; `validate.conformance` in
tests):
- attention, T = 16 / 64 / 256 / 1024: 0.376 / 0.355 / 0.381 / 0.351 (engine T^0); values of their own input
  0.274 / 0.166 / 0.086 / 0.040 (engine T^-½);
- MLA, a fixed latent of 8: 0.794 / 0.766 / 0.746 / 0.717 (T^0); values of a latent of their own: slope −0.47 over the
  last two (T^-½);
- pool, r = 4 / 16 / 64 / 256: 0.652 / 0.493 / 0.455 / 0.444 (r^0); logits of their own input 0.605 / 0.327 / 0.164 /
  0.083 (r^-½);
- delta rule without decay, T = 16 / 64 / 256: the raw read 75 / 294 / 1137 (∝ T), flat (−0.02) under the derived
  parameterization; values of their own input slope −0.45 (engine T^-½);
- a zero-query depth read of a stack written through depth-tied weights, L = 2 / 8 / 32: 0.611 / 0.542 / 0.559 (engine
  L^0); untied slope −0.34 (engine L^-½; the layer average is shallower, as before).
The CLT part fades as the count grows (E[o²] = a n + b n²): the delta rule's slope is −0.18 off the engine's over
T = 8..128 at 16 features, −0.08 over T = 32..512 at 4.
Open (todo; the delta rule's part closed 2026-11-07): over a growing d of distinct inputs, or a fixed-size input behind
a growing map, lineage drops the input (each entry's dependence is O(n^-½)) though the conditional cross moment is
relatively n^-½ (distinct inputs: T / d against (T / d)^½) or Θ(1) (a rank-r input: the delta rule executes 89 / 341 /
1112 at T = 16 / 64 / 256 against the engine's T^½). A rule needs the meeting's relative size through growing maps (the
shared source's rank): max(n^-½, T^-½) for a normalised average. Until then the user can list such an average in
`coherent_averages` (the upper bound).

## 2026-11-02 — At every horizon the order-one one-step optimum stays a zero-loss optimum, and the kernel benchmark is 1/K, not 1/(TK)

Refines the 2026-11-02 one-step entry. Proved in Lean (`tanh_lr_transfer_order_one_every_horizon`), target 1, base lr
window [1/4, 5]: η* ∈ (3, 5) is the unique one-step optimum, and for every T ≥ 1 it is still a root of the T-step
limit output, so it minimises the T-step loss, and every executed argmin selector converges to the limit argmin set.
The frozen-kernel model's T-step optimum is 1/K at every T (1/(TK) is only the root of the first-order Taylor
expansion in η), so the network's optimal set contains a point more than 3/2 above it and is not {1/K}. For T ≥ 2,
whether 1/K is in the set, and where its other points lie (numerically a second root ≈ 1.52 at T = 2, against
1/K ≈ 1.28), is open. Exponents unaffected.

## 2026-11-02 — At an order-one target the one-step loss-minimising lr on [1/4, 5] ∋ 1/K is more than twice the frozen-kernel optimum

Proved in Lean (`tanh_one_step_lr_transfer_order_one`), for one SGD step of the executed μP tanh MLP on one input at
target 1, base lr η ∈ [1/4, 5]: every argmin of the post-step training loss converges to η* ∈ (3, 5) (numerically
≈ 3.70; |η̂_n − η*| = O_P(n^(−1/3)), n^(−1/2) not proved), while the frozen-kernel optimum is 1/K ∈ [1, 3/2] (at T = 1
also the root of the linearisation at η = 0). Outside [1/4, 5], other targets and uniqueness at T ≥ 2: not covered.
The engine's exponents are unaffected (they fix how η scales with width, not its O(1) value).

## 2026-11-02 — Attention-mask signals at 10,000 seeds: open T16 kernels the 3-SE term hid, and correlated consecutive seeds

`test_attention_mask_signals` now runs one batched block of 10,000 seeds per (case, law) on the shipped model
(`validate.measure_signals_batched`, seed-for-seed equal to `measure_signals`) and tests each statistic at z = 5.2 against
its own jackknife sd, pins and powerless nulls from an independent 10,000-seed block. What the old rule (budget plus three
jackknife SE at 1,800 seeds, three blocks) hid:
- T = 16 (square causal, skewed targets), both fields: W_v's within-sequence kernel is d = 0.151 off (Frobenius, relative;
  budget 0.10; z = 20.7 over it), W_q's 0.200 (z = 27.6); W_v's between-sequence one 0.219. At 1,800 seeds they passed
  through the SE term (z 1.7 and 6.8 under the old limit). Pinned open, with a check that they stay over the budget.
- W_k's between-sequence part at the skewed law, which the engine predicts exactly zero, is 0.4-0.5% of the
  within-sequence part's norm (> 5 sd, the same entries on both blocks) at T = 16 and for a window of 3 over 8 keys
  (a shared-loss-gradient mean, like W_q's 1/width term: hypothesis, not measured across widths).
- At the budget's edge (calibration / test block; pinned where over it on the calibration block): W_v's between-sequence
  kernel for 6 x 4 causal (d 0.117 / 0.101, pinned) and 4 x 6 with a zero slot (0.089 / 0.080); W_q's RMS ratio 0.76-0.80
  in every rectangle and slot case (pinned except the 6 x 4 window, 0.801 / 0.781); T = 4's key slot 0.81 / 0.86. The
  1,800-seed pins of these moved by up to 0.03. W_k's between-sequence part above sits 0.76 / 0.71 sd under its
  Bonferroni limit for the window (pinned since, 2026-11-03).
- Consecutive integer seeds of torch's CPU generator (`manual_seed(s)`, s = 0, 1, ...) give first-step statistics
  correlated over thousands of seeds: the variance of a block mean of T = 16 W_v's linearised d is 2.3-2.7x the
  independent value at 4,000-seed blocks (40k and 80k seeds, about 4 sd), 1.0 with hashed seeds (`SeedSequence`, a
  multiplicative hash); the per-entry mean square shows none. Between 10k blocks d spread by 0.0088 against a jackknife
  sd of 0.0040. The file uses hashed seeds; other tests that pool `range(n)` seeds (the square cases' 1,800-seed checks)
  can understate such statistics' SE by up to ~1.5x. Cause in the generator not identified.
- New mutants: uncentred score rows (A_t = diag P_t) fail at z >= 48 (W_q's kernels are blind to it at the unmasked
  rectangles, z 1.4; its RMS is not); a (T_k / T_q)^1/2 or T_k / T_q error of the gradient RMS fails the RMS at z >= 20
  / 75 (the kernels are normalised, so blind by construction); a (T_k / T_q)^1/2 error of the mean square would be z
  8.1-26 (power 0.998 at the weakest case).

## 2026-11-02 — Depth-tied hyper-residual writes are one vector: their depth sum is L

`hyper_residual`'s depth bound (claims.HYPER_DEPTH_BOUND) read a depth-tied stream's writes as orthogonal across
blocks: a tied stack whose writes bypass the stream derived at L^-1/2 with a depth-independent init and grows L^0.50 on
the executor. On the executed recursion the writes' part is within n L s^2 sum_l ||c_l||^2 ||b_l||^2
(claims.HYPER_DEPTH_SUM_COHERENT), attained by column-stochastic mixings with one write, so L^-1 is needed there. A tied
stack's zero-query depth reads (claims.DEPTHMIX_MEAN would read n^-1/2 of the entries) are read as coherent averages (entry
above): measured flat in `tests/test_depthmix.py` (tied +0.17, untied -0.37 over L = 2..32). No coefficient moves.

## 2026-11-02 — Weighted reads of one input's maps over a growing count do not average down

Review of train 5b. A read o = Σ_s w_s v_s whose weights (delta rule q·k_s, a softmax of scores in attention or pool)
and values v_s = W_v h_s are maps of one input at T positions keeps, given the input, the cross terms
Σ_(s≠s') w_s w_s' h_s·h_s'; weights correlated with h_s add a part that does not average down. Executed in float64
(`predicted_rms` against the executed RMS, one fixed-size input of 4 features, d = 64):
- delta rule without decay, T = 16 / 64 / 256: predicted 23.3 / 45.6 / 90.7 (T^½), executed 81.8 / 312.5 / 1171.9 (T);
  values of an independent input 24.2 / 48.9 / 106.4;
- unmasked softmax attention (head 1, scores' std ≈ 1), T = 16 / 64 / 256 / 1024: predicted 0.36 / 0.20 / 0.10 / 0.05,
  executed 0.36 / 0.47 / 0.39 / 0.42 (T^0);
- pool over a growing block, r = 4 / 16 / 64 / 256: predicted 0.63 / 0.36 / 0.20 / 0.10, executed 0.62 / 0.57 / 0.37 /
  0.43; logits of an independent input 0.56 / 0.37 / 0.17 / 0.09.
`Dependence.given_input` had stated these (lineage reads such maps as meeting only through the input's norm). Delta
rule, attend and pool now read the shared input only over a fixed count (a T-dependent constant). A deterministic
operand (a zero-init map, the uniform weights of zero-init queries) meets nothing at init, where every consumer of
these records reads it; its training change goes through `activation_alignment` (aligned by default). A route keeps
it: its members map one position's input through independent weights.
Consequence: MLA with a fixed-size kv latent (k, v maps of c = norm(W_a h): DeepSeek-V2 / V3, Kimi K2) refuses a
growing seq (probs and W_vb both read W_a): given c the coherent part is ~ T / r over the fixed latent r, dominant at
real context lengths, so the refusal is the theory's verdict; zero-init queries or values derive.
Not caught, pre-existing: q, k, v projections over a growing d (Linear's lineage over a growing side drops its input)
find nothing and state only UNCORRELATED_SCORES, yet the delta rule executes 53.7 / 207.2 / 790.5 on i.i.d. inputs over
a growing dim (63.7 / 203.9 / 812.8 on a fixed-size one) against 23.3 / 45.6 / 90.7: E[h hᵀ] ∝ I / d makes the coherent
part T / d against the CLT part (T / d)^½, dominant once T ≫ d. Attention likewise: 0.23 / 0.14 / 0.12 / 0.14 against
0.36 / 0.20 / 0.10 / 0.05. Along seq at T ≫ d both exponents are off by ½; open (todo).

## 2026-11-02 — A softmax router's gradient is dense under unnormalised top-k weights

#59's lint, on #57's top-k MoE lowering, found Qwen3-MoE's and OLMoE's router starved along the experts (exposure k/N),
though their default weights (`norm_topk_prob=False`) read a softmax over all N members: dx_j = p_j (g_j - <p, g>) gives
every unselected logit -p_j <p, g> at every position. `feature_softmax` claimed locality along its members up to a leak
bounded by the supported part, a magnitude reading, not a support. <p, g> is the loss's derivative along a common scale
of the row's weights, so it vanishes exactly where the consumer is invariant to that scale: normalised weights
s_e / sum_selected s (Mixtral, `norm_topk_prob=True`). `route.carried_selections` now passes a selection through an op
mixing the group only through one kind of output change (`Primitive.local_along`; feature_softmax: `SCALE`, when the
members are its one feature dim) where the loss is invariant to it (`Primitive.invariance` swept from the losses; a
normalised route's scores).
Executed in float64 at 8 experts: unselected logits get 1-33 % of the selected ones' gradient on raw Qwen3-MoE / OLMoE,
at most 5e-7 (their float32 softmax's rounding) when normalised. Lint on the real models: raw, the router is dense, the
experts starve and the routed write (~k/N of an expert's output) fades as experts^-1; normalised, the router starves
with the experts. The router's exponents in the feature_softmax conformance case are unchanged.

## 2026-11-02 — SP's one-step argmin collapse depends on the selection

Contradicts Hayou's `thm:std-noHP` (`docs/papers/mup_lr_proof.md:96`: SP, every one-step argmin on [0, η̄] →P 0) with
its footnote's extension to trainable W_0, V (`docs/papers/mup_lr_proof.md:9`, [setup.tex:8]); with frozen endpoints at L = 1 the
output is linear in η and the theorem holds. The witness is the paper's SP network at L = 1, d = 1 (`stepOutput_eq`:
plain GD on (A, u, v) at one η; the executed second input column stays 0), m = 1, Ky = −1, η̄ = 2. The contradiction
rests on a reading: the footnote prescribes W_0's lr only for μP (η·n); we read SP's extension as the common η on W_0
and V (c = 0 for every trained matrix). Checked against the source-anchored notes; the TeX itself was not re-read. On the executed linear SP network with all three groups trained at one lr (single input, target −1, [0, 2]),
`SP.gaussian_sp_argmin_selection_contrast` (Lean) proves the smallest measurable argmin →P 0 (P(> 1/n) → 0) while
the largest stays ≥ 1/100 with probability ≥ P(N(0,1) ∈ [1.5, 2])/2 ≈ 0.02, so it does not →P 0. Cause: training the
endpoints makes this L = 1 output a cubic whose degree-2 coefficient is Θ(n) (proved for the witness,
`coefficient_bounds`: [0.9n, 4n]; `lemma:sp_convergence`'s hypothesis (2) fails, §9a item 4 there), which gives a
second O(1) zero. The same mechanism suggests the paper's own frozen-endpoint setting fails at L = 2 (heuristic, not proved).
Bounds hold only for n ≥ 10⁶ (`coefficient_bounds`).

## 2026-11-02 — HDiT's grown-start crossover: w* ≈ 135 at the coordinate check's lr, reached only at 512; above it merge / split fit flat

`experiments/crossover.py`, ratio-1 inputs only. Along w_outer (r = w_outer / 32) merge's output change is exactly
F + C, F = dW x1 (aligned, flat) and C = W0 dx (CLT, r^-1/2); split's is Sc + Sa + Sb, Sc = S1 (dz - C) flat, Sa =
dS z0 and Sb = S1 C r^-1/2. The engine's trained reading takes over above r* = (rms(W0 x0) / |F|)^2 at ratio 1.
- **Coordinate check's settings** (lr 2^-8, 10 steps): r* = 4.2 (w* ≈ 135). The term model predicts merge / split fits
  -0.09 / -0.11 over 32-1024 against -0.33 / -0.37 measured. Per term (3 seeds, 32-512) the r^-1/2 terms fall at
  -1/2, but the flat ones fall too: F -0.29 -0.32 -0.16 -0.27, Sc -0.40 -0.38 -0.21 -0.20 per doubling; F reaches
  merge's init only at w_outer 512 (0.0578 vs 0.0577). Below that self-consistent crossover the aligned updates shrink
  with width (not derived), so base constants place the crossover too early.
- **Above it** (pre-registered at 4a459f3fc: lr 2^-6, 40 steps, r* = 0.12, widths 32-512, 3 seeds, losses 0.24-0.32):
  merge.proj fit +0.07 (seeds +0.04..+0.10), split.proj +0.18 (+0.11..+0.24, noise-limited), predicted -0.00 / -0.01:
  pass. Per doubling the prediction (|slope| ≤ 0.03) fails: merge -0.11 +0.24 +0.20 -0.19, split -0.22 +0.65 -0.01
  +0.18; the r^-1/2 terms fall at about -1/2 while F and Sc fluctuate (Sc +0.68 at 64→128). The check still fails on
  three zero-init writers growing with width: down ff.down_proj +0.34, mid attn.out_proj +0.51, up ff.down_proj +0.50
  (not diagnosed).

## 2026-11-01 — A mean over the width of entries sharing a mean is Θ(1), not n^-½; fixed fan-ins share their input's norm

Review of the lineage sweep (task 28). `feature_reduce` read every sum as CLT: `relu(z).mean(-1)` over the width
derived n^-½ where it tends to E[relu(z)] (Θ(1), executed ratio 1.00 from n = 64 to 1024). It now records a coherence
verdict (a possible shared mean, or one source entry at several coordinates) and derives the LLN sum; over a fixed dim
its CLT constant rejects for copies (4 r executed, 2 r read), a layer-normed group (0 executed, 2 read) or a shared
mean. A mix of copies over a growing count with positive weights is likewise LLN (×16 from n = 64 to 1024). Two maps of
one fixed-size input are uncorrelated but share its norm: E[u²v²] / E[u²] E[v²] = 1 + 2/k (1.40 at k = 5, executed), so
their product's constant rejects; a one-hot input is exempt. On DeepSeek V4.1 the indexer's top-k selector and the
scores it masks now share the compressor's norm: the keymask constants reject (rules unchanged). A scalar map's Gaussian
law holds only for a random matrix's product over a growing side: a group RMS norm (n·n executed √2, read √3), an
attention output (1.11 vs 0.78) and a fixed fan-in projection now reject. The norm survives growing maps: a(h) · b(h)
with h = inp(x) over 5 features executes 1.31× the independent moment, relu(a(h))² 1.30×, and after causal attention
(each position averaging a different count) relu(b(·))² 1.145×; all now reject. Stated rather than derived: a
contraction's or attention's operands read given their shared fixed-size input (self-scores 1.40× at k = 5), operand
coordinates along a fixed contracted dim (2 copies: 2× the second moment; lineage reads RoPE's rotation alike), and a
lookup's cross-position law (emb(4) → relu → r·r: ρ predicted 0.295, executed 0.36–0.40, exact 0.375; todo 10.1).

## 2026-11-01 — HDiT on CPU along four axes: no sweep passes its gate; above the proxy the engine's optimum holds along width_outer, drifts like SP's along width_mid

`experiments/hdit_transfer.py`, pre-registered (`experiments/hdit_transfer_preregistration.md`), public API only,
engine pinned at b9386fae6 (the final head derives the same rules): CIFAR-10 diffusion, 300 steps, proxy width_outer 32
/ width_mid 64 / depths 1, nine sweeps (four axes, five pairs), SP / μP / engine, 702 runs. Optima in log2 lr; slopes
in octaves per doubling. The proxy is noisy (engine per-seed SD 0.32 > 0.3), so every verdict is labelled.
- **Gates:** no sweep passes plainly. lo, l and wm_lo pass (noise-limited, uninformative: SP also stays in range);
  wo, w, wm_lm fail; wm, lm, wo_lm fail (noise-limited). w fails only on determinacy (the 64 / 128 optimum is at an
  edge; range 0.41, slope -0.04).
- **width_outer:** engine -7.77 / -6.26 / -6.22 / -6.34 at 16 / 32 / 64 / 128: the one-head below-proxy point carries the
  failure; above the proxy the slope is -0.04 (seeds -0.23..-0.12) against SP -0.41 and μP +0.82 (one seed).
- **width_mid:** engine slope above the proxy -0.60 (seeds -0.74..-0.45), SP -0.59, μP +0.17 (one seed); wm_lm -0.39.
  The engine's init and lr equal μP's here; they differ in ε (negligible at 1e-8) and in ≥2-D decay (engine keeps
  lr·wd fixed, μP's falls as 1/ñ). Not diagnosed.
- **wo_lm:** engine +0.40 (seeds +0.28..+0.41), SP -0.35.
- **Test loss at the targets**, engine at the proxy's lr vs tuned SP (3 seeds each): within the larger 3-seed range at
  wo, wm, lo, lm, w, wo_lm, wm_lm; better beyond it at l (-0.0084) and wm_lo (-0.0068). Within range but worse in
  3/3 paired seeds at lm (+0.0047) and wo_lm (+0.0019).
- Below TP5's scale (one-head widths, 300 steps): read as early-training evidence, not a transfer claim.

## 2026-11-01 — Per-role lr on ViT and Llama: per-role base constants, no calibrated exponent; SP's single lr is no ceiling either

ViT's width-512 gap is per-role O(1) base constants: carried from d 128 by the engine's exponents (C_P) they close 0.960
of it (registered); post hoc, C_T − C_P -0.0608 says the transfer is incomplete. SP's single lr is no ceiling either:
on Llama C_P beats tuned SP in 3/3 seeds (on ViT it ties); C_T, selected in-sample, beats it everywhere. No calibrated
exponent finding; the one lead given a registered check, Llama's norm-gain lr, passed it.

`experiments/hf_pergroup.py`, pre-registered (`experiments/hf_pergroup_preregistration.md`; post hoc to #53; follow-ups
1 and 2 registered before their own runs): #53's matched setting (400 steps, L 2, d 128 / 512, seeds 1-3); one
graph-derived role's AdamW step (lr, and with it lr·wd) × 2^j, the rest at the engine's; base lr 2^-10 (ViT), 2^-9
(Llama); phase A agrees with #53 (ViT). Octaves of the multiplier; gain = val V(0) − V(best); ¹ from
follow-up 1 (phase B: undetermined at its search edge).

| ViT | o 128 / 512 | shift (per seed) | gain 128 / 512 | verdict |
|---|---|---|---|---|
| in | 0.23 / 0.44 | 0.21 (-0.03, 0.07, 0.00) | 0.0000 / 0.0000 | consistent with the engine (noise-limited) |
| hidden | -0.57 / 0.36 | 0.93 (0.33, 1.01, 1.75) | 0.0023 / 0.0000 | width exponent off (noise-limited, null fired) |
| write¹ | -5.17 / -9.10, both flat | -3.93 (-5.37, -4.52, -4.00) | 0.0519 / 0.0613 | width exponent off (null fired) |
| out | 4.03 / 4.74 | 0.71 (0.67, 0.68, 0.19) | 0.0823 / 0.0665 | width exponent off (noise-limited, null fired) |
| vector | 0.07 / -3.08 | -3.15 (-2.18, -3.21, -2.11) | 0.0000 / 0.0052 | width exponent off (null fired) |
| other (null) | 0.07 / -0.59 | -0.66 (-0.98, -0.48, -1.79) | 0.0000 / 0.0015 | width exponent off (noise-limited, null fired) |

| Llama | o 128 / 512 | shift (per seed) | gain 128 / 512 | verdict |
|---|---|---|---|---|
| in | 1.47 / 1.50 | 0.03 (-0.22, -1.00, 0.49) | 0.0249 / 0.0120 | base constant off |
| hidden | 0.53 / 0.82 | 0.29 (0.58, 0.33, -0.12) | 0.0024 / 0.0242 | base constant off (noise-limited) |
| write | -2.52 / -2.19 | 0.32 (1.67, 1.05, -1.00) | 0.0235 / 0.0371 | base constant off |
| out | 3.92 / 4.03 | 0.12 (-0.05, 0.11, 0.16) | 0.0397 / 0.0646 | base constant off |
| vector¹ | 2.92 flat / 7.83 | 4.91 (3.75, 3.99, 5.25) | 0.0012 / 0.0756 | width exponent off |

- Gap at d 512 (test, mean ± range): ViT engine 1.7203 ± 0.0746, tuned SP 1.6315 ± 0.0351; the d 128 optima
  carried by the engine's exponents (C_P), 1.6350 ± 0.0380, close 0.960 of it (0.921, 1.007, 0.974): registered
  reading "per-role base constants, and they transfer". Llama: "gap not reproduced"; C_P − tuned SP -0.0869, -0.0618,
  -0.0725.
- Each role at its own optimum (C_T, selected in-sample) − tuned SP is negative in every paired seed, both models,
  both widths; C_T − E -0.0490 to -0.1542.
- ViT write: flat at both widths, so its verdict locates noise; not an exponent item. Frozen (lr 0) − V(min J), only
  reported since o is determined: +0.0020 / -0.0002 (F 0.0047 / 0.0084); read post hoc, write is best near frozen at
  this horizon.
- Llama vector: d 128 "no improvement at high multipliers"; d 512 best at 2^8. With out at its optimum (2^4.03) the
  gain persists (follow-up 2, registered): Δ_8 -0.0259 (-0.0207, -0.0134, -0.0437), Δ_4 -0.0122, F 0.0047; 0.0497 of
  follow-up 1's 0.0756 is the interaction with out. The d 128 end is flat and same-sign seed shifts are by construction
  (bests 3 and 8): what holds is gain at d 512, none at d 128. A theory lead (todo 10.7).
- ViT's other exponent verdicts are null-fired; only out and write gain above the null role.
- Post hoc: C_T − C_P at d 512 -0.0608 on ViT (-0.0462, -0.0940, -0.0422), -0.0140 on Llama.
- Limits: 400 steps (a quarter epoch on ViT, below TP5.tex:626's minimum scale); one-at-a-time optima; C_T selected on
  the seeds it is tested on; follow-up 2 tests one rival at one width; init not probed.

## 2026-11-01 — KinksOK alone gives no n^-1/2 rate for relu programs; a margin condition does

`KinksOK` (no atom at the kink) gives limits but no rate: with g0 = W·1, m1 = avg(g0² − 1) and a moment
heav((g0 − 1)² + m1), every pivot is ≥ 1 and `KinksOK` holds, yet the error is ~0.46 n^-1/4 (numerical, n = 1e3–1e6).
A margin condition E[w·1{|κ*| ≤ s}] ≤ c s restores n^-1/2 and follows from the pivots for the relu MLP; not formalized.

## 2026-11-01 — Usable proved widths come from coupling the executed program to its limit, not from the general master theorem

Refines 2026-10-31. The general constant explodes in the parameter-perturbation term of the rate LLN: each stage's
tail is the integrand's Lipschitz constant squared times the previous tail, and that constant compounds through
products (×10^25, 10^47, 10^68 per stage of a 4-layer MLP); Cholesky, pivots, union bounds and Chebyshev add only
~10^2 per stage. Coupling the executed program to the limit-scale one on the same Gaussian columns (RMS scale) gives a
linear recursion with the limit's own variances (`used_once_init_rate`, `residual_init_window`), and homogeneous φ an
exact one (`mlp_init_rate_homogeneous`): relu chain widths 15, 52, 89, 127 (was 29, 1398, 6898, 28787), residual MLP
(branch L^-½) relu 624 at L = 4 and 874 at L = 12, tanh 157 and 202 (F = 2, δ = 0.25; true widths ~10–200).

## 2026-11-01 — At α = 1 one trained step forgets the hidden init weights on joint width–depth rays

Task 45. After one SGD step at the engine's α = 1 rates (residual L^-1, hidden lr L), the executed single-matrix
pre-norm stack is within O(L^-1/2) in RMS of the same step taken from zero-initialised branches, uniformly in width on
the event that every block has bounded operator norm (ε > 0, one input; exponents only, the constant is
double-exponential) (`trained_limit_one_step_alpha_one`); that network is an exact Euler scheme (1−ω)u + β_l v whose
scalar β follows an ODE (`zero_branch_ode_alpha_one`); at Gaussian init the output converges in probability along
every ray with log L = O(n) (`trained_limit_joint_ray_alpha_one`). So at α = 1 the hidden init weights enter the trained
stream only through the embedding and readout, and they drop out at most like the engine's `prop` entry L^-1/2. The
key lemma is a backward leave-one-out bound in L² (`backward_leave_one_out`); the pathwise version appears to fail
uniformly in n (a sketch, unproved), and the Tensor-Program moment route gives no rate uniform in program length. At α
= ½ the analogous coherence statement is proved only for linear blocks at one step, first order in the rates
(`prefix_linear_one_step_alpha_half`, constant uniform in n and L).

## 2026-11-01 — The lexicographic maximum does not transfer to the shipped lr

`Stage1` is proved at every depth for the normalised step (one step of normalised SGD or Adam). With the engine's
deterministic lr and ε (`shipped_xstar`) the facts at x* transfer: every probe is O_P(1) and every local action Θ_P(1).
The lexicographic claim does not: k = 1, tanh, σ_in = 0, input lr exponent λ_in = 2 > 1, σ_out = -2 has every probe
O(1) and is not lazy (executed numerically, not in Lean), so x* is not the maximum there. The shipped lr differs from
the normalised step by random factors of order one (Θ_P(1)), so the normalised step's argument is not uniform in the
constants.
Activations: what was measured is the readout coherence coefficient at the derived exponents (the K of 2026-10-31, the
sign `Coherence k` needs), on the Lean model's step, n = 2048, seed 0, a 48-setting grid of constants like
2026-10-31's. It is positive in every setting for relu, softplus, sigmoid, gelu and silu at k = 1, 2 with SGD and Adam
(k = 3 with SGD for relu, softplus, sigmoid). The proof covers strictly increasing C¹ φ, odd or one-signed (softplus,
sigmoid; relu needs a kink / no-atom route, gelu / silu new integral sign proofs). Monotone non-odd sign-indefinite φ
(1 + logsigmoid) makes it false at one constant (2026-10-31).

## 2026-11-01 — Lean audit: unstated attainment premises, and HDEPTH assumed incoherent grown maps

The statement audit (task 58) found no wrong exponent, but readings resting on unstated premises (attained undamped
steps, delta-rule path ties, centred pool values, uniform head scores, orthogonal decay updates, product change
moments, moving-beta steps); each is now a `Stated` emitted from structure. The α = ½ trained-stack theorems now
assume HDEPTH on the init-map part only, as the engine reads it. Open: `_TIES` upper-only terms still count as
attained (todo P0.2).

## 2026-11-01 — The width limit holds for all time on a basin, not at a duration-scaled lr

For the executed μP two-hidden-layer tanh MLP (one input, squared loss, SGD at fixed lr), the width limit holds
uniformly over all steps in probability (small targets η ≤ 1/784, |y| ≤ 2⁻⁷⁹; order-one targets |y| ≤ 1, η ≤ 2⁻⁹⁶⁰),
and the first step moves the hidden features order one in width (Lean, claims area `UniformInTime`). So derive's width
exponents read at any step count at fixed lr on that basin. Unverified (`docs/research/uniform_in_time.md` §5–6): off a
basin the reading fails at log n steps; with lr η/√T the trajectory collapses on s = t/T, so the result does not back
`sde`'s duration factors.

## 2026-10-31 — Writes identical in every block add coherently

The residual's init rule read the L blocks' writes as a CLT sum (√L) unless every weight of the block is shared across
depth. A write built from nothing that differs across blocks at init (not the stream; no per-block random or pretrained
parameter, buffer or noise draw; a gain's ones and zero biases are the same in every block), e.g. the same input
normalised and added by every block, or projected by one depth-tied matrix, is one vector L times: a coherent sum, L
(claims.RESIDUAL_DEPTH_SUMS (2), attained). `roles.identical_writes` derives this per stream update, and
`Assumptions.depth_tied` includes those updates: at a residual factor L^-1/2 such a stack has no stable parameterization
(writes grow as L^½ against the stream), which the CLT reading accepted. Each block's own projection of the same input
stays a CLT sum. The same test (`primitives.differs_at_init`) drives `copies.flows`, which read a pretrained parameter
along a copy axis as identical across copies. No zoo model has such a write (the derivation golden is unchanged).
Open, a soundness gap: `hyper_residual`'s forward bound (claims.HYPER_DEPTH_BOUND) reads the writes orthogonal across
blocks even when they are one vector (tied blocks or identical writes), so it accepts unstable stacks (the fully tied
conformance graph at fixed L^-1/2 derives with no issue, now stated as "depth bound of one-vector writes"); the coherent
bound through the mixings needs a new claim (todo, "Architecture lint").

## 2026-10-31 — HDiT merge / split: the inits couple the two widths; zero-init writes into a stream after a readout were capped by its init

**Crossed fans.** merge has fan-in fi = 4 w_outer, fan-out fo = w_mid. Its init must satisfy sigma sqrt(fi) <= 1
(CLT) and sigma fi fo^-1/2 <= 1 (W0 on the part of dx built through W0^T, `Assumptions.propagation`): sigma <=
min(fi^-1/2, fo^1/2 / fi), 1/w_outer along w_outer, w_mid-free along w_mid, w^-1/2 on the diagonal, where the engine
held the per-axis product 1/w, unreported. Joint rays now solve every crossed fan's init (`solve._crossed_fans`);
where the joint init is not returned it is held and stated (`crossed-fan inits held`).

**A stack after a readout.** The mid writers' writes were bounded over depth (`claims.RESIDUAL_DEPTH_BOUND`) by the
stream's init, w_outer^-1/2 after merge's readout init: lr ~ min(1, L^1/2 w_outer^-1/2) L^-1 w_mid^-1. Zero-init
writes exist only after the start's first update, which moves the stream by Theta(1), so the bound now reads
max(init, the start's change) (`Assumptions.grown_starts`); the change overtakes the init only above a crossover width
set by the base lr (stated). Not for SGD (stated per stream; docs/todo.md).

**Measured.** `experiments/merge_split_diagnostic.py` at a313b74, before both fixes: the -0.4 along w_outer looked like
a transient (flat after step 10); not re-measured since. Four-axis coordinate check (`experiments/coord_check_axes.py` at ab7f8b4b2, after both
fixes; CIFAR-10, Adam, 10 steps, widths 32-256): PASS w_mid, L_mid, w_mid + L_mid, conformance; FAIL w_outer (merge
-0.36, split -0.46, mid ff writer -0.39, was -0.68) and w_outer + w_mid (two writers at +-0.2). So task 48 item 2 (all
coordinate slopes within tolerance) is not met. Along w_outer at ratios 1-32 (widths 32-1024, 3 seeds, same HDiT rules
as the final head) the slope per doubling shrinks but stays outside tolerance: merge -0.40 -0.35 -0.32 -0.33 -0.25,
split -0.56 -0.44 -0.37 -0.28 -0.22. The mid attention writer passes; the mid ff writer is -0.22 (noise-limited) and the
mid blocks' outputs fall at -0.30 / -0.31: the middle level still receives less change as w_outer grows.

Open: docs/todo.md.

## 2026-10-31 — Proved finite-width rates certify the n^-1/2 exponent, not a usable width beyond the first layers

The Tensor Programs limit holds at rate n^-1/2 with constants computable from the program (`netsor_master_rate`, task
46): reused-use pivots bounded below, last uses may be exactly degenerate (the n^-1/4 of a √ of the Schur complement
is an artefact of working through Gram entries; the residual-norm route avoids it). The proved constants are ~1e14 for
one instruction, ~1e115 for a 3-instruction program and 10^(6.4e7) for one SGD step of a 2-hidden-layer MLP:
Lipschitz chaining with uniform constants plus Chebyshev compounds at least ~1e5 per instruction, so no proved width is
informative beyond toy programs. The init-chain bound (`mlp_init_rate`) is usable: n_min ≈ 30 at the first matrix's
output to ~3e4 at the fourth (relu, F = 2, δ = 0.25), about 4–5× per layer after the first, and the executed failure
rate at the reported width is below δ (`tests/test_min_width.py`). The engine reports widths only for init scales; training coefficients stay undetermined.

## 2026-10-31 — In the width limit at fixed ε₀, W_Q and W_K get no first Adam update; every other group does (small lr)

At init the n-scaled backward of the pre-norm transformer is odd and the forward even under the readout flip R → −R
(the frozen program reads ℓ'(f*) as a constant), so dP₀ → 0 in every layer and head; a second flip W_Q → −W_Q gives
step-1 scores 0 and causal-uniform attention (`transformer_adam_qk_step1_law`; engine finding 9 was SGD, one block).
The step-1 W_Q / W_K gradient is at the init (incoherent) scale, n^-1/2 below the training scale that the engine's ε
rule tracks (`gradient_scale = TRAINING`, `ATTEND_BACKWARD_PROBS`), so Adam damps it: the normalised update is
~ C/(ε₀√n), C = O(1) (heuristic estimate, not proved), so the limit binds only for n ≳ (C/ε₀)², astronomical at the default ε₀ = 1e-12; at practical widths the
step-1 update is plausibly sign-like (not proved). At the witness and below a non-constructive η₀(T, config), every
group but W_Q / W_K (γ_A when H ≥ 1) has Θ(1) own updates at every step 1..T (`transformer_adam_feature_learning`; steps
≥ 2 follow from step 1 by continuity in η). The trained embedding alone moves the stream by Θ(1), so stream movement is
not evidence of block feature learning. Fixed L. Open: W_Q / W_K at t ≥ 2 (expected O(η²) at small η).

## 2026-10-31 — Without rank stability the NETSOR⊤+ gap is bounded moments; TP3's NoRS proof does not close it

For jointly pseudo-Lipschitz programs the master theorem at every test degree holds iff the executed G-vars have bounded
empirical moments of every order (`netsor_moment_master_moments`); rank stability enters only through those moments.
They hold when every rank-unstable use is unread by later opposite uses (`RankStableOpp`, so every program in one
orientation per matrix). Outside that class the term-wise route fails: a normalised vanishing Gram-Schmidt residual can
have unbounded higher moments (a tent of width |m − m*|: fourth moment ∝ n^(1/2)), while the G-vars' moments stay at
their limits in numerics (the tent program of `tests/test_claims_no_rank.py`: the spiky direction's Ż coefficient is
O(n^(−1/2)), so the Ż term ⟨a_t, x̃^k⟩_n q_t stays bounded; the remaining sufficient condition is `ZdotMom`, not shown
necessary). TP3's `thm:PLNetsorT+MasterTheoremNoRS` proof (proofs.tex 3869-3968) asserts lemma ADeltah without proof,
conditioning on a vanishing set whose limit Gram is degenerate (coefficients E ∂Z^Δh/∂Z^v̄ with Z^v̄ = 0 are undefined),
and cases 1-2 condition on the core set though θ reads the vanishing set; line 3932's h¹ should be ĥ⁰/(‖ĥ⁰‖/√n). Belief:
the theorem is true; status: open (todo item 4: `ZdotMom`, with (M1)+(M2) sufficient for it).

## 2026-10-31 — Adam's batch / duration exponents under Gaussian innovations; fixed-memory Muon's susceptibility changes sign

Task 47; paper proofs in `docs/research/adam_sde_theorem.md`, Lean status in `docs/formalization.md`; numerics (shipped
step, float64, 2·10⁵ paths) are within 2 SE of every exact formula. Evidence, not inputs.
- **Exponents.** At a frozen parameter with iid Gaussian innovations, the weak force f/s = φ/√K, eps = e s co-scaled
  with the noise and β2(K) ≥ β_min > 0, the executed Adam step's horizon increment has, eventually in K, mean Θ(φ√K) and
  standard deviation Θ(√K) (Lean, `adam_sde_limit_classes`; Θ only, explicit for K ≥ φ²: at β_min = 0.999 the drift lower bound is positive
  from K ≈ 2.4·10⁴ at φ = 1 (1.4·10⁵ at φ = 0.1), the diffusion's from K ≈ 1.7·10⁵ at φ = 0.1 and 1.4·10⁷ at φ = 1, every K at φ = 0; numerics at
  K = 2000 put the true constants within 16% of 1), so the batch / duration exponents in all three memory classes equal
  `sde.schedule`'s: lr and coupled decay √(B/D), decoupled decay B/D, ε ∝ B^-½ (the "if" direction:
  `adam_sde_scale_invariance`; strict dependence on e is paper-only). No rule changes. Not derived: the β-clock
  exponents (the frozen model ignores the clocks), the moving-parameter limit, the sharp C5 / C6 regime, non-Gaussian
  innovations. `sde.schedule` cites the claims for every memory class under default Gaussian innovations and calls a
  response derived only when the schedule is determined. The stationary offset is exactly zero for independent
  sign-symmetric laws (`adam_sde_centring`); the ρ3 = E|z|³ certificate is only sufficient and, unless innovations are
  stated, stays unchecked although the offset vanishes.
- **β regime.** Denominator concentration uniformly on a window of N steps holds iff (1−β2)·log N → 0 (paper; Lean has the
  sufficient fourth-moment union bound, `adam_sde_denominator_window`). β1² < β2 is not needed for the response (a proof
  artefact of |m| ≤ Λ√V); it only keeps Λ_t bounded (`adam_sde_ema_lambda`).
- **Bias correction.** Var M_K = K + (π²/6 + o(1))/(1−β1) for the shipped step, not K − O(1/(1−β1)) (that is the uncorrected
  filter). The slow class's diffusion constant is the bias-corrected v(κ) ≥ 1 (v(2) = 1.607), not the integrated-OU
  value 0.381 at κ = 2. `adam_clock_rule.md`'s ninth follow-up note gives the latter for a stationary momentum, not the shipped
  (zero-initialised, bias-corrected) step, and now says so; its exponents are unaffected.
- **Muon.** The executed map's susceptibility J (λ_min of its symmetric part; also the real eigenvalue where one is
  forced) is positive for isotropic noise, any shape and ε ≥ 0 (paper: J = jI, σj ≥ (17/25)/√(mn+1) at ε = 0;
  Lean: tr J > 0, `post_filter_muon_susceptibility_trace`), and, near-isotropic, for ‖Σ/λ_min(Σ) − I‖_F < τ_{m,n} =
  1.36/(√6·1.21·√min(m,n)·√(mn+1)) (paper; τ = 0.145 at 2x2, 0.056 at 4x4, ≈ 0.46 n^-3/2; smaller for ε₀ > 0);
  numerically positive for independent-entry / Kronecker noise. Counterexample: 2x2, Σ = ½vec(I)vec(I)ᵀ + δI. At δ = 0
  the traceless-symmetric eigenvalue L(ε₀) has rigorous enclosures (`python -m experiments.muon_susceptibility cert`,
  mpmath interval arithmetic, ~5 min) [0.7998, 0.8143] at ε₀ = 1e-3, [−2.6273, −2.6153] at 1e-4, [−6.0865, −6.0606] at
  1e-5, [−13.854, −12.343] at 1e-7, so it is negative for small δ > 0 (continuity); Monte Carlo puts the sign change at
  condition number ≈ 1e4. Fixed-memory Muon's √(B/D) rule cannot be derived without a spectral premise; the engine's
  refusal stands.


## 2026-10-31 — The score-row law is exact under its tables, key-centred, and covers zero positions

`softmax.RowLaw` evaluates every softmax-row expectation exactly under the stated row law (Gaussian keys and constant
keys of score 0, a score RMS per row), given its fixed-seed 20000-draw moment tables (Monte Carlo, seed-dependent: E c^4
24% off 2M draws at score RMS 3, 8 + 1 keys; `ScoreRows.source` 0.5-0.8%; score RMS rounded to 3 decimals), for any
values' covariance V; it replaces the beta Pi V Pi same-row term (one row at score RMS 3, skewed V, 5 keys:
off-diagonal 0.7% off, the old form 28%). A part shared by every key position cancels in the softmax and in dS's zero
row sums, so rows read at score RMS x sqrt(centred share): exact for equicorrelated keys (a random key bias) when the
row sees no constant key. Against a constant key's score 0 the common part does not cancel (a random offset the
two-class law has no class for): at the centred share it was off by +0.6..+2.2% / 7-15% (E Sum p^2 / D_tt,
equicorrelated 0.5 / 0.8 plus one constant key; +0.0..+2.1% / 7-14% at 4 + 1 keys, score RMS 1-3), so such rows reject
(`classified`). Other key covariances read at their centred mean (independent review's Monte Carlo against `classified`
+ `build_score_rows`): AR(0.7) +3% / 12%, two blocks at 0.9 +29% / 44%; two_layer's K within 0.3% (energy 0.8%), the
old uncentred reading 15-30% off. The query side centres the keys but not the values' shared part: centring both reads
two_layer's W_q at 0.40 of the executed, 2.5x low (the realised-correlation gap of 2026-10-24). Positions' unequal
powers from an upstream attention are read at their mean. RMS ratios after centring (W_q / W_k / W_v, 1800 passes):
two_layer 1.11 / 0.92 / 1.07 -> 0.749 / 1.15 / 1.00 (the old over-estimated score scale had hidden the 0.75-0.85 W_q
deficit of the other cases), lookup 1.09 / 1.03 -> 0.91 / 1.16 (W_q / W_k), random key bias 0.796 / 0.95 / 0.95; the two
W_q values are outside the RMS budget and pinned. Covariance distances, two_layer W_q / W_k / W_v: 0.19 / 0.13 / 0.18 ->
0.155 / 0.11 / 0.12.

Zero key / value / query positions (add_zero_attn, zero-initialised bias_k / bias_v, zero tokens) are constant keys and
zero rows (`softmax.ScoreClasses`): the first-step constants derive. Executed (`zero_slot_T4` 4 + 1 keys,
`zero_slot_cross_4q_6k` 4 x 6 + 1, three blocks of 1800 seeds, both target laws) every comparison passes at the shared
budgets; first-block RMS ratios W_q / W_k / W_v 0.83 / 0.98 / 0.96 and 0.82 / 1.08 / 0.96. The null (the slot read as an
ordinary Gaussian key) has weak power: it fails the value slot's gradient (3.8x and 8.7x the executed, 5.8 and 8.6
budgets), the 4 x 6 key slot's (2.6x, 2.7 budgets) and W_q's RMS (0.69 in both, 1.2 budgets), and passes every kernel
(at most 0.55 of the budget), every step coherence, W_k's and W_v's RMS and the T = 4 key slot (1.15x): one slot among 5
or 7 keys barely moves them. It reads every key at the pair-averaged score RMS (sigma sqrt(4/5) at T = 4), combining
the slot read as Gaussian with under-scaled real keys. Open, pinned two-sided on each block (pooled over the three
blocks): T = 4's key slot gradient 0.776 of the executed, W_q 0.785 (T = 4) and 0.775 (4 x 6); inside the budget: 4 x
6's key slot 0.802, the value slots 0.986 / 0.863. The mask cases' W_q outside the budget is pinned the same way: 0.792
/ 0.772 / 0.788 for 4 x 6 causal, unmasked and windowed (6 x 4 causal 0.814 and the windows over 8 or 4 keys 0.83 / 0.82
stay inside).

A random bias's init energy now enters `Bias.predict` and its first-step uses (it was read as zero): a random bias on the
keys is a shared key part (cancels, above); a random bias_k appended position still rejects at position concat (a
nonzero constant token shared across sequences). Other primitives with the same gap: todo P0.7.6 item 9. Plain forward
`predict` reads zero positions as Gaussian keys and does not centre the score RMS (stated). Still rejecting: todo
P0.7.6 item 5 (sinks included: their rows are the constant-slot law now).

## 2026-10-31 — Routed members' own changes add as sqrt k on a member-private input; the weights' change is D^-1/2 coherent at init

**Split.** A routed matrix use sends its coherent parts (SIGN_UPDATE_COHERENCE term 0, PROPAGATION_SPLIT term 0, a
grown map's coherent action) to "shared", its CLT action and, on a member-private input (`route.member_private`), its
fluctuations to "local"; the route reads member-private values' local change as √k (ROUTE_FORWARD, stated
`uncorrelated members' own changes`). Only a route reads the split.

**Member-private input.** Scores frozen, Adam: the routed change measures −0.51 ± 0.02 for the engine's −1/2 (aligned
reading 0).

**Shared input.** Members on one input correlate through the positions both sum over, Θ(k / N) per pair (Stein and
Sheppard, first order in E[1/M]), so their fluctuations add as k + k(k−1)ρ, exponent max(top/2, top + (top − over)/2):
the aligned reading is the exponent where k / N or k is fixed, an over-estimate on joint experts × granularity rays
(open). On the claim's input law the slope is −0.10 (k / N = 1/2) and −0.33 (1/8) against the engine's 0, which the
tests check as an upper bound only.

**Weights' change.** Σ_e Δw_e (v_e − u) splits along the output gradient (aligned over the k members: the router's own
descent; D^-1/2 of a member's term at the init reading, a CLT sum over the D value coordinates) and off it (√k):
claims.ROUTE_WEIGHTS_SPLIT, an identity whose crossover the derivation records (k = D at unit constants; in a toy layer
with D = 32 the along-g part is 40× below the members' term at k = 128, so the constants put it near k ~ 2e5).
Training keeps the aligned reading. The full block's routed change along granularity measures −0.47 (k = 2-8) against
the leading 0: the dropped −1/2 terms lead there and the declared two-term law fits.

**Finite-size factors.** The router-only block along width × granularity rises toward the rules from below through
two factors the rules read at 1: the selected-mean centering ((k − 1)/k, its root per weights' change and per unit of
the update's degree) and, under Muon, the router update's row-space share (√(r/s), r = min(R, d, N) < s = min(R, d)).
The engine computes both (`Derivation.rises`); at k_base = 8 with 4 positions per step all three optimizers conform.

**Open.** Muon's routed change at k_base = 8 with 8 / 16 / 32 positions per step measures −0.40 / −0.37 / −0.32 for
−1/2, normalised or not, beyond both factors: a flat router update has no derived coherent / own split, so the
weights' split is neither derived nor a bound for it (`unsplit router update`).

**Coefficients.** The init-reading routed change (normalised Adam) 1 → max(min(1, g^-1/2 n^1/2), n^-1/4); unnormalised
Adam and nGPT on joint width × granularity rays: W_down's lr min(g^-1/2 n^-1/2, n^-1) → min(g^-1/2 n^1/2, n^-1) and
the eps of W_router, W_gate, W_up, embed and ln (sampled-on-budget); each axis alone is unchanged. The release DeepSeek,
DeepSeek-V4.1 and Kimi K3 replicas keep every exponent.

## 2026-10-31 — Falling steps state their damping cap; unit rows under a strict order; declared one-use first steps

A step of negative gradient degree (Shampoo2: -1) is sized at the training scale but largest at a smaller gradient: it
states `step falling with the gradient`, whose damping caps the peak at (1 + k) / (2 sqrt k) at degree -1, k = c r for
eps = c ||G||_F^2 on a flat rank-r gradient (5.05, 2.60, 1.45 at r = 1, 4, 16, c = 0.01, executed), a closed form in
degree and damping power otherwise; an undamped one is refused. Unit rows (`unit_row_moment`) and capture's spanning
persistence are read only under a strict exponent order, so NorMuon rests on attainment again. A post-step moment's
one-use first step is a closed form in the law where its inner declares its one-use direction
(`Transform.one_use_direction`, checked against execution); AdaMuon's entry moment reads the law's E ||G||_1, so a
heavy-tailed signal reaches it. Drawn first steps are refused above 2^24 entries. The momentum ledger bounds every
taps-plus-tails filter, MARS's uncorrected first-step term included.

## 2026-10-31 — Capture: rules A and B need the row space, the flat branch does not; manifolds are uncertified

Refines 2026-10-30. A flat full-rank update with fan_in <= fan_out spans the input space, so Muon's flat saturated
capture branch holds whatever its row space: AdaMuon (Sign(M), `SIGN_FULL_RANK`) and an entry or column post-moment
now get that certificate there, and rules A and B (and the depth descent) stay undetermined. A manifold's retraction
adds a term along W of unbounded share, so a parameter on a sphere, Stiefel or a spectral ball states
`uncertified input capture`. A graft's norm shape is not executed: its capture is the uncertified one and its damping
rests on attainment. A rows moment over Newton-Schulz of full row rank is deterministic (unit rows up to the saturated
band), so its eps is a guard (`unit_row_moment`). Full row rank is literal (rank >= fan_out): exponents decide it only
where fan_out grows strictly slower than fan_in and R. NorMuon's classifier head (fan_out and R = uses both fixed) is
undecided: at rank 1 of 12 outputs (12 x 96) the executed row norms^2 spread 0.0013-0.18, at rank >= 12 they stay in
the band (`tests/test_attained_step.py::test_newton_schulz_rows_are_unit_exactly_at_full_row_rank`).

## 2026-10-31 — HF Llama and timm ViT on CPU: the lr optimum transfers; at width 512 the engine trails tuned SP on ViT even with matched policies

`experiments/hf_transfer.py`, pre-registered (`experiments/hf_transfer_preregistration.md`), public API only:
`transformers` `LlamaForCausalLM` (TinyStories bytes) and `timm` `VisionTransformer` (CIFAR-10), from configs; arms SP,
μP (TP5 Table 3, base-width form) and Engine (`trace` → `derive` → `parameterize` → `init_` / `apply_multipliers` /
`param_groups` → AdamW); 400 steps, half-octave grids, val selects, test reports; widths 64-512 at L 2, depths 2-8 at
d 128, proxy d 128 L 2. Far below TP5.tex:626's minimum scale; ViT sees a quarter epoch.

Pre-registered drift of the optimum lr (octaves per doubling / range in octaves; Engine and SP 3 seeds, μP 1):

| | SP | μP | Engine (seed slopes) | gate |
|---|---|---|---|---|
| Llama W | -0.76 / 2.22 | +0.11 / 0.59 | -0.00 / 0.19 (-0.13..0.15) | pass |
| Llama L | -0.08 / 0.57 | = SP | +0.21 / 0.57 (0.17..0.24) | pass, noise-limited |
| ViT W | -0.51 / 1.64 | +0.03 / 0.23 | +0.19 / 0.74 (0.07..0.23) | pass, noise-limited |
| ViT L | -0.50 / 0.99 | = SP | +0.08 / 0.24 (-0.10..0.33) | pass, noise-limited |

Test loss at the targets, proxy lr transferred (3-seed mean ± range; † 1 seed):

| | Engine | tuned SP | SP-transfer | μP-transfer | pre-registered claim |
|---|---|---|---|---|---|
| Llama d 512 | 1.233 ± 0.016 | 1.207 ± 0.007 | 1.375† | 1.226† | no match (+0.026) |
| Llama L 8 | 1.281 ± 0.010 | 1.364 ± 0.041 | 1.386† | = SP | no match (-0.083) |
| ViT d 512 | 1.740 ± 0.045 | 1.625 ± 0.043 | 1.649† | 1.740† | no match (+0.115) |
| ViT L 8 | 1.752 ± 0.014 | 1.824 ± 0.020 | 1.797† | = SP | no match (-0.072) |

Confounded: SP and μP clip at norm 1 (binding on a median 48% / 72% of Llama SP / μP steps, 98-100% on ViT; at the
d 512 tuned-SP and μP points 84-92% on Llama, 100% on ViT, Llama SP-transfer 12%; pooled over every run) and the engine
does not; the engine decays norm gains and biases and SP / μP do not; μP has one seed. Along depth the engine beats
tuned SP at L 8 under these policies only. A follow-up registered before its runs (designed after seeing the d 512
results, so post hoc against them) removes all three at d 512 (no arm clips or decays 1-D parameters; 3 seeds
everywhere; d 128 and d 512, L 2):

| d 512, matched | Engine | μP-transfer | SP-transfer | tuned SP | tuned μP | tuned Engine |
|---|---|---|---|---|---|---|
| Llama | 1.230 ± 0.008 | 1.275 ± 0.061 | 1.347 ± 0.047 | 1.214 ± 0.022 | 1.269 ± 0.042 | = Engine |
| ViT | 1.720 ± 0.064 | 1.751 ± 0.048 | 1.661 ± 0.008 | 1.632 ± 0.035 | 1.742 ± 0.090 | = Engine |

- The optimum transfers along width and depth on both models, at CPU scale only, and close to the limits (ViT W range
  0.74 of 0.75; slopes +0.19 and +0.21 of 0.25); SP's drifts along width as TP5 predicts. The depth gates have 3
  points; Llama's does not separate the arms (SP passes). Matched shifts d 128 → d 512, seed-averaged (signed per-seed
  min..max), Llama / ViT: Engine +0.08 (-0.09..+0.24) / +0.26 (+0.07..+1.00), μP -0.14 (-0.30..+0.09) / +0.45
  (-0.50..+0.67), SP -1.33 (-1.49..-1.28) / -0.88 (-1.47..-0.84); single seeds disagree in sign for Llama's engine and
  both μPs.
- Matched, the transferred engine is within the registered tolerance of tuned SP on Llama (+0.016 < 0.022), but worse in
  3 of 3 paired seeds (+0.002 to +0.023); without clipping tuned SP's range widened (0.007 → 0.022) and its best lr
  moved (2^-11 → 2^-10.5). On ViT it trails tuned SP (+0.089 > 0.064; 3 of 3 seeds). Against μP-transfer it is within
  tolerance on both models yet better in 3 of 3 paired seeds (by 0.001-0.078); tuned engine vs tuned μP: -0.039 vs
  0.042 and -0.022 vs 0.090. Both μP-family arms trail tuned SP on ViT.
- Diagnostic (registered before its runs): the engine at ViT d 512 with SP's ε and SP's ≥2-D decay, all else the
  engine's, 3 seeds: 1.722 ± 0.072, matching the engine (+0.002) and trailing tuned SP (+0.091; 3 of 3 seeds). ε and
  matrix decay do not account for the ViT gap; the engine's init and per-group lr remain. Not tested: which of those,
  and whether the gap closes with training length.
- Every number is printed by `python -m experiments.hf_transfer analyze` (with `--diagnostic`) from the run JSONs. The
  release μP arm's init was corrected to Table 3 (PROTOCOL.md change log, 2026-10-31). Open items: todo 10.7.

## 2026-10-31 — The Master Theorem holds almost surely; in-probability rank stability is strictly weaker than Yang's

Complete convergence (bad-event probabilities summable; for moment-free programs O(n⁻²), from a fourth-moment LLN)
gives a.s. convergence under every coupling of the widths, and under Yang's product coupling it is equivalent to a.s.
convergence (`as_coupling`). So `netsor_general_master_theorem` holds a.s. with no new hypothesis
(`netsor_general_master_as`), and NETSOR⊤+ holds a.s. when the zero-pivot events are summable (`RankStableI
SummableRate`, the zero-pivot part of Yang's a.s. rank stability; `netsor_moment_master_rate`). The in-probability
`RankStableG` is strictly weaker: x_3 = relu(relu(m1)² − |m2|)·𝟏 (m1, m2 averages of two iid N(0, 1) G-vars) has
P(empirical pivot ≠ 0) ≥ c/√n, not summable, yet → 0 (`rank_stability_witness`). For nonlinearities Lipschitz-stable at
the limit moments (`StableLipAt`) no rank hypothesis is needed: the frozen program is moment-free and the executed one
stays within O(n⁻²) bad events of it (`netsor_moment_master_stable_as`, degree-1 tests). Even `RankStableG` can fail
there: x_3 = 𝟏 + relu(m1)·g0 has P(empirical pivot ≠ 0) bounded below (same claim). In general some rank condition is
needed (TP2 [F:395-402]). n⁻² is this proof's rate, not the sharp one.

## 2026-10-31 — Hidden matrices are universal; vector-like parameters are not

The exponents never depend on the init law. The limits do not either for square hidden matrices (fan-in = fan-out, one
width): any i.i.d. standardised entry law (PyTorch's uniform, truncated normal, Rademacher, any bounded mean-0 law
rescaled) has the Gaussian init's limit for NETSOR⊤-form programs (linear maps and pointwise nonlinearities, with
transposes and reuse): smooth φ (proved from `PolySmooth`, which Lean has for tanh; GELU / SiLU / sigmoid / softplus
satisfy it on paper) under every finite moment, Lipschitz φ incl. relu under sub-Gaussian tails, every test degree; the
init forward pass of any pseudo-Lipschitz φ (relu², every finite moment suffices); the
executed SGD MLP's output and network law (a limit after training that is nonzero is not proved; the t = 0 one is 0)
(`claims/universality.py`, area Universality; matrix-by-matrix mixtures too). Rectangular hidden matrices (d → 4d) and
softmax / attention / norm ops are not covered. The constants of vector-like parameters (fan not growing: embeddings,
first layer, readout, biases) depend on the entry law (Golikov–Yang Principle 2), so quantities read through them,
first-step laws, unit-scaling quadratures, are the Gaussian init's: `init_law.stated` lists them (`vector_like`). Open:
relu² outside layered programs, relu SGD, Adam / Muon / norm / attention training under non-Gaussian init.

Refines "Orthogonal init changes constants, not exponents" (2026-10-23): for square Haar-orthogonal matrices the forward
pass with each matrix used once has the Gaussian limit, any pseudo-Lipschitz φ and test degree
(`netsor_layered_haar`); used transposed after a forward use it can differ (ms of Wᵀ W 1/n: 1 under Haar, 2 under
Gaussian; `haar_transposed_witness`). Training-time limits under orthogonal init stay tested, not proved.

## 2026-10-31 — Depth coherence on the joint ray: α = 1 upper-bound exponents hold for every history; α = ½ coherence stays bounded (κ ≤ 1.6) but untheorised

Task 45 (`docs/formalization.md` "task 45"). At α = 1 the upper-bound exponents need no coherence policy: T SGD steps
(decay included, single-matrix stack, no width–depth relation) and AdamW (two-matrix stack, power-law rays with log L
= o(n)) keep the stream displacement, each block's own update × L and the depth sum bounded uniformly in n and L, and
the init stream tends to the embedding as L → ∞ for every n; lower bounds are proved at step 1 only, under an
alignment hypothesis. These certify exponents only: the constants and the SGD lr threshold are not numerically useful.
At α = ½ the init stream's mean square has a joint limit (any order of n, L; two-matrix relu block) and the backward
signal is O(1) when log L = O(n), but the policy `DEPTH_COHERENCE` (the Lean predicate `PrefixSlack`) stays unproved
for gradient histories.

Measured on the shipped path (`experiments.prop_prefix`; α = ½, SGD and Adam with ε = 1e-4, P ∈ {1, 4}, T ≤ 8, rays n
= L (L ≤ 256), n = 4L and n = 512 (L ≤ 128), n = 32 (L ≤ 512), n = 256 (L ≤ 512), ≥ 3 seeds): seed means κ ≤ 1.6 and
prefix constant ≤ 1.2 everywhere (the prefix constant reaches 1.9 on single seeds). κ is not flat: on n = L with P = 1
it rises from 0.56–0.66 at L = 8 toward 1 (all-L slopes up to +0.18 ± 0.07, L ≥ 16 slopes ≤ +0.09 ± 0.06), and with a
frozen embedding it rises to 1.48–1.56 at L = 128 (all-L slopes +0.08 to +0.12 ± 0.03) and then flattens (n = 256, L =
32–512: 1.46 → 1.53, +0.02 ± 0.02). Positive control: κ ≈ 0.22 L. The coupling that could break the policy is the
backward-probe part of the Gaussian conditioning of B_l⁰ on the history. At n = 256 (P = 1, T = 8) the depth-averaged
|cos(ζ_l, Δx_l)| between block l's init backward sensitivity and its stream change exceeds its random-direction null
at every L, and √L × the excess falls from 0.16–0.30 at L = 16 to 0.06–0.14 at L = 128: the alignment decays at least
like L^-½ (O(c) per block), which keeps the sum O(1). On n = L rays the statistic sits at its null and cannot resolve
this. The missing lemma is that drift budget for T ≥ 1. Conjecture (no theorem or experiment): breaking it needs a
Θ(1)-lr group reading block Jacobians without a factor c, tied weights, T growing with L, or an atom of Adam's leading
gradient at 0 as ε → 0. Evidence is ReLU, one loss family, n ≤ 512.

## 2026-10-31 — The readout's coherent term can vanish for a monotone non-odd activation

`derive_for(mlp(k, act, biases=False))` gives the readout init n^-1 for every activation: the readout's coherent term
n^(1+σ_out)·(1/n)Σ_j Z_out,j Δφ(h_(k-1))_j must have a nonzero limit K. For φ = 1 + logsigmoid (strictly
increasing, not odd), k = 2, one step of normalised SGD, K is affine in the hidden step constant and vanishes at one
value (c(h,μ) ≈ 3.11 with c(in,σ) = 0.3, c(in,μ) = 5): W_h's own update, read on its moved input, has the sign of
E[φ(h⁰)φ(h¹)] < 0 there and cancels the propagated term. At that constant σ_out = -1/2 is stable (Monte Carlo to
n = 16384), so x* is not the lexicographic maximum of the executed feasible set. For odd strictly increasing φ, sign
K = -sign ℓ'(0) at every constant, for SGD and Adam and every k ≥ 2, is proved (`sigma_cohL_neg`: the induction
ρ_m = E[a_(m-1) a'_(m-1)]/E[a_(m-1)²] > 0 closes by pairing); the generic-constants-only case for non-odd monotone φ
stands. A one-signed monotone φ makes ρ_m ≥ 0 trivially (proved for strictly increasing C¹ φ, `Hyp.oddOrOneSigned`);
softplus, sigmoid and relu show no sign change over a grid of 48 constant settings (W_in init 0.3, 1, 3 × W_in step
0.3, 1, 5, 20 × hidden step 0.1, 1, 3, 10; n = 2048, seed 0) at k = 2 and 3 with SGD and k = 2 with Adam. Generic
constants still give K ≠ 0.

## 2026-10-30 — Release-model conformance: Llama conforms, DeepSeek's misses are the step-0 reading and open mHC items

Gate 1a.1's `module_conformance` (tolerance 0.4; widths 128-512, depth 2-8, experts 4-16, other stacks at 2 blocks;
3 seeds, one step; coord.py's call, CPU). **Llama: 0 of 204 checks miss.** **DeepSeek V4.1: 270 of 2,703 miss** under the
gate's training reading, 117 under the init reading (an identical run: 268 / 116). Every miss is attributed:
- **Step-0 reading (153, pass under init):** gradients at init sum independent terms (shared K = V head, mHC gates, the
  decoder's reads of the reused KV); the training reading adds them coherently, so a step-0 measurement cannot test it.
- **mHC res path (69; todo "Open, mHC"):** copy backprop keeps the raw Sinkhorn gradient as a bound for ε > 0;
  measured, it is second order in the copy deviations (≈ L^-2, n^-1.5), and along depth its radial part is a sum of
  later write terms, so the init reading's stream-gradient independence fails.
- **Pre gates along depth (2):** the first block's pre path is zero up to the norm's eps (+0.20 in the block average,
  RMSNorm's `SCALE` invariance undeclared); a further ~0.2 is unverified.
- **Scalar gates (11):** one degree of freedom per block, so 3 seeds give slope sd 0.3-0.9; at 12 seeds all but
  `dec.0.moe.hc.alpha_pre` (0.40 off) land on the engine.
- **Width deltas (35):** gate-row gradients sit far below ε, so Adam's first step is g/ε (step-0 reading); the own term
  is the SIGN rule's √(1 + n/P_eff) crossover, while provenance reads W₀·Δx as built (n^0): a bound reported as attained.

MoE primitive case: `Route.delta` reads the k members' changes aligned but along granularity they add as √k (routed
change g^-1/2 measured, g^0 engine); fix design in todo P0.10 item 2 (task 37).
Measurement errors fixed on the way: a one-block depth base (Llama's attention-norm delta +1.54), `gradient_scale="init"`
re-solving instead of reading the shipped scales, and unheld top-k selections (DeepSeek's stream deltas -0.5).

## 2026-10-30 — A renormalised stream forgets its writes at rate c^2, not c

The normalised residual h = normalise((1 - c) x + c b) was first declared with a memory of 1/c blocks (the -c x shrink).
fp16 emulation of the executed recursion measured an accumulation error slope of 0.50 along depth at alpha = 1/2,
where 1/c predicts 0.25. With writes uncorrelated with the stream, renormalising undoes the -c x shrink to first order,
so the stream forgets at rate c^2: memory M = min(L, 1/c^2) (alpha 1: K = L; alpha 1/2: K = L, gain L^1/2), stated as
`residual.UNCORRELATED_WRITES`; writes aligned with the stream forget over 1/c, which the declared length bounds.

## 2026-10-30 — lint's precision findings hold on executed low-precision training; the zero-init readout bias does not

`experiments/precision_lint.py` trains `mlp(2)` and the pre-norm stack on the shipped path (muP and unit gauges, Adam
and SGD) with weights stored in bf16 / fp16, widths 64-1024, three seeds, fp32 storage as the null. `lint`'s
stagnation set (the hidden matrices) equals the parameters whose stalled fraction keeps growing (flagged >= 6 seed SE
per doubling, unflagged <= 2); its E4M3 range set equals the measured drifting tensors; measured exponents are within
0.14 of the engine's. fp32 storage stalls too (1e-5 to 6e-4 at 1024, growing): the exponent is format-free. Two
contradictions, both on the zero-init readout bias: (a) its output's init row carries the grown scale (Theta(1)), so
lint misses the logits' n^-1/2 drift at init; (b) its trained RMS shrinks with width (slope -0.14 to -0.28) against
`DOMINANT_PART`'s Theta(1), so its step / weight ratio grows. (a) needs an init-only forward; (b)'s cause is open
(it correlates 0.2-0.8 with minus the init logits' per-class offsets, which shrink as n^-1/2).

## 2026-10-30 — At a nonzero limit gradient the first Adam step has a limit even at ε = 0

At T = 1 and ε = 0 Adam's step is the sign update, and sign(δh2_i x1_j) = sign δh2_i · sign x1_j factorises the W
term, so the executed network is a piecewise program with sign nonlinearities and three moments. If ℓ'(0) ≠ 0 (so
ℓ'(f*_0) ≠ 0, since f*_0 = 0) and act, act' vanish only on null sets, no kink has an atom and the limit exists
(`adam_eps0_one_step_limit`, network law included): tanh with the logistic loss has one, tanh with ℓ' = id
(ℓ'(0) = 0) has none (`adam_eps0_degenerate_no_limit`). The vanishing of ℓ'(f*_0), not ε's width
scaling, separates these two tanh cases (T = 1). T ≥ 2 is open (an a.e. `Outer.outer_lln`).

## 2026-10-30 — Act-generic Adam limits need no bounded act; relu Adam needs a no-atom device, disjoint supports give it for batches

The act-generic Adam limits (batch, NormAdam) need act' bounded and Lipschitz (or a piecewise expression with no atom
along the limit rows, `KinkFree`), not act bounded. For relu, `KinkFree` is `NullTop` (no atom of h1*, h2* at 0): proved
for the single-input MLP, for NormAdam with a trained or gain-only gain at every program scale, and for batches with
nonzero inputs of pairwise disjoint supports (`adam_batch_relu_null_top`), with ℓ' ≠ 0 needed only at the limit
outputs (squared loss, nonzero target, T = 1: `adam_relu_squared`). Disjointness is a proof device (overlap fails the
same-coordinate separation), so `NullTop` for overlapping supports is open (todo P0.4). Shipped-optimizer relu outputs
fall with width and approach the frozen-program Monte Carlo limit.

## 2026-10-30 — A zero input breaks batch ReLU's syntactic KinksOK; at one step it is the only obstruction

A zero input puts the atom of h1_s at 0 under the coefficient ⟨x_b, x_s⟩ = 0, so `KinksOK` is false for T ≥ 1 there
(the syntactic hypothesis; the limit itself is expected to exist, not proved). At T = 1 `KinksOK` holds iff every
input is nonzero (`batch_relu_kinks_ok_one_step`); for T ≥ 2 nonzero inputs plus FwdFresh and BwdFresh, pivot-like
conditions on the limit Cholesky factor, suffice and are not claimed necessary (`batch_relu_kinks_ok`). Freshness is
witnessed at B = 1, B = 2 (T = 1) and orthogonal B = 2, T = 2 (`wit2Cfg`, `batch_relu_fresh_witness`); non-orthogonal
B ≥ 2 with T ≥ 2 and a freshness-free T ≥ 2 statement are open (todo P0.4).

## 2026-10-30 — Limits at zero ε can fail at a degenerate limit gradient: a Muon and an Adam witness

Refines 2026-10-29 'Muon limits need no pivot condition'. Witness: one step, μ = 0, act = id, η = 0, ε0 = 0, squared
loss with target 0, so f*_0 = 0 and τ*_0 = 0. The executed Muon output is f_0 − λ s_ks sign(f_0) √(VH)
(`muon_eps0_one_step`), odd under v ↦ −v, so it has no limit in probability while every ε0 > 0 gives 0
(`muon_eps0_degenerate_no_limit`); the limit program does not determine the executed limit, ℓ' = |·| and −|·| give
∓λ s_ks with the same rows and moments (`muon_eps0_degenerate_undetermined`). Adam, tanh, same loss, T = 1: at ε = 0
the average of (v_0 − v_1) tanh(h2_0) is η sign(f_0)·L0 with L0 > 0 and has no limit, though every ε > 0 gives 0 and at
each width the average is continuous as ε → 0⁺ (`adam_eps0_degenerate_no_limit`, `adam_eps0_network_law`,
`eps0Avg_tendsto`): ε → 0 and n → ∞ do not commute there. Single witnesses; the boundary is not characterised (ℓ' ≡ 0
converges, τ*_w > 0 is sufficient and not necessary).

## 2026-10-30 — Adam degree-p tests: only h2_t needs structure; δh2_t is dominated

Degree-p limits of the executed Adam network are equivalent to empirical uniform integrability of the (p+1)-th powers
(`adam_net_avg_degree`). Under `Reg` it holds at every degree with no pivot hypothesis for h1_t, act(h1_t), v_t, δh2_t
and h2_0; h2_t (t ≥ 1) needs the transposed pivots, which the class of `adam_transposed_pivots` (injective act,
act' ≠ 0 and not constant, ℓ' ≠ 0 at the limit outputs) meets (`adam_net_avg_all_degrees`, network law). `Reg` bounds act, so relu, SiLU
and GELU are outside regardless; a pivot-free h2_t would add only bounded non-injective act or act' with zeros, and
needs the proposed lemma `adam_fwd_gvar_mom` (todo P0.4). This narrows the parked TailUI item from h2_t and δh2_t to
h2_t.

## 2026-10-30 — The backward reading rests on independence wherever W0^T g is read; the trained theorems bound the evaluation

- **Backward assumptions belong to the parameters upstream.** The linear backward reads W0^T g at its CLT size
  (`LINEAR_BACKWARD_RANDOM`), assumed attained: the operator norm bounds it only from above (fan-out <= fan-in), and TP3's
  thm:GIA is about computing an NTK, not each backward vector, so no graph structure removes the assumption. The old
  `Simple GIA Check` was attached to every linear's own parameter, including graphs that violate it. A first rework that
  exempted uses by structure was unsound: with a zero-init readout the gradient on the input projection is Theta(1) by
  Stein while the engine reads n^-1/2, unstated. Now each backward claim's `regime` (and a grown part's alignment) is
  attributed per input (`claims.core.gradient_of`; an untagged read in a multi-input backward raises) and reported for
  the trained parameters whose gradients pass through it (`provenance.backward_regimes`); the aligned training readings
  (scan, mix, routed members) are alignment assumptions too, stated in both modes. Derived exponents are unchanged.
  `DRAWN_STEP` is stated where a first step reads a non-exact gradient draw.
- **Unmasked softmax shift invariance is an identity**, now proved (`key_position_null`), not assumed.
- **The Newton-Schulz band holds from t = 1/500** (was 7/2500), below the linear crossover a^-K ~ 2.06e-3; the
  coefficient certificates read δ = 1/500 from its claim. Muon's saturated branch needs a Theta(1) fraction of
  directions above it, not all (a square Gaussian gradient has ~1% below at n = 64).
- **The trained-network theorems now bound the model's evaluation** of their graph (`EvaluatesTo`), which the
  differential test compares with the engine; before, they bounded hand-written tables tied only by separate kernel
  equalities. The map's old statement test counted exponent literals as "about the model" (24%); the strict test gives
  20% after the restatement.

## 2026-10-30 — The rectangular Z-dot fixes the coherent gain's constant at fixed ratio, for the innovation only

Task 33 (`Blocks/RectZdot`, `propagation_zdot`). For any block program, the Z-dot term of a rectangular use is the
class-filtered Gaussian projection of its input's Gram-Schmidt residual, with mean square at most
kappa^2 n_in (n_in / n_out) times the built part's: the coherent term's constant is confirmed as a function of the fixed
aspect ratio (exponents coincide with CLT's there), attained by forward and transposed uses. Two refinements: (1) the
theorem is about the innovation; earlier same-class uses carry their own Z-dot, and its independence condition is on the
residual, not on the change; (2) a fixed-ratio limit cannot fix exponents for fans growing at different rates, where the
coherent term binds: that rests on `propagation_split`'s finite-width operator-norm bound, which `rules.propagation_gain`
reads (claim PROPAGATION_SPLIT) and its Lean model carries. `propagation_zdot` is read by no rule.

## 2026-10-30 — Release-model conformance: Llama conforms, DeepSeek's misses are the step-0 reading and open mHC items

Gate 1a.1's `module_conformance` (tolerance 0.4; widths 128-512, depth 2-8, experts 4-16, other stacks at 2 blocks;
3 seeds, one step; coord.py's call, CPU). **Llama: 0 of 204 checks miss.** **DeepSeek V4.1: 270 of 2,703 miss** under the
gate's training reading, 117 under the init reading (an identical run: 268 / 116). Every miss is attributed:
- **Step-0 reading (153, pass under init):** gradients at init sum independent terms (shared K = V head, mHC gates, the
  decoder's reads of the reused KV); the training reading adds them coherently, so a step-0 measurement cannot test it.
- **mHC res path (69; todo "Open, mHC"):** copy backprop keeps the raw Sinkhorn gradient as a bound for ε > 0;
  measured, it is second order in the copy deviations (≈ L^-2, n^-1.5), and along depth its radial part is a sum of
  later write terms, so the init reading's stream-gradient independence fails.
- **Pre gates along depth (2):** the first block's pre path is zero up to the norm's eps (+0.20 in the block average,
  RMSNorm's `SCALE` invariance undeclared); a further ~0.2 is unverified.
- **Scalar gates (11):** one degree of freedom per block, so 3 seeds give slope sd 0.3-0.9; at 12 seeds all but
  `dec.0.moe.hc.alpha_pre` (0.40 off) land on the engine.
- **Width deltas (35):** gate-row gradients sit far below ε, so Adam's first step is g/ε (step-0 reading); the own term
  is the SIGN rule's √(1 + n/P_eff) crossover, while provenance reads W₀·Δx as built (n^0): a bound reported as attained.

MoE primitive case: `Route.delta` reads the k members' changes aligned but along granularity they add as √k (routed
change g^-1/2 measured, g^0 engine); superseded by 2026-10-31.
Measurement fixes on the way: a one-block depth base (Llama's attention-norm delta +1.54), `gradient_scale="init"`
reading the shipped scales instead of re-solving, and top-k selections (keymask, route) held through the measured step
(unheld, DeepSeek's stream deltas were -0.5), so the gate does not test selection flips.

## 2026-10-30 — Post-moment Muons rest on attained step magnitude; AdaMuon's capture is not certified

NorMuon's and AdaMuon's eps on the root second moment of the Newton-Schulz output is a damping of its own, which
Muon's input capture (about the Newton-Schulz step) does not cover, so both state `attained step magnitude`. The
capture rules (proved for Newton-Schulz of the linearly filtered gradient) certify only steps whose rows stay in its row
space (`Transform.keeps_row_space`): NorMuon's rows block (D Q) does; Newton-Schulz of Sign(M) (AdaMuon), an entry or
columns post-moment (Q D) and a graft onto a direction without it state `uncertified input capture`, which does not
entail attainment.

## 2026-10-30 — A tied matrix under DUAL steps in its head's norm, with lr n

The head's norm bounds the lookup's by sqrt(vocab) / d (claim `max_norm_step`), so with vocab fixed the head governs
(`max_norm`). On `deep_transformer(tied=True)` the tied lr is n (eps n^-1/2), every other lr n^0: the head use gets a
derived n^-1 multiplier, which use norms do not carry. Neither use is lazy.
CPU slopes per doubling (d 32-128, vocab 512, 3 seeds):
- Head, -1/2 for its init forward and its change. The engine reads the head coherent at init (its input shares source
  `embed`): the input token's own logit is Θ(1), the other vocab - 1 are CLT, n^-1/2; in a step the batch's tokens'
  columns move Θ(1), the rest n^-1/2. The RMS over vocab scales like sqrt(a k / vocab + b / n) for k aligned classes
  (O(1) a, b): -1/2 while the CLT classes dominate (they do at these sizes, so the whole-vocab slope does not test the
  engine), 0 once n >> vocab / k. Measured apart: own logit -0.03, others -0.51; batch columns' change about 0, the rest
  -0.54; the same under MUON and ADAM. A finite-size crossover, not an engine error.
- Lookup at 128 positions per step, +0.47 under DUAL and MUON alike (+0.04 at 4 positions), inside DUAL's hard bound.
  Hypothesis, not measured: the gradient has rank r ~ min(d, P), P about twice the positions, so a batch column of the
  rescaled head step moves like lr sqrt(r) / d = n^(1/2) while d < P and is flat once d > P; `rank="full"` reads only
  the flat regime.

## 2026-10-30 — Certificate growth: which constants stay Theta(1), derived

`lipschitz_growth.exponents` (upper exponents; bound log-slopes at growing shapes agree within 0.2):
- MLP under the Adam rules: every constant Theta(1) in width. Pre-norm MLP stack at the derived alpha = 1: stream
  constants Theta(1) in depth, block parameters Theta(1/L); at alpha = 1/2 faster than every power (exp(L^(1/2))).
- gpt, heads growing at fixed head size: worst case Theta(width^(3/2)) per attention layer (first-layer sources
  width^3); all Theta(1) under the head-spread premise (stated, measured at one shape, not derived; it must also cover
  the points' difference, and training can concentrate a head).
- Deep transformer at alpha = 1: Theta(1) in depth, but about exp(K), K = L (J - 1) = 69 worst case, 17 under the spread
  premise at the base shape (2.6 for the MLP stack): depth slopes stay pre-asymptotic at L = 32.

## 2026-10-30 — Selection switching dominates the routed change at small logit scale

A renormalised softmax router (MoE block, N = 4..16, k = 2, Adam, 32 positions, 3 seeds) at logit RMS 0.25 conforms on
every score-side quantity, but its routed change measures +0.51 for 0 along width (+0.66 along experts; Muon +1.37),
and the residual stream, final norm and readout downstream follow (+0.4 to +1.2); at RMS 0.5, +0.68 and +0.53.
Positions whose k-th and (k+1)-th scores cross jump by w (v_e' - v_e), a fraction proportional to the step over the
score spacing, so their share of the change's RMS scales like sqrt(lr) against the smooth part's lr (derived; lr not
varied here): `route.FIXED_SELECTION` fails as the step or the logit scale shrinks. This refines the route's theory and
also concerns the sigmoid router (`route.MOE_EXPECTED`, delta routed). The same router: its parameter gradient measures
0.13 above its Gaussian-law slope (the logit gradient conforms; the position sum adds it), Muon's change of its logits
along experts about +0.27 for 0 (`feature_softmax.MUON_RANK`), its weights' change along experts Muon -0.16; none is
derived.

## 2026-10-30 — A raw top-k of softmax router weights carries an order-statistic factor

`feature_softmax` reads each of N weights as ~1/N. Renormalised over the k selected (Mixtral) the 1/N cancels and the
derived coefficients equal the sigmoid router's. Read raw (Qwen3-MoE with transformers' default norm_topk_prob=False, as
the corpus traces it), the selected weights carry e^{sigma E max_N} at logit RMS sigma, below any power of N: at sigma =
1.0, N = 4..16, the routed output measures -0.52 (256 positions, 3 seeds) for the engine's -1, matching fixed-seed draws
of the top-2 weights (-0.49), and the experts' gradients shift alike (W_down -0.97 for -1.5). Open items are in
`docs/todo.md` (frontend reach).
Other conformance deviations (`feature_softmax.SWITCHING` and neighbours; not derived): the router's logit gradient
summed over positions measures 0.13 above its law; the routed change along experts -0.16 (Adam) and -0.28 (Muon) for the
engine's -1, the order-statistic factor (about +0.5, as on the routed output) and selection switching making up the
rest, not separated; Muon's router change grows with N although the orthogonalised step's RMS is flat, the gradient's
rank being N - 1 (+0.29 at 32 positions, +0.26 at 256, so not the positions); the weights' change measures Adam -0.52
for -1, matching -1 + sigma / sqrt(2 ln N) = -0.51, Muon -0.16.

## 2026-10-30 — CompleteP's squared ReLU and Kimi's SiTU-GLU are correlated products: exponents right, constants were wrong

The lineage sweep (task 28) finds ops whose rules read operands as independent although they share a source entry, in
shipped graphs: the CompleteP zoo graph's ReLU² (`mul(u, u)`), Kimi K3's SiTU-GLU (`tanh(a/b) * sigmoid(a)`), DeepSeek
V4's K = V attention and indexer, mHC's copied streams, depth-tied stacks, and tied heads (corpus GPT-2, Gemma, Gemma3:
coherent readouts). A product's or non-cancelling sum's exponent does not depend on the correlation, so exponents stand
(stated); constants did not: `Mul.predict` gave RMS(u)² = 0.5 for ReLU of a unit Gaussian where √E[relu⁴] = √1.5
(×2.45); a depth-tied residual stack at L = 16 measures 10.3 against a predicted 3.0; a tied q/k score over head_dim 4
measures 3.0 against 1.0. A scalar function of one tensor (ReLU², SiTU) now gets its init moment under its Gaussian
law; the other constants reject. Two exponents were wrong too, and now derive or refuse: packed q/k (one matrix's
distinct rows) is a CLT score (n^-½, measured slope -0.42), not coherent; an average over a growing count of entries
from one source (keys = values over a growing length, tied AttnRes reads over depth) keeps Θ(1) where the rule gave
count^-½ (refused).

## 2026-10-30 — Averaged value changes keep the values' common part (typical reading)

Σ_k P_k ΔW a_k = ΔW Σ_k P_k a_k: one position-shared weight change keeps its inputs' key-common part, so attend's and
pool's weights-on-value-change term reads the more coherent of activation_alignment and β (`rules.value_change_gains`).
attn_plain (independent activations, β = ½): W_v init seq^-¼ → 1, W_o seq^½ → seq^¼, attn seq^-½ → seq^-¼. Shipped path
(`experiments/attn_seq_nonlazy`, Adam, d_model 64, seq 16-1024, 5 seeds): slopes W_v 0.000, W_o +0.250, attn -0.218±0.009;
the attention average of W_v's own change falls -0.129±0.014 (CLT null -0.358±0.017). The β term is a typical reading,
not a bound (a position-shared value change, e.g. a value bias, averages without shrinking): `VALUE_CHANGE_COHERENCE`
states it. Lean: `delta_attend_sound` checks the rule with the value term at a value-change gain (the β reading a
hypothesis); the reading itself is stated, not proved. Open: Δattn/attn -0.150±0.013 against a derived 0, because
`attention_block` declares P_eff fixed along seq while token data with β = ½ make it grow (measured: W_v seq^0.42, W_o
seq^0.21); `Derivation.stated` lists each sign-like update's declared P_eff.

## 2026-10-30 — The SGD W_v update needs no softmax joint law for its mean square

W_v's first-step gradient is k u x̄ᵀ per probability row (x̄ = Σ_j p_j x_j), rank one like a dense layer's, and
K ms(x̄) >= ms(x) for any probabilities when inputs at different keys have nonnegative normalised inner products. That
settles the SGD mean square (`mu[W_v]`, `mu[W_o]` certify, lower ends ~1e-27 at K = 2^16). Adam's E|x̄| needs the stated
`attention_conditional_law`; ms(x̄)'s lower bound the stated `attended_input_correlation`.

## 2026-10-30 — The W_q backward bound is only as good as the softmax floor

E|δ^q|² at init is bounded below over the executed chain, but only through the floor p_j >= e^{-2B}/K,
B = |f| d |γq γk|: ~1e14 below the true value at d = 64. `mu[W_q]` needs score-tail control (softmax mass uniform in d
and K) and an exp atom.

## 2026-10-30 — The seeded escape extends to block Jacobians; a positive curvature block lets decay hold the saddle

On the copies' zero-sum mode the right factor's output does not move at first order, so the Gauss-Newton term and the
right's diagonal block vanish exactly (measured |H_RR| = 0 on every run). The mode map is I - M, M = [[Y, Xᵀ], [X, 0]]:
X the cross block (φ' on the path), Y the left's curvature block (residual-weighted φ''; ReLU gives exactly 0 on a finite
batch off its kinks). x = -λ_min(M) is Θ(‖X‖) wherever ‖Y‖ = O(‖X‖), ties included, for either sign of Y; beyond that it
lies in [‖X‖²/‖Y‖, ‖Y‖], and Y's sign picks the end. So `seeded.blocks` reports both exponents and lambda is undetermined
only where the curvature outgrows the cross block. Under GD alone the mode is always unstable (det M < 0). `pair_path`
now admits activations, norms, frozen biases and skips; trainable ops, stream ops and ops reached through two inputs are
rejected. 42 zoo pairs pass (1 before), every one at (cross, curvature) = (Θ(1), Θ(1)) under SGD. `symmetric_pairs` is
still empty on the zoo (equal-row neurons are outside the IR). Shipped path (`experiments/seeded_escape_curved.py`, one
neuron's copies, φ between the factors, x read off the shipped Hessian, 10 seeds unless stated, n = 64/256/1024):
- Fixed-order fp32 never splits the copies.
- Injected modes grow at exactly the predicted rate (5 digits).
- bf16 stochastic-rounding escapes are width-free as predicted but run systematically about one step late. Measured
  minus predicted steps at 40 seeds (38 escaped at tanh n = 1024; ± SE, per-seed sd 3.4-4.5): tanh +0.7 ± 0.7, +1.6 ±
  0.6, +1.0 ± 0.6; ReLU +1.2 ± 0.7, +1.4 ± 0.6, +0.4 ± 0.6. Pooled, each is +1.0 ± 0.35, about 3σ. ReLU has no
  curvature block, so the curvature rule is not the cause. The 10-seed ReLU miss at n = 64 (+3.4 ± 1.1) shrinks to
  +1.2 ± 0.7 at 40 seeds. GELU at 10 seeds: 12.2/13.7/13.6 against 12.9/13.9/13.6. The offset is unexplained (open in
  `todo.md`).
- The shuffled-order shift from n = 64 follows the √n reduction seed within noise.
- With decoupled decay (plain GD, lr·wd = 0.12), the decayed fixed point's Y is positive definite. Measured growth equals
  the block prediction, -0.014/-0.058/-0.053, while the cross block alone gives +0.048/+0.012/+0.025, and stochastic
  rounding never escapes in 300 steps.
- The saddle search fails for some GELU seeds (6, 9 and 5 of 10 found).

## 2026-10-30 — Quantisation bias leaves a residual deviation, not an instability

A stored round-to-nearest GD step on a quadratic at margin m = ηS/2 stalls (2mk < ½, deviation k in spacings) or
keeps a period-2 oscillation (m·f ≥ 1 ⇔ k ≤ 1/(4(1-m))) within `compounding.residual_deviation` = 1/(4 min(m, 1-m))
spacings, and contracts above it, because the quantisation factor f falls to 1 as the deviation grows. The ×2
overshoot therefore gives a loss floor growing as (1-m)^-2, never a blow-up (torch bf16 and fp32 SGD, exact). Exact
ties (power-of-two sign steps) are unbiased on the first step, then settle to round-half-even: a stall at r = ½
(torch bf16 at lr 2^-12: 0.988 then 0.789, as predicted).

## 2026-10-30 — Round-to-nearest biases structured steps by round(r)/r; noise dithers the accumulation stall

A stored add of a structured increment δ moves by δ rounded to the spacing of its binade: the effective-lr factor is
round(r)/r ∈ [0, 2), r = lr·|s|/spacing(w) (`compounding.update_bias`; noise of sd ≳ spacing/2 dithers it away,
`rounded_mean`). Under Adam the hidden ratio is n^-1/2·(B/D)^1/2, so bf16-stored hidden weights stall as width or
duration grows. Measured (engine MLP, bf16 weights, 3 seeds): one-step factor matches `update_bias` within 5 SE; over
20 steps fc2 moves 12% less than the fp32-master null at 0.63u and up to 1.4% more at 0.9-1.8u; no loss penalty in 200
steps. bf16 `.grad` accumulation: identical micro-batches stall exactly at `constant_level` (after 1/u-2/u); noisy
ones are dithered, so the stall sits near M ~ 1/(uρ) (ρ the micro-batch |μ|/σ): -0.15% at K = 256, -6.8% at 1024 for
ρ ≈ 0.33 (mean-field `accumulation_path` -5.8%). `experiments/compounding_bias.py`.

## 2026-10-29 — Attention's first-step statistics hold for single-part fixed masks

The score-row law (`softmax.ScoreRows`) and the value transport (`attend`) read each query row's visible keys (entry
2026-10-23); they now take the visible-key matrix (queries x keys, top-left aligned) of any single-part fixed mask
(`keymask.Visibility`), each operand on its own position extent; a key no query sees gets exactly zero. Executed (width
8, batch 4, Adam, i.i.d. and skewed targets, three disjoint 1800-seed blocks each passing alone;
`tests/test_attention_mask_signals.py`), rectangular causal (4 x 6, 6 x 4), unequal-length unmasked (4 x 6) and sliding
windows (3 over T = 8, 4 x 6, 6 x 4) meet the square cases' budgets for covariances, loss kernels, RMS and step
coherence, with the square cases' gaps (W_q's RMS 0.80-0.85 of the executed; its skewed between-sequence part). Ignoring
the mask's structure fails every covariance and loss-kernel comparison, but not all RMS (2 of 18 cells) and coherence
ones (11 of 30, all of window3_T8's): those checks cannot tell the mask apart. With top-left alignment the masked keys >
queries cases are square plus never-visible keys; bottom-right alignment (KV cache) is not expressible. Square causal T =
16 degrades as recorded and is pinned: W_q / W_v RMS 0.764 / 0.777, W_v's skewed between-sequence kernel 22% off.

## 2026-10-29 — The release protocol's seed power: 3 seeds fail gate 2.1 by noise once r ≳ 0.75

Derived in `experiments/release/PROTOCOL.md` ("Noise floor and power"), checked by `experiments/optimum_power.py` (a Monte
Carlo of the protocol's own estimator, `analyze.parabola_optimum` / `drift_slope` / `claim_verdict`). With r = σ/(κh²):
the 3-point vertex SE is r·h·√((1 + 12d²/h²)/(2s)) for r ≲ 0.1 and breaks by r = 0.25; the shipped estimator gives SE ≈
0.3r octaves at 3 seeds, and extra seeds barely help once r ≳ 0.5 (its best ± 1 window mixes in points only seed 1 ran).
Gate 2.1 false-fails 14-19% per architecture at r = 0.75, 33-36% at r = 1. The range claim rule calls a true 2σ gap a
match 55% of the time at 3 seeds and grows more lenient with more seeds. Loss noise is first order in function
divergence (σ_L ∝ D_f); σ² = σ²_init (engine ∝ 1/n) + σ²_data (not width-tamed, predicted) + σ²_prec (≈ 0.6 σ²_init once
the toy's bf16 divergence saturates at 0.79× the seed null). No arm, gate or seed count was changed.

## 2026-10-29 — Width tames bf16 rounding divergence at the seed-null scale; reordered fp32 escapes by rare events

Preregistered (`experiments/width_butterfly_preregistration.md`; saturation addendum
`width_butterfly_saturation_preregistration.md`, each committed before its run); model-zoo MLP, Adam, 3 seeds; verdicts
via `python -m experiments.width_butterfly --report`. 300 steps, n = 64-2048: same-seed fp32 vs bf16 function divergence
falls like n^-0.47 under the engine's rules (H1) and n^-0.43 under SP with lr ∝ 1/n; SP at a fixed lr grows (+0.77);
every hypothesis confirmed except H2 (refuted) and H9 (not evaluable: nothing saturated). Mechanism: an incoherent
perturbation of relative size ρ (weight divergence over the update, width-independent) moves the output by ρ·n^-1/2 (CLT
vs LLN). 10k steps, n = 64-512: pairs saturate at 0.79× the seed null at every width (t* ≈ 3000, width-free) and keep the
null's slope; fc2 weight divergence is width-flat. So width tames the function to the fluctuation scale, which itself
falls more slowly than n^-1/2 here. Addendum verdicts, all confirmed (band; mean [min, max]): S1 bf16/null D_f ≥ 0.5:
0.77 [0.75, 0.78]; S2 its slope [-0.75, -0.15]: -0.38 [-0.40, -0.36] (n^-0.38 each); S3 fc2 D_W/null ≥ 0.5: 0.57, its
slope [-0.25, 0.25]: +0.03; S4 ratio slope [-0.25, 0.25]: -0.00; S5 sp_inv ratio slope [-0.75, -0.15]: -0.38 [-0.51,
-0.21]; S6 sign of t*(n) (σ = 0.30): weak (t* ties at 3000 at almost every width). Refuted (H2): fp32 with reordered batch rows stays at u level
until a discrete event (one ReLU gate flip) fires, whose rate grows with width. Adam's first step turns a relative-u
gradient error into ρ0 ≈ 2√u (sign flips). Premise corrections: the bound needs a deterministic limit, incoherent
rounding, fixed T and compute (not storage) precision, not μP as such; SP with lr ∝ 1/n is deterministic only conditional
on its O(1) Gaussian f0. The r^-1/2 rate after init is assumed, not computed by the engine (todo 5).

## 2026-10-29 — Low-precision Adam v is biased high, not low, in bf16 minibatch training

With 1-β₂ ≤ u/2 (bf16 at β₂ ≥ 0.998) a stored v never decreases and rises only when g²/v exceeds (u/(2(1-β₂)),
u/(1-β₂)] (two-step kernels; one more for a single rounding). On noisy gradients v ratchets high: ×4 after 30k steps,
within 1% of the mean-field `compounding.ratchet_path` (3 seeds); after a 100× gradient drop the step falls to ×0.09
within 6k steps (effective lr collapse, no blow-up). v is biased low only for steady gradients (it stops at [0.26,
0.51)·g²: steps ×1.4, ×1.95 fused) and under fp16 flush (v = 0 for |g| ≤ 5.5e-3; eps ≤ 3e-8 also flushes and the step is
non-finite at step 1, predicted per group from the derived exponents). Under the engine's clock 1-β₂ ∝ B/D every long
bf16 run reaches the freeze. Torch CPU facts: `add_` casts alpha to the state dtype; foreach casts β to it (bf16(0.999)
= 1). The task's "biased low, larger steps" premise holds only for those two narrow cases.
`experiments/compounding_bias.py`.

## 2026-10-29 — Rounding-seeded escape matches ln(c/s)/λ within about one step on the shipped path

`GraphModel` + `EngineOptimizer` (SGD, heavy ball) from a symmetric rank-1 saddle whose copies `seeded.symmetric_pairs`
finds (`experiments/seeded_escape_shipped.py`, n = 64-1024). Fixed-order fp32 and native CPU bf16 never escape (copies
bitwise identical). Injected seeds escape at ceil(predicted step) in 60/60 runs. Stochastic rounding: escape steps are
width-free and match the prediction from the shipped lrs at every p = 8-17 (offsets within 0.5 steps, 24-40 seeds; an
earlier "p = 8 is 1.3 steps late" was seed noise). The first engine coupling (x ∝ n^-1/4) was refuted here and
corrected: x = √(η_L η_R)·‖C‖ with C the cross block at training scale gives Θ(1). Heavy ball and decoupled decay make
λ = Θ(x / max(√x, 1-β₁, lr·wd)) with escape only if x > (1-β₁)·lr·wd; under the engine's SDE schedule λ ∝ D^-1/4
along duration (executed pair: slope -0.25 ± 0.03), not x ∝ D^-1/2. Shuffled reductions seed through the reductions
between the factors, read from structure (a frozen matrix sums fan_in terms, not √fan_in): the shift from n = 64 to
512 is 2.42 ± 0.86 steps against 1.78 predicted (24 seeds; the earlier 1.4× gap was seed noise). The rule is narrow:
`symmetric_pairs` is empty on the whole model zoo (it needs consecutive bilinear factors and a computed copy axis
indexing both; equal-row neurons are outside the IR), and zero-init pairs are the exact deadlock, never seeded.
The coupling propagates the left factor's change only along the pair's frozen linear path (`solve.path_change`),
which also decides a frozen matrix inside a residual block (1 complete, L^-1/2 at branch scale L^-1/2, by hand).

## 2026-10-29 — Exact zeros survive floats; cancellation zeros and copies do not

Zeros that are a product with an exact zero (the zero-init deadlock, index-dead entries) stay exactly 0 in IEEE
arithmetic under every rounding mode, order and stochastic rounding while values are finite (every executed optimizer
kind, fp32 / bf16 / SR, weight decay on). Cancellation zeros do not: gpt's key bias gets a gradient of 1-6u relative to
a live bias (fp32 and fp64), and Adam with eps below it, or Lion, steps it fully. CPU matmul keeps identical rows
bitwise identical (216 shapes, fp32 / bf16) on MKL AVX512 kernels, but a weight gradient over identical neurons breaks
at tile remainders (6/216 shapes, ≤ 0.5u of the terms' sum, deterministic): determinism does not imply permutation
equivariance. The break is kernel-dependent: under MKL AVX2 / SSE4_2 fp32 forward products with identical rows or columns
break too (14-50/216 shapes, ≤ 4.1u of the terms' sum) while bf16 stays identical, so the test asserts only the
summation bound where a break occurs. Shuffled order breaks 92% of copied entries, stochastic rounding to bf16 32-43%.
Now stated: `EXACT_CANCELLATION`, `EXACT_COPIES`.
`experiments/exact_arithmetic.py`.

## 2026-10-29 — Open rule findings settled: four narrowed conditions, one double count, one table misreading

Task 21 (todo P2.13-15); every check runs the shipped path (`derive` / `GraphModel` / `EngineOptimizer`), float64,
3 seeds or more (`tests/test_rule_findings.py`, sections 1-7).
- **Softmax under sharp attention: narrowed, lrs confirmed.** E|Jv|^2 = s^2 (S2 - 2 S3 + S2^2), so per-entry readings
  under-estimate by keys / K_eff; the W_q / W_k lrs hold for Adam and SGD (a row's gradient mass does not grow with
  sharpness). Output-ratio slopes over T 32-1024 (12 seeds): 0.01-0.03 +- 0.02-0.04 against 0.46 for the
  K_eff-sensitive alternative; saturated rows are lazy (slope about -2).
- **Contract backward, dependent values: narrowed.** Keys and values read from one input of width D:
  dq_t = f W_k^T Cov_p(x) W_v g_t exactly, ms = init reading x (1 + T_eff / D) (0.78-1.06 of that over T/D 2-32; null
  spread 0.057). No emitted rule changes; under `gradient_scale=INIT`, W_q's SGD lr is overstated (Adam / Muon eps
  understated) by (T / D)^1/2 (stated).
- **Norm backward radial share: narrowed.** The bound is exact in exponent unless a consumer reads the norm output's
  magnitude at a higher order than its direction: a loss on the norm output makes `derive` over-estimate the input
  gradient by n^1/2 (measured -0.50 vs 0; null slope -1.00 equals the engine's). Trained zoo transformers (widths
  64-256, 3 seeds): radial share <= 0.3 and flat, except the pre-norm stream's final norm before the trained readout,
  rising with width (0.32, 0.45, 0.54; 0.6-0.76 after 200 steps up to width 512; tangential slope -0.27 +- 0.05: the
  -1 rate excluded, 0 vs a small exponent open); in the nGPT stream <= 0.07 and flat. Refines 2026-10-01's "<= 0.2".
- **Gain / lerp grown terms: confirmed.** Each binds when its input changes by more than its init scale: muP logits
  under a logit scale (one Adam step, d_model 32-256: slope +0.004 with the term, +0.50 re-derived without it) and a lerp
  of two readouts (0.055 vs 0.546). Over the 18-graph x 5-optimizer grid, dropping them changes only
  `deep_normalized_logit`'s logit-scale lr (n^1/2) and decay (n^-1/2) and makes `pretrained_ngpt` infeasible.
- **Positions sum: the engine's parameter step averages a parameter's uses** (`rules.param_activation`; the loss sums
  positions, the batch is a mean). SGD's lr holds for that step: coherent gradients P^0 (+0.05), incoherent P^-1/2,
  noise sigma / sqrt(P_noise) (-0.58); `sde`'s B^-1/2 is that noise with P_noise / B fixed. A position-summed step is P
  times larger (attention's SGD +1/2 along T was that). `validate`, `step_constants` and the TP calculator now step on
  the mean loss (recurrence's fixed-memory param offset +1/2 -> -1/2, measured -0.52). Across a growing pool the mean
  loss's step is r times the use mean before it (count lineage, measured +0.8 to +1.3 vs +1).
- **Positions vs batch: a double count.** Positions grown with tokens per step multiply the sign step's sqrt(P_eff) by
  `sde`'s sqrt(B): Adam lr ~ B where sqrt(B) holds (measured -1.4 to -1.6 bits vs -2 at T 16 vs 256). Stated
  (`PER_TOKEN_POSITIONS`); a positions axis named batch or tokens is refused.
- **Concat part sizes: narrowed, builder fixed.** Unequal parts (n + n/4, n + 8) conform in forward, delta and per-part
  gradients (within 0.1); a diluted part reads -0.5, not the max-of-scales 0. The builder refuses a joined dim off the
  parts' leading order. The training term x_i - x_cat is what SGD and Muon give (slope 0.44-0.50, engine 1/2); Adam's
  column-invariant update leaves the slices alike (0.00): an over-estimate, stated as `INPUT_PROPORTIONAL_UPDATE`.
- **Batch / token eps vs Complete(d)P.** sqrt(v) on the shipped path moves -0.39 to -0.47 octaves per batch doubling
  and +0.01 to +0.07 per token doubling (engine B^-1/2 D^0; theirs implies +0.5). Their sqrt(m_D / m_B) [tab:47] is
  their lr factor inverted: it holds Malladi's eps * lr fixed while sigma * lr moves along D, so eps / sigma grows as
  sqrt(D), against their own eps-matches-gradient principle [app:169,179,185]: a paper error. The sqrt(v) check
  (pure-noise targets) shows what eps must track, not the loss-optimal eps.
- **Found in passing (open, todo P2.15a).** MoE granularity conformance passes on 3 seeds only through one top-k flip:
  the 6-seed median routed change is about -0.45 against the engine's 0.

## 2026-10-29 — Optimizer calculus additions: what the derivations say about the papers' rules

- **Adafactor.** On a rank-one gradient the factored second moment is exact (the step is Adam's sign outer product);
  on a sum of uses it is a rank-keeping two-sided diagonal rescaling whose coherent part dilutes like a sign step's.
  eps1 sits on g^2 before the row and column sums, so it tracks g^2 (twice Adam's exponent). The factored moment,
  update clipping and relative step are executed, replacing 2026-10-25's entrywise reading; the t^-0.8 β₂ clock
  stays open.
- **Adam-mini.** A lookup's rows are sparse: a row block makes the step grow like sqrt(vocab), so the per-token
  (column) partition is forced by structure. Per-head Q/K blocks need the score's contraction axes (open).
- **Weight-relative steps.** A trust ratio's lr exponent is mu - sigma, independent of the multiplier; from a zero
  init the step is not executable (its floor is relative to the init; an absolute floor would be needed). Decoupled
  decay has no restoring equilibrium under it (the init reading is used).
- **AdaMuon.** Sign before orthogonalisation removes Muon's rank cap only up to a width: Sign of a sum of two
  rank-one terms has normalised modes 2/(pi k) at any width, and Newton-Schulz lifts those above its crossover
  (s* = 1.5e-3), about 424 of them. So NS(Sign(M)) is flat (the engine's full-rank rule, hidden lr n^-1/2) for
  n below ~1e3 and rank-capped beyond (lifted fraction 0.45 at n = 256, 0.10 at 4096): no single width exponent
  covers practical widths. A relu input shared across steps also acts coherently on it (+0.43 on a relu MLP's hidden
  weight at step 4, `SIGN_SHARED_INPUT`).
- **AdEMAMix.** The entry is O(1) only by homogeneity: a bound uniform in the gradients needs beta3^2 < beta2, which
  the paper's (0.999, 0.9999) violates (a spike then silence gives |u| > 1e3 at eps = 0). Its slow EMA runs on the
  first-moment clock; the paper's fixed beta3 under growing T disagrees, and its own fewer-iterations study favours
  1 - beta3 growing with B/D.
- **MARS.** The approximate correction is a two-tap prefilter; its invariant is gamma beta1 / (1 - beta1), so a
  fixed gamma transfers only with fixed beta1. Under slow memory (1 - beta1 ~ B/D) neither transfer keeps both: gamma
  fixed makes the gain grow like D/B and the corrected gradient's noise power (v's) like (D/B)^2; the gain fixed makes
  gamma ~ B/D and the correction vanishes from m. The exact form (a second backward pass) and the global clip are not
  per-tensor optimizer steps.

## 2026-10-29 — Gain-only lr transfer across width (CPU, short horizon)

`lr_transfer.py --scale-op norm` (norm-gain lr multiplier swept, other groups at engine base 2^-7, the 200-step optimum
at width 64): 2-layer GPT, TinyStories bytes, 200 steps (410k tokens), 3 seeds. Widths 128/256/512: optimum log2
multiplier 4.39/4.94/4.95: +0.55 octave from 128 to 256, +0.01 from 256 to 512 (fitted slope +0.21 ± 0.08 per doubling;
shoulder at +0.1 nat: +0.07 ± 0.09). A 1/width gain lr (the same runs reindexed, so the calibration is algebraic) gives
+1.2 [1.0, 1.3]: the constant gain lr's optimum settles from width 256 on. Width 64 differs (no gain from raising the
gain lr; 256/512 gain 0.16-0.19 nats), unexplained. The gain's constant sits ~2^5 above the shared base: a task
constant, not an exponent. Open: longer horizon, width 64, base lr re-tuned per width. CPU runs are non-deterministic at
~0.005 nats.

## 2026-10-29 — Per-step Adam feature movement is not guaranteed for clamped activations

Refines "Adam feature learning" (todo 11.6). For relu6 the per-step iff that holds for linear-tail and bounded smooth
activations fails: at η = 1000, ε = 1, β₁ = 0 and any β₂, θ = (3/1000, −3/1000, 1, ...) has θ₂ ≠ 0 yet no row of the
width limit moves at step 3 (`relu6_adam_moving_event_counterexample`, Lean): saturation is absorbing and these θ push
every in-window row out within two steps (hardsigmoid alike, numerically, with θ × 6; β₁ > 0 counterexamples found
numerically). The cumulative iff still holds for every hyperparameter (`adam_cumulative_moving_event_iff_flat`). Under
the window (total drift η‖c‖₁Σ adamC < half the linear piece; shrinks with t) the per-step event holds iff θ_t ≠ 0 at
β₁ = 0 (`adam_moving_event_iff_of_window`); for β₁ > 0 only the sufficient condition tailP_t = Σ_j β₁^(t−j) θ_j ≠ 0
(`adam_moving_event_of_window`), which can vanish while θ_t ≠ 0. ReLU
fails the same way at β₂ = 0 < β₁ (η ≥ 4ε; `..._beta2_zero`), so `adam_moving_event_iff`'s β₂ = 0 ⇒ β₁ = 0 restriction
is necessary; ReLU's cumulative iff holds for every β₂. The shipped hardsigmoid backward multiplies by float32(1/6), not
1/6.

## 2026-10-29 — Muon limits need no pivot condition when ε0 > 0; with a vanishing gradient Gram, ε0 concentrates the output only slowly

The frozen route carries over to Muon: its Newton–Schulz core is continuous in the moments where the normaliser is
(`Muon/Cont.lean`), so the batch and B = 1 Muon programs are mean-square stable at their limit moments and their outputs
and trained averages converge for any inputs (rank, B > d, repeats, non-injective act such as silu) under act, act', ℓ'
Lipschitz, act' bounded and ε0 > 0 or τ*_w > 0 (at ε0 = 0, τ*_w > 0 is proved only under `muon_batch_pivots` /
`muon_mlp_t_steps_pivots`) (`muon_batch_limit`, `muon_mlp_t_steps_limit`, `muon_mlp_trained_averages`). The alternative cannot be dropped in general: with squared loss and target 0, τ*_0 = 0 and
at ε0 = 0 the shipped run's f_1 keeps a random sign across seeds (|f_1| > 0.1, rms 0.28 → 0.31 from n = 128 to 1024 at
the proved witness μ = 0, act = id, η = 0). ε0 > 0 is a limit statement only: Newton–Schulz amplifies small singular
values up to a^ks ≈ 485× before ε0/√n dominates, so f_1 ≈ ±0.16 at ε0 = 0.05 and ±0.2 at ε0 = 1 still at n = 4096; only
ε0 = 1000 concentrates at these widths (rms f_1 0.063 → 0.029 from n = 128 to 1024; ε0 = 30 and 100 are partly
saturated, 300 sits at a cancellation; `test_tau_condition_is_needed_at_eps0_zero`). Heuristic reading: concentration
needs ε0/√n above the scale of the gradient's fluctuation, so at a degenerate limit gradient the shipped ε0 does not
make finite-width Muon deterministic.

## 2026-10-29 — Adam limits need no rank stability: compare with the frozen ideal program

Replaces the pivot-conditioned framing of Adam's limits (never on master): no pivot, `StructRel` or input
condition is needed for Adam's limits. With ε > 0 Adam's update is Lipschitz in the gradient history, so the executed
program can be compared with the frozen ideal program, whose inputs read the limit moments m* instead of its own
(`GenX.phiFrozen`). It is moment-free, hence rank stable, obeys the master theorem with no pivot hypothesis and has the
same limit rows; every executed column, event and moment stays close to it. So the MLP, batch (cancelling classes
included), NormAdam (ε_norm = 0 included) and attention (every S, d, T, loss with Lipschitz ℓ', dependent tokens) Adam limits
hold under regularity alone (`adam_mlp_t_steps_limit`, `adam_batch_limit`, `norm_mlp_adam_eps0_limit`,
`attention_adam_limit`; ε_norm = 0 additionally assumes |act| ≥ m > 0 on a half-line). The zero pivots of the moment-reading ideal program (cancelling classes, step-1 attention at
S ≥ 2) stand, as structure of the limit rather than gaps. Measurements that stand (shipped run, one head): the step-0 W_V gradient is exactly
rank one, and the finite-width step-1 pivots that vanish in the limit are small but nonzero (1e-9 to 1e-6 of the first,
n = 128-2048; S = 3, T = 2: predicted-zero uses ≤ 2.5e-6 of the first and shrinking with n, others ≥ 9.5e-5; visible
only at small ε). For batches, proportional inputs do not zero a pivot (`adam_batch_tanh_dependent`); only zero inputs,
x_a = ±x_b with an odd activation, and cancelling signed labels do (`adam_batch_cancel_pivot_zero`). Scope: degree-1 tests and moments; ε → 0 excluded; Adam with
ReLU still needs `NonDegenerateG` and no-atom (the piecewise master theorem takes them).

## 2026-10-29 — Init transport is proved at fixed width with numerical constants; width-uniform up to n^o(1) only asymptotically

Refines 2026-10-23 "Normalised-stream transport remains conditional" at init. Shipped α = ½ MLP stack, one sample:
E sup_{l<m} ‖T_{m←l}‖² is bounded uniformly in L at each fixed n ≥ 4, n ≥ 5 window-truncated (proof: moving frame, Doob
over intervals, per-block moments made O(c'⁴) by the W_b flip and left-Haar averaging); its constants are numerical
upper bounds (float64 Riemann sums over scipy χ² cell masses, no interval arithmetic). Width-uniformity up to n^o(1) for
n ≥ n_0(ε_b), at stream ε = 0 and small ε > 0, is an asymptotic argument (H₂ ≤ 9 + O(1/n) and κ bounded uniformly in
n ≥ n_0(ε_b), neither computed; product bounds of Huang, Niles-Weed, Tropp and Ward) and numerically useless (w = n − 1
at every width evaluated). Values (ε_b = 1e-12): untruncated n = 16 is vacuous (one-active-unit window); the n = 32 sup
over all L is 2.2e4; at L = 256 the per-block bounds are within 1.2–1.3× of measured moments (n ≥ 32), (P_op) 1.7–3.7×
loose. Stream ε > 0: P(G^c) ≤ C_1 ε² and ε_0 ≈ 1.6–2.1e-6 over L ≥ 16, so the shipped 1e-12 meets the hypotheses for
every L ≥ 16 at n ≥ 32 and at n = 16 truncated. Lean (`TensorEngine.StreamTransport`): Doob over intervals (every real
p > 1); the moving frame on an abstract equivariant block model, its hypotheses only tested for the shipped block
(jointly satisfiable, with 0 < λ < 1 proved, by a Householder block with scalar frame maps, not the shipped block; the
frame maps are not a.s. constant, `householder_block_transport` via `not_ae_const_tangentScale`). Measured: the init sup
is flat in L = 16–256; over n ≥ 128 a 20% drift in n is not excluded.
Open: an expectation bound on G^c; ε of order one. `normalized_stream.md`, "Init transport".

## 2026-10-29 — Trained transport is open: decoupling fails, and ReLU flip sets leave a square-root coupling

Refines 2026-10-23 "Normalised-stream transport remains conditional". `NORMALIZED_STREAM_TRANSPORT` is one stated clause
along the interpolation (init included) with a block-average branch RMS; factors subpolynomial in width change no
exponent. Init transport justifies only the λ → 0 slope; the Θ(1)-lr rule needs the trained clause plus a second-order
or non-cancellation ingredient. Obstructions (measured, shipped Adam path): one flipped ReLU unit changes D F_j by about
1, so Σ‖E_j‖ grows like √L (L^0.45, n = 32) and the coherent perturbation route fails at fixed λ. Flipping W_b at the
middle block moves the init suffix, cotangent and earlier updates by more than O(c) (L-slopes −.15 to −.40 against a
GELU control's −.47 to −.63, 3.2–4.8 SE): decoupling fails, and norm-based second-order bounds do not close it
(analysis). A rotation coupling makes every later init quantity exactly conjugate (proof), but the rest of the coupled
change falls like L^−.34 ± .04 with ReLU against L^−.61 with GELU under either Adam: the ReLU flip sets bind, norm
bounds lose about L^(1/4) (heuristic), and a signed bound (or robust transport over Adam's step box) is needed. No
counterexample: products over the L ≤ 256 grid and the first insertion total B_1 (to L = 4096) are flat in L;
B_2/B_1 < 1 below lr ≈ .31 / .23 / .18 at steps 2 / 3 / 4 (n = 64, L = 16). `normalized_stream.md`, "Trained transport".

## 2026-10-29 — Alpha-half drift is a finite-depth correction; its lr non-linearity is a |lr| kink and a chord (heuristic)

Supersedes 2026-10-22 "Alpha-half drift is not a width effect; the bootstrap is inconclusive". At base lr 0.05, 128
seeds, the preregistered verdict is a finite-depth correction at n = 128 and 256 (bootstrap 1.000, 0.998); n = 64 is
inconclusive. Wrong verdicts are 0-5% conditional on the two registered laws; a 1/L truth is called finite in 23% of
trials. First order (heuristic width-first Z-dot; sign and ReLU masks are not pseudo-Lipschitz; batch 1, single token):
`m(L)/λ = 2.4111 + 3.1767 L^-1/2 + 2.90 L^-1` (limit .121), within 2.5 SE of the shipped path at small lr; the TP
calculator matches the measurements at L = 16–1024 (|z| ≤ 0.6). m = |λ|·slope·(1 + k|λ| + jλ² + …): the kink k comes
from ReLU mask flips (−0.62 at L = 16 to −0.35 at L = 1024; k = 0 rejected, a depth-constant k only weakly disfavoured,
p = .045); in j the chord of the final normalisation dominates and j_flip, j_x nearly cancel. With j, the measured
r0 = m(.05)/(100 m(.0005)) agrees within 1.6 SE at every depth: this confirms k and the chord, not the j_flip / j_x
split. Finite width: q − 1 at λ = 0.0005 fits a + b/n with a = +0.2 ± 0.24% pooled. Open: an r0 offset of
−.0017 ± .0006 at n = 128 against the exact-in-λ evaluator; an O(1/n) gradient term (+0.24 ± 0.035 n-units) of unknown
cause; b and j_x (no closed form) are not derived. `normalized_stream.md`, "α = ½ drift".

## 2026-10-29 — Normalised-stream attention: the score read is a forced corner; transport is flat in depth

Refines 2026-10-22 "Half-depth normalised attention trades linearised scores for laziness". Scores see the Q/K gains
only through their product, and Adam's scaling identity leaves the split free (logits after 3 steps match the derived
split to 1.8e-15), so the L^-1/2 product is not a gauge (proof). RMSNorm and Adam's bounded step keep every score below
`m d_h L^-1/2 (1 + C η₀ t)²`, so scores reach Θ(1) only after t ~ L^1/4 steps (proof). Own Δscores and Δprobs are
≲ L^-1/2 (sketch): nondegenerate scores force lazy ones and vice versa; the corner is a priority convention
(`desiderata=("nondegenerate",)` alone attains unit gains). Measured (d_model 64, 3 seeds, L = 4-256): own Δscores halve
per 4× depth at both corners (.62 → .081 derived, .68 → .098 unit gains); drift Δprobs falls at the derived corner and
is flat (.11-.12) at unit gains. Transport (2L blocks, d_model 32 / 64, both corners, init and 1–2 Adam steps, 3 seeds,
T = 4): suffix-max log-log slopes for L = 16 to 256 lie in [−.025, +.064], so growth beyond about L^.1 is ruled out; the
fixed-step control fires at n = 64 (5.9 SE) but only weakly at n = 32 (2.3 SE). Observation, not proof; the n = 32 rise
from L = 64 to 256 (+1.6 SE) is unresolved. `normalized_stream.md`, "Attention blocks", "The score read".

## 2026-10-29 — Muon's FLAT premise fails wherever the counted rank grows at fixed B P

At finite widths r = 8, 32 the participation ratio (sum s^2)^2 / sum s^4 of the matrix Newton–Schulz receives stays at
~2-8 (below the rank cap t B P), with slope 0.0-0.2 in r, for every matrix whose counted rank min(R, fan_in, fan_out)
grows: MLP W_h1 (rank "full"), the MoE's expert and shared matrices, the grouped stack's W_q / W_block / W_o, the
grouped heads' W_o. Flat Gaussian nulls at the same shapes read 1.0 +- 0.1; fixed counted ranks pass. This is the
finite-width face of the W_h1 update-row disagreement (engine n^-1/2, limit n^-1): at fixed B P, `rank="full"`
over-counts and `rank="auto"` (R = uses) is the matching declaration.

## 2026-10-28 — Gain lr rests on attained step magnitude, not cotangent alignment

Refines 2026-10-15 "Cross-entropy gain-lr correction leaves trained weights open". No coefficient reads cotangent
alignment: the gain lr needs the Adam step to attain its size on the input's energy (A1). The engine read every damped
step bound as attained without saying so (`ADAM_STEP_BOUND` is an upper bound; `solve` attains an update with its
gradient); it now states `attained step magnitude` for every damped update whose own assumptions do not entail it
(Muon's input capture is about the executed, damped update, so it does). Proved: at init, for any readout scale
($R_{ij}=\Theta(n^{-1/2})$ included) and any logit-function cotangent, $\sum|g_j|\ge(\sqrt{2/\pi}\kappa-o(1))
\|q\|\|h\|$ and step-1 (A1), with $O_p(n^{-1/2})$ errors (paper proofs; the finite-dimensional steps in Lean)
(supersedes the $n^{-1/3}$ sign-flip route). Refutes the earlier note's premise (a): $\langle e,h\rangle$ equals the
trained cross-entropy gap minus its init value, so a trained cotangent is not a small perturbation of the reference one
whenever that gap is Θ(1). Open: the trained width limit's nonvanishing
(`docs/research/gain_cotangent_nondegeneracy.md`). Batch: alignment holds with
$\psi_V=\min_{x\in\operatorname{span}h_b}\|x\|_1/(\sqrt n\|x\|_2)$ in place of κ; per-input κ is not enough
(near-identical inputs with opposite labels drive the ratio to 0).

## 2026-10-28 — Desiderata split change bounds at their terms; infeasible solves name a canonical minimal conflict

Desideratum alternatives read upper-bound change variables (`Dprop`, `Dshared`) that the relaxed LP could leave above
every term, so the exact check failed and the solver fell back to the order point. Holding each such variable at one of
its terms (`solve._term_splits`) makes `desiderata=("nondegenerate",)` attain the unit-gain point on the α = ½
normalised and pre-norm transformers and makes `attn_plain` (independent activations, β = ½) non-lazy for all five
optimizers (its exponents: 2026-10-30); no other derivation changed. An infeasible solve, case splits included, names
the canonical minimal conflict (reverse deletion over the stability rows, then the requested desiderata, then the pins
they read; each decision exactly certified), no longer HiGHS's vertex; a conflict resting on a frozen split is reported
as qualified. `completep_transformer` now reports a width conflict instead of a failed enforcement: its literal 1/N
score factor caps Δscores at N^-1 while ALiBi keeps `scores_alibi` Θ(1), so non-lazy `scores_alibi` / `probs` is
unattainable.

## 2026-10-27 — SGD's batch and duration lr ignored heavy ball's gain

`sde.schedule` formed SGD's response from a normalised first moment, but `Identity` executes m <- beta m + g, whose
gain is 1/(1 - beta1) = Theta(D/B) on the slow clock, so with the engine's own lr and beta1 the run's displacement grew
as D/B. Executed `Identity.execute` at the rendered lr and beta1: 0.29, 0.076, 1.20, 4.87 at (B, D) = (16, 2048),
(64, 2048), (16, 8192), (16, 32768), while Adam stayed flat. Fixed: the executed filter's gain, read from the declared
filter (`Transform.bias_corrected`, `step_scale_filter`), enters the first-moment scale, so slow SGD gets lr
B^2 D^-3/2 and weight decay times D/B; the displacement is then 0.300, 0.303, 0.297, 0.297
(`test_heavy_ball_displacement_is_iso_horizon`, through `param_groups` and `EngineOptimizer`). With decay, the final
mean weight is 0.272, 0.266, 0.274 at the first three points; without the gain in wd it is -0.022 and 0.657, as the
relaxation (1 - lr wd)^k with lr wd k moved by B/D predicts (`test_heavy_ball_decay_equilibrium_is_iso_horizon`).
Lean bounds the truncated gain a + c r + ... + c r^(k-1) between min(a, c) min(k, 1/(1 - r)) / 2 and
max(a, c) min(k, 1/(1 - r)) (`sde_filter_partial_sum`; a factor 2 for heavy ball, a = c = 1). A fixed-beta1 SGD keeps
the linear rule (lr ~ B).

## 2026-10-27 — A bias-corrected EMA's step RMS scales with max(1 - beta, B/D)

A first moment whose clock is slower than the run averages only its D/B steps, so its noise RMS is sigma D^-1/2,
not the stationary sigma sqrt((1 - beta)/B). The engine's step RMS (`ScheduleExponents.update`) now uses the finite-run
bias-corrected weights; Lean bounds their squared sum by max(1/k, (1 - beta)/2) and 2 max(1/k, 1 - beta)
(`sde_filtered_noise`; the noise-variance reading and the mean-or-noise dominance pick are stated); checked on executed Adam and heavy ball at 4 (B, D) points. Clocks that are not powers of B/D
are Undetermined (their comparison with 1/steps needs a dropped constant).

## 2026-10-27 — Low-precision update stagnation follows the stall law

An entry stored in format F with t significand bits surely stalls when its step is below u|w|/2 (u = 2^-t) and surely
moves above u|w|; at an RMS ratio of u/2 only 40-60% of a Gaussian group stall, so crossings are quoted at a stalled
fraction under a stated step law, not at u/2. Real bf16/fp16 storage on a traced MLP (3 seeds): the stalled fraction
matches the Gaussian-weight law within 5 SE everywhere (fp32 null included); Adam's fraction transfers from width 64
through the engine's n^-1/2 within the SE; the half-stall onset lands on the predicted grid point for two lrs (crossings
433 and 1731; measured 512 and 2048). SGD's hidden step law changes shape with width below ~1024 (a 0.01-0.02 gap,
listed). Kahan's sure-stall bound is u h/4 with h the spacing toward the step (at least u^2|w|/4).

## 2026-10-27 — Stochastic rounding competes with batch noise where round-to-nearest stalls

SR is unbiased with Var = (|x| - a)(b - |x|) <= min(2u|x||Delta|, u^2 x^2) for u = 2^-t (the task's u^2|w|^2/4 holds
only with machine epsilon 2u: off by 4 under this u). Against a step's lifetime batch diffusion (filter DC gain
a + c r/(1 - r), Lean `sde_step_diffusion`) the ratio is 2u|W||Delta|/sigma^2 for small steps and u^2 W^2/sigma^2 for
large ones; for an update linear in a slow first moment the small-step ratio is free of batch and duration and scales
as W - mu (the muP hidden matrix grows as n^1/2). Under a slow clock the filter memory is a fixed fraction of the run,
so a schedule's accumulated ratio needs the filtered, truncated schedule (an O(1) factor). On a traced MLP (3 seeds)
the expected SR variance matches within ~2% where weights are near Gaussian and the hidden ratio's width slope is +0.94
(predicted +0.93). Open: W_out's width slope (+0.12 vs 0), and batch slopes short by 0.05-0.1 where the measured
|A|/sigma_B rises to 0.2-0.4 (with 80% label noise the shortfall disappears); the engine's dominance rule does not flag
A/sigma below 1.

## 2026-10-27 — Accumulation error relative to the result does not need the condition number

Under mean-independent rounding (Higham-Mary Model 2.1; stochastic rounding satisfies it unconditionally,
Connolly-Higham-Mary) and partial sums whose second moments are at most the whole sum's (nonnegative uncentred term
products, any order), the rms relative error of a K-term recursive sum is at most u sqrt(K) for every coherence the
engine models; the worst case is about u K. Coherence instead sets where round-to-nearest stops absorbing terms
(u K^R ~ 1: ~1/u for aligned sums). Emulated fp16/bf16 accumulation (3 seeds): slopes 0.49-0.50 for random-sign data,
1.00 for repeated terms under round-to-nearest. Trained gains are upper bounds at init (the residual depth gain reaches
slope ~0.65 after 30-100 Adam steps, not its declared 1).

## 2026-10-27 — Range: unit scaling fixes stored weights but not gradients or updates

Under the engine's `UnitInit` gauge stored weights are O(1) at every size, but stored hidden-matrix gradients scale as
n^-3/2 (n^-1 under muP) and updates as n^-1/2, so a fixed per-tensor fp8 scale still drifts; u-muP's backward scale
factors are not modelled. Under the instantaneous-square law at rates 1e-4 / 1e-2 no per-tensor E4M3 scale holds Adam's
v. `d.forward` reads a zero-init bias's output at its trained scale (b_out: 1, not n^-1/2 at init). Executed fp16 / fp8
(3 seeds): 193 asserted onsets (70 overflow) agree within one grid step, 0 disagreements, fp32 null 0; the Gaussian
entry law fails on readout tensors (17 listed rows).

## 2026-10-25 — The tied head's qk-norm init gradient has an r^0 Stein term through the final norm

The tied model's `k_norm` step-1 slope (r^-0.35 +- 0.06; untied -0.49) is pre-asymptotic, not damping. Derived: each
head's gain gradient X_h has a Stein mean, because the downstream gradient depends on the head's own stream term beta
W_o,h o_h. RMSNorm's curvature turns the radial cotangent into an isotropic term -(y.u) sqrt(n)/|h|^2. For a linear
consumer, y.u = logits . dL/dlogits, Theta(|y||u|) when that contraction is init-coherent (the tied head). The mean is
then a fixed fraction of the per-head sd, and the sum over n heads has an r^0 part. Measured (`python -m
experiments.tied_knorm`, 10 seeds; `--ratios 256 --seeds 4`): the coherent part is flat over r = 64..256 (per-layer mean
square ~2.5e-4, about 0.1 per-head sd); the incoherent part falls like r^-1; crossover r ~ 60. |cos(y, u)| at ln_f is
0.41 at r = 1..64 (untied 0.3 r^-1/2). Nulls (`--case untied`, `--case tied_no_final_norm`): coherent part consistent
with 0. The two-term series gives slopes -0.42 (r = 1..64) and -0.32 (16..64); measured -0.41 / -0.35. Depth (`--ratios
64 --depth L --seeds 6`, L = 2..16): the coherent / incoherent ratio falls about like L^-2 (measured, consistent with
one more branch multiplier). TP limit (`--limit`, 6 seeds): the mean sits near the null test's floor (~ z / sqrt(m), z ~
5-6), so detection is by chance. At virtual 64 the r^0 term is present in 14 of 24 gain entries and the tied `compare`
update rows agree at 4 of 8 seeds; at 128 it is present in 24 of 24 and every row agrees at 8 of 8 (each gain's stronger
layer has mean |T| / z 1.13-1.44 over its 8 entries). Layer coefficients at virtual 128-256 are 0.016-0.024 /
0.008-0.014 (finite 0.019 / 0.012). The engine's training-scale rules (r^0) are right. Its INIT reading (`training_only`
broadcast means) is wrong here, so `damping` still calls these gains damped (todo item 5; pinned by
`tests/test_damping.py`).

## 2026-10-25 — The 1.4x noise cutoff called real seed-random terms noise

The robust rerun called a row noise when one run at N/4 particles had a 1.4x larger coefficient. A real term can be
random over seeds (LoRA's kept A x fluctuation), so a single pair is no test: the recorded LoRA SGD noise verdicts
(`delta` of `y`, `W_out`, steps 1-2) are false alarms and agree on re-run. Its replacement
(`nulltest.particle_dominated`) raises no alarm in 3 independent 16-pair runs of that case (a smoke check: those rows
lie far inside the null), fires on the dropout logits' fresh-mask residue in 27 of 60 independent draws, and overrides
agreeing rows too: an unresolved term is no evidence of agreement. At the null's boundary on the shipped path (a fixed
limit term of mean square theta = w/N, w/N by Richardson on 320 held-out seed pairs, added per entry to the dropout
logits' residue, so the cross term is the shipped one) the O(1/N^2) bias is small (u/N^2 0.6-1.8% of w/N) and the rate
at nominal 0.05 is 2/60 (mean t -0.18 +- 0.11, sd 0.83 against Student's 1.07; a constant term: 3/60, sd 1.11). An
earlier 5/80, sd 1.27-1.35, came from adding theta to the squared coefficient (no cross term) with w estimated on the
tested draws; it does not reproduce. The level at the per-row quantile ALPHA / (rows tested) is not measured.

## 2026-10-25 — Muon's Newton–Schulz crossover is an absolute rank; momentum lifts a bounded number of lags

The shipped quintic keeps a flat rank-r spectrum (values r^-1/2) in its polar band (`spectrum_status`: five
iterations still lift values somewhat below a^-K) up to r ≈ 4.45e5 and
maps it to a^K r^-1/2 (1 + c/r), c = (b/a)(a^(2K) - 1)/(a^2 - 1) ≈ -3.0e4, beyond (log-slope -1/2 within 2e-3 over
r = 2.4e7–1e9); dense `orthogonalise` and the limit's `newton_schulz_core` run the same map. The crossover
a^(2K) ≈ 2.35e5 is a rank, not an exponent: polar is asymptotically exact only with K >~ log r / (2 log a), so at
fixed K it is a finite-range premise. The default stays polar; `Orthogonal(branch="linear")` is the asymptotic rule
(a^K G/||G||_F, same mu and eps, lr larger by r^1/2, fixed counted rank polar). It needs a derived diffuse input law:
a frame caps the gradient's rank, and a shared mean gives a direction with a Theta(1) share of ||G||_F^2, which the
quintic lifts and an lr r^1/2 larger would blow up. Every grown matrix of the shipped MLP and transformer reads a
frame or a mean, so the branch is refused there (a generic `Transform.input_law`, checked by
`capture.require_input_laws`). On a dense tanh MLP (diffuse) it derives, and against the
finite-rank TP limit the next layer's input grows like r^1/2.

In the TP limit (B P <= 16) every first-step Muon gradient of the MLP and the MoE is polar, as the engine states. In the
grouped stack, the per-head blocks and the fixed batched blocks the spectrum decays: one or two of ~10 values lie below
a^-K already at step 1. From step 2 the momentum history over the same batch adds directions at 1e-6–1e-4 of the leading
ones, below a^-K, so the per-direction polar premise fails there; they carry ~0.3% of the MLP hidden update's energy
(bounded by a^(2K) times their gradient energy). Every update is flat over its values >= 7/2500.

After t steps the filtered gradient has rank <= t B P (reached with fresh orthonormal directions), but at momentum
0.95 its geometric weights lift only k* lags, independent of t and width and falling strictly with B P: 102 at
B P = 1, 88 at 4, 75 at 16. So `rank="auto"`'s R = uses is right as an exponent, with a large constant: with fresh
data a step lifts ~k* B P directions, so the switch to full rank comes at B P ~ width / k*. Slow memory
(k* ~ 1/(1 - momentum)) is rejected for every counted rank, explicit or `auto`, since R counts one step.

## 2026-10-25 — Growing-output CLT terms need per-source output axes, and their base correlation

A zero-LLN moment Y_i = sum_j f_ij is, per coordinate, a global variable of the draws it sums over: a source enters it
freshly only along output axes the source varies along. Re-keying each source of the CLT term to those axes makes a
later sum a CLT along fresh axes and an LLN along shared ones (U_j(1 + B_i), U_j B_i); finite sums at n = 32 and 256
match the leads 1, 3/2, 1. The derived source stays correlated with its base: sum_ij S_ij x_j Y_i = sum_i Y_i^2 has
lead 2, while parity reads S x S@i as odd (lead 3/2). Such sums, and maps renaming a derived source's axes, raise.

## 2026-10-25 — Every recorded paper claim is TeX-sourced; Moonlight's Muon, nGPT's scaling vectors and Adafactor disagree

All 205 `PAPER_CLAIM_RECORDS` fields now parse from literal TeX lines of the paper transcriptions (categorical depth-coherence
claims as quoted sentences naming the category; numbers a binding needs from their own anchored line); none is left
unsourced. Sourcing dropped what the papers do not state: Complete(d)P's QK-norm lr (no table row; its QK-norm ε cell is
depth-only, width part constant, as recorded), Yao et al.'s own-update coherence (implicit in the limit's drift term,
never stated) and the `None` (no claim) depth entries. New records agree with the engine: the spectral parametrization
(all eight init / SGD-lr cells), Modula's Linear step scale, 1/L residual block and 1/d_Q attention, nGPT's α ~
1/n_layers, Jordan's Muon sqrt(max(1, A/B)) on hidden matrices. Disagreements, each a differing desideratum rather than an engine bug:
- Moonlight scales Muon's step by 0.2·√max(A,B) at an lr shared with AdamW to match AdamW's update RMS; at fixed lr the
  hidden step's spectral norm grows as n^½ (engine n^0). The paper tunes lr per size and claims no width transfer;
  Qiu et al. measure that it does not transfer (`docs/papers/precond_transfer.md:209`).
- nGPT stores each scaling vector at s_scale = 1/√d_model "so it is updated with the same effective learning rate as
  other normalized parameters" ([tex:285]): its effective lr is √d_model times the matrices'. The engine's ratio is n: a
  matrix entry acts through fan_in aligned inputs, a vector entry through one.
- Adafactor (`docs/papers/adafactor.md` 9b): the engine models it entrywise (Adam with ε₁ on g²). The paper factors
  the second moment (equal to the entrywise one only for rank-one V), steps relative to RMS(X) with an ε₂ floor and
  clips the update by its RMS. The derived exponents are Adam's, which holds only under those simplifications.
  Superseded by 2026-10-29 'Optimizer calculus additions': the factored moment, clipping and relative step are executed.

## 2026-10-24 — Routed sign coherence follows from per-position selection, balance and spread weights

A routed member's parameter gradient sums over the positions selecting it. With balanced exposure and selections
independent across positions (both stated), the count is 1 + Binomial(P - 1, k/N) (`routed_effective_positions`: Lean
mean and variance); spread routing weights keep the selected summands within constant factors, so P_eff =
Theta(1 + P k/N), exponent max(0, p + k - n), for every routed parameter whose gradient path keeps the selection
(values and router alike), with router-dependent weights. Measured on the executed route (sigmoid scores of the
positions' own inputs, normalised weights, SiLU value and score paths, d = 64, k = 2; 3 seeds): router-dependent and
uniform weights on the same selection give the same slopes within error; along P (N = 64, P = 2-8, P k/N < 1)
0.05-0.09 (count 0.12, graph P 1); along N (P = 1024, N = 16-64) -0.93 to -0.97 (count -0.98, graph P 0). The small gap
to the count's slope is shared by uniform weights, so it is not the weights; the input-dependent selection or finite
size may explain it (open). Supersedes the next entry: its uniform-weight premise only fixes constants.

## 2026-10-24 — Lipschitz certificates under the derived rules

`lipschitz.certify` on CPU graph models:

- A 3-layer MLP under the engine's Adam rules, with every matrix on a `Stiefel` manifold: every certified input- and
  weight-Lipschitz constant is read off the radii (`projected_norms`) and moves by less than 15% from width 32 to 256
  (`test_mup_stiefel_certificates_do_not_grow_with_width`, one seed). The derived init makes each layer's RMS -> RMS
  norm width-independent, Modula's "well-normed" condition, here derived rather than chosen.
- Pre-norm models: without a premise a norm contributes its global constant 1/sqrt(eps) (1e6 at eps = 1e-12), so
  certificates are vacuous; with the normalisers' input-RMS floors measured on a batch (`measured_floors`) they are
  finite (one-seed probes, not a regression test).
- With heads growing with width at a fixed head size, attention's certified constants grow with width even at fixed
  weight norms: an input in one head's row space puts all of the queries' energy in that head, so its scores can
  reach Theta(width) given only operator norms. Typical-input transfer does not see this worst case.

## 2026-10-24 — Liveness on the frontier replicas: K3's first depth-read query is dead

Index-level liveness on every frontier replica (trace base sizes, one block per stack) matches the replica modules' own
zero gradients exactly (`test_liveness_matches_the_replica_modules_gradients`). For the language-model loss alone the
dead parameters are DeepSeek V4 / V4.1's lightning indexers (they only select keys; the replicas train them through
their own `keymask.objective`, with it nothing is dead) and Kimi K3's `blocks.0.layers.0.q_mixer`: the first read of
the first block mixes one source, a softmax over one entry is the constant 1, so its pseudo-query never trains (later
layers' do). A claim about the published K3 needs its actual first-read sources checked, not the replica's.

## 2026-10-24 — The score rows carry the values' position covariance; the query side's correlated operands are open

Executed per-entry RMS of the projections' gradients (`test_signal_rms_matches_the_executed_backward_signals`, engine
over executed, width 8, T = 4, 600 passes) contradicted the correlated-operand factors: with keys and values from one
correlated input (a second attention layer), the query side through their mean correlations, tr(Pi V Pi K), is 0.31 (3x
low), and the key side without V 1.6x high. Mechanism: the key gradient Sum_t dS_ts q_t needs only E[dS dS^T], so V
enters exactly as D = c Pi V Pi (exact at uniform weights or exchangeable V; at score RMS 3 and a non-exchangeable V the
same-row term is 16% off in its off-diagonal part, a Monte Carlo; superseded 2026-10-31); the query gradient Sum_s dS_ts
k_s multiplies dS by keys that share each position's input with dS's values and scores, so it needs E[R o (Pi R Pi)] of
the realised position correlations R (repeated positions, as lookups and sharp attention make, add coherently), which V
and K do not fix. Shipped: V on the key side, independent keys and values on the query side (`SCORE_ROWS`). RMS now (W_q
/ W_k / W_v): dense 0.85 / 1.01 / 0.90, lookup 1.09 / 1.03 / 0.97, second layer 1.11 / 0.92 / 1.07 (1800 passes).
Normalised covariances at 1800 passes (relative Frobenius error of the within-sequence matrix, W_q / W_k / W_v): T = 4
i.i.d. 4.6 / 2.4 / 7.9%, skewed 4.8 / 4.3 / 6.1%; T = 8 i.i.d. 7.6 / 3.1 / 8.1%, skewed 10.6 / 3.6 / 7.1% (29% with
gamma = 0); unmasked 6.5 / 3.7 / 4.0%; head 32 5.4 / 4.0 / 5.5%; lookup 7.4 / 8.0 / 11.4%; second layer 19 / 16 / 18%.
Open: W_q's between-sequence part at the skewed law (0.10 at width 8, 0.024 at 32, 0.003 at 128: the keys and values
share each position's input, so for fixed weights dq has a mean along the shared loss gradient); W_v on correlated
operands (lookup between-sequence 0.23, second layer 18%); W_q's RMS is low at every T (0.85 / 0.80 / 0.77 at T = 4 / 8
/ 16, unmasked T = 8 0.76; the trend is not resolved at 3 SE: T = 4 against 8 is 1.5 SE, against 16 2.6 SE), W_v's falls
with T (0.90 / 0.85 / 0.79, about 7 SE), W_k's is near 1 (1.01 / 0.98 / 0.96). T = 8's W_q (0.799) is already outside
the 20% RMS budget, so the T = 8 values are pinned. The query side's cross-row term gamma is resolved executed (paired,
T = 8 skewed: 0.29 without against 0.11 with it; T = 16: 0.40 against 0.20); at T = 16 the skewed law degrades (W_q
within 20%, W_v within 14%, W_v between 1.36 against a 1.06 budget).

## 2026-10-23 — Steepest descent in the derived norm leaves no width or depth in the lr

`dual.DUAL` steps every parameter by the unit-norm dual of its derived norm (`param_geometry.ParamNorm`). On the
reference transformer and MLP every derived lr exponent is 0 in width and depth (residual multiplier L^-1): the step
already carries the sqrt(fan_out / fan_in) Muon's lr holds, so the lr's exponents are only what the engine adds (batch,
duration, stated alignment). This matches Modula's GPT (per-atom targets width- and depth-independent, branch 1/(2L));
Modula's plain MLP gives each layer 1/L (masses split a fixed budget), a Modula choice the engine does not share
(`tests/references.py`). CPU conformance under DUAL holds on the transformer and the depth_read, shortconv, pool, sink
and grouped cases, but for grouped W_o along the heads axis at the case's 4-16 heads: its output change slopes
-0.26 per doubling of heads (Muon -0.15, inside the tolerance) and flattens to the engine's 0 past 16 heads (-0.09,
-0.10, +0.01, -0.04 up to 256; Muon alike). The crossover does not depend on positions per step (the same at 32 and 512). DUAL's steeper
crossover enters through the embedding's unit-RMS-column step (Muon with only that step swapped: -0.23). Its cause is
open.

## 2026-10-23 — A normalised-update default buys maximality, not safety

Should a step normalised in its parameter's operator norm (Modula's `normalize`, `docs/papers/modular_norm.md`) be
the default, with the plain derived exponents as an expert mode? Not as a global default:

- It is not a gauge. Gauges are abc-symmetric and leave the dynamics unchanged; normalising changes the update, so it is
  an optimizer transform.
- What each mode assumes. Plain: the update's stated structure (aligned under `derive`; under `derive_for` the
  optimizer's, e.g. Adam's sign reading with the declared P_eff) and, for SGD, the stated gradient scale. Normalised:
  that the layer's input has the RMS the bound is taken at (Modula's well-normed atoms, not enforced in training) and
  an exact or estimated spectral norm per matrix per step (Modula: two power-iteration steps).
- Per step and layer the plain default is already the worst case. The aligned reading is the largest action an update
  of a given entry RMS has (Cauchy-Schwarz), and Muon's step is already normalised (operator norm <= 1.21,
  `UpdateActions`). A declared weaker coherence oversizes if false: under `derive_for(graph, ADAM)`,
  `Graph(positions=width)` moves a relu MLP's hidden Adam rate from n^-1 to n^-1/2 (readout init n^-1 to n^-3/4).
  Measured on rank-one steps (ten 3-seed sets, width 64 to 1024), the hidden activation's per-step change then grows as
  n^0.32 to n^0.49, 0.42 to 0.43 above the default's on the same seeds (flat within -0.1 to 0.07); where the default's
  alignment fails instead (positions growing with width), its step shrinks (n^-0.25 to n^-0.14): under-learning, not
  oversizing (`tests/test_update_reading_bound.py`, which also checks the bound over every structure of
  `rules.update_gains`).
- Other defaults can fail in the oversizing direction, and normalising does not help them, since a per-layer
  operator-norm bound does not control downstream amplification: spread attention (sharp heads, sinks), depth
  coherence (propagated changes read independently over untied blocks), GIA and vanishing Z-dot, momentum
  noncancellation, the batch / duration factors.
- Where normalising helps: SGD, a linear transform whose rate rests on the stated gradient scale, which a normalised
  step removes; and declared or unknown update structures, where it keeps the per-step upper bound and gives a high-rank
  update a Theta(1) action on generic inputs. Its lower bound still needs the input to overlap the update's row space.
- Against P0.10 it is not a coefficient: `EngineOptimizer` could execute it, but a stock optimizer given the exported
  rules could not.

So a normalised step is justified per transform (SGD, declared structures), not as the global default; it belongs
with the duality-based optimizer (todo 10).

## 2026-10-23 — Orthogonal init changes constants, not exponents

`InitLaw.ORTHOGONAL` draws each member matrix as Haar semi-orthogonal times std sqrt(max(rows, cols)). The rules read an
init matrix's second moments, equal under both laws by rotation invariance, and its operator norm's order (exactly std
sqrt(max), against a Gaussian's std (sqrt(rows) + sqrt(cols))), so no exponent changes; the unit-scaling constants'
Gaussian pre-activation law is exact under Gaussian init and the marginal of an orthogonal W x as max(fan-in, fan-out)
grows. O(1) constants that change: the operator norm's (1 instead of up to 2), and one the engine computes, the
first-step constants' Jacobian anisotropy behind a map (`readout_coherence`'s Wishart recursion), which an orthogonal
map leaves unchanged for fan-in >= fan-out and otherwise moves by Haar-projection moments
(`step_constants.haar_inv_width`). On the executed model the realised anisotropy differs between the laws as predicted
(512 logits behind width 64: 0.84 to 1.17 over seed sets against 1.02), though each law's own value is about twice the
prediction (activation-derivative spread, not counted by either). Orthogonal entries are dependent, so none of this is
proved; it is tested (exponents along width and depth, unit-scaling and first-step constants, every stored layout). Per
member matrix only: a slice of a fused matrix (one QKV) is not orthogonal (its operator norm up to sqrt(3) times its
ideal), nor is a lookup's largest column fixed.

## 2026-10-23 — The query gradient's position covariance is the score rows' second moments

Setting: the next two (older) entries. With dS_t = P_t (dP_t - <P_t, dP_t>), dP_ts = dO_t . v_s, rows independent and
exchangeable over their visible keys, Lambda the dO row correlation and Pi_t the centring projector on row t's keys:
E[dS_t dS_t'^T] = Lambda_tt' D_tt', D_tt = beta_t Pi_t (beta = row energy / (n - 1)), D_tt' = gamma_t gamma_t' Pi_t
Pi_t' (gamma = (1 - E Sum p^2) / (n - 1)) for independent keys and values (`softmax.ScoreRows`; a Monte Carlo of the
softmax backward under this law checks the algebra, not executed attention). The recorded diagonal growth is the row
energy at this point's score RMS (about 3, sharp rows); at uniform weights it would fall ((n - 1) / n^2). W_q's kernels
are now 7-9% off (were 53-83%), R = 3.25 against 3.26-3.30 (was 2.88); W_k is unchanged. Correlated operands: entry
above.

## 2026-10-23 — The query projection's first-step signal covariance misses causal attention's first row

Setup of the key-gradient entry below (square causal attention, T = 4, batch 4, width 8, Adam, 600 executed passes;
`_executed_signal_kernels("W_q", data)` in `tests/step_constants_cases.py`). The engine gives W_q's signal covariance as
the identity over query positions. Executed, the first position has no signal (one visible key) and the diagonal grows
with the visible-key count (0, 1.0, 1.5, 1.5). Relative Frobenius error: uses 53% (i.i.d. target law) and 54% (skewed);
the query-axis loss kernel W_q carries, 53% and 83% (cross-row part 0.35 within and 0.31 between, executed <= 0.19 and
<= 0.06). The step's coherence R is 2.88 against 3.27-3.30 (+- 0.02), 12-13% low. Measured only at this point. Open
(todo P0.10.3).

## 2026-10-23 — The key gradient's source-axis covariance is the softmax rows' sum-zero blocks

Square causal attention, T = 4, batch 4, width 8, a skewed target law (a shared loss gradient), 600 executed passes of
the shipped model (`validate.measure_signals`, jackknife errors; `tests/step_constants_cases.py`). The key gradient
Sum_t dS_ts q_t has, for independent query rows, the covariance of the rows' sum-zero blocks over their visible keys
(then `softmax.softmax_source_uses`, now `ScoreRows.source`), with no between-sequence part: within 4% of the executed
matrix (Frobenius norm), and the step's coherence R = 3.66 against 3.70 +- 0.06 from the executed covariance. Carrying
W_q's query-axis kernel instead (the earlier rule) gives R = 2.47 and a matrix off by 100%. The value gradient P^T
Lambda P matches within 8% at the skewed law and 10% +- 3% at the i.i.d. law (including its between-sequence matrix);
its step coherence is 6-7% below the executed reference (Gram from the i.i.d. law, kernel from the data law) at both
laws (3.70 against 3.97 +- 0.06 skewed, 3.56 against 3.78 +- 0.03 i.i.d.), unexplained (todo P0.10.3). W_q's own
covariance does not match (entry above).

## 2026-10-23 — Sinkhorn's copied-stream cotangent is a contracting defect, exact zero only at epsilon zero

Refines 2026-10-15 "Width-constant positive epsilon retains Sinkhorn's source-constant cotangent": that term was an
upper bound. For identical stream copies the loss sees the mixing through its column sums only (cotangent
column-constant); executed, the response contracts per iteration (checked at K = 1..5 in `tests/test_streammix.py`: by
eps at uniform logits, by rho ~ 0.06 at logits of scale 0.1 (the replicas' init), ~0.3 at scale 1, rho -> 1 as the logit
range grows). At the executed K = 20 the defect is below fp64 resolution on the replica, so it is not measurable there;
the engine's mixing gates are in practice untrained. It is exactly zero only at eps = 0 (column sums identically one), not
by permutation symmetry: symmetric logits with eps > 0 keep a nonzero defect, and the replicas' first-block logits (a
random per-copy linear) are not symmetric anyway. Without a declared iteration growth
(`Assumptions.sinkhorn_defect_decay`) the engine states the formula eps C rho^(K-1) (C, rho unproved; open Lean target,
spectral_view.md 1.5) and keeps the gradient scale as the upper bound; the declaration contracts it by the stated
exponents. The reads stay `unknown`; a conditional nondegenerate reading (cross-ratio premise) was considered and never shipped.

## 2026-10-23 — mHC first-step copy deviations and residual-gate transient orders

In the zero-epsilon two-step hyper-residual TP fixture the reported copy deviations agree with the engine at the steady
step, and at step 1 except `xh` (TP n^-1/2, engine n^0). `W_res`, `S_res`, `B` are n^0 from step 1. An earlier
reading (n^-1/2 deviations; gate gradient exactly zero at step 0) was an artifact of the TP backward window of r^-1/2,
removed by 71700a43 (reverse mode keeps the forward window; restored after a merge by 1f56aeb1). The residual gate's
gradient is now n^-3/2 at gradient step 0 against the engine's n^-1/2 at onset step 1, and n^-1 at step 1 against n^0
(onset step 2). Finite width (widths 16..1024, 6-8 seeds, layer 1): the gate gradient falls like r^-1.7 at step 0
(TP's side) and r^-0.6 at step 1; the step-1 `W_res` deviation plateaus (slope 0.00), supporting n^0. The finite `xh`
deviation is r^-0.5 at steps 0, 1 and 2, so TP's step-1 order is reproduced but the n^0 at step 2 is not at these
widths. The gate-gradient transient and `xh` orders remain open.

## 2026-10-23 — Normalised-stream transport remains conditional

The engine needs a simultaneous operator-norm bound for every tangent suffix along the interpolation paths of a fixed
number of optimizer steps, not merely bounded forward states or expected growth of one tangent vector. The fixed-point obstruction in the external source (ninth follow-up of
`research/hdepth_one_step.md`) explains why normalisation by itself is insufficient, but it is not an
engine-law Gaussian initialization or Adam-path counterexample and has no engine formal claim. The trained Gaussian
MLP and attention width-first suffix-operator lemma remains open.

## 2026-10-22 — Routed sign coherence is a conditional-count law whose premises the shipped MoE does not meet

For `P` positions selecting `k` of `N` members independently and uniformly, a member's gradient sums over
`M = 1 + Binomial(P - 1, k/N)` positions, so with uniform, input-independent cotangent weights its effective position
count has exponent `max(0, p + k - n)` (`P_eff` -> 1 when `P k/N` -> 0, -> `P k/N` when it grows); balanced exposure
alone does not give this. The engine applies it only when the law is declared on the route and the route operand is the
parameter's matrix action itself. The shipped `moe_block` declares nothing (its routing weights depend on the router
input), so its Adam lr (and the weight decay derived from it) is undetermined; eps does not depend on `P_eff`.

## 2026-10-22 — Routed exposure changes each parameter's SDE moment clock

Moment averaging uses each parameter's effective batch and duration $B+e$, $D+e$; the horizons and step count cancel
$e$, so only the moments and hence lr, eps and weight decay move. The exact constant enters only the numeric
fixed-offset certificate. Declared memory clocks are read at $B+e$, $D+e$ too, so only a clock that is not a power of
the horizon moves.

## 2026-10-22 — Memory clocks do not determine response laws

Declared per-moment clocks pass through to 1-beta (checked only against the memory class); lr and decay follow the
declared mean-response and integrated-covariance law, so the engine derives no clock-to-response map. External,
unverified (`docs/research/adam_clock_rule.md`): a sub-horizon clock giving $\eta\sim\sqrt{h\delta}$, raw-second-moment
Adam keeping its two-moment rows by correlation-time cancellation, and zero-state bias correction for longer-than-horizon
clocks. Gradient-coupled L2 has coefficient scale $a/r$ (mean force over parameter scale) under a stated force balance,
slow and hybrid memory only; distinct from AdamW product decay.

## 2026-10-22 — Growing position reductions require parameter-gradient count lineage

A trainable parameter before a growing reduction accumulates the reduction's backward count, which the current
parameter-use representation does not carry. Such reductions now reject trainable parameters reachable on either
side; only their CLT forward scaling without trainable parameters is numerically established.

## 2026-10-22 — Growing position sums and means have distinct CLT and LLN scales

For a pooled count n and positions pairwise orthogonal in uncentered second moment at initialisation, a sum's RMS
scale gains n^(1/2), while a mean gains n^(-1/2). Assuming the relevant trained changes are coherently aligned across
the growing reduced positions, the sum's change gains n and the mean's change is Theta(1); their per-input gradients
gain 1 and n^(-1), respectively. This is conditional on
the stated orthogonality and alignment assumptions. A maximum over a growing count depends on the input law's tail (bounded, Gaussian or heavy-tailed inputs
differ), and no tail law is stated, so growing maxima remain rejected rather than being assigned exponent zero.

## 2026-10-22 — Auxiliary first-step statistics require tensor-local extents

With unequal query and source lengths, synthetic constants and normalized or interpolated parameter inputs must retain
the source tensor's position extent and correlation law. Using the query length either rejects valid source paths or
computes their parameter coherence over the wrong number of uses; exact-zero backward paths retain the same metadata.

## 2026-10-22 — Post-filter transfer residuals remain descriptive

Width-16 pure-noise fixture. The exact filter and coupled-decay recursion with Muon's sampled Newton-Schulz map
predicts tail-energy ratios (three 12-pair blocks measured):

- batch 4 to 16: 0.686 (0.680-0.683), within 1%, log residual -0.004 to -0.008;
- 4x tokens: 1.091 (1.054-1.086);
- 16x tokens: 1.113 (1.033-1.080).

Duration falls 0.4-7.2% short (log residual -0.004 to -0.075). The prediction's own error band, every step correlation
shifted coherently by the map's standard error plus interpolation estimate, is a first-order worst case, too wide at
16x (+-30%) to separate map error from a real shortfall: the duration shortfall is neither explained nor excluded.
In one 12-pair block the earlier scaling of 1 - beta1 with SDE time measured 0.193 (batch) and 5.02 (4x tokens), over
10x further from the prediction in log than the fixed rule. A 299-block base/base log-effect maximum (0.093) was not
used: those independent pairs are not an exchangeable null for the paired, prefix-sharing cross-condition residuals, so
no acceptance verdict is drawn.

## 2026-10-22 — Power-law decay asymptotics remain unverified

Exploratory exact-recursion numerics (`tools/verify_power_lines_decay.py`, bounded multi-start, two mode truncations)
measured exposure slopes over D = 256..2048 of +0.103 (alpha<beta), -0.009 (alpha=beta) and -0.062 (alpha>beta), and a
fixed-eta horizon slope of -0.527 (D = 2048..16384; -0.5274 vs the quoted -0.527). Each is one interval slope over four
durations: no conclusion about the asymptotics. The external power-law quadratic claims and the exclusion of a
joint-optimal Power Lines exponent remain unverified. The engine reports its trajectory-matching decay rule without a
final-loss-optimality qualification. GPU arms D and N require a JUPITER Slurm bundle.

## 2026-10-22 — Repeated singular values require the continuous divergence weight

The spectral divergence used zero for a repeated positive singular value because both sides of its divided difference
vanished. Its continuous Daleckii--Krein value is `(f(s) + s f'(s)) / (2s)`; using it agrees with autograd on a
full-rank matrix with a repeated spectrum. The matrix derivative and Stein bridge remain unproved.

## 2026-10-22 — Broadcast parameter sums use per-use stated means

Broadcast gradients combine a per-use structural-zero or stated mean with their noise term before shared uses are
aggregated, and the summed gradient is the larger of the mean and noise terms (the old training reading kept the mean
term alone). Nonzero means remain explicit loss/data assumptions; the default Theta(1) mean is a training-time
statement, so `init_grads` reads the noise term alone unless the user supplies a mean. No golden row changes.

## 2026-10-22 — Feedback reachability does not yet imply rule-B failure

Feedback reachability selects DeepSeek-V4's four in-block mHC projections, but no theorem yet connects that property
to rule-B failure. The model-zoo graph currently gives them and the controls the same conditional `FRAME` capture.

## 2026-10-22 — Step-4 trained-logit slope depends on the base learning rate

Uncalibrated step-4 SGD measurements of the trained-logit slope over head dimension changed with the base learning
rate (no reproducing artifact is kept, so no numbers are recorded). Theory does not fix this O(1) constant, so structure
alone does not determine the finite-step aligned regime. Selecting justified constants, calibration through
`finite_trace`, optimizer classification and later-step onset remain open.

## 2026-10-22 — Growing head dimension collapses the attend score distinction

For muP's `1 / head_dim` score scale, when head dimension grows while head count is fixed, the head-specific
initialization part is `head_dim^-1/2` relative to the Theta(1) aligned trained part. `attend` now reports that vanishing
distinction as an unenforced nondegeneracy read. This is the engine's conditional aligned-change prediction, not an
empirical optimizer classification. Only its SGD specialization corresponds to the head-collapse argument of Bordelon
et al., which treats transformer SGD at infinite head dimension (`docs/papers/multihead_limits.md` [N:1708-1765]).

## 2026-10-22 — Structural Gaussian independence removes exact Z-dot terms

Z-dot is omitted exactly when an input order is structurally independent of the opposite Gaussian family; mixed-dependency
orders remain conservative, and pretrained lazy LoRA remains unresolved because structured samples lack an uncertainty
estimate.

## 2026-10-22 — Half-depth normalised attention trades linearised scores for laziness

At branch scale $L^{-1/2}$, the exact LP gives Q/K-gain product $L^{-1/2}$; forcing unit gains keeps scores $\Theta(1)$
but makes their change $L^{-1/2}$, and the checked infeasibility witness shows stability and the stated desiderata
cannot all hold (`experiments/half_depth_scores.py`).

## 2026-10-22 — Alpha-half drift is not a width effect; the bootstrap is inconclusive

The completed five-seed grid changes by 0.00006 (L=64) and 0.0054 (L=256, 4%) from n=64 to n=512, well inside the
preregistered width-effect threshold of 0.1 (itself loose), so the downward drift of the movement is not a
finite-width effect. No depth series meets the preregistered 90% seed-bootstrap condition: finite-correction win
fractions are 0.426, 0.277 and 0.464 at base lr 0.05 (n=64,128,256), while base lr 0.5 is saturated near 0.8; all
series are inconclusive, so neither a finite-depth correction nor genuine depth dependence is licensed. The shipped TP
width limit at the matching base lr gives 0.160, 0.131, 0.132, 0.142, 0.124, 0.108 at L=16..512 (3 calculator seeds, sd
0.01-0.03): consistent with the measurements through L=256 (no order-one discrepancy; L=32 and 64 about 2 standard
errors low) but about 2.5 standard errors below them at L=512, where they are flat. It is non-monotone and does not
yet say whether it flattens to a limit. (An earlier comparison set base-lr-0.5 TP values, 0.88, 0.79, 0.80, against the 0.05 measurements; that
rate mismatch was the apparent discrepancy.)

## 2026-10-22 — Non-uniform RMS gains invalidate the proposed unweighted attention spread bound

With `q=(1,1)`, gain `(1,2)` and cotangent `(1,1/2)` the executed zero-epsilon RMSNorm VJP is zero while the unweighted tangent projection has squared norm `1/8`, so coordinatewise gain bounds do not give the proposed A4 bound.

## 2026-10-22 — Product-onset coefficient is conditional

For a verified scalar product saddle, the supplied constant Jacobian gives `ln(λ)` and leading crossing coefficient
`d / ln(λ)`; amplitude and threshold leave an unknown O(1) intercept. The noisy rank test calibrates only the detector.

## 2026-10-22 — Smooth-map series use exact jets within an explicit budget

Circular interpolation aliased omitted nonpolynomial coefficients into the retained window, so it and its
fallback were removed. Smooth maps now use exact Taylor jets through degree 12 at a cost exponential in the degree;
denser maps reject with the operation, degree, gap, window, budget degree and number of corrections.

## 2026-10-22 — Executed bounded decay has a float32 contraction gap

`bounded_decay` caps supported floating outputs so their float32 conversion is at most `1 - 2^-24`; execution tests
cover saturation, infinities, and gradients.

## 2026-10-22 — Injective feature selection dilutes backward moments by its support fraction

For an injective selection of $m$ entries from an $n$-entry tensor, scatter backward is zero off the selected support
and has mean square exactly $m/n$ times the selected gradient's mean square. Logical size exponents therefore supply
the sparse backward exponent for fixed-entry growing-feature selections. Duplicate indices, reconvergence and
growing-position selection need additional covariance rules and remain unsupported.

## 2026-10-22 — A depth supremum is not a uniform lower coefficient

For conditionally orthogonal gradient branches of unequal depth order, the uniform lower mean-square coefficient keeps
only the dominant branch. The depth-one lift of a decaying branch is an upper bound, not an exact lower coefficient.

## 2026-10-22 — Norm epsilon is exact; frontier fill remains diagnostic

For fixed-output norms, every epsilon radial term is retained at the order given by its series exponents, independent
of practical reach; the crossover of the leading radial and ordinary monomials is computed per slice and its minimum reported as a diagnostic.
No theory-derived bound connects `Trace.fill` to exponent or comparison error, so frontier reports emit one fill row
with the complete run configuration but make no validity verdict from it. The P=64 K3/Adam attempt exceeded 40 CPU
minutes; P=32 completed with fill 1.0, but neither run established a result and no frontier result was preserved.

## 2026-10-22 — Correction: the LoRA law is only identified as a squared-norm pushforward

The formal result identifies the first change in the closed-form fixed-gradient recurrence with the squared-norm pushforward of the product Gaussian row law. It does not derive the gradients from a loss or prove a named chi-square law, connected moments, nondegeneracy, or an Adam history; those claims remain open.

## 2026-10-22 — Fixed-rank LoRA's first fixed-gradient change has squared-norm form

For a fixed input and upstream gradient, the assumed-gradient zero-init recurrence gives the first adapter-output change as a
constant times `sum_k (A_k x)^2`. With `r` independent Gaussian rows this is a scaled chi-square-`r` variable, so at
fixed `r` the requested Gaussian law is false (except degenerate zero scales). Lean proves the two-step algebra and
Gaussian squared-norm pushforward. Identifying its moments or named chi-square law, deriving the displayed gradients
from a loss, and proving changing-loss or Adam histories remain open.

## 2026-10-22 — Smooth-map VJPs explicitly reject windows requiring degree above eight

The general pullback still enumerates Taylor combinations and is therefore supported only through degree eight. It
rejects finer exponent spacing before derivative work; polynomial-cost Taylor-mode propagation remains open.

## 2026-10-22 — QK-Clip decomposes paired contracted concatenations

QK-Clip decomposes only paired concatenations on the contracted feature axis; malformed or conflicting decompositions
reject, and identical parameter actions coalesce.

## 2026-10-22 — Base constants do not transfer across architectures by gauge; gates and exposure break even the one-scalar form

In the fixed-preconditioner additive-noise quadratic the terminal risk is a sum of per-group functionals of each group's
residual-weighted spectrum, noise and exposure, so Llama constants moved to a role-matched DeepSeek group are optimal
only when each transferred value minimises the target group's functional, and one global scalar repairs the matched
groups exactly only when every role's whole risk functional is rescaled by the same factor
(`docs/research/cross_arch_constants.md`). On the shipped unconstrained entrywise path with a degree-0 transform (Adam,
sign, Lion) and shared base constants, the engine's lr / eps / decay exponents make the effective trajectory the same in
the muP and unit gauges, so the gauge cannot change those groups' optimal constants (manifold and positive-degree paths
are not covered). Exact counterexamples: an extra group adding its rate to a matched group's output mode makes zero-shot
transfer oscillate, and no scalar repairs two matched groups with different extra shares; a routed expert's optimal constant is (k/N)^(1/(alpha+1) - 1/2) times the dense group's, the engine's sqrt(B)
rule being exact only at spectral exponent alpha = 1; a log-constant error delta costs the group's excess loss times
(e^(-alpha delta) + alpha e^delta)/(1 + alpha) - 1. The exact-risk agreement (within 1.5% and 1%) regenerates from
`experiments/cross_arch_toys.py` (`tests/test_cross_arch_toys.py`); whether DeepSeek's multiplicative gates and
router act as such extra groups is a hypothesis, not a finding.

## 2026-10-22 — Executed Sinkhorn's logit response is projectively iteration-invariant

For the executed map (`torch_ops.sinkhorn`: softmax + ε, a column step, iters − 1 row / column pairs, each dividing by
sum + ε) and any two logit matrices, log M′ − log M differs from log(softmax Z′ + ε) − log(softmax Z + ε) by a row
constant plus a column constant, for every iteration count and every ε ≥ 0: each normalisation adds one such constant.
At ε = 0 the cross-ratio oscillation of the response is therefore invariant, and with the executed output floor f/n of
`sinkhorn_executed` this gives the iteration-uniform pointwise lower bound ‖dM_K‖_∞ ≥ (f/(4n))·Δ(dZ) on the forward
Jacobian (`docs/research/spectral_view.md` §1, S1 and S4; `tests/test_spectral_view.py`).

## 2026-10-22 — Fading fixed-batch dropout has a typical correction at twice the noise exponent

For fixed-batch per-example dropout with noise ratio `rho = c r^e`, `e < 0`, the typical mask is `1 + rho^2`; the TP
limit retains that `r^(2e)` term, through reverse mode, for `-1/2 <= e < 0` (reverse mode now keeps the forward series
window). More negative exponents exceed the series window and reject; fading coordinate masks need an aggregate limit.

## 2026-10-22 — Gaussian sign post-filter exponents follow its EMA clock

For a stationary scalar EMA driven by Gaussian innovations, sign normalisation has susceptibility proportional to
$\sigma^{-1}(1-\beta)^{-1/2}$ and integrated covariance proportional to $(1-\beta)^{-1}$. Under the weak-force scaling,
this proves the conjectured mean-response exponent for $0\leq\kappa<1$. The $\kappa=1$ response is instead an order-one
nonlinear Gaussian CDF expression. RMS and matrix maps still need uniform denominator or spectral control, so this
instance does not justify inferring a response law from homogeneity.

## 2026-10-22 — Same-estimator calibration leaves the Muon router contrast unresolved

The calibration uses 512 independent ensembles per measurement: one shuffled numerator divided by an
independent arithmetic mean of 16 shuffles, followed by the same seed-geometric mean and width-slope estimator as the
observed contrast. On the shipped traced-module `EngineOptimizer` path, a top-2 MoE with expert count equal to width, at widths 8, 12, 16 and 24 with three seeds, seven updates and an eighth backward, Adam's score,
shuffle and contrast slopes were -0.154, -0.182 and +0.028. Its empirical null interval was [-0.151, +0.185], with
95% Monte Carlo confidence brackets [-0.179, -0.142] and [+0.162, +0.236] for the two endpoints. Muon's corresponding
slopes were -0.209, -0.386 and +0.177: just above its empirical interval [-0.153, +0.166], but inside the upper
endpoint's Monte Carlo bracket [+0.153, +0.197], so this run cannot resolve whether Muon departs from the null. The
tail-probability Monte Carlo standard error is 0.7 percentage points. Independently calibrated fully aligned controls
had contrasts +0.508 and +0.555 against control-null intervals [-0.279, +0.279] and [-0.236, +0.268]; the upper
endpoints' 95% Monte Carlo brackets were [+0.257, +0.330] and [+0.251, +0.299], so the detector fires. This
run: Adam is consistent with the null, while Muon and therefore
the general aligned-premise question remain open at this calibration resolution.

## 2026-10-22 — Per-block UnitRMS reads the transform domain's fans

For a full-rank orthogonal block with `r` rows and `c` columns, RMS is `1 / sqrt(max(r, c))`, so UnitRMS multiplies
each block by `gamma sqrt(max(r, c))`. K3 states per-head orthogonalisation but not which fans its RMS multiplier uses;
the engine's transform-domain rule uses each head block. Its released 96 by 128 by 7168 projection shape makes
the alternative full-matrix coefficient larger by `sqrt(12288 / 7168) = sqrt(12 / 7)`, about 1.31.

## 2026-10-22 — Delta-rule capture law requires joint score/value independence

Correction to the entry below: a delta-rule read inherits the averaged value law only under the explicit joint
score/value-independence premise. Without it the capture law is unknown; the measured rank-capped slope is descriptive,
not a derivation of that premise.

## 2026-10-22 — Capture laws distinguish executed identities from joint data dependence

Key masking preserves the visible scores' law, bounded-logit Sinkhorn has a leading mean, and a delta-rule read
inherits the averaged value law under its stated score law. Thus a diffuse value stream remains diffuse, consistent
with KDA's measured rank-capped fresh-capture slope -0.89 (descriptive, not a proof). Routing, learned pooling and
products preserve a law only under the explicit joint-independence premise; without it they remain unknown.

## 2026-10-22 — Copy-invariant Jacobians preserve centered-gradient scaling

For a Jacobian shared by the slices of a copy axis, copy centering commutes with the input VJP; a per-copy parameter
deviation supplies the additional first-order term. CPU probes over copy widths 16--256 measure this n^-1/2 centered
VJP for RoPE on an axis distinct from its rotary dimension and for lerp with n^-1/2 copy-indexed weights, while the
corresponding whole VJP stays constant. On the rotary axis the rotations vary between coordinates, so RoPE retains
the whole-gradient bound. Random or input-dependent Jacobians remain conservative (`dropout`, `delta_rule`, `route`,
`pool`, `depth_read`).


## 2026-10-16 — Coherent grown-map propagation tightens pretrained blocks

Master's L^-1/2 for the pretrained_deep residual factors rested on reading grown-map propagation independently over
depth. External Theorem 1 (unverified) refutes that reading for grown maps in general. The engine now reads grown-map
propagation coherently (the Cauchy-Schwarz worst case, no assumption) and gives L^-1; the independent reading survives
only as the stated `grown-map near identity` note. The hyper-residual mixing (identity-like Sinkhorn init) does not
decorrelate a change; under PR #22's copy-aware rules the mHC gates keep master's exponents.

## 2026-10-16 — mHC Sinkhorn reads are unknown under the copy-deviation rules

With the mixing contracting the streams' deviation, the mixing-logit gate and bias carry no depth exponent, so the
conformance and traced mHC Sinkhorn reads are no longer the vanishing reads of 2026-10-15 (L^-1/2): their forward bound
is Theta(1) but rests on the bias's unattained update, so the read is `unknown`, never enforced. The shipped test measures
the trained logits at the engine's depth exponent (`tests/test_regimes.py`).

## 2026-10-16 — DeepSeek V4 / V4.1 predictions under the executed-Sinkhorn copy rules

The derived DeepSeek predictions (`tests/test_propagation_prereg.py`'s ledger) changed in four ways. `alpha_res` and
`base_res` lose their depth factor (L^-1/2, or L^-1 in the V4.1 decoder, to 1): the mixing contracts each block's write
instead of summing over blocks. The mixing-logit gate's gradient goes from L^-1/2 (L^-1 in the V4.1 decoder) to 1:
`Sinkhorn.copy_backward` passes the source-centered output cotangent (not its epsilon defect) and `HyperResidual`
contracts it with the stream deviation. The collapse gate's gradient goes from 1 to L^-1: it reads the source-centered
stream deviation, which is L^-1, not the unchanged copy component. The Sinkhorn epsilon is derived at the inverse
composed depth (eps * L fixed), so the mean retention exp(-Theta(eps L)) stays Theta(1).

## 2026-10-15 — A symmetric Adam shift does not by itself give the readout coefficient

For damping `rho > 0`, Gaussian integration by parts gives the Adam readout coefficient
`a tau^2 E[f(s) f(s + Y) rho / (|f(s)u| + rho)^2]`; the weight, even in `u`, depends on `s` through `|f(s)|`, so the
unweighted bracket `E[f(S) f(S + Y)] >= 1/16` cannot be paired at `s` and `-s`. At `rho = 0` the coefficient is
`(E|u|/2) E[sign(f(s)) (F(s + a) - F(s - a))]`. Positivity needs a direct reflected inequality (unequal radii for
`rho > 0`; mismatched signs `sign(f)`, `sign(1 - f)` at `rho = 0`), not the 1/16 bound.

## 2026-10-15 — The smooth SGD readout bracket is uniform in the shift

For executed SiLU and exact GELU, `E[F'(s) F'(s - c F'(s)u)] >= 1/16` for every real `c` and all centred Gaussian
variances (Dirac cases included). By Gaussian integration by parts the SGD hidden-update readout coefficient is positive
at every base lr; the shipped SiLU/SGD certificate covers its box eta in [1e-4, 10] (was <= 1/4). Adam remains open.

## 2026-10-15 — Zero-init propagation exposed two engine errors

For a zero-initialised residual output map, the engine falsely reported no stable parameterization at depth exponent
alpha = 1/2 and falsely classified the trained map's action on an inherited stream change as independent across depth.
The parameter-on-change rule now routes an initialization map to the independent propagated channel and a grown map
to the coherent grown-propagation channel.

External, unverified Theorem 1 in `docs/research/depth_ordinary_training.md` states that the grown-map construction's
coherence factor kappa grows proportionally to depth L. A finite one-input, one-SGD-step check at three seeds and L in
{8, 16, 32, 64} tests its same-sign lower bound and fitted log-log slope against an incoherent control; it does not
verify the theorem or establish asymptotic scaling.

## 2026-10-15 — Width-constant positive epsilon retains Sinkhorn's source-constant cotangent

A positive Sinkhorn epsilon with no growing composed depth has exponent one, not the exact-column-sum semantics
reserved for literal zero epsilon. At fixed matrix size its source-constant cotangent therefore remains at exponent
one when no transferred numeric-scale record is needed. No derivation golden or snapshot changes from this sub-fix:
the corrected regime has no numeric-scale record, and the affected copy-backward result is covered directly.

## 2026-10-15 — Executed positive-epsilon Sinkhorn has bounded entries and fixed-size defect sensitivity

For `|Z_ij| <= H` and `4 exp(8 H) eps <= 1`, Lean bounds every executed entry between constant multiples of
`1/n`, uniformly in the iteration count, and bounds each column defect as Theta(`eps`) when `n eps = O(1)`. The
defect variation is epsilon-scaled, with an iteration-dependent `4^iters` constant; an iteration-uniform
marginal-Jacobian bound remains open.

## 2026-10-15 — Read bounds distinguish vanishing, nondegenerate and unknown

The Sinkhorn claim's lower bound is unproved in general (copied streams, where the backward annihilates the leading
mixing gradient, are one known failure; the projection is also gauge-invariant), so every Sinkhorn leaves its
upstream updates unattained and its read is never enforced; the shipped test measures mHC's logits as L^-1/2, as
derived. Direct operand reads are classified from separately tracked attained forward and change alternatives: a
gradient is attained if some path from the loss is, and a change term only if it rests on attained claims and updates
(an input with any unattained change term contributes none: sound, incomplete). Attained changes make muP's attention
logits nondegenerate again. A pool's positional bias and a sink logit are reads of the op's own parameter. Open: the composite residual lerp and depth_read's query logits (their init and update gains differ, which one read gain cannot express), norm reads at init scale (the prototype left the 85 grid rules unchanged; it needs the solver certificates rebuilt in Lean), and attained-change provenance beyond per-op (sound, incomplete).

## 2026-10-15 — Post-filter joint clock is conditional algebra

If a degree-zero normaliser after one linear filter with $1-\mu\asymp h^\kappa$ has weak-force response and
integrated-covariance exponents $(1-\kappa)/2$ and $-\kappa$, matching gives lr $h^{(1+\kappa)/2}$ and coupled decay
$h^{(1-\kappa)/2}$. This conditional algebra does not determine decoupled decay; the response laws, required limit
certificates, and decoupled-decay product limit remain open.

## 2026-10-15 — Moment-candidate boundaries and transform-declared laws remain undetermined

Moment dominance is now compared in log space with an explicit `1e-12` boundary tolerance, so a candidate meeting
at a range corner remains undetermined. A centred response law declared by a transform is reported as
`transform_declared`, not as a derived transform result; user-stated laws are `stated` and absent laws are `underived`.

## 2026-10-15 — Constant decay horizon is conditionally final-loss optimal only at spectral matching

An external, unverified noisy power-law quadratic result states that constant $\eta\lambda D/B$ is final-loss
optimal only when $\alpha=\min(\beta_0,2)$, with $\alpha=(q-1)/p$ and $\beta_0=(s-1)/p$. Away from that condition,
its optimal exposure grows logarithmically or decays polynomially; it says joint $\eta,\lambda$ optimisation cannot
produce a polynomial horizon, although fixed-$\eta$ fits can. This narrows, but does not settle, the Power Lines
conflict: the result itself and arm-D / arm-N validation remain open.

## 2026-10-15 — Fixed-filter response remains a stated law

The engine computes exponent algebra conditional on the stated laws m = A + (q - 1)b, Gamma = 2qb and
2m - Gamma = h. The formal identities check only that algebra; they do not prove the stationary response law.

## 2026-10-15 — Moment dominance requires a relative base scale

Exponents and axis ranges alone do not order the mean-gradient and noise monomials: their unknown prefactors can
reverse the ordering or move a crossover. The two-moment rule now requires the positive ratio `A/sigma` at the base
point whenever the candidate exponents differ, and otherwise reports the schedule as undetermined. This corrects the
implicit unit-prefactor reading of the entry immediately below.

## 2026-10-15 — Two-moment schedules derive their regimes

Batch/duration predictions now derive first- and second-moment dominance from A, sigma and stated axis ranges.
Slow post-filter normalisers therefore use lr proportional to B/D, hybrid memory applies in every derived regime,
and fixed-memory transforms without a declared or stated response remain explicitly underived.

## 2026-10-15 — Fixed-window attention scales with visible keys, not stored keys

A fixed sliding-window mask contracts over the number of unmasked keys per query, so that count—not the stored key
extent—sets the score, softmax and attend coefficients. Fixed masks without a derivable visibility law reject rather
than inheriting the full key count.

## 2026-10-15 — Mixed coupling certificates compose

Per-variable rules retain every disconnected exact or sampled component, with each fallback reason attached to its
component. This changes the synthetic mixed-component fixture that dropped its sampled coupling; support-changing and
unrepresentable components remain sampled.

## 2026-10-15 — Regional coupling certificates are conditional on the encoded family

A completed fixed-support component atlas replaces ray fitting when its map is representable. Budget exhaustion, support changes, and unrepresentable maps fall back to sampling with distinct labels; cross-component composition is checked only on sampled rays.

## 2026-10-15 — The exact norm minimum works with piecewise scales

The exact norm minimum encodes a norm's change as min(relative, saturated) with an auxiliary M (M <= each side) and a stability
disjunction (one side - M <= 0). Envelope constants enter these rows unchanged: every LP solve is along one ray
(an axis or a sampled joint ray), where `const.at` is exact, so M is the exact minimum on that ray. Two pieces were
needed: `desiderata.complete` and `_value` evaluate constants on the solved ray (master summed per-axis parts), and a
negative read of a forward scale takes its exact affine form wherever the op has one (one forward term), falling back
to the previous solve's value (rows marked frozen) only downstream of a rule that returns several terms (a max, such as
an unrolled residual stream's sum of branches; a scanned stack's stream is one term).
Where they do not combine exactly: a minimum whose operand needs that fallback is exact only at the fixed point
(todo P0.10.1 (b)); a joint coupled rule is still sampled, not certified on the cone (P0.10.1). The merge changes no
rule against PR #10; master's new `deep_normalized_alpha_half` gains PR #10's degenerate-read issue for scores.

## 2026-10-15 — Joint symmetry preserves diffuse capture under RMS renormalisation

Correction to the entry below: its example was low-rank and did not satisfy the diffuse premise. Joint sign symmetry
makes the mean after even RMS rescaling exactly zero, and a width-uniform lower sample-energy bound transfers the
covariance operator bound. Thus RMS renormalisation preserves `DIFFUSE` under the clarified premise; `MEAN` remains
`UNKNOWN`. A full-rank diffuse family with only marginal coordinate symmetry gains a constant mean-energy share, so
the joint premise is necessary.

## 2026-10-15 — Sample-wise RMS renormalisation does not preserve diffuse capture

A sample-wise positive RMS factor can correlate with direction, so an exactly centred diffuse population can acquire
a leading mean after renormalisation. Normalised-residual capture therefore maps both `DIFFUSE` and `MEAN` to `UNKNOWN`
unless a quantitative premise controls the resulting population mean.

## 2026-10-15 — Normalised residual capture depends on alpha and subtraction

Normalised residual capture propagates `alpha * (branch - stream)` before renormalisation; dominance and cancellation
determine the joined law.

## 2026-10-15 — Feature reductions inherit fixed-linear-map scaling

Let N be the product of the reduced feature extents. Under the fixed-linear-map coordinate-independence reading, a
mean has coefficients 1/N, so its forward scale contracts by N^-1/2 and its per-coordinate VJP by N^-1. A sum has
unit coefficients, so its forward scale grows by N^1/2 and its VJP is unchanged. Keeping size-one output axes does
not change these rules.

## 2026-10-15 — Cross-entropy gain-lr correction leaves trained weights open

For fixed-output cross-entropy with $R_{ij}=\Theta(n^{-1})$, initialized logits and the softmax-cotangent correction
are $O_p(n^{-1/2})$.  Conditional on $R$, $\|R^Ta_0\|_2=\Theta_p(n^{-1/2})$ gives the required Gaussian small-ball
bound for the weight-independent cotangent $a_0$.  Writing the coupled gain cotangent as $q=q_0+e$, the operator
bounds give $\|e\|_2=O_p(n^{-1})$; thresholding at $n^{-4/3}$ proves an $O_p(n^{-1/3})$ sign-flip fraction, not the
previously claimed $O_p(n^{-1/2})$.  For Gaussian normalized inputs,
$\|\hat x\|_\infty=O_p(\sqrt{\log n})$, so bounded $W$ and scaled $R$ operators make the resulting hidden-RMS, logit,
and loss-linearization errors $O_p(\eta n^{-1/6}\sqrt{\log n})$.  Constant gain lr therefore retains the initialized
$\Theta(\eta)$ scales under the prior nondegeneracy premise, with actual loss descent only for sufficiently small
$\eta$.

For $W_T=W_0+\Delta W$, $R_T=R_0+\Delta R$, and $a_T=\operatorname{softmax}(R_TW_Th)-e_y$, the exact difference from
$q_0=W_0^TR_0^Ta_0$ contains $\Delta W^TR_T^Ta_T$ and the corresponding readout and cotangent terms.  The engine's
finite-step operator sizes bound each only at $O_p(n^{-1/2})$, the order of $q_0$ itself.  Low rank does not control
this adaptive projection: a rank-one, bounded-operator $\Delta W$ can cancel $q_0$.  Moreover, entrywise Adam does not
preserve the rank of a batch gradient.  A trained-weight result therefore needs anti-concentration and nonvanishing
weighted-$\ell_1$ alignment for the trained cotangent, not operator-size or rank bounds alone.  The trained-weight and
$R_{ij}=\Theta(n^{-1/2})$ cases remain open.

## 2026-10-15 — Depth-tied capture needs a shared-update cone

Depth tying supplies corresponding syntactic use sites, one shared tensor, and one accumulated update; it does not
make activation values or downstream Jacobian transport identical across depth. A formal nonzero-sum example for the
executed Muon direction shows that summed-gradient descent can coexist with ascent at one use. Per-use capture remains
undetermined pending a repeated-block value/Jacobian transport lemma implying a cone, bounded variation, or a Holder
depth field at the engine-derived residual exponent.

## 2026-10-14 — Executed Sinkhorn copy semantics distinguish exact and regularised columns

The final column normalization has exactly unit column sums at zero epsilon, so its source-constant cotangent vanishes.
At positive epsilon, fixed matrix size permits the proved epsilon-scaled defect reading; growing matrix size retains the
sound whole-gradient or whole-change bound because the theorem does not establish its dimension factors. The Lean rule
model still omits `mix` and `copy_backward` combination semantics.

## 2026-10-14 — Router nondegeneracy is not coordinatewise

For Muon and HyperP, router logits have initialization n^-1/2 and trained scale
max(N^-1/2 k^-1/2, n^-1/2), where n is input width, N is expert count and k is expert granularity. On the joint ray
N = n with fixed k, both terms vanish as n^-1/2; either coordinate axis alone leaves the other term constant. Thus
the engine diagnoses a linearized router activation. Real-gradient validation of the assumed aligned sum remains open.

## 2026-10-14 — Built shares can jump inside the cone

On DeepSeek-V4 / V4.1 (mHC) the built part of a router's or expert's input change grows by (n/L)^(1/2) per block
sweep until a cap where n > L and never moves where n <= L: its fixed point jumps at n = L, so no envelope is it.
`provenance.built_parts` ran 200 sweeps per use there and read shares off the unsettled iterate (exponents like
n^(201/2) L^-101, 33-47 monomials, refused). `solve._sweep` now stops after 4 sweeps that move only the cone's
interior (every axis settled; no convergent stream in the test corpus needed one) and reports it unsettled;
`derive_propagation` reads such a share on each axis alone (exact there) and names it in `joint_optimality_unchecked`.
On granularity that share is finer than master's componentwise reading (which decides a norm's saturation once for all
axes): DeepSeek's expert gate / up get share g^-1/2 (Adam) or g^-1/4 (Muon), not 1, so their init loses some or all of its
granularity factor (n^-1/2 under Adam, g^-1/4 n^-1/2 under Muon, against master's g^-1/2 n^-1/2), as `moe_granularity`
already did.
Open: the share between the axes (the jump itself).

## 2026-10-14 — Normal form without a Cartesian search

Envelope comparison now uses exact arrangement cells and certified fixed-dimensional LPs; the captured DeepSeek-V4 /
Muon case keeps 7 groups after 351 LPs (0.06 s).

## 2026-10-14 — Coupled rules are sampled, not exact

`_couplings` (master's) reads coupled pieces off finite differences on fixed rays; a narrow cone between the samples
where another piece binds would be missed. Its rules are returned as sampled: certificate-checked on the samples
(`solve._verify_sampled_rules`), the gradients evaluated exactly at the returned rules and checked against each ray
solve's recorded evaluation (`_verify_gradients`). A sampled rule whose exact evaluation adds an issue is not returned:
the per-axis product is kept and `Derivation.joint_optimality_unchecked` names it. This supersedes the 2026-10-12
reading that finite-ray reconstruction established coupled rules on every ray.

## 2026-10-14 — Conditional capture alternatives do not change coefficients

The earlier obstruction handling was unsound: its diffuse-law premise was not accepted, yet it removed the capture
contract and changed the lr. A diffuse obstruction is now only a conditional alternative with that premise attached;
the coefficient and contract remain unchanged. Normalised residual capture is unknown until its learned-step scale and
branch-minus-stream difference are modeled exactly.

## 2026-10-14 — Obstructed capture does not determine an lr

A diffuse input law can show that a rank-capped update captures a vanishing population share, contradicting the
capture contract used to size its lr. The engine now reports the parameter's lr as undetermined with the required
correction, rather than publishing the uncorrected coefficient or treating the obstruction as a derivation premise.

## 2026-10-14 — Capture-law sums require a non-cancellation premise

A shared mean in one summand does not by itself survive addition: a co-leading unknown term or another mean-carrying
term can cancel it. Capture-law propagation now reports such sums as unknown; only asymptotically dominated summands
are ignored. Recovering a mean certificate would require a stated non-cancellation premise.

## 2026-10-14 — Shared depth parameters do not inherit per-layer Muon descent

A Muon update for a parameter shared across depth is formed from the sum of the layers' gradients. Descent for that
sum does not imply descent for each layer contribution, which may cancel. The depth capture obligation is therefore
undetermined for structurally depth-tied parameters; the existing conditional common-cone certificate applies only
to independent block parameters.

## 2026-10-14 — Muon capture is proved for rule A; rule B is input dependent

Executed Muon satisfies the proved rule-A and descent bounds. Shipped-path measurements support row-space capture but
show rule B is architecture/input dependent; correlated routing/products and several KDA operations remain unknown.
See `experiments/muon_capture.py` for measurements.

## 2026-10-14 — α = ½ depth-coherence measurements are finite-range evidence

Three-seed measurements through depth 128 do not establish a depth-uniform prefix or
own-channel bound, nor that cross conditions are width-first. They are finite-range empirical evidence only: no slope,
uncertainty, calibrated acceptance criterion, or held-out depths were preregistered. The Lean displacement theorem
remains conditional on both bounds, and `TfWitness.netHalf` does not witness either antecedent or positive stream
displacement. P0.7.4 therefore remains open.

The tenth follow-up of `docs/research/hdepth_one_step.md` asks for ‖Σ_j Q_j‖² ≤ (K0/L) Σ_j D_j², Q_j the init block on
the Adam-moved stream. Not proved for gradient histories, no counterexample. Shipped `deep_transformer` path
(`experiments/attention_coherence.py`; float64, imposed α = ½, Adam, one batch of 8 × 32 tokens, lr 0.003, 1 and 3
steps, three seeds; L ≤ 128 at width 64, ≤ 64 at 128; the engine's decay at lr·wd = 0.1, 3 steps, width 64, L ≤ 64).
L_all counts all attention and MLP writes, L_attn the attention writes:

- **Consistent with the bounds over the measured depths:** the hypotheses of Lean's
  `prenorm_transformer_alpha_half_trained`, the prefix ratio of the
  executed prop channel P in Lean's norm (1.2–2.9 without decay, 0.14–0.34 with it) and the own-change depth sums in
  Lean's shared + local channels (0.11–1.4 without decay, 1.2–1.6 with it); also Q's prefix ratio (1.1–2.9) and, over
  attention writes, L_attn ‖Σ Q_j‖²/Σ D_j² at full depth (0.8–1.6 against 0.7–1.4 with random block signs: cross terms
  O(1), not growing). Replacing every block's map by block 0's grows like L (1.6 → 46–67).
- **Growing at fixed width:** L_attn λ_max(B) (1.8–2.4 → 5.3–5.8 from L = 4 to 128 at width 64), the per-block cross
  coefficient (0.5–1.2 → 5.4–6.3) and the cumulative one of Lean's `prefix_of_cross` (1.4–2.1 → 6.1–6.8, its maximum at
  J = 2–6 in all but one run; 3.1–4.0 at width 128 against 4.4–6.1 at width 64, L = 64). These are finite-width
  fluctuations (≈ √(aL)/J), which are consistent with a width-first interpretation but do not establish it;
  λ_max(B) ≤ K/L also fails by rank at fixed T n (Lean `alpha_half_certificate_depth`).
- **Decay:** the per-block remainder after Q grows like L (L_all² R 8–11 → 208–248; 1.0–1.7 → 30–33 after subtracting
  the exact W_o / W_v decay multiple P²Q) while P's prefix ratio stays flat: the external O(1/L) remainder bound fails
  under the engine's decay, and the remainder adds incoherently.

Lean: under AdamW the displacement follows from P's prefix bound and the own sums (network hypotheses witnessed at
α = ½); both are unproved for gradient histories. The init maps' cross terms vanish in expectation when the history
ignores each block's last init matrix (`prenorm_transformer_alpha_half_sym_prefix`).

## 2026-10-14 — Fixed spatial maps have exact TP execution

Padding, cropping and nearest interpolation act on every coefficient of a Tensor Programs series through the same
fixed coordinate map; nonzero padding is affine and contributes its constant only to the leading coefficient. Exact
TP execution is therefore available, while covariance-aware fluctuation statistics remain open.

## 2026-10-14 — Spatial extent changes are not reshapes

Constant padding inserts values and shifts coordinates; nearest interpolation duplicates coordinates and sums their
gradients. Encoding either as a reshape therefore gave false value-preservation, moment and identity-backward
first-step claims. A dedicated spatial-transform primitive now owns exact execution and extent provenance, while
moment, first-step and Tensor Programs rules reject explicitly pending covariance-aware laws.

## 2026-10-14 — A normalised residual's α = ½ step was infeasible through a stale norm scale

The infeasibility was not the saturating norm bound itself: the LP read a norm input's scale from the previous solve,
so the first solve set W_o / W_down init to L^−½ under a unit-scale belief, and the next solve saturated the norm and
summed Θ(1) per block over depth. A norm's change is min(relative, saturated), now solved exactly as a disjunction; the
nGPT stream with imposed α = ½ derives step init 1, lr L^−½, ε L^−½/n and block lr L^−½/n, ε L^−½/n (the external
ninth follow-up's α = ½ column), with block internals non-lazy-unmet at L^−½ and the transport hypothesis stated. On the
shipped path (three seeds) the own normalised-branch change scales as L^−0.49; lr-linearity failed its preregistered
band at base lr 0.5 in every arm and passed post hoc at 0.05 (1.94–1.98), where depth-independent rates saturate.

## 2026-10-14 — Full-order radial VJPs retain epsilon past diagnostic crossovers

The former radial path used a second-order Taylor expansion, so dense input orders 0, -1/6, -1/3 and -1/2 broke the
radial identity at retained orders. It now expands every contributing combination within `WINDOW`; the identity is
checked at every represented order. A norm-epsilon radial term is always retained in the limit; a crossover beyond
`updates.REACH` is reported only as a practical diagnostic. Growing-dimension L2 remains on the executed path because
its fixed epsilon requires a width-dependent true-sum representation.

## 2026-10-14 — A normaliser's radial identity makes weighted reads of its input exact

**Theory.** A norm f(x) = x / sqrt(ms(x) + eps) (RMS, LayerNorm, L2 over fixed dims) has x . J^T g =
share(x) f(x) . g, share = eps / (ms + eps), pointwise off the normalised axes D. For an input out = sum_c w_c v_c with
weights broadcast along D and S = sum_c w_c != 0: sum_D G . v_c = sum_t (w_t / S) sum_D G . (v_c - v_t) + R / S,
R = sum_D out . G. So mHC's first-block read gates (copies) and a gate before a norm get exactly R / S: zero at eps = 0,
the eps term otherwise.

**Limit** (`Tape._weighted`, norm gradient at the full series). On the base commit (eps = 0, SGD) the first-block read
gate had a step-1 gradient 7e-6 at r^0, and a scalar gate before an RMS norm took a step of 8.8e-3 at r^0, giving its
output a spurious r^-1/2 order; now both are exactly absent at every step. With eps = 1e-2 the first-block gradient
matches finite width (ratio 32) at steps 0 and 1. In later blocks the eps term would lead only beyond r ~ 1e24: it is
dropped beyond `updates.REACH`, like Muon's damping. mHC null tests: 7808 tested / 5800 unresolved become 4752 / 3195;
across the TP tests they rise (271536 to 316520 tested), from the extra orders of full-series gradients.

## 2026-10-14 — K3's step-0 TP rows are a fixed norm eps; the limit's eps handling hinges on a tolerance

The 102 step-0 TP-smaller rows of K3 (residual, Adam) are not an engine exponent error.
- **The executed network agrees with the engine.** `tp_finite_slopes --model kimi_k3_residual --positions 8` (ratios
  1-8, 3 seeds) gives init slopes `o_proj` -0.01, `rms_norm` -0.00 and `mul_1` -0.01, where the limit has r^-1/2.
- **Mechanism.** Each flagged `rms_norm` normalises a `delta_rule` output of init scale n^-1/2 with torch's default eps,
  1.19e-7. As r → ∞ at fixed eps the norm becomes eps-dominated: its output and its Jacobian lose r^1/2. The crossover
  is at r ≈ ms₀ / eps ≈ 4e4.
- **Decomposition.** With the norms' eps ≈ 0 and Adam's off, all 953 rows of the recorded configuration agree. With
  Adam's engine-scale eps back on, 14 TP-smaller rows remain: first-step updates whose init gradient is below the
  training scale (the retained-lower-order damping item, todo P0.5). The other 156 of the 170 come from the norm eps:
  102 directly, 54 through Adam's eps acting on the attenuated gradients.
- **The limit is inconsistent.** Whether it sees a norm's eps is set by `LimitModel.smooth`'s homogeneity probe (rtol
  1e-9), not by a policy. K3's L2 `normalize` (eps 1e-12, the same n^-1/2 input over a fixed dim) passes as degree-0
  and is read eps-free. Adam's and Muon's damping have an explicit reach rule (`updates.REACH`).

Engine change: `Primitive.eps_moment` (norms, the normalised residual, depth reads' keys) and a new
`Derivation.assumed` note every op whose fixed eps outgrows the init scale of the quantity it is added to, naming the
axes. On K3 that is 10 ops along width, and the 4 MoE norms along granularity (the routed output starts at
granularity^-3/2 under the expert-granularity rule). Elsewhere it is the attention-output norm along seq (derivation
golden `attn_norm_unit`: an added `assumed` line), Block AttnRes's norms along depth (their reads are L^-1/2 at init)
and the compression block's latent norms. The rules are unchanged: they hold under the stated `norm eps dominance`, now checked per op.
The notes are not `issues`, whose consumers treat any entry as a failure (`rules_data` provenance, `uniqueness`).

## 2026-10-14 — Frontier TP runs saturate the fill; replica table stale

`tp_frontier_check` reports the fill as a `compare` row. Each position adds columns to the Gaussian bases, so the
replica runs saturate the fill. K3 with a plain residual stream, Adam, two steps: fill 1.0 at the defaults (virtual 8,
P = 32). At P = 8 it is 1.0 / 1.0 / 0.75 at virtual 2 / 8 / 16. The 2026-10-05 replica table ran at virtual 2.

**Order verdicts barely depend on the fill.** At P = 2, two steps, fill 1.0 (virtual 2) against 0.094 (virtual 32;
`tp_frontier_check --model kimi_k3_residual --optimizer adam --steps 2 --positions 2 --virtual 32`):
- K3 residual / Adam: 185 → 179 TP-smaller rows of 1623.
- K3 AttnRes / SGD: 353 → 347 of 1677.

Every row that changes is a step-1 or step-2 gradient or update. They include `wkv_a`'s step-1 gradient (r^-1/2
against the engine's r^0), the one TP-smaller row of the recorded two-step K3 AttnRes / SGD run, read then as "an
init-scale gradient still present". At small fill it agrees, so it was a fill artifact.

**The recorded replica table is stale for other reasons.** At its K3 residual / Adam configuration (one step, virtual 2,
P = 8), `ea4d0a3` reproduces 917 rows, 915 agree. The current code gives 952 rows, 782 agree and 170 TP smaller. A
bisect of `tp_frontier_check` finds two steps:
- 0 → 102 at `267cda0` (2026-10-08, graph equals model). It fixed the trace: SDPA's 1/√head_dim, constant RMSNorm
  gains and LayerNorm had been dropped or run as RMSNorm, so the 2026-10-05 table ran a mis-traced graph. The 102 are
  step-0 rows: 20 forward scales of attention-path outputs (r^-1/2 against r^0) and 82 gradients.
- 102 → 170 at `2dc3e02` (2026-10-10, engine-scale Adam ε in the limit). The 68 are step-1 Adam updates and deltas;
  with `base_eps=None` the current code gives the 102.

Neither is a fill effect (causes: the next entry above). The DeepSeek replicas are not re-measured (todo P0.5). At the replicas' own P,
virtual 16 (K3, P = 8: fill 0.75) costs 6.4 GB; the virtual ≳ 100 a small fill needs was not run.

## 2026-10-14 — Hard use counts cap Muon rank

Muon auto-rank uses the hard number of outer-product terms, not correlation-discounted P_eff. The count multiplies the
axes over which a parameter is broadcast; parameter dimensions match input dimensions from the right, consuming
repeated occurrences.

## 2026-10-14 — CompleteP literal score scaling changes the query/key rules

CompleteP's literal attention score factor $1/N$, with fixed head dimension, changes the engine's query/key rules from
the shared hidden-weight row in Table 1. At $\alpha=1/2$, the engine derives query/key LR
$\min(L^{-1/2},N^{-1})$, epsilon $L^{-1/2}N^{-2}$, decay $\max(L^{1/2},N)$, and query/key-bias LR
$\min(L^{-1/2}N,1)$. At $\alpha=1$, query/key epsilon is $L^{-1}N^{-2}$. These exact symbolic differences are
conditional on the fixture, which cannot yet represent ALiBi's width-varying head table.

## 2026-10-14 — CompleteP and engine differ on α = ½ hidden decay

CompleteP prescribes hidden AdamW lr proportional to L^-½ n^-1 but decay λ proportional to n, so lr·λ is
proportional to L^-½. The engine prescribes weight decay proportional to L^½ n and therefore keeps lr·wd
depth-independent. This is a differing decay desideratum, not an engine bug or a reason to special-case the engine:
CompleteP explicitly chooses no depth correction to λ, whereas the engine's update-radius rule keeps the decay step
commensurate with the learned step. At α = 1 the factors agree.

## 2026-10-14 — Executed AdamW witnesses require positive epsilon

The fixed-head trained-transformer theorem now requires positive Adam epsilon. At zero epsilon, an all-zero gradient
has real-model direction zero but the shipped floating-point optimizer computes `0 / 0`; it is therefore not an
executed-network witness. The constructed positive-epsilon history proves hypothesis satisfiability and nonzero
parameter steps, but no positive transformer-stream displacement.

## 2026-10-13 — Four-step TP depth slopes were a particle artifact and a layer-average transient

(Revised 2026-10-14: numbers from the shipped commands; the fill-law paragraph.)

The negative slopes of 2026-10-12 (`experiments/tp_depth.py`, Adam, steps 4, virtual 8, L = 1..16) are not an engine
error: the executed network has depth order zero. Two measurement effects add up.

- **Particle artifact.** The limit's Gaussian conditioning and Z-dot regressions are fitted in-sample over the
  particles. After four steps at virtual 8 each matrix's bases span 0.75 of its 128 particles (`Trace.fill`, new).
  The spurious part is independent per block: it decorrelates the block contributions and inflates the per-step change,
  most at small L, since block-independent noise averages down along the stream. At L = 4, step 4, `res_attn`:
  0.0437 / 0.0235 / 0.0209 / 0.0219 / 0.0211 at virtual 8 / 32 / 64 / 128 / 256 (fill 0.75 / 0.19 / 0.09 / 0.05 /
  0.02); float64 `GraphModel` + `EngineOptimizer` at the same rules: 0.0205 (r = 64). Virtual-8 slopes over L = 1..16
  match the executed network at step 1 and drift with the fill: `res_attn` -0.03, -0.08, -0.10, -0.13 at steps 1-4.
  Gram ratio κ/2L of the 2L block contributions at L = 16, step 4: 0.07 at virtual 8, 0.375 executed.
  The error is a function of the fill, not of the particle count. `tp_depth --depths 4 --steps 4 --seeds 3` gives the
  step-4 `res_attn` excess over `--finite 16` at the same `--batch`. With fill 0.75-0.78 at batch / virtual 2 / 8,
  4 / 16 and 8 / 32 (128-512 particles), the excess is +109%, +92% and +100%. With fewer columns per particle, batch 2
  at virtual 16 / 32 (fill 0.38 / 0.19), it is +20% and +10%.
- **Layer-average transient.** The statistic is the RMS over layers. A stream whose blocks add coherent changes carries
  the factor √((L+1)(2L+1)/6L²) of the layer positions. Executed `res_mlp` / final-stream change at L = 1, 2, 4, 8, 16,
  32, 256: 1, 0.78, 0.68, 0.63, 0.61, 0.60, 0.59; the factor is 1, 0.79, 0.68, 0.63, 0.60, 0.59, 0.58. The slope is
  -0.19 over L = 1..16 at every step, in the network itself.

Slopes over L = 1..16, step 4, mean ± SD over 3 seeds:

| run | `res_attn` | `res_mlp` | final stream |
|---|---:|---:|---:|
| limit, virtual 8 (reported) | -0.13 ± 0.03 | -0.28 ± 0.03 | -0.10 ± 0.03 |
| limit, virtual 128 (fill 0.05) | -0.06 ± 0.01 | -0.21 ± 0.01 | -0.03 ± 0.01 |
| executed, r = 16 (float64 probe; `--finite 16`: -0.04, -0.19) | -0.04 ± 0.03 | -0.19 ± 0.02 | -0.02 ± 0.02 |

At virtual 128 the limit matches the executed network within 6% at every depth.

`tp_depth --depths 32 64 128 256 --steps 4 --finite 16 --seeds 3` (the shipped executed path, float32) gives slopes
`res_attn` -0.01 / -0.01 and `res_mlp` -0.02 / -0.01 (layer mean / last layer). Their two-sided permutation p-values
(depth labels permuted within each seed) are 0.28 / 0.56 and 0.085 / 0.32; no shown tensor has p < 0.08. Over
L = 1..16 the same test fires on `res_mlp`'s layer mean (-0.19, p = 1e-4, its floor) and not on its last layer
(-0.02, p = 0.40). The float64 probe gives the same slopes at steps 1-4. The κ values come from that probe, not from
the experiment. Block contributions stay coherent (κ/2L → 0.35 by L = 64), as the stated "depth coherence policy"
assumes for own changes. No engine rule or stated assumption changes.

`experiments/tp_depth.py` now prints the fill and a last-layer (fixed relative depth) reading. It adds within-seed
permutation p-values against the engine's exponent and `--finite R` for the executed network.

Open:
- The calculator reports its in-sample error (`Trace.fill`, a `compare` row); it does not correct or bound it.
- `res_attn`'s small-L shape in the executed network (up from L = 1 to 2, down to 16, flat from 32) is described, not
  derived.
- Checked only Adam at base lr 0.02 with the engine's ε (ε-dominated here: updates ~7% of a sign step), for four steps.
- Frontier replica runs saturate the fill (findings 2026-10-14 'Frontier TP runs saturate the fill; replica table
  stale').

## 2026-10-13 — Expert granularity moves routed-expert initialization

Adding expert granularity changes routed input initialization by g^-1/2 and routed output initialization by g^1/2,
where g is expert granularity; RoPE changes no exponent. The corrected replicas' derived rows were regenerated, while
preregistered rows remain unchanged.

## 2026-10-13 — Imposed scales respect additive forward maxima

An imposed op scale constrains the maximum over its marked input's forward alternatives. A negative initialization
exponent on one additive branch is valid when another branch remains at exponent zero; an alternative that raises the
maximum conflicts. Normalised-residual learned-step initialization remains unresolved (P0.1).

## 2026-10-13 — Fixed-dominant damping needs distinct response data

The fixed-dominant damping regime cannot overwrite a learning-rate exponent solved from co-scaled response data. Its
own stationary mean-response and integrated-covariance exponents must satisfy the same two matching equations; absent
or incompatible data are undetermined, including through public parameterization.

## 2026-10-13 — Fixed-filter transfer requires two response scalings

Centring certifies only zero stationary bias; it does not determine a fixed filter's response or noise scaling. Given
user-stated stationary mean-response exponent `r`, integrated-covariance exponent `c` and `h = batch / tokens`, a
scalar learning-rate rule exists only when `2r - c = h`, and then has exponent `h - r`. Missing or incompatible data
are undetermined. This matching is conditional on the unverified external analysis in `adam_clock_rule.md`.

## 2026-10-13 — The public bisection reproduces both engine depth-rule arms

`python -m experiments.prenorm_depth_alpha --external-bisection --n 64 --seeds 8` runs the shipped `GraphModel` /
`EngineOptimizer` public-Graph reproduction of an external, unverified one-step width-first calculation with seeds
0--7. The external theorem and text are unavailable in this checkout. Its pooled main table is:

| L | 64 | 256 | 1024 |
|---:|---:|---:|---:|
| pre | 1.080 | 1.118 | 1.239 |
| post | 1.204 | 3.975 | 17.226 |

At L=256 the same command reports post κ for each named arm: external 3.975, final norm 3.853, softplus 3.549,
RMS ε=1e-12 4.163, frozen head 3.975, Adam ε=1e-12 4.440, mean-of-ratios pooling 3.955, a=0.5 10.635,
b=0.5 4.256, gain rate 0.5L^-1/2 1.065, embedding rate 0.25 3.543, and β2=0.9 3.975. The engine α=1/2
arm (depth-independent init) gives 1.022; the default derivation, which folds the imposed residual scale into an α=1
network, gives 11.750. Thus the shipped engine's α=1/2 rules and the external boundary-rate bisection agree on the
finite-depth effect of scaling the learned gain; this does not establish a depth-uniform bound.

## 2026-10-13 — An imposed α = ½ residual scale derives an α = 1 network unless init is depth-independent

`deep_transformer(branch_scale=Mono.of(depth="-1/2"))` derived under Adam with `Assumptions()` keeps the L^−½ multiplier
and also gives W_o / W_down init L^−½ n^−½, so each branch adds L^−1. Its rates (W_q n^−1, W_o L^−½ n^−1, gains 1) are the α = 1 rules
in a folded storage. With `init_independent_of=("depth",)` the branch adds L^−½ and the rates are W_q / W_o / W_up / W_down L^−½ n^−1,
gains L^−½: the CompleteP paper's α = ½ column and the external one-step boundary rates
(`docs/research/hdepth_one_step.md`, fifth follow-up). The `deep_alpha_half` golden section and the external G0
counterexample, which was posed on its rates, are therefore about α = 1, not the engine's α = ½ rule.

## 2026-10-12 — Activation correlation quadrature must scale with the feature RMS

A fixed integration window truncates the Gaussian mass when an activation's input RMS is large. Dimensionless
quadrature around declared activation kinks restores the large-scale ReLU correlation to its arc-cosine value. The
correction moves unit-scaling constants and consequently the execution golden; that golden remains for regeneration
on the reference Windows machine.

## 2026-10-12 — Optimizer response, not covariance, controls normalised updates

The general coherence object applies the parameter's actual, history-dependent optimizer transform after summing all
uses, retains the input intercept, and averages over explicit conditional states. Covariance overlap gives the same
reading only for conditionally Gaussian coordinates (up to `2/pi` for a sign step at zero epsilon). Nonlinear
RMS-normalised inputs can have coherent covariance but incoherent sign action, correcting the finding below.

## 2026-10-12 — Conditional squared coherence, not unconditional covariance, controls first-step Adam

Conditioning on the input Gram matrix and head-local state leaves a spherical input orientation under HL. The exact
rotation second moment contains the average conditional overlap `E[χ²/ω]`; it cannot be replaced by the square of
an unconditional overlap. A centred residual can therefore have zero unconditional covariance while retaining a
positive coherent `n²` term. Effective-use probes now average `γ²/(S_qq w)` before inversion.

HL limits this conclusion to downstream computations that read the inputs only through isotropic Gaussian
projections and their Gram matrix. The external attention write-up also incorrectly claimed residual small-ball
verification without restricting the target: choosing the target equal to the prediction makes either stated
residual identically zero. The value theorem and all seven attention coefficients therefore remain open pending an
explicit nondegenerate target/residual hypothesis and the score/upstream branch bounds.

## 2026-10-12 — Composite transforms require one memory clock

Every stateful component advanced with a composite transform's shared betas must declare the same memory class.
Grafting therefore rejects mismatched norm and direction clocks, and actual-RMS normalisation rejects a stateful inner
transform unless that inner transform is fixed too; reporting only one component would silently misstate execution.

## 2026-10-12 — Optimizer memory is transform configuration

The beta clocks and their response assumptions are properties of the executed optimizer recurrence. The transform is
therefore their sole configuration source: training scales cannot override memory, and parameterization and execution
read the same configured transform. Adam supports slow, hybrid and fixed recurrences; SGD supports slow and fixed;
post-filter normalisers are fixed only.

## 2026-10-12 — Batch / duration transfer depends on transform memory and response

External follow-up, implemented but not empirically verified (`docs/research/adam_clock_rule.md`): optimizer memory is
slow, hybrid or fixed per parameter group, with separate beta1/beta2 clocks, and slow-memory lr/decay follow the
transform's declared output homogeneity. Adam's slow and post-filter normalisers' fixed defaults are unchanged.
Fixed-memory factors require the transform's own centred stationary response, integrated covariance and nonzero
susceptibility; sign response can vanish. Lion direct-gradient, rotating-frame and sphere-retraction terms remain
undetermined where no such response is stated.

## 2026-10-12 — Learned-gain coherence across measured depths

Measured with `python -m experiments.prenorm_depth_alpha` (float64 CPU, three seeds). The experiment executes
`prenorm_mlp_stack(..., gain=True)` through `GraphModel` and `EngineOptimizer`. `engine` uses every engine-derived Adam
coefficient; `scaled` multiplies only the gain rate by L^-alpha; `frozen` freezes only gains. `pre` evaluates propagated
changes at pre-step parameters and `post` at post-step parameters. Each cell is κ(L=16)±seed SD / κ(L=256)±seed SD /
the log-log slope±regression SE fitted over L=16,32,64,128,256 / κ(L=128)/κ(L=16), all at n=128.

| step | channel | alpha | frozen | engine | scaled |
|---:|---|---:|---|---|---|
| 1 | pre | 0.5 | 1.130±0.026 / 1.183±0.055 / 0.008±0.014 / 1.00 | 1.129±0.026 / 1.194±0.053 / 0.010±0.015 / 1.00 | 1.130±0.026 / 1.184±0.055 / 0.008±0.014 / 1.00 |
| 1 | post | 0.5 | 1.058±0.038 / 1.075±0.031 / -0.004±0.018 / 0.98 | 1.038±0.067 / 1.016±0.031 / -0.022±0.024 / 0.95 | 1.047±0.044 / 1.070±0.030 / -0.003±0.019 / 0.99 |
| 1 | pre | 0.75 | 1.074±0.113 / 1.010±0.118 / -0.024±0.024 / 0.99 | 1.067±0.098 / 1.012±0.113 / -0.024±0.022 / 0.99 | 1.072±0.110 / 1.010±0.118 / -0.024±0.024 / 0.99 |
| 1 | post | 0.75 | 1.019±0.114 / 1.330±0.158 / 0.074±0.049 / 1.15 | 1.185±0.027 / 2.396±0.244 / 0.235±0.053 / 1.48 | 1.032±0.099 / 1.343±0.158 / 0.072±0.050 / 1.15 |
| 1 | pre | 1 | 1.007±0.112 / 1.014±0.186 / 0.005±0.023 / 1.10 | 0.999±0.108 / 1.008±0.180 / 0.005±0.022 / 1.10 | 1.006±0.112 / 1.014±0.186 / 0.006±0.023 / 1.10 |
| 1 | post | 1 | 1.135±0.053 / 6.557±1.195 / 0.603±0.062 / 3.01 | 1.391±0.097 / 12.748±3.084 / 0.782±0.051 / 4.44 | 1.160±0.038 / 6.595±1.205 / 0.597±0.062 / 2.97 |
| 2 | pre | 0.5 | 0.997±0.096 / 0.970±0.209 / 0.006±0.022 / 1.06 | 1.084±0.024 / 1.001±0.182 / -0.008±0.029 / 1.07 | 1.017±0.095 / 0.968±0.208 / -0.001±0.022 / 1.04 |
| 2 | post | 0.5 | 1.026±0.085 / 1.000±0.196 / 0.005±0.021 / 1.07 | 1.166±0.070 / 1.145±0.143 / 0.008±0.029 / 1.13 | 1.061±0.075 / 1.002±0.192 / -0.006±0.020 / 1.05 |
| 2 | pre | 0.75 | 1.060±0.089 / 1.431±0.104 / 0.114±0.011 / 1.32 | 1.234±0.067 / 2.369±0.215 / 0.248±0.024 / 1.82 | 1.090±0.081 / 1.443±0.101 / 0.106±0.011 / 1.30 |
| 2 | post | 0.75 | 1.245±0.042 / 2.168±0.140 / 0.207±0.013 / 1.62 | 1.505±0.164 / 4.422±0.717 / 0.401±0.024 / 2.51 | 1.302±0.027 / 2.198±0.147 / 0.196±0.013 / 1.58 |
| 2 | pre | 1 | 1.483±0.048 / 8.281±1.466 / 0.639±0.042 / 3.57 | 1.769±0.228 / 14.702±3.531 / 0.780±0.025 / 5.06 | 1.521±0.059 / 8.323±1.477 / 0.631±0.041 / 3.52 |
| 2 | post | 1 | 2.132±0.109 / 18.782±3.809 / 0.805±0.032 / 5.26 | 2.299±0.426 / 24.222±6.059 / 0.862±0.019 / 6.14 | 2.183±0.174 / 18.866±3.838 / 0.797±0.031 / 5.18 |

At step 2 and alpha=1/2, every L=128/L=16 ratio is 1.04--1.13; at alpha=3/4 and the derived alpha=1 control, every arm's post channel increased. L=256 exceeds n=128, so the L=128/L=16 column isolates the L<=n portion. These measurements determine neither asymptotic boundedness nor which channel corresponds to the external theorem's parameterisation.

## 2026-10-12 — Damped first steps: review correction

At fixed step, the second-moment exponent is the largest observed gradient exponent, subject to momentum
non-cancellation. Attention/qk-norm measurements support only the checked eps-dominated configurations; tied `k_norm`
and V4 remain unresolved. Run `python experiments/damping_regime.py --case CASE`.

The criteria were recorded after the results and are therefore descriptive, not preregistered confirmation.

## 2026-10-12 — External one-step support for the full untied PROP channel

The external, unverified calculation in `docs/research/hdepth_one_step.md` proves, width first, that the full propagated
channel dB_l,P of untied blocks has depth-uniform kappa at one step, with a learning-rate-dependent constant. The grown-B
piece alone may be Theta(L)-coherent, but grown pieces are O(c²), so they change the constant rather than the exponent;
the coherent/private provenance split proposed below is therefore unnecessary for the one-step exponent. This supports,
but does not derive, the engine's stated whole-PROP independent policy. Multistep training and a joint width-depth ray
remain open, as do the failed preregistered null and coherence for momentum, decay, and stale state.

## 2026-10-12 — Depth coherence validation rejects the unsplit channel model

At the tested settings, own and local sums scale coherently, while the init-Jacobian propagated component scales
independently and tied propagation is aligned. The grown propagated component becomes coherent, invalidating the
unsplit PROP prediction in 3/24 P3 and 11/24 P4 cells. P1/P2 fail their preregistered small-N block-sign null; recognizing
that null's defect after the run does not make those registered tests pass. Therefore P0.7.4 remains open for a
prospectively specified replacement null and a coherent/private provenance split. The graph structurally derives only
the tied/untied selector; its whole-channel readings are a stated coherence policy. Current-gradient pairing does not
derive coherence for momentum, decoupled decay, or stale optimizer histories. See `experiments/depth_coherence.py`,
`tensor_engine/assumptions.py`, and todo P0.7.4.

## 2026-10-12 — Scales are piecewise monomials

Exponent algebra is exact over nonnegative scaling rays, but per-axis solves do not identify coupled optima: coupled rules are sampled (2026-10-14 'Coupled rules are sampled, not exact'). Evaluation reports non-settling fixed points and excessive envelope complexity instead of deriving propagation from them.

## 2026-10-12 — Batch / duration rules depend on the optimizer's memory class; fixed-β transforms need a response law

External, unverified (`docs/research/adam_clock_rule.md`, follow-up). With fixed betas the limit drift is the
stationary update law, not set by the gradient mean and covariance: a zero-mean asymmetric token law gives a strictly
negative mean Adam update at (0.9, 0.95) where a symmetric law with equal moments gives zero. The engine keeps β fixed
for transforms normalised after their momentum filter (Muon, Lion, sign), so their batch / duration factors rest on
each transform's stationary averaged response and integrated covariance, not yet derived; Adam's horizon-scaled
betas are the slow class. Fixed β1 with 1 − β2 ∝ B/D (hybrid) gives Adam's weak-force factors from the gradient
mean and covariance alone. The force regime is a task / trajectory statistic, not predictable from structure or the
initial gradient law. Todo P0.10.6.

## 2026-10-12 — Adam's batch / duration rule is a two-moment normalisation with three regimes

External; neither derivation nor checks reproduced here (`docs/research/adam_clock_rule.md`). An exact AdamW change of
variables with separate first- and second-moment scales gives lr, ε and decay exponents, conditional on convergence of
the normalised force, noise and second-moment forcing (plus tightness, well-posedness, an identified minimum). Examples:
weak force gives the engine's factors, coherent drift lr ∝ √B/D, a signal denominator lr ∝ B/D. Source claims: no
scalar batch correction matches moving v across coordinates; a fixed number of post-transition relaxation times cannot
forget an early drift phase. Todo P0.10.6 carries these conditions as stated assumptions of a general rule.

## 2026-10-12 — SDE factors fix noise and memory clocks, not the mean force

External, unverified (the rescaled-force claim is restated in `docs/research/adam_clock_rule.md`): Adam's SDE factors fix the noise, EMA and decay clocks
but leave a rescaled force √D·G. Counterexamples show fixed-task duration transfer of base constants can fail; a
further D^−½ rate scaling gives an ODE limit on the analysed constant domain. Sufficient for process transfer: convergence of the rescaled drift
and the effective batch covariance; for optimal-constant transfer, in addition uniform objective / argmin control. `ISO_HORIZON` narrowed; shipped-path validation remains open.

## 2026-10-12 — SGD adapter onset and fixed-beta transfer: descriptive measurements

Shipped `GraphModel` / `EngineOptimizer` path, three seeds, uncalibrated (no inference is claimed):
- SGD adapter onset (lr 0.5, first step whose first residual-block RMS change exceeds 0.25) at widths 64-1024:
  7/8/9/10/11, 6/7/9/10/12 and 6/8/9/11/11 steps. Per-width early-growth medians fall from 1.72 to 1.54. Width is not
  an exchangeable treatment, so whether onset grows with width needs a null model for the width-dependent
  crossing-time distribution.
- Fixed beta (Muon, width 16, coupled decay, 12 seed pairs): energy ratio 0.680 for batch 4 to 16 and 1.054 for
  duration 512 to 2048 tokens; the old rule 1 - beta ∝ B/D gives 0.187 and 4.93. Calibrating the shipped detector and a
  prospectively fixed margin remain open.

## 2026-10-12 — The AttnRes later-step detector lacks a power control

The proposed detector-fire check added a constant to already measured errors, so its zero-variance contrast was true
by construction rather than measured through the model. It has been removed. The later-step result has no control that
injects a known violation into the executed graph at steps 5/20/50, so neither the raw counts nor the paired-null
harness establish the detector's power at those operating points.

## 2026-10-12 — Four-step TP residuals scale with depth

For `run("adam", None, [1, 2, 4, 8, 16], steps=4, virtual=8, sample=32)`, the engine predicts depth slope 0.
Seeds 0, 1, and 2 measured `res_attn` slopes -0.142, -0.089, and -0.156 and `res_mlp` slopes -0.300, -0.252,
and -0.300. The persistent negative slopes need an explanation before this experiment can validate the prediction.

## 2026-10-12 — Attention logits: nondegeneracy belongs to the trained scale; at init it really conflicts with non-laziness

For growing head dimension, unit-scale initialization conflicts with non-laziness; redefining nondegeneracy as
`max(init, per-step change) = Theta(1)` makes muP feasible under aligned-change theory. Under the engine's
aligned-change assumption, the symbolic exponent is zero; finite-step Adam evidence has not established that regime.
Measured logit-change width slopes (`python -m experiments.attention_desiderata`, defaults: 4 steps, ratios 1-64,
3 seeds) sit near 0 for SGD and Muon and clearly below 0 for Adam; no calibrated acceptance test exists, so these are
observations, not confirmations, for every optimizer.
Unit-init scores make the stream lazy. Growing-head collapse remains outside the desideratum.

## 2026-10-12 — Fixed-rank zero-init onset

`onset.orders` predicts fixed-step transient orders under a stated steady-state propagation-share approximation;
only its structural-zero onset is exact. TP checks match every parameter and non-stream step row for the minimal LoRA
graph. The preregistered finite-width test (`prereg/pr9-onset` at `230dd558`) failed for
Adam/Muon changes at steps 2–4; the preregistered init-logits null was also mistakenly 0 rather than -1/2. Separately
labelled post-hoc two-term fits support a step-2 leading term beside an n^-1/2 transient. Open: derive propagation
shares and the logarithmic linearisation's λ, support traced presets, and formalise the structural claim.

## 2026-10-12 — Batch Adam cancellation is a width-limit prediction, not a finite-width property

Adam feature positivity is false for a general batch. For the six inputs `(1,1)`, `(-1,-1)`, `(2,2)`, `(-2,-2)`,
`(1,-1)`, `(-1,1)` with targets `1`, `-1`, `-1/2`, `1/2`, `1`, `-1`, the identity
`φ(x) - φ(-x) = x` makes the population input-row gradient parallel to `(1,-1)` for ReLU, exact GELU and SiLU.
Thus the population first-step update is exactly orthogonal to the tested input `(1,1)`, whose mean-loss derivative is
`-1/6`. Whether this cancellation holds at every step of the predicted width-limit recursion is an open conjecture.
Executed finite-width `EngineOptimizer` updates had a nonzero tested-feature residual and order-one parameter movement.
Over widths 512, 2,048, 8,192 and 32,768 on independent seeds, the log-log fitted slopes of the tested-feature residual
were -1.132 (ReLU), -1.146 (GELU), and -1.151 (SiLU), while the control slopes were 0.0031, 0.0030, and 0.0026. The fit
was not null-calibrated, so it establishes neither a rate comparison nor the every-step invariant.

A sufficient boundary for a batch positivity statement is an isolating direction `u` with
`u · x_b0 > 0` and `u · x_b < 0` for all other examples (linearly independent inputs suffice), together with a
nonzero first loss derivative for the isolated example. This condition is not needed when the batch has one example.

## 2026-10-11 — Stacked transforms use block geometry; clipping follows retained score coordinates

For a full-rank orthogonalized r x c update, squared RMS is min(r,c)/(rc) = 1/max(r,c). UnitRMS therefore uses
gamma sqrt(max(r,c)) on each independent transform domain. A per-head stack is a collection of those domains, not one
matrix with the head count folded into its rows; the shipped optimizer already split the blocks correctly. A direct
executor conformance test rejects the flattened scale.

ScoreClip may scale a score independently by coordinate when a parameter's independent output slices retain those
coordinates through a size-preserving reshape. An expanded coordinate is only a copy and is not independently
scalable. Thus, for an MLA-style key concatenating per-head NoPE features with a shared expanded RoPE feature, the
flattened per-head query projection takes the full clipping factor while the shared key remains unchanged. This is a
consequence of homogeneous graph structure, with no architecture or parameter-name case.

## 2026-10-11 — The AttnRes later-step counts are uncalibrated

The later-step AttnRes slopes below reused the initialization tolerance without measuring its null at steps 5/20/50.
They therefore do not establish an optimizer-dependent effect, and the 41/40/29 counts are descriptive raw results,
not calibrated detections. A paired three-seed harness now compares the no-multiplier graph with the same graph using
the engine-derived depth multiplier at each optimizer and step, subtracting the matched finite-depth bias and using a
95% paired t interval; an injected +1 exponent checks that every detector can fire. The full CPU run did not complete
within the available budget, so the result remains explicitly uncalibrated and open.

## 2026-10-11 — AttnRes depth drift is optimizer-dependent, not solely an init transient

The shipped `GraphModel` K3 DepthMix conformance case measured the individual updates at training steps 5, 20 and
50 on CPU at depths 2/4/8 (three seeds, deterministic fresh batches, batch 4 × 16 positions). The existing calibrated
conformance threshold is |slope − prediction| > 0.3; the engine predicts depth exponent 0.

| optimizer | step 5 | step 20 | step 50 |
|---|---:|---:|---:|
| Adam | 41 / 41 whitelisted changes off, +0.34..+1.16 | 40 / 41, +0.41..+0.99 | 29 / 41, +0.31..+0.77 |
| Muon | 41 / 41, +0.46..+1.17 | 41 / 41, +0.60..+1.25 | 41 / 41, +0.43..+1.06 |

Adam approaches conformance only partially; Muon clears none. Thus the old “init transient” explanation is rejected.
Twelve Adam checks clear by step 50, but none can be removed from the shared whitelist because every one remains off
under Muon at the same operating point. Deriving the optimizer-dependent trained-depth change remains open; no engine
rule was changed from these measurements.

## 2026-10-11 — TP adapter steps and unsupported dynamics

Scale-aware Adam damping makes the checked zero-init adapter steps eps-dominated. Asymmetric TP null resolution remains
uncalibrated at practical particle counts; sphere dynamics remain unsupported.

## 2026-10-11 — Adam's linear response has a scale absent from the sign regime

For the Gaussian positions model, the unbounded response G/ε has action second moment
`(S_qq w + 2 γ²)/ε²`. Substituting `γ² = S_qq w/P_eff` isolates a relative coherent term of `1/P_eff`, but leaves
the overall `w/ε²` factor. Unlike the sign response, this quantity is not invariant under independently rescaling the
gradient or ε. The linear theorem therefore does not by itself verify the bounded/sign transform exponent. The shipped
Adam rule assigns ε the gradient exponent, making `w/ε²` exponent zero; rescaling tests cover A, g and ε separately
and check that conditional cancellation.

## 2026-10-11 — Fixed-count reductions require verified physical axis roles

Fixed-count reductions require verified physical axis roles; growing counts, unsupported output dimensions, and
covariance-dependent statistics reject explicitly.

## 2026-10-10 — Post-filter normalisation requires fixed momentum for SDE transfer

Let δ = 1 − β. For iid gradient noise, a momentum filter followed by a degree-zero normalisation produces unit-size
directions whose correlation sum is Θ(δ^-1). Over N = D/B steps their injected variance is therefore
Θ(η²N/δ). The generic normalising-transform rules η² ∝ B/D and δ ∝ B/D make this variance grow like D/B rather
than converge to the intended diffusion: a correlation block has Θ(δ^-1) steps and its displacement does not vanish.
There is no small-step limit in that joint regime. With β fixed, the correlation sum is constant and the existing
η ∝ √(B/D), coupled weight decay ∝ √(B/D), decoupled decay ∝ B/D and ε ∝ B^-1/2 factors remain valid.

The calculus exposes post-filter normalisation across transforms and manifolds. Orthogonal, Lion/sign, balanced,
actual-RMS and normalised-sphere updates state the fixed-β assumption; parameterisation emits no batch/duration factor
for their momentum. Unnormalised assignment branches remain on the ordinary EMA rule.

**Validation: open.** A shipped-path finite-horizon regression rejects executed old-rule (1 − β ∝ B/D) runs, but
has no calibrated rate, and a held-out fixed-β batch check exceeded its factor-two tolerance. Calibrated
transfer validation (a justified shared-reference null) remains open.

## 2026-10-10 — Fixed-axis selections also require sparse first-step statistics

Selecting one of three coordinates gives executor input-gradient RMS `1/sqrt(3)`, not the incoming RMS 1.
First-step coefficients now reject reshape selections by op name, including fixed-axis unbind and indexing.

## 2026-10-10 — Growing-axis selection requires sparse backward rules

Selecting one coordinate with `unbind` gives input-gradient RMS `width^-1/2`, while the reshape
backward rule preserves the incoming exponent. Growing-axis unbind now rejects before graph construction;
position indexing also rejects growing axes. Fixed-axis unbind and fixed-fraction feature slices remain supported.

## 2026-10-10 — Constant folding must inspect keyword dependencies

Generated-position `torch.le(positions, other=ids)` was frozen to the trace inputs because dependency
classification inspected only positional operands. Buffer comparisons also bypassed rejection through the
generic constant-folding path. Dependency checks now include nested positional and keyword arguments; runtime comparisons reject.

## 2026-10-10 — Batch-position L2 requires reduction-size rules

Batch-position L2 rejects because the IR lacks reduction-size rules. Feature L2 scaling is tested;
batch-position RMS/LayerNorm execution is supported, but constant prediction and first-step coefficients reject.

## 2026-10-10 — Cross-build selectors and batch-position feature axes

The base graph check cannot detect a selector frozen from a build's configuration: `unbind(-1)[width // 2]`
selected feature 4 at width 16 instead of feature 8. Tuple slices now validate dimensions and selectors across
builds; unbind also validates resolved negative selectors. Varying unbind selection remains unsupported.
Batch-position normalization now preserves feature axes and gain broadcasting; BatchNorm2d uses its channel axis.

## 2026-10-10 — Aggregate Adam pairing does not imply a tested-use action

The damped first-step identity controls the aggregate pairing of a gradient with its Adam direction, but not the
direction's action on a particular input.  Already in two coordinates, gradient `(a, -a)` has a strictly positive
pairing while its Adam direction annihilates tested input `(1, 1)`.  A useful lower bound therefore needs the actual
joint law: the Gaussian positions model supplies one through its regression covariance, while attention requires a
stated, measured tested-use noncancellation margin.  In the independent-Gaussian equal-signal model its exact second
moment is `n(1 - 2/(pi P_eff)) + (2/pi)n^2/P_eff`, uniformly comparable to the rule's diluted prediction
`n + n^2/P_eff`.  The shipped diagnostic measures action relative to that prediction and rejects invalid or zero
scales rather than silently treating them as evidence.

## 2026-10-10 — The engine fixes decay horizon; equivalence to final-loss-optimal decay is unproved

Power Lines defines $\tau_{PL}=B/(\eta\lambda D)$ (`eq:tepoch`, `lam:103-117`) and fits
$\tau_{PL,opt}=1.084(D/N)^{-0.527}$ for final validation loss (`eq:tepoch_scaling`, `lam:129-132`; fit values
`app:203-204`). Its $\eta$ is transferred from a $\mu$P proxy; $\lambda$ is swept at selected cells, while remaining
runs use the fitted law (`lim:34-42`, `app:246-257`, `cbs:148-151`, `tables/tab_train_steps:7-9`). The EMA
interpretation is explicitly conceptual (`lim:5-12`).

**Proven coefficient invariant.** In the engine's noise regime, $K=D/B$ steps and per-step injected variance
$q=(\eta\sigma/s)^2$ satisfy $Kq=O(1)$. Its decay rule imposes $\eta\lambda/q=O(1)$. Hence

$$q\propto B/D,\qquad \eta\lambda\propto B/D,\qquad
  \tau_{PL}=\frac{B}{\eta\lambda D}=O(1).$$

Thus the shipped coefficients predict $\lambda\propto D^{-1}$ at fixed $N,B,\eta$ and
$\tau_{PL}\propto N^0$ at fixed $D$ after width/depth parameterization. Power Lines instead fits
$\lambda_{opt}\propto D^{-0.473}$ and $\tau_{PL,opt}\propto N^{0.527}$. At fixed batch and unchanged
gradient/normalizer, the accumulated drift $K\eta g/s$ can still grow as $\sqrt D$: fixed noise and decay horizons do
not prove preservation of the loss process or of the final-loss optimum.

**Open assumption and validation.** Transferring an optimal decay constant additionally requires that horizon
rescaling preserve the relevant dimensionless loss/update process and make fixed decay horizon equivalent to
final-loss-optimal decay. Neither the engine derivation nor Power Lines establishes that equivalence. Arm D should
fit $\eta\lambda_{opt}$ versus $D$ after held-out $\lambda$ sweeps (including an $\eta/2$ split check); arm N should
repeat across widths at fixed depth and $D$, recording actual parameter counts. Use three seeds and calibrated slope
uncertainty.

## 2026-10-10 — HDEPTH shared-control correction

The October 9 tied-control claim was incorrect: identical initial blocks were cloned and trained independently,
while the returned executor kept unrelated block weights. The corrected control preserves shared tensors, sums
all block-use gradients and updates one Adam state per parameter. Its gradients, moments, snapshots and loss match
`GraphModel` / `EngineOptimizer` over three steps. The paired-null smoke test shows a positive mean difference
against seed-matched independent blocks and greater maximized training κ for the shared control. It does not
measure false-positive rates or establish held-out control detection. The control retains the untied harness's
coefficients to isolate sharing; stable tied-network parameterization and asymptotic HDEPTH remain open.

## 2026-10-10 — Finite and limit TP runs share engine-scale damping

`LimitModel` now shares finite training's engine-scale `BASE_EPS=1`; convergence passes it explicitly to both paths.
The previous limit default (`1e-12`) compared different damping regimes. The `unit_scores` regression checks the ten
delayed update/delta rows and the disappearing damping diagnostic, including W_k and step-two recovery. Both tied-head
checks now expose a `k_norm` first update of `r^-1/2` against the engine's `r^0`; their readout orders still agree. Structural
onset still covers only exactly absent initial gradients; retained lower-order gradients require separate analysis.

## 2026-10-10 — Delta-rule contradiction requires a certified executed gap

No shipped activation certifies a contraction gap under the float32 executor: every shipped decay gate with growing
memory yields the explicit unresolved-assumption diagnostic. The contradiction flag fires only for a gate whose
primitive rule certifies a gap for the executed dtype. A test-local activation capped at 0.5 exercises that flag via
the activation registry, directly and through value-preserving ops. Certifying a shipped gate remains open in P0.7.5;
the earlier consistency finding is conditional on this certificate.

## 2026-10-10 — The reflected smooth-readout bracket is SGD-specific

The all-lr readout bracket B(c) = E[F'(s)F'(s − cF'(s)u)] (SiLU, exact GELU) describes the SGD readout step. Adam
shifts by its normalized first-step direction, not by cF'(s)u, so a bound on B does not certify the GELU/Adam target.
The tempting conditional bound (F'(s+a) + F'(s−a))/2 ≥ 1/2 is false for both activations; quadrature suggests B > 0
with limit 1/4 (unproved).

## 2026-10-09 — Paired-null small-width search audit

The Adam update formula matches `EngineOptimizer` on prescribed gradients. The search obtains initialization,
multipliers, residual scaling, learning rates and epsilon from `derive` / `parameterize`; its untied gradients,
moments and snapshots match the executor. Separate recurrence fixtures cover nonlinear ReLU gate crossings.
Held-out optimized observations are compared with seed-matched nulls as a smoke test, without a null-derived
threshold. The tied-control correction and limits of this evidence are recorded above; a larger search result
has not been retained or independently verified.

## 2026-10-09 — A positions-derived update-rank cap is per parameter use

The `POSITIONS_RANK` sentinel denotes the effective positions of the parameter's current use, not a literal rank.
Depth-read query updates now resolve it before computing flat-update gains, as linear contractions and the executable
Lean rule model already did; this matters when a query's effective positions grow.

## 2026-10-09 — TP Adam checks now exercise engine-scaled damping

Adam's damping regime is set by epsilon relative to finite-width gradient noise, not by epsilon being merely positive.
The `unit_scores` probe (`steps=2`, `virtual=16`, `sample=64`) retains a lower-order W_q/W_k gradient rather than an
exact structural zero. With `base_eps=1e-12`, W_q's first update is `r^-3/2` and agrees with the engine. With
`base_eps=1`, it is `r^-2`, is TP smaller, and reaches the engine's `r^-3/2` order at step 2; eleven verdict rows change.
The structural Adam assumption therefore covers only gradients proved exactly absent. Deriving when asymptotically
vanishing lower-order gradients require damping remains open; the TP limit does not model their finite-width noise.

## 2026-10-09 — Float saturation defeats bounded decay's ideal contraction

Although `exp(-5 sigmoid(x))` is strictly below one over the reals, the shipped float32 executor returns exactly one
at `x = -20`. An unerased scan of ones therefore grows from 16 to 64 at those sequence lengths. A primitive may
establish a contraction gap only for its executed range; absent such a bound, growing delta-rule memory remains an
explicit unresolved assumption. Structural contraction facts pass through primitive-declared identity activations
and reshapes.

## 2026-10-09 — Contracting decay conflicts with growing delta-rule memory

The delta-rule rule treats its declared memory as the effective number of retained positions. Conformance showed that
a decay gate bounded away from one instead keeps this memory fixed, so a graph declaring both cannot match any derived
scaling. The engine now reports that structural contradiction while accepting the gated fixed-memory and ungated
growing-memory replicas.

## 2026-10-09 — MSSP Regime III's router rules require its growing active count

With $M,K,N,N_e \asymp N$, the engine matches Table 1's Regime III router width exponents: init −½, SGD LR 0, Adam
LR −1, epsilon −1 (fixed depth). The earlier SGD/epsilon mismatches were differing assumptions: fixed $K$ gives −½
for both. Sources: `docs/papers/moe_mss.md:62,81-84`.

## 2026-10-09 — DeepSeek-V4's finite mHC projection ends with row normalization

The report specifies exponentiation followed by column and then row normalization. The engine's general Sinkhorn
primitive permits either finite order, so its behavior is unchanged, but the row-first/column-last variant is only a
DeepSeek-style projection rather than an exact transcription of the published finite iteration.

## 2026-10-09 — StreamingLLM's learned sink is a token, not a denominator logit

StreamingLLM normally retains initial-token keys and values; its learnable sink experiment prepends a placeholder
token. Only its fixed Zero Sink experiment adds a constant one to the softmax denominator, matching `sink_softmax`
at a fixed zero logit. GPT-OSS does specify a learned denominator bias per head. The engine primitive remains general;
only the StreamingLLM attribution was narrowed.

## 2026-10-09 — McCandlish averages a varying noise scale over training

McCandlish et al. derive the local SGD rule from a quadratic Taylor approximation, then obtain the full-run
steps/examples hyperbola by averaging a noise scale that may vary along the trajectory. The engine proves the same
hyperbola under the stronger sufficient condition that noise scale and best-step progress are constant. This does not
change the regime boundary, but the constant premise is an engine construction rather than the paper's premise.

## 2026-10-09 — Adam coherence laws remain declared; covariance probes are diagnostics

P_eff coherence remains a declared graph input: tensor shapes and finite samples do not establish its covariance law.
The optional forward/backward probe reports finite-size diagnostics for supplied examples and loss; the transposed
diagnostic swaps activations and cotangents. A shared weight needs the joint gradient of all uses, including
cancellation, so probing it is rejected until that calculation exists.

## 2026-10-08 — Degenerate activation constants follow executed autograd

At zero input variance, backward constants use the derivative selected by the shipped Torch autograd. In particular,
ReLU6 has derivative zero at its kink, rather than the one-half value of a symmetric finite difference.

## 2026-10-08 — Init coherence reaches unit-gauge forward rules structurally

**Prediction:** Structural lookup preserves coherent unit-gauge rules: tied embedding init/multiplier 1, head multiplier n⁻¹; shared-QK projection multiplier n⁻¹/², score multiplier n⁻¹. Both outputs have exponent zero.

**Result:** Across widths 32/64/128 and three seeds, shipped-path slopes were −0.277 (logits) and −0.228 (scores). Forced CLT scores gave +0.272, the predicted ½ difference. Propagation exponents are unchanged.

## 2026-10-07 — Constant prediction follows rendered values and dtype

Retained gain maps are evaluated, including their derivatives, at the engine's effective initialization rather than
the module value observed during tracing. A norm's default epsilon is likewise selected from the dtype in which the
engine executes and predicts.

## 2026-10-07 — LayerNorm constant prediction assumes centred iid coordinates

LayerNorm forward, backward and gain-gradient constants require the centred variance, not the input second moment.
LayerNorm constants assume iid, zero-mean coordinates; moment propagation remains open.

## 2026-10-07 — Recorded maps and norm epsilon are part of constant prediction

Execution, init-moment prediction, first-step laws and Tensor Programs now use the same per-use parameter map. Norm
moments include epsilon attenuation (and LayerNorm centring), while backward and gain-gradient laws apply attenuation
and fixed gains at their own Jacobians rather than reusing the attenuated output moment.

## 2026-10-07 — Constant RMSNorm gains scale predicted moments

A fixed RMSNorm gain multiplies both the predicted forward RMS and its first-step backward coefficient, including
when a learned gain is present. The executor already applied both gains; prediction now uses their product rather
than choosing the learned gain and silently discarding the fixed one.

## 2026-10-07 — A scalar on one use of a shared tensor must not be fused into its producer

Fuse a scalar only when its tensor's complete alias closure has one external consumer. Shared-use scalars remain separate.

## 2026-10-07 — A norm gain's first Adam step has stable logits, not only stable hidden RMS

**Theory.** Consider norm $\to$ square linear $W$ $\to$ fixed-dimensional readout $R$. At initialization assume
$W_{ij}\overset{iid}{\sim}N(0,c_W/n)$ and $R_{aj}\overset{iid}{\sim}N(0,c_R/n^2)$ for width-independent constants
$c_W,c_R>0$. Let the normalized input have bounded fourth moment with both $n^{-1}\|\hat x\|^2$ and
$n^{-1}\sum_j|\hat x_j|$ bounded above and away from zero, and require the readout loss cotangent $a_n$ to satisfy
$\|a_n\|=\Theta(1)$, not merely $O(1)$. Assume $a_n$ and $\hat x$ are independent of $W,R$; for example, use a
fixed random linear readout objective whose cotangent is sampled independently of initialization.

Put $r=R^Ta$. Its $n$ coordinates have conditional variance $c_R\|a\|^2/n^2$, hence
$\|r\|=\Theta(n^{-1/2})$. For $q_j=W_j^Tr$,
$\operatorname{sd}(q_j\mid r)=\sqrt{c_W/n}\,\|r\|=\Theta(n^{-1})$, so the gain gradient
$\hat x_jq_j$ has entrywise RMS $\Theta(n^{-1})$. The first epsilon-inactive Adam step is
$\Delta\gamma_j=-\eta\operatorname{sign}(\hat x_jq_j)$. Conditional Gaussian LLN/CLT give an aligned component of
$W(\Delta\gamma\odot\hat x)$ with norm $\Theta(\eta\sqrt n)$ and an orthogonal RMS
$\eta\sqrt{c_W/n}\,\|\hat x\|=\Theta(\eta)$. Finally, the logit change's loss linearization is exactly
$a^T\Delta\mathrm{logit}=r^TW(\Delta\gamma\odot\hat x)=-\eta\sum_j|\hat x_jq_j|=-\Theta(\eta)$.
This gives the logit norm's lower bound; for fixed readout dimension, $\|R\|_{\mathrm{op}}=O(n^{-1/2})$
and $\|W(\Delta\gamma\odot\hat x)\|=O(\eta\sqrt n)$ give the matching upper bound $\|\Delta\mathrm{logit}\|=O(\eta)$.
Thus constant LR gives stable logit change and loss linearization; their nondegenerate lower bounds make it maximal.
Nonlinear loss change additionally needs a smoothness remainder bound. RMS stability alone says
nothing about an individual coordinate; `propagation_gain` supplies only the applicable RMS upper bound.

**Measured.** A shipped `GraphModel` / `EngineOptimizer` test uses the graph's derived $n^{-1/2}$ square init,
$n^{-1}$ readout init, $n^{-1}$ gain gradient/epsilon and constant gain LR. It measures the aligned and orthogonal
components, per-example logit norm and loss linearization. It checks the orthogonal CLT amplitude, all predicted
signal/null exponents over independent draws, an attenuated-amplitude control and a growing logit component
orthogonal to the cotangent. The engine rule is unchanged; no gain special case is needed.

**Open.** This first-step check does not resolve Lingle's base-LR non-transfer. A gain-only transfer sweep remains
open; finite-width, multi-step and shared-base-LR effects are untested. Cross-entropy is also open: its cotangent
determines the initialized softmax probabilities, so the conditional Gaussian argument above does not apply.

## 2026-10-07 — Depthwise convolution is vector-like along channel width

**Finding.** A grouped convolution is a stack of independent maps. Each output channel contracts only
`in_channels / groups` input channels and the fixed kernel area, rather than all input channels. Therefore a
depthwise convolution whose channel count grows has fixed fan-in and fixed fan-out per group. Its weight is
vector-like along the width axis: the engine predicts width-independent initialization and Adam learning-rate
exponents for that parameter. This differs from a dense convolution between growing channel dimensions, whose
fan-in and fan-out both grow. The result follows from the primitive's block-diagonal contraction, not from a
MobileNet or layer-role special case; the frontend test checks the fixed fan-in and derived initialization.

## 2026-10-07 — Router scaling is a fan geometry question; fixed and growing expert counts select different rules

**Finding.** On the same learned-router top-k MoE graph, the engine derives different rules solely from the router
matrix's fans. With fixed expert count, the width-axis rule in the multiplier-free gauge is init std $n^{-1}$,
multiplier $1$, Adam LR $n^{-1}$, Adam epsilon $1$; SGD LR is $n^{-1}$. Initialization and epsilon-negligible Adam updates are gauge-equivalent to μP-for-MoE's
output-weight rule (init std $1$, multiplier $n^{-1}$, Adam LR $1$). Exact Adam equivalence requires
$\epsilon_{\mathrm{stored}}=n^{-1}\epsilon_{\mathrm{effective}}$, as produced by `UnitInit`; the paper gives no epsilon rule.
The multiplier-free rule directly agrees with MSSP's Regime I μP column. It disagrees with Complete-μE's hidden-style init std $n^{-1/2}$ (its Adam LR is $n^{-1}$).

When expert count instead grows proportionally with width, both fans grow and the engine derives init std
$n^{-1/2}$, multiplier $1$, Adam LR $n^{-1}$, Adam epsilon $n^{-1/2}$; SGD LR is $n^{-1/2}$. Thus its init and Adam
LR agree with Complete-μE under this axis. No router name or MoE-specific branch is involved: changing the output
dimension's monomial changes the generic linear-map derivation.

**Remaining disagreement.** MSSP Regime III gives init std $n^{-1/2}$ and Adam LR $n^{-1}$, agreeing with the
engine, but gives SGD LR $1$ and Adam epsilon $M^{-1}$, rather than the engine's $n^{-1/2}$ for each when $M\asymp n$.
This is not yet evidence that either derivation is wrong: MSSP Regime III jointly grows $M,K,N,N_e$, whereas this
comparison grows the expert count and widths but holds top-k fixed. Compare the full joint-scaling graph in P0.11.4.

## 2026-10-06 — Weight-decay equilibrium with momentum: the per-step reading undercounts the radius by the steps' correlation sum

**Finding** (from the Rotational Equilibrium comparison, `docs/papers/rotational_equilibrium.md` 9b). Claim
`weight_decay_equilibrium` (a) assumes W_{t+1} = aW_t − ηu_t, a = 1 − ηλ, with ⟨W_t, u_t⟩ = 0 and |u_t| = U, the
per-step update. With momentum the step is correlated with earlier steps, which are inside W_t. The premise then fails,
even when every gradient is exactly orthogonal to W. The equilibrium |W|² is larger than η²U²/(1 − a²) by
K_a = 1 + 2 Σ_{d≥1} a^d ρ_d, where ρ_d is the steps' lag-d correlation. This is exact for stationary steps
uncorrelated with W_0. For an EMA, K_a = (1 + aβ)/(1 − aβ), which tends to (1 + β)/(1 − β) as ηλ → 0. U²K equals
Kosson et al.'s total update contribution norm² for linear filters.

**Measured** (`experiments/wd_momentum_equilibrium.py`: the shipped `EngineOptimizer`, W_0 = 0.05·randn, 64×64, η = 0.01, ηλ = 1e-3,
8k steps with 4k of burn-in, 3 seeds, sd in brackets). The ratio is |W|² / (η²U_step²/(1 − a²)). The prediction K_a
is `step_correlation.decay_correlation_factor`, theory only.

| optimizer | β | pure noise | prediction K_a |
|---|---|---|---|
| Adam (β2 0.99) | 0 (null) | 1.001 (0.004) | 1 |
| | 0.5 | 3.000 (0.012) | 2.996 |
| | **0.9 (shipped)** | 18.858 (0.094) | 18.822 |
| | 0.95 | 38.352 (0.216) | 38.254 |
| | 0.99 | 181.70 (1.37) | 180.98 |
| Muon (Nesterov) | 0 (null) | 1.004 (0.007) | 1 |
| | 0.5 | 1.477 (0.005) | 1.476 |
| | 0.9 | 9.912 (0.065) | 9.955 |
| | **0.95 (shipped)** | 22.772 (0.244) | 22.882 |

The scale-invariant gradient (orthogonal to W) gives the same values: Adam 0.9 gives 18.840 (0.003) and Muon 0.95
gives 22.863 (0.029). The nulls are 1.000 and 0.997. All rows agree within 0.5%. Muon's factor is below the linear
filter's (14.0 and 32.3 at 0.9 and 0.95: 1 + 2 Σ a^d κr^d for the Nesterov filter) because orthogonalisation shrinks correlations (its correlation map).

**Answers.**
1. *What U and "ratio" meant.* In the claim prose, the Lean statement (`Generated/Schedules.lean`, proved in
   `Proofs/SchedulesWd.lean`) and `calculus.Optimizer.weight_decay`'s docstring, U was the per-step update ("Muon:
   exact"). The Lean theorem is true as stated. Its premise ⟨W_t, u_t⟩ = 0 does not hold for a momentum optimizer's
   per-step update, so applying it to one is the error.
2. *Exponents.* At fixed β, K = Θ(1). Every axis `parameterize` handles keeps β fixed (beta exponent ONE), so the wd
   exponents there are unchanged. On the batch / duration axes, 1 − β and ηλ both scale like τ (`sde.py`), so K ~ 1/τ.
   A per-step reading would put a spurious (1 − β)^{1/2} into the radius (r² too small by (1 − β)/(1 + β)). The
   shipped `sde_weight_decay` (wd = τ − lr) uses the injected noise √τ, which is the long-run size U√K, so it is
   consistent.
3. *Reliance on the constant.* The engine emits exponents only; the base wd is the user's. No shipped rule,
   experiment or findings entry uses the constant. `tests/test_weight_decay.py`'s numeric checks use normalised steps
   without momentum, so they are inside the premise. Part (b) (wd = (1 − √(1 − x))/η for radius r0) would be off by
   K, about 19× at Adam's β1 = 0.9, if used to set an absolute wd. The equilibrium-radius heuristic in
   `docs/research/frontier_deepseek_v4.md:291` (Muon, "if update directions across steps are uncorrelated") is off
   by √K ≈ 4.8 at momentum 0.95 (ηλ = 1e-3).

**Fix** (reviewed twice, plus an adversarial statement review). Claim `weight_decay_equilibrium`:
- U is now stated as the per-step norm. (a)'s per-step orthogonality is marked as failing under momentum.
- A new part (d) is proved in Lean (`Proofs/SchedulesWd.lean`, no sorry, standard axioms). It covers a real
  inner-product space, W_{t+1} = aW_t − ηu_t, ⟨W_0, u_j⟩ = 0 and a Toeplitz Gram ⟨u_i, u_j⟩ = U²ρ_{|i−j|}. It
  gives the exact finite-t identity, summability and the limit η²U²K_a/(1 − a²). A corollary composes that limit
  with the geometric form ρ_d = κr^d: K_a = 1 + 2κar/(1 − ar).
- The exponent reading uses the long-run step ηU√K, which is the total update contribution for linear filters. The
  rule's terms are unchanged, because K = Θ(1) at fixed β.
- `step_correlation.decay_correlation_factor` computes K_a from the transform's own momentum filter and correlation map. It is
  used by a slow regression on the shipped `EngineOptimizer` (W starts at zero and burns in, tolerance 3%) and by the
  experiment.
- Caveats now in the claim: (d) needs stationary steps (after burn-in) uncorrelated with W_0, i.e. W-independent
  gradient noise. Applying it to training is an assumption.

**Open (new): `sde.py` does not describe optimizers that normalise after the momentum filter** (Muon, normalised
momentum) once 1 − β is scaled. For SGD and Adam the update is linear in the momentum buffer given its normaliser
(Adam's v comes from raw gradients), so ηU√K is the injected noise √τ and `sde_weight_decay`'s wd = τ − lr is
consistent. For Muon the normalisation fixes the per-step norm, so the long-run step is ηU√K ~ η/√(1 − β). In
`sde.py` a normalising update has s ~ σ, so τ = η² and η ∝ √τ; with 1 − β ∝ τ the long-run step is then O(1) and
does not shrink with τ. So the SDE rules (lr and β, not only wd) do not
describe these transforms on the batch / duration axes. Width and depth, where β is fixed, are unaffected.
`tests/test_weight_decay.py::test_sde_weight_decay_is_the_same_principle` checks the exponent arithmetic only, not
this premise. Next: derive the SDE limit of normalised momentum (the injected noise per unit SDE time with β
scaled), or state "β fixed" as the assumption for such transforms. No rule changed.

## 2026-10-06 — Open conflict: Power Lines' AdamW timescale shrinks with tokens per parameter; the engine holds it fixed

No engine change. Source: Power Lines (arXiv 2505.13738, `docs/papers/power_lines.md`, checked against the TeX by a
separate reviewer).

**Their result.** The AdamW timescale is τ = B/(ηλD), the EMA timescale 1/(ηλ) as a fraction of the run's steps D/B.
Its optimum follows τ_opt = 1.084 · TPP^−0.527, with TPP = D/N.
- Fit quality: R² = 0.975; bootstrap 10–90% for the exponent (−0.529, −0.507).
- Fitted on TPP 20–1280 with single-epoch training.
- τ_opt is constant in B up to B_crit.
- Finding 2: η is held fixed and λ ∝ B, because η has a loss-spike ceiling that does not move with B.
- Their models vary width and depth together (`tab:model_info`).

**The engine** (`sde.py`, Complete(d)P's iso-horizon rule, noise regime): lr and coupled wd are each ∝ √(B/D), so
ηλ ∝ B/D. Under the default `decay_radius="update"` reading, the width rule is η ~ 1/n and λ ~ n, so ηλ is
width-independent. The "init" reading gives λ constant and ηλ ~ 1/n (findings 2026-10-04, section C). So, under the
default reading, τ is constant in B, in D and in width.

**Where they disagree.**
- *Along D* (fixed N, B, η): Power Lines gives λ_opt ∝ D^−0.473; the engine gives D^−1.
- *Along N* (fixed D): Power Lines gives τ_opt ∝ N^+0.527; the engine gives N^0. If N counts non-embedding
  parameters, N ∝ n²L, which at fixed depth gives τ_opt ∝ n^≈1.05. That is an extrapolation of their width-and-depth
  fit to width alone. At fixed D, N and TPP co-vary, so this is the TPP effect again, not a separate width effect.
- *At fixed TPP* (D ∝ N) they agree: τ is constant.
- *Along B* they agree on the product ηλ ∝ B but split it differently. Power Lines uses η fixed and λ ∝ B; the
  engine uses √B for each. Power Lines' reason is a stability ceiling on η, which the SDE model does not represent
  (compare the signal-regime caveat in `sde.py`).

**Theory question: which assumption differs.** The engine's principle fixes every timescale in SDE time and has no
timescale tied to the model's size. Power Lines' fit says the optimal averaging window in steps is
1/(ηλ) ∝ D^0.47 N^0.53 / B, roughly the geometric mean of the run's length D/B and a model-size horizon N/B.
Candidate explanations, not yet decided:
- (a) The decay's job changes with TPP. An overtrained run reaches the norm equilibrium (claim
  `weight_decay_equilibrium`, with its momentum correlation factor) early in the run. After that, what matters is
  the equilibrium angular noise, not the drift horizon.
- (b) The iso-horizon rule assumes that the drift (signal) part of the SDE has a horizon fixed in SDE time, the
  same for all D. If the drift's own timescale grows with D, but more slowly than D (a slower phase of the loss
  curve late in long runs), then the optimal decay window grows more slowly than the run, which matches the sign of
  Power Lines' exponent.
- (c) An interaction with the lr schedule. Power Lines uses the same warmup-and-linear-decay shape at every TPP, so
  this explanation needs the interaction to depend on TPP, e.g. through the fraction of the run spent near
  equilibrium.
- (d) A fitting artefact: λ was tuned at only some (N, TPP) cells (`tab:train_steps`).

Resolve this in theory first, and record which of (a)–(c) the engine would need as a stated assumption.

**Proposed validation** (CLAUDE.md protocol; single GPU).
- *Arm D.* Small GPT at a fixed width (e.g. d_model 256) and depth, so N is fixed. State what N counts (with and
  without embeddings; at this size embeddings are a large share).
  - Fixed B, below the measured gradient noise scale. This sits inside both theories' regimes;
    Power Lines needs B < B_crit, and B < B_noise is the more conservative condition.
  - Lengths at TPP 20, 40, 80, 160, 320, inside Power Lines' fit range. Every length uses the same schedule shape
    (warmup and linear decay to zero).
  - λ is the coupled wd on the hidden matrices and the readout, with the engine's relative exponents across groups.
    The other duration rules (1 − β, ε, β2) are held fixed, so only λ moves along D.
  - At each length, sweep λ on a ×√2 grid wide enough that the optimum is interior.
  - Estimate λ_opt by a log-parabola through the best three points (as Power Lines does).
  - Select λ_opt on held-out validation batches that are disjoint from the batches the loss is reported on.
  - *η per condition.* Both theories are statements about the product ηλ. At the shortest and the longest length,
    run a second η (×½), with its own λ sweep. This tests that the optimal ηλ does not depend on how it is split.
    The other lengths use the engine's η, with the base value tuned once at the shortest length. Without this
    2×2 check, report that η was not tuned per length.
  - Fit the exponent of λ_opt (or of ηλ_opt) against D. The engine predicts −1 (a 16× drop over TPP 20–320),
    Power Lines −0.47 (about 3.7×).
  - Null at the operating point: split the 3 seeds' runs into disjoint halves at each length and take the scatter
    of λ_opt between them. Propagate that scatter to the fitted slope (or permute the length labels). The two
    predictions must be separated by more than this null.
- *Arm N.* Fixed D, widths 128–512 at fixed depth, with the same λ sweep, seeds and held-out selection as arm D.
  Predictions: τ_opt ∝ n^≈1.05 (Power Lines, extrapolated) against constant (engine "update" reading); the "init"
  reading predicts ηλ ~ 1/n. This overlaps the queued wd-transfer-across-width experiment (findings 2026-10-04,
  section C), so run the two as one sweep.
- *Arm B (optional).* Check that η_opt stops scaling with B because of spikes (Power Lines) or keeps η ∝ √B. Count
  diverged runs separately from loss.
- *Budget.* Arm D: Σ TPP = 620, × 7 λ × 3 seeds ≈ 13k·N tokens, plus the η check (TPP 20 and 320, 7 λ, 3 seeds)
  ≈ 7k·N, so ≈ 20k·N in all: ≈ 100B tokens at N ≈ 5M non-embedding parameters. The GPU's throughput at this
  size is not measured yet; measure it before committing. Dropping TPP 320 (and moving the η check to 160) gives
  ≈ 10k·N, about half, at the cost of an 8× lever arm instead of 16×. Arm N reuses the
  wd-transfer sweep.

## 2026-10-06 — PR #4 review corrections: shared parameters, explicit laws and theory-only constants

Verified by regressions against the original code, with fixes tested on the shipped paths:
- The TP limit now shares depth-tied parameters and sums their gradient uses. First-step constants refuse depth ties until a joint cross-layer gradient law is supplied; the old per-layer traversal silently omitted later uses.
- Correlated gradient ensembles retain their correlation above 4,096 uses. A 5,000-use fully correlated 4-by-4 example is rank one, rather than the former full-rank independent replacement.
- First-step constants include executed output factors in forward, backward and function-space statistics. Dense inputs default to explicitly stated independent zero-mean Gaussian moments, with named moment overrides.
- Spectral probes condition validation diagnostics only. Group constants always use unprobed theory; earlier probe-assisted agreement is validation evidence, not a theory-derived constant.
- A fading width-dependent dropout mask cannot be represented by rescaling a fixed Bernoulli coefficient: nonlinear rare-event corrections differ. The TP training limit now rejects this case. Constant dropout and evaluation remain supported. This qualification supersedes any earlier claim of general fading-rate limit coverage.
- Loss inputs are consumers in the invariance intersection. A read feeding both the loss and a norm has a nonzero gate gradient; it is no longer classified as first-block null. Norm scale invariance is exact up to eps.
- Desiderata are enforced together or fall back to the order solution, with `unmet()` and coupled-ray unmet reports. Priority/minimum-violation behavior was not implemented and is no longer claimed.
- The self-normalized null bound requires independent symmetric terms; Stein-zero or general nonlinear sums are heuristic uses of that threshold, not covered by its false-alarm guarantee.

Accuracy figures in the T11 entries are measured observations. Regression approximation budgets are 15% for Adam/Muon and 30% for SGD, plus three seed standard errors (individual tests may use other explicit budgets); these are not few-percent universal accuracy claims. T8–T12 drafts were audited against this log, todo, formalization and done before deletion; their substantive findings and open tasks were already integrated, including corrections of stale draft claims.

## 2026-10-06 — GPU validation: frontier replicas, larger GPT width transfer, LoRA sphere gauge

About 43 h of GPU queue (2026-10-04 to 10-06; the GPU was shared with other load at times, which affects wall time
only). 3 seeds unless stated. Experiment scripts: `experiments/frontier_transfer*.py`, `frontier_mhc_depth.py`,
`lora_gap.py`, `gpt_long.py`; raw outputs in `results/` (gitignored). The numbers below were checked against the raw
outputs by a separate review.

**1. Larger GPT (8 blocks, d_model 512, ~25M parameters; TinyStories, the only text corpus on disk).**
- Width transfer 128 → 512 at 4k steps: best-lr drift -0.19 per doubling, regret +0.002 (two doublings, 4-point grid:
  a small drift, not resolved from 0).

**2. Frontier replicas** (`MOONLIGHT` optimizer assignment in both arms).
- **DeepSeek-V4 width transfer (64-256, 600 steps):** one shared lr ("published") drifts about -0.8 to -1.0 octaves per
  doubling (fit -0.77 from two widths; the width-64 optimum sits at the grid edge, so its regret +0.083 is a lower
  bound), consistent with the predicted -½ to -1 (RMS-matched Muon hidden matrices n^-½, readout-like and AdamW groups
  n^-1). The engine's rules drift -0.31 per doubling (3-point parabola, 1-octave grid; it was 0 at 300 steps), regret
  +0.003: a small residual drift, not resolved from 0. A comparison of the two arms at width 64 is not valid
  (published under-tuned there).
- **Experts axis (4 / 8 / 16):** the best lr is 2^-6 at every N: consistent with no lr move (≤ ±0.3 octave).
- **V4.1 and K3 (AttnRes), 300 steps, 3-point grids, several optima on grid edges:** the engine's drift is smaller than
  the published single lr's in every case (published about -1 octave per doubling; engine about -0.4 on V4.1 with
  ±0.3 resolution); its size is unresolved. Not run: K3 with a plain residual, the depth axis for the replicas.
- **mHC along depth (L = 2-32, up to 300 steps), DeepSeek's constant gate:** in this replica (base_res = 0, so the
  Sinkhorn mixing starts near uniform; width 64, 4 experts) the mixing's own update does not grow ~L^½. The engine's
  reading of `hyper_stream_deviation` is an upper bound (`upper_only` in `claims/streammix.py`), and both arms measure
  below it (deviation exponent about -1 for the engine against -½, about 0 for the published arm against +½, at step
  300): the bound is not attained, so the engine's L^-½ on the mixing
  is safe but makes it lazy (mixing-to-branch exponent -0.67 vs 0). In absolute terms the mixing's update is ~1e-4 of
  the branch update. Why (contraction between blocks at near-uniform mixing) is a hypothesis: the identity-like run
  (base_res = 4 I, memory ~20 blocks, inside the L range) is inconclusive (+0.42 ± 0.29 at step 300, from the
  mixing's own update, not the deviation). At L = 32 the engine arm's loss at step 300 is lower (single lr, untuned).
  The decisive tests were not run: base_res ≥ 8 I or L ≥ 128, and depth lr-transfer with and without the mixing's L^-½.
  The rows the engine predicts exactly (the mixing's own lr exponents, d_a_res and d_base_res, prediction -½) agree at
  step 300 (-0.57, -0.61) but not over the first steps (step 1: -1.38, -1.51); not diagnosed.

**3. LoRA on the sphere (width 256; 1024 untuned).**
- On the sphere, scaling A's init radius by k equals multiplying B's lr by k: an exact symmetry, confirmed per seed to
  ≤ 2e-4.
- The sphere executor is not the cause of tuned HyperP trailing μP here: taking A off the sphere (same executor, μP's
  ratio for A) gives μP within seed sd (1.508 vs 1.508). Free A's norm grows 5-8x in training; on the sphere it stays at its init norm, and a radius x8
  recovers μP (1.513, against tuned HyperP's 1.583).
- Radius x16 was tried only at two lrs (stuck at 2.85-2.92); by the gauge it needs a smaller lr.
- Width 1024 (baselines copied from 256, not retuned; SP unstable there): the radius factor's width dependence is
  unresolved.

## 2026-10-05 — The master theorem for real transformers: rectangular weights, per-head blocks, trained limits, top-k MoE (cloud task T10)

Area `Blocks` (`tensor_engine/claims/blocks.py`, 40 claims; Lean `Proofs/Blocks.lean` and `Proofs/Blocks/*.lean`, 50 files, ~17,600 lines;
tests `tests/test_claims_blocks.py`). Every theorem depends only on propext, Classical.choice, Quot.sound. No engine rule changed: the engine
was already rectangular and the exponents cannot see a constant ratio; what the work adds is the limit theory for the shapes real transformers have.
Convergence is in probability, Gaussian weights, no rate (apart from the explicit Chebyshev rates in the witnesses). Four rounds on one branch; the final
state is below.

**Setting.** A *block program* (`Blocks.Spec D`) has width m (the growing parameter) and a fixed block size per vector (a vector with block size d has
m d coordinates). Matrices are DENSE (m dO) x (m dI), iid N(0, 1), executed by `Ops.linear` / `Ops.linearT` with the fused factor 1/sqrt(m dI).
A nonlinearity acts per block (all channels of the earlier vectors at block j); moments average over the m blocks. dO/dI is the dimension-class ratio (MLP
expansion 4 is dO = 4, dI = 1); a per-head softmax at fixed head_dim is one block nonlinearity with H = m heads; block size 1 is the old square program.

**Core (proved).**
- `block_embedding_exact`: the dense executed block program IS the square NETSOR-transpose-plus program of `Programs.GenX` with D^2 embedded instructions
  per block instruction, assembled by summing over input channels. Exact at every width, no hypothesis. The rest follows from it plus the square theorems.
- `block_resample_law` (exact finite-width law of the executed block arrays), `block_master_theorem` (pseudo-Lipschitz block nonlinearities, rank stability of
  the embedded program), `block_moments`, `block_master_free` (no rank hypothesis for programs whose inputs do not read moments: forward and backward passes
  with any number of forward / transposed uses), `block_square_case` (the square theorems are the block-size-1 corollary), `block_zdot_stein`.
- The dimension ratio, exactly. `block_zdot_ratio`: U of shape (d m) x m used forward on the constant 1 (g1, iid N(0, 1)) and transposed on its own output (g2): the
  adjoint identity (1/m) sum_j g2_j = d ms(g1) is exact at every width and E(ms(g1) - 1)^2 = 2/(d m), so (1/m) sum g2 -> d with Chebyshev bound 2d/(eps^2 m),
  nontrivial from m ~ 2d/eps^2 (d = 4 included), against 0 for gradient independence. `block_class_zdot`: for ANY block program and any forward use t and later
  transposed use k of one matrix, any dimension classes, sum_j sum_(b < dI) y~_k x~_t = sum_j sum_(a < dO) x~_k y~_t holds exactly at every width and weight array
  (`Blocks.class_adjoint`), so the ratio enters only through the channel counts. `block_class_zdot_expansion`: for the activation-expansion family (U forward
  on 1, act channelwise, U transposed on act(g1); the hidden layer is exactly iid N(0, 1)) the limit of the transposed output is d E[xi act(xi)] = d E[act'(xi)]
  (Stein), d = dO/dI; for the identity activation this is exactly the engine's `TRANSPOSE_REUSE_ACTION` pattern z = k^2 W W^T dy, and `transpose_reuse_mean` at the
  dense weights gives E[g2_j] = d at every width. So the engine's coherent coefficient IS the class coefficient with rho = dO/dI read as k^2 fan_in. The TP calculator
  already carries it (`GaussianMatrix(rho)`: mean rho, second moment rho + rho^2; within 5% / 8% of finite width in tests).

**Attention at init (proved).**
- `block_attention_heads` (MHA, and GQA at a fixed group size; K, V rectangular): the per-head output is pseudo-Lipschitz (softmax is 2-Lipschitz in the scores, the
  scores are bilinear), so the head average of every pseudo-Lipschitz per-head statistic has a deterministic limit. `block_attention_backward`: forward AND backward
  (W_O^T on its own output, the executed per-head backward ops, then W_Q^T, W_K^T, W_V^T) as one moment-free block program.
- Nondegeneracy (`block_attention_witness`): two positions, orthogonal inputs, head_dim dh >= 2: the head vectors are exactly iid N(0, I) across heads at every m,
  and the head average of (w - 1/2)^2 (w the executed softmax weight) converges to a Gaussian expectation over ONE head, strictly positive for every tau != 0
  (dh = 3, tau = 1.5: 0.135 by Monte Carlo; exactly 0 at tau = 0, so the hypothesis is sharp).
- GQA / MQA. With a fixed number of key-value heads the init-time limit is genuinely RANDOM. `block_mqa_conditional_limit`: one key readout shared by m query heads: the head
  average minus its conditional limit (a Gaussian expectation over one head's row at the executed keys) tends to 0 in probability at rate B^2/(m eps^2); the conditional
  limit is continuous, 0 at K = 0, positive at K_0 = e_0, hence not a.e. constant, so the head average converges to NO constant (executed average vs conditional limit within
  0.011 over 40 key draws at m = 400; the limit's std across draws 0.046, Theta(1)). `block_mqa_key_groups`: G key groups each shared by n query heads (m = G n): the average
  converges to the mean over the G groups of the conditional limits, spread Var(h)/G (tested at G = 2, 4, not proved); a deterministic limit needs G -> infinity.
  `block_gqa_witness` / `block_gqa_groups` (any group size g): the head-pair statistic of two heads sharing keys has a deterministic limit strictly larger than the product
  of the single-head limits for tau != 0 (E[h(K)^2] > (E h(K))^2), so heads of a group are not independent in the limit (Monte Carlo agrees for g = 2, 3, 4). Validation
  consequence: coordinate checks of head-averaged attention statistics in MQA / few-kv-head models fluctuate by Theta(1) across seeds at any width.
- Random stream. `block_random_stream` (S = 2) and `block_random_stream_general` (ANY S, any xh, so any stream kernel K = xh xh^T, singular included; queries, keys and
  values): the limit of every bounded continuous head statistic is E H(xh zeta), rows ~ N(0, I (x) K) (exact Cholesky mix of iid coordinates by `cond_rows`, `gram_chol`, no
  nondegeneracy). For a correlated stream the limit changes: kernel [[1, .8], [.8, 1]] drops E(w - 1/2)^2 from 0.135 to 0.071 (dh = 3, tau = 1.5; executed layer vs formula
  within 5 s.e.). `block_random_kernel`: every PSD K is realised. `block_random_out`: the W_O rows are N(0, I (x) K_o) with K_o the master-theorem limit of the output Gram
  (PSD proved; Levy continuity for singular K_o), no nondegeneracy hypothesis.
- Audit (no change): `constants.attend_moments` / `_mean_sum_p2` do not assume uniform attention; they model unit-scaled scores as iid N(0, score_rms^2), correct at fixed
  head_dim only up to a scale mixture (excess kurtosis 6/dh): E sum p_k^2 is off by a relative O(1/dh) (<= 5% at dh = 2, 0.2% at dh = 64). What is regime-specific is
  `heads_init_uniform` / `heads_first_step_attention` (head_dim = n, scale 1/n: exactly uniform at init and after one step); any constant assuming weights 1/T is valid
  only there. At fixed head_dim the engine's `SPREAD_ATTENTION` (K_eff ~ keys, score range O(1)) is consistent with the block limit.

**Trained limits (proved).**
- `block_train_exec` (exact, every width m > 0, every weight value, t <= T + 1): the executed dense SGD run of one attention layer (`Ops.linear` projections, per-head executed
  causal softmax attention, readout r = 1, the executed backward ops, lr eta n on W_Q, W_K, W_V, W_O, frozen stream) IS the block program (induction from the adjoint identity,
  linearity of the head backward and the outer-product updates). `block_train_limit` is stated at the executed level: the executed stream Gram, every output f_t,p and the head
  average of every pseudo-Lipschitz statistic of the executed state converge to the limit recursion, no rank / pivot hypothesis (the statistics read moments:
  `block_master_stat`). `block_train_grad`: the SGD step equals the loss gradient (directional derivative, every width and direction). `block_train_witness`: the limit first
  output is 0 (proved: odd under u -> -u), the one-step value change has limit > 0, and the ATTENTION WEIGHTS move (the score of key 0 moves by eta tau^2 y* (S - 1)/S^2).
- `block_train_all_one`: one step with EVERY parameter trained (embeddings, readout, W_Q, W_K, W_V, W_O; distinct tokens): the reuse of a matrix on a moment-dependent vector is
  removed by exact linearity (10 S + 2 + 8 S^2 moment-free instructions), exact identity with the executed step, limit of every pseudo-Lipschitz statistic of the trained state, f^0
  and f^1; checked against torch autograd to 1e-9.
- **Why T >= 2 steps with a trained stream / readout are NOT reached (stated exactly).** Step 1's backward needs W_Q^T dq^1 with dq^1 a nonlinear function of the moments through the
  softmax, so W_Q must be applied to a moment-dependent vector. The two moment-reading master theorems need rank stability or mean-square stability with linear growth, and the latter
  fails because the head backward is cubic in the rows (k (u . v) w). Two routes were tried and stop: clipping the moment-dependent inputs does not give rank stability (it does not change
  the zero pattern of the Gram-Schmidt pivots); truncating the rows changes the program on a positive fraction of coordinates and needs a hypercontractive L^p (p > 2) bound for
  (1/m) sum |(W delta)_i|^p with delta W-measurable, or equicontinuity in the moments of the frozen-program averages. Neither is in the formalization.

**MoE (proved).**
- Smooth gates: `block_moe_experts` (one block = one expert), `block_moe_group_softmax` (softmax over a fixed N experts per block), `block_moe_normalised_gate` (gates divided by a
  moment, DeepSeek-V3 style: the normalised energy converges to A*/M*^2 when the limit mean gate M* != 0), `block_moe_expert_witness` (growing-expert layer: the output energy has a
  strictly positive limit).
- Top-k, which is discontinuous and so outside the smooth theorems: `block_master_piecewise` lifts the piecewise master theorem through the block embedding with a block-level no-atom
  hypothesis; `block_single_use` (programs using each matrix once are rank stable with a diagonal limit row map and no ties); `block_topk_gates` (selection and gate as exact piecewise
  expressions; `normGate` for exp = Mixtral and sigmoid = DeepSeek-V3, Lipschitz constant 2 e c); `block_moe_topk` (every hypothesis discharged, the no-tie hypothesis PROVED because the
  limit logits of a block are independent Gaussians) and `block_moe_topk_witness` (the fraction of blocks selecting an expert converges to a Gaussian probability strictly in (0, 1); the
  exact value k/N is checked numerically within 5 s.e., not proved). `block_moe_shared_router` (one router over a fixed N, shared by m tokens with iid features, d fixed): a conditional
  LLN, and the routing statistic converges to NO constant (conditional means 1/2 and 0 at two routers; spread across router draws > 0.03), the MQA analogue.
- One SGD step of the top-k layer (`block_moe_train_step`, `_exec`, `_grad`; frozen stream and readout, softmax over the selected logits): the step-1 selection is a step of a piecewise
  expression and its no-tie lemma is PROVED for every moment value (`mt_r1_noTie`); the executed step-1 logits / readout equal the block maps at the executed moments for every m > 0
  (checked against torch autograd to 1e-10 at m = 1, 5, 40), and the executed step is gradient descent for almost every initialisation. Executed f1 at m = 700 (4 seeds) 0.1693 vs the
  one-group Gaussian limit 0.1685 (s.e. 0.005); the trained selection frequency is k/N within 5 s.e. (not proved).

**Engine / TP cross-checks (all agree, no rule changed).** The TP calculator already supports dimension classes: an MLP with d_ff = 4 d_model (n x 4n and 4n x n, backprop transposing
both), limit vs finite width at ratio 64, SGD and Adam: features after 2 steps agree within 8%. Engine vs TP on a transformer layer with the head COUNT growing (head_dim fixed,
`attention_graph(scale_heads=True)`): all 65 compared quantities agree (SGD, Adam). `expand` (GQA repeat_interleave) had no TP limit at the time; it has one now (T12).

**Not proved (none presented as a headline).**
- Trained limits: T >= 2 steps with a trained stream / readout (above); several layers; Adam; GQA / MQA training; S -> infinity; repeated tokens in the all-trained step. No Lean
  nondegeneracy witness for the all-trained program (the frozen-stream witness covers Q, K, V, O); the trained witness uses the deterministic orthogonal stream, not the random one.
- A general closed-form class-level Z-dot recursion for an arbitrary block program (only the exact adjoint identity, the Stein form, and the expansion closed form); irrational or
  inexact ratios n_a(n)/n -> rho.
- MoE: T >= 2 steps, a trained stream / readout, Adam, sigmoid / unnormalised gates in training (the init theorem covers every Lipschitz gate family, the step only the softmax over the
  selected logits), activations whose zero set has positive measure, no Lean witness for the trained statistics (f1's limit is 0.17 numerically), top-k over a GROWING number of experts
  (the threshold is an empirical quantile; `block_master_stat_piecewise` would apply once the quantile's convergence is proved), exp-softmax normalisers over a growing number of experts,
  the shared router with d -> infinity, exact k/N.
- GQA: the key matrix is the read-out submatrix of a square W_K inside `attnWit (g dh)`, not its own rectangular program; two-head statistics; MQA: bounded statistics, contiguous equal
  groups; random stream: bounded statistics, no joint q / k / v / y statistic, not combined with training; `block_attention_backward` has no separate computation that its Z-dot
  contribution is nonzero; test functions of two different block positions are not block statistics (the GQA pair lives inside one block).
- Statement scope worth repeating: the limit is defined through the embedded row map; the init theorems are about Gaussian weights; all limits are in probability; `block_master_theorem`
  with moments keeps its rank-stability hypothesis (implied without moment-dependent inputs).

## 2026-10-05 — First-step constants from the limit: the first step's coefficients are a proved claim family and predict each group's step (cloud task T11)

Three rounds on one branch, CPU only, float64, the shipped path (`GraphModel`, `EngineOptimizer`). Round 3 shows what the first two rounds were
missing: the function-space step's energy was under-predicted because of the readout's anisotropy, cross-parameter coherence and the loss gradient's population part, not because of Muon.

**Built.**
1. Claim area `StepConstants` (`claims/step_constants.py`, 8 claims, all proved, standard axioms): `step_gaussian_atoms` (E|S| = sqrt(2/pi) sqrt v, the sign constant), `step_first_order_gain`
   (SGD / sign / Muon over the executed `Ops.orthogonalise`; p^5(1) in [0.69643, 0.69644] by exact rational arithmetic), `step_gain_gaussian`, `step_function_space_sign`,
   `step_function_space_coherent`, `step_norm_mean` (the EXACT chi mean E||x|| = |sigma| sqrt 2 Gamma((K+1)/2)/Gamma(K/2), `ChiMean.lean`, via polar integration), `softmax_backward_second_moment`,
   `readout_coherence` (round 3). The engine's functions read them (`claim_readers`); the tests patch a claim and see the engine change. T3's `muon_rank_cap` is read too: (17/25) sqrt(#{d_j >= (7/2500)^2})
   <= ||NS(G)||_F <= (121/100) sqrt(rank G) for any gradient; the engine's modelled step size and the measured one both lie inside the bracket (+-40%, so it is a bound, not the point estimate).
2. `Primitive.first_step` / `Transform.first_step` compose into `step_constants.step_constants(model, optimizer, batch, seq_len, data=DataLaw, probe=SpectralProbe)`: per parameter the first-order
   gain E<G, T(G)> and step size per unit lr, per group the loss-aligned function-space step, its RMS step, the quadratic model's curvature and one-step optimum. Rules are per primitive and per transform,
   groups are classified by `param_geometry` predicates (no role names). Measured counterpart: `validate.measure_first_step` / `measure_spectra`. Experiments: `experiments/step_group_constants.py`.
3. Coverage: first-step rules for every primitive except 11 kinds and every transform except 4 cases, each exclusion stated (`Primitive.first_step_excluded`; a coverage gate fails if a primitive has neither a rule
   nor a reason): concat, pool (positions differ from `StepContext.uses`), keymask, sink_softmax, route, sinkhorn, hyper_residual, depth_stack / push / read, delta_rule; Balanced for several uses, blocked Shampoo,
   one-sided or blocked SOAP.

**Step-1 accuracy (predicted / measured).**
- Per parameter, MLP (in 32, hidden 128, out 10, gelu, depth 2; 12 seeds): Adam W 0.96-1.05, b 0.94-1.03; SGD 0.92-1.07; Muon 0.97-1.05 at K = 1, 1.15-1.20 (hidden and input) at K = 8. GPT (2 layers, vocab 64,
  T 16, B 8, d 64, Adam): matrices 0.89-1.12, norm gains 0.96-1.0 (the final gain 0.6), biases 0.46-1.15. Primitives (Adam, SGD, B = 1 and 8): offset 0.91-1.0, dropout 0.78-1.09, expand 0.93-1.08, mix 0.92-1.17,
  lerp 0.80-1.19, shortconv 0.83-1.22; Shampoo / SOAP / UnitRMS on an MLP 0.89-1.18.
- Against the Tensor Programs limit (MLP, tanh, depth 2, batch 4, 24 draws): the first-order gain of Adam is 22.67 +- 0.21 in the limit, 22.54 finite at width x64, engine 23.42 at x64 (+3.3% of the limit, so not finite
  width: finite-width effects are <= 1% by x16; the attribution to the engine's step-1 modelling is by elimination, not tested); SGD 2.188 +- 0.066 vs engine 2.194 (+0.3%); Muon 6.438 +- 0.14 vs 6.397 (-0.6%).
- The key bias is a structural zero (softmax is shift invariant along keys). `Primitive.invariance` (per operand, the transformations the loss is invariant to: `ANY`, `SCALE`, `POSITION`, `KEYS`; one reverse sweep,
  `onset.invariant_params`; no role names; after the integration pass, which replaced T11's `null_shifts` / `null_param`) derives it: on `tests.models.gpt` the key biases are exactly the null parameters, the autograd gradient is 0 to 1e-17, and a key bias behind rope or a norm is not null.

**The function-space step per class (round 3: four general mechanisms).** GPT V 256, T 127, B 16, base d 128, RMS step predicted / measured (2 seeds at d 64-256, 2 at d 512; one fixed-seed draw for the engine's
spectral quantities):

| optimizer | class | round 2 (d 64 / 128 / 256) | round 3, d 64 / 128 / 256 / 512 |
|---|---|---|---|
| Adam (muP) | hidden | 0.59 / 0.66 / 0.87 | 1.06 / 1.02 / 1.17 / 1.11 |
| | vector | 0.45 / 0.53 / 0.69 | 0.89 / 0.89 / 0.99 / 0.98 |
| | lookup | 0.82 / 0.85 / 0.96 | 0.96 / 0.95 / 0.99 / 1.00 |
| | readout | 1.04 / 1.12 / 1.08 | 1.09 / 1.18 / 1.14 / 0.97 |
| Muon (all matrices) | hidden | spike rule 0.39 / 0.46 / 0.61; old rule 0.94 / 1.72 / 3.21 | 0.70 / 0.75 / 0.91 / 1.02 |
| HyperP (MuonH hidden) | hidden | spike rule 0.39 / 0.44 / 0.57; old 0.92 / 1.58 / 2.70 | 0.70 / 0.74 / 0.85 / 0.95 |

The round-2 statement "Muon's coherent energy is not solved" was a mis-attribution: per parameter the engine's step was already 0.56-0.88 of measured for Muon, as for Adam (0.59-0.94). The class failure was coherence
ACROSS parameters: stepping all hidden matrices together, the class's logit-change energy is 3.4x (Adam), 4.2x (Muon), 4.3x (HyperP) the sum of the parameters' own energies (d 64, T 32), and only 1-3% of it lies along the loss
gradient. The four mechanisms, each now in the engine:
1. *The Jacobian to the logits is anisotropic* (`readout_coherence`, proved in Lean, `Wishart.lean`: `isserlis_four`, `wishart_moments`). Every parameter reaches the logits through the same readout, so its coherent change
   is along H l with H = J J^T of rank <= d. For a Gaussian readout the normalised second moment is exactly 1 + (V + 1)/d (5.0 / 3.0 / 2.0 at d 64 / 128 / 256; measured participation of H at d 64: 50.4 vs predicted V d/(V + d + 1) = 51).
   The engine had the isotropic V x rows Jacobian, right only when the layer is wider than the logits. The ratio of expectations is used, not the expectation of the ratio (a stated approximation at small d).
2. *The coherent part of a spectral step is its Stein divergence, not its top singular direction.* The mean of a step's output given the loss gradient involves the map's partial divergence D_jl = sum_i dF_ij/dG_il: proportional to
   I for an entrywise step, V diag(c) V^T with Daleckii-Krein weights for a spectral map (`spectral_divergence`; `stein_shared`; Newton-Schulz's normalisation adds -t^2 f'(t)/||G||), checked against autograd of the executed
   `orthogonalise` to 1e-14 (and a Shampoo power map against finite differences). This replaced the `spike` heuristic. Orthogonalisation suppresses directions all uses share (R for W_down1 at d 256: 6 against 98 for the sign step).
3. *Parameters' coherent parts add through their templates' overlap* (`use_kernels.cross_shared`), R_pp' = K tr(T_p T_p'^T)/(tr T_p tr T_p'), instead of all in phase.
4. *The loss gradient has a population part* (`_loss_stat`): E_y l = p - pi is not zero at finite base width because the init logits have RMS 1.41 / 1.01 / 0.70 at d 64 / 128 / 256. Measured, the gradient of the expected loss is
   30-95% of the batch gradient's norm for most GPT parameters at d 64 (biases and final norm ~0.9-1.0; W_down1 0.70 / 0.42 / 0.25 falling with width).

Per parameter: Adam matrices 0.68-1.17 except W_v1 1.29-1.69 and W_o1 1.36-1.38 (layer 1's attention, inputs most correlated across positions, R ~ 450-500); Muon 0.73-1.22; W_k 0.68-0.85 and the query biases 0.66-0.83 stay low
(why keys sit below queries is not found). The Muon / HyperP deficit at small width (class 0.70 at d 64, 1.02 / 0.95 at d 512) is in the cross-parameter coherence with the population correlation for spectral steps, whose
divergence weights are not positive; it falls with width as the init logits shrink, consistent with that cause (three weighting variants were tried and not kept: they fixed the class and broke W_v0 / W_up). Muon's gain
for K > 1 uses depends on the covariance spectra of x and delta, a probe-measured input (`assumptions.SpectralProbe`, `measure_spectra`): a Gaussian ensemble with the measured spectra matches the measured gain per Frobenius norm
within 2-7% (flat unit spectra +12 to +39% at width 256; fitted power laws only partly); with the probe the HyperP hidden aligned step at width 256 is 574.5 vs measured 597.8 (-4%; +19% without), MLP Muon K = 256 gain 0.92 (1.74 without).
The engine cannot derive the spectra from the graph (todo P2.12).

**The scalar lerp weight at K > 1 is the population gradient.** Measured (lerp graph, d 64, V 64): the gradient of the expected loss is 98% of the scalar weight's batch gradient at K = 32 and 512 (a term summing coherently over the
K d entries it scales, O(K), against O(sqrt K) target noise). `step_constants.population_gradient` (general): the mean of an op output's backward signal is sigma_J^2 y/B, so the expected loss's gradient is that of
(sigma_J^2/2B) sum |y|^2. Gain predicted / measured (6 seeds; the scalar init w ~ N(0, 1) varies 0.01-2.0 across seeds): scalar Adam / SGD 1.55 / 2.57 at K = 32 and 1.48 / 2.33 at K = 512 (round 2: 0.02-0.16), 3.15 / 7.25 at
K = 1 (over-predicted: there the population part is not dominant); without the init-sign part 0.86 / 0.54 and 0.83 / 0.47; per coordinate 1.10-1.27. Only lerp's rule supplies the input-correlated part; the measurement (W_b of the same
graph, and 30-95% of most GPT gradients) shows it is general, so every primitive would need its output energy's derivative.

**Target law as a structural input.** `assumptions.DataLaw(tokens, targets)` (`from_counts`): with the byte unigram law of this repository's text the equal-aligned-step constants of Adam predict the
measured text gains to 0.2 octave (lookup) and 0.3 (vector) (random targets were off by 2.0 and 0.9); the readout is 1.3 off.

**The limit at longer horizons (`tensor_engine/tp/`).**
- *The limit's cost was bookkeeping, now fixed.* `GaussianMatrix` re-factored the Gram matrix of every conditioned column at every product (O(k^3), k growing with T) and `AdamPairs` replayed the whole gradient
  history. Now each family keeps a basis with the Cholesky factor of its Gram matrix, grown by bordering (`_Basis`, `_Growing`; `AdamRunning` for the EMAs; a direction is kept when its residual eigenvalue exceeds 1e-9 times the
  block's scale; the dropped part is a Gaussian of standard deviation <= sqrt(rho tol) per unit input). Results equal the old code to 1e-8 on the MLP and to 2e-3 of 10 on the GPT; a 488-step MLP run takes 8-11 s (was ~15 s at 40 steps
  growing like T^2.6), a 50-step GPT run 57 s (a 16-step run did not finish in 270 s).
- *What it does not fix: the particles must resolve every Gaussian direction the run creates.* Each step adds new Gaussian variables and a sample of n coordinates represents at most n; the regression is noise-dominated once the
  number of regressors k ~ n. MLP (in 16, hidden 16, out 16, tanh, Adam, bigram chain, 2032 tokens per step, base lr 2^-5), limit vs finite x64: at 10 and 20 steps they agree to 1e-3 at every particle count (2.0796 +- 0.0021 finite vs
  2.0788 +- 0.0009 limit at 10 steps); at 50 steps virtual 32 breaks (2.1010 +- 0.0427) while virtual 128 and 512 give 2.0258 +- 0.0008 / 2.0256 +- 0.0007 against finite 2.0258 +- 0.0010. 488 steps need n ~ 10^4-10^5 for the
  MLP and far more for a GPT (B x positions directions per step): a sampling limit, out of reach here.

**What failed or is open.** (a) Muon / HyperP class 0.70-0.91 at d 64-256; W_v1 / W_o1 over-predicted 1.3-1.7 (Adam), W_k under 0.7-0.85. (b) The covariance spectra of activations and backward signals are a probe-measured
input, not derived. (c) Statement-quality weaknesses: Muon's spectrum for K > 1 is a Gaussian-ensemble draw (a probe fixes the gain at the shape measured);
the Gamma-matched root and the scale-mixture kurtosis rule are derived and Monte-Carlo checked, not proved; the Stein / Daleckii-Krein weights and the population gradient are checked against autograd / measurement, not in Lean; the
coherent energy is a Gaussian-model identity whose inputs (S, Gamma, M, share) are computed by the engine's independence-and-overlap rules, so its error is the rules' error; tied weights and grouped linears are not covered; the null-shift analysis
knows only POSITION and KEYS shifts; only a unigram target law is modelled.

## 2026-10-05 — Tensor Programs limits for every primitive, the frontier replicas against the limit, attention-probability dropout (cloud task T12)

CPU only. The replica rows are one limit seed each (virtual particles per base unit stated per row); the finite-width checks are 2-3 seeds. Three rounds; round 2 removed the limit's Monte Carlo residue at its source,
round 3 re-attributed the one class of disagreement that remained and derived what could be derived. The final state is below; the round-1 readings it replaced are named where they mattered.

### Part A: a limit for every primitive

`Primitive.limit` exists for every registered primitive (`tests/test_tp_primitives.py::test_every_primitive_has_a_limit_or_a_justified_exclusion`; the exclusion list `NO_LIMIT` is empty) and each kind maps to a
finite-width value check (`test_every_primitive_limit_has_a_value_check`). Each limit is a composition of tape operations (bilinear moments, smooth maps, fixed linear maps, a selection), so a check of the composition covers the
backward pass and the update rules acting on the parameters.

| primitive | limit | what is approximated |
| --- | --- | --- |
| `stop_gradient`, `expand`, `concat` | detach / fixed linear map with a sum over new growing copies / parts placed in zeros, key masks carried | none |
| `shortconv`, `mix`, `hyper_residual` | bilinear moments (a growing sum over the mixed axis is a moment, like `contract`) | series window |
| `sinkhorn`, `pool`, `softmax`, `sink_softmax` | smooth maps (pool is linear in its values), mask-aware | series window |
| `keymask` (window, blocks, topk), `route` | the visible set; top-k by the *lexicographic* order of the score series (`tp/select.py`); route: normalised weights, expert sum over a growing set | exact ties in every kept order broken by position, counted and reported (`LimitModel.issue`); the selection is fixed within a pass and has no gradient |
| `grouped` | inherits `Linear.limit`; a fixed group is one Gaussian matrix per member, a growing group one matrix with the group among the output dims | Muon on a growing group: per-member quintic (`Orthogonal.per_member`, `test_grouped_heads_limit[muon]` against finite width) |
| `delta_rule` | the scan unrolled over positions into tape ops | series window across T steps (the test uses T = 6) |
| `depth_stack`, `depth_push`, `depth_read` | linear maps and bilinear reads over the stacked sources | series window |
| `lerp`, `offset` | made executed ops with limits; an `offset` with a *table* raises `NotImplementedError` | table offsets unsupported |
| `dropout` | the mask as a series `1 + r^e * noise` (per example or per coordinate); `training=False` is the mean field | the mask's noise is a Gaussian at its own order (CLT), not a Bernoulli |

Infrastructure the limits needed (`tensor_engine/tp/`): boolean `-inf` masks outside the series (`Node.mask`, `Primitive.limit_masked`), `Tape.detach` / `concat`, `select.topk_mask`, a stacked broadcast with a growing group,
`LimitModel.issue`, `noise()` (two forward passes with independent masks), several loss inputs seeded in one backward pass, Adam in the eps-dominated regime, `Series.flush` (rounding noise below the leading order zeroed,
rtol 1e-10) with the backward pass pruned to `BACKWARD_WINDOW = 1/2`, column normalisation in `GaussianMatrix._apply`. A run that leaves the bounded regime (tanh / sigmoid input growing like a power of r) is reported by
`compare` as `LIMIT SATURATES` and stops instead of raising.

**Limit bugs found by finite-width checks and fixed (each with a regression test).** (1) A backward sum over a *growing* broadcast dim ignored the parity, or (`expand` into new heads) was not scaled at all; now `Tape._summed`:
an even order is base x mean (one power of r per growing dim), an order odd under some source (exactly zero mean) is its CLT fluctuation sqrt(n) x rms, a random variable of the limit (`test_expand_over_growing_heads_limit`: the
shared value's gradient was 59% off at r = 16 without the factor, 13% with it, tolerance 14%). The same sum over a *repeated growing axis of a fixed-size feature* (GQA with fixed kv heads) was 2.7 times too small at r = 64
and fell like r^-1 instead of r^-1/2 against finite width (`test_expand_repeating_a_fixed_kv_dim_sums_the_gradient_over_the_growing_heads`). (2) Rounding-level gradients (Sinkhorn column annihilation) amplified by Adam
(`Series.flush`). (3) Adam when eps dominates the gradient. (4) `GaussianMatrix` ill-conditioning. (5) An Adam / Muon damping whose coefficient exceeds the gradient only beyond r = 1e6 (`updates.REACH`; typical crossovers
1e7-1e20) is not "the limit r -> infinity" a run can see: those steps are taken undamped and the crossover reported (`damping` row) instead of series with coefficients of 1e9 that made the second step meaningless and Muon raise.

**Engine bug found by running the replicas (fixed generally).** `torch_ops.gain` multiplied `w` as a *suffix* of x's dims, but a gain over a *leading* feature dim (K3's per-head `A` of shape (heads, 1) on a (heads, head_dim)
tensor; any per-head temperature) varies along the dim before the last: with equal sizes it silently multiplied the wrong axis, otherwise it raised. `primitives/gain.aligned` lays `w` out by dim and every executor goes through
`Gain.run` (`tests/test_executor.py::test_a_gain_over_a_leading_feature_dim_is_not_taken_for_a_suffix`). K3 replica numbers computed at virtual 4 before the fix probably ran the wrong multiply.
**Frontend:** feature slices are executed (`Reshape.slice(..., select=)`, recorded for `x[..., a:b]`, `split`, `chunk`; the DeepSeek replicas could not run before); `tests/golden/execution.txt` changed in exactly 21 lines.
`GraphModel` runs frontend-traced graphs (`torch_model._Params`), so the replicas' finite checks use the shipped path (`experiments/tp_finite_slopes.py`).

### Round 2: the limit's Monte Carlo residue removed at its source

Round 1 left ~250-300 step-0 gradient rows per replica run as "Monte Carlo residue" (filtered by `--robust`). Measured edge by edge along the tape: the first edges whose leading order exceeded the engine's were law-of-large-numbers
sums (`mix`, `hyper_residual` gating gradients, sums over copies) with a significant-looking *sampled* mean at r^1 x r^-1 = r^0 whose true mean is zero. Three changes, in order of what they achieved:
1. *Parts of different parity stay apart* (`series.Term.parts`, at most `MAX_PARTS` = 6, beyond which the two weakest merge): a sum of terms odd under different sources is no longer one mixed term. Exact, but did not remove the
   residue alone (DeepSeek-V4, P = 8: 150 TP-larger rows before and after).
2. *A CLT fluctuation is a global constant for a later coordinate-wise moment*: sum_j G h_j = G sum_j h_j is zero exactly when sum_j h_j is. Also not sufficient.
3. *Null-calibrated resolution of the sums parity cannot prove zero* (`Tape._split_null`, `_summed_map`). The remaining zero means are not symmetries but Stein / orthogonality facts (E[g F] = sigma^2 E[g'] = O(1/n)
   for a gradient against the activation it is a function of; a gradient orthogonal to a normalised vector); their sampled mean is noise of order N^-1/2 that the growth factor r turns into a spurious larger order. A sum over the
   V particles of a growing dim is split by its self-normalised statistic |sum| / sqrt(sum of squares): within the threshold of zero it is a *zero-mean sum* (its CLT fluctuation r^(power/2) kept), beyond it the LLN. A threshold of
   4 let ~1 entry in 2e4 fire while a run tests ~5e5, and the false alarm multiplied by r gave 18 spurious "TP larger" rows on DeepSeek-V4 at P = 32; at 6 they are gone. 83-87% of the backward-sum entries on the replicas are
   within 6 s.e. of zero (a `resolution` row reports it).
**Limitation (stated, part of every result):** a true mean smaller than ~0.5 of the term's standard deviation at V = 100 particles is read as zero, so an "O(0.1) correlation x r" sum would be read as a CLT term; the
resolution improves as V^-1/2.

**The threshold is derived in round 3** (`tp/nulltest.py`, replacing the constant `NULL_Z = 6`). T = S / sqrt(sum x^2) of a zero-mean sum of independent symmetric terms has P(|T| >= z) <= 2 exp(-z^2/2) for any number of
terms. The run's family-wise false-alarm rate is held at alpha = 0.05; since the number of tests is unknown when the first is made, tests are spent in epochs (epoch k holds 4096 x 16^k entries at level alpha / 2^(k+1)), so
z solves n 2 exp(-z^2/2) = alpha / (2^(k+1) B_k) and the union bound gives alpha for any number of epochs: z = 5.0 to 6.3 for N = 4e3 ... 1e6 tests (the replicas report 5.0-6.3). Every gradient row carries its resolution floor
(`Row.floor`, the smallest mean/sd ratio told from zero, z / sqrt(m - z^2); infinite while m <= z^2). Calibration (`test_null_calibration_of_the_resolution`): no false alarm in 4e4 sums for Gaussian and heavy-tailed
symmetric terms (a product of two Gaussians), 2 exp(-18) = 3e-8 bound, < 5e-4 measured on 4e6 draws; a real mean of one standard deviation per term at V = 100 is resolved in > 97% of entries; **a skewed null (a centred
exponential) is outside the bound** (its largest statistic is within 5% of z: a few percent of runs would fire). The update rules' inner products can be tested the same way (`LimitModel(test_updates=True)`,
`--test-updates`) but it is **off by default**: at V = 2 its floor reads the weak real means of an update's sums (mean/sd ~ 0.3 over P = 8 positions) as zero (with the test on, K3 residual Adam moves 7 delta rows to r^-1/2,
K3 AttnRes Adam 19, SGD 23; the finite slopes over widths 64-512, -0.35 to -0.52, lie between the two readings, pre-asymptotic below r ~ 10, so neither is confirmed). No residue of an update sum has been found, which is absence
of evidence at V = 2. `GaussianMatrix`'s Gram sums cannot carry residue to another order (columns scaled to unit RMS, Cauchy-Schwarz bound: `test_gaussian_matrix_gram_residue_stays_at_the_order_of_the_vector_it_acts_on`).

**Init-scale readings in `compare`.** The rules size updates for the training-scale gradient (`Assumptions.gradient_scale`); at init the gradient can be smaller (a CLT sum where training builds a coherent one), and an
update linear in the gradient (SGD) is smaller by exactly their ratio at its first steps. `compare` judges an SGD update / delta row against the engine's claim shifted by the init-scale gradient exponent
(`init_gradient_shifts`) and says so in a `note`. **This resolved T9's two open rows**: `tests/test_propagation_prereg.py::test_the_limit_checks_the_derived_reading_where_it_differs_or_is_new` is a real test (the xfail is removed) for
`two_heads_detached` (68/68 agree under the derived reading, so the stop-gradient head's limit "refusal" in T9's first reading was Monte Carlo residue) and `gqa_fixed_kv` (51 rows, 0 bad: GQA's `W_k`, `W_v` gradients agree at the init
scale once the expand sum is right, and the updates agree at the init-scale gradient; the training-scale reading, a coherent sum over the query heads, is not reached within 3 steps).

### The replicas against the limit (limit trained 1 step; V = 2 virtual particles per base unit, mup gauge, base lr 0.02, depth ratio 2, batch 1; limit seed 0; round 3)

| replica (P positions) | Adam | SGD | Muon |
| --- | --- | --- | --- |
| K3 residual (P = 8) | 917 rows: **915 agree**, 2 notes | 916: **901 agree**, 15 notes, no saturation (round 2: saturates at step 1, 9 TP-larger) | 917: 56 update rows, rank convention (class D) |
| K3 AttnRes (P = 8) | 944: **942 agree**, 2 notes | 943: **919 agree**, 24 notes, no saturation (round 2: same 9 + saturation) | 944: 56 update rows, class D |
| DeepSeek-V4 (P = 32), symmetric | 634: 27 TP-smaller + 8 exactly zero (class A) | 633: 41 + 8 (A; 25 notes) | 634: 47 + 8 (A + D) |
| DeepSeek-V4.1 (P = 16) | 695: 34 + 8 (A) | 694: 54 + 8 (A; 24 notes) | 695: 54 + 8 (A + D) |
| DeepSeek-V4, symmetry broken (`--randomize`) | 663: **661 agree**, 2 notes | | |
| `kimi_kda` (the class-C replica) | | 117: **114 agree**, 3 notes (before the fix: 3 TP-larger + saturation) | |

**No row is TP-larger and no run saturates on any replica.** The notes are the init-scale readings and the two Adam / Muon bookkeeping rows (resolution, damping). Two training steps (one run each): K3 residual SGD 1563 rows, all agree; K3 AttnRes SGD
1617 rows, 1563 agree, 1 TP-smaller (`wkv_a`'s step-1 gradient r^-1/2 against r^0, an init-scale gradient still present); DeepSeek-V4 Adam 1104 rows, 970 agree, 33 TP-smaller gradient rows + 8 exactly-zero update rows (class A only; every
delta row agrees); V4.1 Adam 1206 rows, 1060 agree, 48 + 8 (class A). The old K3 `delta_rule_1`, depth-read, MoE-gradient and V4.1 `dec.0.moe.hc.*` rows of round 1 were Monte Carlo false alarms and residue, not engine or limit bugs.

What remains, each with finite-width evidence (GraphModel / nn.Module, 3-4 seeds):
- **A. Value symmetry of the streams at init (stated assumption `DISTINCT_STREAMS` on `hyper_residual`).** The mHC read gates (`hc.base_pre`, `alpha_pre`) and the final collapse have step-0 gradient r^-1 in the limit against
  the engine's r^-1/2, their first-update rows follow, and the mixing gates (`alpha_res`, `base_res`) have an exactly zero first update. Mechanism: the n streams are identical copies of the embedding, so a read gate has the same
  gradient <g, x> for every stream and a mix feeding a normalisation has g orthogonal to its input, (sum_s A_s) <g, x> = 0 exactly (the limit has no first-layer gradient; the finite float32 network 1e-3 of the next block's). In later
  blocks the streams differ only through the dynamic gates (alpha ~ 0.01). Finite DeepSeek-V4 (3 seeds, widths 64-512): `collapse.base` slope -1.07, `collapse.fn` -0.96, `base_pre` of block 1 -0.97, res gates 1e-9 against base_post 1e-3;
  with the static biases drawn at random the same gradients are ~100 times larger with slopes -0.49, -0.47, -0.55: the engine's exponent. The limit with the symmetry broken agrees on every row. Verdict: a stated assumption
  difference, not an engine bug: the engine's value is the generic-stream exponent and an upper bound at the symmetric point. **Round 3 derives the exact part**: `onset.first_block_null` (`Primitive.copy_flow` and `equivariant`, the forward
  half: which tensors are identical copies; then the same `invariance` sweep at the copies, `onset.invariant_params(graph, copies)`) gives the parameters whose gradient in the first block of their stream is identically zero at every step: on the mHC conformance graph `{S_pre, W_pre, S_res, W_res}`,
  DeepSeek-V4 `blocks.0.csa.hc.{alpha_pre, base_pre, alpha_res, base_res}`, V4.1 `enc.0.attn.hc.{...}`; the symmetry-broken control, a non-normalising reader and the non-mHC graphs give the empty set. Not derived: the *onset* "nonzero from
  update 2" of the mixing gates in later blocks and the r^-1 of later read gates (second- and first-order effects of the streams' deviation from copies, r^-1/2 at init and O(1) after one Adam update); `DISTINCT_STREAMS` remains
  stated for them. A limit artifact found on the way: with random static biases the limit's step-1 gradient of the *first* layer's read gate is 9e-5 at order r^0 where the finite network has 1e-10, because the backward differentiates at
  the leading-order inputs and a norm's radial identity breaks at lower orders once a series has several (step 0 is exact zero; not fixed).
- **D. Muon's update rank (documented, `test_muon_updates_are_finite_rank_in_the_limit`).** The engine's `Structure.FLAT` update has rank ~ n and entries n^-1/2; the limit's has rank <= B x P and entries n^-1, with the same
  action on the inputs (every delta row agrees). All Muon rows are this one pattern.
- **C. SGD on K3's per-head q / k / v projections: round 2's heavy-tail attribution is replaced (engine fix, general).** Round 2 attributed the over-stepping to E[1/|o|^2] = infinity at the delta rule's first position. That tail is real
  (the output gradient has max / median 40-2500 over (position, head) vectors, largest at the first position) but is not what over-steps the projections. On the smallest graph that has it (`KDAOnly`, replica `kimi_kda`) and a five-op
  graph (`tests/test_gradient_peak.py`) the limit has the same row with no sampling extremes, and its gradient rows agree with the engine's *init-scale* derivation (`grad wq` r^-1/2 at step 0) while the lr was sized from the
  *training-scale* one (r^-1). A normaliser divides its gradient by the size of its input, which is smaller at init (the projection's output starts at n^-1/2; the first update makes it Theta(1)), so the init-scale gradient can be the
  LARGER one, against `gradient_scale`'s premise; an update linear in the gradient (SGD) is then too big by exactly their ratio at its first step, r^1/2. Slopes of the output change after one SGD step (five-op graph, 3 seeds, ratios
  1-64): `W_r` +0.49 and `embed` +0.52 with the training-scale lr, -0.01 and +0.02 with the new rule; Adam and Muon identical with or without it. The rule: `ParamResult.grad_init` (the init-scale gradient, computed in `derive_for`
  only for optimizers whose update grows with the gradient, `Optimizer.noise_powers` degree > 0), `ParamResult.grad_peak` (the larger), and `Chain.lr` sizes such a transform from it. Derivation dump byte-identical (no SGD derivation
  in it has an init gradient above the training one); `SGD_PEAK` is a stated assumption of the SGD transform: the stable and the maximal step cannot both be met with one lr, and after the first steps these parameters' updates are below
  their maximal size by the ratio, the price of stability. The tail itself does not reach the projections at a power law (at position 0 o_0 = beta (k_0 . q_0) v_0 is a scalar times a vector, so the normalised output ignores the scalar and
  the gradient to q_0, k_0 is exactly zero; position 1 gives a logarithmic divergence only); the finite K3 slopes of `delta wk`, `wv` above the deterministic prediction are within the noise of RMS statistics of heavy-tailed entries,
  not separated. K3 itself was not re-measured at finite width after the fix beyond the limit's rows.

### Part B: dropout leftovers

- **Frontend.** `nn.Dropout`, `F.dropout`, `F.scaled_dot_product_attention(dropout_p=)` (a dropout on the probabilities) and drop-path (the engine's `drop_path`, timm's `DropPath` / `drop_path`, torchvision's
  `StochasticDepth` / `stochastic_depth`) trace as dropout ops with the rate from `builder.factor(sqrt(p / (1 - p)))`. Refused with `FrontendError`: torchvision mode "batch", timm `scale_by_keep=False`, hand-written random masks.
  Eval mode and p = 0 are the identity; the old pass-through lists were removed.
- **Limit and nondegeneracy.** `Dropout.limit` (above); `nondegeneracy.py` classifies "Nnoise" channel rows as class "noise" (penalty 10) mapped to the op's noise delta phase, so they cite `dropout_noise` and report it attained. The
  limit's noise orders (`LimitModel.noise`) agree with `Derivation.noise` for the MLP's hidden tensors (r^0) and the stack's width exponents; the MLP's logits row is flagged residue (coefficient 0.095 -> 0.046 -> 0.024 as particles quadruple).
- **Attention-probability dropout and its sequence-length rule.** Row t of the output is sum_k m_k p_k v_k / q; the noise is a sum of independent terms of variance rho^2 sum_k p_k^2 |v_k|^2 with rho^2 = (1 - q)/q. What scales is
  sum_k p_k^2: 1/K for spread weights (the engine's `SPREAD_ATTENTION`), ~1 for sharp ones; with values common to the keys the noise / signal ratio is rho K^-1/2 (spread) or rho (sharp). The engine has no rule of its own for this:
  `DROPOUT_NOISE` on the probabilities composes with the attend's sum over keys to give noise seq^-1/2 against the trained output scale 1 (`test_engine_derives_the_attention_probability_rule_from_the_primitive_rules`); the spread
  assumption is in `Derivation.stated`. Checks (`tests/test_dropout.py`): the formula against Monte Carlo at T = 16 / 64 / 256 within 6%; the measured slope of noise/signal over T = 16..1024 is -0.50 (spread) and 0.00 (sharp);
  the shipped path (three seeds, T = 16..128) has slope 0 as the engine says. The measured signal falls a little slower because nearby positions' values are correlated (`Assumptions.value_independence`).

### Weaknesses

- The resolution floor (above): the replicas' clean agreement is "no contradiction at this resolution". The skewed null is not covered; the update rules' sums are untested by default.
- `Term.of` keeps at most 6 parts per order; the lost exactness is bounded by their share, not measured.
- Replica runs: one limit seed each, P = 8 / 16 / 32, V = 2, one training step (two-step runs once, above); "the engine's order from step 2" for the mHC gates rests on round 1's P = 8 two-step runs. The HyperP / sphere presets were not run.
- Class A: later blocks' r^-1 read-gate gradient, the collapse gates and the mixing gates' onset are explained by hand and remain stated. Class C: the tail (an RMS over finitely many entries dominated by a few extremes) is not an engine quantity.
- `offset` with a table raises. The finite side of `limit_vs_finite` is `GraphModel` on hand-built graphs.
- Pre-existing failures at the merged baseline e03ae8a (not caused by round 3): `tests/test_copy_sum.py::test_the_tp_limit_has_a_common_part_at_step_one_iff_the_consumers_train[sgd]` (limit values 0.102 / 0.060 at r = 16 / 64,
  expected flat within 1%; identical on a clean archive of the baseline; the [adam] variant fails the same way with round-3 code) and the `tests/golden/execution.txt` float32 drift.
- General engine changes outside the limit (round 3, asked for by the lead): `solve.py` (`grad_init`, `grad_peak`), `calculus.py` (`Chain.lr`, `SGD_PEAK`), `onset.py` (`first_block_null`), `primitives/base.py` hooks for copy symmetry. **Consolidated in the integration pass (2026-10-05):** T11's `null_shifts` / `null_param`
  and T12's `scale_invariant` / `free_inputs` are one hook, `Primitive.invariance(op, out, copies)` (per operand, the loss's invariances `ANY` ⊇
  `SCALE`, `POSITION`, `KEYS`), with one reverse sweep `onset.invariant_params` (every-block zeros without copies, first-block zeros at the copies,
  `first_block_null` their difference); T9's `sums_copies` folded into `copy_axes(op, repeated=True)`. `equivariant` / `copy_flow` remain (the
  forward half: which tensors are copies). Old against new on 56 graphs: identical zeros and `copy_common`; derivation dump byte-identical.
- `test_copy_sum[sgd|adam]` (failing after the T12 round-2 merge) was a limit bug, fixed in the integration pass: with parity parts kept apart, a part
  that flips sign with a random weight was read as zero-mean over ANY growing dim, though a weight shared by every copy (V, in x slot) gives it a nonzero
  mean over the copies (the spurious coefficient grew like sqrt(particles): 0.27 / 0.36 / 0.48 at 128 / 512 / 2048); `Layout.add_source` records each
  weight's dims and a sign-flip zero is kept only for sums along them (tape, series, `GaussianMatrix`, `FiniteRank`, `AdamPairs`); and
  `GaussianMatrix.parts` keeps its Gaussian and Z-dot parts apart. The test's "flat in r within 1%" premise was the old reading's: the limit is an r^0
  term (consumers train) plus r^-1/2 (finite Adam shows the drift, 0.023 / 0.020 at r = 16 / 64); regression test
  `test_a_weight_is_a_parity_source_only_of_sums_along_its_own_dims`.
- Full suite after round 3: 4022 passed, 96 skipped, 4 failed, 34 errors, then the one new failure fixed (`kimi_kda` has no experts: its own run / trace test). Remaining: `test_behaviour_dump[execution]` and `test_copy_sum[sgd|adam]` (the latter fixed in the integration pass, above),
  and the 34 `tests/test_xarch_smoke.py` errors (the byte-level text data is not on the box). The derivation dump passes byte-identical: the SGD peak rule changes no derivation in it.

## 2026-10-05 — Repository review: execution-layer bugs fixed

A whole-repository automated review (read-only), with each finding verified against the shipped code,
found 10 problems. Nine were real; one (SOAP's second moment at a basis refresh) is a convention. None were in the
derivation; all were in the execution layer, which has no Lean or differential backing: the torch frontend, codegen,
the optimizer executors and validation. None affected a shipped preset or experiment; each bit on a path a user could
take. Fixed over several review rounds (every fix diff reviewed separately); a retroactive review of the PR #3 and T14
fix commits found and fixed one more regression (generated `set_multipliers` imported the engine).

**Frontend and codegen.**
- Gauge multipliers were never applied by `Traced` or the generated file: a traced model in the unit or synthesis gauge
  was a different network (pre-activations ~1.9x at width 128). `apply_multipliers` now parametrizes every parameter
  use (tied uses, biases) and applies `free` module factors (closes P3.19a); unit and μP gauges give the same forward and
  updates through `Traced` and the generated file. Setup calls work in any order; non-unit multipliers on pretrained or
  constant-map parameters are refused (a checkpoint stores values in its own gauge).
- Parameter-only expressions collapsed to their first parameter (`x * g.square()` traced as a gain on g; `a + b`
  dropped b). The dispatch is now structural: storage-sharing views and metadata pass through; an elementwise map of
  one parameter is accepted only with a fixed O(1) constant init, finite nonzero f and f', a diagonal Jacobian checked
  at the actual init (single positions plus a dense perturbation, on a float64 copy, RNG untouched) and a unit
  multiplier, and it adds the stated assumption "regular map of a constant parameter"; everything else (reductions,
  scans, floor / sign / round, active clamps, copies, multi-parameter arithmetic) is a named `FrontendError`. HDiT's
  `scale.sqrt()` is an instance of the rule.
- `init_` no longer overwrites pretrained parameters; `F.normalize(p != 2)` is refused; a `F.rms_norm` weight is its gain.
- `codegen.generate` refuses rules that are not a plain per-parameter step (`Rule.plain_step`, required; an executable
  entrywise transform with no manifold) instead of emitting AdamW-style groups for sphere / Muon / preconditioner rules.

**Optimizer executors.**
- Weight decay was accepted and ignored; it is executed on free groups (AdamW's convention) and refused on spheres.
- SOAP keeps its second moment attached to the eigenvalue rank at a basis refresh (no transport); stated as an
  approximation (11-14% update difference from a diagonal-preserving transport on a synthetic stream) and pinned by a test.

**Validation.** Conformance silently dropped NaN, infinite, missing or unexpectedly zero measurements (`abs(nan) > tol`
is false). Every conformance case now requires the measured quantities to equal the expected set at every width (frozen
parameters and detached outputs excluded by gradient reachability, not op names), and a zero is skipped only when the
engine predicts it. The norm rules' ε-dominance condition (mean square far above the executor's eps 1e-12) is a stated
assumption (`NORM_EPS_DOMINANCE`), the single source of the regime in the generated Lean doc comments.

**Process.** The automated reviewer's reports were not reliable on their own: twice a diff said its tests passed while the suite here
failed deterministically, one removed "dead" code that three places read, and one fix removed a memory bound an
earlier round had asked for. Each was caught by the full suite on this machine or by the separate reviewer.

## 2026-10-04 — Uniqueness, part 2: why the certificates said what they said, the two desiderata as constraints, order independence up to a certified gauge (cloud task T8)

Continues "2026-10-03 — Is the derived parameterization unique?" (PR #1). Code: `tensor_engine/uniqueness.py`, `tensor_engine/desiderata.py`, `claims/solver_certificates.py`; Lean `Solver.uniqueOk` / `Uniqueness.Sound`; tests
`tests/test_uniqueness_anomalies.py`, `tests/test_desiderata.py`, `tests/test_uniqueness.py`. In short: both anomalies have one mechanism each, pinned by an intervention; the two implicit desiderata are now constraints; every
certified derivation is order independent up to a certified gauge; and alpha = 1 follows from non-laziness given the stated depth alignment, which settles that the solver's order was standing in for a desideratum.

**Part A: the anomalies (all tests run on the pure order, `Assumptions(desiderata=())`, which is what the 2026-10-03 analysis studied; binding rows are read off the exact dual, `sc.exact_dual`).**
1. *Grouped K/V removes the attention branch's depth trade-off on depth alone, not on depth + width.* With a fixed number of kv heads K's projection has a width exponent (readout-like, sigma n^-1), so the norm after K reads an input
   whose exact scale is not 1. `Norm.delta` writes the relative change as `gain + dx - x` only when the input's exact scale is 1 on every axis; otherwise it writes the saturated bound `gain`, which has no mu in it. The
   branch's change through the scores is then an init-only quantity bounding alpha[res_attn] <= -1 whatever the block's mu are: on depth alone there is nothing to trade. On depth + width the same chain has width slack +1/2 (the
   attention output carries V's scale n^-1/2) that the combined variable spends, so the trade-off with mu[ln_attn] (and mu[W_o], alpha[res_mlp]) is back on a ray whose depth part is still determined. Interventions: the plain
   (non-grouped) model has the choice on depth, the grouped one does not; the slack of exactly 1/2 is the difference of the two `_alone` values; restricting alpha[res_attn] to depth leaves the trade-off, so the slack is spent
   by any variable free on width.
2. *nGPT's bounded sigma[unembed] against the embedding lr and the residual steps.* The normalised stream has exactly unit scale, so logits at init need sigma[unembed] <= -1/2; the readout also reads the stream's *change*
   coherently (propagation share 0, the whole change built; formerly the `spectral` reading), Dprop[unembed] = S + sigma[unembed] + 1 <= 0 with S the stream's change set by the embedding and the steps' updates. The order maximises
   those first (S = 0) and is left with sigma[unembed] = -1; lowering all of them by 1/2 buys -1/2. The first constraint caps sigma[unembed] at -1/2 whatever S is, so the trade-off is bounded. The alternative point changes
   forward[unembed] by +1/2 (logits Theta(1) at init instead of n^-1/2), moves the stream, embedding and blocks n^-1/2 less per step, and makes the embedding's and steps' gradients n^1/2 larger.
   **On "HyperP's unembedding multiplier may let logits grow as sqrt(width)": in this model nothing grows.** Both points keep every tensor O(1) (logits n^-1/2 or Theta(1) at init); a readout of width-independent init (sigma = 0:
   logits n^1/2 at init, the ArchScale code's) is stable for no choice of the other scales. The engine does not support logit growth as sqrt(width) at any stable point of the nGPT-style model; the trade-off is about how *small*
   the logits start. This is a statement about the engine's model (unit stream, spectral propagation through the readout); if the code's logits do grow, one of those differs there. alpha[unembed] is not in the width solve's gauge
   (only W_v / W_o and the q/k norms are), so a multiplier-gauge reading is not what the certificate says. With the desiderata the choice is gone: non-laziness holds the embedding's and the steps' update scales, so
   sigma[unembed] = -1 is determined (`test_non_laziness_resolves_the_readout_choice`).

**Part B: the two desiderata are constraints (`Assumptions.desiderata`, `desiderata.Desideratum`; `Derivation.stated` lists "nondegenerate reads" and "non-lazy tensors"; default on).**
- *nondegenerate:* a tensor an op reads through a saturating function (found generically: the op's rule requires it O(1), `ctx.require_le(x, ONE)`, so it is *read*; not by name or role) has init scale Theta(1), at least where the exact
  scale is a single term. *non-lazy:* every computed non-stream tensor's own change is at least its init scale (`Derivation.lazy()` empty). Both are lower bounds on a max of terms, so each is a *disjunction*; the solver takes the
  lexicographic maximum over the union by case split (`desiderata.enforce` / `split`, one subproblem per alternative; a relaxation that is unbounded is split on a desideratum reading a variable of its unbounded ray before it is called
  unbounded). A solution is accepted only if it satisfies the exact check (`desiderata.violates`); otherwise the pure order's solution is kept and `Derivation.unmet()` reports the failing desideratum per tensor, never silently.
- *Attainment is read from the claims, not a primitive hook.* The desiderata are lower bounds, which an upper bound that is not attained cannot support. `Claim.unattained` (a reason, empty by default) marks a claim whose exponent is
  an upper bound not attained in the configurations the engine builds; `solve._build` logs the claims each op's rules evaluate (`claims.core.claims_used`) and imposes no desideratum through an op that read an unattained claim.
  Only `SINKHORN_STEP_DERIVATIVE` is marked (the backward annihilates the column-constant part of the mixing's gradient for streams that are copies). Without it mHC's residual multiplier moved from L^-1 to L^-3/2 and 8
  hyper_residual conformance deltas disagreed with measurement (e.g. `delta xh engine +0.00 measured -0.34`); with it mHC is unchanged and conforms. (`claims.positivity.ATTAINS` cannot serve: its "upper_only" means "no lower-bound
  claim proved in Lean" and marks all 20 `linear` delta entries. A first version had a `Primitive.bounds_attained` flag; the lead asked for it to go.)
- *`derive` reports undetermined objectives*: `Derivation.undetermined()` (trade-offs the constraints do not decide, with witness), `gauge()` (certified symmetry directions), `degenerate()`, `lazy()`, `unmet()`.
- *Certificates certify what ships.* `capture` keeps, per solve, the last of its repeats; where `derive` enforced the desiderata the accepted enforced solve replaces the order's attempt (`LexSolve.enforced`, `Derivation.enforced`). Every
  certificate carries `lex`: one proof tree per objective, in the engine's order, bounding it by x* over the points of S (the rows and the desiderata, a union) agreeing with x* on the pins and the earlier objectives, so x* is the
  lexicographic maximum over S whether S is the rows alone or an enforced union (Lean: `lexMaxS_of_lexOk`, first conjunct of `Uniqueness.Sound`; the rows' dual multipliers per step are kept only for solves the rows alone certify,
  `Certificate.branched`). **11 certified derivations, 51 solves** (the 10 earlier and `PrenormTanhHalfSgd`, a pre-norm tanh stack with an imposed alpha = 1/2 under SGD whose depth solve is an enforced one: block init L^-1/2),
  442 bounds and 442 maximality bounds, **every solve order independent up to a gauge (0 choices), 58 gauge directions** (MlpAdam 2, MlpPositionsAdam 4, DeepTransformerAdam 8, TransformerAdam 11, AttentionScaledAdam 9,
  DeepTiedAdam 9, NgptAdam 3, DeepGqaAdam 8; the tied embedding's runs through `Frozen` norm-input constants; three MLP files 2 each). No real derivation needed a split to prove maximality: a scan of 16 models found enforced
  solves only in the pre-norm tanh stack (alpha < 1) and the dropout MLP with a pinned SP init, and at both the enforced point is the maximum of the rows plus the single-alternative desiderata. The branched proof is exercised on a
  synthetic union where the rows' maximum (1, 1) violates a desideratum and the union's is (1, 0) (`test_an_enforced_solve_is_certified_as_the_lexicographic_maximum_over_the_union`; Lean `Controls.branched`, with `check` rejecting it).
  **A derivation with a choice the desiderata do not remove:** the dropout MLP with W_out and W_h1 pinned to SP has one undetermined entry (sigma[W_in] against mu[W_h1], which rises without bound as it is lowered; the witness is exact),
  so "order independent up to gauge" is a property of the 11 certified derivations, not of every model; the engine reports where it fails.
- *The quotient claim: what is proved, and exactly what is not.* Proved in Lean for every certified solve (`Uniqueness.Sound`, `Solver.<Name>.unique`): (i) x* is the lexicographic maximum over S in the engine's order; (ii) with the
  pivots fixed at x*, every priority order over the other objectives has x* as its lexicographic maximum, and every maximum agreeing there has x*'s values (`lexMaxS_order_free`); (iii) the stronger `pivots_first`: any order that lists
  the pivots first in the engine's relative order and then every other objective in any order has x* as its lexicographic maximum over S and no other values; (iv) the orbit: x* plus nonnegative multiples of *all* the gauge
  directions together stays in S, keeps the pins and the loss's tensors, and keeps the slack of every exact row unchanged. **Not proved, and not true as stated:** "every order's lexicographic maximum lies in x* + span(gauge) and every
  orbit point is equally optimal". Lowering a pivot by d does not give the other objectives their orbit values for free (MlpAdam: with sigma[W_in] lowered by 1/2 sigma[W_out] can rise by 1/2 only if mu[W_in] is lowered with it:
  `test_the_gauge_orbit_is_one_sided_not_a_product`), so S is not the product of the orbit and the slice at the engine's pivots and the bound "objective <= its orbit value given its pivots" fails on 12 of the 51 solves; an orbit point
  with a pivot lowered is not the maximum for the engine's order, so "equally optimal" holds for training (a symmetry), not for the lexicographic order. What survives is measured: over random priority orders every lexicographic maximum
  that exists lies on the orbit on every objective (`test_every_order_that_has_an_optimum_lands_on_the_gauge_orbit`: 0 outside, 4 derivations; the other orders are unbounded, a `DerivationError`, never another answer). A proof needs the Pareto
  frontier of S, a union of polyhedra, to lie on the orbit.
- *Each gauge direction is a symmetry of the derivation's tensors* (`uniqueness.symmetry_problems`, by `solve.evaluate` at x* and x* + direction, exact scales, not the LP; tests for all 58 directions, single axes and rays): every tensor
  a saturating op reads and every tensor the loss reads keeps its forward scale, change and gradient; at every op with several terms all terms move by one common amount; the direction moves some tensor and no change grows. Only tensors
  that power-law ops read alone move, so the nondegeneracy desideratum is right as stated. The check can fail (controls: the relu MLP's gauge on the tanh MLP moves its pre-activations).
- ***alpha = 1 follows from non-laziness, conditionally*** (`test_the_depth_exponent_follows_from_non_laziness_and_the_stated_depth_alignment`): a block's own change is bounded by the coherent depth sum of the blocks' stable updates
  (L x own <= 1 when own updates add coherently); non-laziness asks it to be at least the block's init scale, so the multiplier is at most L^-1, hence exactly L^-1, with no pivot and no choice left for the order. With
  `depth_alignment` / `local_depth_alignment` INDEPENDENT the same derivation gives L^-1/2, determined too (Complete(d)P's side; DILUTED and ALIGNED both give L^-1). So the exponent is the desideratum *plus* the stated depth alignment;
  the desideratum alone does not pick between them. The default alignment is the measured one (own updates add coherently); the incoherent case remains a hypothesis for real training. Without the desideratum the pure order picked
  alpha = 1 as an unreported choice (`d.undetermined()` now reports it).
- *Exact vs the relaxation S.* The desiderata read the LP's bound variables where no exact scale expression exists, so S relaxes the exact set in its auxiliary variables; but S contains every exactly stable point that meets the desiderata
  exactly, so a bound proved over S holds over the exact set, and x*, which is exact (`unmet() == {}`), is the exact set's lexicographic maximum for the 10 certified derivations that meet the desiderata (TransformerAdam's forced
  nondegenerate violation is held to its level, as before). Each choice witness is checked exact (`Tradeoff.exact`, `uniqueness.exact_at`; `test_every_witness_is_exact`).
- *Behaviour dump byte-identical.* (It failed once during development because the S-lexmax gamed the relaxation's auxiliary variables and moved rules; the fix is that an enforced solution is accepted only if exact.) With the
  desiderata on by default a derivation changes only where the pure order left a tensor lazy or a read degenerate and an exact point fixes it:

  | Model | Pure order | Default | Evidence |
  |---|---|---|---|
  | imposed alpha < 1 (pre-norm tanh stack, SGD) | blocks lazy, init depth-free | W init L^(alpha-1), block output L^-1 | `test_an_imposed_alpha_below_one_moves_depth_into_the_blocks_init`; alpha = 1 untouched; `test_claims_prenorm_limit` / `test_claims_residual_limit` (the Lean network is the lazy Depth-muP regime) derive with `desiderata=()` |
  | dropout MLP, SP init pinned | lazy (kernel) regime | non-lazy: readout update aligned, logits' noise ratio n^-1/2 as muP | measured (CPU, 3 seeds, 30 Adam steps, widths 64-512): hidden features' relative change slope -0.45 (pure) vs +0.07 (default); h0 -0.48 vs +0.02; logits' noise ratio after training: pure engine 0 / measured -0.02, default engine -1/2 / measured -0.37 (tolerance 0.2) |
  | delta-rule layer, memory declared growing next to a decay gate | gate lazy, W_v sigma seq^-1 | W_v sigma seq^-2, W_decay sigma n^-1/2 | **an inconsistent model** (the gate bounds the memory): along seq (3 seeds) neither derivation conforms (pure 21 of 50 checks off by > 0.25, max 1.33; default 24 of 50, max 1.91); the consistent models (growing memory without a gate; fixed memory with a gate) are unchanged and conform |
  | mHC (hyper_residual + Sinkhorn) | alpha = L^-1, mixing lazy, logits degenerate | **unchanged** | attainment from `Claim.unattained`, above |

  The one-step conformance of the dropout MLP (batch 8, random labels) is off by more than 0.25 on 12 of 24 checks for the pure derivation and 9 of 24 for the default (mostly gradient exponents: the per-sample gradients are nearly
  uncorrelated at this batch), so neither conforms fully there; the laziness itself is what the feature-change slopes measure.
- *Other code touched:* `uniqueness.py` and the certificates use the persistent HiGHS layer `lp.Polyhedron` (the dense `linprog` is gone from `uniqueness.py`); `nondegeneracy.witnesses` covers the desideratum rows (class `desideratum`,
  penalty 100); `Derivation.reads` is recomputed lazily so `degenerate()` also audits hand-written scales; the desiderata code is its own module and `solve.py` differs from the base by 177 lines in 20 hunks, none in `evaluate` or `_backward`.

**What failed / is weaker than hoped.** The full quotient claim is not proved and its second half is false for the lexicographic order. That a gauge direction is a symmetry of the derivation's tensors is checked by `solve.evaluate` in Python,
not Lean (the LP symmetry is in Lean). No real enforced solve branched, so the case-split proof of maximality is exercised by a synthetic union and Lean's control, and `PrenormTanhHalfSgd` is an enforced solve whose proof is leaves. TransformerAdam
keeps a forced degenerate score held to a level. Attainment is read per claim, not per term (an op that evaluates an unattained claim supports no desideratum); only one claim is marked. The desiderata change real derivations of
non-standard models (SP-init MLPs, imposed alpha < 1); `Assumptions(desiderata=())` restores the pure order. The golden `execution` dump fails on a Linux container at the base commit too (torch RNG), unrelated.

## 2026-10-04 — The propagation reading is derived: which part of a change is built through a weight's transpose (cloud task T9)

Three rounds (round 3 was the lead's review: sums over repeated uses, tied blocks, a node instance with a built part). Pre-registered before any rule changed. The knob `Assumptions.delta_propagation` (`spectral` / `independent`) is gone;
every reader was changed. In short: the rule is proved sound at finite width for any share; the share is derived from the graph by a damped, extrapolated fixed point with one solution; engine finding 7 (readouts) is explained,
finding 8 (tied blocks) is derived per stream, GQA's K / V init n^-1 stands (GQA-muP's n^-1/2 breaks at width ~ 1/b), the coherence of a sum over copies is derived per sum; and the shares' constants are NOT predicted (the
coherent coefficient b measures 1e-3 .. 1e-2).

**Pre-registered** (commits 558202d, a254d77; `tests/golden/propagation_preregistered.json`, key `old`): 22 models (18 test graphs: readouts, tied heads, shared QK, a looped matrix, tied-block depth, GQA K/V, LoRA, two readouts of one hidden
state, a stop-gradient readout; and the four frontier replicas) x optimizers (44 entries): the exponents at every contraction under `spectral` (the old default) and `independent`, the Tensor Programs (TP) limit's verdicts under each, and measured
width slopes where the graph executes. Two cases the study missed are recorded post hoc with old values computed afterwards on the unchanged engine: a fine-grained MoE and `tied_roundtrip`.

**The rule.** `rules.propagation_gain(fi, fo, share)` is the exponent of a fixed Gaussian init weight W (fan_in fi, fan_out fo) acting on a change of its input, relative to the change: `max(fi/2, fi - fo/2 + share)`, where share <= 0 is the
size of the part of the change built through W^T relative to the whole change (`None`: nothing built, fi/2 only). That is, exponent(W0 dx) = max(CLT gain + |dx|, coherent gain + |W0^T-built part of dx|). It reads claim `PROPAGATION_SPLIT`
(`claims/trained_rules.py`). `Assumptions.propagation` is `Propagation(shares=((use, Mono | None), ...), default=Mono())` (a use is named by its output tensor; default 0 = the whole change built, the operator-norm bound, what `spectral`
was); `None` means derive it, and an explicit value overrides (audits, dropout noise channels, `init_grads`).

**The derivation** (`provenance.built_parts`, `derive_propagation`). For each contraction use u (fan_in not <= fan_out on some axis; the only uses where the two gains differ) the built part of its input's change is the larger of two
sources, both from the graph's uses of the weight (no role names): (1) *backward through the weight's own orientation*: seed the backward sweep with the INIT part W0^T g of the gradient at the output of every use of the same weight in the
same orientation (`solve._backward(..., seeds)`); each trainable parameter's update has built fraction s_V = (the through-u gradient at V's output) - (the whole gradient there), and the ordinary change rules are re-run with every update scaled
by its s_V (Adam / sign / Muon / SGD respond to a part of a gradient in proportion to its relative size). (2) *forward through the other orientation* (`provenance._built_through_opposite_uses`): a use v of the same weight in the opposite
orientation rotates every change of its input by W0^T, and what it outputs meets W in u (W W^T z is the coherent sum, however z was made); a lookup's input does not move, so a tied head's other orientation adds nothing. No primitive knows
about either: every delta rule propagates the built part as it propagates any change. **The fixed point** (`solve._derived_propagation`, also in `evaluate`): iterated from a start; where the map oscillates (slope -1) the step is
halved and now extrapolated (`provenance.extrapolate_propagation`: Aitken on three damped iterates, per use and per axis), and the extrapolated shares are checked to be a fixed point (halving alone approached 0 as 2^-k and reported "did not settle").

**1. Engine finding 7 (readouts) is explained; the tied head, shared QK and GQA K / V do not change at the exponent level, and why.** At a fixed point a consumer's strength x_u (the exponent of what it sends back to the shared tensor) obeys
x_u = min(CLT bound, c_u + T - x_u) with T the total gradient exponent of that tensor, so its share is (c_u - T)/2, c_u the largest strength the consumer's own stability bound allows: the share is 0 exactly when the consumer's capacity is the
largest among the tensor's consumers, and negative when another is larger or the bound cannot be reached. A readout is the loss's only consumer of its input; a tied head is the same (its other use, the embedding lookup, has no input change);
shared QK's two uses are in one orientation with equal capacity; GQA's K / V consumers have the same capacity as Q's at the derived parameterization. Measured directly: the consumers' contributions to the gradient at `ln_attn` (layer 0, derived
init, widths 64 .. 512) all scale as n^-1.5 (Q -1.54, K -1.58, V -1.45, total -1.49), and with the K / V init raised to n^-1/2 they are again equal (-1.11, -1.14, -0.99, -1.05): no consumer is weaker, share 0. The init weight's gain on the real
change for a tied and an untied head with vocabulary smaller than width: the squared gain over the CLT gain is a + b n with b = 0.030 (tied) and 0.036 (untied), both optimizers, so the tied head is met coherently exactly like the untied one.
So todo P0.5's "tied heads and shared QK should change" does not happen at the exponent level, for a structural reason (they are the largest consumers of the tensor they read).

**2. GQA with fixed kv heads and repetition r ~ n: the engine's K / V init n^-1 stands; GQA-muP's n^-1/2 breaks at large width.** Measured (`experiments/init_gain.py gqa`, Adam and SGD, width 64 .. 2048 for the gain fit, 3 seeds in the one-step runs):
the squared gain of W_k0 / W_v0 on the change of their input, relative to the CLT gain, is a + b n with a ~ 1, b_K = 0.0024, b_V = 0.0079 (Adam; SGD 0.0017, 0.0077), growing linearly in n with local slopes of the ratio approaching 1/2 (K 0.36,
V 0.46 between the last two doublings); the control W_q (fan_out grows: the two gains coincide) has b ~ 0 (4e-7) and ratio 1.02. So a part of the input change IS built through W_k^T / W_v^T and W acts on it with the coherent gain n^1/2: at init
n^-1/2 the K / V output change eventually grows like n^1/2, at the derived n^-1 the coherent term is Theta(1) and the gain on the change decays as n^-1/2 until b n >> 1 (measured |W0 da| / |da|: K 1.09, 0.83, 0.57, 0.44, 0.33, 0.26 over widths
64 .. 2048, still falling; 1/b ~ 2000 for K, 600 for V). The constants are small, which is why the one-step slopes over 64 .. 512 mislead (with init n^-1/2 the change of W_k's output measures +0.01 Adam / -0.17 SGD, W_v's +0.28 / +0.17 against
the engine's 0; with the derived n^-1 they decay, -0.46 / -0.40 Adam, -0.78 / -0.58 SGD). Verdict: stable at every width = n^-1 (engine); n^-1/2 breaks at widths ~ 1/b (K ~ 400, V ~ 130, so GQA-muP's choice is fine at the practical r <= 16
and widths used with it, where r is fixed and the contraction is absent); maximality of n^-1 is supported asymptotically by the fit, not demonstrated at a width where b n >> 1. Freezing the norm gain (the one source whose own update has share 0)
leaves b unchanged. The exponent is derived; the constant is not predicted. (Resolves tests/references.py KNOWN_DISAGREEMENTS "untested empirically".)

**3. The share iteration has one fixed point.** From five starts (whole change built, nothing built, three random ones with mixed `None` / 0 / negative shares) the iteration ends at the same shares and the same parameterization, with no "did not settle",
for all 19 models x {SGD, Adam} (`tests/test_propagation_prereg.py`, slow) and the four frontier replicas x {Adam, Muon} x three starts (run offline). Plain iteration does oscillate for two readouts of one tensor (a period-2 cycle (W_main: -1/4) <-> (W_side: -1/4)).
Why unique, in the class where consumers couple only through the total T of their common input and each has one binding coherent bound (two heads on one hidden state, narrow experts beside a router): x_u = min(A_u, (B_u + T)/2) is the unique solution of
x = min(A, B + T - x), so T = max(K, max_u x_u(T)) is a map of the real line with slope <= 1/2, a contraction: T and every share are unique (checked on random instances in `tests/test_propagation.py`). The plain map s -> s' is NOT contractive (slope -1); the
uniqueness is of T. Beyond that class (gauge-coupled multipliers, the lexicographic LP's choices) uniqueness is verified on the 19 models and 8 frontier runs, not proved.

**4. Tied blocks (engine finding 8) are derived from the graph's tie, per stream.** The IR had no notion of a weight shared across the layers of a stream, so `transformer_tied_blocks` had set `prop_depth_alignment='aligned'` by hand on an untied graph.
`Graph.tie_depth(*params)` marks parameters shared by every layer; `roles.depth_tied_streams` finds the streams whose block has every weight tied (the layers' Jacobians then coincide, J_l = J, and what the blocks propagate of an upstream change adds
coherently, L J v; one independent weight on the path makes the cross terms vanish in expectation, `RESIDUAL_DEPTH_SUMS`); `Assumptions.depth_tied` (the residual ops of tied streams) is derived per stream in `resolve_assumptions` (explicit values are not
re-derived) and replaces the global `prop_depth_alignment` as the tie reading, which is explicit-only again. For a tied stream the forward depth bound reads the branches as coherent (`residual._tied`), the propagated and rotated delta channels are
aligned, and each tied weight's gradient has the coherent depth gain L (`solve._tied_gradient_gains`; a shared weight in a block not wholly tied gets sqrt L). `Derivation.stated` carries `depth-tied blocks`: the layers' inputs are taken near-identical,
not derived. The executor shares a tied weight. Measured at init (`experiments/tied_blocks.py`, depth 2 .. 32, 3 seeds, log-log slope along depth):

| quantity | branch L^-1 untied | L^-1 tied | L^-1/2 untied | L^-1/2 tied |
|---|---|---|---|---|
| response of the final stream to an upstream change | -0.23 | 0.00 (+0.01) | 0.00 | **+0.51** |
| (a) forward sum of the branches' writes | -0.52 | +0.01 | 0.00 | **+0.53** |
| (b) tied weight's gradient / one untied layer's (W_q) | | **+0.90** | | **+0.49** |

(a) is coherent: at L^-1 the tied sum is flat and the untied one decays like L^-1/2; at L^-1/2 the tied stack grows like L^1/2, where the engine reports no stable parameterization (`tests/test_depth_tied.py`). (b): the tied weight's gradient over the L layers
is L^0.90 at branch L^-1 (W_q 0.90, W_k 0.90, W_v 1.0, W_o 0.99, W_up 0.93, W_down 0.94; the final norm's gain, outside the block, 0.0), the coherent L the engine reads; at L^-1/2 it is L^0.38 .. 0.71 (W_q 0.49, W_o 0.70), between CLT and coherent. So the
near-identical-inputs reading holds while the stream is dominated by what precedes the blocks' writes and weakens when the writes dominate; the engine reads the coherent worst case there and states it. A graph with several streams reads each by its own tie
(the hourglass with only the middle stream tied changes only that stream). Not derived: how near-identical the inputs are; the size of the partial coherence at L^-1/2.

**5. The coherence of a sum over repeated uses is derived per sum** (`Primitive.copy_axes(op, repeated=True)`, which subsumes T9's `sums_copies`; `provenance.copy_common`, `Assumptions.copy_common`, `rules.pick_copy_sum`). The shared K / V of GQA, the copies of any `expand`, sum their copies'
gradients (`BROADCAST_BACKWARD_SUM`: K^2 m^2 + K s^2, m the part the copies share, s the independent part). The old engine read every such sum by one knob (`gradient_scale`: coherent at training, CLT at init). The first drafts claimed that reading
overstated the shared gradient by r^1/2; **that is corrected**: it is true only at init or where nothing trainable lies on or after the copies' consumers; with trainable consumers a common part is built (through the Stein term E[W^T u] = E[u'] v once the
downstream gradient depends on the copies' own values) and the coherent reading is right. `copy_common` marks a sum common when a trainable weight is not upstream of the expand and is an ancestor-or-self of an op downstream of it (structural, no role names;
necessary, not sufficient, and a permissive rule chosen after two stricter ones failed the data). Measured (3 seeds, `experiments/copy_gradient.py`, a synthetic family `tests.models.copy_sum`: a shared value copied to r = heads growing with width, each copy meeting
its own block of a trainable weight, a relu and a readout): at init the copies' gradients are independent (slope along r -0.54, fraction x sqrt r flat 0.9-1.15, a CLT sum); after two steps with trainable consumers the slope is -0.02 (Adam) / -0.01 (SGD) and the fraction
x sqrt r grows 1.4 -> 7.2 / 1.3 -> 5.7 over r = 4 .. 128 (a common part, coherent); with frozen consumers it stays CLT (-0.53 / -0.55). Against the TP limit (step 1, r = 16 and 64): trainable consumers flat in r (limit 0.0455 at 128 particles, finite 0.0465 -> 0.0432),
frozen consumers CLT in the finite network (0.049 -> 0.018 -> 0.0105) with the limit's constant a sampling artifact falling like particle count^-1/2; Adam the same. The one derivation changed among the graphs checked is `copy_sum` with frozen consumers (gradient
exponent n^0 -> n^-1/2, Adam's epsilon n^0 -> n^-1/2, SGD's lr n^0 -> n^1/2); in the four frontier replicas 8/8 (deepseek_v4) and 9/9 (deepseek_v41) expand ops are common, kimi has none; the behaviour dump's derivation is byte-identical.
**GQA: the limit first appeared to contradict the coherent reading and does not (corrected by T12 round 2).** With the TP limit's `expand` first available (round 3) it gave K / V UPDATES n^-2 against the engine's n^-1 and the stop-gradient head's init n^-1/2 "refused" as
growing like r^1/2. Both were limit defects, found and fixed in T12: the backward sum over a repeated growing axis of a fixed-size feature was 2.7x too small at r = 64, and the head's r^1/2 term was the Monte Carlo residue of a zero-mean sum (T9 itself had classed it
as sampling noise). The merged tests `test_the_limit_checks_the_derived_reading_where_it_differs_or_is_new` are real tests that pass: `two_heads_detached` 68/68 rows agree, `gqa_fixed_kv` 51 rows, 0 bad (K / V gradients agree at the init scale once the expand sum is
right; the updates agree at the init-scale gradient; the training-scale coherent sum over the query heads is not reached within 3 steps). So `copy_common` is not contradicted for GQA, but the coherent training-scale reading is unconfirmed there: finite measurements
(Adam lr 0.1 steps 1-2: W_v's gradient slope over r 0.00 and -0.01, W_k's -0.26 and -0.48; SGD -0.4 to -0.6 then collapsing as the loss falls) are coherent for V at a large Adam lr and CLT-like otherwise. The derivation carries the stated entry
`common part of copy sums`. The K / V init and its share do not depend on it.

**6. Post-hoc findings.** (a) A fine-grained MoE (narrow gate / up contractions along `granularity`) derives a larger init for W_gate / W_up (share g^-1/2 Adam, g^-1/4 SGD / Muon), validated by an existing conformance test the old reading failed (glu measured
-0.64 against engine 0 before; +0.02 now). (b) `tied_roundtrip` (W on a stop-gradient W^T c): the share of W's detached use is 0 through the opposite orientation, the old default's reading; the gradient-only derivation (commit a339719) read it as `None`, which the
measurement refutes (gain / CLT 1.9 -> 10.0 over widths 32 -> 1024, squared ratio a + b n with b = 0.10 Adam / 0.0094 SGD, against 1.1 -> 1.3 for the control where the transposed use is another weight, b = 5e-4 / 7e-4); this is why source (2) exists.

**7. Lean** (area `TrainedRules`; every theorem uses only the standard axioms). `propagation_split`: for any p x m Gaussian Z, a change b + e with b ANY dependence on Z and e independent of Z, E[1_E ms(k Z (b + e))] <= 128 k^2 (m + m^2/p) E ms(b) + 2 k^2 m E ms(e) on the
operator-norm event E (probability >= 1 - (9 e^-8)^(m+p)); `propagation_split_scaling` (within the constant 130 of the max of the coherent and CLT terms, share <= 0); `propagation_split_nonvacuous` (b = k Z^T 1, e Gaussian, both nonzero, Z not independent of b);
`propagation_split_tight` (the gain is attained by b = k W^T v; v independent of W is the gradient-independence approximation); `trained_propagation_gain` (the model's `propagationGain fi fo s` >= fi/2, >= fi - fo/2 + t for s = some t); the node theorem
`nodeHyp_linear_split` (with `EQ_linRV_split_le`, `upper_split_gain`) with two instances at a share below 0: `node_split_has_instances` (B = 0) and `node_split_has_instances_built` (`SplitNodeB.lean`: a NONZERO built part B_j = N^-1/2 Z_j at share N^-1/2, `hshare` with
qs = 2 N^-1); `propagation_zdot` (Bessel and independence-implies-zero for Z-dot coefficients of a NETSOR-T-plus limit, square classes only, where the two gains coincide); the rule model carries the share, `depthTied`, `copyCommon`, `pickCopySum`, and proves
`forward_residual_tied_sound` / `_lower` (the coherent worst case, Cauchy-Schwarz K = 2 for any branch correlation; `ForwardTied.lean`) and `backward_expand_sound` by `copyCommonAt`; the differential test covers them (`pr` / `prd` / `dt` / `cc` keys, graphs `deep_tied`,
`deep_tied_modern`, `copy_sum_*`, `two_heads`, with a wiring-bug test for each).

**What is weaker than it sounds.**
- **The share derivation is not proved.** The Lean statements are about what the rule does for a GIVEN share and about structural facts of the Z-dot term; `derive_propagation` is an engine computation (its injected sweep is not in the Lean sweep model). A built part keeps its
  size through poolings, inner products and the CLT leaves of other weights (conservative, toward the old reading); a fixed point that never settles reverts to whole-change-built with an issue. The share's CONSTANT is not predicted: b ~ 1e-3 .. 1e-2 makes finite-width checks
  over a few octaves look stable (finding 2). Uniqueness of the fixed point is proved only for consumers coupled through one tensor's total.
- `copy_common` is permissive and its size is not derived; broadcast PARAMETER sums (bias, gain, norm gain, step, depth read) still use the global `gradient_scale` pick (their common part comes from the data's mean, e.g. a class prior) and are NOT stated per derivation.
- Tied blocks: the near-identical-inputs reading is stated, not derived; the tied gradient gain `solve._tied_gradient_gains` is not in the Lean model; no concrete tied-network instance of the whole-graph theorem.
- The Z-dot theorem is for square classes (T10 extends the exact adjoint identity to rectangular classes; the rectangular claim here is `propagation_split` at finite width). Both node instances have a trivial history of the layer's own update, and the nonzero-B one has the
  canonical built part, not a trained one. GQA's maximality of n^-1 rests on one architecture (qk-norm, 2 layers, head_dim 16, seq 8) and a fit up to width 2048.
- Tests: full suite 3947 passed, 3 failed, 34 errors at the end of round 3 (34 = `tests/test_xarch_smoke.py`, data absent; `test_behaviour_dump[execution]` float noise identical on the unchanged engine, the derivation dump byte-identical; one source-string test fixed). After T12's merge `tests/test_copy_sum.py`'s TP-limit test fails at the merged baseline (todo). Edits outside T9's scope, minimal: `solve.py`, `graph.py` (`tie_depth`), `roles.py`,
  `torch_model.py`, `score_clip.py` (tied keys), `primitives/{base,expand,residual}.py`, `rules.py`, `provenance.py`, `claims/*`.

## 2026-10-04 — Noise-scale claim, weight-decay principle, codegen, formalization map (PR #3)

PR #3 has five parts: a proved gradient-noise-scale claim, the formalization map, weight decay derived from one
principle, codegen, and a TorchLean / FloatLib spike. The pre-merge review's corrections are applied below. Lean: only
propext / Classical.choice / Quot.sound.

**A. McCandlish's quadratic-model result is a proved claim; the noise /
signal boundary is derived from it** (formal item 1). New claim `gradient_noise_scale` (`tensor_engine/claims/schedules.py`; proof
`formal/TensorEngine/Proofs/SchedulesNoise.lean`).
- **What is proved.** One minibatch SGD step on an exactly quadratic loss, θ1 = θ0 − ε g with g = (1/B) Σ_b (G + ξ_b),
  where the B per-sample noises are independent, mean zero, in L² and share the covariance Σ. Only these moments are
  assumed: no Gaussianity, no identical law.
  - (a) E[L(θ1)] − L(θ0) = −ε|G|² + (ε²/2)(GᵀHG + tr(HΣ)/B), exactly.
  - (b) If GᵀHG > 0 and tr(HΣ) ≥ 0, the expected change has a unique minimiser ε* = ε_max/(1 + B_noise/B), and its
    minimum is ΔL_max/(1 + B_noise/B), with B_noise = tr(HΣ)/(GᵀHG). Every other ε is strictly worse.
  - (c) If B_noise and the best step's progress are constant and step counts are real numbers (the engine's constant-noise sufficient condition), then (S/S_min − 1)(E/E_min − 1) = 1, with S > S_min and E > E_min. Also S → S_min as
    B → ∞ and E → E_min as B → 0⁺, so S_min and E_min are the infima.
  - Exponent reading: max(1, B_noise/B) ≤ 1 + B_noise/B ≤ 2 max(1, B_noise/B).
- **Scope (review correction).** The claim covers SGD on a local quadratic. A metric-weighted B_noise for Adam (the
  noise scale in the optimizer's metric P) is an **unproved extension**; `sde.regime` and `TrainingScale.measured`
  document this.
- **Engine.** `sde.regime(batch, noise_scale)` and `TrainingScale.measured(batch, noise_scale)` take the regime from
  the claim's terms. The run is in the noise regime when the batch-reading term B_noise/B dominates (B < B_noise), and
  in the signal regime otherwise; at B = B_noise the constant (signal) term is taken, explicitly, so the claim's term
  order does not decide ties. Non-positive and NaN inputs are rejected, an infinite noise scale is noise-dominated and
  an infinite batch signal-dominated (review fix; `tests/test_claims_schedules.py`). The stated regime
  (`TrainingScale("noise" | "signal")`) is unchanged, so the behaviour dump is byte-identical.
- **Cross-check (test).** Two independent derivations agree for SGD at fixed tokens. The SDE iso-horizon rule's learning
  rate has batch exponent 1 in the noise regime and 0 in the signal regime, and so does McCandlish's
  ε* = ε_max/max(1, B_noise/B).
- `claim_readers` now also scans `sde.py` and `calculus.py` (`RULE_MODULES`), so the schedules claims print their
  readers (`sde.schedule`, `sde.regime`). Before this, they showed none.
- **Not claimed:**
  - the per-transform (Adam / sign / Muon) version, which is formal item 2 and waits for the GPU test;
  - B_noise varying during training, under which (c) holds only piecewise;
  - real losses being quadratic beyond second order in the step.

**B. Formalization map: a third of the hand-written Lean verifies something the engine computes** (todo P0.8.4).
`docs/formalization_map.md` is generated by `tools/formalization_map.py`.
- **How it is derived.**
  - Python side: a parse of every `tensor_engine` module for the code that names each claim.
  - Lean side: `tools/lean_decl_deps.lean`, a walk over the declaration dependencies from every claim theorem, every
    extra theorem, and the differential-tested modules (`Rules.Protocol`, `Ops*`).
- **Headlines (after the review's corrections), over 108k hand-written declaration lines:**
  - **single-source: 7%** of the lines (26% of the claims, 120 of 454): claims the engine's rules or executor read, so
    changing the claim changes the rule;
  - **rule model: 27%**: the Lean model of `rules.py` and the theorems whose statements are about it. It is tied to
    `rules.py` by a **sampled differential test, not proved**; the model is a second implementation (todo P0.8.2);
  - **engine-related total: 33%** (rule + executor + rule model + ops);
  - **research: 34%** (nothing reads or cites it); extra 28%, cited only 3.4%, unreached 1%.

  | bridge | share |
  |---|---:|
  | claims → rule | 6.4% |
  | claims → executor | 0.3% |
  | rule model + differential test | 26.7% |
  | ops | 0.1% |
  | TP comparison | 0% |
  | cited in `used_by` only | 3.4% |
  | extra lemmas | 28.0% |
  | research | 34.2% |
  | unreached | 1.0% |
- **The rule-model bridge is classified by statement evidence, and it is generous.** Lean checks, per theorem root,
  whether the statement's type (expanded through definitions) uses a constant defined in the rule model's modules (the
  import closure of `Rules.Protocol`); such a root, and what it uses, counts as rule model whatever area it is filed
  under. Statements that only use the model's data types (`Exp`) or the generated claim table also count. So the
  figure says what the theorems are about, not that the model is complete: it covers `Mono` evaluation, not the
  `Affine` linear-program pass. 462 of 1653 theorem roots qualify (98% of RuleCheck; most of TrainedRules, TrainedDeep,
  TrainedAttention, TrainedStack, UpdateActions, RuleBundles). All figures are code reachable from roots, not a
  fraction of engine behaviour proved; line volume is dominated by a few large files.
- **What the shares mean.**
  - The TP-comparison bridge is empty: `tensor_engine/tp/` names no claim, so the master-theorem and limit areas
    (Programs alone is 26k lines) connect to the engine only in prose.
  - The Solver's 7.9k generated certificate lines verify the engine's LP optima through a test; the scan does not
    count that bridge (the map's notes).
- **Flags:**
  - 30 stated assumptions with no discharging theorem;
  - 2 primitives that read no claim (`stream`, `stop_gradient`);
  - 27 areas none of whose claims an engine computation reads (listed in the map; the first draft said 33, before the
    rule-model bridge was classified by statement evidence).
- A test checks that every claim occurs in the generated "Claims by bridge" list (freshness).

**C. Weight decay from "equilibrium radius = the weight's scale"** (todo P2.16). New claim `weight_decay_equilibrium`
(`claims/schedules.py`; proof `formal/TensorEngine/Proofs/SchedulesWd.lean`).
- **What is proved.** Take the PyTorch-coupled step W ← (1 − ηλ)W − ηu, where u is orthogonal to W and has constant
  norm U.
  - (a) Exactly, |W_t|² − r*² = (1 − ηλ)^(2t)(|W_0|² − r*²), with r*² = η²U²/(1 − (1 − ηλ)²); and |W_t|² → r*².
  - (b) λ = (1 − √(1 − x))/η with x = (ηU/r0)² makes the equilibrium radius exactly r0, and x/2 ≤ ηλ ≤ x.
  - (c) On a fixed-radius sphere, coupled decay is a pure lr rescaling: retracting W − η(u + λW) gives the same point
    as retracting W − η/(1 − ηλ) u. A sphere needs no wd; its radius replaces it.
  - Exponent reading: wd = 2·step − lr − 2·radius. It is gauge-invariant given the gauge's lr.
- **Assumptions (stated in the claim).**
  - ⟨W, u⟩ = 0. This is exact for gradients of scale-invariant weights; it is approximate for Adam / Muon directions
    and for weights that are not scale-invariant.
  - |u| is constant. Muon makes this exact; Adam makes it approximate.
- **Engine.** `Optimizer.weight_decay` computes from the claim. The radius is a choice (`parameterize(decay_radius=...)`;
  `DecayRadius`, defined beside the calculus after the review):
  - **"update" (default):** radius = step, so ratio = 1 and the claim's arithmetic gives exactly wd = −lr. It
    **reproduces the old lr·wd invariant by arithmetic**; it does not carry the equilibrium-radius principle. It is also
    the fallback for a zero-initialised weight.
  - **"init":** the radius is the init scale (sigma). **Only this reading carries the principle's content.**
- **Where the readings differ.** Only where mu < sigma, i.e. hidden matrices.
  - μP Adam MLP: hidden wd goes from n to n⁰, so λ is constant and ηλ ~ n⁻¹. Readout, embeddings and biases are
    unchanged.
  - SGD: hidden wd goes from n⁰ to n⁻¹.
  - Read the other way: under the lr·wd invariant, the equilibrium radius of a hidden matrix shrinks below its init
    scale by n^(mu − sigma) = n^(−1/2) in μP. With constant ηλ, the decay holds W at the update scale n⁻¹ per entry,
    not at n^(−1/2).
- **Why the default was not flipped.**
  1. The behaviour dump's golden files belonged to T14 in this batch. Flipping changes every hidden-matrix wd cell (the
     "init" reading's dump diff is mechanical: wd += 2(mu − sigma)).
  2. The GPU experiment **validates a prediction** (does the tuned wd transfer across width under each reading?); it does
     not choose or fit a constant. Fixed equilibrium radius versus fixed decay timescale is the question of Wang &
     Aitchison (2024) and of Kosson et al. (2025, "weight decay may matter more than μP"); those papers are references,
     not ground truth. The latter's empirical result favours the fixed timescale (the current default).
- **One principle on every axis.** On the batch / duration axes (radius fixed, per-step noise √tau), the same claim
  gives `sde_weight_decay`'s wd = tau − lr for every update degree. Test: `test_sde_weight_decay_is_the_same_principle`.
- On a sphere the engine sets no wd (`Assignment.weight_decay`), and part (c) now proves why.
- **Review fix: envelopes.** `Envelope.__add__` forms the Cartesian pairwise sums for envelopes of the same kind and
  raises `DerivationError` for mixed min / max; coupled weight decay keeps the correlated branches of the update-scale
  and lr envelopes and evaluates each through `weight_decay_equilibrium`. This fixed a failure of Adam with
  `deep_transformer(..., positions=...)` (regression test in `tests/test_weight_decay.py`).

**GPU experiment (spec): wd transfer across width.**
- **Setup:**
  - the small-GPT text task of the transfer sweeps; widths 128, 256, 512, 1024; depth fixed;
  - AdamW (PyTorch-coupled wd, `codegen.generate(..., base_weight_decay=...)` or `param_groups` plus the rule);
  - engine μP lr, with base lr tuned once at width 128;
  - token budget fixed, long enough that the decay reaches equilibrium at the base width:
    steps ≥ 5/(η_base λ_base);
  - 3 seeds per cell.
- **Arms:**
  - (A) `decay_radius="update"`;
  - (B) `decay_radius="init"`;
  - (C) wd = 0.
- **Sweep:**
  - base wd on a √10 grid of 6 values per arm and width;
  - a joint lr × wd sweep at widths 128 and 1024, to check that the tuned lr does not move with wd.
- **Measured:**
  - (1) the tuned base wd per width: transfer means the slope of log wd* against log width is ≈ 0 (report the slope
    with its seed spread);
  - (2) the loss at the tuned wd against width, against arm C;
  - (3) the hidden matrices' RMS at the end over their init RMS: B predicts O(1) and width-independent; A predicts it
    falls like n^(−1/2) once t ≫ 1/(ηλ);
  - (4) the mean cos(W, u) over training, to check the orthogonality assumption, per param group.
- **Pre-registered:**
  - if A's wd* transfers and B's drifts (B's decay timescale grows like n, so wd* drifts up like n), flip nothing and
    record that the fixed-timescale principle is the right one;
  - if B transfers and A drifts, flip the default (one line in `parameterize`, then regenerate the golden dumps).

**D. Codegen** (todo P3.19). `tensor_engine/codegen.py`: `generate(traced, model, rules, width, base_lr, base_eps,
depths, factors, base_weight_decay)` evaluates the engine's setup of one concrete model.
`Generated.source()` / `write()` emit a standalone module that imports only torch and provides:
- `INIT`, `init_`: the same RNG calls as `Traced.init_`, so the same tensors bit for bit (both now use one
  `Traced.init_plan`, a review fix, so the initialization decision tree exists once);
- `GROUPS`, `param_groups`: the same groups as `Traced.param_groups`, optionally with each rule's weight decay;
- `FACTORS`: forward hooks applied together with parameter multipliers by the single `apply_multipliers` entry point;
- `MULTIPLIERS`, `set_multipliers`: the marker multipliers, via the public `frontend.set_multiplier_values`.

`tests/test_codegen.py` checks exact reproduction on the README's MLP and on a small GPT (the tied head with a derived
`lm_head` factor, and a depth-traced GPT with weight decay, asserting the exact
`base_weight_decay * rule.weight_decay.value(ratios)`), and an end-to-end marker test on a tied-weight GPT. It also
runs the written file in a fresh interpreter, where `tensor_engine` is never imported.
- Only plain torch optimizer groups are emitted. `EngineOptimizer` update configs (sphere, transform objects) stay
  with the engine: `generate` refuses rules whose update is not a plain per-parameter step (`Rule.plain_step`: a sphere,
  Muon, a preconditioner) instead of emitting AdamW-style groups for them (regression tests).
- **Frontend gaps found and subsequently fixed:** `Traced.apply_multipliers` and generated `apply_multipliers` now
  apply the derived factors of `free` modules, and `trace` fills `Traced.multiplier_names`.

**E. TorchLean / FloatLib spike** (todo P3). Scratch directory outside the repo (local,
Windows, native); the project's toolchain was Lean v4.34.1 and Mathlib v4.34.1, with FloatLib / TorchLean as path
dependencies.
- **FloatLib builds** (main @ 1e83f09, 2026-09-30) against Lean 4.34.1 / Mathlib v4.34.1.
  - FloatLib pins v4.34.0 with `fixedToolchain`. Lake warns about the two toolchain candidates, and the root's
    Mathlib v4.34.1 wins.
  - `lake build FloatLib`: 4178 jobs, success, 0 warnings.
  - Building TorchLean's closure also built the transcendental-enclosure modules (`Transcendentals.Certified`,
    `Enclosure.Proof`) cleanly.
  - So FloatLib is usable as a dependency of `formal/` today, for certified interval evaluation (P0.3).
- **TorchLean does not build here as a dependency** (b062b9a, 2026-09-30).
  - Every `NN` module fails before elaboration: the package declares `dynlibs := #[torchlean_tensor_cpu_shared]`, a C
    library compiled with `nativeCompilerJob "cc"`.
  - This Windows machine has no `cc` that Lake finds. Lake ignores `CC`, and a `cc.exe` copy of LLVM clang on `PATH`
    is not found either. Lean's bundled `clang.exe` does not run standalone (exit 53).
  - Lake resolution itself works: doc-gen4 and its dependencies are fetched, and Mathlib v4.34.1 wins.
  - TorchLean documents Windows support through WSL. Under WSL or Linux (with `cc`), the next step is
    `lake build NN` against v4.34.1; it also builds with `warningAsError`, so v4.34.1 deprecations may fail it.
- **Recommendation:** adopt FloatLib for interval certificates when P0.3 needs them (add it to `formal/lakefile.toml`);
  re-run the TorchLean spike under WSL, since its native-library coupling (`dynlibs`) makes it heavy to depend on even
  for its specs.

## 2026-10-04 — Attention, coefficients and the rule model, strengthened (cloud task T14, five parts)

T14 strengthens round 6's weak results, which PR #2's statement review found (findings 2026-10-03, cloud tasks T1-T4).
It has five parts, each reviewed before merging. Lean: only propext / Classical.choice / Quot.sound, no sorry, no
native_decide.

**A. Attention step 2 is a theorem about the limit** (claim `attention_step2_limit`).
- **Setting:** S = d = T = 2, orthonormal tokens, squared loss, y0 ≠ 0, SGD, one head.
- **Proved:**
  - the limit moments `attnMomStar` equal the closed form;
  - f1 and dP1 at step 1;
  - the executed step-2 score converges in probability to that value (`attn_exec_score2_limit`);
  - it is nonzero, with witness η = 1/2, y = (1,1), score −3/16.
- **Method:** a calculus on the limit row map, `MCalc.zG_decomp`, general and with no pivot hypothesis. The Gram table
  for this instance is checked against an exact numeric row map to 1e-15.
- **The 9-15% finite-width "gap" was not a model mismatch.** It was 3-seed noise plus an O(1/n) finite-n correction:
  - bias ≈ +3.13 ± 0.40 / n at η = 1 (χ² 9.6/8; c/√n and a plateau are rejected);
  - its cause is the covariance of f0 ≠ 0 with the update directions;
  - a residual dP1(1,1) bias of about 0.9/n is unexplained.
- **Not covered:** y0 = 0, general S / T / x, Adam, a finite-width rate.
- **Code-quality note:** `Gram2.lean` (895 lines) is specific to this instance. The scalable route is a computable
  Gram-table evaluator checked per instance (todo).

**B. The Gaussian attention witness for every T ≥ 2 distinct tokens and H ≥ 2 heads** (`trained_attention_gaussian_witness`).
- **Value independence at its true size:** E[1_E ms attn] ≤ 1024·H·q_v/T.
  - K_S = 1, K_U = 1 and the factor 1/T do not depend on T or H.
  - K_Z = 1024·H is linear in H.
  - Mechanism: scores |S| ≤ 1 give weights ≤ e²/T; near-orthogonal distinct embedding columns then give
    |Σ P_s x_s|² = O(1/T).
  - Monte Carlo: T·ms(Z)/ms(v) = 1.00-1.01 for T = 2-16.
- **Event probability** (`trained_attention_lower_event`), using exact second moments instead of operator-norm constants:
  - Lean proves P(E_N) ≥ 1/2 from N = 270 at T = H = 2, and from at most 2160 for H = 2, T ≤ 16 or T = H = 4.
    Before, the crossing was at about 2^24.
  - Monte Carlo failure probability is 0 from N = 64.
- **Limits:**
  - the history is still the constant-gradient two-step Adam;
  - T and H are fixed along the ray;
  - the Markov terms are polynomial;
  - non-uniform attention is shown by Monte Carlo only.

**C. `contract_init_forward` is stated conditionally on the block's input**, so it covers the self score.
- It sits on a product space (x) × (W_q) × (W_k): E[S²] = factor²·d·E_x[sa²·sb²]. The exponent needs per-input bounds.
- **Also proved:**
  - the Gaussian case for an arbitrary random input;
  - query and key from the same token are not independent (exactly 3× the old formula under a Gaussian input scale);
  - RoPE and a uniform-gain RMS norm keep the conditional hypotheses.
- **Monte Carlo:** the conditional formula is within about 1%; the old one is off by 1 + 2/n, so it is mostly a
  statement fix.
- **Open:** the Lean rule model's contract link still uses the unconditional form, so it cannot be instantiated for the
  self score (todo P0.2).

**D. Coefficient certificates.**
- **Activation bounds proved:** the derivative suprema of tanh / sigmoid / silu / gelu (claim
  `activation_derivative_sups`). silu′ ≤ 5/4: 11/10 is unprovable with simple bounds, since the true maximum is 1.0998.
  `elementary_sup_bounds` is retired from all 20 certificates that used it.
- **The tiny enclosures were interval dependency,** not the boxes: √ of products, inverses of positive bases, and
  c/(c+eps) were not merged in the product normal form. After the fix:
  - `mu[W_o]` ≥ 3.5e-15 instead of 2.9e-25, within 1.1× of the sampled minimum;
  - coefficients with slack > 10: 39 of 83 before, 1 after;
  - worst slack: 2.3e12 before, 12.9 after;
  - boxes unchanged.
- **The review's must-fix:** the normal form could rewrite nested roots wrongly (x^(1/4) as √x). No shipped
  certificate had one; it is now guarded and tested.
- **The remaining 9 of 92 stay open, with reasons:**
  - seven need a joint law of the softmax weights with values and gradients;
  - two bind through the depth-coherence assumption.
- A per-coefficient table of the remaining assumptions is in the certificate module.

**E. The Python-Lean rule drift is closed, and the coverage gate is now per branch.**
- **The drift:** T5's grown-part term in `rules.forward` was missing from the Lean rule model and invisible to the
  differential test, because no graph had a pretrained weight.
  - With `pretrained_mlp` and `pretrained_deep` added, the test failed (435 disagreements).
  - After the model change (`FwdHyp.prim` / `grown`, `forwardNode_localSound`) it agrees on about 85k queries.
  - `GrownDelta` is derived for linear, bias, gain, lerp and norm. It stays a hypothesis for the normalized residual
    and concat, and lower bounds exclude pretrained weights.
  - Witness: a pretrained head on a growing ray, E y² ∈ [1, 10], random part ≤ 3/N; the grown part is constant and
    aligned.
- **Derived:** a pretrained head's init logits are O(1), against n^-1/2 for a fresh frozen head (new golden blocks).
- **The new branch-level coverage gate** (128 arms, 14 reviewed exceptions) immediately found:
  - a second model gap, the `POSITIONS_RANK` cap, now modelled;
  - six unexercised branches, now covered;
  - two dead guards, deleted.
- **Engine bug fixed:** the grown-part delta ran in whatever channel the context was left in, so it depended on
  evaluation order. It now runs in the shared channel, with a regression test, and `pretrained_ngpt` is in the dump.

## 2026-10-03 — Depth α on both sides: pre-norm limits for α ∈ [½, 1) and the trained stack (cloud task T1)

Everything below is about the pre-norm relu-MLP residual stack (`tests/models.py: prenorm_mlp_stack`), with learned norm gains formalised (absorbed model) and an attention sublayer treated only under a stated Lipschitz hypothesis. Branch `t1`, commits b1aa89e (A), 904c1d1 (B), 4bbf5ef (C: Muon), and the Part C continuation (learned gains, sublayer stack). In short: depth alpha in [1/2, 1) for the pre-norm stack; HDEPTH / HORTH for weight-independent histories (a sign symmetry); Muon.

**Which exponents hold at alpha = 1/2, and under which extra condition.**

* Forward, at initialisation (proved, Lean `prenorm_init_depth_theta`): with branch multiplier c0 L^-alpha the stream's
  mean-square increment over the whole depth is Theta(L^(1-2 alpha)) with explicit constants (relu, eps = 0: exactly
  (c0^2 gamma^2 / 2) L^(1-2 alpha)). alpha = 1/2: the increment is Theta(1), independent of L (Complete(d)P: a depth-independent,
  non-trivial signal at init). alpha > 1/2 (CompleteP's alpha = 1 included): q_L -> s0^2, the blocks' init contribution vanishes
  with depth. It is a statement about the n -> infinity limit recursion as a function of L, not a double limit.
* One training step, limit side (proved, `prenorm_depth_incoherence`): the stream's change is split exactly as
  Delta_j = Delta_0 + c sum_l P_l + sum_l own_l (propagated parts P_l, blocks' own updates own_l). The depth-uniform bound
  holds iff kappa c^2 L = O(1), where kappa is the incoherence factor of the propagated parts, ||sum P_l||^2 <= kappa sum ||P_l||^2.
  kappa = L is always true (Cauchy-Schwarz), so **alpha = 1 needs no incoherence hypothesis**; **alpha = 1/2 needs kappa = O(1)**, and the
  intermediate alpha in (1/2, 1) need kappa = O(L^(2 alpha - 1)). The backward-side bound D is depth-uniform only at alpha = 1.
  Nothing in the theory determines kappa; it is a stated assumption (the engine knob `prop_depth_alignment`). `prenorm_depth_incoherence` is an exact decomposition plus a depth-uniform bound that is conditional on the incoherence hypothesis INC_kappa and on a backward bound D (a hypothesis at alpha = 1 too); its constant exp(128 kappa0 c0^2 A^2 4 gamma^2 / eps) is numerically void at the engine's default eps = 1e-12.
* Trained, finite width (proved, Part B/C): alpha = 1 needs nothing beyond the base hypotheses (existing `prenorm_adam_trained_alpha_one`,
  new `prenorm_muon_trained_alpha_one`); alpha = 1/2 needs HORTH and HDEPTH (the blocks' propagated changes are orthogonal in the
  depth sum), and HDEPTH and HORTH are shown to HOLD for weight-independent histories, via **a sign symmetry of each block's second init matrix**
  (`prenorm_hdepth_from_symmetry`) -- a sufficient condition that every gradient-based history violates at step 1; for gradient-based training HDEPTH remains a hypothesis (measured kappa 1.0-1.5), see below. The two conditions that the literature separates:
  CompleteP (alpha = 1) needs nothing; Complete(d)P (alpha = 1/2) needs the incoherence of the propagated changes
  (kappa = O(1)), and nothing in the engine's rules or in this derivation says the trained network provides it.
* epsilon = 0 in training (Part A, `prenorm_t_steps_eps0`): the executed eps = 0 stream (the engine's default eps = 1e-12) obeys the
  training limit on the event that every norm moment stays above delta > 0 (hypothesis HPOS, discharged at t = 0, i.e. at
  initialisation, not for t >= 1: training could in principle drive a limit norm moment to 0 and the theory does not exclude it). HPOS is discharged only at t = 0, so there is no nonzero-lr Lean instance.

**Measured (float64, CPU, executed networks; `tests/test_claims_prenorm_depth.py`, `experiments/prenorm_depth_alpha.py`).**
Increment scaling L^(1-2 alpha) follows the recursion for relu/tanh; the measured incoherence factor of one SGD step is
kappa = 1.0-1.34 for alpha in {1/2, 3/4, 1} at every depth tested, not the coherent L. Oblivious (draw-independent) histories:
kappa ~ 1.0-1.1; adaptive Adam-form histories whose grown parts are sign patterns aligned with the blocks' init matrices:
kappa 1.3-1.5, and it does not grow with L up to 32 (`tests/test_claims_trained_deep_sym.py`). So **no counterexample to
HDEPTH was found and none is proved**. An earlier claim text said an adaptive history makes the cross term grow with L;
the numerics refuted that and the claim now says "sufficient, not shown necessary".

**What the sign symmetry gives and does not give (Part B).** `BSym`: a measure-preserving flip of the Gaussian space that negates
W0_B,l and fixes the event, the input, every step and grown part and every other matrix. Under it, odd terms integrate to 0:
the init-matrix parts of the propagated changes are exactly orthogonal in expectation (`E_ms_Sw`), HORTH holds (`horth_of_sym`),
and the aggregate depth sum is bounded by the diagonal times an O(1) factor (`agg_bound_at`), so the alpha = 1/2 exponents
`PreNorm.valsHalf` hold (`prenorm_adam_trained_alpha_half_sym`). The symmetry holds for every history independent of the blocks'
last init matrices (deterministic histories: frozen-gradient Adam, a Muon direction of a fixed matrix, ...). **It does not hold
for the histories of real training**, whose gradients depend on W_B,l through the backward pass; there HDEPTH remains a
hypothesis. Non-vacuity: a NONZERO deterministic Adam history (frozen gradient 1, alpha = 1/2 learning-rate scales) satisfies all
hypotheses on a growing width-and-depth ray (`prenorm_trained_nonvacuous_history_half`). It is the only nonzero witness of the `*_half_sym` theorems (a constant-gradient history).

**Muon (Part C).** The stack proofs read the optimizer only through each layer's gains on arbitrary vectors. Muon's executed step
is -eta orthogonalise(d) for ANY matrix d, with operator norm at most 1.21 eta (`muonStep_opBound`; grown part
at most max(1, t-1) times that). Replacing Adam's bounded-entry gains k^2 B^2 n^2 by the flat gains k^2 (1.21 eta)^2 fan_in/fan_out
(`gs_of_muon`) gives `prenorm_muon_trained_alpha_one` (any matrices d, no extra hypothesis) and `prenorm_muon_trained_alpha_half_sym`
(sign-symmetric history; same caveat as Adam). The non-vacuity witness of the Muon trained-stack theorems is the ZERO history (`Witness.lean` `muon_zero`). The engine's own Muon derivation (`derive_for(..., MUON)`) has exactly the gain
exponents the Lean hypothesis asks for (embedding 0; blocks 0 at alpha = 1 and depth^-1 at alpha = 1/2; readout 0, in width and depth),
checked in `tests/test_claims_trained_stack.py`; Muon and Adam share the init scales. Measured on the shipped Muon: executed
step operator norm / lr <= 1.202 (bound 1.21); model stream change after 3 steps 0.47-0.93 over n in {32, 64, 128}, L in {4, 8, 16}
at both alphas (mean of 4 seeds): no growth with width or depth.

**Learned norm gains (Part C, continued; Lean + numerics).** A gain vector g (init 1) on every norm (each block's, and the final one) is
trained by Adam. A (g * u) = (A diag g) u, so the gain is ABSORBED into the layer that reads it: block l's W_a,l (the final gain: W_out)
gets the grown part G + W0 diag(G_g) and the step dW + W0 diag(Delta_g) (`PNNet.absorb`). The stack theorems read a layer only through its
gains on arbitrary vectors, and the absorbed layer's gains follow from the init matrix's operator-norm gain and the gain vector's entry bound
(`gains_absorb`: ms(k (X + W0 diag d) v) <= 2 s ms v + 2 gW max|d|^2 ms v; `gs_absorb`). With Adam on the gains (`PNGainAdam`: gain lr^2 of scale
depth^0 at alpha = 1, depth^-1 at alpha = 1/2, final gain 1) and Adam or Muon on the matrices (Muon matrices + Adam gains is a MIXED optimizer
statement) this gives the engine's exponents (`PreNorm.vals` at alpha = 1, no further hypothesis; `PreNorm.valsHalf` at alpha = 1/2 under the sign
symmetry, now also requiring the gain histories invariant under it, `GainFix`). Four claims: `prenorm_gain_adam_trained_alpha_one`,
`prenorm_gain_adam_trained_alpha_half_sym`, `prenorm_gain_muon_trained`, `prenorm_gain_trained_nonvacuous` (nonzero Adam histories on every
matrix AND every gain on the growing ray; the Muon matrices of the mixed statement have the zero history). **What the statement is, exactly**: a
bound of the ABSORBED model's own channels by the exponents of the gain-free table. The engine's gain graph has the same forward scale and the same
TOTAL change exponent at every tensor (tested), but attributes the gain's own change to the norm's SHARED channel (and the next layer's LOCAL
channel); the absorbed model puts it in the next layer's SHARED channel. So the per-channel entries of `vals` at the norm and at W_a's local
channel are not what is bounded (0 there in the absorbed model), and the claim is not an equality with the engine's gain-graph channel table.
The products of two changes (dW_A diag(Delta_g)) are dropped, as the model drops dW dx. Measured earlier: executed stream change after 5 Adam steps with
gains 5-9.5 over n in {32..256}, L in {4..32}, within 5% of the gain-free run.

**Attention sublayer (Part C, continued; partial, hypothesis-based).** Proved (`SubStack.lean`, `MixedStack.lean`): the depth recursion for a stack of
ARBITRARY sublayers [X_0, MLP_0, X_1, MLP_1, ...] from four pointwise bounds along the realised trajectory (output F, shared U0, local U1, and the prop
channel's Lipschitz bound ms db_P <= Lambda ms s), with the coherent depth sums and a ball (the Lipschitz bound may hold only for ms s <= S0, since softmax is
only locally Lipschitz in the scores): `substack_ss_uniform` (ms s_j <= (4 ms s_0 + 4 c2) exp(4 c1) for all j <= L when k^2 L^2 Lambda <= c1 and
k^2 L^2 (U0 + U1) <= c2, i.e. uniform in the depth at alpha = 1), `substack_xs_bound`, and for the mixed stack `mixed_ss_bound` / `mixed_xs_bound` where the MLP
sublayers' four bounds are PROVED from the layers' gains (`blk_gen` = `block_bounds` at any stream) and only the extra sublayer's are hypotheses.
Non-vacuity: the norm-only sublayer b(x) = c rmsnorm(x) (nonlinear, nonzero) meets them at every width and depth (`substack_normSub`). **NOT proved**: that the
attention sublayer satisfies the four bounds with O(1) constants. That needs the causal prefix rows at every position (the round-5/T2 block is a single
representative query row attending all keys), a sup bound on the score changes on the ball, and the gains of W_q, W_k, W_v, W_o inside the recursion; the ingredients
(`norm_change_le`, `contract_change_sq`, `softmax_local`, `attend_local`) exist for the one-row block but are not assembled. alpha = 1/2 for the extra sublayers
(needs their propagated changes' incoherence) is not covered. Measured (executed causal multi-head attention with QK-norm in a deep pre-norm stack, the engine's
`deep_transformer` rules, Adam, float64): the attention sublayer's prop-channel Lipschitz ratio ms(d out)/ms(d stream) is 0.6-1.6 at init and 0.65-1.6 after 5 steps for
n in {32..128}, L in {2..8}, with no growth in width and a mild increase with L from taking the max over more blocks; the executed stream change is 3.5-5.5, Theta(1).

**Still not done (Part C).** Mixed optimizers beyond Muon-matrices + Adam-gains. The nonzero Muon history witness (the Muon witnesses use the zero history; a nonzero
Muon trajectory needs `Ops.orthogonalise` of a nonzero matrix at every width, only the single-entry case is proved). HDEPTH for gradient-based histories, with or without
gains. A learned gain on the attention sublayer's norms (the extra sublayer's constants are hypotheses anyway).

## 2026-10-03 — Attention theory: a real witness, step 2, Adam, and the `unit_scores` puzzle (cloud task T2)

Everything is CPU, float64 unless stated; nothing in the engine's rules changed (the behaviour dump is untouched). The Gaussian attention witness and the probability of its event; the second-step scores of the muP attention limit in closed form; Adam's first step; the `unit_scores` puzzle.

### Part A: a Gaussian witness with nonzero attention weights, and the lower-bound event

**What was proved (Lean, `claims/trained_attention.py`, files `Proofs/TrainedAttention/Gauss*.lean`, ~1,900 lines, no
`sorry`, axioms propext / Classical.choice / Quot.sound).** An instance of `rule_model_attn_hd_adam_trained_natural` with a
real Gaussian init and nonzero attention weights (`trained_attention_gaussian_witness`):

* ray: one axis `width`, rate 1. V = 2 tokens, H = 2 heads, D = ceil(N) + 1 (d_model = 2D = Theta(N)), T = 2 positions
  holding the two tokens, query row last. The probability space is the product of six independent N(0,1) arrays
  (embedding, W_q, W_k, W_v, W_o, unembedding; `gaussPi` of the sum type of their coordinates) scaled by the engine's
  init scales (1, N^-1/2, N^-1); kappa = 1/D, RMS norms with gain 1 and eps = 1;
* every matrix and gain has a nonzero history: two Adam steps (beta = (0, 3/4), eps = 1) of the constant gradient 1, lr 1
  for the embedding and gains, lr 1/N for the six hidden / readout matrices (the engine's Adam lr), so step and grown
  part are -lr/2 on every entry;
* the event E_N = {N >= 1} and the operator-norm event of the six arrays and the norm-input lower-bound event
  (`LowEv`: ms(embed) >= 1/2 at both positions, ms(res) >= 1/4). It is measurable (the operator-norm event of a Gaussian
  matrix is closed; all quantities of the net are measurable functions of the draw, proved coordinate by coordinate).

All hypotheses of the natural theorem are PROVED for this network, not assumed: `Scales`, `Struct`, `AdamNet`,
`GaussInit`, measurability, and `BaseOnly` with beta = 2, K_S = 36, K_Z = 4, K_U = 1. The base point's forward claims
come from one new Gaussian lemma, `glin` (`trained_attention_glin`): for a linear form sum_a c_a Z_(idx a) in independent
N(0,1) coordinates whose coefficients c_a (L^2, measurable) depend only on the other coordinates,
E[(sum_a c_a Z_a)^2] = sum_a E[c_a^2] (cross terms factor through `IndepFun.integral_mul_eq_mul_integral`). No
independence between the coefficients and no fourth moment is needed. Applied to W_k's array with coefficients
kappa q_i xh_l (q_i itself a `glin` form in W_q's array with the embedding's normalised output as bounded coefficients):
E[S^2] <= kappa^2 D n^2 / N^2 (n = d_model), the scores' CLT bound `fS`, although q and k read the same token (so
`contract_init_forward`, which needs q and k independent, does not apply: the hypothesis of that claim fails for the self
score S_(qr,qr)). Likewise E[lg_v^2] <= n/N^2 (`fU`). The value-independence bound `fZ` is only a Jensen bound with
K_Z = 4 and T = 2 keys, NOT the 1/T statement (which needs T -> infinity distinct tokens, unreachable with a
Theta(1) vocabulary, round 5): this witness keeps T = V = 2. Conclusion: the natural theorem's `Realised`, `BaseFwd`,
`ChangeR` hold for this network.

**The probability of the norm-input lower-bound event (the round-5 hypothesis), `trained_attention_lower_event`.** For
every N >= 1: P(E_N^c) <= 6 (9 e^-8)^d + 2 (e^(1/4)/sqrt 2)^d + 2^20 (V + d)/N^2, d = d_model. Terms: the six
operator-norm events; the two positions' embedding outputs below 1/2 (a chi-square lower tail,
`trained_attention_chi_lower`: P(sum Z_i^2 <= n/2) <= (e^(1/4)/sqrt 2)^n, 0.908^n, by Chernoff with E exp(-Z^2/2) = 1/sqrt 2);
and the residual sum below 1/4 although the embedding is >= 1/2: res = h + W_o Z, so ms(res) >= ms(h) + 2<h,o>/d, and
given h and Z, <h, o> is a Gaussian linear form in W_o's array of variance N^-1 |h|^2 |Z|^2 (`glin` again), bounded by
the operator-norm bounds B_h = 64 (V + d), B_Z = 256 d^2/N (Jensen on the attention rows); Chebyshev gives
64 N^-1 B_h B_Z / d^2. The bound tends to 0 and E_N has probability >= 1/2 for large N (`ev_prob_pos`), so the witness
is not vacuous. **It is proved, but vacuous at realistic widths (a weak bound):** the residual term is polynomial (1/N), with constant 2^20 from the operator-norm
bounds; the total is below 1/2 only for N of the order 2^24 (tests/test_claims_trained_attention.py::
test_lower_event_bound_is_valid_but_loose). The numbers say the real failure probability is negligible: simulating the
witness network (3 widths, 4,000 draws, float64):

| N | d | P(ms(embed) < 1/2 at a position), measured | the proved chi-square bound 2 chi^d | P(ms(res) < 1/4 and embed ok) |
|---:|---:|---:|---:|---:|
| 8 | 18 | 0.079 | 0.35 | 0 |
| 16 | 34 | 0.015 | 0.075 | 0 |
| 32 | 66 | 2.5e-4 | 3.4e-3 | 0 |
| 64 | 130 | 0 | 7e-6 | 0 |

The second moments are within small factors of their bounds (E q_i^2 / (n/N) = 0.49-0.50, E S^2 / (kappa^2 D n^2/N^2) =
0.24-0.25, E lg^2 / (n/N^2) = 0.64-0.68), i.e. the bounds are tight to O(1): they lose a factor 2 from
ms(xh) <= 1 where the truth is ms(xh) = ms(h)/(ms(h)+1) = 1/2. The attention weights are not uniform (max |P - 1/2| =
0.43 / 0.35 / 0.26 / 0.23 at N = 8 / 16 / 32 / 64, scale N^-1/2). The Chebyshev identity E[<h,o>^2] = N^-1 E[|h|^2|Z|^2]
holds to 15% in the simulation (the test's tolerance).

**Not done / limits.** (1) Heads or tokens growing: the witness has V = T = H = 2. (2) The value-independence claim at its
true 1/T size. (3) The history is two Adam steps of a constant gradient, not a training trajectory of the network; Cond
only sees the entry bounds. (4) The probability bound's constant. (5) Nothing in the engine changed.

### Part B: attention after step 1

**B1. The step-2 scores of the muP limit, exactly (by the limit calculus).** For S = 2 positions, orthonormal frozen
tokens, the squared loss, T = 2 SGD steps (the Lean network of round 4, lr eta n):

    c_0 = -y,  P = causal uniform (the scores of steps 0 and 1 vanish),  M = P P^T,  g = P^T c_0
    f_1 = -3 eta M c_0,  c_1 = f_1 - y,  dP_1(p, q) = <gA_1p, V_1q> = -3 eta c_1p g_q,
    dS_1(p, .) = P_p (dP_1(p, .) - <dP_1(p, .), P_p>),  score_2(p, q) = -2 eta dS_1(p, q),

    score_2(1, 0) = -score_2(1, 1) = (3 eta^2 / 2) y_0 [ (1 - 3 eta / 2) y_1 - (3 eta / 2) y_0 ] = (3/2) eta^2 y_0 y_1 + O(eta^3),
    score_2(0, .) = 0.

The scores are therefore nonzero at step 2 (Theta(eta^2)) unless y_0 = 0, eta = 0 or (1 - 3 eta/2) y_1 = (3 eta/2) y_0.
The derivation uses: fresh Gaussian vectors are orthonormal; W^T W / n = I on vectors independent of W; G = W_O^T v_0/sqrt n
is fresh with <G,G> = 1; dP_0 = 0. The first derivation I wrote (f_1 = -2 eta M c_0) was WRONG by the term through
G: V_1 = fv - eta g G, and W_O acts on A_1 = B_1 - eta a G with W_O G/sqrt n = W_O W_O^T v_0/n = v_0, so the readout, the W_O
update and the change of V_1 each contribute eta M c_0 (three, not two); the limit's Monte Carlo caught it (f_1 off by 50%).
Check (`experiments/attn_step2.py`, y = (0.7, -0.4); limit = Monte Carlo of the NETSOR-plus row map, 200k samples;
finite = autograd SGD of the Lean network, 3 seeds, mean +- sd):

| eta | closed form score_2(1,0) | limit MC | n = 256 | n = 1024 | n = 4096 |
|---:|---:|---:|---:|---:|---:|
| 0.2 | -0.0206 | -0.0215 | -0.034 +- 0.049 | -0.039 +- 0.031 | -0.031 +- 0.013 |
| 0.5 | -0.1641 | -0.1659 | -0.155 +- 0.039 | -0.169 +- 0.036 | -0.160 +- 0.018 |
| 1.0 | -0.8925 | -0.8963 | -0.762 +- 0.038 | -0.826 +- 0.059 | -0.810 +- 0.053 |

Summary of the table: the limit's Monte Carlo is within 0.4-4.4% of the closed form, while finite width is off by 9-15% at eta = 1.0 (-0.76 / -0.83 / -0.81 against -0.89) and within the seed spread at the lower etas. f_1 and dP_1 also agree with the limit (e.g. eta = 0.2: dP_1 = [[-0.120, 0.048], [0.147, -0.0588]] vs MC
[[-0.1198, 0.0487], [0.1472, -0.0599]]). The residual at eta = 1.0, n = 4096 (-0.81 vs -0.89, 1.5 sd) is the O(n^-1/2)
fluctuation. In Lean: `Proofs/AttentionLimit/Step2.lean` proves, by `simp; ring` arithmetic on hand-defined polynomials (`Step2.lean:24-58`), the closed form, the antisymmetry, the vanishing row,
the leading order, nonvanishing and the example eta = 1/2, y = (1,1): -3/16 (`attention_step2_closed_form`).
**What this is NOT: a theorem about `attnMomStar`.** The Lean statement is the algebra of the calculus, validated
numerically against the limit; evaluating `attnMomStar (sc 2)` needs the Gram of the G-vars across W_O's forward and
transposed uses (the Z-dot terms), which the frozen-program machinery (`FrozenEval`) can only exploit through
symmetry (it proved the zeros, not the nonzeros). The remaining gap, concretely: (a) a law of large numbers for
quadratic forms of same-matrix G-vars with constant inputs, (b) the Gaussian conditioning of W_O^T on W_O's forward
uses, (c) uniqueness of limits in probability to identify `momStar` with the explicit value. Not attempted.

**B2. Adam in the attention limit.** Not an extension of the NETSOR-plus program (the SGD program's outer-product form of
the weights is destroyed by Adam's entrywise nonlinearity; Tensor Programs IVb, as in `adam_limit` for the MLP, would be
needed: ~3k lines there for one hidden matrix). What is delivered is the update calculus and its consequence
(`attention_adam_first_step`, `Proofs/AttentionLimit/AdamFirst.lean`): the shipped Adam's first update is exactly
`g_0 / (|g_0| + eps)`. For eps = 0 it is sign(g_0), scale invariant; for a rank-one gradient g_j = a b_j it moves
sum_j u_j b_j by sign(a) sum_j |b_j| = O(n) however small a is; for eps > 0 it is at most |g_0|/eps. The first-step
gradient of W_Q, W_K is 0 in the limit (dS_0 -> 0), so at finite width it is a fluctuation of relative size n^-1/2 with
random signs, and the two regimes are: eps above the fluctuation: the SGD picture (scores move by O(n^-1/2) at step 1,
Theta(1) from step 2); eps below it (sign-like Adam): the scores move by **Theta(eta) at step 1, at every width**, in a
direction fixed by the signs of the noise. Measured on the Lean network under Adam, engine gauge (`experiments/
attn_adam_limit.py`; |score(1,0) - score_0(1,0)| after step 1, eta = 0.5, 3 seeds, slope in log n from n = 64 to 4096):

| eps0 | n = 64 | n = 256 | n = 1024 | n = 4096 | slope |
|---:|---:|---:|---:|---:|---:|
| 1e-12 | 0.450 | 0.443 | 0.444 | 0.446 | -0.00 |
| 1e-3 | 0.392 | 0.399 | 0.387 | 0.319 | -0.05 |
| 0.1 | 0.075 | 0.063 | 0.057 | 0.020 | -0.32 |
| 1 | 0.0107 | 0.0079 | 0.0073 | 0.0022 | -0.38 |
| 10 | 0.0011 | 0.0008 | 0.0008 | 0.0002 | -0.39 |

(eps = eps0 / n on the hidden matrices, eps0 on the readout, the engine's scales; slopes tend to -1/2; the crossover is at
eps0 ~ c n^-1/2 with c a small constant.) **The shipped TP calculator and `finite_trace` use base_eps = 1e-12: inside the sign regime. The calculator acts at the
leading order in the width (`tp/updates.py`: "only G's leading order enters"), so a layer whose leading-order gradient is 0 gets
a zero update and the step-1 change of the scores comes out as r^-1/2 (coefficient 3.81, Adam lr 0.02), while finite width
with the same eps is flat in r. The fluctuation-driven sign amplification is outside the calculus.**
For steps >= 2 the TP check, the engine and finite width agree on the exponent. This is a statement about eps, not an engine bug: the engine's rule says
eps tracks the gradient entry that it is added to, and for a layer whose limit gradient vanishes there is no such scale;
the engine should declare an assumption `adam_eps_above_noise` for the delay (todo P0.5).

**B3. The `unit_scores` puzzle (todo P0.5).** The premise does not reproduce, and two different things were mixed.
(i) *The exponent.* The shipped TP limit gives for the unit_scores graph (SGD / Adam / Muon, `tp_engine_check`) the change of
the scores as r^-1/2 at step 1 and r^0 from step 2 (SGD coefficients, per-step increments, lr 0.5: 0.0951 / 0.149 / 0.151 at steps
2 / 3 / 4; Adam lr 0.02: 0.568 / 0.211 / 0.238) -- the engine's order. It never says r^1/2. (ii) *Why it is not r^1/2.* In
the unit gauge the multiplier is m_u = n^-1/2 instead of the muP m = n^-1; the update of W_Q is lr * m_u * (dS ...) and its
effect on the scores another m_u, so the scores move by m_u^2 lr_u dS; equal to the muP value iff lr_u = lr_mu m^2/m_u^2 =
lr_mu / n, which is the engine's rule (W_q lr n^-1 in the SGD unit graph, n^-3/2 under Adam). With that lr the unit-gauge
second-step change is the same formulas as B1 with the (non-uniform) P = softmax(s_0): `experiments/attn_unit_scores.py`
predicts it per seed from the measured P (measured vs predicted score_2(1,0) per seed, eta = 0.5: n = 1024: [-0.041,
-0.131, 0.002] vs [-0.047, -0.129, 0.006]; n = 4096: [-0.017, -0.128, -0.062] vs [-0.019, -0.155, -0.071]). The r^1/2 appears
exactly when the lr is NOT compensated: with the muP Adam lr (n^-1, i.e. n^1/2 times the engine's n^-3/2) on W_q, W_k in the unit
graph the change of the scores grows with log-slope +0.42 / +0.39 / +0.39 / +0.40 at steps 1-4 between r = 1 and 64 (tending
to +1/2; `experiments/unit_scores_widths.py --opt adam --naive`), and in the Lean network (`attn_unit_scores.py`) the muP SGD lr (eta n instead of eta on W_Q, W_K) moves the scores 10-100x more.
(iii) *Finite width with the engine's rules* (SGD, lr 0.5, 3 seeds, r = 1 ... 64; RMS of the change since init at
steps 1-4): r = 4: 0.141 / 0.314 / 0.479 / 0.654; r = 16: 0.049 / 0.119 / 0.245 / 0.429; r = 64: 0.028 / 0.087 / 0.198 /
0.317. Step 1 decays like r^-1/2 (limit 0.197 r^-1/2 = 0.025 at r = 64) and the later steps decay towards the limit's
plateau from above (the limit series at r = 64: 0.024 / 0.106 / 0.276 / 0.448, within 2 sd of the finite values), so
"no growth" is the right observation. The RMS of the scores themselves (1.02 -> 1.13 over 4 steps, unit init) hides the
change: the change is ~0.1 against an init RMS of 1, added in quadrature (the "tiny coefficient" half of the puzzle). (iv) *The
real discrepancy hiding in the same table is Adam at step 1* (B2): with the shipped eps0 = 1e-12 the finite-width change
at step 1 is flat in r (0.36 / 0.31 / 0.30 / 0.27 at r = 1 / 4 / 16 / 64, log-slope -0.065) while the limit says
3.81 r^-1/2; with base eps 1e-2 it is 0.176 / 0.102 / 0.071 (slope -0.33, approaching -1/2) as the limit says.

### Honest summary of what is established

* Proved (Lean): the Gaussian instance of the trained attention theorem with nonzero attention weights; `glin`; the
  chi-square lower tail; the probability bound of the lower-bound event; the algebra of the step-2 closed form; Adam's
  first-update calculus.
* Numerically validated, not proved: the step-2 closed form against the limit and finite width (3 seeds); the unit-gauge
  formulas; the sign / eps regimes of Adam at step 1 (a mechanism with an exact update calculus, but the finite-width
  consequences are measured, not derived: no Lean statement about the executed attention network under Adam).
* Not done: a Lean theorem about `attnMomStar` at step 2; Adam inside the attention NETSOR-plus program; heads / tokens
  growing in the Gaussian witness; the true 1/T value independence in the witness.

## 2026-10-03 — Optimizer limits: reuse coherence, singular batches, rank-capped Muon and its regime (cloud task T3)

In one paragraph, honestly: Part A is proved for a Gaussian leave-one-out model, in which the engine's law holds exactly (no rule changed; P_eff is defined in that model as S_qq w / gamma^2, so this is close to definitional, and the P_eff of a trained network is not addressed); Part B covers repeated inputs (not dependent distinct inputs, not B > d) and gives the finite-size rank-cap theorem for Muon; Part C adds a derived `rank="auto"` option but leaves the default untouched and reads the Adam P_eff count as the rank. Everything below was run on the `t3` branch (CPU, float64). "Proved" means a Lean theorem whose axioms are propext / Classical.choice / Quot.sound only; "checked" means a numerical test against the shipped code.

**Part A: the sign / Adam update on a weight used at K = batch x positions uses (new area `AdamPositions`).**

Model (Lean `AdamPositions`): a weight row has n input coordinates; the K uses' inputs at one coordinate are
x_kj = <A_k, Z_j> with Z_j iid standard Gaussian vectors (any covariance S = A A^T of the K inputs across uses has such
an A, so uses may be correlated), independent across j; the row's backward signals g_k sum into G_j = sum_k g_k x_kj.
The step dW_j = s(G_j), s the sign (Adam's first step at eps = 0) or any |s| <= 1 (Adam's first step with damping,
s(x) = x / (|x| + eps)), acts on the input of use q as sum_j x_qj s(G_j). Write gamma = Cov(x_q, G) = sum_k g_k S_qk,
w = Var G = sum_kk' g_k g_k' S_kk', S_qq = Var x_q.

Proved (no size hypothesis; exact at every n, K, R; witness on the product Gaussian space for every n):
- Stein for linear functionals of standard Gaussians (`positions_stein`): E[x_q s(G)] = (gamma / w) E[G s(G)] for every
  bounded measurable s, and for the sign E[x_q sign G] = sqrt(2/pi) gamma / sqrt(w). This generalises
  `sign_stein_identity` from the pair (c X + R) to any jointly Gaussian pair, no degenerate case excluded.
- Exact second moment (`positions_sign_action`): E (sum_j x_qj sign G_j)^2 = n (n-1) (2/pi) gamma^2 / w + n S_qq, per
  coordinate (E x_qj sign G_j)^2 = (2/pi) gamma^2 / w, and the mean-square error of the average over the n coordinates,
  E ((sum_j ...)/n - mu)^2 = (S_qq - mu^2)/n with mu = sqrt(2/pi) gamma / sqrt(w). That last identity is the
  infinite-width statement (width = the number of coordinates summed; at fixed K, A, g the action is n mu + O(sqrt n)).
- What replaces P_eff (`positions_effective`). The engine's P_eff is P_eff := S_qq w / gamma^2: the energy share of the
  test use's own gradient in the summed gradient, 1/P_eff = gamma^2 / (S_qq w) = <c^2> of the 2026-09-30 derivation.
  (a) Cauchy-Schwarz: P_eff >= 1 for every A, g, q, with no upper bound by K (a use whose own backward signal is small
  against the others' has P_eff >> K); (b) independent uses with equal backward signals: P_eff = K; (c) equally
  correlated uses (correlation rho): P_eff = K / (1 + (K-1) rho) in [1, K], <= 1/rho, so P_eff SATURATES at 1/rho however
  many positions are summed (the effective sample size of correlated samples; this is the closed form behind the
  saturation measured for HDiT in 2026-09-30); (d) size certificate: for n >= 2 the exact gain^2 is within the factor pi of
  S (n + n^2 / P_eff), so its exponent reading is `rules.update_gains`'s max(fan_in - p/2, fan_in/2).
- Bounded steps (`positions_step_bound`): for any |s| <= 1 the same second moment holds with
  n (n-1) ((gamma/w) m_s)^2 + sum_j E (x_qj s(G_j))^2, m_s = coherentMean s w, and |m_s| <= E|G| = sqrt(2/pi) sqrt(w), so
  every damped / bounded step is at most as coherent as the sign: damping can only dilute. Adam's damped first step has
  a nonnegative coherent mean (the sign of gamma).

Checked (shipped `calculus.Elementwise.execute`, first step, float64, 3 seeds; `tests/test_claims_adam_positions.py`):
- measured / exact second moment: 0.98-1.01 for independent equal uses (P_eff = 6), independent unequal (P_eff 13-27),
  equally correlated (P_eff = 3) and random mixing (P_eff 42-635), n = 64 and 256.
- P_eff of equally correlated uses (rho = 0.1) through the coherent mean: K = 2, 8, 32, 128 measured 1.83, 4.74, 7.78, 9.31
  vs formula 1.82, 4.71, 7.80, 9.34 (cap 10).
- damped Adam, eps / sqrt(w) = 0.1, 1, 5: measured / exact 1.00-1.01; coherent mean 0.90, 0.52, 0.19 of the sign's.
- exponent reading along rays n = N, P_eff = N^p (independent equal uses, n = 64..1024): measured RMS-gain slopes
  0.996, 0.738, 0.534 vs the engine's 1, 3/4, 1/2 for p = 0, 1/2, 1.

Result: the engine's sign-coherence law (fan_in / sqrt(P_eff), `calculus.Elementwise` -> `rules.update_gains`) is
holds EXACTLY in this Gaussian leave-one-out model, including its constant (sqrt(2/pi)) (P_eff is defined as S_qq w / gamma^2, so this is close to definitional; the P_eff of a trained network is not addressed), for correlated uses and for damped Adam; the dilution law
does not depend on whether Adam is in the sign regime or the linear (eps >> gradient) regime (the ratio of the coherent
part to the entry size is gamma / sqrt(w) = 1/sqrt(P_eff) in both; the linear regime is argued, not a Lean theorem). No
engine rule changed, the behaviour dump is byte-identical. What the proof does NOT give: (i) that a trained network's
(x_qj, G_ij) pairs are Gaussian and iid across j beyond init / the Tensor Programs limit at fixed K (the leave-one-out
independence of the row's backward signals from a single input coordinate is the Tensor Programs step, assumed here);
(ii) gradient directions that change between steps (EMA mixing of different examples; "this acts like a larger P_eff" stays
a hypothesis); (iii) non-Gaussian features: a ReLU's nonzero mean is a shared noise component of A (P_eff -> 1 for fully
shared uses), so the model covers it only if the user states the covariance; the engine still takes P_eff as a declared
input (the theorem says what it must be, not that a trained net has it). The transposed action (backward) has its own
P_eff (swap the roles of inputs and backward signals); the engine uses the one `positions` for both.
Relation to `adam_batch_limit`: that limit proves existence of the width limit for B uses with an abstract outer
functional; this area gives its closed form for the Gaussian first step. Positions are further uses of the same weight
(K = B x positions slots; AdamBatch with B' = K when the loss decouples across positions).
Incidental, and relevant to todo 13: w = P_eff gamma^2 / S_qq, i.e. the summed gradient entry is sqrt(P_eff) times the
test use's own contribution (not averaged down): the engine's eps growing like sqrt(P_eff) (table `eps` column of
`deep_modern_tied_pos`) is this identity; it overlaps the SDE B^-1/2 only through the loss normalisation.

**Part B1: singular-Gram batches. Only REPEATED inputs are covered.**
- Adam (`adam_batch_dedup`, `adam_batch_tanh_weighted`): a batch in which several samples share an input trains EXACTLY
  like the batch of its distinct inputs with the loss derivative of each class aggregated, l~'_u = (B'/B) sum_(b in class u)
  l'_b: the batch-mean gradient is linear in each sample's loss derivative, so the gradients, the executed Adam runs
  (every width, every initial network) and the outputs coincide (proved, `Dedup.run_eq`). Convergence in probability then
  transfers from the distinct batch to the repeated one (the initial arrays agree because the first d + 1 columns are row
  sums of matrices 1..d+1; the smaller Gaussian family is a marginal of the larger, `matsLaw_restrict_le`). Headline: for
  tanh + logistic with B' distinct samples of nonsingular Gram matrix, each repeated m times, the executed output converges
  for every T and m, although the repeated batch's Gram matrix is singular for m >= 2 (non-vacuity: standard basis, every B').
- Muon (`muon_batch_repeated`): same for the m-fold repetition (`repCfg m C`): executed states equal at every width,
  `muon_batch_limit`'s output limit transfers, and `rep_gram_singular`: for m >= 2 the repeated batch's Gram matrix is
  singular, witnessed on the whole ray of batch sizes.
- Checked (shipped `EngineOptimizer`, 3 initialisations, n = 16..64; `tests/test_batch_repeated.py`): repeated vs aggregated
  distinct batches (Adam: multiplicities (2,2,2), (3,3,3), (1,3,2), (4,1,1); Muon m = 2, 3) agree in outputs, first-layer
  pre-activations and weights to <= 1e-12 (Adam) / 1e-9 (Muon, Newton-Schulz).
- NOT done, and why: dependent but DISTINCT inputs and B > d with distinct inputs. The Gram-nonsingularity argument of
  `adam_batch_gram_pivots` / `muon_batch_limit` is a first-order argument that needs the linear independence of the inputs;
  with a nonlinear activation the forward pivots should generically be nonzero (act(x_3) is not a linear combination of
  act(x_1), act(x_2) in L^2) but the dynamic limit's pivots at later steps are not controlled. Unequal multiplicities for
  Muon (the config has one loss and uniform weights; the aggregated gradient weights the samples unequally). The
  other trained quantities (h1, h2, v) of the repeated batch transfer the same way (not formalized); delta h2 differs by
  the scalar l'_b(f)/l~'_u(f). SGD (`batch_limit`) needs no Gram hypothesis and was not touched; relu's `NonDegenerate` /
  `KinksOK` for repeated inputs is unchanged (false).

**Part B2: rank-capped Muon (`muon_rank_cap`, Lean `RankCap`).** For every g (any shape, any step count, eps >= 0): if
rank g <= R then ||orthogonalise g||_F^2 <= (121/100)^2 R, i.e. the entries have mean square <= 1.46 R / (m n);
after >= 5 steps ||orthogonalise g||_F^2 >= (17/25)^2 #{normalised singular values >= 7/2500} (exact:
||NS_k(X)||_F^2 = sum_j phi^k(d_j) over the eigenvalues d_j of the oriented Gram matrix). So for a gradient of flat
spectrum over r directions, ||O||_F^2 is in [0.46 r, 1.46 r] for every r up to ~1.3e5, which is the `r = min(R, m, n)` reading
of `Orthogonal.entry`. In the TP regime (fixed batch x positions) this is the O(sqrt R / n) rank-one-like entry of
`muon_batch_limit`.

**Part C: Muon's rank regime derived from the graph.** `Orthogonal(rank="auto")` takes R from the parameter's
`ParamGeometry.uses` (the componentwise max of its ops' `positions`, the engine's only count of per-step uses; a rank is
at least 1), via `Transform.resolved(geometry)` in `Chain`; "one" when R is fixed (equal to `Orthogonal("one")`, checked),
a Mono otherwise, and the regime follows from min(R, fan_in, fan_out): no threshold. The derived stored update size
mu = width^(min(rho,1)/2 - 1) for R = width^rho (checked for rho = 0, 1/4, 1/2, 1, 2; equal to an explicit
`Orthogonal(rank=Mono)`). The lr / eps / init table of a Muon hidden matrix is INDEPENDENT of the regime (the rank only
splits the same product Gq qmu between the entry scale and the gain, `muon_actions`; checked: identical tables for full,
one, auto); the regime shows in mu, hence in weight decay and the update-to-init ratio.
Validation (`tests/test_muon_rank.py`, executed `orthogonalise`, G = A B^T with K Gaussian uses, float64, 3 seeds,
n = 64, 128, 256): the proved cap and band hold for every K (K = 1 .. 16 n); r_eff = ||O||_F^2 is 0.69-1.17 of min(K, n) for
K >= 2 (0.485 at K = 1: one singular value is mapped to 0.70 by 5 steps), rises like K up to K = n and is flat beyond it
(plateau 0.77-0.81 n, independent of K to 3%); the switch is at K = n (smallest K with r_eff >= 95% of the plateau is n for
every n tested; the two asymptotes cross at K*/n = 0.7-1.0). Entry slope along K = n^rho (n = 32..256): rho = 0: -1.000,
0.5: -0.80 (engine -3/4; finite-size, K = 6..16), 1: -0.50, 1.5: -0.48 (engine -1/2).
What reduces r_eff below min(K, n) at K ~ n is the lower edge of the spectrum: singular values with normalised value
< 0.0028 are not lifted into the band; the fraction above it is 0.94, 0.91, 0.89 of n at K = n for n = 64, 128, 256 and
decreases slowly with n (0.96-0.98 at K = 2-8 n): a constant-factor effect at these widths that grows with width, bounded
by the band theorem, not captured by the exponent rule.

Decisions left open: (1) `Orthogonal()`'s default stays "full" (R >= every fan), because flipping it to "auto"
turns every graph that does not declare `positions` (default ONE: "fixed", the TP limit) into rank one, which is the
opposite of real training (batch x sequence >> width); the behaviour dump is unchanged. (2) R is read from `positions`,
the Adam dilution count P_eff; the rank of the gradient is the hard count of independent uses K >= P_eff, so for strongly
correlated uses (P_eff << K, see Part A) `auto` under-estimates R (K up to ~1e5 stays flat-lifted). A separate `Graph(uses=...)`
would remove this; not added (outside T3's files).

## 2026-10-03 — Gaussian constants: the remaining coefficients and accurate quadrature (cloud task T4)

Branch `t4` (3 commits on top of the integration branch). CPU only. Nothing here was run on a GPU.

**Part A: which 18 were uncertified, and what happened to each.** The 18 were the two silu / gelu readouts and 16
deep-transformer targets. Now 83 of 92 are certified (kernel-checked by `Coefficients.<Name>.nonzero`, all over the
documented boxes); 9 are not, each with a stated reason.

**What "certified" means here:** 83 of 92 coefficients have kernel-checked interval certificates under stated readings. The kernel checks interval arithmetic of Python-built expression trees, not that the number is the network's limiting coefficient; the readings (`gp_limit`, `gradient_independence`, `qk_independence`, `readout_term_noncancellation`, `elementary_sup_bounds` (grid-checked), ...) are listed below. Some lower enclosures are tiny (e.g. `mu[W_o]` >= 2.9e-25).

| target(s) | before | now |
|---|---|---|
| `sigma[q_norm]`, `sigma[k_norm]` (norm over the fixed `head_dim`) | no closed form for E[g² r/(r+ε)] | **certified** (C ≥ 0.9 at the typical point). New Lean claim `fixed_norm_output_lower`: E[ms/(ms+ε)] ≥ (1−δ)(1 − √(2dt/(πv))), t = ε(1−δ)/δ, for any d coordinates of which ONE is N(0, v) (the others arbitrary); ms > t ⇒ ratio ≥ 1−δ, ms ≤ t ⇒ x₀² ≤ d·t, a Gaussian interval of density ≤ 1/√(2πv). δ = 1/10. |
| `mu[ln_mlp]`, `mu[W_up]`, `mu[W_down]` ("backward through ln_f") | norm backward had only an init lower bound | **certified**. Readings: RMS-norm backward over a growing dim (`_norm_backward`: dx is the centred Gaussian u/r in the width limit, ms between ms(u)/(ms_hi(x)+ε) and ms_hi(u)/(ms(x)+ε); the upper end is `rms_norm_backward`'s inequality for every draw), residual backward, and an UPPER bound on the residual stream (`_stream_upper_bounds`: start + L·a²·branch moments, `residual_forward`; with α = 1 the branches add L⁻¹ and vanish in the limit). |
| `mu[W_o]` ("sum over 2 uses") | no reading | **certified**. `_combine_uses`: the gradient of a tensor read by several ops is the dominant path if every other path's mean-square UPPER bound has a strictly smaller exponent (Cauchy–Schwarz: ms(a+b) is within (√ms a ± √ms b)²; E\|a+b\| ≥ E\|a\| − √ms b). Here res_attn's gradient is res_mlp's (identity path) plus the MLP path, smaller by the branch factor squared L⁻². With equal exponents (a tie) or an unread path: no reading. |
| `alpha[scores]` ("requirement row: input of softmax must be O(1)") | assumption-free but no coefficient | **certified**: a multiplier that binds through requirement rows "input of X must be O(1)" only is attained iff that input really reaches C·N⁰, C ≠ 0, which is the module's own definition of attained. The scores' init mean square is f²·d·ms(q)·ms(k) (`contract_init_forward`, Lean, exact), ≥ 0.81 (= 0.9²) from the qk-norms' bounds. |
| `sigma[W_out]` of MlpSiluSgd / MlpGeluAdam (readout through a NON-monotone layer) | two-variable Gaussian integral, no closed form | **certified for base lr ≤ 1/4** (the certificate's `eta` box; the default goes to 10). First order minus a Taylor remainder: pointwise `-u G ≥ c F'(s)²u² − (S₂/2)c²F'(s)²\|u\|³` (SGD) and `-u G ≥ η(\|g\|−ε) − \|u\|S₂(kη)²/2` (Adam, with `adam_step_lower`), proved in Lean (`smooth_shift_lower`, `Proofs/Coefficients/SmoothShift.lean`: Taylor via monotonicity of F(s+t)−F(s)−F'(s)t ∓ S₂t²/2). The expectation is the certificate: SGD −E[uG] ≥ cτ²E[F'²](1 − S₂√(2/π)cτ), Adam −E[uG] ≥ η(kE\|u\|(E[F'²]/sup\|F'\| − S₂kη/2) − ε), with S₂ = 3/5 (silu), 4/5 (gelu) and the Gaussian-moment atoms E[F'²]. The factor in brackets is a certified positive side condition. Over the default box it is "undetermined" (never forced). |
| `mu[embed]`, `mu[ln_attn]`, `mu[W_q]`, `mu[W_k]`, `mu[W_v]`, `mu[q_norm]`, `mu[k_norm]` | sum over uses | **not certified (7)**: all need the gradient through attention (softmax of Θ(1) scores: the weights are not uniform and their joint law with the values and the output gradient has no closed form here), and for W_q, W_k, W_v, q/k-norm gains and the embedding the gradient is a sum over the K attended positions, not rank one, so the first-step pairing bounds (rank-one) do not apply (the P_eff assumption). |
| `alpha[res_attn]`, `alpha[res_mlp]` | assumption rows | **not certified (2)**: they bind through the stream-change row, which carries the `depth_alignment` assumption (diluted: blocks' updates add coherently, propagated changes do not). That coefficient is the depth-coherence question of T1, not a per-op constant. |

Validation (never an input; `tests/test_coefficient_certificates.py`, `tests/test_claims_coefficients.py`):
- fixed-dim norm bound against the exact expectation (scipy quad of the χ² density), 144 combinations of d ∈ {1,2,8,64},
  v, ε ∈ {0, 1e-12, 1e-6, 1e-3}, δ ∈ {0.01, 0.1, 0.5}: bound ≤ exact ≤ 1 everywhere;
- norm backward against torch autograd of the executed norm, n = 2¹⁶, three input scales, three seeds: ms(dx) = ms(u)/(ms(x)+ε)
  within 2/√n, E\|dx\| = √(2ms/π) within 2%, the upper bound for every draw;
- stream upper bound: the final stream's excess over the start decays like 1/L (4 → 32 blocks: the excess falls by more than 4×);
- deep transformer at step 1, 4 seeds, 16 positions, loss at the last, **the LAST layer's weights** (see below): measured /
  predicted ≥ 0.95 for every certified target at 2 layers and at 16 layers (factor 1/8): `sigma[q_norm]` 1.11,
  `mu[W_o]` 8.5 / 6.5, `mu[ln_mlp]` 8.0 / 8.0, `mu[W_up]` 31 / 32, `mu[W_down]` 1.6 / 1.5 (2 / 16 layers); the Adam bounds are
  lower bounds (pairing `<G,U> ≥ ‖G‖₁ − nnz ε`), loose by these factors, not wrong;
- `alpha[scores]`: predicted 0.81, measured 0.99–1.03 at head_dim 1, 4, 16;
- silu / SGD readout vs executed MLP (24 seeds, width ratios 2 / 8 / 32): measured / predicted 1.01 / 1.04 / 0.99 (the bound is
  nearly tight at base lr 1e-2); 3 seeds scatter by 25% (one input column sets the hidden scale). gelu / Adam: 2.6–2.9 (loose);
- the two smooth-readout expectations against Monte Carlo (3·10⁶ draws, tanh / sigmoid / silu / gelu, ρ = cτ ∈ {0.05, 0.3, 1}
  and η ∈ {0.01, 0.1, 0.25}): bound ≤ measured; Stein's identity −E[uG] = cτ²E[F'(s)F'(s − cF'(s)u)] matches the measured value
  to 2%; sup \|F'\|, sup \|F''\| of the four activations on a 4·10⁵-point grid.

**A test-harness bug found on the way (the engine was right).** `_run` in `tests/test_coefficient_certificates.py` measured the
step-1 change of the FIRST layer's weight (`p__0`) against the LAST layer's recorded input. Harmless for the certified targets
that exist once (`ln_f`, `unembed`), wrong for any per-layer parameter: layer 0's gradient also comes from the other positions
through the later layers' attention (not rank one), which made the first measurement of `mu[W_down]` 7.5× below its bound.
The harness now reads the last layer (whose gradient comes from the loss position alone, the `one_sample_one_position` setting).

**What the new certificates assume (all listed per file in the generated Lean headers).** `gp_limit`, `gradient_independence`,
`init_independence`, `readout_mean_lower_bound`, `readout_term_noncancellation` (as before); new: `qk_independence` (the hypotheses
of `contract_init_forward`: independent W_q / W_k rows, pairwise uncorrelated coordinates by sign symmetry), `smooth_shift_taylor`
(the Lean pointwise inequality holds with S₂ = the elementary sup \|F''\|, and its expectation is taken with independent Gaussian s, u),
and `elementary_sup_bounds` now also covers \|silu''\| ≤ 3/5, \|gelu''\| ≤ 4/5 (grid-checked, not proved). The stream's upper bound and
the dominance rule are LIMIT statements in the depth (finite-L corrections are O(1/L)); the norm backward and the Gaussian law of dx
are width-limit statements (O(n^-1/2)). Not proved in Lean: those limit steps, Jensen, the Gaussian regression's identification with
the network's weights (as before).

**Open reconciliation (todo P0.3).** `contract_init_forward` (`Generated/Attention.lean:53`) assumes unconditional independence of the query and key rows, which fails for the self score (q and k read the same token). T4 cites it under `qk_independence`, which is a conditional statement. The two need reconciling.

**Part B: quadrature.** `constants.gaussian_mean` / `act_rms` were 120-node Gauss–Hermite: nodes ≈ 0.29 apart in z at the centre, so a
kink or transition at scale 1/r in z is lost for r ≳ 4. Measured against 30-digit mpmath: relative errors 8e-4 (tanh, r = 4),
1.8e-2 (r = 10), 4e-3 (r = 100); sigmoid 1.3e-3 at r = 10; sin at r = 10 was 0.757 for a value that is 0.7071; silu 8e-5 relative at
r = 10. Replaced by composite Gauss–Legendre (24 nodes per panel, panels of width min(1, feature) with `feature = 1/input_rms`, tail
cut at ±10, optional declared kinks `breaks`): relative error ≤ 1.2e-16 vs mpmath for tanh / sigmoid / silu / gelu / sin at
r ∈ {0.01, 1, 4, 10, 30}, ≤ 1e-11 vs QUADPACK with breakpoints every 1/r at r = 100 and 1000, sin exactly its closed form at
r = 0.5 … 800. Cost O(r): 0.02–0.05 s at r = 100. Error bound (docstring, `gaussian_mean`): truncation < 1e-20·C for \|f\| ≤ C(1+\|z\|)²;
per panel the Bernstein-ellipse bound with ρ ≥ 6.4 (singularities at distance ≥ π/2 for tanh / sigmoid / silu, none for gelu / sin),
so ρ⁻⁴⁸ < 1e-38, far below rounding; `error=True` also returns the a-posteriori |Q(h) − Q(h/2)| (an estimate, not a bound; it
flags an undeclared kink: test with \|z − 0.7\|). Unit scaling is unchanged: \|new − old\| ≤ 3e-13 at input_rms = 1 for the five
quadrature activations, asserted ≤ 1e-10 on r ∈ {0.9, 1, 1.1}; the old rule was already off by 7e-7 (tanh) at r = 2. **Behaviour dump.** The `derivation` golden is
byte-identical (`test_behaviour_dump.py`, all cases but `execution` pass). The `execution` case already fails on the base commit on
this Linux machine (torch RNG), so I compared the dumps `python tools/behaviour_dump.py execution` writes on the base commit and on
this branch (same machine): exactly **101 lines differ, 174 numbers, each by at most 5.6e-16 relative (the last digit)**: 65 `rms <tensor>`
rows (GraphModel's predicted RMS, which calls `act_rms` for silu / gelu at an input RMS of order 1, e.g. `rms act (0.5964692111227139, …)`
→ `(0.5964692111227138, …)`) and 36 `op_scale <gate|…>@<layer>` rows (unit scaling's constant, e.g. `1.6765324703310904` →
`…907`). No other line changes. The golden `tests/golden/execution.txt` was NOT edited (it is generated on the machine that
maintains it, where the case passes): regenerate it there with `python tools/behaviour_dump.py execution --update` (expect only these
last-digit changes; 79 of the 101 old lines occur verbatim in the committed golden, so the change is platform independent apart from
the digits the golden already carries from its own libm). The finding test in
`tests/test_claims_act_lower.py` now documents the old failure (the legacy rule kept inside the test) and asserts the new constants lie in
the proved brackets at every variance from 0.01 to 10⁶.
**Update after integration:** the execution golden was regenerated afterwards on the reference machine (commit bea74dc, together with T7's changes), so no regeneration is pending.
Not changed: `act_corr` (2-D trapezoid on [−8, 8], 801 points per axis). In the separable case rho = 0 it agrees with the 1-D
rule to 1e-14 up to r = 30 and to 1e-7 at r = 100; rho ≠ 0 at large scale was not examined.

Test-suite note: `tests/test_coefficient_certificates.py::test_transformer_coefficients_lower_bound_the_executed_model` now runs at 2 and 16 layers (3 minutes in total).

## 2026-10-03 — LoRA and pretrained graphs: the limit, A's init, and the frozen-parameter leftovers (cloud task T5)

Branch `t5`. Nothing here was run on a GPU. Every experiment is CPU, 3 seeds unless stated.

**Change (TP limit).** `tp.series.bilinear(..., fluctuation=...)`, `tp.tape.Tape(fluctuations=True)`,
`LimitModel(fluctuations=True)` (the default; `False` is the old LLN-only limit). A moment over a width-growing dim
whose LLN limit is exactly zero (an odd integrand under a source, parity) and whose output has no growing dim (a
LoRA's A x with the rank fixed, a head's logits) is no longer dropped. It is kept as its CLT fluctuation: a sampled
Gaussian of order r^(e_a + e_b + shift + 1/2 per summed dim), variance rescale^2 E[a^2 b^2] over the particles (the
n-term sum replaced in law by sqrt(n/V) times the V-particle sum). Consequences:
- **Parity of the new term is mixed in every source of the pair, not odd.** The term is a *global* random variable
  (a function of all the particles it sums over); a later law of large numbers over other coordinates conditions on
  it. Odd parity would zero e.g. sum_i B_ik g_i with B = -lr sign(g_i u_k), whose value sign(u_k) lr sum_i |g_i| is
  not zero. (First attempt used odd and froze A's whole update: A's gradient and everything downstream came out 0.)
  The price: a mixed term never forces an exact zero, so Monte Carlo noise can appear where the truth is 0.
- **Calibrated against its null.** E[rms^2] of the sampled head logits over seeds equals the analytic
  E[a^2 b^2] value (40 seeds: 0.252 +- 0.012 against 0.246; `tests/test_tp_limit.py` asserts it over 24 seeds).
- **Against explicit finite width** (`tests/test_tp_lora.py`: one adapter on a frozen base, rank 8, 8 examples, Adam, width
  ratio 32, 20 seeds, 3 steps): second moments of A's output, of the adapter's output B(A x) and of the block output
  agree within 4 standard errors + 3% at every step. 40-seed run: B output 0.0282 vs 0.0280, A output 0.665 vs 0.646
  (1 sigma ~ 0.025). The rank-8 x 8-example Gaussian is shared by every coordinate, so seeds are what average.
- `Trace.fluctuations` is kept for what the series still cannot hold (growing-output moments, LLN-only mode); the head's
  logits at init are now ordinary series terms (`forward*` rows become `forward`).

**Result 1: the engine's LoRA rules agree with the limit from step 2.** `lora_stack` (frozen embedding / base /
unembedding, adapters on W_up and W_down, a representative block of 2), Adam with eps -> 0, engine rules (every A
sigma n^-1, lr n^-1; B lr 1; fresh-frozen base): of 143 rows (forward, delta, grad, update of every tensor at steps
0-4) 124 agree; the other 19 are 15 first-step rows annotated "engine's order from step 2" and 4 rows of the 'stream'
tensor, whose layer-0 value is the frozen embedding and never changes (a representative-block artefact, not a
disagreement; `tests/test_tp_lora.py` excludes it). The first step is
degenerate exactly as the finding of 2026-10-02 says: A x = n^-1/2, so the adapters' outputs change by n^-1/2 at step 1
(B's step is sign-like and Theta(1) per entry, but acts on an n^-1/2 input), and from step 2 A moves by n^-1 and every
output by Theta(1). SGD, same graph (lr 0.5): the single adapter agrees (4 first-step rows), but the stack does not
reach the engine's orders in 7 steps (below).

**Result 2: which A init is maximal.** Hand derivation (Adam, eps -> 0, one adapter, rank r fixed, A entries n^-s, A's
lr n^-a, B's lr n^-b; the stream gradient g_i > 0 entrywise has no effect on sizes because Adam is scale free):
1. step 1: u0 = A0 x is a Theta(n^(1/2-s)) Gaussian r-vector shared by all coordinates; B's step is -n^-b sign(g_i u0_k)
   (sign-like whatever the size of u0), so the adapter's output changes by n^(-b+1/2-s) sign(-g_i) sum_k |u0_k|;
2. B != 0 gives A its first gradient at step 2: d = B^T g = -n^-b sign(u0_k) sum_i |g_i|, so A's step is
   +n^-a sign(u0_k) sign(x_j): A x grows by n^(1-a) *along the sign pattern u0 chose*. The init sample u0 supplies only
   signs (Adam), and B used the same signs, so the init term neither helps nor fights the update path: it is a
   transient of relative size n^(1/2-s) / (lr t n^(1-a)). The adapter's output change is Theta(1) iff a + b = 1 (and
   b >= 1/2 - s, stability of step 1): these match LoRA+'s LR exponents for its analyzed initializations;
   extending them to other s is our derivation;
3. *the stack fixes s.* A_l reads a stream whose change Dh is aligned with A_l's rows (the next block's A^T u, the same
   spectral-gain argument as 2026-10-02), so A_l0 Dh = Theta(n^(1-s) |Dh|); with a maximal stream change |Dh| = Theta(1)
   stability needs s >= 1. s > 1 is the same function class (a gauge: a smaller init only lengthens step 1's
   degeneracy), s = 1 is the largest stable init. The reference n^-1/2 is maximal only for an adapter reading a
   frozen input (the first block): the engine gives exactly that there (`test_lora_adapters_get_rules`: single
   adapter, sigma n^-1/2) and n^-1 for a stack, whose representative block stands for all L.

Checked numerically, limit (`experiments/tp_lora_limit.py`, pretrained base trained 3 steps in the limit then frozen,
Adam, eps -> 0, 3 seeds, 5 fine-tuning steps; a row counts only if it is not noise: same order at a quarter of the
particles with a coefficient > 1.6x larger):

| arm (A init sigma, lr_B; lr_A n^-1 unless stated) | the engine's own claim for it | the limit, 3 seeds |
|---|---|---|
| **A n^-1, lr_B 1 (the engine's rule)** | maximal | maximal (every row agrees from step 2) |
| A n^-3/2, lr_B 1 | maximal, no issues | maximal (a smaller init is the same class: only step 1's degeneracy lengthens) |
| A n^-1/2, lr_B 1 (LoRA+ rates on the CLT init) | 13 violations (A out r^1/2, stream r^1) | the limit's own check aborts: the tanh input grows like r^1/2 |
| A n^-3/4, lr_B 1 | 13 violations | aborts: input grows like r^1/4 (the engine's exponent) |
| A n^-1, lr_A n^-1/2 (too large a step for A), lr_B 1 | 23 violations | aborts: input grows like r^1/2 |
| A n^-1/2, lr_B n^-1/2 (the lazy "upstream-first" arm) | lazy: 8 tensors change by r^-1/2 | inconclusive: A-out rows at r^1/2 above the claim 0 with tiny coefficients (0.004-0.008) in 3/3 seeds, but the noise floor is the same size |
| A n^-3/4, lr_B n^-1/4 | lazy | inconclusive (same) |
| A n^-1, lr_B n^-1/2 | lazy | lazy as claimed in 2/3 seeds (27 rows under the noise floor), 1 seed one stray row |

and finite width (`experiments/lora_a_init.py`: the pretrained adapter stack, widths 64-1024, Adam lr 0.02 (base),
3 seeds, 100 steps; slope of the RMS change of one step against log width, engine's exponent in brackets):

| arm | tensor | engine | s1 | s2 | s5 | s10 | s30 | s100 |
|---|---|---|---|---|---|---|---|---|
| engine (A n^-1) | logits | 0 | -0.53+-.08 | -0.36+-.09 | -0.18+-.08 | -0.08+-.02 | +0.09+-.10 | +0.08+-.09 |
| | stream, last block | 0 | -0.50+-.05 | -0.34+-.05 | -0.16+-.05 | -0.09+-.05 | +0.09+-.14 | +0.15+-.08 |
| | later blocks' A out (c_out-like, last block) | 0 | -1.02+-.04 | -0.08+-.03 | -0.10+-.07 | -0.11+-.13 | +0.02+-.18 | +0.03+-.12 |
| A n^-1/2, solver's B rates (lazy) | logits | -1/2 | -0.53+-.08 | -0.54+-.08 | -0.54+-.08 | -0.49+-.06 | +0.14+-.07 | +0.10+-.07 |
| | later blocks' A out (last block) | 0 | -0.52+-.04 | -0.11+-.04 | -0.11+-.06 | -0.15+-.10 | **+0.40+-.05** | **+0.42+-.12** |
| A n^-1/2, LoRA+ rates (B lr 1) | logits | 0 | -0.03+-.08 | -0.02+-.09 | +0.13+-.07 | +0.22+-.09 | +0.01+-.02 | +0.09+-.14 |
| | later blocks' A out (last block) | +1 | -0.02+-.04 | +0.09+-.08 | +0.41+-.07 | **+0.72+-.14** | +0.32+-.03 | +0.31+-.24 |

Reading: (a) the engine's n^-1: the first-step shortfall (-0.5 on the stream and logits, -1 on a block whose A reads
the n^-1/2 stream) closes within ~10 steps at lr 0.02 (slopes -0.5 -> -0.36 -> -0.18 -> -0.08 on the logits), and the
adapters' A outputs sit at 0 +- 0.2 at steps 30 and 100; the 10-step coordinate check of 2026-10-03 caught the
transient. Logits and stream of *every* arm sit at +0.1 +- 0.1 at step 100 (per-step changes there are tiny, the 32-example
training batch is fitted), so only the A outputs separate the arms late. (b) The reference n^-1/2 init with the solver's
B rate (lazy arm) is lazy as claimed (logits -0.5 through step 10) and then *unstable*: the later blocks' A outputs
grow like n^+0.40 / +0.42 at steps 30 / 100 (the engine claims 0 for that arm too: its exponents are per step at fixed
t, and the lazy stack's stream change n^-1/2 t meets the spectral gain n^1/2 at t ~ n^1/2: 8-32 steps here, which is
where the slopes turn; a reading, not a derived crossing time). (c) Kaiming A with LoRA+'s B rate blows up as the engine
says (+0.72 at step 10 against the engine's +1). So the engine's A init is not starving the adapters; it is the largest
init that is stable in a stack.

**What the engine misses (found, not fixed).**
- *Near-saddle onset.* `onset.py` knows exact zeros (B = 0). A at sigma n^-1 makes the adapter path an *n^-1/2-small*
  start. Adam is scale free, so the onset is one step (above). SGD is not: in the limit (lora_stack, SGD lr 0.5, 3 seeds,
  12 steps) B's update is r^-1/2 and A's r^-3/2 with coefficients growing geometrically (x1.64..1.68 per step, three
  seeds), so the engine's orders (B r^0, A r^-1) are reached only after ~ln(n^1/2)/ln(1.65) steps (about 13 at
  n = 1024): a log n onset that no exponent-level rule sees. At fixed T, n -> infinity the SGD stack never reaches its
  claimed per-step orders. The growth rate is an O(1) constant (the product of the two layers' lr and
  the gradient constants), not derived.
- *Adam eps.* The rule sets B's eps at the gradient of the *trained* adapter (n^-1, activation size 1). At step 1 B's
  gradient is g u0 with u0 = n^-1/2: eps dominates it by n^1/2 when eps's constant is O(1) relative to it. The limit
  cannot show this (`adam_direction` raises "eps dominates"; the runs above use eps -> 0). In practice (eps 1e-8, gradients
  ~1e-5) it is not dominated, so this is a statement about the exponent calculus only.
- *The limit cannot resolve r^-1/2 below its Z-dot noise floor.* The frozen base's Gaussian matrices leave an order-0
  Monte Carlo term (coefficient ~ N^-1/2: 0.027 / 0.0145 / 0.0051 at 16 / 64 / 256 particles) that sits above a lazy
  arm's true r^-1/2 changes, so lazy arms are classified "as claimed", not confirmed, by the limit; the finite-width run
  above is their evidence.

**Part B.**
1. *Free multipliers pinned.* `Graph.freeze(<free multiplier's output tensor>, pretrained=...)`; `solve._pretraining` returns
   its derived value from the same pretraining copy as the parameters, `derive` pins its alpha variable to it
   (`solve._solve(pinned_factors=...)`). Found example (`tests/test_pretrained_pins.py`): with Kaiming A pinned
   (`init={A: n^-1/2}`) and the residual multiplier free, the solver *rescaled the pretrained network's own residual
   multiplier* to L^-1 n^-1/2 (changing the function the base computes) and kept B at lr 1; pinned, the multiplier keeps
   L^-1 and B gets lr n^-1/2 (the lazy rule). **No natural graph differs**: I searched the all-trained / fine-tuning
   derivations of the deep transformer with 8 subsets of {W_q, W_k, W_v, W_o, W_up, W_down, embed, unembed} frozen
   (Adam and SGD), a LoRA block with a free multiplier before / after each layer (Adam, SGD, Muon), and the adapter
   stack with a free residual multiplier: the free multipliers (attention scale 1, residual L^-1) come out the same.
   The pin matters only when something else forces them off, e.g. a hand-chosen adapter init; it is mechanical
   (not a derivation that changes any shipped result: the derivation dump is byte-identical).
2. *`rules.forward` of a pretrained random weight.* A weight with a random part, a grown part and no update (trained then
   frozen) is random + grown at the start of fine-tuning. `rules.forward` now adds the primitive's change rule for a live
   update of the grown size with the input unchanged: a pretrained head's init logits are O(1) (before: n^-1/2); a
   fresh frozen head is still n^-1/2. General (every primitive's `delta`; no per-op code), a trainable weight's `grown`
   (= its mu) is excluded (mu is set). Checked in the limit (`test_the_limit_agrees_a_pretrained_head_starts_at_order_one`,
   a 3-tanh MLP whose readout is trained 3 steps, then frozen): leading order of the logits at fine-tune init r^0
   (coefficient 0.165) pretrained, r^-1/2 (0.44) fresh, every row agrees.
   - *Side effect, found and fixed:* the grown part must act with the structure it was trained with. A base pretrained
     under HyperP (Muon on hidden matrices: flat updates) has W (sigma, mu) = (n^-1/2, n^-1/2); acting with Adam's
     sign gain (fine-tuning optimizer) its init forward is n^1/2 and the derivation is infeasible
     (`test_a_base_pretrained_under_an_assignment` failed). `_pretraining` now also returns each pretrained
     parameter's (structure, rank cap) from its own derivation, and `derive` overrides them in the assumptions'
     per-parameter `structures` / `update_ranks` (same values, hence no change, when the base was trained with the
     derived-for optimizer). This also changes how a pretrained grown part acts on a *change* (`Linear.delta`'s grown
     term used the fine-tuning optimizer's structure before): more right, untested beyond the HyperP-base test.
3. *The last block's c_out adapter, n^-1 slower than predicted.* **Not explained; narrowed.**
   - It is not the order, the solver, or the engine's exponents: the same anomaly is in the fully trained null of the
     GPU runs.
   - It does **not** appear in a fresh plain GPT (`experiments/last_block_c_out.py`, depth 4, widths 64-512, Adam rules,
     base lr 2^-8, eps 1e-8, Python-source batches, 2 seeds, steps 1 / 2 / 5 / 10): every block's c_out and c_proj output
     change has slope within +0.11 .. -0.09 of the engine's 0, the last block's (h.3.c_out +0.01 / +0.05 / +0.11 / -0.07)
     like the first's (h.0.c_out +0.02 / +0.04 / +0.09 / +0.05); weights change by exactly the rule's lr (slope -1.00),
     gradients are 4e4 .. 2e5 times eps (Adam sign-like, eps irrelevant).
   - Nor in the toy adapter stack at finite width (100 steps, above) or in the limit (all layers' orders agree).
   - It is not reproduced from a CPU-pretrained base either (widths 64-256, 400 steps of Adam on the repo's own docs as
     bytes, 2 seeds; then 10 steps on Python source): slopes are erratic, -0.7 .. +0.7 for every block, with no
     last-block pattern (h.3.c_out +0.33 / -0.03 / +0.74 / 0.00; h.1.c_out -0.49 / -0.74 / +0.06 / -0.45). Too small and too
     noisy to say more.
   - So the anomaly needs the GPU bases (4000 steps, widths up to 1024, cosine to 0) or something specific to them. Not
     tested: a per-coordinate decomposition of the last block's c_out output change on those bases (outlier coordinates /
     massive activations in the last MLP would make an RMS over coordinates slope differently), and the last hidden
     layer's own scale (u) at the end of pretraining.

**Verification run on this branch (Linux CPU).** `tests/test_pretrained_pins.py` (8), `tests/test_tp_lora.py` (6),
`tests/test_tp_limit.py` (16, two tests rewritten for the series-valued logits), `tests/test_frozen.py`,
`test_param_geometry.py`, `test_param_groups.py`, `test_frontend.py`: 126 passed together. Derivation dump byte-identical.
The execution dump differs from the golden on this machine (~1e-6 float noise, also on master) and is byte-identical to
master's output generated here (no dumped graph has a pretrained parameter). `test_conformance.py` 11 passed;
`test_claims*.py` (linear, rule bundles, rulecheck, solver): 191 passed, 44 Lean-dependent tests skipped (no `lake` on PATH:
the shared Lean build was still running; no claim or Lean file was touched). `tests/test_xarch_smoke.py` does not import here
(pre-existing).

**Not established.** Everything above is limit / CPU evidence at widths <= 1024 and depth <= 4, Adam eps -> 0 or eps 1e-12
except where stated; no GPU, no HyperP coordinate check. The SGD onset is only measured in the limit. The ε-dominated
first steps are not represented. `LimitModel` fluctuations cover only fixed-dimension outputs, not growing ones, and only
exact-zero (odd) LLN moments; a nonzero LLN moment's own fluctuation is a relative r^-1/2 correction that is dropped.
The Lean rule model is not updated (formalization checklist, round 6 (T5)).

## 2026-10-03 — Random-matrix statistics of optimizer updates: SOAP's spread (cloud task T7)

CPU, float64 (damping 1e-5; see the dtype check below), small matrices, shipped code paths.

**The statistic.** `Rotated(spread=(s_out, s_in))` says that on each rotated side the gradient's mass sits on
fan^s coordinates: the participation ratio PR = (sum_i e_i)^2 / sum_i e_i^2 of the energy e_i = |q_i^T G|^2 (i over
that side's eigenvectors q_i, summed over the other side) grows like fan^s. The hidden lr is then n^-(s_out + s_in)/2.
The measured transformer value was (0.75, 0.2): PR of the gradient's energy over L's eigenbasis 26 / 52 / 74 at widths
128 / 256 / 512, over R's 4.7 / 6.1 / 6.3 (findings 2026-10-01).

**Model (`tensor_engine/gradient_spectrum.py`, stated as `GAUSSIAN_GRADIENT`).** G_t = P^-1/2 sum_{p <= P} delta_p x_p^T
with the backward signals delta ~ N(0, S_d) and the layer inputs x ~ N(0, S_x), independent over positions and steps;
L = sum_s c_s G_s G_s^T with c_s ~ beta^(t-s); the measured gradient is fresh (independent of L); the eigenbasis is exact
(refresh interval and damping ignored). Derived, nothing fitted:

1. *One step.* For any orthonormal basis, e_i = d_i-weighted chi-squares through the Gram matrix A = X X^T / P of the
   step's inputs: E e_i = d_i tr A, E e_i^2 = d_i^2 ((tr A)^2 + 2 tr A^2), d_i = q_i^T S_d q_i. With Q = E (tr A)^2 =
   t1^2 + 2 t2 / P, R = E tr A^2 = t1^2 / P + (1 + 1/P) t2 (t1 = tr S_x, t2 = tr S_x^2), as ratios of expectations

       PR = (u Q + 2 R) / (Q + 2 R),   u = (sum d)^2 / sum d^2,   k = Q / R.

   k is the effective number of independent samples a step contributes (1 for one position, up to P for inputs of
   high participation). The same k counts the samples in L: G G^T = sum_{pq} delta_p delta_q^T A_pq is a sum of k
   independent N(0, S_d) outer products. So L has about (1 + beta) / (1 - beta) x k effective samples.
2. *Which basis (exact).* The d_i of any orthonormal basis are a doubly stochastic image of S_d's eigenvalues, so they are
   majorised by them and sum d_i^2 is largest in the population eigenbasis. **A sample eigenbasis never has a smaller
   PR than the population one.** (This is also why per-realisation PR is larger than the population value.)
3. *The sample eigenbasis.* The overlaps d_i of the eigenvectors of L = sum_j c_j w_j w_j^T (w_j ~ N(0, S_d)) come from the
   deterministic equivalent of the resolvent (Silverstein; Ledoit-Peche oracle eigenvalues): kappa(z) = sum_j c_j /
   (1 + c_j delta(z)), delta(z) = sum_i lam_i / (kappa lam_i - z), d(x) = Im delta / Im tr (kappa S_d - z)^-1. With fewer
   samples than dimensions L has a null space whose eigenvectors are generic (each carries the null space's energy / their
   number). Numerically solved (`sample_overlaps`); checked against sampled eigenvectors to 3% (`tests/test_soap_spread.py`).
4. *Exponent.* For covariance eigenvalues lam_i = i^-a (a width-independent): sum d = tr S_d ~ n^(1-a); the population
   basis has sum lam^2 = O(1) for a > 1/2, so PR ~ n^(2 (1-a)); a < 1/2: PR ~ n; a >= 1: PR = O(1).
   **spread = clip(2 (1 - a), 0, 1)** (`gradient_spectrum.spread_exponent`). The sample basis changes constants, not this
   exponent, while it identifies the leading directions (n_eff lam_1 / tr S >~ 1, i.e. n_eff >~ n^(1-a)). If it does not
   (few effective samples and a < 1, e.g. a rank-one step with a short memory), the sample basis mixes everything:
   d_i -> tr S / n and PR -> n, spread 1. So the *apparent* spread over a range of widths is a crossover between 2 (1-a)
   and 1 when n^(1-a) approaches the effective sample count.

`Rotated(decay=a)` (one value or (out, in)) derives its spread by item 4 and reports `GAUSSIAN_GRADIENT` among its stated
assumptions; `Rotated(spread=...)` is unchanged (giving both raises). Nothing in a default derivation changes.

**Validation** (`experiments/soap_spread_theory.py`; the shipped `Rotated().execute`, so statistics, the 10-step eigenbasis
refresh and the damping are as executed; float64; 4 seeds, mean +- sd over seeds; PR as ratios of expectations on 60 fresh
gradients per seed; "pop" is the population-basis value). Spectra are power laws, the structural inputs:

| setting | n | left sim | left theory (pop) | right sim | right theory (pop) |
|---|---|---|---|---|---|
| a = (0.6, 1.2), P = 8, beta = 0.99 | 32 | 14.1 +- 0.8 | 14.4 (14.0) | 5.6 +- 0.3 | 5.5 (5.4) |
| | 64 | 26.8 +- 0.8 | 26.3 (25.1) | 6.8 +- 0.2 | 6.8 (6.7) |
| | 128 | 47.6 +- 2.5 | 48.0 (44.6) | 7.6 +- 0.3 | 8.2 (7.9) |
| | 256 | 83.1 +- 2.2 | 86.5 (78.2) | 9.5 +- 0.6 | 9.4 (9.1) |
| heavy tails a = (0.3, 0.3), P = 4 | 32 | 19.1 +- 0.3 | 19.6 (19.0) | 19.4 +- 0.5 | 19.6 (19.0) |
| | 256 | 161.0 +- 0.9 | 160.6 (147.9) | 159.5 +- 0.6 | 160.6 (147.9) |
| fast decay a = (1.2, 1.5), P = 2 | 32 | 3.8 +- 0.5 | 3.6 (3.5) | 2.5 +- 0.2 | 2.5 (2.4) |
| | 256 | 6.1 +- 0.7 | 5.8 (5.4) | 3.5 +- 0.5 | 3.1 (2.9) |
| short memory a = (0.8, 1.3), P = 8, beta = 0.9 | 64 | 19.7 +- 0.7 | 19.0 (15.3) | 5.5 +- 0.3 | 5.7 (5.3) |
| | 512 | 97.4 +- 6.9 | 91.5 (50.7) | 7.7 +- 0.7 | 8.6 (7.2) |
| **starved**: one position, beta = 0.9, a = (0.8, 1.3) | 64 | 14.0 +- 1.7 | 14.0 (8.4) | 3.8 +- 0.7 | 3.7 (2.9) |
| | 1024 | 137 +- 32 | 156 (36.4) | 6.3 +- 2.1 | 7.4 (3.8) |

- Theory is within the seed spread nearly everywhere, and within 10% at worst (seed-to-seed spread of the eigenbasis is
  itself 5-25% at small PR).
- The sample basis matters: with few effective samples the population-basis value is off by 2-4x (starved: 36 vs 137
  measured at n = 1024), and the *local exponent* over n = 64..1024 is 0.82 simulated / 0.87 theory / 0.53 population
  basis, against the asymptote 2 (1 - a) = 0.4 for a = 0.8: it is moving to 1, as item 4 says.
- **Local exponent over n = 64..512** (left side, a_in = 1.3, P = 8, beta = 0.99, 3 seeds; `--table exponent`; slope of log PR over log n):

  | a_out | asymptote clip(2 (1 - a), 0, 1) | simulated | finite-width theory | population basis |
  |---|---|---|---|---|
  | 0.3 | 1.00 | 1.05 | 1.03 | 1.00 |
  | 0.625 | 0.75 | 0.87 | 0.85 | 0.78 |
  | 0.8 | 0.40 | 0.65 | 0.62 | 0.58 |
  | 0.9 | 0.20 | 0.53 | 0.50 | 0.46 |
  | 1.3 | 0.00 | 0.20 | 0.17 | 0.14 |

  The finite-width theory tracks the simulated slopes to 0.03; **the asymptotic exponent does not describe a 4x range of widths for
  a >~ 0.7** (a = 1: PR ~ (ln n + 0.58)^2, local slope 0.33, asymptote 0: `tests/test_soap_spread.py`). A spread read off a participation ratio over
  one octave range is a local slope, not the exponent over scaling axes that `Rotated(spread=...)` takes.
- The mean of per-realisation PR (what `soap_spectrum.py` measured) is 10-25% above these ratios of expectations at PR
  ~ 10-100 (Jensen), up to 2x at PR ~ 3. A constant, not an exponent; the theory does not predict it.
- **dtype / damping.** PR is identical to three digits for float32 and float64 and for damping 1e-8 and 1e-5 in this
  full-rank testbed (n = 96, 4 seeds): the eigenvectors' roundoff sits in directions whose energy is negligible. So the
  old run's eps = 1e-8 in float32 is not an explanation of the *PR statistic* in the dense regime. It leaves open whether
  it affected the drift measurement itself (rank-deficient early steps); that needs the GPU transformer, which this
  task could not run (no data, `.cuda()` in `experiments/update_gain.py`).

**What is derived and what is not (brutally).**
- Derived, under the Gaussian-outer-product model: the PR of the rotated energy as a function of the two covariance spectra,
  positions per step and the EMA; its population-basis lower bound (exact, any distribution); the exponent
  clip(2 (1 - a), 0, 1) and the identification condition. All validated on the shipped SOAP step on synthetic gradients.
- **Not derived: the decay exponents a_out, a_in of a real network's gradient covariances.** They are the structural
  inputs one level below `spread` (probe-measured: the spectra of E[delta delta^T] and E[x x^T] of a layer, a few
  backward passes). So SOAP's measured (0.75, 0.2) is **not predicted**. It can be *inverted* (`--table implied`, P = 2048 positions per
  step, beta = 0.99, widths 128-512, the Gaussian model): the finite-width theory gives a_out = 0.69 and a_in = 1.20, i.e. **asymptotic spreads
  (0.63, 0)**, not (0.75, 0.2). Inverting with the asymptotic formula instead would give (0.625, 0.9). The input side's measured 0.2 is what a
  decay a > 1 looks like over one octave range (PR ~ constant + a tail: local slope 0.16 at a = 1.3), and the hidden lr's asymptotic exponent would be
  -(0.63 + 0)/2 = -0.31 instead of the measured-local -0.475. This inversion assumes the model fits the network (Gaussian, stationary,
  identified eigenbasis), which is untested; it is a hypothesis for the GPU run, not a finding about the transformer.
- Not tested: real gradients. They are non-Gaussian, have a persistent low-rank signal across steps (the model assumes
  independent steps), spectra that drift, outlier directions in the inputs, positions that share a dominant input direction,
  and spectra that are only roughly power laws. The transformer's PR values were not re-measured (no GPU / data here), so
  whether the model's PR matches *that* network given its measured spectra is open. This is the next test: measure S_d,
  S_x spectra on the transformer, predict the 26 / 52 / 74 and 4.7 / 6.1 / 6.3, compare.
- The Frobenius argument "Adam makes every spread entry O(1)" in `Rotated`'s docstring is unchanged and untested here:
  Adam normalises every rotated coordinate, so how the participation ratio (not the rank) sets the *damping-relative*
  size is the modelling step `ROTATED_DAMPING` rests on. This task validates the PR, not that step.

## 2026-10-03 — Frontier architectures (DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3): general primitives, derived rules vs published, coordinate checks

Branch `frontier-arch`. Research notes with citations: `docs/research/frontier_deepseek_v4.md`,
`frontier_deepseek_v41_flash.md`, `frontier_kimi_k3.md`. Before this, CSA/HCA and the lightning indexer were checked
against the papers. They are trained during pretraining, not added in post-training:
- V4 §4.2.2: dense warm-up for 1T tokens, then sparse attention for the rest of the 32-33T;
- V4.1 §4: "Sparse attention is trained from scratch ... without any dense attention warmup".

**What was added (each mechanism a general primitive or transform; no architecture, role or optimizer named outside
its own module; 6 new claim areas, every claim proved in Lean, no sorry):**

| area | primitives / transforms | covers |
|---|---|---|
| Routing | `grouped` (stacked independent matrices: `Param.group_dims`, per-member Muon / sphere), `route` (top-k routing, normalised weights, scale, non-gradient selection bias), router activations `softplus`, `sqrt_softplus` | MoE (DeepSeekMoE, LatentMoE), grouped output projections, per-head Muon |
| StreamMix | `mix` (data-dependent weighted sum over a dim, also over score pairs), `sinkhorn`, `hyper_residual` (multi-stream residual update); `expand` executed; frontend copies | mHC / hyper-connections, the indexer's head sum, stream collapse |
| Recurrence | `delta_rule` (gated delta-rule scan; erase off = gated linear attention), `shortconv`, activation `bounded_decay` | KDA, DeltaNet, Gated DeltaNet, GLA, RetNet, Mamba-2-style gates |
| Compression | `pool` (block softmax pooling, overlap, positional bias), `keymask` (window / block causality / top-k by a selector, plus an `objective` for the selector), `sink_softmax`, `stop_gradient`; keys inherited by softmax / attend (`Primitive.visible_keys`); concatenation along keys | CSA, HCA, CSA2, DSA's indexer, sliding windows, attention sinks |
| DepthMix | `depth_stack`, `depth_push`, `depth_read` (`Primitive.keeps_history`); gradients of a tensor read by every block summed over blocks (`solve._repeated_reads`) | Block Attention Residuals; cross-layer KV reuse (V4.1's decoder), DiT conditioning |
| UpdateNorms | `UnitRMS(inner, gamma)` (update-RMS matching), `Balanced` (Sinkhorn-balanced update), `ScoreClip` (QK-Clip; scores and their scaling parameters found from graph structure via `Primitive.bilinear_score` / `homogeneous`); presets `MOONLIGHT`, `DEEPSEEK_V41` as data | Moonlight / Kimi / DeepSeek Muon, V4.1's embedding / head update, MuonClip |

General extension points added:
- `Primitive.traced` / `trace`: the frontend autowraps torch-level functions, so plain `nn.Module`s that call them
  trace.
- `Primitive.conformance_case`: `tests/test_conformance.py` measures every new primitive automatically.
- Attainment entries supplied by each area.
- `Primitive.copy_axes`, `deferred_inputs`, `visible_keys`, `keeps_history`, `bilinear_score`, `homogeneous`.

Replicas (`experiments/models/deepseek.py`, `kimi.py`; registry `frontier.py`):
- The kept and omitted features are listed in each module docstring. Omitted: RoPE, the SwiGLU clamp, hash routing,
  MTP, Engram and single-pass mHC.
- All four replicas (K3 with AttnRes, and with a plain residual for comparison) trace along width, depth and experts.
  They derive with no issues under Adam, Muon, HyperP and the published optimizer assignments
  (`tests/test_frontier_replicas.py`; tables from `python -m experiments.frontier_rules`).

**Engine fix found while deriving the replicas:** under Muon the stream gradients and every ε grew ∝ N (number of
experts).
- Cause: a linear map's grown-part backward over a routed output kept the whole-matrix spectral bound for Muon's flat
  structure.
- A k-of-N sparse gradient overlaps the spread singular directions only by (k/N)^1/2, so that bound overcounts by
  (N/k)^1/2. It now sums the active blocks, as for the other structures (`primitives/linear.py`).
- Adam and Muon now agree along experts. Regression test: `test_muon_gradients_do_not_grow_with_the_experts`.

**Derived rules vs the published ones** (references; mismatches explained, nothing tuned). n = width, L = depth,
N = experts:
- **Update-RMS-matched Muon does not transfer across width on its own** (calculus finding).
  - γ·sqrt(max(n,m))·NS(M), as in Moonlight / Kimi K2-K3 (γ = 0.2) and DeepSeek-V4 / V4.1 (γ = 0.18), is Muon's lr
    rescaled per shape. The engine's maximal-update lr is therefore Muon's × max(fan)^-1/2: hidden matrices
    n^-1/2, readouts n^-1, inputs 1.
  - The published recipes use one width-independent lr shared with AdamW.
  - DeepSeek's two sizes give a check: their lr ratio Pro/Flash (2.0e-4 / 2.7e-4 = 0.741) matches
    sqrt(4096/7168) = 0.756. This is confounded with depth (61 vs 43 layers) and batch, so it is suggestive only.
- **mHC carries no depth factor in DeepSeek; the engine derives one.**
  - With the code's plain adds, the engine moves L^-1 into the branch out-projections (init and lr), as CompleteP's
    α = 1.
  - L^-1/2 goes into the Sinkhorn mixing's gate α_res and its static bias (init and lr). Reason: the mixing's change
    acts only on the streams' deviation from their mean, which is summed over depth (exact claim
    `hyper_stream_deviation`).
  - The coefficient projection `hc_fn` (n·d → 24) is readout-like: init and lr ∝ 1/n.
  - DeepSeek uses a constant α = 0.01 and one lr. The engine predicts mixing updates growing like L^1/2 there. This is
    not measured beyond 8 blocks.
- **MoE.**
  - Each expert's data exposure k/N enters through the route's sparse values gradient, with no rule of its own. Expert
    Adam ε ∝ (k/N)^1/2 along experts; the shared expert's ε does not depend on N.
  - Expert lr and init do not depend on N; the router is readout-like (n^-1).
  - Normalised top-k routing shrinks the routed output as k^-1/2 at init (claim `route_forward`).
    - HyperP's √k SqrtGate fixes this.
    - DeepSeek's route_scale (1.5 Flash, 2.5 Pro) is a constant of comparable size at k = 6 (√6 = 2.45).
    - K3's RMSNorm on the routed sum removes it.
- **Compressed attention.**
  - The KV, compressor and indexer projections map the width into a fixed head size (512 / 128 in the real models).
    They are readout-like: init n^-1, lr n^-1 (Adam) or n^-1/2 (Muon).
  - The indexer's head-sum scale with a free multiplier comes out as 1/H (aligned in training); DeepSeek uses
    (H·hd)^-1/2.
  - The sink and the positional bias are vectors.
- **KDA** gets softmax attention's rules for its projections. The engine derives the keys' normalisation:
  β‖k‖² = O(1) is needed for the erasure to contract, and a free key multiplier comes out as dk^-1/2, the
  L2-normalisation scale.
- **Block AttnRes.**
  - No depth factor in any lr or init under either depth-alignment assumption, because reads are convex combinations
    (claim `depthmix_convex_bound`). This agrees with K3, which has no depth multiplier.
  - The only depth dependence is ε ∝ L^-1 at block parameters and pseudo-queries.
  - The plain-residual K3 variant gets the usual L^-1 out-projections.
- **Cross-layer reuse (V4.1 decoder KV, DiT conditioning).** A tensor read by every block now gets its gradient summed
  over the blocks: L^-1/2 at init, L^0 at α = 1 under coherence.
  - Measured along depth: -0.36 to -0.46, against the old engine value of -1.0 and the new -0.5.
  - Measured values sit 0.1-0.15 above the engine: a finite-L approach. The engine value is the conservative bound.
- **QK-Clip.** Under engine-derived rules it binds by at most a constant (no exponent changes). Under SP with Muon at
  a fixed lr, scores grow as n^1/2 and the clip becomes the score multiplier n^-1/2, i.e. muP's 1/head_dim
  (`test_clip_under_engine_rules_binds_by_a_constant_and_is_the_score_multiplier_otherwise`).
- **DeepSeek-V4.1's Sinkhorn-balanced update.** Entries O(1), no ε, a sign outer product on a rank-one gradient
  (claim). With positions ~ width it is diluted like Adam's sign on hidden matrices, but not on a matrix with a fixed
  fan: there the readout keeps n^-1 where Adam drops to n^-1/2. The `DEEPSEEK_V41` assignment conforms within 0.3 on
  the reference transformer along width.

**Primitive conformance** (`tests/test_conformance.py::test_primitive_case`; every case passes, with its explained
deviations listed in the primitive):
- Recurrence: within 0.25 except the readout after a delta-rule read along the head dim, -0.6 vs 0. Cause: a change
  confined to the span of the memory's values overlaps the readout's rows by (memory/dv)^1/2. Absent in the K3 regime
  (heads grow, head dim fixed).
- StreamMix: max |error| ≤ 0.21 for mix and sinkhorn. hyper_residual forward and stream deltas conform. The read and
  mixing weights' gradients measure below the engine's upper bound (near-copy streams feed scale-invariant norms;
  Sinkhorn's backward removes the column-constant part).
- Routing, Compression: pass with listed deviations: discrete re-selection over a step, P_eff-diluted readout updates,
  per-position parameter gradients.
- DepthMix:
  - Width: mean |error| 0.035 (Adam) / 0.06 (Muon).
  - Depth **does not conform at init** in the K3 configuration. Per-step changes measure L^+0.5 to +1.1 against 0
    after one step, and gradients follow a layer profile ~l^-1/2. 55 of 152 checks are whitelisted as an unverified
    init transient / profile.
  - With a 1/L multiplier the read is dominated by the embedding entry; heterogeneous source scales are not modelled.

**Coordinate checks of the replicas** (`experiments/frontier_check.py`; the shipped path: `Traced.init_`,
`Traced.param_groups`, `EngineOptimizer` / AdamW).
- Setup: real nn.Modules, 5 steps on byte-level TinyStories, batch 8 × 64 positions, 3 seeds. Every module's output
  RMS at init and per-step change, with the log-log slope compared with the engine's exponent of that tensor.
  Sweeps: width 64/128/256, depth 2/4/8 blocks, experts 4/8/16 (k = 2). Summary in `results/frontier_coord_summary.txt`
  (gitignored).
- **Init: every forward slope conforms** within 0.3, on all 4 replicas, 3 axes and 3 arms (Adam, Muon, HyperP;
  160-282 modules each).
- **Experts axis: 0 deviations** in all 12 runs (forward and change).
- **Width:** 12-24 of 160-282 changes are off by > 0.3, all of the same kind.
  - Every one is a fixed-fan-out (readout-like) projection or its direct consumer: routers, indexer projections,
    compressor gates, KDA's decay down/up-projection, the MLA KV latent down-projection, mHC's `hc_fn`, the head.
  - Their first-steps change measures n^-0.35 to n^-0.6 against the engine's Θ(1).
  - This is the known small-width signature of μP readouts: the existing transformer's `("delta", "unembed")`
    expected deviation. Two contributing explanations:
    - 512 positions per step exceed the widths, so Adam's sign update is P_eff-diluted. With positions ∝ width the
      engine prescribes lr n^-1/2 for these, where the fixed-P rules give n^-1.
    - After 5 steps the updates are not yet aligned with the probe inputs.
  - Hidden matrices, experts and token mixers conform.
- **Depth:** deviations are confined to the first block.
  - DeepSeek-V4 (mHC): 8-13 of 160, first-block sublayer norms and their consumers at L^-0.3..-0.8.
  - V4.1: 1-2 of 164.
  - K3 with a plain residual: 25-41 of 282, all in the first block, up to L^-0.87.
  - K3 with AttnRes: 1-5 of 282, mostly last-block shared experts at +0.32..+0.36 against 0 (one first-block norm at
    +0.30, HyperP).
  - Cause: the engine gives every stream op the stream's accumulated change (a typical-to-late-layer reading), while
    a first block sees only its own and the embedding's change. The convention is known (CompleteP: a block's own
    change ~L^-1).
  - AttnRes is the exception that conforms at the first block too: every read is a uniform mean that includes the
    block's own partial sum.

**Not established / open:**
- LR transfer along depth and experts (only width was swept, below).
- The mHC mixing's predicted L^1/2 growth under DeepSeek's constant α.
- The DepthMix init-depth discrepancy.
- Heterogeneous source scales in a depth read.
- Single-pass mHC (not expressible; A is a bounded gate either way).
- Hash routing and Engram (not modelled).
- P_eff per expert (k/N of the positions: kept at the graph's positions, since it must stay ≥ 1).
- TP limits for all new primitives.
- No Lean rule model for the new kinds: the rulecheck differential covers the old kinds only.

**LR transfer along width** (DeepSeek-V4 replica: mHC, compressed attention, MoE).
- Setup: `experiments/frontier_transfer.py`; `results/frontier_transfer.jsonl` (gitignored).
  - Width 64 / 128 / 256 at depth 2, 4 experts; 300 steps, batch 16 × 64 positions, TinyStories bytes.
  - Constant lr after a 5% warmup, then cosine; log2 lr grid -9..-5; 3 seeds.
  - The best lr is chosen on validation and its test loss reported.
- Both arms use the published optimizer assignment `MOONLIGHT`: RMS-matched Muon with γ = 0.2 where both fans grow,
  AdamW elsewhere.
  - `engine`: the engine's inits and per-parameter lr / ε exponents.
  - `published`: one lr for every parameter at every width, with PyTorch's default init.

| width | engine: val at log2 lr -9 / -8 / -7 / -6 / -5 | best, test | published: val at -9 / -8 / -7 / -6 / -5 | best, test |
|---|---|---|---|---|
| 64 | 2.015 / 1.876 / 1.785 / **1.746** / 1.759 | -6, 1.729 | 2.007 / 1.869 / 1.784 / **1.756** / 1.769 | -6, 1.736 ± 0.009 |
| 128 | 1.903 / 1.751 / 1.660 / **1.629** / 1.671 | -6, 1.611 ± 0.020 | 1.777 / 1.677 / **1.625** / 1.644 / 1.687 | -7, 1.607 ± 0.010 |
| 256 | 1.801 / 1.645 / 1.551 / **1.533** / 1.571 | -6, 1.513 ± 0.017 | 1.599 / **1.540** / 1.544 / 1.582 / 1.632 | -8, 1.523 ± 0.007 |

- **The engine's optimum stays at 2^-6** at every width, interior to the grid.
- **The published practice's optimum moves by 2^-2 over 4× width** (-6 → -7 → -8), close to lr ∝ n^-1.
- At each width's own best lr, the two arms are within seed spread (1.513 ± 0.017 vs 1.523 ± 0.007 at 256).
- Transferring the width-64 lr to width 256 costs the published arm 0.049 nats (val 1.582 vs 1.533) and the engine
  arm none.
- So the engine's exponents for RMS-matched Muon (hidden lr n^-1/2, readout-like projections n^-1, μP inits) make
  this replica's lr transfer across width; one global lr does not.
- Caveats:
  - one replica, one depth, short runs (300 steps);
  - the engine arm's width-64 cell was run twice with the same seeds (an orphaned queue), so its spread is not
    independent there;
  - depth and experts transfer were not swept.

## 2026-10-03 — Is the derived parameterization unique? The priority order decides two things: hidden-tensor scale and α

From PR #1 (cloud agent). Code: `tensor_engine/uniqueness.py`,
`claims/solver_certificates.py` (`certify_uniqueness`, `verify_uniqueness`), Lean `Solver.uniqueOk` /
`uniqueness_certificate_identity_holds` (Proofs/Solver/Check.lean, Proofs/Solver.lean), per derivation
`Solver.<Name>.unique` (Proofs/Solver/<Name>.lean, generated). Tests: `tests/test_uniqueness.py`.

### Question

`solve._solve_axis` maximises the objectives (S, sigma, mu, alpha) lexicographically in graph order ("upstream
first") under the stability rows, so its answer is unique by construction. Do the constraints determine it, or does
the order? Per `_solve_axis` call of the final `_solve`:

- (a) **Order independence**: every objective's maximum over the pinned feasible set, the other objectives free,
  equals its engine value. Certified by a dual step with only the pins fixed. If every objective passes, Lean proves
  that every priority order has x* as its lexicographic maximum, with the same values. Where an objective fails, it
  gets a **witness**: the lexicographic optimum of the order that puts it first, an exact feasible point that beats
  x* on it. Lean proves that any order maximising it first ends above x*. If it is unbounded alone, it also gets a
  certified **ray** (recession direction).
- (b) **Face uniqueness**: each reported sigma / mu / alpha has min = max over the lexicographic optimal face (the pins
  and every objective fixed at x*). Two dual bounds per quantity.

All ten certified derivations are kernel-checked, and every theorem uses only propext, Classical.choice and Quot.sound.
The Python side verifies every alternative exactly as the lexicographic optimum of its order. In every case the
engine's own `_solve_axis` solved the reordered problem, so the defensive fallback never fired.

### Results

(b) holds everywhere, but it is **vacuous by construction**: every quantity `derive` reports (sigma, mu, alpha) is
itself an objective or a pin, so fixing the objectives fixes it (the certificates have empty duals). The derived
quantities (forward, delta, grad) are functions of these through `evaluate`. So uniqueness is entirely a question
of (a), and (a) **fails in every certified derivation**. Order independence holds only in the multi-axis ray solves
that pin sigma and S: the 26 ray solves of MlpPositionsAdam, and NgptAdam's depth+width. A one-linear-layer graph is
fully determined (a test), as a positive control.

| Derivation | Axis | Objectives | Determined | Competing | Unbounded alone |
|---|---|---|---|---|---|
| MlpSgd / MlpAdam / MlpMuon | width | 9 | 5 | 4 | 4 |
| MlpPositionsAdam | positions, width (each) | 6 | 2 | 4 | 4 |
| MlpPositionsAdam | 26 ray solves | 3 | 3 | 0 | 0 |
| DeepTransformerAdam | depth / width / depth+width | 15 / 29 / 15 | 13 / 12 / 13 | 2 / 17 / 2 | 0 / 17 / 0 |
| TransformerAdam | width | 40 | 12 | 28 | 28 |
| AttentionScaledAdam | seq / width / seq+width | 17 / 17 / 8 | 6 / 6 / 7 | 11 / 11 / 1 | 11 / 11 / 0 |
| DeepTiedAdam | depth / width / depth+width | 14 / 28 / 14 | 12 / 12 / 12 | 2 / 16 / 2 | 0 / 16 / 0 |
| NgptAdam | depth / width / depth+width | 14 / 25 / 12 | 12 / 17 / 12 | 2 / 8 / 0 | 0 / 7 / 0 |
| DeepGqaAdam | depth / width / depth+width | 15 / 29 / 15 | 14 / 12 / 12 | 1 / 17 / 3 | 0 / 17 / 0 |

The undetermined directions fall into two classes.

#### 1. Rescaling gauge between consecutive layers (width; also depth without `init_independent_of`)

Raising a layer's sigma (or mu) by s lowers the sigma and mu of the layer that feeds it by s (and its biases' mu),
with no bound. For example, `MlpAdam`'s `sigma[W_h1]` competes with `sigma[W_in]`, `mu[W_in]` and `mu[b_in]`, each at
-1 per +1, and `mu[W_h1]` comoves +1. In transformers the norm gain trades with every projection it feeds:
`ln_attn` against W_q, W_k and W_v together, `ln_mlp` against W_up, and `ln_f` against unembed. Each projection
also trades with its consumer: W_v against W_o, and W_up against W_down. Each free multiplier trades with the weight
before it: `alpha[scores]` against `k_norm`, `alpha[res_*]` against W_o / W_down on width, `alpha[attn_scale]` against
W_v on seq, and the tied head's multiplier against `ln_f`.

**Effects** (`Tradeoff.effects`, by re-evaluating the alternative): only the tensors strictly between the competing
layers move (e.g. `forward[h0]`, `delta[h0]` by -1), along with their gradients. Everything at and after the raised
layer is invariant, including the loss input. So the stability rows constrain only products along a path. The scale
of each intermediate tensor is a gauge, and the upstream-first order fixes it at its largest allowed value, Θ(1).

**Why it matters:** the LP cannot see whether a nonlinearity is homogeneous. The trade-off is identical for
`mlp(act="tanh")` under SGD. For relu (and linear maps, norm gains) the direction is an exact symmetry of
training, given matching lr and ε. For tanh / GELU / softmax inputs, the alternative's n^-1 pre-activations
linearise the nonlinearity. So "upstream first" stands in for an **unstated desideratum: hidden tensors are Θ(1),
not just O(1)** (nondegeneracy of the nonlinearities). The answer is right, but it rests on the order, not on a stated
constraint. CLAUDE.md "theory-only" asks for that desideratum to be explicit.

With `init_independent_of=("depth",)` (CompleteP's convention) the sigma are pinned on depth and this gauge
disappears from the depth axis. Without it, the depth axis has the same gauge as width
(`derive_for(deep_transformer(), ADAM)`: every projection / norm-gain pair competes on depth).

#### 2. Residual multiplier against block learning rates (depth): α = 1 vs α = ½ is an order choice

On depth, in every pre-norm depth model (DeepTransformer, Tied, GQA for the MLP branch): `alpha[res_attn]` is L^-1
in the engine's order, but L^-1/2 alone. Reaching L^-1/2 lowers every mu of that block's branch by L^-1/2:
`ln_attn`, W_q, W_k, W_v, q_norm, k_norm and W_o (and `ln_mlp`, W_up and W_down for `alpha[res_mlp]`). nGPT's learned
step `sigma[step_*]` shows the same trade-off with the branch's mu. The engine orders the block's mu before the
multiplier (graph order), so it gets α = 1 (CompleteP). Putting the multiplier first gives α = ½ with block updates
L^-1/2 smaller (Depth-μP's Adam rule). Both are stable and Pareto-optimal for the stated desiderata.

**Effects:** at the exponent level the alternative changes only those parameters' gradient scales, by +1/2 (hence
Adam's ε). No reported forward or delta exponent changes: the stream's scale is Θ(1) either way, and the branch
tensor before the multiplier is the same. This is **not** a pure gauge, though. The multiplier lives inside the
residual op, so no reported tensor carries a block's own contribution to the stream. That contribution differs: at α = 1
a block's init output and its update both enter at L^-1. At α = ½ the init output enters at L^-1/2 and the
update at L^-1, so the update is L^-1/2 relative to the block's own init output. That is the laziness CompleteP
argues against. So the order "mu before alpha" stands in for a **second unstated desideratum: blocks are not lazy**
(each block's update is Θ(1) relative to its own contribution). The engine's `lazy()` does not check it, because it
skips stream ops. This lines up with the open question in CLAUDE.md (CompleteP: only α = 1 transfers; Complete(d)P:
α = ½ works too). At the exponent level the theory does not decide it; the desideratum does. Which desideratum
matters empirically is what the transfer experiments measure.

**Convergent evidence (main session, 2026-10-03).** Formalization round 5 reached the same split independently, from
the trained-network side (finding 14, `Assumptions.prop_depth_alignment`). α = 1 is sound for any training history.
α = ½ is stable only if different blocks' propagated changes add incoherently. Taken together: α = ½ needs two extra
things, a desideratum that tolerates lazy blocks and an orthogonality assumption on the trained stack. α = 1 needs
neither.

#### Smaller observations

- **nGPT width:** `sigma[unembed]` has the one bounded width trade-off seen: n^-1 in the engine's order, n^-1/2 alone,
  competing with `mu[embed]` and with both sigma and mu of `step_attn` and `step_mlp` (each -1/2). Unexplained beyond the LP;
  worth a look given the open question "HyperP unembedding multiplier may let logits grow as √width".
- **GQA (K/V heads fixed, repetition ∝ width):** the attention multiplier `alpha[res_attn]` is *determined* on depth
  (only the MLP branch competes), but on depth+width `mu[W_o]` and both residual multipliers compete again (with
  `mu[embed]`, `mu[ln_attn]`, `mu[W_v]`; -1/2 each). Why grouped K/V removes the attention branch's depth trade-off on
  the depth axis alone is not understood yet. K/V get the readout-like rule (sigma = mu = n^-1) that
  `tests/references.py` KNOWN_DISAGREEMENTS predicts.
- **Coupled solves (seq+width):** `AttentionScaledAdam` has `mu[W_o]` at n^-1 with order, n^-1/2 alone, competing with
  the earlier block mu's (-1/2 each): the same multiplier-vs-lr shape as depth, on the coupled ray.

### What is certified and what is not

- **Certified (Lean kernel, no extra axioms):** the classification of every objective (independent, or a competing
  witness); the independent maxima; for each witness, that any order maximising it first ends above x*; the rays; the
  face bounds; and, when no objective competes, the order-free corollary.
- **Python only (exact):** that each alternative is the lexicographic optimum of its order (`sc.verify`); `ranges`
  (their lower ends are only attained by some order, not a global minimum over orders); and `effects` (via
  `evaluate`, not an LP).
- **Negative controls in each generated file:** x* as a witness for its own objective is rejected, and the engine's
  lexicographic dual offered as an order-independence certificate for a competing objective is rejected.
- **Cost:** the generated files are 9-137 KB. Lean build is 4-93 s per module, except TransformerAdam at 244 s (40
  objectives, 28 witnesses).

### Proposed follow-ups (todo)

1. State the two implicit desiderata as constraints, or as derived structure, rather than an order: (i) nondegeneracy
   (each hidden tensor Θ(1), at least where a non-homogeneous op reads it), which needs a lower bound on a max of terms,
   a disjunction the LP cannot express directly; (ii) block non-laziness (a branch's own update relative to its own
   init output). Then re-run the uniqueness certificates. The goal is order independence on every axis, with the
   remaining freedom reported as a gauge.
2. Decide α by the desideratum and test it: run the CompleteP vs Depth-μP transfer comparison through
   `uniqueness.report` (both are this trade-off's two ends).
3. Explain the GQA depth asymmetry and nGPT's `sigma[unembed]` trade-off.
4. Make `derive` warn on undetermined objectives (`uniqueness.undetermined`) instead of letting the order decide
   silently, or record the order's choice in `Derivation.stated`.

## 2026-10-03 — Cross-architecture queue 2: LoRA under a frozen base; ViT d12; depth transfer

Setup: `results/xarch_queue2.sh`, run from the GPU worktree pinned at b26a56d. 3 seeds, lr selected on
validation, test loss reported. Full tables: `results/xarch_summary.txt`.

**LoRA under the frozen / pretrained base: rules unchanged, results unchanged.**
- With the base declared pretrained (`trace(pretrained=...)`, the LoRA task's default since b26a56d), every
  adapter rule under mup and hyperp is the same as with a freshly frozen base. Rules: A init n^-1, lr n^-1
  (hyperp: lr 1). B zero init, lr 1, or L^-1 where it writes the residual stream.
- Training is deterministic, so the reruns reproduce the earlier numbers to 4 digits. The frozen base is
  therefore **not** why hyperp trails sp on LoRA.

- **Tuned geometry:** sp 1.392 ≈ mup 1.414 < hyperp 1.490 at w1024. Here the sphere geometry hurts, unlike
  on ViT and ResNet.
- **η_B / η_A = n** matches LoRA+ (Hayou et al. 2024). **A's init differs:** the engine gives A std n^-1,
  because A has a fixed fan-out (rank 8), the readout geometry. Reference LoRA uses Kaiming, std ~ n^-1/2.
  [Correction: the ratio matches LoRA+ only at the exponent level, for its analysed initializations and the μP gauge; its constant ratio is not n (`docs/papers/lora_plus.md:119-124`).]
  So the engine's A x is Θ(n^-1/2) at init, and the adapter path starts weaker as width grows.
- **Coordinate check** (`results/xarch_coord_lora_frozen.txt`, 10 steps): under mup and hyperp the adapters'
  output changes *shrink* with width (slopes -0.1 to -0.5; median |slope| 0.24 / 0.30). Under sp they grow
  (+0.54).
  - Hypothesis, untested: within 10 steps the init term A x ~ n^-1/2 still outweighs ΔA x, so this is a
    transient of the readout-style init. The rules would then be maximal only asymptotically.
  - Test: the coordinate check at 100+ steps, and engine rules with A at Kaiming init.
- **The μP width-transfer "break" at 1024 is the stability edge, not a moved optimum.** At widths 128-512
  the best lr 2^-4 sits next to a diverging 2^-3. At 1024, 2^-4 diverges (val 2.58), while 2^-4.5 is near the
  best (1.414). The regret of +1.18 comes from picking a diverging lr. The fitted optimum drifts only -0.26
  octaves per doubling (hyperp +0.09). The divergence edge does move down about ½ octave at 1024; that is
  unexplained.

**ViT w128 d12 (tuned baselines finished):** the best tuned arm is hyperp, 0.7174 ± 0.0023.

**LR transfer along depth** (blocks 2-16; drift in octaves per doubling of depth, regret against the lr chosen
at depth 2):

| | sp | mup | hyperp |
|---|---|---|---|
| ViT w128 | -0.52 (regret +0.13 at 16) | -0.28 (+0.16 at 16) | -0.19 (≤ +0.04) |
| ResNet | -0.57 (+0.03 at 16) | -0.98 (fits at the grid edge; best at depth 2 is the unrun 2^-4) | -0.25 (≤ +0.03) |

**LR transfer along width on ResNet:** sp -1.35, hyperp -0.18 (regret ≤ +0.017). The mup fits sit at the
grid edge (regret ≈ +0.03).

**Pattern:** HyperP's optimum drifts by a small negative amount on every vision task, along both width and
depth (-0.18 to -0.28 octaves per doubling). It is consistent across tasks, so it looks systematic, not
noise. Its regret is small at these sizes, but it would compound. Open.

## 2026-10-03 — Formalization round 5: trained residual / pre-norm / attention theorems, and what they found

Round 5 (details and every hypothesis in docs/formalization.md, "Rule-level verification", "L4 — round 5", engine findings
14-18) extended round 4's no-GIA trained theorems beyond the MLP and closed several limit-theorem gaps:
- **Trained pre-norm residual stack, depth growing** (`claims/trained_deep.py`): for any history of executed Adam steps,
  the engine's exponents bound every tensor and channel change (truncated to the operator-norm event of all 2L + 2
  matrices, model channel decomposition at the init base point). At alpha = 1 with NO orthogonality hypothesis; at
  alpha = 1/2 only under one explicit hypothesis on the trained network (the blocks' propagated changes add incoherently,
  HDEPTH) plus an init-level forward orthogonality. Witness on a ray where width and depth both grow.
- **Trained attention block** (`claims/trained_attention.py`): head_dim growing at bounded heads, with deterministic
  per-op bounds on the event replacing round 4's GIA product hypotheses. The heads-growing variant keeps per-head
  concentration bounds as hypotheses (see below). The witness is weak: not Gaussian, attention weights zero.
- **Limits:** pre-norm stream (`claims/prenorm_limit.py`); several heads with a trained one-hot embedding
  (`claims/attention_heads.py`); Adam + relu WITH momentum, any 0 <= beta1 < 1, no hypothesis beyond the
  hyperparameter ranges (`adam_relu_t_steps_limit_momentum`, `adam_relu_logistic`); a nonzero, init-dependent training
  history for round 4's MLP theorems (`trained_nonvacuous_history`).

What it found about the engine:
- **Unstated assumption made explicit (14):** the residual's propagated-change channel was hard-coded as a random sum
  over blocks. It is now `Assumptions.prop_depth_alignment` (default unchanged). With the worst case "aligned" (true for
  any trained stack) the rules are identical at alpha = 1, and there is no stable parameterization at alpha = 1/2. This is
  checked in Python on the dump's deep transformer and by kernel evaluation in Lean on the pre-norm stack. So
  Complete(d)P's alpha = 1/2 rests on the blocks' propagated changes being orthogonal (independently initialised blocks;
  measured cross terms ~0, versus ~L - 1 for tied blocks); CompleteP's alpha = 1 does not.
- **Bug, fixed (15), only for a GROWING one-hot dim:** graph inputs were read as dense vectors, so a vocabulary scaled
  with width gave the embedding init n^-1/2 and Adam lr n^-1. The measured forward slope was -0.52 against the engine's 0.
  A column lookup reads one term, so its fan-in is now read as N^0 for every action (`linear_lookup`). A growing-vocab
  embedding derives exactly the fixed-vocab rules, measured within 0.04. Every dumped graph has a fixed vocabulary, so
  the dump is byte-identical.
- **Pre-norm (16):** the stream grows additively in depth at init. The one-step depth bounds need the base stream's RMS
  bounded below: the norm's Jacobian is 2|gamma|/rho, and its worst case rho = sqrt(eps) is vacuous at eps = 1e-12.
  Measured change 0.30 against a bound of 6.8 at every depth (alpha = 1).
- **Finding 9 proved for steps 0/1 (17):** in the muP limit W_Q / W_K get no first update and the scores are still 0
  after one step, for every head.
- **Attention (18):** the operator-norm event does not control per-head concentration when the head count grows (a
  proof-technique limit; measured head-share growth is only logarithmic and no exponent was violated). Value independence
  needs distinct tokens: with repeated tokens the attention output is Theta(ms v), not ms v / T.

Main gaps left:
- a Gaussian attention witness with nonzero attention weights, and the probability of the norm-input lower-bound event;
- per-head concentration for growing heads;
- HDEPTH derived from structure, and alpha = 1/2 with a nonzero history;
- alpha in [1/2, 1) depth-uniformity in the TP limit;
- Muon, and norm gains, in the trained stacks;
- steps >= 2 of attention scores;
- singular-Gram batches, rank-capped Muon, and 18 uncertified coefficients (from round 4).

## 2026-10-03 — Formalization round 4: trained-network rule soundness, and what it found about the engine

Round 4 (commits 142a477, 8c4d03e; details and every hypothesis in docs/formalization.md) proved that the
engine's exponents bound a trained 2-hidden-layer relu MLP under Adam or Muon with no gradient-independence
assumption and no assumed update actions, for any training history of executed update directions (init
actions bounded by the operator norm on a Gaussian event; the restriction is to that event / in probability,
and the bounded quantities are the model's channel decomposition, not executed activations). It also
proved Tensor Programs limits for batches, Adam/Muon/relu, RMS norm, a no-norm residual stream and causal
attention, all about the executed ops. What it found about the engine (finding numbers as in
docs/formalization.md):

- **Bug, fixed (13):** `Dropout.backward` returned two terms for its one input and `solve._backward` kept
  only the first, so the input-gradient exponent dropped the dropout-ratio term whenever the ratio grows.
  Constant rates (everything validated so far) were unaffected. Regression test added.
- **The default 'spectral' propagation reading is right and necessary (7):** it is exactly the operator-norm
  bound, proved for every layer shape. The opt-in 'independent' reading under-estimates layers with
  fan_in > fan_out (readouts, LM heads) in trained networks: measured ratio ~N^1.04 after real Adam steps.
- **Grown-bias base point (7):** at the hybrid base point (layers at init, biases grown) the readout's
  forward value is ~flat in width, not the engine's init exponent (-1/2). A convention mismatch, not a rule
  bug: forward exponents are init values and the O(1) readout output is a tracked change. The trained
  theorems keep the base point's forward independence as a hypothesis.
- **Residual depth reading (8):** the propagated-change channel is read as independent over blocks (L), which
  needs propagated changes of different blocks to be orthogonal: true for independently initialised blocks
  (measured coherence ~1/L), false for tied blocks (factor ~0.65 L). By hand arithmetic this changes the
  derived exponents at alpha = 1/2 but not at alpha = 1: that orthogonality is what separates CompleteP from
  Complete(d)P. Depth-uniformity of one SGD step is proved only at alpha = 1.
- **Attention learns one step late (9):** in the muP limit the scores are still 0 after one SGD step (dP_0
  contracts independent Gaussians); W_Q / W_K reach their maximal-update envelope at step 2. Numeric
  (n = 128..2048); alignment is time-dependent, not a rule error.
- **Adam's sign gain with growing positions (6)** needs a coherence hypothesis not derived for trained nets;
  **Adam's step constant (10)** grows like 2/sqrt(1-beta) under duration scaling (true sup 1, proved only
  for beta1 = beta2); **the L^(alpha-1) init factor (11)** comes from a trained weight upstream of the
  stream-writer, not from the norm (alpha is gauge when init is free).
- **Statement bug, fixed (12):** see the 2026-10-03 correction below (vacuous size convention).

Main gaps left: trained (no-GIA) theorems for attention / residual / norm graphs, a nonzero-history witness,
pre-norm blocks, multi-head attention and a trained embedding, Adam + relu with momentum, singular-Gram
batches, rank-capped Muon, 18 uncertified coefficients.

## 2026-10-03 — Dropout scaling derived: a constant rate is maximal; its effect fades in muP logits and alpha=1 streams

**Question.** Can the engine derive how a dropout rate p (and where it sits) should scale with width, depth,
batch and duration, from primitive rules, as it derives lr / init / multiplier rules?

**Theory.** Inverted dropout is y = x (1 + r xi), with xi fresh every step, mean 0, variance 1, independent across
coordinates; r = sqrt(p / (1 - p)) is the noise ratio.
- **Single layer** (claims `dropout_forward`, `dropout_noise`, exact, proved in Lean):
  - E[y] = x and E[y^2] = (1 + r^2) x^2: exponents pass unchanged, only constants change.
  - The backward is the same map, under the stated assumption that the output gradient is independent of the mask
    (`MASK_INDEPENDENT_GRADIENT`, approximate).
- **Update alignment** (`dropout_fresh_pair`, exact):
  - An aligned (LLN) sum's coherent part survives a fresh mask with common factor exactly 1, not (1 - p): inverted
    dropout renormalises. The masked remainder is a CLT fluctuation of relative size ~ r / sqrt(n).
  - The same-step self term is inflated by 1 + r^2: a constant on per-example curvature and Adam's v / eps. No
    exponent changes.
- **Noise channel** (`dropout_noise_sum`, exact). A fresh mask is independent of every weight, including grown
  (aligned) parts and past updates, so mask noise adds incoherently (CLT) through every sum, even one aligned with
  the signal. Through each layer type:
  - linear: sigma + fi/2 and grown + fi/2, never grown + fi;
  - residual: independent over depth;
  - contraction and attention: independent.
  - Drop-path (one mask per example, shared over positions and features) multiplies the signal by a random scalar,
    so within a block it sums like the signal, and independently over blocks.
- **Consequences:**
  - **Width (muP).** The noise-to-signal ratio is Theta(r) at every hidden tensor and r n^-1/2 at the logits (the
    readout is an LLN sum, the noise CLT). So muP removes dropout's explicit regulariser (the logits' mask
    variance) at rate n^-1/2, and what remains is a feature-level smoothing (Theta(1) in the infinite-width limit).
    Drop-path, and an SP init of the hidden and readout layers, keep the logit ratio Theta(1).
  - **Depth.** The stream's ratio is L^(1/2 - alpha) r: flat at alpha = 1/2 (and in pre-LN SP), L^-1/2 at
    alpha = 1 (CompleteP), for both mask kinds. The block's own features keep Theta(r) for every alpha.
  - **Batch and duration.** Per-example masks are independent, so the mask noise in a mean gradient goes as
    B^-1/2, like data noise (`sum_of_mean_plus_noise`). It is a constant share of the SDE's sigma: the `sde.py`
    rules are unchanged and p has no batch exponent. The best regularisation strength against data repetition
    (D vs the dataset size) is statistical, so the engine reports it as undetermined.

**Desideratum A1 (stated; the engine's default).** At each dropout's own output, the mask's noise is at most its
signal (r = O(1)), and maximal.
- A derived ratio (`g.dropout(..., ratio=None)`) is maximised by the LP subject to this and to "noise <= 1" at every
  tensor. It derives to r = Theta(1): **a constant p in width, depth (any alpha), batch and duration**.
- `Derivation.noise_ratio()` reports where the effect then fades: muP logits by n^-1/2, the alpha = 1 stream by
  L^-1/2.

**Alternative A2 (optional stated objective, `Derivation.noise_target(name)`).** Keep a chosen tensor's ratio Theta(1),
e.g. the stream.
- This needs r^2 ∝ L^(2 alpha - 1). At alpha = 1 that is p / (1 - p) ∝ L: keep probability ~1/L, a jump-process
  limit.
- It is feasible only with the dropout placed after the L^-alpha multiplier, where it violates A1 at the site.
  Placed before the multiplier, the derivation is infeasible.
- Under muP no ratio makes the logits' mask variance Theta(1) without breaking stability.

**Implementation.**
- Primitive `primitives/dropout.py`, one class. Its factor is r (a fixed Mono, or None to derive), with
  `per="coordinate" | "example"`. Executed by `GraphModel` via `torch_ops.dropout` and `Context.training`.
- Noise channels `rules.Channel.NOISE` / `EXAMPLE_NOISE`: the change rules read under `rules.noise_assumptions`
  (every sum independent for per-coordinate masks; depth and init weights independent for per-example ones).
  - No primitive has noise-specific code except the source and a generic `.get(channel, INDEPENDENT)` fallback in
    residual.
  - `solve` sweeps the noise channels (LP rows and evaluation, streams iterated to their fixed point) only for graphs
    with a source.
- Graphs without dropout are untouched: both behaviour dumps are byte-identical, and the Lean rule-model differential
  passes.
- With a constant rate, every graph's (sigma, mu) and factors equal those of the graph without the dropout ops
  (tests).
- Not done:
  - the frontend still maps `nn.Dropout` to the identity;
  - the TP limit and the nondegeneracy analysis do not handle dropout ops.

**Validation on the shipped path** (`experiments/dropout_noise.py`): 3 seeds, seed spread < 0.02, log-log slopes of the
noise / signal ratio.
- Width (muP MLP, hidden 64-2048, p = 0.2, Adam, 100 steps):
  - Hidden, after training: -0.09 / -0.09 / -0.03 (engine 0). This is a step-size transient: -0.02 to -0.05 at lr
    1e-3, and -0.04 over the largest widths.
  - Logits, per-coordinate: -0.47 [-0.48, -0.47] (tail -0.49; engine -1/2).
  - Drop-path: 0.00 at hidden and logits.
  - SP init (W_h1 and W_out at n^-1/2): logits -0.10 (tail -0.03; engine 0).
  - Pinning only W_out to n^-1/2 still gives n^-1/2 at the logits, because the engine then shrinks W_h1; the
    measurement agrees with the engine.
  - Null (p = 0): noise exactly 0.
- Depth (width 128, L = 2-64):
  - alpha = 1, final stream: -0.43 at init, -0.42 trained (tails -0.48 / -0.48; engine -1/2). The gap is the
    embedding's 1 + c/L share (c ~ 1.5 predicts -0.42). Logits -0.38 to -0.44.
  - The block's own dropout output: -0.02 at both alphas (engine 0).
  - alpha = 1/2 at init: 0.02 (engine 0).
  - alpha = 1/2 after training: -0.21 (tail -0.12). This is a finite-step transient: the branch's change falls as
    L^-1/2, so small L is change-dominated. At lr 3e-4: -0.03 / 0.00 / +0.01 (res / ln_f / logits).
- Conformance tests in `tests/test_dropout.py` (tolerance 0.2) pin these.

**Transfer of the best rate across depth** (`experiments/dropout_transfer.py`).
- Setup:
  - 1024 teacher-labelled examples with 20% label noise; width 128; L = 2 / 8 / 32;
  - 9 base rates, 3 seeds; Adam with engine rules;
  - selection on validation, test reported.
- **alpha = 1, constant p.** p* drifts 0.7 → 0.85 → ≥0.95 (grid edge; 3/3 seeds each). The test gain at a modest
  p = 0.1 vanishes: 0.016 → 0.011 → 0.0006.
- **alpha = 1, A2** (ratio L^1/2 after the multiplier). The base rate transfers: 0.7 / 0.7 / 0.5, flat within a grid
  step (executed p 0.7 / 0.90 / 0.94).
  - The gain at p0 = 0.1 grows: 0.016 / 0.034 / 0.057.
  - Best tuned test loss at L = 32: 1.040, vs 1.043 for constant p at its grid edge.
- **alpha = 1/2, constant p.** Near-transfer, one grid step up (0.7 → 0.85 → 0.85). The gain at p = 0.1 grows mildly:
  0.016 / 0.021 / 0.033.
- Caveats:
  - the task favours very high p, partly a slow-fit / early-stopping effect;
  - the grid is coarse (odds 2-4x per step);
  - the base lr was tuned only at L0 with p0 = 0.1;
  - the p = 0 baseline itself changes with depth (it improves at alpha = 1);
  - high-p runs hit the 100-epoch cap.

**Status.**
- **Established** (proved claims, conformance, 3 seeds): the noise-ratio exponents above in width and depth; the
  constant rate as the maximal stable (A1) rule; muP removing dropout's logit-variance regulariser at rate n^-1/2.
- **Supported, not established** (one task, coarse grid):
  - Under CompleteP (alpha = 1) a constant rate does not transfer across depth: the stream-level effect fades as the
    theory says, and p* drifts.
  - The A2 rule (r^2 ∝ L, after the multiplier) transfers the base rate.
  - So whether regularisation acts through the stream (A2) or at the site (A1) matters at alpha = 1; at alpha = 1/2
    the two agree.
- **Undetermined by the theory:** the O(1) base rate, and its dependence on data repetition.

## 2026-10-03 — Correction: the rule-level theorems with growing sizes were vacuous (size convention)

Found by a round-4 reviewer and machine-checked (`size_unsat`): the rule-level Lean layer (round 3's
`Proofs/RuleCheck/Link3` and the files built on it: Link4/6/8/9, LinkBundles, LinkContract, LinkNode)
states each size as n : R -> N with the exact law `(n N : R) = c * N ^ v` for every real N >= 1. For
v != 0 that is unsatisfiable (the right side is continuous and strictly monotone, the left integer-valued).
So every theorem with such a hypothesis on a growing size holds trivially:
- round 3's `rule_model_mlp2_real` on growing-width rays (the hidden fan-in grows), and the per-op
  hypotheses the Links derive for growing sizes;
- round 4's `attn_plain_adam_bounds_derived` (sequence-growing rays) and `deep_adam_bounds_derived(_orth)`
  (depth-growing rays), in work not yet committed.
What is NOT affected: the claims layer (exact finite-size identities with real-valued sizes), the
Tensor Programs limit theorems, the coefficient certificates, and the executable rule model plus its
differential test against rules.py (which compare exponents, not size laws). The round-2/3 concrete
corollaries that take abstract per-op hypotheses are being audited.
Fix in progress: sizes as Θ-bounds c1 N^v <= n N <= c2 N^v (satisfiable, e.g. n N = ceil(N^v)), with Lean
non-vacuity witnesses on a growing ray for the headline rule-level theorems. Until then, the round-3
statement "the rules are proved sound for an MLP with real weights" should be read as unproved on
growing rays. Lesson: every rule-level theorem needs a non-vacuity witness on a ray where its sizes grow.

## 2026-10-02 — Generality refactor: fixes (registry)

The primitive registry (todo P0.1 step 6: `tensor_engine/primitives/`, one class per op kind) is a pure
restructuring: both behaviour dumps are byte-identical through stages 1-3. The deliberate behaviour changes,
each with a test:

- **Tied weights under unit scaling get a base gain per use.** `GraphModel`'s unit-scaling base multiplier was
  per parameter (the last use won), so a tied embedding (one-hot ids select a column: base gain 1) and head (a
  CLT sum over the stream: 1/sqrt(fan-in)) shared the head's gain, and the embedding started at 1/sqrt(base d)
  instead of unit scale. Now each use multiplies by its own base gain (`GraphModel.use_multiplier`). Two related
  fixes: the base gain of a transposed (tied) use sums over the use's side (the weight's out dims), not its
  in dims (it was 1/sqrt(vocab) for a tied head); and the init-RMS prediction reads a shared weight's base std
  from the use it is initialised at (`Context.init_op`), as the executor draws it. Measured on the dump's
  `deep_tied` model (width 2, vocab 4096): mu-P gauge head RMS 2.82, predicted 2.83 (was predicted 0.5); unit
  gauge embedding 0.99 (was 1/sqrt(base vocab): 0.18 in the dump), head 0.71, both as predicted. Execution
  golden: only the `deep_tied` cases move (the unit-gauge runs, and the mu-P prediction of `unembed`). Untied
  graphs are unchanged.
- **Frontend: a constant times the residual stream is refused.** `(x + f(x)) * c` was fused into the residual
  op's factor, which scales only the branch; the constant rescales the whole stream at every block (a
  depth-dependent scale the engine does not model), so it is now a `FrontendError`. Fusion into a producer
  now requires its factor to scale its whole output (`Primitive.output_factor`: linear, contract, scale). No
  traced model in the goldens does this.
- **A size-changing `Graph.slice` is refused by the executor** with a clear `NotImplementedError` (it failed
  in a reshape): the slice records neither which features it keeps nor which positions it folds in.
- **sin keeps parity (provenance).** The init-parity analysis treated only tanh and the identity as odd
  (`provenance.ODD_ACTS`); each activation now declares its oddness (`Activation.odd`, checked against torch),
  and sin is odd. This changed in the registry's stage 1 commit (7a5ebd7), which should have been a pure
  restructuring; no golden graph has sin on a coherence path, so the dumps did not move. It matters for a tied
  head reading an even function of its own embedding: for h * sin(h) the head's init contraction is a CLT sum
  (E[w^2 sin w] = 0), forward n^-1/2, where the old reading (sin mixed) said coherent, forward 1
  (`tests/test_provenance.py::test_odd_activations_keep_parity_sin_included`).
- **A convolution is refused by the executor** (it contracted its kernel window with the positions axis); a
  derivation through an activation at an exact zero no longer imports torch (declared `zero_at_zero` /
  `flat_at_zero`, checked against torch).
- What still names op kinds or attrs outside the primitives, and why: the IR-wide multiplier convention
  (``factor`` / ``free_axes`` attrs: `Graph.free_scales`, the solver, the executors); the residual's ``stream``
  attr, which nothing reads but the goldens and the Lean rule-model serialisation print; the frontend's
  torch-function table (the translation itself); `claims/coefficient_certificates.py` (the formalization
  team's); the nGPT residual stays a variant of the residual primitive (norm o lerp is not a pure composition:
  the per-block renormalisation removes the depth bound, and the stream would need a stream norm op).
- `validate.measure` draws every graph input from its encoding and the targets from the loss input
  (`positions=` for a growing sequence), so dense-input graphs can be measured; the existing callers draw
  the same random numbers as before.

## 2026-10-02 — SOAP's rank-one conformance failure is floating-point noise above a too-small damping

The SOAP conformance failure (refactor entry below: every per-step change ~ width^1.5-2.1 at batch 1 x 1 position)
is neither a rule error nor an eps-placement bug. The harness ran every transform at base eps 1e-12, far below
what float32 resolves; SOAP's rank-one step is the one rule that needs the damping above the arithmetic's noise.
Measured (MLP of the test, widths 64-1024, 4 seeds; single matrices n = 32-512; scripts in the session scratchpad):

- **eps is applied as derived.** `Rotated.eps` tracks ||G||_F (the single rotated coordinate, claims.ROTATED_DAMPING);
  the executed eps / ||G||_F is width-independent (hidden matrices 3.3e-13..4.6e-13 at every width), and `_soap`
  adds it where the claim says (sqrt(v) of the rotated second moment; the eps added to L, R before `eigh` does not
  change the bases). The test reaches t = 1 only, so the bases are fresh and `every` plays no part.
- **In exact arithmetic the claim holds.** float64 on an exactly rank-one G (or the MLP's one-hot-input W_in) gives
  ||u||_F = 1.000 at eps / ||G||_F down to 1e-12.
- **The float32 gradient is not rank one.** G = fl(delta h^T) is rank one only to ~1e-7 relative (each entry is
  rounded separately). Running the SOAP step in float64 on that gradient still gives ||u||_F ~ n/2 at eps / ||G||_F
  ~ 4e-13 (W_h1: 29 at n = 64, 475 at n = 1024): Adam is scale-invariant per coordinate, so every rounding-noise
  coordinate above eps becomes O(1), i.e. Adam's dense limit. No executor change can remove this.
- **The float32 rotation adds more.** Off-lead rotated coordinates reach 1.5e-7 ||G||_F (eigenvector roundoff along
  the leading row / column), and the first moment and the second moment are rotated by separate roundoff paths, so on
  noise coordinates |m_rot| / sqrt(v_rot) is a ratio of independent noises: measured up to 1e3-2e4 (float64: 1e-3).
  Executed ||u||_F at eps / ||G||_F = 1e-12: 660 (n = 32) -> 7000 (n = 512) on a single matrix; 3e2-7e4 in the MLP.
  This is the width^1.5-2 growth the test saw.
- **The base eps sweep** (float32, as executed; off = checks beyond 0.15):

  | base eps | eps / ||G||_F (hidden) | executed ||u||_F (W_h1, n = 64 -> 1024) | off |
  |---|---|---|---|
  | 1e-12 | ~4e-13 | 4e2-1.5e3 -> 1.2e4-2.9e4 | 8 |
  | 1e-8 | ~4e-9 | 10-13 -> 43-50 | 6 |
  | 1e-6 | ~4e-7 | 1.1-1.3 -> 1.7-2.0 | 0 |
  | 1e-4 | ~4e-5 | 1.000 -> 1.000 | 0 |

  At 1e-6 the test passes but the step still carries junk growing with width; it is invisible to this test because
  it lies in the null space of the single input (the rotated bases' other directions are orthogonal to it).

**Fix (validation harness, not engine).** `validate.measure` takes `base_eps`, default `validate.BASE_EPS = 1e-4`
(~1e3 x float32's unit roundoff, still negligible against every rule's damped quantity); the SOAP xfail is removed
and every executed transform passes `test_mlp_width`. `tests/test_calculus.py::
test_soap_rank_one_step_needs_a_damping_above_the_arithmetic_noise` pins the mechanism (float32 at 1e-13: ||u||_F >
10; at 1e-4: rank one, norm 1; float64 on an exactly rank-one G: norm 1 at both). Rules, claims and the executor
are unchanged; the behaviour dumps are unchanged.

**Established:** the rank-one SOAP rule needs eps / ||G||_F well above the arithmetic's unit roundoff (float32:
>~1e-5 for a clean step at n <= 1024). It is a precondition on the O(1) base constant, not an exponent error.

**Not established / open:**
- Whether to state it in the engine (a `Stated` assumption on two-sided `Rotated` at rank one, like
  `FLAT_SPECTRUM`) or guard it in the executor (a damping floor at the arithmetic's resolution; a floor of
  u ||G||_F alone still leaves junk growing ~n^0.25, so a clean floor needs ~sqrt(n) u ||G||_F, which starts to damp
  genuine dense coordinates at n ~ 4096 in float32). Left to the lead.
- The SOAP transfer runs (`experiments/calculus_transfer.py`) use base eps 1e-8, i.e. eps / ||G||_F ~ 4e-9, below
  float32's resolution. With full-rank statistics this matters only where the rotated gradient has coordinates
  below ~1e-7 ||G||_F (early steps, rank-deficient batches). Whether it contributes to SOAP's measured spread or
  drift is untested (a rerun at base eps 1e-5 would tell).

## 2026-10-02 — Generality refactor: transforms own their semantics; roles from structure

Code removed in 6333add and 3171719 (maintenance pass, 2026-10-04); restore with `git show 6333add^:tensor_engine/calculus.py`, `git show 3171719^:tensor_engine/torch_precond.py`.
(`torch_precond.LEGACY_DIRECTION`: a group naming no transform now raises `ValueError` instead of running Adam; `ChainOptimizer`, mentioned below, was removed.)

Steps 7 and 8 of the refactor (todo P0.1). Behaviour changes, each deliberate; everything else reproduces the
behaviour dumps byte for byte.

- **Each transform states its vector rule; Adafactor's vectors keep power 2.** `Chain` chose the vector rule by
  `isinstance` and rebuilt `Elementwise(damped=...)`, dropping `power`, so Adafactor's biases and gains got Adam's
  eps (~ g) instead of Adafactor's (damping added to v ~ g^2: eps ~ g^2, twice the exponent). Now
  `Transform.vectors()`: SGD -> SGD, the elementwise family -> itself, Muon / Shampoo / SOAP -> Adam, a graft -> its
  norm's. Adafactor is not executed, so no run changes; its derived vector eps does (no dump covers it).
- **Sphere vectors follow the inner optimizer's vector rule, not Adam's.** `Sphere` hard-coded `ADAM` for vectors
  (lr, eps, noise powers, execution). Now they run `direction`'s vector rule, unconstrained: unchanged for every
  preset (HyperP / nGPT / synthesis use Muon or Adam, whose vector rule is Adam). `Sphere(LION)` vectors now take
  sign steps (no eps), `Sphere(SGD)` vectors SGD's lr (mu - grad) instead of Adam's. Execution dump: the
  `sphere_lion_rows` cases' vector groups run Lion (their training losses and parameters change); no other case.
- **Param groups carry the transform.** `torch_bridge.param_groups` / `torch_optim.update_config` put the
  transform itself in each group (`transform`, a frozen dataclass; a stored-transposed matrix gets
  `Transform.transposed()`, e.g. Shampoo's swapped exponents) instead of an executor name plus `transform_args`;
  `EngineOptimizer` / `ChainOptimizer` call the transform's own `execute`. A parameter off any manifold now reports `per="matrix", step="raw"` (it reported its Sphere's
  settings, which `EngineOptimizer` ignores when `sphere=False`). Execution dump: every group line changes in
  presentation only (checked mechanically: same lr / eps / sphere / side / out_ndim, the transform is the old
  executor with its arguments, per / step differ only for groups with `sphere=False`).
- **Hand-built groups that name no transform still run Adam** (`torch_precond.LEGACY_DIRECTION`): protected tests
  (`test_claims_schedules`, `test_programs_training`) build such groups. The engine's own groups always carry their
  transform.
- **Assignment by geometry, not by role.** `calculus._is_hidden` and `Sphere`'s input test are replaced by
  `param_geometry`: each parameter's operator geometry (the input's norm, "ℓ1" for a one-hot / position-index lookup
  else "RMS", and which scaling axes its fans grow along; a tied matrix has its stored fans). No role labels: a
  `calculus.Assignment` is an ordered list of (predicate on geometry, optimizer, manifold or None), first match
  wins, and the HyperP / nGPT / synthesis presets in `geometry.py` are such lists; `Sphere(direction, edge, per, step,
  exclude_input)` builds the same predicates (vectors -> direction's vector rule; a fixed fan-in -> edge, off the
  sphere if `exclude_input`; both fans growing -> direction; any other matrix -> edge). This reproduces the
  pre-refactor treatment exactly (derivation dump identical to before the branch): LoRA's A (d -> r) is treated like a
  head (AdamH on the sphere under HyperP), B (r -> d, zero init) like a stem, a router (d -> experts) like a head,
  HDiT's `time_in` (dense input of growing width) like a hidden matrix, and ViT's patch projection, ResNet's stem and
  one-hot embeddings (fixed fan-in) stay off HyperP's sphere. (An intermediate commit on this branch derived
  input / hidden / readout roles from data flow; replaced, by design: treatment follows the operator's geometry.)
- **Transforms state their assumptions** (`Transform.assumes`, `assumptions.Stated`): `Orthogonal` declares the
  flat singular spectrum over its rank (`calculus.FLAT_SPECTRUM`, "Two unstated assumptions" below), a graft its
  components'; `derive_for` adds those of the transforms the trained parameters run to `Derivation.stated`
  (deduplicated). `Rotated` rejects a spread outside [0, 1] on either side. No exponent changes.
- **Review fixes (no rule changes; execution unchanged).**
  - Execution settings are the transform's fields: Muon's `momentum`, Shampoo's / SOAP's `stat_beta` and `every`
    (defaults as before). `EngineOptimizer(momentum=...)` (default 0.95 as before; None keeps the transform's own)
    or a group's `momentum`, `ChainOptimizer`'s keywords and `chain_direction` set them where a transform has them
    (`calculus.with_settings`). Execution dump: the group lines' transform reprs gain these fields (presentation
    only).
  - Executed transforms come from one registry (`Transform.variants`, `calculus.executed_transforms`): the by-name
    entry points (torch-free, in `calculus`), the behaviour dump and the conformance test read it.
  - `EngineOptimizer.state_dict()` is plain data again (the transforms are kept out and re-attached on load; it had
    become unloadable with `torch.load(weights_only=True)`); same for `ChainOptimizer`.
  - The TP limit's updates are per-transform rules (`Transform.limit_rule`, `tp/limits.py`), with momentum taken
    from the transform's own filter; no type table.
  - A group naming a direction that contradicts its transform, or carrying a ChainOptimizer `kind`, is refused; one
    naming nothing still runs Adam, now with a DeprecationWarning.
  - `Grafted` keeps its direction's rank cap and transposes both parts; Orthogonal(rank="one") states no flat-spectrum
    assumption, full-rank Shampoo / SOAP state the flat gradient spectrum they rely on (`FLAT_GRADIENT_SPECTRUM`).
- **SOAP fails conformance at a rank-one gradient** (found by running the MLP width conformance check on every
  executed transform): at batch 1 x 1 position every per-step change grows like width^1.5-2.1 in the executed
  SOAP, where the engine predicts width^0; SGD, Adam, Lion, Muon and Shampoo pass. Not investigated (suspect:
  Adam on rotated coordinates whose gradient is numerically zero, divided by the tiny eps 1e-12 used there).
  `tests/test_conformance.py` marks it as an expected failure. **Resolved** (entry above: float32 noise in the
  gradient and the rotation above a damping of 1e-12; the harness now runs at base eps 1e-4 and SOAP passes).
- **Frozen rules re-frozen** (`tests/golden/execution_rules.json`): only Adafactor's vector eps (power 2, above) and
  `Sphere(LION)`'s vector eps (now none) change; in the execution dump the `sphere_lion_rows` vector groups lose
  their (unused) eps.

## 2026-10-02 — Unrolled maximality order: a stream's change before the block that reads it

**Change** (supersedes the open question of the entry below). Maximality stays lexicographic and upstream-first, but
in the order of the unrolled network: a residual stream's ops are one representative block standing for all L, and
blocks 2..L read the change earlier blocks' updates made, so the stream's per-step change (`Var("S", stream)`) is
maximised where the stream starts, before the block's own variables (`solve._objective_order`). It must be attained
by the stream's own update terms: `_solve` lowers it to the evaluated change (or drops it when nothing changes the
stream, e.g. all frozen). Where graph order already attains every stream's maximal change the optimum is the same,
and `derive` keeps graph order (the lexicographic solves, hence the certified LP sequences, are then unchanged).
Stated in graph terms only (streams, the representative block); rules.py unchanged. Also: a pretrained parameter's
pretraining derivation now takes only the pretrained parameters' `init` entries (an init chosen for a trained
parameter, e.g. an adapter, is not part of the base's pretraining), and `evaluate` skips the stability check of a
stream nothing changes (it compared None).

**Behaviour.** Derivation dump (`tools/behaviour_dump.py derivation`, every all-trained graph x optimizer x
assumption set x gauge): byte-identical. Execution dump: identical. Solver certificates (`tests/test_claims_solver.py`):
current, byte-identical. Coefficient certificates and the non-Lean rulecheck differential: pass. Only graphs with
frozen parameters change. Traced LoRA GPT (`experiments/lora_pretrained_rules.py`): fresh-frozen, pretrained-frozen
(`pretrained=True` or `ADAM`) and fully trained bases now give the same adapter rules, Adam: every A sigma n^-1,
lr n^-1, eps L^-1; c_attn.B / c_fc.B lr 1, eps L^-1 n^-1; c_proj.B / c_out.B lr L^-1, eps n^-1; logits change O(1);
the lazy set equals the fully trained graph's. HyperP: A lr 1, B as Adam's. The frozen head keeps n^-1.
`experiments/xarch_common.engine` now traces the LoRA base `pretrained=` the optimizer of the preset that pretrained
it (`PRETRAINING = "mup"`, Adam; `xarch_pretrain` uses the same constant).

**Validation** (3 seeds each; slopes of log RMS change vs log width).
1. *Adapter stack at finite width* (`experiments/frozen_adapter_widths.py`, widths 64-1024, 12 steps after a 20-step
   pretraining of the base; GraphModel + EngineOptimizer). The engine's rules now give logits -0.53±.08 (step 1, the
   degenerate first step: B = 0 gives A no gradient) -> -0.21±.09 (step 4) -> -0.01±.03 (step 12), stream -0.03±.05,
   later blocks' A outputs -0.06 .. +0.00, the same numbers as the A-pinned arm of the entry below (the same rules).
   The previous order, reproduced by pinning A at n^-1/2 (`tp_frozen_order`'s "upstream-first"), still gives
   logits -0.45±.05 at step 12 (engine -1/2), and the LoRA+ rates on it (B lr 1) blow the later A outputs up
   (+0.46 .. +0.64; spectral bound n^1/2 attained) — both reproduce the earlier numbers exactly. On a fresh-frozen
   base the stream now moves by O(1): stream +0.01±.03, logits -0.08±.01 at step 12 (was -0.5 for the stream).
2. *Traced LoRA GPT, per-step* (`experiments/lora_coord_check.py`, the muP-pretrained xarch bases, widths 128-1024,
   AdamW 2^-8): logits -0.66 / -0.42 / -0.24 / -0.06±.04 at steps 1 / 2 / 5 / 10 (engine 0), ln_f -0.13±.01 at step
   10; the previous order (A pinned n^-1/2): -0.53±.02 (engine -1/2), ln_f -0.70; fresh-frozen base: ln_f -0.05±.01
   (was -0.50), logits -0.28±.02; null (everything trained, muP): logits +0.10±.07.
3. *Traced LoRA GPT, shipped path* (`experiments/xarch_coord_check.py --task lora`, `make_arm`, depth 4, widths
   128-1024, batch 16, total change after N steps with the arms' warmup / cosine schedule):

   | arm | logits N = 10 / 40 / 100 | ln_f N = 40 / 100 | adapter outputs at N = 100 |
   |---|---|---|---|
   | mup | -0.15 / -0.11 / -0.08 | -0.01 / +0.01 | -0.38 .. +0.30, except the last block's c_out A / B: -0.98 / -1.07 |
   | hyperp | -0.16 / -0.08 / -0.10 | -0.01 / +0.01 | -0.37 .. +0.28, except the last block's c_out A / B: -0.95 / -1.07 |
   | null: plain GPT, all trained (`--task gpt`) | mup +0.00 / -0.02; hyperp +0.05 / -0.06 (N = 10 / 40) | | |

   The logits' and the stream's change are width-independent to within ~0.1 of the null after 40 steps (the first
   steps are the degenerate onset), and no adapter output grows faster than +0.3 (the null's worst module: +0.24).
   The last block's c_out adapter changes ~n^-1 slower than predicted; it does so in every arm of the earlier runs
   too, including the fully trained muP null (-0.75 / -0.87 at 10 steps), so it is not the order: unexplained (todo).
4. *Frozen-readout MLP, TP limit* (`experiments/tp_frozen_order.py`, Adam and SGD, 3 seeds): unchanged (no stream),
   58/58 orders agree in all 12 runs for upstream-first and readout-first.

Evidence that settled it (entry below): the engine's previous derivation was self-consistent but lazy (logits
-0.53 on the adapter stack, -0.53 on the traced LoRA GPT, all its exponents measured), the A-pinned / unrolled rules
reached -0.01 / -0.06, LoRA+ rates on the CLT-init A blew up as the spectral bound says, and the TP calculator cannot
represent the fixed-rank CLT intermediate A x (its LLN limit is 0, so in the limit the adapters never move).

**Not established.** The GPU reruns (LoRA transfer) with these rules. The last block's c_out anomaly.
`MAX_STREAM_ITERATIONS` = 20 (shared with the Lean sweep model) can stop a slowly converging stream early: the
evaluation now says "did not reach a fixed point within 20 sweeps" instead of "grows without bound"; a contrived
graph needing ~40 sweeps (`tests/test_stream_sweeps.py`) gives a stream change short by n^5/2 at 20.

## 2026-10-02 — Pretrained frozen parameters; upstream-first order inside a representative block

**Change.** `Graph.freeze(*names, pretrained=True)` (or `pretrained=<optimizer>`, the optimizer it was trained
with); the frontend takes `trace(..., pretrained=...)` for its requires_grad=False parameters. A pretrained frozen
parameter has scales (sigma, no update, grown): sigma and grown = mu are read off a copy of the graph in which it is
trainable (`solve._pretraining`, under the declared optimizer if given), sigma pinned (it is the pretraining init),
grown acting like an update (aligned), as for any trained parameter (`ParamScales`; training lasts O(1) steps on the
derivation's axes). `Derivation.pretraining` records them. A pretrained zero-init parameter is allowed (its grown
part): onset does not count it as a structural zero, and the frontend keeps a frozen zero bias when pretrained.
rules.py unchanged. Check: on the traced LoRA GPT the pretraining derivation reproduces the plain GPT's (sigma, mu)
for all 17 base parameters (the adapters' presence changes none of them). Tests: `tests/test_frozen.py`.

**LoRA adapter rules** (traced `lora_gpt`, width n, depth L; `experiments/lora_pretrained_rules.py`). Adam, muP gauge,
sigma / lr / eps:

| adapter | fresh-frozen base | pretrained-frozen base | fully trained |
|---|---|---|---|
| c_attn.A, c_fc.A | n^-1/2, n^-1, L^-1 | n^-1/2, n^-1, L^-1 n^-1/2 | n^-1, n^-1, L^-1 |
| c_proj.A, c_out.A | n^-1, n^-1, L^-1 | n^-1/2, n^-1, L^-1 n^-1/2 | n^-1, n^-1, L^-1 |
| c_attn.B, c_fc.B | 0, 1, L^-1 n^-1 | 0, n^-1/2, L^-1 n^-1 | 0, 1, L^-1 n^-1 |
| c_proj.B, c_out.B | 0, L^-1 n^-1/2, n^-1/2 | 0, L^-1 n^-1/2, n^-1 | 0, L^-1, n^-1 |
| lm_head (sigma) | n^-1/2 (frozen) | n^-1, grown n^-1 (frozen) | n^-1 (lr n^-1) |
| logits' change | 1 | **n^-1/2** | 1 |

HyperP (`Sphere(MUON, edge=ADAM, exclude_input=True)`): the same sigmas and B rules; A's lr: fresh
n^-1/2 (c_attn, c_fc) and 1 (c_proj, c_out); pretrained n^-1/2 for all four; fully trained 1. A base pretrained with
Adam and fine-tuned with HyperP (`pretrained=ADAM`, the xarch setting) gives the same rules as `pretrained=True`.

**Why the pretrained base is lazy, and whether upstream-first is the right order.** Nothing upstream of the first
block moves (frozen embeddings), so upstream-first gives A (ordered before B in the representative block) its CLT
init n^-1/2. The same rule then holds in blocks 2..L, whose A reads the stream's change with spectral gain n^1/2, so
the stream's change is capped at n^-1/2. A fresh frozen head can then take its CLT init n^-1/2 and the logits still
change by O(1); a pretrained head keeps its n^-1 and they change by n^-1/2 (the engine's `lazy()` lists the whole
stack). Settled by experiment (validation only):

1. *Frozen readout MLP, TP limit* (`experiments/tp_frozen_order.py`: 3 tanh layers, W_out frozen fresh; Adam and SGD,
   3 Monte Carlo seeds, 3 steps). Upstream-first (W_out sigma n^-1, every hidden change O(1), logits O(1)) and the
   alternative "readout first" (W_out pinned at its CLT n^-1/2; the solver then shrinks W_h2 to sigma n^-1, mu n^-3/2:
   h2 is n^-1/2 at init and changes by n^-1/2) both agree with the limit on all 58 orders in all 12 runs. So with a
   fixed readout and an unrolled graph, upstream-first is the maximal choice; readout-first sacrifices the last hidden
   layer. The frozen readout acting on the hidden change it drove (Delta h ∝ W_out^T g) is the transpose-reuse case:
   the limit gives W_out Delta h ~ n^0 with sigma n^-1, the spectral gain (`claims.TRANSPOSE_REUSE_ACTION`,
   `propagation_gain` "spectral"), not CLT (n^-1/2). Also unrolled: two sequential adapters in a plain MLP get
   A1 n^-1/2, B1 lr 1, A2 n^-1, everything O(1).
2. *Adapter stack, TP limit: not representable.* LoRA's A at its CLT init makes A x an O(1) Gaussian fluctuation whose
   LLN limit is 0, so in the limit B's first gradient and A's are exactly zero and no adapter ever moves (Adam and SGD,
   3 seeds); at finite width Adam turns the n^-1/2 gradient into an O(1) step. (Frozen Gaussian matrices also show
   ~N^-1/2 Z-dot regression noise on a repeated input.)
3. *Adapter stack, finite width* (`experiments/frozen_adapter_widths.py`: residual stack, 3 blocks, of
   tanh(W_up + B A) -> W_down + B A between a frozen embedding and unembedding; base pretrained 20 steps, then 12 adapter
   steps; GraphModel + EngineOptimizer, Adam; widths 64-1024; 3 seeds; slope of log RMS change per step vs log width,
   mean ± sd over seeds):

   | parameterization | logits s1 / s4 / s12 | stream (block 3) s12 | later blocks' A out s12 | engine |
   |---|---|---|---|---|
   | engine, upstream-first (A n^-1/2, B lr n^-1/2) | -0.53±.08 / -0.54±.08 / -0.45±.05 | -0.48±.04 | -0.08 .. -0.15 | -1/2, -1/2, 0: all match |
   | A pinned n^-1 (solver gives B lr 1) | -0.53±.08 / -0.21±.09 / -0.01±.03 | -0.03±.05 | -0.06 .. +0.00 | 0, 0, 0 |
   | engine sigmas, B lr raised to 1 (LoRA+ rates) | -0.03 / +0.07 / +0.18±.12 | +0.35±.07 | +0.46 .. +0.64 | violations: +1/2 on A |
   | fresh-frozen rules on the pretrained base | -0.12 / -0.13 / +0.02 | +0.01±.05 | +0.26 .. +0.31 | violations |
   | null: everything trained (muP) | -0.11 / -0.06 / -0.08±.01 | -0.03±.01 | -0.13 .. -0.25 | 0 |

   Every exponent the engine claims for its own (lazy) derivation is measured. Pinning A at n^-1 gives exactly the
   fully trained adapter rules, and after one degenerate step (B = 0 gives A no gradient, and A x is n^-1/2) every
   slope converges to the null's: the logits change by Theta(1), every layer is maximal, nothing blows up. Raising B's
   lr with A at its CLT init blows the later blocks' A outputs up like n^1/2, as the spectral bound says: Adam's sign
   aligns Delta h with the next block's A^T u, so the spectral gain is attained.
4. *Traced LoRA GPT* (`experiments/lora_coord_check.py`: the muP-pretrained xarch bases, widths 128-1024, depth 4,
   Python-source batches of 8 x 128, AdamW at base lr 2^-8, 10 steps, 3 seeds; per-step change on a fixed probe batch;
   slopes vs log width, engine's exponent in brackets):

   | rules (base) | logits s1 / s2 / s5 / s10 | ln_f (the stream) s10 |
   |---|---|---|
   | pretrained-frozen (pretrained) | -0.66 / -0.66 / -0.68 / -0.53±.02 [-1/2] | -0.70±.02 [-1/2] |
   | pretrained-frozen, A pinned n^-1 (pretrained) | -0.66 / -0.42 / -0.24 / -0.06±.04 [0] | -0.13±.01 [0] |
   | fresh-frozen (pretrained: the xarch setting) | -0.25 / -0.29 / -0.35 / -0.19±.01 [0] | -0.25±.02 [-1/2] |
   | fresh-frozen (fresh base) | -0.35 / -0.29 / -0.27 / -0.22±.03 [0] | -0.50±.01 [-1/2] |
   | null: everything trained, muP (pretrained) | -0.17 / -0.13 / -0.12 / +0.10±.07 [0] | +0.02±.05 [0] |

   The same picture on the real model and data: with the engine's pretrained rules the logits' change per step
   shrinks like n^-1/2 (lazy, as derived); with A at n^-1 it converges to the null's slope within 10 steps. Adapter
   outputs are noisier (the null's own slopes reach -0.5 .. -0.9 for the last block's c_out adapter); no arm blows up
   within 10 steps at these widths (the fresh rules' A growth seen in 3 only appears after ~8 steps there).

**Conclusion (established for the graphs above, 3 seeds).** Upstream-first is right on the unrolled network (TP).
Inside a representative residual block it is not: the block stands for blocks 2..L, whose stream-reading inits act on
the change earlier blocks' updates made, but upstream-first fixes them at the value only the first block can afford.
With a frozen embedding (any LoRA) that makes the derivation self-consistent but lazy (logits n^-1/2); the order of
the unrolled network (block l's B before block l+1's A) gives the non-lazy rules, which equal the fully trained
adapter rules. **Proposed solver change (implemented the same day, entry above; the tables in this entry are the
previous derivation, and its experiment arms are now `tp_frozen_order`'s "upstream-first"):** maximise in
the unrolled order for representative blocks: a stream's per-step change is maximised (as a lower bound, attained by
its own-update terms) before the init scales of the ops that read it; equivalently, rank "no lazy tensor" above init
maximality. It changes nothing where the derivation is not lazy (every trained graph). For the traced LoRA it gives
the "A n^-1" column (sigma n^-1 for every A, B lr 1 / L^-1) on a pretrained base, and on a fresh-frozen base too,
whose current rules keep the logits' change O(1) only through the head's CLT init while the stack is lazy (stream
n^-1/2, measured -0.50±.01 above). Until then, `derive(init={A: n^-1})` gives those rules.

**Not established.** HyperP was not coordinate-checked; the xarch LoRA transfer runs still use the
fresh-frozen rules (`xarch_common.engine` traces without `pretrained`); free multipliers would be re-derived for a
fine-tuning graph although for a pretrained network they are part of its function (none occur in the traced models);
`rules.forward` ignores a pretrained random-init weight's grown part, so the pretrained head's init logits are reported
n^-1/2 (they are O(1)).

## 2026-10-02 — Frozen parameters

**Change.** `Param.trainable` (`Graph.freeze`; the frontend reads `requires_grad=False`). A frozen parameter has no
update variable: its scales are (sigma, no update, no grown part) in every channel, so the existing rules (unchanged)
give its effect on a change through its init part only (W·Δh, spectral / CLT, in the "local" channel). It gets no
lr / eps / wd / 1-beta (`Rule` fields None; multiplier and init kept), `GraphModel` creates it with
`requires_grad=False`, `param_groups` gives it no group, the TP limit never steps it, onset does not call it a
saddle, and provenance does not count it as trained. Frozen and zero-initialised is an error (identically zero); the
frontend leaves out a frozen bias that is exactly zero (e.g. a frozen LayerNorm's bias). Theory check: the TP limit
agrees with every order of the derivation (MLP depth 3, frozen hidden or readout matrix, SGD / Adam, 3 steps;
`tests/test_frozen.py`). Behaviour dumps: derivation unchanged; execution changes only in the traced LoRA graph.

**LoRA adapter rules** (traced `lora_gpt`, width n, depth L; before = base derived as trained). Adam, muP gauge:

| adapter | sigma before -> after | lr before -> after | eps before -> after |
|---|---|---|---|
| c_attn.A, c_fc.A | n^-1 -> n^-1/2 | n^-1 | L^-1 |
| c_proj.A, c_out.A | n^-1 | n^-1 | L^-1 |
| c_attn.B, c_fc.B | 0 | 1 | L^-1 n^-1 |
| c_proj.B, c_out.B | 0 | L^-1 -> L^-1 n^-1/2 | n^-1 -> n^-1/2 |

HyperP (`Sphere(MUON, edge=ADAM, exclude_input=True)`): the same sigmas and B rules; the sphere lr (mu - sigma) of c_attn.A / c_fc.A goes 1 -> n^-1/2, c_proj.A / c_out.A stay at 1. The base matrices, embeddings,
norm gains and head leave the optimizer entirely (they had lr 1 on the sphere before).

Why: with the embeddings and base frozen nothing upstream of the first adapter moves, so A (width -> rank) keeps its
CLT init n^-1/2 (A x = O(1), LoRA's usual init); the Adam rates A ~ n^-1, B ~ 1 are LoRA+'s. Upstream-first
maximality then caps the residual stream's change at n^-1/2 (the next block's A acts on it with spectral gain n),
which sets the residual-output B's at L^-1 n^-1/2 and lets the frozen head take its CLT init n^-1/2, so the logits
still change by O(1), through W·Δh.

**Not established / open.** Nothing was rerun: the width-1024 transfer break is
still to be re-tested with these rules (the cross-architecture experiments pick them up through the frontend). The
derivation treats the frozen base as a fresh init (its sigma maximised); the experiments load a muP-pretrained base
(head ~ n^-1 plus a grown part). Pinning the base's sigmas to the plain GPT's (`derive(init=...)`) leaves the logits
changing only by n^-1/2 (lazy): the A inits still take precedence over the head. So for a pretrained base the rules
depend on modelling its grown part (`ParamScales(sigma, None, grown)`) and on whether upstream-first is the right
order when the readout is fixed (todo).

## 2026-10-02 — Two unstated assumptions found by formalization: spread attention and a flat update spectrum

Both are found and proved in round 3 of the formalization (independently reviewed). Neither is a bug at
init; both are assumptions the rules make silently. No engine change yet.

**Softmax derivative assumes spread attention.** The rules read the softmax derivative's exponent as
v - keys for any input whose score exponent is <= 0.
- Proved (Lean `softmax_derivative`, any scores): sum dS^2 <= 1/4 sum dP^2; the worst-case gain is
  Theta(p_max (1 - p_max)), with lower bound (P_k (1 - P_k))^2 for a unit gradient on key k.
- With p_max = K^-mu (a score gap ~(1 - mu) ln K, invisible to exponents) the worst-case exponent is
  v - mu keys. For dP independent of the scores (as at init) gain^2 ~ sum P^2 / K, set by the effective
  number of keys K_eff = 1 / sum P^2.
- So the rule holds when K_eff = Theta(K): at init with Theta(1) Gaussian scores it does (constant
  e^{sigma^2/2}, measured 1.65 at sigma = 1). It under-estimates for mu < 1/2: sharp trained retrieval
  heads and attention sinks at long context are mu ~ 0 (measured slope ~ -0.5 instead of -1).
- Action: state the assumption (K_eff ~ K) explicitly; later, model K_eff (a probe-measured structural
  input, todo P2.12).

**Orthogonal (Muon) assumes a flat spectrum over the update's rank.** `calculus.Orthogonal` takes unit
singular values; the executed `orthogonalise` runs 5 Newton-Schulz steps after Frobenius normalisation.
- Proved: output singular values lie in [0.68, 1.21] once the normalised value t >= 0.0028.
- With a flat spectrum, output sigma <= 487 r^-1/2 as the rank r -> infinity, so the strict infinite-width
  exponent is -rank/2, not 0; in practice this needs r > ~4e5 (at n <= 4096 RMS output sigma is
  0.88-0.94, 1-6% below 0.68 for square Gaussian gradients).
- The practical gap is spectral decay. At n = 2048 with s_i = i^-a: a = 1 puts 75% of output singular
  values below 0.68 (RMS 0.57); a = 1.5 gives RMS 0.20 (median 0.013). So Muon's effective rank is set
  by the gradient spectrum's shape, not by min(R, fans).
- Action: record "flat spectrum over the rank" as an assumption of Orthogonal; the effective rank is a
  candidate probe-measured input, like SOAP's spread.

**SOAP's spread (note).** Exact for a rank-one gradient (separates per side). Theory gives s = 0 with fresh
paired eigenbases (distinct singular values) and s = 1 on a side with stale or generic bases; a flat
spectrum in eigh bases gives r^2 entries, not r. The measured (0.75, 0.2) is not fixed by theory: keep
`spread` structural, check each side is in [0, 1].

## 2026-10-02 — Cross-architecture validation (first results): tuned arms, lr transfer along width, and the measured duration exponent gamma

**Cross-architecture, tuned arms** (3 seeds; test loss; the tuned arms are swept per condition, lr selected on
validation).

| task | best tuned (arm) |
|---|---|
| ViT w128 d6, 3000 steps | 0.757 (hyperp) |
| ViT w512 d4 | 0.704 (hyperp) |
| ViT w64 d4 | 0.868 (hyperp) |
| ResNet w64 d8 (CIFAR-10) | 0.387 (hyperp; acc 0.869) |
| LoRA w256 d4, 1000 steps | 1.498 (sp) |
| LoRA w1024 d4 | 1.391 (sp, lr at grid edge) |

- **Established (3 seeds):** on ViT and ResNet the best tuned arm is always the sphere geometry (HyperP), which
  beats tuned SP / muP AdamW by ~0.2-0.3.
- **LoRA is the exception.** The sphere geometry itself hurts (tuned hyperp 1.593 vs sp 1.498 at w256). The frozen
  base was suspected first; later runs excluded it (2026-10-03 queue 2) and found the sphere radius / B-lr constant
  (2026-10-06).

**Cross-architecture, lr transfer along width** (val-selected; 3 seeds):
- ViT: muP drift +0.01 octaves per doubling, zero transfer regret 64->512; HyperP drift -0.28, zero
  regret; SP -0.99 (regret +0.63 at 512).
- LoRA: muP and HyperP transfer 128->512 with zero regret, then break at 1024 (muP: lr 2^-4 diverges,
  regret +1.18; HyperP +0.03). SP drifts -0.69. Same suspect: frozen base parameters.
- Caveat: LoRA w1024 SP's best lr 2^-7 is at the grid edge (2^-6.5 not run), so that baseline may be
  slightly under-tuned. (ResNet SP is bracketed: 2^-10.5 is worse on val than 2^-10.)

**Duration exponent gamma** (width 128, cosine-to-0, peak lr tuned per T on a
quarter-octave grid, quadratic peak fit on validation, T = 1000, 4000, 16000):
- seed 0: gamma = 0.421; seed 1: gamma = 0.307 (mean 0.36; 2 seeds).
- So the tuned peak lr decays slower than the engine's fixed-horizon T^-1/2. Open: whether this is the schedule
  endpoint, the Adam beta clocks or the spectrum (`docs/research/adam_clock_rule.md`); a rerun as a fixed-horizon
  sweep is todo P1.7.

## 2026-10-01 — Tensor Programs limit: the engine's exponents hold; weight reuse breaks init independence

**Tool.** `tensor_engine/tp/` trains a graph in the infinite-width limit under the engine's rules:
NETSOR-transpose Z-variables by Monte Carlo (Gaussian conditioning for W / W^T reuse, Stein regression
for Z-dot), SGD / Muon updates as finite-rank outer products, Adam entrywise (TP IVb). Values are
series in r = width ratio, so it reports for each tensor and step the leading order and its
coefficient. `tensor_engine/provenance.py` does the same bookkeeping symbolically (parities per init
source, W^T history, exact-zero dataflow). Validation only.

**The limit is right** (`experiments/tp_convergence.py`, same batch, finite = GraphModel +
EngineOptimizer). MLP, 3 steps, max relative error over tensors of the change since init:

| r | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|
| SGD | 0.10 | 0.04 | 0.018 | 0.010 |
| Adam | 0.03 | 0.05 | 0.021 | 0.005 |

Muon matches to ~1% at r = 256 once the batch's targets are distinct. With repeated targets the
limit's gradient has rank 2. At finite width the r^-1/2 logit fluctuations add two tiny singular
directions, and Newton-Schulz boosts them by ~3.44^5 ~ 490x. Finite width then converges extremely
slowly (25% off at r = 256): Muon's update is not continuous at rank-deficient G.

**Engine vs TP** (`experiments/tp_engine_check.py`: 17 graphs x SGD / Adam / Muon, 3 steps;
forward / per-step change / gradient for every tensor, update size for every parameter; ~150-290
checks per run). Everything agrees, except:

- **Tied embeddings: init logits are O(1), not n^-1/2.** The transposed embedding acts on a stream
  holding its own column: an LLN sum, E[w_tok h] != 0, where the engine assumes a CLT sum. Measured:
  2.27 in the limit; finite width 6.1, 3.6, 2.8, 2.5 at r = 1, 4, 16, 64.
- **Shared query/key projection with growing head_dim: scores at init are O(1)** (1.59), not n^-1/2.
  E[q k] = E[a a'] != 0. The engine treats only `contract(a, a)` as coherent.
- **A wrong rule follows under unit scaling.** Requiring unit logits (tied) or unit scores (shared
  QK), the engine derives an n^-1/2 head / score multiplier from the CLT assumption. The quantity
  then grows like n^1/2: finite-width RMS 6.1 / 8.6 / 16.3 / 32.0 (logits), 2.0 / 3.3 / 6.0 / 11.6
  (scores) at r = 1 / 4 / 16 / 64. The default maximal-update rules are unaffected: there the LLN
  bound gives the same 1/n factor.
  **Resolved (2026-10-01, formal verification round 2):** the engine now derives init coherence from the
  graph (`rules.Assumptions.init_coherent` defaults to `provenance.init_coherence`); a coherent linear use
  reads `claims.LINEAR_INIT_COHERENT` (E[y] = k c n s², proved), a coherent contract reads
  `CONTRACT_SELF_DIAGONAL` (extended to E[a b] = ρ). Only change in the derivation dump: the tied head's init
  logits n^-1/2 → 1 (`deep_modern_tied_pos`, 5 lines). TP agreement: transformer_tied 183/183 (SGD, Adam),
  tied_unit_logits no longer blows up (183/183), shared-QK scores agree (145/156 SGD, rest noise).
- **Muon: hidden update entries are n^-1 in the limit, not n^-1/2.** At fixed batch x positions the
  update has rank B*P (the "flat" structure assumes rank ~ n). The learning rates and actions are the
  same. `Chain(Orthogonal(rank="one"))` agrees with the limit everywhere (MLP 71/71, transformer
  131/131). The default "flat" describes the B*P >> n regime, which TP's limit cannot test.
  Round 2: `Orthogonal(rank=...)` now takes a cap R (a Mono), the rank min(R, fan_in, fan_out) entering
  `flat_update_action` (any-rank identity proved); the default stays R ≥ every fan (dump unchanged);
  `Orthogonal(rank=Mono())` agrees with the limit everywhere.
- **Degenerate first steps are exact zeros, then the engine's order:**
  - zero-init readout: hidden features and their updates from step 2;
  - zero-init W_o: W_q / W_k / W_v / ln_attn from step 2;
  - a learned logit scale: from step 2 (its gradient sum g * logits vanishes with the init logits).

**Depth at infinite width** (`experiments/tp_depth.py`, SGD, engine-derived L^-1 multiplier): every
per-step change after 2 steps flattens to a constant (residual stream 0.3454 at L = 32, 0.3447 at
L = 64), as the engine's L^0 says. This is a short-horizon check: 2 steps.

**Derived alignment** (`experiments/tp_alignment.py`). Update alignment derived from provenance is
"aligned" for every matrix, optimizer and graph in the zoo, because each use's current input is
correlated with its own past inputs. That includes looped weights, tied encoder/decoder and
cross-attention. `delta_propagation` (spectral) and `activation_alignment` (aligned) are derived
equal to the defaults everywhere. The configured defaults that are wrong are the *init* coherence
cases above, and Muon's rank regime.

Not established:
- fluctuation (r^-1/2) corrections after init are not computed;
- depth only up to L = 64 at two steps;
- the B*P >~ n regime (Adam's P_eff dilution, Muon's flat rank) is outside TP's limit.

## 2026-10-01 — Generality refactor: fixes (executors)

Code removed in 3171719 and 6568648 (maintenance pass, 2026-10-04: `torch_precond.ChainOptimizer`); restore with
`git show 3171719^:tensor_engine/torch_precond.py`, `git show 6568648^:tensor_engine/torch_precond.py`.

Behaviour changes made while moving execution knowledge into per-transform / per-primitive registries
(`calculus.executed_transforms`, ...). Each is its own commit; the execution golden
(`tests/golden/execution.txt`) moved only where stated.

- **ChainOptimizer's Muon now uses the engine's eps.** `torch_precond.chain_direction("muon")` called
  `orthogonalise` with its default eps 1e-7 instead of the group's eps, which `EngineOptimizer` passes
  (the `Orthogonal.eps` rule: eps damps the normalisation by ||G||_F and scales with the gradient). With
  one executor per transform the two paths now share the step, so ChainOptimizer runs the rule the
  engine derived. Affects only runs with ChainOptimizer(kind="muon") (`experiments/calculus_transfer.py`,
  `update_gain.py`); at their gradient sizes eps is negligible against ||G||_F unless the derived eps
  is large.
- **A stream's block count follows its own depth axis.** GraphModel's Shape.blocks ignored a stream's
  declared depth monomial and scaled every stream by ratios["depth"], so graphs whose streams grow along
  other axes (HDiT's depth_outer and depth_mid, multi-stack traces with stacks={...: axis}) were
  executed with the wrong number of blocks (always the base depth unless the axis was literally
  "depth"). Blocks now follow the stream's own depth Mono. No derivation changed; only executed models
  of graphs with non-"depth" depth axes (none of the existing experiments) are affected.

- **nGPT's normalised residual renormalises over all stream feature dims.** GraphModel's nGPT residual
  renormalised only over the stream's last feature dim, so a stream with several feature dims (e.g.
  (heads, head_dim)) was kept at unit RMS per row instead of per position vector, which is not the
  hypersphere the engine's normalised-residual rule (unit RMS over the whole stream vector) describes.
  It now normalises over all of the stream's feature dims. Only executed models with multi-dim
  normalised streams change (none in the existing experiments); derivations are unaffected.

- **Graph inputs declare their encoding.** GraphModel treated every graph input as one-hot token ids
  (base gain 1, prediction "selects one column", input correlation 1/size) and recognised a position
  index only by the input's name. Inputs now declare an encoding: one_hot, position_index or dense. Two
  corrections follow: a dense input (Fourier features, image patches) gets the CLT base gain 1/sqrt(base
  fan-in) instead of 1 (it would otherwise start at RMS sqrt(fan-in)), and a position-index input has
  cross-position correlation 0 instead of 1/ctx, since different positions never share an index; the
  latter lowers the predicted rho downstream (e.g. 0.047 -> 0.016 after the embedding sum at ctx=16) and
  the unit-scaling attention constants that depend on it. Dense inputs are assumed unit-RMS, independent
  and zero-mean across positions (an approximation for images). Derivations are unaffected.

- **A traced bias is zero-initialised only if the module's bias is zero.** The frontend declared every
  traced bias zero-init (Graph.bias's default) although nn.Linear / nn.Conv biases start uniform; it now
  passes the recorded init (another agent's edit, committed during the refactor's integration).

- **Softmax declares its mask.** The executor hard-wired causal attention: GraphModel always ran a
  causal softmax, the unit-scaling attention constants (constants.attend_out) assumed query t averages t
  + 1 keys, and the frontend ignored is_causal, so non-causal models (HDiT, ViT) were executed and
  predicted as causal. The softmax op now carries its mask; unmasked attention is executed over every
  key and its init RMS / correlation predicted with every query averaging all T keys (same i.i.d.-score
  approximation). The engine's exponent rules do not depend on the mask (both average Theta(T) keys for
  a typical query). The Lean claims and differential tests still cover only the causal softmax.

- **Frozen parameters get no optimizer group.** Parameter groups included frozen parameters
  (requires_grad=False); they now get no group. The engine itself has no notion of a frozen parameter: a frozen weight is still derived
  as if it were trained (its update contributes to the derived activation changes and hence to the other
  parameters' rules), which is wrong for LoRA bases. Theory registry: derivations should accept a set of
  frozen parameters whose updates are zero.

- **A bias declared random starts random.** GraphModel initialised every bias at zero, even when the
  graph declares it random (Graph.bias(zero_init=False)); the derivation then described a different
  network from the one executed (e.g. tests.models.mlp(zero_bias=False) with zero-init weights ran as an
  exact zero-init saddle). A bias declared random now starts Gaussian at the rule's init std (base
  constant 1); zero_init=True stays zero. Found by the formalization lead's workers.

- **Literal scalars are read from every traced build.** The PyTorch frontend traced python scalars from
  the base-width build only, so any multiplier the model code computes from its configuration (1 / width
  output scales, LoRA's alpha / r, an explicit attention scale=1/head_dim) lost its width or rank
  dependence and was derived as a fixed constant; the derived rules for the surrounding parameters then
  compensated for a multiplier that does not exist at the base shape's ratio. Literals are now read per
  build, so such multipliers carry their exponents (log of the value ratio over the size ratio, as for
  every other traced size). No dumped or experiment model was affected (the xarch LoRA keeps alpha / r =
  1). Separately, c / x was traced as a scale by 1 / c; it is now rejected.

- **Added constants are offsets recording their value; no magnitude threshold.** The frontend decided
  whether an added constant mattered by a magic magnitude threshold (|c| >= 1e-3: an O(1) offset;
  smaller: dropped), and dropped added fixed tables (buffers) entirely. Both are now offsets (output
  scale max(x, 1)), which is what the engine's exponent model says of any fixed nonzero constant; an eps
  is therefore conservative: it makes a tensor that would shrink with width count as O(1) after the add,
  which is right asymptotically and only matters where the tensor really is below the eps. No traced
  test or experiment model adds an eps or a buffer, so no derived rule moved; the recorded value / table
  makes offsets executable later (they are not executed yet).

- **sin is a bounded activation, cos a shifted sin, log refused.** The frontend treated cos, sin and log
  as identities, which is right at the exponent level only for sin of an O(1) input; cos of a small
  input is ~1 (not ~input) and log has no scale rule at all. sin is now a bounded-input activation, cos
  is traced exactly as sin(x + pi/2) (an offset then sin) so its output is O(1) whatever the input's
  scale, and log is refused. HDiT's Fourier features (cos / sin of a fixed random projection of the
  noise level, a dense O(1) input) keep their rules. Approximation: sin has no Lean claim of its own
  (like GELU); its bounds are stated in activations.py, and the bounded-input forward [x] assumes an
  O(1) input (a large input makes sin non-monotone, which the O(1)-input requirement excludes).

- **BatchNorm is traced as a norm with batch statistics.** BatchNorm2d was traced as a per-position
  feature norm. At the exponent level that is equivalent (output O(1) times the gain, input-scale
  invariant, gradient g * gain / x, relative change passed on) because the batch and positions BN
  averages over do not scale; the norm op now records that BatchNorm's statistics are per channel over
  batch x positions, so an executor cannot mistake it for a feature norm, and eval-mode BatchNorm is
  refused. Approximations, shared with LayerNorm traced as an RMS norm: centring is ignored (the input's
  mean is assumed no larger than its fluctuation), and BN's coupling of samples within a batch is not
  modelled beyond its scale.

- **A traced softmax is unmasked; masks added to scores are refused.** Hand-written attention (F.softmax
  of q k^T) was traced as causal attention whatever the code did, and an additive mask buffer was
  dropped, so a bidirectional model was predicted and executed as causal and a masked one silently lost
  its mask. The exponent rules do not depend on the mask (a typical query averages Theta(T) keys either
  way); the executor's softmax and the unit-scaling attention constants (constants.attend_out) do. A
  traced softmax is now unmasked, as traced; masks the frontend cannot represent (added tables,
  masked_fill) are refused rather than dropped.

- **Position ids keep their encoding through indexing.** Position ids reshaped before their embedding
  (arange(T)[None, :], common in GPT-2 style code) were traced as one-hot token ids, so the executor
  would have built the position table's input from the token ids and predicted its correlation across
  positions as that of random tokens (1 / vocab instead of 0). The derived exponents are unaffected
  (both encodings select one weight column), but the executed and predicted model was wrong. Values now
  keep their kind and encoding through ops that only relabel axes, and unsqueeze / expand of ids are
  supported.

- **Pooling and position means require a fixed pooled count.** The frontend treated every average / max
  pool and position mean as exactly scale-preserving. That holds on exponents only for a fixed pooled
  count; when the pooled positions grow with a scaling axis (an image or sequence resized with the
  model) the average shrinks like k^-1/2 for independent entries but not at all for entries sharing a
  mean, so the exponent depends on the inputs' cross-position correlation, which the engine does not
  derive. Such graphs are now refused rather than silently given the identity rule; models at a fixed
  resolution are unchanged.

- **flatten merges position axes.** The frontend could not trace the standard ViT patch-embedding code
  (flatten(2) of the H x W position grid) and silently mis-traced flatten with an end_dim. Flattening
  only positions is now one position axis (positions are implicit, so no engine op), and flatten merges
  exactly the axes asked for. No rule changes for already-traceable models.

- **A parameter added directly is a position table or a bias.** A learned position table or offset added
  as a raw nn.Parameter (the usual ViT code) could not be traced. It is now the same engine graph as the
  equivalent nn.Embedding of position ids (or a bias when it is constant along positions), so it gets
  the same rules; derived from the parameter's shape and broadcasting, not from its name. Caveat: its
  stored shape has size-1 leading axes that the executor's matrix views (out_ndim) do not yet skip.

- **Concatenation along positions; a CLS token is an embedding of one id.** CLS tokens could not be
  traced. A learned vector concatenated before the positions is now exactly an embedding of a constant
  id, and concatenation along positions keeps the features (output scale the max of the parts', each
  part's gradient its own positions'). Approximation: the engine's positions are typical and implicit,
  so the CLS position is treated like any other position (its own scale and update are those of a one-
  hot embedding); the executor has no "constant id" encoding yet (a one_hot input of size 1 built from
  token ids fails loudly rather than running), and concat is not executed (as before).

- **Token mixing raises.** The engine cannot derive rules for a learned linear map over positions (MLP-
  Mixer token mixing, a learned (T, T) mixing matrix): positions are implicit in the IR and sequence
  length is not a width-like dim of a weight. The frontend now says so instead of failing with a
  misleading or internal error. A token-mixing primitive (fan-in T, scaling with the seq axis) is future
  work.

- **Depth stacks found by building at two depths.** Depth scaling of a traced model no longer needs its
  residual stacks declared by module prefix: building it at one and two blocks per depth axis shows
  which parameters repeat, and those blocks become the residual stacks (GPT and HDiT give exactly the
  hand-declared graphs and rules). The stream detection inside a stack is unchanged (the first residual
  add whose other operand is computed outside the stack), so a stack whose blocks do not add into a
  residual stream still raises.

- **Review caveats on the frontend fixes (open).** (1) An added eps is an offset, and the offset rule
  (forward max(x, 1)) makes it dominate a shrinking tensor: head(fc2(...) * (1/w) + 1e-6) now derives
  the same head rules as + 1 (init n^-1/2, lr n^-1) instead of those of + 0. Asymptotically right, but
  the crossover width (~1e5-1e6 here) is far beyond practical widths; the engine should report such a
  constant's effect as depending on an O(1) constant (crossover from the recorded value) rather than
  choose silently. (2) cos traced as sin(x + pi/2) is exact in value, but for an input that shrinks with
  width its change and gradient are ~x dx and ~x g, below the rules' dx and g bounds (conservative, not
  unstable), and quadrature on the recorded sin node would give cos the wrong constants if offsets were
  ever predicted. (3) A learned (T, T) attention bias added to scores is traced as a position table; a
  fixed one is refused; neither is tested. (4) Activation properties are still also keyed by name in
  rules.py (act forward dispatch), provenance.py and tp/program.py (ODD_ACTS, ZERO_AT_ZERO, ACT_DEGREE),
  which do not list sin.

- **Executor rope over any number of feature dims; batch-statistics norms refused.** The executor's rope
  computed its 'lead' dims as always 1, so rope over a single feature dim raised and over three or more
  feature dims rotated with wrongly broadcast angles (two feature dims, the dumped and tested case, were
  right by luck); fixed and tested for 1-3 dims. A norm with batch statistics (BatchNorm) is now refused
  by the executor rather than executed as a feature norm.

- **Literal scalars must be power laws; pairwise position tables refused.** Literal scalars read per
  build are now accepted only as power laws of the sizes (the fitted rational exponent must reproduce
  the measured ratio; a log(width) factor used to become n^(4/15) silently) and only their sign must be
  constant (-1/width was refused). A learned table over pairs of positions (an attention bias added to
  scores) is refused as unmodelled instead of being traced as a position-id embedding.

- **Extra leading size-1 stored dims are not optimizer rows.** A parameter stored with extra leading
  size-1 dims (a (1, positions, d) position table added directly, now traced) was viewed by the
  optimizer as a (1, positions x d) matrix, so Muon orthogonalised and per-row spheres normalised the
  wrong matrix; the extra size-1 leading dims are now skipped when forming the optimizer's rows. Adam-
  like elementwise steps were unaffected.

## 2026-10-01 — Formal verification round 2: rule fixes, rule findings, L3 / L4 results

**Rule fixes (behaviour changes, decided before this round).**
- Gain / lerp deltas now carry the second-order terms of their exact product identities (`gain_delta`:
  grown + dx; `lerp_delta`: grown + db, grown + da). Only the learned logit scale changes: its input (μP logits)
  is n^-1/2 at init but changes by Θ(1), so the old first-order terms allowed a step n^1/2 of a gain of size 1;
  its lr goes n^1/2 → 1 in `deep_transformer(logit_scale=True)` (pre-norm and normalized stream, every
  optimizer). A short CPU run (memorisation task, d_model 32 × ratios 1-8) could not separate the two rules at
  small base lr (the second-order term is suppressed by lr²); at base lr 0.1 the logit scale drifts further under
  the old rule (|s| 2.2 vs 1.45 at ratio 8). Weak evidence; the identity is exact.
- Concat reads the exact size-weighted mean square (a fixed-size part at scale N next to a width part at scale 1
  gives N^1/2, measured, not N). No dump graph has unequal parts, so nothing changed there.

**Round-1 findings assessed (no rule change; stated assumptions / stronger claims).** Scripts were in the
session scratchpad (`findings2/`); loose checks are in `tests/test_rule_findings.py`.
- Softmax derivative −keys: proved two-sided for any score range ≤ 2M (weights in [e^-2M, e^2M]/K). One row,
  slope of RMS(Jv)/RMS(v) over K = 64..4096 (rule −1): constant scores −1.00; uniform [−1, 1] −1.00; uniform
  [−3, 3] −1.00; Gaussian σ = 1 about −0.95 (seed-dependent, −0.8 to −1.05), σ = 2 about −0.8 (−0.5 to −0.95);
  one key at +ln K: −0.49 (v random), −0.05 (v on the top key). Sharp attention (score range ~ c ln K) is outside
  the rule; Gaussian O(1) scores are right only up to K^o(1).
- Contract backward at init with β < 1: the β reading is exact for repeated content (slope −0.25 at β = ½),
  over-estimates a part constant over the keys (annihilated: rows of the softmax derivative sum to 0) and
  queries' gradients independent across positions (db: −0.45 vs −¼), and misses a T-independent part of
  relative size n^-1/2 when keys and values share their input (slope about −0.1 to −0.2 vs −½ at β = 1,
  d_model 32-64). The training (aligned) reading bounds all of them.
- Norm backward: exact mean(dx²) = (1 − cos²(u, x)·r(2 − r))·mean(u²)/(ms + ε), r = ms/(ms + ε). Radial share
  measured in a 2-layer qk-norm transformer (d_model 32→256, engine Adam lrs, up to 1000 steps): ≤ 0.2 for every
  norm, flat or decreasing in width (init ~1/n). The rule's bound is exact in exponent there.

**L3 / L4 results worth knowing.**
- `transpose_reuse_action`: W acting on a change built through its own transpose, dx = Wᵀdy, has ms gain
  max(fi − fo/2, fi/2): exactly the engine's 'spectral' `propagation_gain`, so that rule is attained (not only an
  upper bound) by the backprop-correlated change. Any iid L⁴ law: Σ E z² = k⁴m((m + p − 2)s⁴ + μ4)|dy|².
- After one SGD step layer 2's weights and layer 1's output are provably correlated:
  E[W2_ij h'_j] = −η1k1²k2|x|²s²dy_i ≠ 0 — the point where the init independence (and the CLT reading) stops.
- MLP backward at init: the per-op CLT lemma does not apply at layer 1 (a weight column is not independent of
  the relu mask); the exact second moment still holds by row symmetry (E[W² 1[h > 0]] = s²/2).
- Tensor Programs in Lean (docs/formalization.md, L4): GP limit of an MLP at init; NETSOR with matrix reuse (exact
  finite-n resampling + limit, Yang's kernel); NETSOR⊤ for one forward + one backward pass with the Ż term and Stein's
  identification b* = E ∂x̃/∂Ẑ; gradient independence holds iff every b* = 0 (fails for a loss ½‖h‖²: b* = σ);
  general NETSOR⊤ exact resampling. The stage-2 master theorem needs a nondegeneracy hypothesis of the proof (Yang's
  pseudo-Lipschitz theorem needs none); it fails for repeated inputs, where the stated limit still holds numerically.

**More findings of the round (evidence in the tests named).**
- **Sphere steps can ascend at step 1.** With the retraction to a fixed radius, the first-order change is
  −⟨P_T G, u⟩; SGD descends, but sign / Adam / Lion / Muon steps can increase the loss (W = diag(1, ½),
  G = diag(1, 1/10): ⟨P_T G, u⟩ = −4/25), proved (`pairing.sphere_step_no_pairing`) and reproduced with the real
  `EngineOptimizer(sphere=True)`. Descent pairing holds only for unconstrained parameters.
- **Init coherence under weight reuse** is now derived from the graph (above); a decision through a fresh random matrix
  (embed → W → gelu → tied head) is correctly CLT: the Gaussian part of W x is a leaf of W's family. The TP limit
  calculator had the same parity gap (it reported Monte Carlo noise as r^0) and re-applied a linear op's free
  multiplier to its init fluctuation at every step; both fixed.
- **Exact zero-init saddles** (two consecutive zero matrices with zero biases, relu with zero W_in and biases, W_v and
  W_o both zero, ...) are now rejected by `derive` (`onset.DegenerateInit`); the frontend counted every traced bias as
  zero-init (fixed); `GraphModel` zero-initialises every bias even when the graph says random (executor, reported).
- **Rule soundness:** the norm delta took a componentwise min of power laws (under-estimates on rays where both axes
  grow; never triggered), lerp backward to the start ignored σ > 0, the Muon rank cap was not mapped on coupled
  directions (wrong gradient / eps when R is on its own axis): all fixed with unchanged dump.
- **Quadrature:** `constants.act_rms` / `gaussian_mean` are inaccurate for input RMS ≳ 4 (Gauss–Hermite misses kinks at
  scale 1/r: tanh² at r = 10 above its proved upper bound); unused there today (todo).
- **Muon rank (R1):** at one sample the update entries are n^-1, not n^-1/2 (the action is unchanged); a coefficient
  certificate uses `Orthogonal(rank="one")`.

## 2026-10-01 — Hardening: conformance tests, fixes they found, Lean proofs

**Conformance harness** (`tensor_engine/validate.py`, `tests/test_conformance.py`). For every tensor
and parameter, the measured log-log slope of forward RMS, loss gradient, stored-parameter gradient and
per-step change (one optimizer step with the engine's rules) is compared with the engine's exponent:
- MLP over 16x width: all 27 checks within 0.15 for Adam, SGD and Muon.
- Modern transformer over 8x width: within 0.3 (Adam, Muon).
- Modern transformer over 8x depth: within 0.25.
- Attention over 16x sequence length: q / k / v gradients bracketed by the engine's init- and
  training-scale values.
- Explained deviations are listed in the tests with reasons:
  - small-width approach of the head's change;
  - incoherent propagated depth changes;
  - causal-attention log corrections;
  - parameter gradients summing over positions (audit item 11).

**What it found:**
- **Attention backward** (audit item 1, fixed): dq, dk sum over keys. Measured flat in T; the engine
  said T^-1.
- **One-hot input base constant (executor bug, fixed).** `GraphModel` gave embeddings the dense
  1/sqrt(fan-in) constant, so the embedding RMS was 1/sqrt(V): 1/16 at V = 256 in **every experiment
  before this commit**. The depth check failed because the tiny stream let the 1/L branches dominate.
  Results recorded before commit dc7c72e ran with this small embedding. It may matter for the
  "near-zero embedding init" finding.
- **Biases.** The engine treated bias init as unit while the executor zeroed them. Biases are now
  zero-init in the graph by default.
- **Batch/duration rules** now come from the optimizer calculus per parameter (audit item 3):
  - Adafactor and Shampoo eps ~ B^-1;
  - Shampoo^2 lr ~ D^-1/2 with no batch factor (it crashed before).
- **Sphere eps** (audit item 4): normalised sphere steps now have the eps of the damping inside their
  direction.
- **Execution follows the descriptor:**
  - Shampoo^2 ran with Shampoo's exponents;
  - Lion's vectors ran Adam;
  - Muon's eps was a hardcoded 1e-7.

**Formal verification** (`formal/`, Lean 4.34.1 + Mathlib v4.34.1):
- `tensor_engine/claims/` (then one module, `claims.py`; now a package) is the single source. The rules compute their gains from each claim's
  coefficients, and the Lean statements are generated from the same coefficients.
- Proved without sorry (axioms: propext, Classical.choice, Quot.sound only):
  - the mean-plus-noise sum identity E[(sum (m + xi_j))^2] = K^2 m^2 + K s^2, behind every
    `sum_gains`;
  - the linear map at init, E[(sum W_j x_j)^2] = s^2 sum x_j^2;
  - the aligned-update action;
  - each one's exponent reading.
- Changing a coefficient in Python breaks the proof (checked).
- `torch_ops.py` now holds every primitive's executed computation as pure functions (bit-identical
  to before), so a Lean-vs-torch differential test can target the executed code.

## 2026-10-01 — Audit: mistakes in the theory and confounds in recent findings

An independent read-only audit of the theory, plus a generalization review. Each item is either
fixed in code (later commits, with tests) or marked inline in the entries below. Item numbers are cited elsewhere and kept.

**Derivation bugs (engine).**
1. Attention-score backward (`rules.backward`, kind "contract") dropped the sum over positions.
   - dq_i = sum_j dS_ij k_j sums over T keys, and the rule added no gain for it.
   - The engine gave dq ~ T^-1; measured at init, T^-1/2 (CPU check: 0.0153 / 0.0079 / 0.0039 at
     T = 64 / 256 / 1024).
   - So SGD lr for W_q / W_k came out ~ seq (should be at most seq^1/2), and Adam eps was too small.
2. Gradients used an activation's init scale even where the engine's own delta says the activation
   grows (W_o's input on the seq axis: forward seq^-1/2, delta 1). This contradicts
   `gradient_scale="training"`.
3. The batch/duration rules (`sde.schedule`) add one eps factor, B^-1/2, to every normalising
   optimizer. That is wrong when the damping sits on g^2:
   - Adafactor and Shampoo eps should go as B^-1;
   - Shampoo^2 (update ~ 1/g) was treated as SGD, and crashed.
4. `Sphere.eps` returned no rule for normalised sphere steps. Adam's sqrt(v) + eps inside AdamH still
   needs one. All sphere experiments used eps = 1e-12, so the engine's eps exponents are untested
   there. Shampoo's "eps in eigenvalue units transfers" (calculus entry) is likewise untested: no eps
   ablation was run.

**Measurement confounds (findings of 2026-10-01).**
10. **Depth.** c^2 ~ 0.5 is a one-step measurement. The 5-step table implies
    c^2 = (coherence^2 - 1)/L ~ 0.15 / 0.28 / 0.37 at 4 / 16 / 64 blocks. The conclusion (own
    updates coherent, sum flat in L under alpha = 1) stands.
11. Questionable, to state or fix:
    - On the positions axis, gradient entries carry no 1/sqrt(P_eff) averaging. The engine's eps
      grows with P_eff, and this overlaps the SDE B^-1/2 without being reconciled.

**Checked and sound:**
- width rules: muP SGD/Adam, u-muP gauge, Muon sqrt(fo/fi), CompleteP depth alpha = 1, Complete(d)P
  width eps, ln_f eps ~ 1/n;
- `sum_gains`, the sign-update coherence law, propagation_gain, the norm / softmax / attend rules;
- the calculus width exponents (Kronecker, Rotated incl. spread, Grafted, Orthogonal);
- the SDE batch exponents;
- the envelope solver's fallback.

**Process change** (CLAUDE.md "Experiment protocol"):
- every rule has a numerical conformance test;
- every statistic is calibrated against its null at the operating point;
- detectors must be shown able to fire at different times;
- constants are selected on held-out data;
- baselines are tuned per condition;
- three seeds before a claim.

## 2026-10-01 — SOAP's drift explained by a measured spread; the derived rule transfers

**Calculus.** `Rotated(spread=s)` or `spread=(s_left, s_right)`. With full-rank EMA statistics a
step's rotated gradient is not one coordinate. On each rotated side its mass spreads over fan^s
coordinates. Adam makes each of them O(1), and rotations keep the Frobenius norm. So the entries move
(1 - s) of the way from the rank-one value to Adam's O(1):
- s = 0 is Qiu et al.'s rule (hidden lr constant);
- s = 1 is exactly Adam's rules (tested);
- in between, the hidden lr is n^-(s_left + s_right)/2.
The theory does not fix s. It is a structural input, like P_eff.

**Measured spread** (`experiments/soap_spectrum.py`; SOAP with Adam's rules, near-optimal at every
width, 300 steps). Participation ratio of the current gradient's energy over SOAP's eigenbases,
geometric mean over hidden matrices:

| quantity | 128 | 256 | 512 | exponent |
|---|---:|---:|---:|---:|
| gradient energy over L's eigenbasis (output side) | 26 | 52 | 74 | +0.75 |
| gradient energy over R's eigenbasis (input side) | 4.7 | 6.1 | 6.3 | +0.20 |
| eigenvalue participation of L | 30 | 39 | 56 | +0.46 |
| eigenvalue participation of R | 5.6 | 5.5 | 5.4 | -0.02 |

- Backward signals spread over more directions as width grows; layer inputs stay concentrated in a
  handful of directions.
- Predicted hidden lr: n^-(0.75 + 0.20)/2 = n^-0.48.

**Independent check: logit change per unit lr** (`experiments/update_gain.py`). After 300 steps,
the next update per unit base lr (a dry run, state restored); its linear logit change vs width.
With correct rules it is width-independent, and its slope predicts the drift without a sweep:

| rules | gain slope per octave | predicted drift 128->512 | measured drift |
|---|---:|---:|---:|
| Adam | -0.14 | +0.3 | 0.0 |
| Muon | -0.20 | +0.4 | -0.2 |
| Shampoo | +0.03 | -0.05 | 0.0 |
| Lion | +0.22 | -0.4 | -0.3 |
| SOAP with Adam's rules | -0.41 | +0.8 | +0.6 |
| SOAP with its own rules | -0.28 | +0.6 | **-1.3** |

- Within ~0.5 octave when the rules are near-correct.
- It fails for SOAP's own rules: width 512 then trains 1.3 octaves too hot, a different, self-limited
  state. **The probe is only trustworthy near the optimum.**
- Under Adam's rules the hidden-matrix gain falls 0.48 per octave, so the gain-flat hidden lr is
  n^-0.52. This agrees with the spread measurement.

**Not basis staleness.** With the eigenbases refreshed every step (`--precondition-every 1`) the drift
remains: 2^-8.00 -> 2^-9.62. Losses improve (1.079 / 0.949 vs 1.088 / 0.964).

**Validation** (`calculus_transfer --optimizers soap@soap_measured`: SOAP with the engine's rules for
spread (3/4, 1/5); 1000 steps; 1-octave grid):

| rules | best lr 128 -> 512 | drift | best loss 512 |
|---|---|---:|---:|
| rank-one (Qiu et al.) | 2^-8.02 -> 2^-9.3 | -1.3 | 0.964 |
| Adam's (dense) | 2^-7.24 -> 2^-6.65 | +0.6 | 0.968 |
| **measured spread** | 2^-7.68 -> 2^-8.04 | **-0.36** | **0.962** |

The residual -0.36 matches the bracket: the sweeps put the effective exponent at ~0.65, vs 0.48 here.
**Established:** SOAP's drift is the rotated gradient's spread, a measurable structural input.
Feeding it to the calculus gives a rule that transfers to within ~1/3 octave over 4x width.
**Not established:** a theory that predicts the spread exponents from the architecture or data.

## 2026-10-01 — Calculus-derived rules transfer in training: Adam, Muon, Shampoo, Lion; SOAP drifts

Code removed in 3171719 (maintenance pass, 2026-10-04); restore with `git show 3171719^:tensor_engine/torch_precond.py`.
(`torch_precond.ChainOptimizer`. `experiments/calculus_transfer.py` and `update_gain.py` now run `EngineOptimizer` on free (`sphere=False`) groups, step for step identical to ChainOptimizer, verified before the deletion.)

`experiments/calculus_transfer.py`. Setup:
- each optimizer is a `calculus.Chain`; the engine derives per-layer lr and eps exponents;
  `torch_precond.ChainOptimizer` runs it;
- modern transformer, TinyStories bytes, 1000 steps, 1 seed;
- global base lr grid 2^-13..2^-1 in 2-octave steps, fitted optima.

| optimizer | fitted best lr, 128 -> 512 | drift | best loss 128 / 512 |
|---|---|---:|---|
| Adam | 2^-6.68 -> 2^-6.66 | 0.0 | 1.163 / 1.020 |
| Muon | 2^-5.54 -> 2^-5.73 | -0.2 | 1.111 / 0.976 |
| Shampoo (1/4, 1/4) | 2^-6.28 -> 2^-6.31 | 0.0 | 1.154 / 1.029 |
| SOAP (two-sided) | 2^-7.53 -> 2^-8.15 | -0.6 | 1.092 / **0.964** |
| Lion | 2^-8.49 -> 2^-9.54 | -1.0 | 1.224 / 1.061 |

- The engine's Shampoo rules, including damping in eigenvalue units, transfer exactly, as do
  Adam's and Muon's.
- **Finer grids** (1-octave steps):
  - Lion 2^-9.66 -> 2^-9.95 (drift -0.3). It transfers; the coarse-grid -1.0 was a grid artifact.
  - SOAP 2^-8.02 -> ~2^-9.3 (drift -1.3; the 512 optimum is near the grid's low edge, flat between
    2^-10 and 2^-9).
- SOAP's drift is real, as Qiu et al. report (its coordinate check fails; they point to dense
  eigenbasis updates). The stable-rank knob does not explain it: plain lr exponents are the same for
  rank one and full rank. The effective exponent is ~n^-0.6 beyond the derived rule.
- **Mechanism, bracketed.** With full-rank EMA statistics, a single step's rotated gradient is not one
  entry (rank-one model) but spread out. Adam makes the spread entries O(1) and rotations keep the
  Frobenius norm, so in the fully dense limit SOAP has Adam's entries and rules (hidden lr ~ 1/n).
  Running SOAP with Adam's rules (`calculus_transfer --optimizers soap@adam`) gives 2^-7.24 -> 2^-6.65
  (drift +0.6, overshooting the other way), best loss 0.968 (vs 0.964).
- So SOAP sits ~65% of the way from the rank-one rule to the dense rule (effective hidden lr
  ~ n^-0.65). The fix belongs in the calculus: an envelope over a stable-rank axis, as P_eff does for
  Adam's coherence.

## 2026-10-01 — Optimizer calculus: any preconditioner's rules from its gradient transform

Code removed in 3171719 (maintenance pass, 2026-10-04); restore with `git show 3171719^:tensor_engine/torch_precond.py`.
(`torch_precond.ChainOptimizer`, mentioned below, was removed; `EngineOptimizer` on free groups runs the same transforms.)

`tensor_engine/calculus.py`. An optimizer is a transform Q of the gradient. For the rank-one-like
gradient of a step (G = delta x^T, entry scale g; Qiu et al. 2025), each primitive gives:
- the entry scale of Q(G), so lr = stored update size - entry;
- the scale its damping is added to;
- the structure of its action.

The primitives:
- `Identity` (SGD);
- `Elementwise` (Adam, sign, Lion, Adafactor with damping on g^2);
- `Orthogonal` (Muon);
- `Kronecker(e_L, e_R, block)` (Shampoo, eigenvalue lambda = ||G||_F^2);
- `Rotated(left, right, block)` (SOAP).

`Chain(transform)` is an engine optimizer. Vectors use SGD under SGD and Adam otherwise.

**Established** (`tests/test_calculus.py`):
- `Chain` reproduces the hand-written SGD / Adam / Muon learning rates exactly on the MLP and the
  deep transformer.
- The engine derives Qiu et al.'s Table 1 (width, lr and eps) for SGD, Adam, Lion, Muon, Shampoo,
  Shampoo^2, SOAP (two-sided and left-only) and Adafactor.
- It derives their blocked Shampoo / SOAP formulas (fixed blocks: Shampoo -> Adam's 1/d_in;
  Shampoo^2 -> 1/(d_in d_out)).
- It derives their depth rules: Adam, Muon and SOAP lr have no L factor with eps ~ 1/L; Shampoo eps
  ~ 1/L^2; Shampoo^2 lr ~ 1/L. The depth rules come from the engine's own gradient scales inside
  alpha = 1 blocks.

New relative to the hand-written Muon: its Frobenius-normalisation damping is derived,
eps ~ sqrt(d_in/d_out) / L. Grafting (`Grafted(norm, direction)`) matches their Table 1 too. Torch execution: `torch_precond.ChainOptimizer`
(Lion, Shampoo, SOAP, Muon, Adam, SGD).

**Stable rank is a knob, and it matters on the sphere.** With a rank-one update (a step on O(1)
examples), the calculus gives Shampoo / SOAP hidden matrices n^-1/2 under a normalised sphere step.
With `rank="full"` (many positions per batch; the singular values are ||G||_F spread over
min(b_in, b_out)):
- Shampoo(1/4, 1/4) and two-sided SOAP both reduce to orthogonalisation;
- their learning rates equal Muon's exactly;
- on the sphere they get HyperP's width-independent lr (tested).

Plain (un-normalised) learning rates do not depend on this choice, but normalised steps do. This
is the mechanism behind Qiu et al.'s late-training width drift of RMS-normalised preconditioners.

## 2026-09-30 — Geometry presets on a modern transformer: all transfer; HyperP best; nGPT stream hurts here

`experiments/geometry_presets.py`. Setup:
- engine transformer with RoPE, SwiGLU, RMSNorm, QK-norm, no biases; 2 layers;
- TinyStories bytes, 488 steps;
- 2 seeds; lr grid 2 octaves apart, with fitted optima.

| preset | d_model 128 | d_model 512 | fitted best lr, 128 -> 512 |
|---|---:|---:|---|
| mup | 1.268 | 1.124 | 2^-6.73 -> 2^-6.74 |
| unit (u-muP gauge) | 1.311 | 1.170 | 2^-4.50 -> 2^-4.43 |
| unit + derived op constants | 1.308 | 1.176 | 2^-4.03 -> 2^-4.06 |
| hyperp | **1.201** | **1.066** | 2^-6.48 -> 2^-6.92 |
| ngpt | 1.340 | 1.188 | 2^-7.64 -> 2^-7.15 |
| synthesis (nGPT stream + sphere + unit) | 1.236 | 1.099 | 2^-6.37 (2^-6.73) -> 2^-6.73 (2^-7.51) |

- **Every geometry's engine rules transfer lr across 4x width within ~0.5 octaves.** muP's is exact.
- **HyperP is best**: -0.058 vs muP at 512.
- **The normalised (nGPT) stream costs** 0.03-0.12 here: ngpt is worst, and the synthesis loses to
  plain HyperP. This is a small model on a short run. nGPT's reported gains are at scale and with
  its s_qk / s_u scaling vectors.
- **Unit scaling's gauge** (equal relative steps for every matrix under Adam) is ~0.05 worse than
  muP.
- **Exact op constants change nothing measurable** (1.308 vs 1.311): pre-norm and Adam absorb
  activation scales.

**Head constant on this model**: 2^-2.3 at both widths (no drift), worth ~0.005 nats. A learned
logit scale neither removes it nor helps. The drift seen on nanoGPT does not reproduce here.

## 2026-09-30 — Unit-scaling constants derived: init statistics predicted layer by layer

`tensor_engine/constants.py` computes unit scaling's O(1) constants by integrating over the
assumed input distribution; nothing is fitted:
- activation RMS by 1-D Gauss-Hermite: relu 0.7071 (exact), gelu 0.6521, silu 0.5965;
- activation correlation between positions by 2-D quadrature;
- causal attention's average from the softmax weights of i.i.d. scores.

u-muP fits its attention and gated-SiLU constants empirically.

`GraphModel.predicted_rms` propagates (RMS, rho) through the concrete model at init. rho is the
mean cross-position cosine, which:
- non-zero-mean activations create;
- attention's overlapping causal averages create (queries t, t' share min(t, t') + 1 keys);
- sums mix;
- RoPE removes.

**Validation** (`experiments/init_rms.py`, `init_rho.py`; modern transformer, width 128, 4 layers,
random tokens):
- RMS is within 7% everywhere. At layer 1, attention is 0.478 measured vs 0.447 predicted. With
  independence assumed it would be 0.278.
- Correlations are within +0.01-0.07. For example, attention's rho grows 0.32 -> 0.85 over 4
  layers; predicted 0.33 -> 0.92.
- Layer-0 attention with independent values: 0.290 vs 0.278.

**Unit scaling from theory.** `GraphModel(unit=True, seq_len=...)` divides each activation's and
attention's output (per layer) by its predicted RMS:
- random tokens: every tensor is unit within 2-4%;
- text: attention was 1.46, because repeated bytes correlate values. With the corpus's unigram
  repeat probability sum_b f_b^2 = 0.072 as `input_rho` (a data statistic, like P_eff), attention
  is 1.09 / 0.97 and activations 0.94 / 1.07. The remaining error is sequential structure beyond
  unigram repeats.

This replaces the engine's hand-set `value_independence` beta with a computed correlation (not yet
wired into the exponent engine).

## 2026-09-30 — A near-zero embedding init is an lr schedule in disguise (all of ArchScale's gain)

HyperP optimizer split, 2 seeds; best eval loss over a
global lr grid:

| init | d_model 128 | d_model 512 |
|---|---:|---:|
| engine (unit embedding, head std ~ 1/n) | 1.416 | 1.315 |
| ArchScale (embeddings std 1e-4, head 0.02) | 1.357 | 1.218 |
| embeddings 1e-4 only | 1.364 | 1.211 |
| head 0.02 only | 1.405 | 1.297 |

- The tiny embedding init is essentially the whole gain.
- With it, the best global lr moves from 2^-6 (128) to 2^-7 (512), so transfer is less clean.

**Explanation (theory, not yet validated).** The embedding feeds a norm, so its scale is pure gauge:
with init scale s and Adam lr eta its relative step is eta/s.
- A tiny init is a very large relative lr. It decays by itself as the embedding grows (roughly ~t
  under coherent Adam steps), so the relative step falls ~1/t: an automatic annealing schedule.
- A multiplier sweep at unit init (up to x4) cannot reproduce that.
- The engine's maximal-init desideratum (largest stable sigma) picks unit init for embeddings.
  That is wrong at the constant level.
- **Exact zero init matches 1e-4** on the traced nanoGPT: 1.364 (128) and 1.216 (512), same
  protocol.
- **But it does not carry over to the modern transformer** (RMSNorm, no biases, RoPE;
  `geometry_presets.py --zero-embed`, rules derived with `init={"embed": "zero"}`):

  | | d_model 128 | d_model 512 |
  |---|---:|---:|
  | muP, unit embedding | 1.268 | 1.124 |
  | muP, zero embedding | 1.399 | 1.159 |
  | HyperP, unit embedding | 1.201 | 1.066 |
  | HyperP, zero embedding | 1.295 | 1.064 |

  So "one constant removed" is withdrawn.
- A 1e-4 init on the modern model separates the two explanations (same grid):
  - muP: 1.239 / 1.103, a small gain (-0.02 to -0.03);
  - HyperP: 1.194 / 1.066, no effect (within 0.007).

  So exact zero is a dead start here: without biases, every RMSNorm block outputs 0 at step 0. Under
  HyperP the embedding init is not a sensitive constant at all, and the best lr still transfers
  (2^-7.2 -> 2^-7.6).

**Head constant: the radius theory is out.** HyperP's head wants a smaller lr with either init:
- engine init: 2^-3.3 (128) and 2^-3.95 (512);
- ArchScale init: 2^-2.74 and 2^-3.59.

A drift of about -0.75 octaves per 4x width, whatever the radius, rules out the "frozen radius sets
the constant" theory (which predicted a drift of 0 and -2). It suggests the head's lr exponent on
the sphere is ~n^-0.35..-0.4, between the engine's width-independent AdamH-head rule and the
n^-1/2 of the sign-update envelope where the head's P_eff << n. Open.

**GraphModel fixes, which affect earlier GraphModel runs:**
- The engine transformer had no position information: a learned position embedding is added.
- Free contraction multipliers (attention scale) got base value 1, which with QK-norm made the
  scores std ~sqrt(head_dim) at init, i.e. near one-hot attention. They now use unit scaling's
  base constant 1/sqrt(base size summed over).
- The earlier GraphModel probes (depth coherence, block coherence) ran with near one-hot attention.
  Rechecked after the fix, and the conclusions stand:
  - own-update shared fraction c^2 = 0.54-0.59 at every P = 8..2048;
  - at 64 blocks, coherence 5.7-6.0 of 8 for own updates and 1.2-2.6 for the propagated rest;
  - the propagated rest dominates at 4-16 blocks.

## 2026-09-30 — Correction: blocks' own updates DO add coherently over depth; no dilution K

This corrects the "K ~ 20-50" entry below. Its coherence measured each block's *total* output
change, which mixes two channels. Measured separately (engine CompleteP rules, alpha = 1, 5 Adam
steps; `experiments/depth_decompose_channels.py`, `experiments/block_coherence.py`):

| P | blocks | own: \|sum\| | own: coherence | rest: \|sum\| | rest: coherence | total: \|sum\| | total: coherence |
|--:|-------:|------------:|---------------:|-------------:|----------------:|--------------:|-----------------:|
| 512 | 4 | 169 | 1.27 | 641 | 1.02 | 682 | 1.05 |
| 512 | 16 | 145 | 2.35 | 324 | 1.02 | 371 | 1.14 |
| 512 | 64 | 165 | 4.98 | 194 | 1.19 | 268 | 1.60 |

- "own" is s dW x, the engine's "shared" channel. "rest" is changes of the block's input propagated
  through it (the "local"/"prop" channels). A coherent sum has coherence sqrt(blocks) (8 at 64).
- **Own updates add coherently** (audit item 10: the 5-step table above implies c^2 ~ 0.15-0.37,
  growing with depth; 0.5 is the one-step value): shared fraction c^2 ~ 0.5 after one sign step, only weakly
  dependent on P (0.53 -> 0.42 for P = 8 -> 2048). Their summed size is flat in depth under
  alpha = 1, exactly CompleteP's assumption.
- This holds although the output gradients of different blocks are nearly orthogonal per position
  (cosine 0.01-0.05 at 16-64 blocks). The likely shared part is the positive mean of features
  such as GELU outputs. It makes sign updates rank-one-like whatever P is (as in
  `sign_update_theory.py`).
- The Stein prediction for one block (0.83-0.99) overestimates the cross-block share by ~2x. The
  coherent vectors are not identical across blocks.
- **Propagated changes add incoherently** and fall as ~L^-0.45 under alpha = 1. They are 2-4x
  larger in constant than the own part at small depth, so they dominate the total until ~64 blocks.
  At 64 blocks they partly cancel the own part: total < own.

**Consequence.** The exponents are CompleteP's: alpha = 1 keeps every block's own update maximal
and O(1) in total. The low total coherence at practical depths is a constant-factor crossover
between channels, not a dilution of the shared direction.
- `Graph(depth_dilution=...)` stays as a modelling option, but no measurement supports it. The
  default is fixed K, i.e. coherent.
- The alpha = min(L^-1/2, sqrt(K)/L) prediction is withdrawn.
- Whether alpha = 1/2 transferring in Complete(d)P relates to the propagated channel dominating at
  practical depths is open.

## 2026-09-30 — HDiT's P_eff saturates with width: muP's 1/n is asymptotically right for Adam

`experiments/peff_hdit.py` measures P_eff after 100 Adam steps. Setup: lr scaled as 1/width from
2^-9 at 64, which keeps every width healthy (final loss 0.224 -> 0.205).

| d_model | down qkv | down up | mid qkv | merge | split |
|--------:|---------:|--------:|--------:|------:|------:|
|      64 |        6 |       7 |      19 |    11 |    10 |
|     256 |        4 |       9 |      31 |    13 |    15 |
|    1024 |        5 |      11 |      36 |    16 |    20 |
|    2048 |        4 |      12 |      37 |    17 |    21 |

- P_eff levels off by 512-1024. Every layer sits in the coherent regime (P_eff << n), where
  lr ~ sqrt(P_eff)/n. So 1/n is the asymptotic rule.
- The lr drift measured at widths 64-512 is a finite-width correction from P_eff still growing
  there: sqrt of a 1.5-2x growth is 0.3-0.5 octaves.
- The earlier, larger values (6-44 growing to 512) were measured at a fixed lr 2^-9. P_eff depends
  on the training state, not only on data and architecture.
- Artifact to avoid: at width 1024 with lr 2^-9 the run stalls (loss 0.96) and P_eff collapses to
  ~1. A P_eff probe must check the run is healthy.

## 2026-09-30 — (Superseded above) Depth coherence has its own dilution K ~ 20-50; alpha = min(L^-1/2, sqrt(K)/L)

Code removed in f7e4a9c (maintenance pass, 2026-10-04); restore with `git show f7e4a9c^:experiments/depth_dilution.py`.
(The retracted c^2 = 1/P_eff model; the successor measurement is `experiments/block_coherence.py`.)

**Measured** (`experiments/depth_dilution.py`). Setup:
- 5 Adam steps, engine CompleteP rules;
- independent random tokens from an 8192 vocabulary, with random targets;
- 3 seeds per cell.

Coherence of the blocks' contributions: |sum| / sqrt(sum |each|^2) = sqrt(1 + L c^2), where c is
the relative size of the direction the blocks share.
- Implied c^2 ~ 0.015-0.05 at every P = 8..2048 and every d_model = 64..1024.
- It does NOT fall like 1/P: c^2 P grows from ~1 to ~30 over that range.
- At P = 8 and 4 blocks, c^2 ~ 1/P. At more blocks, c^2 falls to the floor.
- So the shared direction is mostly position-independent. Likely the gradient's common part (e.g.
  pushing every position's prediction toward the marginal), which positions cannot dilute.

This falsifies the hypothesis in "Block updates add up far less coherently" below, that the shared
component is diluted by ~1/sqrt(#positions). That entry's data used repeated tokens with a
deterministic target map, which is a different setting.

**Engine.** The sum over blocks is max(L / sqrt(K), sqrt(L)) with its own effective count K
(`Graph(depth_dilution=...)`), separate from the P_eff that dilutes Adam's updates. The maximal
residual multiplier is then min(L^-1/2, sqrt(K)/L):
- alpha = 1/2 (Complete(d)P) while L < K;
- alpha = 1 (CompleteP) beyond.

With the measured K ~ 20-50 blocks, practical depths straddle the crossover. That fits both papers
seeing transfer, but it is a prediction, not yet validated by a transfer sweep. What sets K, and
whether it drifts during training (5 steps only here), is open. With K fixed (the default), every
earlier result is unchanged.

**The same unified sum model covers the other cases** (`rules.sum_gains`). Each term is a shared
direction of relative size K_eff^-1/2 plus an independent fluctuation, so the sum is
max(K / sqrt(K_eff), sqrt(K)):
- aligned (K_eff = 1);
- CLT (K_eff = K);
- Adam's sign updates (K_eff = P_eff);
- attention's value average (K_eff = T^beta).

**Solver changes:**
- Free multipliers and gradient scales (hence epsilon and SGD learning rates) get envelopes. The
  graph is evaluated along sampled directions as one axis (`Graph.along`).
- Extraction is joint per group of coupled axes. Slopes are read only at interior rays, with an
  Euler check.
- A gradient coupled in several independent groups gets the min over combined pieces, verified on
  mixed rays. Example: a block's epsilon is min(L^-1/2, sqrt(K)/L) x min(n^-1/2, sqrt(P_eff)/n).

**Bug fixed.** In backward, a weight's grown part used the aligned gain fan_out. It now uses the
optimizer's update structure, transposed. The old rule made gradients grow with width once P_eff
scaled.

**HDiT.** The shared conditioning's gradient is the max over the two stacks (the shallower one
dominates). The old product underestimated it, so its epsilon was too small.

## 2026-09-30 — The engine derives Adam's coherence law itself

The sign-update theory below is now part of the engine's semantics rather than a separate
calculation. Adam declares `update_structure = "sign"`. `rules.update_gains` gives a sign update
two gain terms, max(fi - P_eff/2, fi/2), which come from the Stein's-lemma derivation.
`Graph(positions=...)` declares how P_eff scales, so the solver sees two constraints per linear layer.

The optimal exponent is concave and piecewise linear in the axis growth rates. `solve._couplings`:

- samples it along several directions and reads each piece off finite differences;
- rejects samples on a kink, where the forward and backward slopes disagree;
- keeps the pieces that bind;
- verifies V = min(pieces) at every sample, then emits an `Envelope`.

For a hidden Adam layer the engine emits lr = min(n^-1/2, P_eff^1/2 n^-1). This matches the closed
form at every tested (n, P_eff) (`tests/test_coherence.py`). With P_eff fixed it reduces to muP's
1/n, and SGD is unaffected. The same extraction handles HDiT's multi-stack conditioning, where the
rule is the min over the two stacks' depth rules, so the deeper stack binds.

Not established: predicting HDiT's measured drift also needs P_eff's width dependence. That
dependence comes from the data and from training (see the next entry), so today it is a user input.
The next step is to make it a measured frontend input.

## 2026-09-30 — Theory of Adam's update coherence; it accounts for HDiT's lr drift

**Derivation** (sign approximation to Adam's first step; features independent across the feature index,
Gaussian CLT over positions). For G = sum_p g_p x_p^T over P positions and dW = -eta sign(G), split
G_ij = g_qi x_qj + R_ij and apply Stein's lemma, E[X sign(aX + R)] = sqrt(2/pi) a / sqrt(a^2 + var R):
each of the n input coordinates contributes a coherent mean sqrt(2/pi) c_qi and an O(1) fluctuation, so
    RMS(dW x_q) = eta sqrt(n) sqrt(1 + (2/pi) n / P_eff),   eta* ~ n^-1/2 (1 + (2/pi) n / P_eff)^-1/2,
with, for positions correlated through rho_pq (cosine similarity of x_p, x_q),
c_qi = (rho g)_qi / sqrt((g^T rho g)_i) and P_eff = 1/<c^2> (P if independent, 1 if fully shared).
So muP's 1/n is the n >> P_eff limit (with a sqrt(P_eff) constant); n << P_eff gives n^-1/2.
`experiments/sign_update_theory.py`: measured vs predicted within ~3% for n = 64..4096, P = 16..16384;
with a shared feature mean (ReLU-like) the action is coherent at any P (~600 vs 33-207 predicted
without it), explaining the earlier MLP dilution result.

**HDiT** (`experiments/peff_hdit.py`, after 100 steps): P_eff is small, 6-44, because positions are
strongly correlated, so layers are in the coherent regime (n >> P_eff). My earlier "width < positions"
hypothesis was wrong. But P_eff grows with width (64 -> 512: 6 -> 11, 7 -> 18, 19 -> 44, 11 -> 39,
10 -> 42), and eta* ~ sqrt(P_eff)/n then raises the best base lr. With the measured P_eff and no fitting,
the formula predicts drifts of +0.45..+1.10 octaves by layer (merge +0.95, split +1.10, ff +0.73); the
measured drift is +0.94.
Resolved above (saturates by width 512-1024). Was open: why P_eff grows with width. In the infinite-width limit the correlations converge to a fixed
kernel, so P_eff should saturate (then muP's 1/n is asymptotically right and this is a finite-width
correction); if it does not, the engine needs a P_eff-aware rule. Measure P_eff at widths 1024-2048.

## 2026-09-30 — HDiT: engine rules cut lr drift ~3x but over-correct; independent level widths

**Bracketed sweep with sub-grid optima** (`lr_transfer.py --arch hdit --widths 64,512`, lr 2^-13..2^-6,
2 seeds, per-seed parabola fit in log-lr; ranges are the seeds):
- engine: optimum 2^-8.89 [-9.08, -8.70] at width 64, 2^-7.95 [-8.18, -7.71] at 512: +0.94 octaves;
- standard: 2^-8.48 [-8.62, -8.33] at 64, 2^-11.07 [-11.16, -10.98] at 512: -2.59 octaves.
The engine reduces the drift ~3x but does not remove it, and over-corrects (its optimum rises with
width): the implied hidden-lr exponent is ~ -0.69, not -1. Best loss at 512: 0.1584 vs 0.1597.

**Independent level widths** (`trace(..., axes=...)`, `HDiT(width_outer=, width_mid=)`): merge (outer ->
middle) gets init and lr ~ 1/width_outer (a readout of the outer level, an input layer of the middle),
split ~ 1/width_mid, each level's weights only their own axis, no coupling. Coordinate check varying each
width alone (`experiments/coord_check_axes.py`): engine median slope +0.04 / -0.07 vs standard +0.73 /
+0.10, but merge/split changes shrink as width_outer grows (slopes about -0.4), starving the middle level.

**Hypothesis (untested).** Both are the same over-correction: the 1/n rule assumes rank-one-like updates
acting coherently over the whole fan-in. With ~8000 positions per batch against widths 64-512, the summed
gradient is high-rank and Adam's update acts more like a flat-spectrum update (n^-1/2); n^-0.69 lies
between. The update structure would then be a crossover in fan-in vs positions per batch (an envelope
rule), tying in with the depth-coherence finding. Test: far fewer positions per batch should shrink the
drift.

## 2026-09-30 — HDiT LR transfer at widths 64-512 (weaker than first stated)

Correction (user review): this sweep does not show the optimum staying put. The engine's best lr moved
2^-9 -> 2^-8 between widths 64 and 128, and at width 512 neighbouring lrs differ by 0.0005, inside the
noise of 2 seeds; what it shows is a flatter, width-stable basin. Standard's optimum is not bracketed at
256-512 (2^-10 is the grid edge), so nothing can be said about where it sits, only that high lrs blow up.
A better test: grid extended both ways and a parabola fit in log-lr for a sub-grid optimum per width.

Original entry:

`experiments/lr_transfer.py --arch hdit --widths 64,128,256,512` (CIFAR-10 diffusion, 400 steps,
2 seeds, lr 2^-10..2^-6; plot `results/lr_transfer_hdit.png`):
- Engine: best lr 2^-9 / 2^-8 / 2^-8 / 2^-8; loss 0.1725 / 0.1666 / 0.1598 / 0.1592, monotone in width.
- Standard: best lr 2^-9 / 2^-9 / 2^-10 / 2^-10 (bottom of grid, not bracketed); higher lrs blow up at
  large width (0.47-0.67 at 2^-6 for widths 256-512); best loss 0.1722 / 0.1658 / 0.1622 / 0.1665 —
  worse at 512 than at 256.
This confirms the reading below: the engine's small-width drift settles, and standard's apparent
stability over 32-128 was a small-width coincidence. At width 512 the engine beats standard's best by
0.007 (0.1592 vs 0.1665).

## 2026-09-30 — CNN and HDiT LR sweeps: small widths are not decisive; coordinate checks are

`experiments/lr_transfer.py` on CIFAR-10, 400 steps, 2 seeds, lr 2^-11..2^-6.
- CNN (widths 16-128): engine best lr 2^-6 / 2^-6 / 2^-7 / 2^-6 (grid edge: not bracketed), loss
  improving with width. Standard: 2^-7 / 2^-8 / 2^-7 / 2^-8, no clear drift, and slightly lower loss
  than the engine at widths >= 32 at this short budget.
- HDiT (widths 32-128, diffusion eps-prediction): engine best lr drifts up 2^-9 / 2^-8 / 2^-7;
  standard stays at 2^-9 with about equal loss.
- Coordinate check (`experiments/coord_check_frontend.py`, 10 steps, widths 32-256): under engine rules
  HDiT's module output changes are flat (median slope +0.01 over 29 modules; exception: the
  zero-initialised AdaNorm conditioning linears, +0.10..+0.37). Under standard parameterisation they
  grow ~width^0.93 (median), the token-split projection's change going 0.12 -> 27 from width 32 to 256.
So standard's stable optimum over 32-128 is a small-width coincidence (its instability had not reached
the loss-optimal lr yet), and the engine's drift over the same range is most likely finite-width; to
confirm, sweep widths 256-512.

AdaNorm conditioning linears, resolved as finite-width: extending the coordinate check to width 512,
their per-step changes grow from 32 to 256 and then level off (e.g. 0.217 -> 0.211, 0.278 -> 0.269,
0.258 -> 0.250 from 256 to 512; the largest, mid.0.ff.norm.linear, 0.315 -> 0.337). A wrong exponent
would keep growing at a constant rate. Neither zero init (exponent-neutral here) nor the conditioning
vector being shared across positions (it strengthens the aligned-update assumption and only matters
along position axes, not width) changes the width rule. Median slope over all modules to 512: +0.03.

## 2026-09-30 — HDiT: per-stack depth axes, and shared conditioning couples them

`tests/hdit.py` (fx-traceable HDiT after k-diffusion) traces through the frontend with no issues:
per-level widths get hidden rules, patch-in input rules, patch-out readout rules, per-head cosine
temperatures and the lerp factor vector/scalar rules. `tests/models.py::hdit_graph` adds depth: the
encoder and decoder stacks scale with `depth_outer`, the middle with `depth_mid`.
- With free branch multipliers each stack derives its own alpha = 1 (1/L of its own axis), and each
  stack's parameters carry only their own depth in eps. The shared mapping network needs no depth
  factor (each block's conditioning effect is scaled by 1/L, cancelling the sum over L blocks).
- With alpha = 1/2 stacks the mapping network's output reaches every block of every stack, so its lr
  must shrink with both depths: engine gives L_outer^-1/2 L_mid^-1/2 (x 1/n). Mixed alpha = 1 outer /
  1/2 middle: L_mid^-1/2 only.
- Resolved (later the same day): axes are solved separately, so each per-axis rule is a monomial and
  their product is conservative when a quantity feeds several stacks. `derive` now also solves pairs of
  axes growing together (inits and multipliers held at their per-axis solutions) and reports
  min(...) "envelope" rules where the learning rate couples: the mapping network gets
  lr ~ min(L_outer^-1/2, L_mid^-1/2) / n. Only these eight parameters couple; single-stack models and
  alpha = 1 HDiT have none. Also: with the stacks declared, the frontend traces HDiT's depth directly
  (`stacks=`), giving each stack's zero-initialised output projections lr ~ 1/L of its own axis.

## 2026-09-30 — LR transfer on a real model, rules traced by the frontend

`experiments/lr_transfer.py` (+ `plot_lr_transfer.py`): nanoGPT-style model (2 layers, fixed
head size 16, widths 64-512), TinyStories bytes, 1M tokens, Adam with 5% warmup, median of 3 seeds.
Rules come from tracing the ordinary nn.Module (`tensor_engine.frontend`), applied as param
groups + re-init relative to width 64.
- Engine: best lr 2^-6 at every width, bracketed (2^-7 .. 2^-3); loss 1.594 / 1.467 / 1.417 /
  1.396, monotone in width.
- Standard (PyTorch default init, one global lr): best lr 2^-6 / 2^-7 / 2^-8 / 2^-9 (halving per
  width doubling); best loss 1.607 / 1.489 / 1.464 / 1.438 — engine better at every width >= 128.
Established for this model and budget (3 seeds, x2 lr grid).

## 2026-09-30 — Correction: single-seed loss comparisons at this scale are within noise

Same config and seed reproduce exactly (deterministic), but seeds differ a lot: the small
transformer (d_model 64, 4 blocks, 2M tokens of TinyStories bytes, Adam, engine rules) gave eval
loss 1.737 / 1.653 / 2.032 at lr 8e-3 and 1.906 / 1.822 / 1.869 at 4e-3 for seeds 0 / 1 / 2
(occasional loss spikes). So differences below ~0.2 nats between single runs are not resolved.
This weakens the *loss* comparisons in the entries below (the batch-size sweep's best-lr picks, the alpha=1/2 interior test). Future validation: >= 3 seeds, report median and spread.

## 2026-09-30 — Batch-size validation: the sweep sat at the noise/signal crossover

**Sweep** (`experiments/batch_transfer.py`, results/batch_transfer.txt): d_model 128, 4 blocks,
TinyStories bytes, 1M tokens, Adam, batches 8-64 sequences of 128, base lr grid x2, one seed.
- With the engine's noise-regime rule (lr ~ sqrt(B), 1 - beta ~ B, relative to B = 64) the
  best base lr was 0.008 / 0.016 / 0.008 / 0.008 for B = 8 / 16 / 32 / 64.
- With no batch rule (same raw lr and betas) the best raw lr was 0.016 / 0.008 / 0.008 /
  0.008 — no growth with B — and at B = 8 the loss was much better (1.955 vs 2.170): scaling
  1 - beta down to ~0.0125 at small batch hurt.

**Noise scale** (`experiments/noise_scale.py`, McCandlish two-batch estimator; code removed in 0bf4d6d, superseded by
`tensor_engine.probes`; restore with `git show 0bf4d6d^:experiments/noise_scale.py`): B_noise ~ 10-30
sequences (1.2k-4k tokens) over the first 800 steps. The sweep straddles it: B = 8 near/below,
32-64 well above (signal-dominated), where the engine's own "signal" regime says no batch
scaling of lr or momentum — consistent with the baseline doing well. So the result does not
contradict the SDE rules; it shows they only hold well below B_noise and that the regime must be
chosen from a measured B_noise, not assumed.

**Implication.** Exponents cannot express the crossover. For normalising optimizers the smooth
form lr_opt ~ 1/sqrt(1 + B_noise/B) (sqrt(B) below, constant above) needs B_noise, a data- and
training-phase-dependent quantity that can be estimated from gradient norms at two batch
sizes. Low-resolution evidence (one seed, x2 grid, short budget); a clean test of the sqrt(B) rule needs batches well below B_noise.

## 2026-09-30 — Hypersphere optimizers: update spectrum decides the rule; HyperP's LM head

The engine now takes the spectral structure of matrix updates from the optimizer: rank-one-like
(SGD, Adam: acts with gain fan_in) or flat over min(fan_in, fan_out) directions (Muon's
orthogonalised updates: the same Frobenius size acts sqrt(min) more weakly). `Sphere(direction)`
keeps matrices on a Frobenius sphere of their init radius with steps rescaled to lr x ||W||, so
the lr is a relative step mu - sigma and weight decay is redundant.
- Muon's sqrt(fan_out/fan_in) rule comes out identical under either structure.
- MuonH (sphere + Muon direction): every matrix, embedding and unembedding included, gets a
  width-independent relative step (HyperP Thm 2); branch scale L^-1/2 gives hidden lr ~ L^-1/2
  (HyperP Thm 3). Outside the residual stack the engine gives no depth factor, whereas HyperP
  (and muP++) use 1/sqrt(d) on embeddings, vectors and the head (their empirical choice).
- AdamH on hidden matrices would need n^-1/2 (rank-one-like updates); on the head it is
  width-independent, consistent with HyperP using AdamH only there.
- Audit of the ArchScale code (MuonH run): LM head init std 0.02 independent of width and no
  output multiplier, so initial logits grow as sqrt(width) (engine: violates init stability;
  muP gives 1/n). Mild at practical widths because 0.02 is small, but not width-stable, and the
  sphere then fixes the head at that radius. `tests/test_sphere.py`.

## 2026-09-30 — Why unit-scaled attention needs a norm (muS), derived

**Engine result** (`tests/test_sequence.py`, sequence length T as a scaling axis,
`value_independence` beta: attended values behave like T^beta independent ones). Under muP the
attention logits vanish at init, so attention is uniform and its output is ~T^(-beta/2) of
the value scale; learned changes of the pattern stay Theta(1) (they concentrate coherently).
- muP rules themselves do not depend on T; the shrinking output at init is harmless for
  learning (nothing lazy).
- Requiring unit-scale attention output at init with a *static* factor (unit scaling,
  u-muP-style) forces the factor T^(beta/2), and then the attention pattern, the values and
  everything upstream feeding them (embedding, norm) must learn T^(-beta/2) too slowly to keep
  training stable: static unit scaling of attention trades away learning as T grows.
- A norm on the attention output gives exact unit scale with no laziness, for any beta.
- Only fully correlated values (beta = 0) avoid the tradeoff.

This is muS's choice of Res-Post-LayerNorm over square-root-softmax / fitted scales, derived
rather than found empirically, and it explains why they saw the problem as data-dependent: the
cost depends on beta, which the Zipf finding below shows is data- and training-phase-dependent.
Established at the level of exponents; not yet validated in training with a T sweep.

## 2026-09-30 — Batch and duration rules from one principle; epsilon disagrees with Complete(d)P

`tensor_engine/sde.py`: fixing the total injected noise and keeping every timescale fixed in
SDE time derives, from whether the optimizer normalises the gradient: SGD lr ~ B at fixed data
(linear rule), normalising optimizers lr ~ sqrt(B) (Malladi); lr and coupled weight decay
~ sqrt(B/D), 1 - beta ~ B/D, AdamLH decay ~ lr^2 (all Complete(d)P). Adam epsilon comes out as
B^-1/2 with no D factor (it tracks sqrt(v), set by per-step noise), vs Complete(d)P's
sqrt(D/B), which rests on their empirical "no change when B and D grow together" claim.
The signal-dominated regime (B above the gradient noise scale) is a separate input: the lr is
then stability-limited and batch-independent. Not yet validated by sweeps.

## 2026-09-30 — Gradient correlation across positions is unlearned structure, mostly Zipf early

**Setup** (`experiments/position_correlation.py`): TinyStories as bytes; a ladder of corpora
removing one layer of structure at a time (original -> sentences shuffled -> words shuffled
-> random bytes). For MLP weights of the engine-parameterised transformer (d_model 256,
8 blocks), P_eff = P sum|c_p|^2 / |sum c_p|^2 with c_p = g_p x_p^T (P for independent
positions, 1 for identical), within sequences vs length T (P_eff ~ T^beta) and across a
batch. One model per corpus, trained on it.

**Data.** Zipf s = 1.26 for all; Heaps ~0.6 for all three text corpora, including globally
shuffled words, so Heaps < 1/s (0.79) is a finite-sample Zipf effect, not burstiness.
Long-range byte repetition (C(d) ~ d^-0.36) exists only in the original text; shuffling
sentences removes it (story-level structure).

**Gradients.**
- At init beta ~ 0.65 for original, sentence-shuffled and word-shuffled text alike (random
  bytes 0.99), close to the Heaps exponent: within-sequence correlation at init is entirely
  repetition of frequent units (Zipf), not sequential predictiveness. Across the batch the
  sequences share one gradient direction (P_eff/B ~ 0.2: "learn the unigram distribution").
- Within ~300 steps this is learned away: beta -> 0.88-0.97 and the batch becomes
  noise-dominated (P_eff/B 0.85-1.0), i.e. the gradient noise scale grows as loss falls.
- Predictive structure leaves a small residual: beta 0.88-0.90 (original, sentence-shuffled)
  vs 0.97 (word-shuffled) after 1500 steps.

**Implications.** The effective-positions exponent is a property of *structure the model has
not yet learned*, so it changes with training phase: coherent early, near-independent later.
The conservative `local_depth_alignment="aligned"` protects the early phase. Caveats: bytes,
small model, simple text, short training; real tokenizers and harder corpora may leave more
predictive structure unlearned for longer.

## 2026-09-30 — What is shared across layers: direct updates yes, rotated changes mostly not

**Decomposition** (`experiments/depth_decomposition.py`, 32 blocks, d_model 256): each
block's MLP-output change splits into A = dW_down @ act (the last weight's own update) and
B = W_down @ d(act) (earlier changes pushed through that block's random W_down).
- A is largely coherent across layers: 3.3 of a possible 5.7 (iid tokens), 4.3-4.5 with
  repeated tokens. Its direction is set by the shared backward signal.
- B is incoherent (1.04 ~ random sum) for iid tokens, partly coherent (1.4-1.6) for
  repeated tokens, and ~4x larger than A. It dominates at practical depths, which explains
  the weak overall coherence below.

**Effective positions, not raw count** (`experiments/depth_alignment.py`, fixed 256
positions): fewer distinct tokens -> more depth coherence (64 blocks: 1.30 / 1.53 / 2.03 /
3.14 for 256 / 16 / 4 / 1 distinct tokens; 4 distinct ~ the 8-position run). So the
relevant quantity is the number of *independent* positions. Zipf/Heaps (distinct tokens
~ T^(1/s)) would then make it a power of sequence length: a natural exponent knob.

**Refuted mechanism** (`experiments/update_dilution.py`): a sign/Adam update's direct
action on features barely shrinks with batch (P^-0.07 from 1 to 1024 positions), so
"dilution by 1/sqrt(P_eff)" of the update's size is wrong; the effect is on direction.
SGD's action scales exactly as 1/P_eff (1/P iid, 1/#distinct when repeated) — the linear
batch-scaling rule falls out of the effective-position count.

**Engine change.** Parameter-driven change is now split into a "shared" channel (set
directly by an update: coherent over depth) and a "local" channel (rotated by a random init
matrix: incoherent for independent positions). `local_depth_alignment` defaults to
"aligned" (conservative: any fixed coherent fraction wins as L -> infinity at fixed batch),
which keeps CompleteP/Complete(d)P's rules. With "independent", alpha = 1/2 needs the
L^-1/2 LR correction only on stream-writing weights (W_o, W_down, their biases), and no
block is lazy.

**Test of that prediction** (`experiments/alpha_half_interior.py`, removed 2026-10-12 with the knob it toggled; restore with `git show 04994a1^:experiments/alpha_half_interior.py`; L = 2-32, 10 steps):
inconclusive. Both rule sets are stable; the engine's variant grows slightly faster
(stream slope +0.06 vs +0.02 iid; +0.07 vs -0.05 with repeated tokens, where B is more
coherent), and the interior-feature measure cannot separate the two because the stream's
own change drives block interiors either way. Needs larger L and loss/LR-transfer tests.

## 2026-09-30 — Block updates add up far less coherently over depth than assumed

> Superseded by "Correction: blocks' own updates DO add coherently over depth" above.

**Claim tested.** CompleteP's depth derivation (and the engine's `depth_alignment="aligned"`)
assumes the parameter-driven changes of the L residual blocks add coherently (a factor L),
because backward signals are shared across layers. With alpha = 1 this predicts a
depth-independent residual-stream change.

**Measured** (pre-norm transformer with QK-norm, engine CompleteP rules, Adam, 5 steps,
`experiments/coord_check.py --axis depth`, `/tmp` alignment probes):
- Plain muP (no depth scaling): stream change grows as ~L^0.60 — the known instability.
- Engine rules (alpha = 1): the growth is gone, but the stream change *decays* ~L^-0.44.
- Mean cosine between different blocks' contributions: 0.085 / 0.031 / 0.014 at 4 / 16 / 64
  blocks (~1/L); |sum| is 1.1-1.3x the incoherent value, vs 2-8x if coherent.
- Not a finite-width effect: identical at d_model 64, 256, 1024.
- Not a data effect: same for random targets and a learnable token map.
- Depends on positions per batch: with 8 positions (vs 256) a coherent component appears
  and grows with depth (|sum| 2.1x incoherent at 64 blocks).

**Interpretation (hypothesis).** The component shared across layers is diluted by roughly
1/sqrt(#positions) relative to per-layer fluctuations, so coherence only dominates beyond a
depth that grows with batch x sequence. CompleteP's rule is then the right *asymptotic* rule
but practical depths sit between the coherent and incoherent regimes, which may be why
Complete(d)P also sees alpha = 1/2 transfer. The depth rule therefore couples to the batch
axis. To do: make this part of the theory (track shared vs per-layer components with the
batch/position axis) rather than an assumption.

## 2026-09-30 — alpha = 1/2 vs alpha = 1 is a choice between two desiderata

With a free residual multiplier, maximality derives alpha = 1 (CompleteP). Imposing
alpha = 1/2 with depth-independent init reproduces Complete(d)P's alpha = 1/2 rules and the
engine flags every block tensor as lazy (own change ~L^-1/2), which is CompleteP's D3. So:
- alpha = 1/2: branches' summed contribution is Theta(1) at init (non-trivial signal
  propagation), but blocks learn lazily;
- alpha = 1: every block learns maximally, but branches vanish at init.
Both cannot hold at once. Without the depth-independent-init convention, the engine keeps
alpha = 1/2 blocks non-lazy by shrinking only each branch's last weight: the branch
multiplier and that weight's scale are gauge-equivalent, so "alpha" alone is not meaningful.

## 2026-09-30 — Final-norm Adam epsilon should scale as 1/n (Complete(d)P table)

Complete(d)P's Table 1 gives "output weights/biases/norms" a width-independent epsilon.
The final (pre-unembedding) norm gain's gradient is the hidden-state gradient
(W_out^T dlogits ~ 1/n) times the normalised input, so Theta(1/n). Measured at init:
grad x width = 0.044 constant over widths 128-8192. CompleteP's reference code (after its
epsilon fix) uses eps/m_N for ln_f, agreeing with the engine. Likely a table error.

[Correction: the nanoGPT-mup code claim above is an external source and was not transcribed; the paper-table mismatch remains (`docs/papers/complete_d_p.md:72-79`).]
