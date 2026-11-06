# Optimizer calculus: open work (todo P0.13)

Follow-ups of task 24 (`docs/done.md` "More optimizers in the calculus (2026-10-29, task 24)"), each with its
reason.

## P0.13 Open work
- Adafactor's beta2_t = 1 - t^-c (c < 1) is a self-scaling clock between FIXED and SLOW: no memory class expresses it.
- Adam-mini's per-head Q/K blocks need the score's contraction axes in `ParamGeometry` (rows are used: constants only).
- A weight-relative step from a zero init is not executable (its floor is in units of RMS(W_1) = 0; it would need
  an absolute floor); LARS's original pre-filter ratio and LAMB's in-direction decay are not executed.
- AdaMuon: its rank crosses over near n ~ 1e3 (flat below, capped at ~424 lifted modes above, `SIGN_FULL_RANK`):
  the engine emits the flat rule at every width. Derive a rule across the crossover, and the shared-input action
  (`SIGN_SHARED_INPUT`; relu MLPs deviate at step 4).
- AdEMAMix's mixed memory (fixed fast EMA, slow EMA on the horizon) is not a memory class; MARS's exact form and
  global clip are not per-tensor steps.
- `drawn_step` (Adam-mini's blocks, Adafactor and the row / column post-step moments on several uses, Sign
  Newton-Schulz, Sinkhorn) draws Gaussian entries, blind to heavy-tailed signals (post-step moments on one use
  are closed forms in the law, an entry moment reads its E ||G||_1); a Gamma-matched draw of the signals' tails
  would remove that bias. Relative's first step on a vector needs the law to carry the stored init RMS.
- A drawn first step is refused above `DRAWN_ENTRIES` (2^24 entries), so those steps on a realistic vocab x d
  embedding or head (50k x 1k) have no first-step prediction until a closed form or a draw that does not
  materialise the matrix replaces them.
- The capture ledger constant is read at the fixed `capture.BETAS` (0.9, 0.99): exact for Muon / MARS-Muon (own
  momentum), not for a filter built from the group's beta1 (beta / (1 - beta) ranges 9 to 99); the group's betas
  would need to reach capture.
- Lean: no claims yet. Candidates: the trust-ratio norm identity, the rank-one exactness of the factored second
  moment, the AdEMAMix per-step bound, the MARS-approx kernel identity.
- Capture on a manifold is uncertified (`Constraint.keeps_row_space`): the retraction's radial term
  -(<W, U>/r^2) W (Stiefel's -W sym(W^T U)/s^2, a binding ball clip) leaves U's row space, and no bound on its
  share of the executed change exists. With one, a per-row sphere's normalised step on its out side (U D, column
  norms) still leaves it: the stream side (`roles.stream_sides`) would then have to reach the derivation.
- NorMuon's rows moment is a deterministic guard only at literal full row rank (`UNIT_ROW_MOMENT`), read off
  exponents only where fan_out grows strictly slower than fan_in and the rank cap; equal exponents (a fixed head
  against a fixed R, d_ff against d) rest on attainment, as does every case short of a bound on Q's row leverages.

## The upgrade from p9 / p15 (roadmap, 2026-11-05)

From the gpt-6-pro answers P9–P15 (`origin/pro-answers`, unverified until formalised). P9–P13 all refute their targets:
scalar exponents and invariants don't compose; the exact objects are the tangent law (optimizers) and joint-law
summaries (architectures). The formulation-first follow-ups P14 (architectures) and P15 (optimizers) don't overlap.
The upgrade, with the fuzzer's optimizer side as the check:
- per-state-variable grades instead of `output_homogeneity` (done: `grades.py`, task 79);
- the accumulated-covariance exponent α, so the lr exponent is r = (1+α)/2 − u (K^-1 for sign after a slow EMA,
  measured −1.00);
- β-clock transfer β_K' = β_K^((K/K')^a), with the memory class from the gap order;
- fixed-β averaging certificates (Poisson / contraction, rates K^-1/2 and K^-1/3), which would derive the fixed-memory
  Muon / Lion rules the engine refuses today;
- a monotone orthogonaliser (exact polar or a monotone NS polynomial): the exact polar factor is monotone (response
  PSD, PD under Gaussian noise), so Muon's response is PD there; the sign change recorded for fixed-memory Muon belongs
  to the executed quintic Newton–Schulz, which isn't monotone;
- typed claims (exact / bounded / conditional / UNKNOWN).

Other engine-relevant P9–P13 claims to triage and formalise: γ = 1 − 1/(p+v) in the frozen-linear class; η* ∝
B^((d+1)/2) below the noise scale; λ_T = −log r / T, with log-parametrised decays needing no T power in their lr;
Laurent-polynomial exactness for polynomial programs.


## Accumulated covariance α and fixed-β certificates (task 79, items 2 and 4; 2026-11-06)

*Derived here* = ours, unreviewed. `[p15 (n)]`, `[p9 Thm n]`: `origin/pro-answers` p15.txt, p9.txt (unverified). Checked
by hand: p15 (4.2), (4.4)–(4.6), (7.19)–(7.20); not Theorem 7.3's proof. h = B/D; weak force A/b = h^1/2 (b = σB^-1/2).

**Rule.** Lemma 4: U = s_B h^u (h^s b + V), lr = s_B^-1 h^r; finite drift and covariance force r = (1+α)/2 − u
[p15 (4.6)]; a fixed nonzero normalised mean (mean-dominated) keeps only the drift, η ≍ s_B^-1 K^-(1−u) [(4.7)]. With
lr = h − m (m: mean-response exponent), `_has_joint_scaling` 2m − Γ = h is (4.6): the fixed branch is α = 0, the slow
branch (lr = h − u at the mean scale) is (4.7). *Derived here,* noise-dominated only: a readout of grade p_a in one
filtered state (scale b + γ + v/2; γ its DC-gain exponent, v = α·h the exponent of max(Σf²/(Σf)², B/D)) and p_b in
concentrated states at scale b (Adam's sqrt(v): p_a = 1, p_b = −1) has

  m = A + γ + (p_a − 1)(b + γ + v/2) + p_b·b,  Γ = 2[p_a(b + γ + v/2) + p_b·b] − v,  2m − Γ = 2(A − b) = h.

Adam: m = A − b, α drops out; sign: lr = h^((1+α)/2). Γ is exact for p_a = 1 (DC gain, any taps). For nonlinear T,
Mehler (Gaussian R, one temporal filter, ρ_j ∈ [0, 1]): ρ_j^{k0}‖J_{k0}T‖² ≤ Cov(T(R_0), T(R_j)) ≤ ρ_j Var T, k0 the
lowest nonzero chaos; with geometric ρ_j, Σρ_j^k ≍ Σρ_j/k, so any non-constant T has the filter's α. J_1T ≠ 0 is the
drift condition instead (Stein: D_μ E T(μ+R) = Σ^-1 E[T(R)R]): J_1T = 0 is refused for no drift. Negative taps keep
only the upper bound.

**α of executed filters** (exponent of (Σf)²/Σf² in K, capped at 1; 1 − β_i ≍ h^{a_i}): EMA fixed / gap h^a / slow:
0 / a / 1 (slow: [p9 Thm 14]); beyond the horizon: 1 (bias-corrected [p15 Lemma 3]; uncorrected adds gain K^(1−a));
heavy ball and shipped Muon's Nesterov (taps 1+β, tails β·β^j): a, sum-type (DC gain 1/(1−β), u = −a/2 if linear);
Lion's argument β1 m + (1−β1) g: min(2a1, a2) for a2 ≤ 1 [(7.20)], beyond it the run truncates the tail ((1/4, 5/4):
0); hybrid: 0 (v = 0 for the fast m). The class is the
readout's α, not a state's β: Lion with fixed β1 and slow β2 is α = 0.

**Engine today** (`schedule(transform_rule_data(T, memory_class=m), TrainingScale.weak_force())`). Every determined
output agrees (SGD, the Adam family, slow sign / Lion / Dual / trust / Balanced / `Orthogonal(memory_class="slow")`):
a refactor. Undetermined: fixed Lion / Muon / Dual / trust / Balanced; muon, muon_rms, mars_muon at
`memory_class="slow"` (β = 0.95 kept, its filter refused); fixed Shampoo / SOAP (Gram state, outside this rule);
custom clocks. Wrong: `muon_rows_moment_rms`, `sign_muon_entry_moment_rms` at a hybrid override, B D^-1 for (B/D)^1/2.

**Item 4.** p15's averaging theorems (7, 7.3, Cor. 7.1, 7.2) prove ODE limits, lr ∝ 1/K at fixed force; Cor. 7.2's
exact corrector also needs a numerator linear in the fast state. None covers weak force (§9: the K^-1/2 diffusion needs
a martingale limit and the correction drift), so **p15 does not prove the fixed-memory rule**; the engine states a
"fast-state diffusion limit" (*sketch:* (7.5)'s martingale part has a Brownian limit; the correction drift
η²K·E[D_x u·T] = O(h^1/2) for constant Σ). *Derived here:* for T = ∇N, N a norm (sign: ℓ1; unit lines: row ℓ2; exact
polar: nuclear), χ = E ∇²N(R) is PD under a nondegenerate Gaussian R, since t ↦ E N(R + tv) smooths a slope jump
−N(v) → N(v) on every line.

| transform | output |
|---|---|
| Lion / sign, `Dual(sign / rows / columns)`, exact polar | derive (B/D)^1/2: bounded readout and PD χ checked; Gaussian innovations and the diffusion limit stated |
| shipped quintic NS (Muon) | Undetermined unless isotropic innovations are stated (then χ = (E Σσ_i p(σ_i)/nm) I > 0 by equivariance and Stein; p(x)/x = 3.4445 − 4.775x² + 2.0315x⁴ > 0) or a `monotone` orthogonaliser is chosen; not a norm gradient, indefinite under anisotropic Σ (findings 2026-10-31) |

λ_min(Σ) > 0, Lipschitz G [(7.18)] stay stated. Cor. 7.1's K^-1/2 needs a clipped state, Theorem 7.3's K^-1/3 covers
raw Gaussian momentum; both rate a fixed-force family (lr ∝ K^-1 at fixed B, batch undetermined) the engine lacks (A3).

**Measured** (shipped `EngineOptimizer`, frozen quadratic; `python -m experiments.fuzz.optim grades --gap a --steps K0
--seeds S`, factors 1, 2, 4; predictions: the engine's derived exponents). Band: heavy ball's closed-form residual
against the engine at the declared clock over the calibration quadratics (`grade_null`; 0.025 at a = 1/2, K0 = 128;
0.056 was read against the typed (4.6) while the engine refused); CIs keep the SD inflation selected at the default
clock. The K0 = 128 rows were re-measured on the shipped engine: same numbers, every case consistent, every rival
rejected.

| case | K0, seeds | along K (pred.) | along B (pred.) | rivals rejected |
|---|---|---|---|---|
| sign, a = 1/2 | 128, 16 | −0.785 [−0.855, −0.715] (−0.75) | +0.789 [0.723, 0.855] (0.75) | fixed, slow |
| Adam, a = 1/2 | 128, 16 | −0.530 [−0.592, −0.468] (−0.5) | +0.484 [0.417, 0.551] (0.5) | sign rule |
| heavy ball, a = 1/2 | 128, 16 | −1.030 [−1.094, −0.966] (−1) | +1.517 [1.451, 1.583] (1.5) | fixed, slow |
| Lion β1 = 0.5, β2 slow | 128, 16 | −0.545 [−0.624, −0.467] (−0.5) | +0.559 [0.467, 0.650] (0.5) | slow |
| sign, a = 1/4 / 3/4 | 512, 16 | −0.597 / −0.901 (−0.625 / −0.875) | +0.671 / +0.950 (0.625 / 0.875) | slow / fixed only |
| sign, a = 1/2 | 512, 64 | −0.773 [−0.801, −0.746] | +0.812 [0.775, 0.850], **mismatch** (band 0.023) | fixed, slow |

The K0 = 512 sign excess exceeds heavy ball's closed-form finite-size deviation there (≤ 0.023), which Adam, heavy ball
and Lion stay within; the zero-initialised EMA's boundary layer (a fraction K^(a−1) of the run, [p15 Lemma 3]) would
shrink like K^-1/2. Open (the K0 = 2048 run exceeded its time box). Fixed Lion and Muon (μ = 0.5) measured (B/D)^1/2
under an uncalibrated null (`results/fuzz/REPORT.md` A10, "Scope of the null"). Exact-polar Muon is not measured.

**Shipped (task 79).** `sde.schedule` at the weak force (A = σ D^-1/2 with the per-step noise dominant): the law
above for every class. v is read off the executed filter at symbolic betas (`symbolic_betas`): every weight and tail
coefficient is an exact rational function of the gaps 1 − β_i, whose order on the clocks is the least k·p over its
monomials and whose leading sign is certified on (0, 1)^n (Bernstein) or read at the given base betas; Σf and Σf²
sum the heads exactly and each tail over the run (min(K, 1/(1 − r)), claim `sde_filter_partial_sum`, so a clock
slower than the run is truncated, not capped), refusing ties of mixed or open sign. `_filter_gain` reads the same sum.
A nonlinear readout of a filter faster than the run, in every class (hybrid too), derives only under the certificate
(degree 0, declared monotone, a unit ball's LMO, nonnegative weights at leading order, or on a fixed filter a stated
nonzero long-run covariance). Derived now: fixed Lion / sign / `Dual(sign / rows / columns)` (one ball, no max of
uses) / exact-polar Muon / MARS-Lion, intermediate clocks. Refused: quintic NS (its refutation stated; the
isotropic-law option is not built), hybrid NorMuon / AdaMuon (no monotone map declared), MARS-Lion where its second
weight (1 + g) β1 (1 − β2) − g (1 − β1) leads negative (a1 < a2) or with a sign set by the base betas (a1 = a2 < 1,
unless they are given and make it positive). The narrowing to the weak force: with A below σ D^-1/2 the drift
vanishes and p16 (A) gives no nondegenerate scale to any class, and with the mean dominant p15 (4.7) is the
drift-only rule; neither is the joint law, so the earlier per-class rules stand there.

**Recommended engine changes.**
1. `sde.schedule` at noise-dominated scales (`TrainingScale._dominant`): one branch for every class with the formula
   above, p_a / p_b from the per-state grade records, γ and v read from `momentum_filter` at two clock probes as
   `_filter_gain` reads its gain; `SDE_FIXED_MEAN_RESPONSE` / `SDE_FIXED_INTEGRATED_COVARIANCE` gain γ, v inputs (0:
   today's claims). It replaces the hybrid branch and the custom-clock refusal. Mean-dominated scales keep (4.7).
   Refuse a negative tap only for a nonlinear readout at 0 < v < h; at v = 0 state a nonzero long-run covariance
   (mars_lion: slow unchanged, fixed derived as stated).
2. Claims: sign's 2φ(0)/σ and arcsin covariance, the norm-gradient PD argument, Mehler's sandwich; degree 0 for sign,
   unit lines, exact polar; quintic NS only with `monotone` or a stated isotropic law.
3. A `Stated` "fast-state diffusion limit" on every fixed-memory and intermediate-clock rule.
4. The memory class from the readout filter's α (item 3's gap order).
