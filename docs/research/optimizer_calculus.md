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
- NorMuon's rows moment rests on attainment for its eps; its full-row-rank guard reading needs the saturated branch,
  which capture does not entail, so no strict exponent order decides it.

## The upgrade from p9 / p15 (roadmap, 2026-11-05)

From the gpt-6-pro answers P9–P15 (unverified until formalised). P9–P13 all refute their targets:
scalar exponents and invariants don't compose; the exact objects are the tangent law (optimizers) and joint-law
summaries (architectures). The formulation-first follow-ups P14 (architectures) and P15 (optimizers) don't overlap.
The upgrade, with the fuzzer's optimizer side as the check (status after task 79):
- per-state-variable grades instead of `output_homogeneity`: done (`grades.py`);
- the accumulated-covariance exponent α, r = (1+α)/2 − u: done (`sde.schedule` at the weak force, α read off the
  executed filter at symbolic betas); measured K^−0.785 against −3/4 for sign at a = 1/2;
- β-clock transfer: the gap order classifies a declared clock (`calculus.gap_order`); the memory class stays declared
  (user ruling) and the linear rendering 1 − β' = f (1 − β) stays a stated convention (`BETA_CLOCK_KEPT`), not
  β_K' = β_K^((K/K')^a);
- fixed-β certificates: done for fixed sign / Lion / `Dual` / exact polar at the weak force, under stated
  certificates (the fast-state diffusion limit stated); p15's own averaging theorems rate ODE limits, not this one;
- a monotone orthogonaliser: done (`Orthogonal(orthogonaliser="exact_polar")`); the quintic stays refused;
- typed claims (exact / bounded / conditional / UNKNOWN): open.

Other engine-relevant P9–P13 claims to triage and formalise: γ = 1 − 1/(p+v) in the frozen-linear class; η* ∝
B^((d+1)/2) below the noise scale; λ_T = −log r / T, with log-parametrised decays needing no T power in their lr;
Laurent-polynomial exactness for polynomial programs.


## Accumulated covariance α and fixed-β certificates (task 79, items 2 and 4; 2026-11-06)

*Derived here* = ours, unreviewed. `[p15 (n)]`, `[p9 Thm n]`: answers p15, p9 (unverified). Checked
by hand: p15 (4.2), (4.4)–(4.6), (7.19)–(7.20); not Theorem 7.3's proof. h = B/D; weak force A/b = h^1/2 (b = σB^-1/2).

**Rule.** Lemma 4: U = s_B h^u (h^s b + V), lr = s_B^-1 h^r; finite drift and covariance force r = (1+α)/2 − u
[p15 (4.6)]; a fixed nonzero normalised mean (mean-dominated) keeps only the drift, η ≍ s_B^-1 K^-(1−u) [(4.7)]. With
lr = h − m (m: mean-response exponent), `_has_joint_scaling` 2m − Γ = h is (4.6): the fixed branch is α = 0, the slow
branch (lr = h − u at the mean scale) is (4.7). *Derived here,* noise-dominated only: a readout of grade p_a in one
filtered state (scale b + γ + v/2; γ its DC-gain exponent, v = α·h the exponent of max(Σf²/(Σf)², B/D)) and p_b in
concentrated states at scale b (Adam's sqrt(v): p_a = 1, p_b = −1) has

  m = A + γ + (p_a − 1)(b + γ + v/2) + p_b·b,  Γ = 2[p_a(b + γ + v/2) + p_b·b] − v,  2m − Γ = 2(A − b) = h.

Thus the DC gain contributes p_a γ to m and Γ/2. The asserted duration power applies to
lr × gain^p_a / Δ, not the raw first-moment amplitude. Co-scaling a norm damping leaves p_a = 0 for
a normalised step, just as for its undamped counterpart.

Adam: m = A − b, α drops out; sign: lr = h^((1+α)/2). Γ is exact for p_a = 1 (DC gain, any taps). For nonlinear T,
Mehler (Gaussian R, one temporal filter, ρ_j ∈ [0, 1]): ρ_j^{k0}‖J_{k0}T‖² ≤ Cov(T(R_0), T(R_j)) ≤ ρ_j Var T, k0 the
lowest nonzero chaos; with geometric ρ_j, Σρ_j^k ≍ Σρ_j/k, so any non-constant T has the filter's α. J_1T ≠ 0 is the
drift condition instead (Stein: D_μ E T(μ+R) = Σ^-1 E[T(R)R]): J_1T = 0 is refused for no drift. Negative taps keep
only the upper bound.

**α of executed filters** (exponent of (Σf)²/Σf² in K, capped at 1; 1 − β_i ≍ h^{a_i}): EMA fixed / gap h^a / slow:
0 / a / 1 (slow: [p9 Thm 14]); beyond the horizon: 1 (bias-corrected [p15 Lemma 3]; uncorrected adds gain K^(1−a));
heavy ball and shipped Muon's Nesterov (taps 1+β, tails β·β^j): a, sum-type (DC gain 1/(1−β), u = −a/2 if linear);
Lion's argument β1 m + (1−β1) g: min(2a1, a2) for a2 ≤ 1 [(7.20)], beyond it the run truncates the tail ((1/4, 5/4):
0); hybrid: 0 (v = 0 for the fast m). These exponents are exact, but where a fast α < 1 has its DC gain on a tail as
slow as the run (Lion at a2 ≥ 1, 2a1 < 1) `schedule` refuses: at a2 = 1 the limit is coloured (P47 4), beyond it a
parameter-only limit is unproved. The class is the
readout's α, not a state's β: Lion with fixed β1 and slow β2 is α = 0.

**Item 4.** p15's averaging theorems (7, 7.3, Cor. 7.1, 7.2) prove ODE limits, lr ∝ 1/K at fixed force; Cor. 7.2's
exact corrector also needs a numerator linear in the fast state. None covers weak force (§9: the K^-1/2 diffusion needs
a martingale limit and the correction drift), so **p15 does not prove the fixed-memory rule**; the engine states a
"fast-state diffusion limit" (*sketch:* (7.5)'s martingale part has a Brownian limit; the correction drift
η²K·E[D_x u·T] = O(h^1/2) for constant Σ; a moving Σ leaves a nonzero corrector drift, P47 (C), (FV)). *Derived here:* for T = ∇N, N a norm (sign: ℓ1; unit lines: row ℓ2; exact
polar: nuclear), χ = E ∇²N(R) is PD under a nondegenerate Gaussian R, since t ↦ E N(R + tv) smooths a slope jump
−N(v) → N(v) on every line.

| transform | output |
|---|---|
| Lion / sign, `Dual(sign / rows / columns)`, exact polar | derive (B/D)^1/2: degree 0, declared monotone and a unit ball's LMO checked (χ PD from it); Gaussian innovations and the diffusion limit stated |
| shipped quintic NS (Muon) | Undetermined, its non-monotonicity stated; under isotropic innovations χ = (E Σσ_i p(σ_i)/nm) I > 0 by equivariance and Stein (each step's p(x)/x = 3.4445 − 4.775x² + 2.0315x⁴ > 0), not built; the monotone option is `orthogonaliser="exact_polar"`. Not a norm gradient, indefinite under anisotropic Σ (findings 2026-10-31) |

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

**Sign's finite-K excess (a = 1/2).** For Gaussian innovations B cancels exactly (p16 §2): the run depends only on K,
h = 1 − β and H~ = H√D/σ, and both paths move only K (the B path at K0 spans K0/4..K0 at H~ = ratio·√K0; B at
K0 = 512 +0.790 [0.763, 0.817] vs −(K at K0 = 128, ratio 0.2) +0.795 [0.769, 0.821]). The rule is the λ = hK → ∞
limit. The excess is consistent with an O(H~²/λ) finite-memory effect (CIs overlap): the EMA's mean-to-noise ratio θ = H~((2 − h)/λ)^1/2 (0.5–0.9 at
K0 = 512) saturates the readout. `experiments/fuzz/sign_sde.py` (`optim sign-sde --steps K0 --ratio r`) keeps in
p16's SDE (9.3) the saturated drift 2Φ(θX) − 1, alone or with the saturated covariance h[(1 − μ²) + 2Σ_l Cov_l] at
the local mean; same-order corrections stay dropped (EMA lag, zero start), and the two variants differ by up to 0.15.
Measured (`optim grades --steps K0 --seeds 64 --ratio r [--warm] --case ", sign"`; the SDE's drift-only / with-
covariance slopes in brackets):

| K0, ratio (λ along K / B) | along K | along B |
|---|---|---|
| 128, 0.05 (11–23 / 6–11) | −0.752 [−0.817, −0.688] (−0.749 / −0.761) | +0.804 [0.727, 0.881] (0.748 / 0.769) |
| 128, 0.1 | −0.773 [−0.814, −0.733] (−0.751 / −0.776) | +0.794 [0.750, 0.837] (0.747 / 0.797) |
| 128, 0.2 | −0.795 [−0.821, −0.769] (−0.785 / −0.812) | +0.853 [0.826, 0.880] (0.777 / 0.860) |
| 128, 0.2, warm | −0.787 [−0.812, −0.761] | +0.809 [0.761, 0.857] |
| 128, 0.4 | −0.842 [−0.864, −0.820] (−0.860 / −0.900) | +0.893 [0.873, 0.914] (0.811 / 0.957) |
| 512, 0.1 (23–45 / 11–23) | −0.773 [−0.801, −0.746] (−0.773 / −0.782) | +0.790 [0.763, 0.817] (0.785 / 0.812) |
| 512, 0.1, warm | −0.767 [−0.794, −0.740] | +0.784 [0.758, 0.811] |
| 2048, 0.05 (45–90 / 23–45) | −0.765 [−0.795, −0.735] (−0.762 / −0.766) | +0.763 [0.735, 0.791] (0.773 / 0.782) |

Only 128/0.2, 128/0.4 and 512 along B (and 128/0.2, 128/0.4 along K) exclude ∓3/4; the rest are consistent with
the rule too. The drift-only SDE reproduces the λ ≥ 11 slopes; neither variant fits every row (128/0.4 along K lies
outside the bracket). The evidence the rule stands is the trend at fixed H~ = 2.26 along K: −0.795, −0.773, −0.765,
K0 = 2048's CI covering −3/4. At λ = 6–11 (K0 = 128 along B), a warmed EMA (`--warm`: 10 memories at lr 0 through
the shipped step), tested on one row, moved +0.853 to +0.809 (0.044 of the 0.076 excess over the drift-only SDE).
The K0 = 512 B row read +0.812 [0.775, 0.850] (band 0.023) on an older tree; the current tree gives +0.790 (band
0.011); not re-run on the old tree. Heavy ball's band does not cover a nonlinear readout's saturation;
`FAST_STATE_DIFFUSION_LIMIT` states it.

**Fixed memory (β = 0.5, K0 = 128, 64 seeds; `optim cases --case fixed-beta --seeds 64`).** Each named case is judged
on heavy ball's null in its own memory class (`case_null`; fixed: band 0.0066; hybrid: none, unjudged). Scope: the SD
inflation is the slow class's (1.55, selected on K0 = 32 / 128 comparisons, 16 seeds, with held-out FPR there); the fixed null has
no held-out FPR or coverage of its own, and Lion's own finite-size term is argued small, not calibrated (λ = K/2 ≥ 16,
θ ≤ 0.35). K / B: Adam −0.508 [−0.547, −0.468] / +0.506 [0.462, 0.549]; Lion −0.509 [−0.546, −0.473] / +0.514 [0.471,
0.557]; exact-polar Muon −0.482 [−0.531, −0.434] / +0.520 [0.467, 0.572], all consistent with (B/D)^1/2 to about ±0.04 (B cancels exactly, so the B columns repeat the K path over K0/4..K0, not an independent check); quintic Muon
(Undetermined) −0.478 / +0.549. A10's K^−0.56..−0.57 was within 16-seed noise (CI ±0.10).

**Shipped.** At the weak force (A = σ D^-1/2, noise dominant per step), `sde.schedule` reads v from the
executed filter at symbolic betas. Each head and tail coefficient is an exact rational function of the gaps.
`time.filter` groups polynomial terms by order B^b K^s in the parameter's units (K = D/B), dropping zero
groups at given base betas and otherwise certifying signs on the open unit square by Bernstein coefficients.
It sums the heads and each tail over the run (effective length min(K, 1/(1 − r))), and pairs tails for Σf².
The current `report_total` guarantee is eventual, not the all-k factor-two sandwich in the historical log.
It refuses crossing orders and possible cancellations. Even on fixed clocks the sum must be nonzero to read v.
A nonlinear readout of a filter faster than the run, in every class (hybrid too), derives only under the certificate
(degree 0, declared monotone, a unit ball's LMO, nonnegative weights at leading order, or on a fixed filter a stated
nonzero long-run covariance). Derived now: fixed Lion / sign / `Dual(sign / rows / columns)` (one ball, no max of
uses) / exact-polar Muon / fixed MARS-Lion, intermediate clocks. Refused: quintic NS (its refutation
stated; the isotropic-law option is not built), hybrid NorMuon / AdaMuon (no monotone map declared), MARS-Lion where
its second weight (1 + g) β1 (1 − β2) − g (1 − β1) leads negative (a1 < a2) or with a sign set by the base betas
(a1 = a2 < 1, unless they are given and make it positive). On the iso-horizon family with the mean dominant the
moving default clocks allow drift alone (p15 (4.7)); off it only a declared response can supply the match.
The core prefers open-box readings; an exact-base reading binds the rendered rule to those betas.

## Open (task 79)

- Formalise what the fixed-memory rules state: p16's nondegeneracy, the fast-state diffusion limit, polar PD (p9 Thm 10).
- Quintic Muon under a stated isotropic innovation law (χ > 0 by equivariance and Stein; not built).
- A declarable mixed clock (Lion β1 fixed, β2 slow): measured (B/D)^1/2, no memory class expresses it.
- Leading filter signs set by base betas that are not given (MARS-Lion at a1 = a2 < 1): refused between fixed and the
  run; a fixed filter with known ratio states a nonzero long-run covariance instead.
- The regime below the weak force (A < σ D^-1/2): no nondegenerate joint limit (p16 (A)); per-class conventions stand.
- Derive `below_damping_degree` / `noise_powers` from the grade records (still per-transform hooks).
- SOAP's degenerate eigenbasis: stated (`DEGENERATE_EIGENBASIS`), not derived.
- A Lean op and differential check for the SVD polar factor.
- The exact polar has no certified capture and no first-step coefficient certificate.
- Typed claims (exact / bounded / conditional / UNKNOWN).
- Linear vs clock-kept rendering: linear keeps heavy ball's absorbed gain but leaves (0, 1) at large f; the power form
  never leaves it but drifts the gain.
