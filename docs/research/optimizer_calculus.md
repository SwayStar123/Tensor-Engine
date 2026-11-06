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
- per-state-variable grades instead of `output_homogeneity`;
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

Interpretive; *derived here* = ours, unreviewed. Anchors `[p15 (n)]` = equations of `origin/pro-answers:pro_answers/p15.txt`
(unverified answer). Checked by hand: Lemma 4 (4.4)–(4.6), Lemma 3 (4.2), (7.19)–(7.20). Not re-derived: Theorem 7.3's
proof, (4.8)–(4.9). Exponents below are in h = B/D at weak force (A ~ σD^-1/2, noise σ_B = σB^-1/2, A/σ_B = h^1/2).

**The rule.** Lemma 4 is moment bookkeeping: with U = s_B h^u (h^s b + V) and lr = s_B^-1 h^r, finite drift and
covariance force r = (1+α)/2 − u, s = (1−α)/2 [p15 (4.6)]. In the engine's variables (m the mean-response exponent,
Γ the per-step integrated covariance) drift is r = h − m and (4.6) is `_has_joint_scaling` 2m − Γ = h. So the fixed
branch already is (4.6) at α = 0, and the slow branch (lr = h − u, u read at the mean scale a) is (4.4) at α = 1, s = 0.
*Derived here:* for a readout T of degree q of one filtered state R = Σ f_j g_{k−j} (f_j ≥ 0), with the filter's
squared-weight exponent v = α h, v = exponent of max(Σf²/(Σf)², B/D) (`_averaging`'s quantity):
m = A + (q−1)(b + v/2), Γ = 2q(b + v/2) − v, so 2m − Γ = 2(A − b) = h for every α and q: weak force makes (4.6)
automatic, given a nonzero linear susceptibility. Γ's form: for q = 1 it is the DC gain (exact); for nonlinear T,
Mehler's expansion Cov(T(R_0), T(R_j)) = Σ_k ρ_j^k ‖J_k T‖² (Gaussian R, one temporal filter, any Σ) gives
ρ_j ‖J_1T‖² ≤ Cov ≤ ρ_j Var T for ρ_j ∈ [0, 1], so Σ_j Cov ≍ Σ_j ρ_j iff J_1 T ≠ 0, the same condition as a nonzero
mean susceptibility. Negative taps (MARS's prefilter, a high-pass two-EMA) break the sandwich: state or refuse there.

**α per memory primitive** (from Σf²/(Σf)², 1 − β_i ≍ h^{a_i}):

| primitive | α | note |
|---|---|---|
| EMA, fixed β | 0 | |
| EMA, gap h^a, 0 < a < 1 | a | [p15 (4.3)] |
| EMA, slow (a = 1) | 1 | |
| beyond horizon (a > 1) | 1 | bias-corrected: running average [p15 Lemma 3]; uncorrected adds gain K^{1−a} (`_filter_gain` already) |
| heavy ball / Nesterov sum (m' = βm + g) | a | plus DC gain h^-a, so u = −a/2 for a linear readout |
| Muon's Nesterov EMA (1−β², β²(1−β)β^j) | a | |
| Lion argument β1 m + (1−β1) g, m on β2 | min(2a1, a2, 1) | Σf² = (1−β1)² + β1²(1−β2)/(1+β2) [p15 (7.20)] |
| AdEMAMix numerator | irrelevant | linear readout: r = 1/2 − gain for every α |
| hybrid (fast m, slow v) | 0 | from m's filter; linear in m only [p15 Cor. 7.2] |

So a scale-invariant readout (u = 0) gives lr ∝ h^((1+α)/2): K^-1/2 fixed, K^-3/4 at a = 1/2, K^-1 slow; a linear one
gives h^(1/2) times s_B^-1 and its gain, whatever α. **The memory class must come from the readout's α, not a state's β:**
Lion with fixed β1 and slow β2 has α = 0 (lr ∝ (B/D)^1/2), not the slow class's B/D.

**Engine today** (`schedule(transform_rule_data(T, memory_class=m), TrainingScale.weak_force())`, 2026-11-06):

| transform | fixed | slow | hybrid | (4.6) says |
|---|---|---|---|---|
| sgd (heavy ball) | B D^-1/2 | B² D^-3/2 | refused | agree (r = 1/2 + a, s_B^-1 = B^1/2): refactor |
| adam, adam_factored, adam_mini_*, ademamix, mars_adam, *_clipped(_relative) | B^1/2 D^-1/2 | same | same | agree: refactor |
| shampoo, soap | undetermined | B^1/2 D^-1/2 | same | linear readout, but a correlated Gram state: outside the single-filter rule; keep |
| lion / sign, mars_lion, adam_trust, sgd_trust, balanced | undetermined | B D^-1 | refused | slow agrees; fixed: (B/D)^1/2 (item 4) |
| muon, muon_rms, mars_muon | undetermined | `Orthogonal(memory_class="slow")` B D^-1 (a rule-data override keeps β = 0.95 and refuses) | refused | slow agrees; fixed: item 4 |
| Dual spectral / columns / rows / sign | undetermined | B D^-1 | — | as Muon / Lion |
| muon_rows_moment_rms, sign_muon_entry_moment_rms | undetermined | B D^-1 | **B D^-1** (override only) | hybrid **wrong**: a degree-0 readout of a fast m has m = h/2, lr = (B/D)^1/2; the hybrid branch is valid only for output[0] = 1 (Cor. 7.2's exact corrector needs a linear numerator) |
| any, custom clock (B/D)^a | undetermined (needs a declared response) | | | derivable from the filter as above |

**Item 4: what certifies the fixed-memory weak-force rule.** p15 §7 (Theorems 7, 7.3, Cor. 7.1, 7.2) proves ODE
limits for increments H/K, i.e. lr ∝ 1/K at a fixed nonzero force [p15 (4.7)]; its §9 limits say the K^-1/2 diffusion
scaling also needs centring / weak signal, a martingale limit and the correction drift. The engine's weak-force
schedule is that diffusion scaling, so **p15 does not prove what the engine needs.** *Derived here (sketch):* with the
Poisson decomposition (7.5) the martingale part has a Brownian limit (martingale FCLT) and the correction drift is
η²K·E[D_x u·T] = O(h^1/2) → 0 when the kernel depends on x only through the weak mean (constant Σ). The engine must
state this as an assumption ("fast-state diffusion limit: constant noise covariance, martingale FCLT"). What it can
check from structure:

| transform | bounded readout | χ = D E T at zero mean | α = 0 | output |
|---|---|---|---|---|
| Lion / sign, `Dual(sign)` | yes (F = 1) | 2φ(0)/sd > 0, closed form | yes (f ≥ 0) | derive (B/D)^1/2; state Gaussian innovations (existing law) and the diffusion limit |
| `Dual(rows/columns)` (unit-norm lines) | yes | PSD derivative (I − uuᵀ)/‖z‖ everywhere, PD in expectation for nondegenerate Gaussian *(derived here)* | yes | derive, same statements |
| exact polar (`Orthogonal`/`Dual(spectral)` with the exact option) | yes (√min(m,n)) | derivative PSD (kills only sym(Uᵀ E V)); PD in expectation under a nondegenerate Gaussian (kernel varies with R) *(derived here)*; = (E‖Z‖_*/nm) I at isotropic Σ | yes | derive, same statements |
| shipped quintic NS (Muon default) | yes, R_{j+1} ≤ |a|R + |b|R³ + |c|R⁵ | at isotropic Σ a positive scalar (the quintic is > 0 on (0, 1.2], *derived here*); under anisotropic Σ indefinite possible (derivative not PSD; findings 2026-10-31 sign change) | yes | Undetermined unless the user states isotropic innovations or picks a `monotone` orthogonaliser |

λ_min(Σ) > 0 and Lipschitz G (Theorem 7.3's (7.18)) are stated, never checked. Rates: Cor. 7.1's K^-1/2 needs a
compact state (a clipped gradient), so it does not cover raw Gaussian momentum; Theorem 7.3's K^-1/3 does. Both are
ODE-limit rates, usable only for a fixed-force family (lr ∝ K^-1 at fixed B, batch undetermined because the response
saturates nonlinearly in A√B/σ); the engine has no such family today (A3).

**Measured** (shipped `EngineOptimizer`, frozen quadratic, `python -m experiments.fuzz.optim grades`, 16 seeds, K0 = 128,
factors 1, 2, 4; claims from `optim.lemma4_lr`; 95% CIs with the calibrated SD inflation):

| case (a = 1/2) | path | (4.6) | measured |
|---|---|---|---|
| sign after EMA | fixed batch | −0.75 | −0.785 [−0.855, −0.715] |
| | fixed tokens | +0.75 | +0.789 [0.723, 0.855] |
| Adam | fixed batch / tokens | ∓0.5 | −0.530 [−0.592, −0.468] / +0.484 [0.417, 0.551] |
| heavy-ball SGD | fixed batch / tokens | −1.0 / +1.5 | −1.030 [−1.094, −0.966] / +1.517 [1.451, 1.583] |

Further (scratch runs, not in the CLI): heavy ball's closed form at a = 1/4, 1/2, 3/4 and K0 = 128–2048 lies within
0.04 of −(1/2 + a) along K (0.11 along B at a = 1/4, K0 = 128, shrinking to 0.02 at 2048); sign at a = 1/4: −0.60
[−0.66, −0.54] (K0 = 512, predicted −0.625), a = 3/4: −0.90 [−0.98, −0.83] (−0.875); sign at a = 1/2 with 64 seeds:
−0.773 [−0.801, −0.746] (K0 = 512), −0.785 [−0.809, −0.762] (2048), a small unexplained excess of ≈ −0.03 beyond the
CI (the band is calibrated only to K0 = 128); Lion with β1 = 0.5 fixed and β2 slow: −0.55 [−0.62, −0.47] / +0.56
[0.47, 0.65] (K0 = 128), −0.48 [−0.53, −0.42] / +0.53 [0.45, 0.61] (512), i.e. α = 0. Fixed-memory Lion and Muon
(μ = 0.5) were already measured at (B/D)^1/2 (`results/fuzz/REPORT.md` A10: B^+0.48±0.08, K^−0.57±0.10;
B^+0.51±0.12, K^−0.56±0.10). Muon with the exact polar factor waits for the orthogonaliser option (not on origin).

**Engine changes recommended.**
1. `sde.schedule`: one branch for every class of a transform declaring a degree q: v = `_averaging` of the readout
   filter's Σf²/(Σf)² exponent (read at two clock probes from `momentum_filter`, as `_filter_gain` reads its gain;
   refuse on a negative tap), m = A + γ + (q−1)(b + γ + v/2), Γ = 2q(b + γ + v/2) − v (γ the DC gain exponent),
   lr = h − m. Generalise `SDE_FIXED_MEAN_RESPONSE` / `SDE_FIXED_INTEGRATED_COVARIANCE` with a v input (v = 0 is
   today's claim, so fixed and slow outputs are unchanged: a refactor) and drop the custom-clock refusal where the
   filter is declared. The slow branch's `SLOW_MEMORY_RESPONSE` stays stated.
2. Hybrid branch: refuse unless `output_homogeneity[0] == 1` (fixes the override row above).
3. Declare `stationary_response_degree = 0` plus a susceptibility claim for sign (Lion, `Dual(sign)`), unit lines and
   the exact polar; new claims: sign's 2φ(0)/σ and arcsin covariance, Mehler's sandwich. Quintic NS stays None unless
   `monotone` or a stated isotropic law.
4. A new `Stated` "fast-state diffusion limit" on every fixed-memory and intermediate-clock rule (not proved by p15).
5. Read the memory class from α (item 3's gap order applied to the readout filter), so Lion (fixed β1, slow β2) is α = 0.
