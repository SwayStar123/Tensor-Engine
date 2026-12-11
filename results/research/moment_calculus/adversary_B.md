# Adversary review of design B (certificate checking)

Labels: QUOTED (path:line), PROVED (argument checked by hand), CONJECTURE, MEASURED (command named). Research only; no tracked file touched; no Lean build run.

## 0. Verdict

Design B's soundness skeleton is plausible (certificates, one checker, `decide +kernel` has precedent in `Proofs/LearningRateTransfer/Instance/Window/Cert/*`). Its **coverage and deletion case does not survive**: measured coverage is a few percent of the candidate classes, not 35-45%, and several of its worked derivations (W1, W2, W7) replace proofs that are already 6-12 lines. The "linear Positivstellensatz" is not enough for the headline items (CS, W6, anything with division). The defeq-to-Generated-Prop claim is false as stated (`Ops.sumFin` is a fold). Net Lean size is a large increase for ~15-30 claims.

## 1. Numbered breaks

**B1. FATAL (value case): coverage is ~5-10%, not 35-45%.** MEASURED, sampled 20 (table §2): 0 clean YES, 2 conditional (#17 rope, #10 first conjunct), 1 partial (#18). Upper-bound screen (command §3): of 162 abstract-probability claims only 86 have none of {HasLaw, gaussianReal, exp/log/sign, volume.real, HasDerivAt, ∃, π, trig, tsum, `.map`}; of those only **40 use no Ops function other than `biasAdd`/`sumFin`**, and the rest need `Ops.linear` (23 claims, double index sums), `contract`, `attend`, `meanSquare`, `causalSoftmax*`. Reading the 40: weighted sums `∑ w_j (m+ξ_j)` (`convex_mean_plus_noise`), 4th moments with `iIndepFun` and index-coincidence cases (`weighted_sum_fourth_moment`), `∑_p ∑_i ∑_j` three-index sums (`batch_gradient_iid`), events/Paley-Zygmund, Doob intervals, floor/ulp (`stochastic_rounding_variance`). Realistic: **15-30 claims**, not 110-145. Design's own §7 says net-positive only above ~300 claims; at 15-30 it is a clear net loss (+3.7k proof +1k core vs. deleting ~100-300 lines, see B9).

**B2. MUST-FIX: "kernel forces `sem spec` defeq to the Generated Prop" is false for the shipped Props.** `Ops.sumFin n f := (List.finRange n).foldl (fun acc j => acc + f j) 0` (`formal/TensorEngine/Ops.lean:52`); equality with `∑ j, f j` is the *propositional* lemma `sumFin_eq_sum` (`OpsReal.lean:41`). Generated Props use `Ops.sumFin` (`Generated/Positivity.lean:36`, `Sums.lean:20`), `Ops.biasAdd`, `Ops.tanhAct` (= `Scalar.tanh`, `Ops/Elementwise.lean:46`), and `∑` directly in other claims (`Sums.lean` equicorrelated, `SignStein.lean:11`). So `sem` must have one node per Ops function (59 distinct `Ops.*` in the 162 abstract claims, MEASURED §3) and each node needs its own integrability / measurability / polynomial-expansion lemma in the *verified* side. That is per-primitive knowledge accumulating in the core, against "no growing set of hooks" and "knowledge lives in per-primitive rules". Also binder shape must match exactly: `∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure volume]`, `MemLp X 2` with ENNReal literal `2`, hypotheses in the claim's own order, `let`-bound `u`/`J` (`adam_sde_*`), `∀ i (f : _ → ℝ), Measurable f → (∃ C, …)` (`Generated/Dropout.lean`, `dropout_noise`). Elaboration defeq of `sem spec` against that is a per-claim unification risk, and consumers apply the theorem as a function: `rms_norm_output_lower_identity_holds.{0}.1 (n N) (eps N) …` (`Proofs/RuleCheck/Link9.lean:99`, `LinkBundles.lean:146`); they depend on exact binder order and universe. Fix: only migrate claims whose Prop is *printed from* `sem` and update consumers; costs the statement readability of the Generated docs.

**B3. MUST-FIX: the "linear Positivstellensatz" does not prove Cauchy-Schwarz, W6 or anything needing a data-dependent instance.** PROVED: with `a=E X², b=E Y², c=E XY`, the only pointwise-nonneg instances are `E(sX+tY)² = s²a+2stc+t²b ≥ 0`. To get `c² ≤ ab` take `s=b, t=-c`: `b(ab-c²) ≥ 0`. The step "b>0 ⇒ ab-c² ≥ 0" is a division / case split, and `b=0 ⇒ c=0` needs another instance with `t=-(a+1)/(2c)`; neither is a nonnegative linear combination with constant multipliers. So "norm atoms make CS polynomial" is circular: `α²=EX²`, `α≥0` are sound (they are true for `α=√EX²`; soundness is fine), but `|E XY| ≤ αβ` still needs the discriminant rule. The design's "λ-family discriminant rule" (W6) is thus not a fixed rule inside the Positivstellensatz: it is a new meta-rule "(∀λ>0. Pλ²-2Qλ+R ≥ 0) ⇒ Q² ≤ PR (incl. P=0 ⇒ Q=0)" whose premise is a *universally quantified family of moment inequalities*, each proved by a pointwise (type-C) certificate parametric in λ. W6 also needs the pointwise inequality `λt²+s(1+s)/λ-2s ≥ 0` where `t=tanh X` is a new symbol linked to `s=X²` by the *pointwise* side fact `t²(1+s) ≥ s` (not in design A's side-fact list, which has only Boolean and sign²=1) and `λ` rational in atoms (`λ=a/T`, or multiply through by `aT`). Net: three layers (A, C, a quantified rule) interlocked; "A is one schema" is not true.

**B4. MUST-FIX: pointwise-nonneg ⇒ nonneg expectation is only decidable for sums of squares; no abs/min/max atoms.** The (S) axiom is certified by an explicit square `q²` (SOS), fine, but then each claim's `q` family must be guessed by the untrusted searcher with atom-valued coefficients (the Gram/CS cases above). Non-polynomial pointwise facts are common: `centred_sum_noncancel` needs `|A| ≤ (|A+B|+|A-B|)/2` pointwise (`Generated/Positivity.lean:53`), `silu`/`gelu` abs bounds, `E|A|`. Design A has no |·| symbol, no ordering rule `|x|≤y ⇔ …`. The sign/`Real.sign` atoms (W5) likewise need per-function a.e. rules.

**B5. MUST-FIX: division and zero conventions are not representable.** "Poly with Int coefficients" has no inverse. Needed: `m x / q` (W4, with `0<q`), `(1 - 1/n)·(…/n)` in `centred_mean_square` with **no `0<n` hypothesis** (Lean `x/0=0`; the identity holds at n=0 only because both sides are 0), `(∑ w)²/…`, `1/(2K)` in `sign_noncancellation_counterexamples`, `/ (Real.sqrt … + e)`. W4's "rational-function identity in q with q>0, certificate states the cleared form" hides: inverse atom `qinv` with `q·qinv=1` only under `q≠0`, and `n·ninv = if n=0 then 0 else 1` (case split). Not specified, not costed.

**B6. MUST-FIX: sums are not atoms.** W2/W3/W5 call "aggregate rules" (`single_le_sum`, card of off-diagonal `n(n-1)`, sum of nonneg family, constant sums `K s²`, `∑ if i=j then 0 else …`). That is a first-order theory of `Fin K` sums, with ∀-quantified hypotheses matched against atom families, not a polynomial identity. It covers one-index sums with fixed coefficient patterns. Weighted sums (`∑ w_j u_j`, `(∑ w)² m² + (∑ w²) s²`), matrix sums (`∑_i ∑_c W_ic w_c`, `Ops.linear`), three-index sums and `Fin (h+h)` with `castAdd/natAdd` (`rope_pair_zero_cross_moment`) need a separate sum calculus per shape. Estimated A+ (100 core / 500 proof) is not credible for that.

**B7. MINOR: W1-W5 mostly verify, with the caveats above.** Redone by hand against Generated text:
- **W1** (`Generated/Positivity.lean:25-30`): PROVED all three conjuncts. `ρ(a+b)+2c = ρ(α-β)²+2(c+ραβ)`; second `ρα²+β²+2c = ρ(α-β)²+(1-ρ)β²+2h`. Needs `E X² ≥ 0`, `√(ab)=αβ`, the integrability of `XY` from `MemLp 2` (Hölder) and `Ops.biasAdd` unfolding. Multipliers are degree-3 products (ρ·square, (1-ρ)·square, with `1-ρ ≥ 0` the *conjunct's own premise*): candidate family must include premises of implications. Existing proof: 9 lines (`Proofs/Positivity.lean:32-40`) + 83-line `Positivity/NonCancel.lean` shared with `sum_lower`.
- **W2** (`Positivity.lean:36-41` Generated): certified, uses sum rules (B6). Existing: 7 lines + lemma.
- **W3**: equality by ideal membership; fine; needs `∑_j E ξ_j = 0`, `K²m²` from `(∑_i m)(∑_j m)`, `∑_j s²=K s²`.
- **W4** (`Generated/Dropout.lean:19-29`): all three conjuncts true; needs `IndepFun m (x²)` via `IndepFun.comp` (not only `IndepFun m x`), `x²` integrable from `MemLp x 2`, `m²=m` pointwise, and B5. The *noise* claim keeps the `∀ f measurable bounded` and vector-valued `IndepFun` conjunct outside the calculus (design admits ≈100 lines stay).
- **W5** (`Generated/SignStein.lean:11-16`): conclusion matches (`↑n + ↑n*(↑n-1)*μ²`). Needs the a.e. rule (`∀ᵐ G ≠ 0`), `IndepFun.comp` on pair-valued symbols with a measurable `(x,g)↦x·sign g`, integrability of `Y_j` from `AEMeasurable G` (so the "closed syntactic measurability judgement" is a typing system for a.e.-measurability and integrability of op compositions, not a syntactic check), and off-diagonal count. Feasible but it is the sort of rule that costs the 198 lines it replaces.
- **W6**: see B3; conjunct 1 only; conjuncts 2-4 see B8.
- **W7**: `|tanh z| ≤ |z|` is one conjunct of `act_bounded_forward` (`Generated/Elementwise.lean:46`, ~dozens of conjuncts for gelu/silu/relu6/hardswish). Existing proof of the key fact is 6 lines using Mathlib `Real.self_le_sinh_iff` (`Proofs/ActLower/Pointwise.lean:24-30`). No claim is deleted by certifying one conjunct.

**B8. MUST-FIX: Gaussian part (B) is mis-scoped in both directions.**
- Not usable as written: `Core/GaussApi.lean` `run` calls `expect prog k [] G pts` with an **empty box** (`GaussApi.lean:75`), so the protocol has no parameters; the instruction set is `rat, pi, x, +, -, *, neg, sq, inv, sqrt, exp, tanh, erf, sin, softplus`: **no abs, max, min, sign, relu, log, cos**. So relu6/relu/abs/leaky/orthant claims are outside `expect`; `act_relu6_lower`, `act_abs_forward`, `act_leaky_relu_forward` need closed-form schemas the design does not list as proved.
- Touching at the box end: `v/(1+3v) ≤ E tanh²(√v z)` has equal value (0) and equal first derivative (1) at v=0; a box enclosure containing v=0 cannot certify it (CONJECTURE: needs a Taylor-remainder rule).
- Too pessimistic elsewhere: the existing proof does not use box+tail for `v/(1+3v)`: it specialises conjunct 1 with `E z²=v, E z⁴=3v²` (`Proofs/ActLower/Check.lean` table, `bracketOk .tanhSq`, closed form checked by rational tests). The upper bound `1-1/√(1+2v)` is pointwise `tanh² ≤ 1-e^{-z²}` (`Pointwise.lean:88`, uses Mathlib `Real.cosh_le_exp_half_sq`) plus the closed form `E e^{-z²}=(1+2v)^{-1/2}`; design wrongly lists it as not certifiable, but the pointwise part is not a derivative chain either (B9).
- The most reusable Gaussian check already exists: `ActLower.bracketOk` + `bracketOk_sound` (`Proofs/ActLower/Brackets.lean`), and `Proofs/Coefficients/Atoms.lean` consumes it; `act_gaussian_brackets` (sample #4) is the soundness claim of that checker, not a derivation B would replace. No claim proof uses `Core.Interval.expect` yet (only `Proofs/Core/Axioms.lean:131`).

**B9. MUST-FIX: derivative-chain certificates (C) are not guaranteed to terminate.** The design says chains end in sign-definite polynomials "no limits needed for exp-polynomials". CONJECTURE (counter-pattern): `e^{x²/2} - cosh x ≥ 0` (needed by `exp_neg_sq_le_sech_sq`, `Pointwise.lean:88-97`): `f' = x e^{x²/2} - sinh x`, `f'' = (1+x²)e^{x²/2} - cosh x`, the ring `ℚ[x,e^{x²/2},e^x,e^{-x}]` grows, no degree drop (`d(x^k E)` keeps the x-degree). The shipped proof uses a Mathlib lemma instead. Without a termination/degree measure the searcher can loop or fail; and where the tail needs a limit (erf/gelu, as the design admits) the "one named lemma" is an axiom-shaped rule that must be proved. Also `d tanh = 1 - tanh²` is not in the ring ℚ[z,E,E⁻¹] unless tanh is rewritten as a quotient (poles at E+E⁻¹=0 never occur, but positivity of denominators must be certified).

**B10. MUST-FIX: deletions are mostly blocked or mismeasured.** Greps (`grep -rl "import TensorEngine.Proofs.<M>$" formal/TensorEngine`):
- `Proofs/Positivity.lean` (485): contains `*_scaling_holds` (exponent readings, not moment claims), witnesses (`centred_sum_noncancel_rademacher`, `fresh_weight_conditioning_witness`), Gaussian kurtosis, and one-line shells over `Proofs/Positivity/{Norm 345, Attention 123, Elementwise 198, Conditioning 289}` which are Ops-specific (norm/attention) and untouched by B. The A-class theorems are 6-10 lines each (e.g. `Positivity.lean:32-55`). "≈300 deletable" is unsupported; realistic ≈50. `Positivity` is imported by `Proofs/RuleCheck/Link9.lean`, `LinkBundles.lean` (use `…_identity_holds` by name and binder order).
- `Proofs/Sums.lean` (167): only imported by `Axioms/Sums.lean`, so deletable, but `equicorrelated_sum` and `centred_mean_square` need B6 shapes.
- `Proofs/Dropout.lean`: used by `Proofs/RuleCheck/LinkDropout.lean` (`dropout_forward_identity_holds`, `…noise…`); `Dropout/Basic.lean` is imported by `Dropout/Pair.lean`.
- `Proofs/ActLower/Pointwise.lean` is imported by `Proofs/VardimReal/RealWitness.lean` (uses `ActLower.continuous_tanh`), `Proofs/Programs/Training/ActTail.lean` (`ActLower.siluVjp_one`), `ActLower/{Moments,Gaussian,Compose}.lean`; `ActLower/Moments.lean` by `Proofs/TP4Class/Analytic/Stability.lean:1186` (`ActLower.gauss_sq_le`); `ActLower/Gaussian.lean` by 6+ limit/program files; `ActLower/Brackets.lean` by `Coefficients/Atoms.lean`. These are *library lemmas of the limit proofs*, not claim bodies. Cannot be deleted by certifying the moment claims.
- `Proofs/SignStein/SumMoment.lean` (198) is imported by `SignStein/Coherent.lean` (`offdiag_const`, `sq_sum_expand`, `sum_sq_of_moments`, `second_moment*`).
Corrected deletion: ≈0.3-0.6k proof lines for 15-30 claims vs +3.7k proofs, +1k core.

**B11. MINOR: "single source" / "no Python twin".** The searcher is untrusted (fine), but to emit LP rows it must expand `E[(∑X)²]` etc. exactly as the checker's normaliser does, a Python reimplementation of the Lean normaliser (divergence only rejects, so sound, but it is a twin of logic). The Python `Claim.moment=Spec(...)` printer must emit Lean text for `sem` (second twin: the claim's statement). Engine-read items that stay uncertified: the printed Spec (faithfulness of `sem` to the English statement; only the `rfl` check against old Props during migration, which B2 shows fails in general), the Python-computed constants inserted into Specs, and the credit mapping from coefficient to claim.

**B12. MINOR: `decide +kernel` scale is fine.** W1-W5 certificates are tens of terms; precedent: `Window/Cert/Hi2.lean:115-130` and 2445 uses repo-wide. Real risks are elsewhere: structural vs well-founded recursion in `Poly` normalisation (kernel does not reduce WF recursion well; use fuel), and the first kernel run of `Gauss.expect` under a box (not done anywhere yet).

**B13. MINOR: census numbers do not reproduce exactly.** Commands in §3. With regex `Tendsto|CvP|Programs|Trained|PNNet|Limits` on `lean`: limit 727 (design 761; no 3-7 token combination of the obvious keywords gives 761); abstract 162 (157); pointwise `Ops.` with an order relation 128 (101); pointwise identity without an order relation 5 (25; many "identity" ones are `HasDerivAt` or equalities of vectors and fell into the inequality bucket); Gaussian-only 26-33 (41). Total candidate classes 321 vs 324: consistent, class split not.

## 2. Sampled 20 (seed 0, `random.seed(0); random.sample(cand,20)`, cand = 321 non-limit claims of classes abstract/pointwise/Gaussian; script in §3; props in `scratch/adv_sample20.txt`)

| # | claim | class | certifiable by B? | reason |
|---|---|---|---|---|
| 1 | Routing/act_softplus_backward | pw | NO | `HasDerivAt` conjuncts; `meanSquare` over `Fin n` with deterministic sum monotonicity; no expectation |
| 2 | Capture/key_position_null | pw | NO | softmax shift invariance, matrix `∑` identities, `Ops.contract`; no probability |
| 3 | Norm/l2_norm_backward_adjoint | pw | NO | `HasDerivAt` of sums of Ops outputs |
| 4 | ActLower/act_gaussian_brackets | gauss | NO (already done) | it is the soundness statement of `bracketOk`; B would not replace it |
| 5 | AdamSde/adam_sde_linear_response_uniform | abs | NO | iid Gaussians, `1/∑c(s+ξ)²` integrability hypotheses, sqrt ratio, `r²` Taylor bound |
| 6 | AdamSde/adam_sde_centring | abs | NO | needs symmetry of the joint law (`Measure.map`, `iIndepFun`+`HasLaw`) |
| 7 | StepConstants/sink_softmax_backward_second_moment | abs | NO | moment half (E(∑c_j dP_j)²=σ²∑c_j²) fits A, but the coefficients are `Ops.causalSinkBackRow` expressions and the closed form is a softmax-specific sum identity (B6) |
| 8 | ErfBridge/erf_bridge_continued_fraction | pw | NO | numeric continued fraction, 1e-18 bounds |
| 9 | ShiftExp/shift_expectation_nonvacuity | gauss | NO | `∃` witness with Gaussian integral of an existential `F'` |
| 10 | Recurrence/delta_rule_shared_projection | abs | PARTIAL | conjunct 1 (quadratic form expansion, double sum, hypotheses give `Ck·Cv`) fits A+B6; conjuncts 2-3 are a deterministic Gram-matrix inequality `(∑w)² ≤ r ∑∑ w w C²` (linear algebra) |
| 11 | FilterStates/sde_fixed_stationary_state | pw | NO | `tsum` over ℕ, ℤ-indexed sequences |
| 12 | Positivity/l2_norm_backward_lower_init | abs | NO (borderline) | `E meanSquare(l2normVjp …)` is a bilinear form in `u` with coefficient matrix depending on `x`; needs expansion of `Ops.l2normVjp` and index algebra with `x_i x_j` (B6); second conjunct needs division by `n`, `n+eps` |
| 13 | AdamSde/adam_sde_ema_rho | pw | NO | geometric sum over `Finset.Icc 1 t`, symbolic `t`, `b^t` |
| 14 | Elementwise/lerp_backward | pw | NO | `HasDerivAt` + `/ n` + meanSquare algebra |
| 15 | Coefficients/fixed_norm_output_lower | abs | NO | Gaussian marginal + `meanSquare/(meanSquare+ε)` concentration with `√(2dε(1-δ)/(πvδ))` |
| 16 | Elementwise/act_sqrt_forward | pw | NO | deterministic `Fin n` averages; `mean(x)² ≤ mean(x²)` is a finite Jensen over a uniform measure not in the language |
| 17 | SignFlip/rope_pair_zero_cross_moment | abs | CONDITIONAL | moment algebra with `c²+s²=1`; but `Ops.rope` at `Fin.castAdd/natAdd` indices must be unfolded by a per-op lemma (B2) |
| 18 | ActLower/act_relu6_lower | gauss | PARTIAL | placeholders `{k_*_coef}` are engine constants (fine); upper bound by pointwise `relu6² ≤ relu²` plus closed form; lower bound ∀v unbounded needs tail; relu6 not in `Instr` set (B8) |
| 19 | AdamSdeVariants/adam_sde_scaled_linear_response | abs | NO | as #5 |
| 20 | SignStein/sign_noncancellation_counterexamples | abs | NO | events (`volume.real`), `Real.sign`, `∑` over `Fin (2m)` with `if`, an interval measure |

Result: clean YES 0/20, conditional 1, partial 2 (≈0-15%); 95% interval for clean-YES share with 0/20 is [0, 14%] (rule of three, 3/20). Design's 35-45% (7-9/20) is rejected.

## 3. Commands used

```
cd results/research/moment_calculus
python3 - <<'X'   # classes
import json,re; d=json.load(open('claims.json')); lim=re.compile(r'Tendsto|CvP|Programs|Trained|PNNet|Limits')
# limit=727; abs (MemLp|IndepFun|∫ ω)=162; Ops.-no-∫ with order relation=128, without=5; gaussianReal-only=26 (33 incl. Ops.-bearing); other=373
X
# sample: cand = non-limit claims matching abs / (Ops. and no ∫) / gaussianReal-only (321); random.seed(0); random.sample(cand,20)
# feature screen: abs claims excluding HasLaw|gaussianReal|Real.exp|Real.log|Real.sign|volume.real|HasDerivAt|∃|Real.pi|Real.cos|Real.sin|tsum|∑'|.map -> 86
# of which Ops. set ⊆ {biasAdd,sumFin} -> 40;  distinct Ops.* in abs claims -> 59
grep -n "def sumFin" -A2 formal/TensorEngine/Ops.lean                      # foldl, not ∑
grep -rl "import TensorEngine.Proofs.ActLower.Pointwise$" formal/TensorEngine
grep -rl "import TensorEngine.Proofs.SignStein.SumMoment$" formal/TensorEngine
grep -n "expect prog" formal/TensorEngine/Core/GaussApi.lean               # empty box []
```

## 4. Corrected coverage and economics

| Quantity | Design B | Adversary |
|---|---|---|
| claims certifiable | 110-145 | 15-30 (upper bound 40 by feature screen, of which ≥10 hit B5/B6/B4) |
| deleted proof lines | 1.5-2.5k | 0.3-0.6k (library lemmas used by limit proofs stay) |
| added | ≈1k core, 3.7k proofs | not smaller; sum calculus (B6), abs/division atoms (B4, B5) and per-Ops nodes (B2) add to it |
| per-new-claim cost | "nothing" | still a Spec, plus a rule whenever the shape is new |

## 5. What survives

- Checker shape (Cert-style: untrusted searcher, exact dual, `decide +kernel`) and its precedent are sound; norm atoms `α²=E X², α≥0` are sound.
- W1, W3 verify exactly as stated; W2, W4, W5 verify given sum rules, inverse atoms and the a.e.-comp independence rule.
- A narrow, honest core: *polynomial moment identities and inequalities with single-index `Fin K` sums, Boolean masks and pairwise-independence factorisation* (non-cancellation, uncorrelated/independent sums, dropout, sign-sum): ~15-30 claims. Worth building only as the **moment-expansion normaliser** (bilinear expansion with aggregates + independence rewriting), without the Gaussian layer, without type-C derivative chains, and with the discriminant rule as one named lemma proved by hand.
- Gaussian: keep `bracketOk`-style closed-form-plus-monotonicity (already shipped) rather than box+tail.
