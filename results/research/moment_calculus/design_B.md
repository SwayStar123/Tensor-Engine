# Design B: certificate checking for moment claims (research only; no tracked source touched)

Labels: QUOTED (path:line), PROVED (argument given here and hand-checked), CONJECTURE, MEASURED (command named).

## 0. Verdict

| Question | Answer |
|---|---|
| One schema for distribution-free claims? | YES for the polynomial-in-moments core (CS, variance, Jensen-as-Var, non-cancellation, uncorrelated/independent sums, dropout, sign-sums): a **linear Positivstellensatz over a moment vector** with a fixed rule library. NO for Hölder with non-integer exponents, PZ with free events, anything with unbounded sub-expectations of non-polynomial functions (those go to B2/B3). |
| Gaussian constants | YES at a point or a bounded box of parameters (existing `Core/Gauss.expect`, QUOTED `Core/Gauss.lean:133`, sound by `Proofs/Core/Gauss.lean:597` `expect_sound`, `∀ ρ ∈ box`). NO for the unbounded axis v→∞ without a separate tail certificate (see §5). |
| Pointwise op inequalities `∀ z` | YES when the op is in a differential ring closed under d/dz (exp, tanh, sigmoid, softplus via log, Gaussian factor): **iterated-monotone certificate**, not interval+tail (§3.C). Interval boxes alone fail at touching zeros (z⁴/3 for tanh²(1+z²)−z²). |
| "A new claim costs nothing"? | PARTLY. Cost drops to: write a `Spec` (the moment expression, ≈ the current Lean Prop) + run the untrusted searcher. Not zero: hypotheses/targets still have to be stated, and statement review moves to the one `sem` definition. |
| Size (estimate) | Core ≈ 950 lines, proofs ≈ 3,600, untrusted reifier ≈ 400 meta + searcher ≈ 700 Py. Precedent ratio proof:core 4.5x (below). |

## 1. Measured precedents (MEASURED: `wc -l formal/TensorEngine/{Core,Proofs/Core}/*.lean`)

| Component | Core lines | Proof lines | Ratio |
|---|---|---|---|
| Gauss expectation (Gauss.lean + GaussApi.lean 78; Proofs/Core/Gauss.lean) | 148 (+78 API) | 669 (+Cell 81, Dyadic 376, Midpoint 102, Elementary 866 shared) | 4.5x on Gauss alone |
| Cert checker (Cert.lean) | 1158 | 303 (+Replay 826, Linear/Structure/Scale proofs share the rest) | 1158 is mostly row construction, proofs thin because LP exactness is `Lp` |
| Elementary (exp, tanh, sin, softplus enclosures) | 186 | 866 | 4.7x |
| Whole Core / Proofs/Core | ≈5.9k | ≈10.8k | 1.8x overall, 4.5x for a numeric checker |

Soundness-theorem shape precedent (QUOTED `Proofs/Core/Gauss.lean:597`): `h : expect p k box G pts = .ok I → ∀ ρ ∈ box, Integrable ∧ I.Mem (∫ …)`. All three checkers below copy this shape.

## 2. Census of the data (MEASURED: python over `claims.json`, regex on `lean`; spans from `scratch/spans4.json`)

| Class (regex) | Claims | `_holds` body lines (spans, lower bound; library lemmas not counted) |
|---|---|---|
| limit / programs / Tendsto / CvP / Trained / PNNet | 761 | 1198 |
| abstract probability (`MemLp|IndepFun|∫ ω`, no limit) | 157 | 1116 (43 claims have spans) |
| pointwise `Ops.` inequality, no `∫` | 101 | 972 |
| pointwise `Ops.` identity | 25 | 222 |
| Gaussian (`gaussianReal`, no limit) | 41 | 247 |
| other (meta, witnesses, linear algebra) | 336 | 696 |

Within the 157 abstract-probability claims: 118 quantify over `Fin _` families, 59 use `IndepFun`, 22 `Real.sqrt`, 4 `volume.real` (events), 10 `MemLp _ 4`. Realistic certifiable share (CONJECTURE, from reading 20 statements): 35-45% of the 324 non-limit candidate claims, i.e. ~110-145 claims.

## 3. The three certificate languages

### A. Moment Positivstellensatz (distribution-free)

**Spec language** `MSpec`: random-variable symbols `X_i` (families `X : Fin K → Ω → ℝ` as indexed symbols), a pointwise polynomial/Ops layer `f(X_i(ω))`, expectation `E[·]`, side facts: `MemLp p` (integrability degree), `IndepFun` between symbol groups, `Boolean` (m∈{0,1}), a.e.-pointwise side facts (sign²=1). `sem : MSpec → Prop` is the Lean definition; it unfolds to exactly the current Generated Props.

**Normalisation (checked, not searched):** each `∫ ω, p(X(ω))` is expanded by integral linearity into **atoms** `E[monomial]` (`integral_add`, `integral_const_mul`), each atom legal only if its total degree is within the declared MemLp order (Σ aᵢ/pᵢ ≤ 1). Sums over `Fin K` expand by `Finset.sum_mul_sum` into two aggregate atoms: diagonal `S = Σ E Xᵢ²`, off-diagonal `C = Σ_{i≠j} E XᵢXⱼ` (counts n(n−1) by `card` rule). Norm atoms: `α_X = √(E X²)`, with `α² = E X²`, `α ≥ 0` (makes CS polynomial: `|E XY| ≤ α_X α_Y`).

**Certificate:** a list of terms `c_t · ∏ f_{t,k}`, `c_t ∈ ℚ≥0`, each `f` one of: (H) a hypothesis polynomial (≥0 or =0, ideal part with arbitrary polynomial multiplier), (Q) a square of a polynomial in atoms and parameters, (S) a *moment-axiom instance* `E[q(X)²] ≥ 0` (Gram/CS/Var/Jensen: the single axiom "pointwise nonnegative polynomial has nonnegative expectation"), (I) an independence rewrite `E[f(X)g(Y)] = E f · E g` (needs Integrable each; measurability side-judgement is a closed syntactic check, like `Core/Reads.lean`). Checker: expand to a normal polynomial over ℚ in atoms/parameters (`Poly` with Int coefficients, kernel `decide`), test `goal_poly = Σ c_t ∏ f` coefficientwise, and each used rule's side conditions (degree, independence groups, hypotheses present in the spec). Case splits (`min/max`, `ρ ≤ 1 →`) are a certificate tree.

**Searcher (untrusted, Python):** exact-rational LP (the engine's `solve` module) over multipliers `c_t` for a finite candidate family: hypotheses × hypotheses, hypotheses × {squares of atom pairs `(α−β)²`, `(X±λY)²`}, Gram 2×2 minors. Farkas dual = certificate, same design as `Core/Cert.lean`'s "x* + exact dual". No SDP needed because the square family is enumerated.

**Soundness theorem (statement):**
```
theorem moment_sound (s : MSpec) (c : MCert) (h : check s c = true) : sem s
```
i.e. for every `Ω`, probability measure, every assignment of symbols satisfying the spec's hypotheses, the goal holds. Proof obligations (PROVED-by-sketch, standard Mathlib): linearity of `∫` given integrability, `integral_nonneg` for the (S) axiom, `IndepFun.integral_mul_of_integrable`, `Finset.sum_mul_sum`, polynomial identity ⇒ value identity (`Poly.eval` homomorphism).

**Reconnection to the existing Prop (no trust in the reifier):** generated file emits `theorem X_identity_holds : X_identity := moment_sound spec cert (by decide +kernel)`. `spec` is produced by an *untrusted* meta-reifier from the Generated Prop; elaboration forces `sem spec` defeq to `X_identity` in the kernel, so a wrong reification fails to typecheck. Better, once the Python claim carries `moment=Spec(...)`, the Prop is *printed from* `sem spec` and the reifier is not needed. `decide +kernel` (not `native_decide`) evaluates `check`; `Poly` over `Int` keeps this fast. Parameters (`K`, `n`, `v`, `ρ`, `q`) are polynomial variables with hypotheses; ∀-uniformity comes from the certificate being an identity in them (Nullstellensatz/Positivstellensatz is uniform by construction, no sampling), the point being that no point-evaluation is used.

### B. Gaussian values and inequalities
Spec atoms `G(f, v)` = `∫ f d gaussianReal 0 v`. Checker = existing `Core/Gauss.expect` returning an enclosure `I` valid `∀ ρ ∈ box` (QUOTED `Proofs/Core/Gauss.lean:597`). Added layer (new, ≈120 core): enclosure-to-inequality (`I.hi ≤ rhs.lo`), equalities only when closed-form schema (Isserlis `E z^{2k}`, half-line `E relu`, `E|z|`) matches (rule table, each with its one Mathlib lemma). **Unbounded parameters**: only through (i) homogeneity rule (`G(f(c·),v)` = `G(f, c²v)`, scaling of Gaussian), (ii) monotonicity-in-v coupling rule for `f` even & |f| nondecreasing in |z| (proved once: `E f(√v z)` monotone via pointwise coupling), giving box `[0,V]` + monotone tail `v ≥ V` compared at `V`. Tails that need decay rate (see `act_tanh_lower` upper bound) are **not** certifiable this way.

### C. Pointwise op inequalities over ℝ (differential-ring certificate)
Spec atoms: ring ℚ[z, E, E⁻¹, …] with derivation `d z = 1, d E = E` (also `log` with `d L = 1/z`, Gaussian factor `d G = −z G`, `d erf = c·G`). Certificate to prove `P(z) ≥ 0 ∀ z ≥ a`: (1) ring identity rewriting P (the op's definition unfolded: tanh = (E−E⁻¹)/(E+E⁻¹)) to a polynomial in the atoms (checked by `Poly`), (2) `P(a) ≥ 0` by exact rational/`Ival` evaluation (`Core/Elementary` enclosures: exp, tanh, softplus, sin), (3) `dP` has a sign certificate by the same schema applied recursively on a lower-degree/lower-order polynomial (positivity of a polynomial in `E>0`: SOS or all-positive-coefficients check). Soundness (one lemma): `monotone_of_deriv_nonneg` + the syntactic derivation matches `HasDerivAt`. Tail arguments become *derivative chains terminating in sign-definite polynomials*, no limits needed for exp-polynomials; erf/gelu tails need a limit axiom (`E2/z → 0`), CONJECTURE: add as one named lemma.

## 4. Worked derivations (real claims)

All Props QUOTED from `claims.json` `lean`; Generated lines from `grep -n "def <name>_identity" formal/TensorEngine/Generated/*.lean`.

**W1 `noncancel_correlated`** (`Generated/Positivity.lean:16`; current proof `Proofs/Positivity.lean:32` 9 lines + lemma `Positivity.correlated_lower`).
Atoms `a=E X², b=E Y², c=E XY`, `α=√a, β=√b`, `√(ab)=αβ` (rule `sqrt_mul` on nonneg atoms). Hyp `h: c+ραβ ≥ 0`, `ρ ≥ 0`. `E(X+Y)² = a+b+2c` (biasAdd unfold + linearity).
Conjunct 1: `E(X+Y)² − (1−ρ)(a+b) = ρ(α−β)² + 2h` (identity in `α,β,c,ρ`; with `a=α²,b=β²`). Conjunct 2 (`ρ≤1`): `E(X+Y)² − (1−ρ)a = ρ(α−β)² + (1−ρ)β² + 2h` (verified by expanding: ρα²−2ραβ+ρβ²+β²−ρβ²+2c+2ραβ = ρα²+β²+2c ✓). Conjunct 3 symmetric. Certificate = 3 coefficient lists, all rational; checker verifies identities and `ρ≤1` as extra nonneg fact. Result: **all three conjuncts certified**, Σ cost ≈ 3 LP rows. No Positivstellensatz degree > 2.

**W2 `noncancel_sum`** (`Generated/Positivity.lean:32`; proof `Proofs/Positivity.lean:48`, 7 lines).
Aggregates `S, C`; expansion `E(∑X)² = S + C`; family hyp `∀i≠j, 0≤E XᵢXⱼ` ⇒ aggregate rule `C ≥ 0` (sum of nonneg family). Goal₁ `E(∑)² − S = C` (coefficient 1 on `C≥0`). Goal₂ `E Xᵢ² ≤ S` by rule `single_le_sum` with `E Xᵢ² ≥ 0` (S-axiom with `q = Xᵢ`). Uniform in `K` because only aggregate rules are used. Certified.

**W3 `sum_of_mean_plus_noise`** (`Generated/Sums.lean:13`; proof `Proofs/Sums.lean:44`, 8 lines).
Equality, ideal-membership (Nullstellensatz degree 1): `E(∑(m+ξⱼ))² = K²m² + 2Km·ΣEξⱼ + (Sξ + Cξ)`; hyps `ΣEξⱼ = 0`, `Cξ = 0` (from `∀i≠j E ξᵢξⱼ=0`), `Sξ = K s²` (from `∀j E ξⱼ²=s²`, card rule). Certificate: multipliers `2Km`, `1`, `1`, `1` for the four equalities. Certified.

**W4 `dropout_forward`** (`Generated/Dropout.lean:12`; proofs `Proofs/Dropout.lean` 154 + `Dropout/Basic.lean` 113).
Boolean atom `m` (`m²=m`), `E m = q`, `IndepFun m x`. (1) `E[m x/q] = E m E x / q = E x` by (I). (2) `(m x/q)² = m x²/q²` pointwise via Boolean rule; `E = E m · E x²/q² = E x²/q`; `1+(1−q)/q = 1/q` is a rational-function identity in `q` with `q>0`: certificate states the cleared form (multiply by `q²`), checker verifies. Integrability: `MemLp x 2` ⇒ `x²` integrable, `m` bounded. Certified (3 conjuncts).

**W5 `sign_response_sum`** (`Generated/SignStein.lean:11`; `SignStein.response_sum` in `Proofs/SignStein/SumMoment.lean`, 198 lines).
`Yⱼ = Xⱼ·sign(Gⱼ)`. Side fact (pointwise, a.e.): `sign(g)² = 1` for `g≠0` (spec fact, `∀ᵐ`). `E Yⱼ² = E Xⱼ² = 1` (a.e. rewrite rule). For `i≠j`: pair independence + `IndepFun.comp` with measurable `(x,g)↦x·sign g` (the measurability judgement closes syntactically; `AEMeasurable G` is in the hyps: the rule must be the a.e. variant) ⇒ `E YᵢYⱼ = μ²`. Expansion `E(∑Y)² = n + n(n−1)μ²` by the aggregate rule with off-diagonal count `n(n−1)`. Certified; this is the claim where the *independence-with-composition* rule earns its soundness proof (`IndepFun.comp` plus integrability of `Y`).

**W6 `act_tanh_lower`, first conjunct** (`Generated/ActLower.lean:19`; proof `Proofs/ActLower.lean:27` plus `ActLower.tanh_sq_lower_moments`).
`(E X²)² ≤ (E X²+E X⁴)·E tanh²X`. Needs the pointwise fact `tanh²z(1+z²) ≥ z²` (C-schema) **and** a λ-AM-GM moment step. Pointwise (C): with `E=e^z`, `tanh²(1+z²) − z² = (sinh² z − z²)/cosh² z`; `sinh z − z ≥ 0` on `z≥0` by derivative chain `d(sinh z − z)= cosh z − 1 ≥ 0`, `cosh z − 1 = (E−1)²/(2E) ≥ 0` (all-square certificate), base value 0. Moment step: for each rational `λ>0`, pointwise `2z² ≤ λ tanh²z + z²(1+z²)/λ` (from the pointwise fact and `s(λ−(1+s))²/(λ(1+s)) ≥ 0`, polynomial in `s=z²`), integrate: `2a ≤ λT + (a+q)/λ`. To conclude `a² ≤ T(a+q)` the checker needs the quantified rule "`Tλ²−2aλ+(a+q) ≥ 0 ∀λ>0` ⇒ `a² ≤ T(a+q)`" (the discriminant lemma; `T=0` case included by letting λ→∞). That is a **new named rule** (≈30 proof lines), so W6 is certified only after the A-library has the λ-family axiom. Second..fourth conjuncts (Gaussian bounds): `v/(1+3v)` and `k·min(v,1)` lower bounds: box `[0,V]` by B plus monotone tail; upper bound `1 − 1/√(1+2v)` : tail **not certifiable** (§5).

**W7 (pointwise, C) `|tanh z| ≤ |z|`** (e.g. `Elementwise`/`ActLower` pointwise lemmas; `Proofs/ActLower/Pointwise.lean` is 254 lines): `f = z − tanh z` on `z≥0`, `f(0)=0`, `f' = 1 − (1−tanh²) = tanh² ≥ 0` — and `tanh²` is a square, so the derivative chain closes in one step with no E-polynomial positivity at all; oddness handles `z<0`. Certified, 1 derivative level.

## 5. What cannot be certified (and why)

| Item | Reason |
|---|---|
| any `Tendsto`, `CvP`, CLT, LLN, programs, trained stacks (761 claims) | limit/uniform-axis statements; out of scope (limit calculus), and compute_not_prove (U) |
| Gaussian bound valid for all `v` whose tail is a decay rate (`E tanh² ≤ 1−1/√(1+2v)`, `E ≥ …` at ∞) | computation decides a value or a bounded box; the tail needs the heat-equation derivative `d/dv E f(√v z) = ½E f''(√v z)` with a sign certificate for `f''`; not a monotone chain for tanh². CONJECTURE: a derivative-in-`v` certificate extends B for f with sign-definite `f''`. |
| Hölder with exponents `p≠2`, Minkowski, generic `Lᵖ` | the atom language is polynomial; needs weighted-AM-GM quantified rules per exponent (finite family `p∈ℚ` possible, not general) |
| PZ / small-ball (`volume.real {l·AD ≤ y²}`) | events as atoms need Boolean-atom ring plus `E[Y 1_A] ≤ α √P(A)` CS-with-indicators; CONJECTURE feasible via Boolean atoms, not designed here |
| statements with `∀ f` measurable bounded (dropout_noise `∀ f`) | quantifier over functions; needs a function-atom rule (`f` opaque with only boundedness): doable as opaque atom, but conditional expectation / σ-algebra statements (conditioning, filtrations) are not |
| asymptotic `O(.)` claims, `Programs.*`, `Rules.*` | not moments |
| non-integrable cases / `MemLp` degree not given | the checker refuses: degree bookkeeping is a precondition |
| erf/gelu tails | need `erfc(z) ≤ G(z)/z` plus limit-at-∞ axiom: CONJECTURE feasible, not designed |
| claims whose proof is genuinely structural (matrix algebra, orthogonal projections, Stein with test functions in a Sobolev class) | no moment-vector form |

## 6. How the engine consumes results at runtime

Same route as Gauss/Cert: `tensor_engine/core.py` `request(text)` carries `moment_check <spec> <cert>` to the compiled core; the reply `certified | uncertified: first rejected term` is recorded on the `Rule.verification` credit (`tools.formalization_map --credit`) of any coefficient that rests on the claim (constants such as `{k_min_coef}` stay engine-computed and are inserted into the `Spec`, so the certified statement is about the *computed* constant). Without the compiled core: conservative path, "core unavailable" stated (CLAUDE.md "Verified core, single source"); no Python twin: the searcher only emits, never decides. For the formal tree, `python -m tensor_engine.claims --write` emits `moment_sound spec cert (by decide +kernel)` and `tests/test_claims*.py` staleness checks cover the certificate text.

## 7. Lean size estimate and deletion

| Component | Core (new) | Proofs (new) | Notes |
|---|---|---|---|
| A. Poly normaliser + checker + rule library (linear, integrability degree, S-axiom, sqrt atoms) | 350 | 1,300 | Mathlib `integral_*`; no ordered-field tactic in kernel path |
| A+. aggregates (`Fin K` sums, off-diagonal counts, single_le_sum, nonneg family) | 100 | 500 | |
| A++. independence + Boolean + a.e.-pointwise side facts + measurability judgement | 80 | 400 | `IndepFun.comp`, `integral_mul_of_integrable` |
| A+++. λ-family (discriminant) rule | 20 | 100 | needed for CS with non-polynomial atoms |
| B. Gaussian atom layer (enclosure→inequality, homogeneity, monotone-tail) | 120 | 500 | reuses `Gauss.expect` + `Elementary` |
| C. differential-ring sign checker | 300 | 900 | `monotone_of_deriv_nonneg`, derivation soundness |
| **Total** | **≈970** | **≈3,700** | + ≈400 meta (reifier/printer, untrusted) + ≈700 Python searcher (untrusted, uses `solve`) |

**Deletion (CONJECTURE, bounded by MEASURED class sizes above, 35-45% coverage assumed):**
- Whole-file candidates (all content is of schema A): `Proofs/Positivity.lean` (485, minus the Gaussian/strict-dominance parts, say ≈300), `Proofs/Sums.lean` (167), `Proofs/Dropout.lean` + `Dropout/*.lean` (154+319, `dropout_noise` ∀f part stays ≈100).
- Partial: `Proofs/SignStein/SumMoment.lean` (198), `Proofs/ActLower/{Pointwise 254, Moments 212, HomMean 131, AbsMean 46}`, parts of `Proofs/ActLower.lean` (282).
- Estimate: ≈1.5-2.5k proof lines plus the library lemmas they call (`Positivity.correlated_lower`, `sum_lower`, …, not separately measured), ≈110-145 `Claim(...)` entries in `tensor_engine/claims/{positivity,sums,dropout,sign_stein,act_lower,...}.py` shrink to one `moment=Spec(...)` line each (≈ −8 lines/claim → −0.9..1.2k Py), `Generated/*` Props for those shrink (Props are printed from `sem`). Tests deleted: per-claim ones that only restate the identity; keep one differential spot check per rule (CLAUDE.md "Proofs replace tests").
- Net Lean: +3.7k proofs / +1k core vs −2k..−3k proofs: **a net increase in Lean lines until >300 claims use it** (CONJECTURE). The win is per-new-claim cost and statement uniformity, not size. Say so plainly.

## 8. Integration path
1. A (+aggregates) only, port Positivity + Sums (W1-W3), compare certificates to the existing proof statements (`sem spec` defeq to Generated Prop by `rfl`).
2. Independence layer: Dropout, SignStein (W4, W5).
3. C: pointwise inequalities (W7), then λ-rule and W6.
4. B tail layer for `v ≥ V` using monotone-coupling; refuse non-monotone cases explicitly.
5. Each step: delete the replaced proofs/tests in the same change, record `uncertified` as a listed known miss, never a silent fallback.

Risks: (i) statement faithfulness moves to `sem`; mitigate with the `rfl` check against the old Generated Prop for every migrated claim; (ii) integrability bookkeeping is where unsoundness would hide: keep the degree check inside the checker, not the searcher; (iii) honesty about size: the calculus is only a win if the coverage count reaches the low hundreds.
