# Referee report: P452 T2a (T2 items 1 and 5, onset window for sums of monomials)

Referee scripts: `P452/scripts/ref_t2a/` (`reflib.py`: exact pair LP and exact dual, both by vertex enumeration in
`Fraction`, plus an independent log-time RK4 integrator with an (S) cap; `ref_lp.py`, `ref_thmA_constants.py`,
`ref_thmB.py`, `ref_chamber.py`, `ref_chamber_exact.py`, `ref_misc.py`; outputs `out_*.txt`). Seeds 452, 4521, 4522, 4523.
I reran the author's scripts on a scratch copy. `examples.py`, `rays.py` and `cor12_check.py` reproduce their outputs
exactly. `random_check.py 250` exceeds 5 min. A 70-system rerun gives max |slope − L_i| = 0.1268, mean 0.0143, 0 outliers.

## Summary of findings

| # | Item | Tag |
|---|---|---|
| 1 | Thm A, H1 as written allows negative c off the dual support. The upper bound is then false. | MUST-FIX (statement) |
| 2 | Prop A.2, unit-Euler upper bound: uniform convergence on compacts does not reach the τ^α scale | MUST-FIX (gap; fix below) |
| 3 | Function-wide ray certificate (one linear primal per chamber) need not exist: exact counterexample | MUST-FIX (claim) |
| 4 | Thm A necessity of A ≥ 0: the stated reason is wrong and no example is given | SHOULD-FIX |
| 5 | Prop A.2 Kamke–Müller: hypotheses are met; replace the citation with a 3-line proof | SHOULD-FIX |
| 6 | Prop A.2 activation-closure wording is ambiguous | SHOULD-FIX |
| 7 | Thm B Picard inequality must read `min(ε₀, ·)`. The (S) modelling caveat (de-saturation) is not stated. | SHOULD-FIX |
| 8 | Thm C(b) dual polyhedron for σ(Z): the constraint μ_j ≥ w_j must also be dropped for j ∈ Z | SHOULD-FIX |
| 9 | R4 numbers in the text are not what `rays.py` computes. The script's rays include d₁ = 0. | SHOULD-FIX |
| 10 | Remark A.3 with signed c: the model is undefined when x leaves (0, ∞) and A is fractional | SHOULD-FIX (scope note) |
| 11 | Pair-LP duality, Jensen with differing offsets, ODE upper bound, explicit constants | OK |
| 12 | Unit Euler (η = 1) upper bound via softplus convexity; overshoot bound | OK |
| 13 | Thm A and Thm B lower bounds (bootstrap); log-freeness of `T_i ≥ c n^{L_i}` | OK |
| 14 | Thm B upper bound via Picard + Kleene gfp, and the identification `g_i(τ) > 0 ⇒ τ ≤ L_i` | OK |
| 15 | Cor A.1 (supersolution α, criterion for σ* = s) | OK |
| 16 | Thm C(a)–(c) concavity, PL, homogeneity, dual-vertex forms; R4 non-concavity of L_i(r) | OK |
| 17 | Pointwise exact certificate (δ, y) with equal values | OK |

## MUST-FIX

**1. Thm A, hypothesis H1 (location: §2 "Hypotheses").** H1 reads "`c_p ≤ c₊` for all p, and `c_p ≥ c₋ > 0` for every p
in the support of some dual optimum y". Nothing requires `c_p ≥ 0` off that support. Both the monotonicity of u and the
step "all terms ≥ 0" in `Φ̇ ≥ c₋Σ y_{im}e^{z_p}` use nonnegativity of every term. Counterexample to the statement as
written: N = 1, two pairs `x²` with c = 1 and `x²` with c = −1 (same M = 1, e = 0). Then y = (1, 0) is a dual optimum
whose support has c = 1 ≥ c₋. But ẋ ≡ 0, so T = ∞, while Thm A promises T ≤ C n^d ln n (`ref_misc.py` (b)). The lower
bound also needs `|c_p| ≤ c₊` (not `c_p ≤ c₊`). **Fix:** H1 := `0 ≤ c_p ≤ c₊` for all p, and `c_p ≥ c₋` on supp y.
Remark A.3 already states this correctly. The proof is unchanged. The verdict stays PROVED after the fix.

**2. Prop A.2, Euler part (location: §3, last sentences of the proof).** The comparison with the rescaled Euler iterate
η_k (step h = 1/τ) is correct: the map x ↦ x + F(x) is monotone, and induction applies. The rescaling algebra is also
correct. The gap is the conclusion "converges uniformly on compacts …, so the same blow-up time bounds the Euler time by
(U_z+1)τ". Onset requires `η_{k,i} ≥ ε₀ τ^{α_i} → ∞`, and convergence on compacts of [0, U_z) only gives η ≈ z(u),
which is bounded. The ODE case is fine because z itself is infinite at U_z. For Euler, an extra argument is needed. The
claim is true. Here is the fix.
*Discrete blow-up lemma.* Fix u₀ > 0. On [0, u₀] the solution z is bounded and F is Lipschitz on a neighbourhood of the
trajectory. The global Euler error is O(h) (discrete Gronwall), so `Λ_{k₀} := min_j η_{k₀,j}^{1/α_j} ≥ L(u₀)/2` for
k₀ = ⌊u₀τ⌋ and n large. For k ≥ k₀, set ᾱ = max α_j. Every row has a retained pair with `(Aα)_i = α_i + 1`, so
`η_{k+1,i} ≥ Λ_k^{α_i} + h c₋ Λ_k^{α_i+1}`. Hence `Λ_{k+1} ≥ Λ_k (1 + h c₋ Λ_k)^{1/ᾱ}`.
- While `h c₋ Λ_k ≤ 1`: `(1+x)^{1/ᾱ} ≥ 1 + x/(2 max(ᾱ,1))` on [0, 1], so `1/Λ_{k+1} ≤ 1/Λ_k − κ′h/2` with
  `κ′ = c₋/(2 max(ᾱ,1))`. This phase lasts at most `2τ/(κ′Λ_{k₀})` steps.
- Afterwards Λ grows geometrically by a factor ≥ 2^{1/ᾱ}. From `Λ ≥ τ/c₋` it reaches `Λ ≥ τ` (which gives
  `η_i ≥ τ^{α_i} > ε₀ τ^{α_i}`) in `⌈ᾱ log₂ max(1, c₋)⌉ + 1` steps.

So `T_Euler ≤ τ(u₀ + 4/(κ′L(u₀))) + O(1) = O(n^s)`. Numerics (`ref_misc.py` (a)), E2-no-forcing (s = 2/3): Euler
T/n^{2/3} = 3.2400, 3.2113, 3.2102 (n = 10³, 10⁶, 10⁹) against the ODE constant 3.2102. At n = 10⁹ the lemma allows 6.33τ
after u₀ = 2; the observed figure is 1.21τ. Verdict after the fix: PROVED (ODE and Euler).

**3. Function-wide ray certificate (location: §5 "Exact certificates along rays", "For the whole function"; §0 table
row "Exact rational certificate").** The format is a family {k} with dual `y_k` and one linear primal `δ_k(r) = Δ_k r` on
each chamber `C_k = {r ∈ 𝒦 : a_k·r ≤ a_u·r ∀u}`. It is **sound**: weak duality gives the upper bound and Farkas
multipliers give feasibility on C_k. It is **not always available.** Exact counterexample (`ref_chamber.py` found it in
1 of 22 non-simplicial chambers; `ref_chamber_exact.py` verifies it in `Fraction`):
- System (r ∈ ℝ³): `ẋ₁ = n^{−r₁}x₁²x₂² + n^{−r₃}x₁²x₂`, `ẋ₂ = n^{−(r₁+r₂+r₃)}x₁ + n^{−(r₁+r₂)}x₁x₂`, d = (r₃, r₂).
- On the quadrilateral cone with generators (1/3,1/3,1/3), (1/2,0,1/2), (0,0,1), (0,2/3,1/3), the exact σ* equals
  `a·r` with a = (1,1,1) at all four generators. The dual y = e₄ gives a = Eᵀy + Dᵀw⁺, so σ* = a·r on the whole cone,
  by concavity and weak duality. Every valid family therefore contains a = (1,1,1), with C_k ⊇ this cone.
- No Δ ∈ ℚ^{2×3} makes `Δv` primal-optimal at all four generators. An exact Farkas certificate shows this: λ ≥ 0,
  λᵀG = 0, λᵀh = −1/6.
- Two of the generators have d₂ = 0. Closedness of the constraints carries the obstruction to the open cone Dr > 0.

Fix: keep the pointwise certificate (correct, and all the engine needs at a given ray). For the whole function:
- Either subdivide each chamber into simplicial cones. A linear selection then exists, fixed by its values at the R
  generators, because the graph of the optimal-set map is a convex cone. Coverage must be certified separately.
- Or certify the lower bound by pointwise primal certificates at the generators of each cone plus Thm C(a) concavity and
  homogeneity: `σ(Σλ_l g_l) ≥ Σλ_l σ(g_l)`. The checker then needs a proof that the listed cones cover 𝒦.

Corrected verdict: pointwise certificate PROVED and complete; function-wide format sound but **incomplete** (REFUTED as a
general format).

## SHOULD-FIX

**4. Necessity of A ≥ 0 (§2 "Necessity (a)" and H2).** "with A of mixed sign the Jensen step and nondecreasing u fail" is
wrong. Monotonicity of u needs only c ≥ 0. The Jensen step and the bound on w·u use only `u_j ∈ [ln a − d_j ln n, ln ε₀)`,
so the upper bound holds for real A. What fails is the lower bound, because the product estimate `Π B^A ≤ …` needs A ≥ 0.
Example (`ref_misc.py` (c), exact): `ẋ₁ = n^{−2}x₂^{−1}`, `ẋ₂ = n^{−5}x₂`, d = (1,1).
- The pair LP gives σ* = 2 (δ = 0).
- But `x₁(t) = n^{−1} + n⁴(1 − e^{−n^{−5}t})`, so T/n = 0.4900, 0.4990, 0.4999 (n = 10², 10³, 10⁴), and T ≍ n.

"d > 0 necessary for monotonicity" and "e ≥ 0 necessary" also have no example. The bootstrap works for any real e, so
mark e ≥ 0 "for convenience (model domain)".

**5. Kamke–Müller (Prop A.2).** The citation is flagged "quoted from memory", which is correct practice. Its hypotheses
are met:
- F is cooperative: `F_i = c₋Σ Π z^A` is nondecreasing in every z_j, since A ≥ 0.
- F is locally Lipschitz on the closed orthant, since A ∈ {0} ∪ [1, ∞).
- The inequality ẏ ≥ F(y) holds a.e. for an AC y, and the initial data are ordered.

This mirrors P450 R2-G's proof of Prop 1.3. Because it is a central step, replace it by the self-contained argument
(v := z − y):
- F is nondecreasing in all coordinates, so `F_i(z) − F_i(y) ≤ F_i(max(z,y)) − F_i(y) ≤ L Σ_j v_j⁺`.
- Hence `d/du Σ v_i⁺ ≤ N L Σ v_j⁺` a.e., and Gronwall gives v ≤ 0.
- L is the Lipschitz constant on the bounded set swept by y and z up to the onset time at fixed n. The rest of the proof
  only needs v ≤ 0.

This also avoids citing a theorem whose a.e./AC version is not the classical statement.

**6. Activation closure wording (Prop A.2).** "add j when A^{(m)}_{jj} = 0 for the retained pairs and all other inputs
are in the set" reads as "every retained pair". The proof needs, and should say: "some retained pair m of row j has
A^{(m)}_{jj} = 0 and every j′ with A^{(m)}_{jj′} > 0 already in the set". The stronger reading is still sound but
needlessly restrictive.

**7. Thm B (location: §4).**
- (a) The Picard inequality `x_i(t) ≥ (t/2)c₋c^{|A|}n^{−ρ_i(β)}` is false once t ≥ T_i, because x_i ≤ K under (S). It
  should read `x_i(t) ≥ min(ε₀, (t/2)c₋c^{|A|}n^{−ρ_i(β)})`. The clip at 0 in G_τ already encodes this, so the proof
  survives.
- (b) (S) is a modelling assumption, correctly listed under "must state". The answer should say which half each bound
  uses. The lower bound uses only the upper cap x_j ≤ K. The upper bound needs x_j ≥ const after onset. That half is
  *necessary*. In E3, letting x₁ drop to ε₀/n after onset changes the T₂ exponent from 3 to 4 (`ref_thmB.py`: slopes
  3.0000 vs 4.0000). P450 showed K_S is not a half-line, so de-saturation of an alignment-backed quantity is a real
  possibility. The engine must state the lower half separately.
- (c) The "nondecreasing after T_i" part of (S) is unused and can be dropped.
- (d) Edge case: a row with no terms gives σ(Z) = +∞ for Z = [N]∖{i}, which is consistent with T_i = ∞. State it
  rather than writing "σ(Z) ≥ min e_p".

**8. Thm C(b) for σ(Z).** "with μ_j := 0 for j ∈ Z" must also drop the constraint μ_j ≥ w_j for j ∈ Z (δ_j is fixed at
0, so w_j is unconstrained). Otherwise P can be empty or the value wrong. `onsetlib._mask` sets d_j = 0, which gives the
right value. The text should match.

**9. R4 numbers (location: §5 (d)).** The text quotes r = (1, 1/10), (1/10, 1), (11/20, 11/20). `rays.py` computes
r = (1,0), (0,1), (1/2,1/2). Those have d₁ = 0 or e = 0, outside the model's d > 0. My exact LPs (`ref_lp.py`) confirm
the quoted values: L₂ = 1, 1, 11/20 (and L₁ = 1, 1/10, 11/20). So the claim stands, but quote computed numbers (or
change the script).

**10. Remark A.3, signed c.** "The lower bound survives signed c with |c| ≤ c₊". With negative terms x_i can reach 0 or
become negative. Then `x^A` is undefined for fractional A, and ln x is undefined. Item 2 must fix a convention, for
example |x|^A, or a positivity hypothesis. Outside T2a's scope, but the remark is phrased as proved.

Minor notation:
- In the lower-bound constant, `A_max` should be `max_p Σ_j A^{(p)}_j` and `|M|_max` the maximum number of terms per row.
- The "interval of exponents" paragraph answers the monotone-data question only; the cancellation intervals belong to
  item 2.
- `OrderHom.gfp` was not grepped in this repository (Mathlib name, unchecked here). `convexOn_exp.map_sum_le` is used in
  `formal/TensorEngine/Proofs/Compression.lean`.

## OK (checked)

**11. Pair-LP duality and Jensen with differing offsets.**
- Minimax on the bilinear form over the box [0,d] × Δ(P) is valid (both compact and convex).
- Weak duality as written is correct.
- `u̇_i = Σ_m c_p e^{z_p}` with `z_p = −e_p ln n + M_p u` is correct.
- `Σ_i y_i Σ_m c_p e^{z_p} ≥ c₋Σ_p y_p e^{z_p}` holds because y_i ≥ y_{im}, and needs nonnegativity (item 1).
- Jensen over pairs with Σ y_p = 1 gives exponent `−(y·e)ln n + w·u` whatever the offsets. The per-row normalised route
  of the problem is also valid.
- The bound `w·u ≥ Σ w_j⁺(ln a − d_j ln n)` uses u_j < 0 for w_j < 0, and the initial bound for w_j > 0.
- Explicit constants, independent check (`ref_thmA_constants.py`): random N ≤ 3 sum systems, random x(0) ∈ [a,b]n^{−d},
  random c ∈ [½, 2] (Euler: redrawn every step).
  - ODE: 720/720 satisfy `c n^{σ*} ≤ T ≤` the explicit upper bound. Worst ratios: T/lower = 4.02, T/upper = 0.945.
  - Euler: 358/358 satisfy both bounds (worst 6.14 and 0.539). The overshoot `max x ≤ ε₀ + |M|c₊` holds 358/358.
- Exact LP: primal = dual (both by exact vertex enumeration) in 1098/1098 random σ(Z), and all 1098 agree with the
  author's float LP.

**12. Unit Euler.**
- `x_i(k+1) = x_i(k)(1 + S_i)` is exact.
- `ln(1 + S_i) ≥ f(z_p)` for each p in the row (f(v) = ln(1+c₋e^v), using S_i ≥ c₋e^{z_p}).
- f is convex (a shifted softplus), so Jensen applies.
- The step count `1 + [...]/ln(1 + c′n^{−σ*})` is correct.
- No small-step condition is used, so η = 1 is covered.
- Overshoot ≤ ε₀ + Σ_m c₊, and it affects neither bound.
- The E3 Euler constants 0.81–0.90 reflect the capped value of x₁ in [ε₀, K], as the answer says.

**13. Lower bounds.**
- Thm A bootstrap: the product estimate with B_max = max(2b, 1) is right (K joins it in Thm B), and each pair's
  constraint is used once per row.
- Thm B: rows in Z are bounded by K at all times (by ε₀ before their onset, by the cap after), so only rows ∉ Z need
  dynamics. Rows ∉ Z with x_j < B_j < ε₀ are pre-onset, so their equation holds.
- `T_i ≥ c(K) n^{L_i}` is log-free. The constant depends on K, b, c₊, ε₀ and A only.

**14. Thm B upper bound.**
- G_τ is monotone (A ≥ 0) and continuous. The iterates from d decrease to the greatest fixed point, which dominates every
  δ ≤ G_τ(δ).
- The Picard constants c_k depend on k but not on n.
- τ′ ∈ (τ_i, τ) gives g_i(τ′) = 0 by monotonicity in τ.
- `β_i^{(k+1)} ≤ ε < d_i` forces `ρ_i(β^{(k)}) ≤ τ′ + ε`, and the last step gives `x_i(n^τ) ≥ c n^{τ−τ′−ε}` unless
  T_i ≤ n^τ.
- Only the direction pre-fixed δ with δ_i > 0 ⇒ σ(zero set of δ) ≥ τ is used, and it is correct.
- Hence `lim ln T_i/ln n = L_i`.
- Independent robustness check (`ref_thmB.py`): 190 random N = 3 systems, 570 quantities. The cap wanders in [ε₀, 3]
  and the coefficients in [0.4, 1.6]. Max |slope − L_i| = 0.213, mean 0.042. The one point over 0.2 has slopes
  5.000, 5.000, 5.000 with a constant cap. With the wandering cap its local slopes are 4.75, 4.82, 5.13, a bounded-factor
  phase effect consistent with the theorem.
- E3: L = (1, 3), T₂ slope 3.0000.

**15. Cor A.1.** (i) and (ii) are correct.
- The equality chain is right.
- s > 0 (since d > 0) forces w ≥ 0, M_pα = 1 and e_p = 0 on supp y, and supp w ⊆ I*.
- A dual optimum exists (compact simplex), which gives the converse.
- E1's "no supersolution" is correct: the forcing pair has M = −1.

**16. Thm C.**
- (a): the feasible set is a convex cone in (r, δ, σ), so σ is concave and positively homogeneous on 𝒦. It is finite
  there (δ = 0 is feasible, δ is bounded).
- (b): P is pointed (it lies in the orthant). The objective is bounded below for Dr ≥ 0. Vertices are r-independent, so
  σ = min of finitely many forms.
- (d) R4 is correct: L₂(r) = max(r₁, r₂), which is convex and not concave. It is exact at the stated rays (item 9).

**17. Pointwise certificate.** δ ∈ [0,d], δ_Z = 0, y ∈ Δ(P_Z), with σ_pr = σ_du. Weak duality makes both optimal. This
is the right object for the verified checker (lemma 2 of §6).

## Corrected verdicts

| Claim | Verdict |
|---|---|
| Thm A (pair LP; `c n^{σ*} ≤ T ≤ C n^{σ*} ln n`, ODE and unit Euler, explicit constants) | **PROVED** with H1 corrected to `0 ≤ c_p ≤ c₊` ∀p, `c_p ≥ c₋` on supp y (MUST-FIX 1) |
| Jensen over pairs with differing offsets; softplus convexity for η = 1; overshoot ≤ ε₀ + Σc₊ | **PROVED** (OK) |
| Necessity of A ≥ 0 | true for the lower bound (example in item 4); the stated reason is wrong |
| Cor A.1 | **PROVED** |
| Prop A.2 (no log), ODE | **PROVED** (replace the Kamke citation by the Gronwall argument; clarify the closure) |
| Prop A.2, unit Euler | **PROVED only after the discrete blow-up lemma** (MUST-FIX 2; fix supplied) |
| Thm B (`lim ln T_i/ln n = L_i = max_{Z∌i} σ(Z)`, `T_i ≥ c n^{L_i}` log-free) | **PROVED** in model (S); the lower half of (S) is necessary for the upper bound (state it); Picard inequality with `min(ε₀, ·)` |
| Polylog window of later T_i | OPEN (as the answer says) |
| `T = max T_i` not described by σ* (E3) | **PROVED** |
| Thm C(a)–(c): σ(Z)(r) concave, PL, homogeneous, min of dual-vertex forms | **PROVED** (μ_j constraint dropped for j ∈ Z) |
| L_i(r), max_i L_i(r) not concave (R4) | **PROVED** (REFUTES concavity) |
| Pointwise exact certificate (δ, y) | **PROVED** (sound and complete) |
| Function-wide certificate (one linear primal per chamber + Farkas) | sound, **not always available** (MUST-FIX 3: exact counterexample); replace with simplicial subdivision or generator-wise certificates + concavity |
