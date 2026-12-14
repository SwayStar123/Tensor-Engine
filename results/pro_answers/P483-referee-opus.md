# P483 referee (native Opus, 2026-12-14): answer P483_quantitative_dyck_tracking.md

**Givens read.** The prompt `results/pro_prompts/P483_quantitative_dyck_tracking.md` (it calls itself P481) and the
answer `results/pro_answers/P483_quantitative_dyck_tracking.md`, all 2848 lines, both on `origin/pro-answers`. Also the
P479 referee report (`P479-referee-opus.md`, rounds 1–6). On master I read the Lean definitions:
- `Usage.edgeRatio`, `refocusSum`, `pathTerm`, `pathWeight` (`Proofs/DyckRegion/PathSum.lean`);
- `inputClass_eq`, `outputClass_eq` and `Convention` (`BorelFeedback/VarDim/Model.lean`), and `Program.edge` and `edgeRatios` (`DirectedGeometry.lean`);
- from `DyckTracking/`: `Admissible`, `moving`, `pivot` and `stein` (`Regression.lean`); `simplePrefix` and `DyckRegion` (`Paths.lean`); `RegularLaws` and `Transition.regular` (`Nondegenerate.lean`); `Osc`, `Channel` and `kernel` (`Kernel.lean`); `PivotBounds`, `SteinBound`, `pivot_bounds` and `relative_bound` (`Bounds.lean`); `Backward` and `Cancellation`; `projected_cube` and `projected_floor` (`Fluctuation.lean`); `floorScale` and `high` (`High.lean`); `source_obstruction` (`Source.lean`); `vardim_dyck_moment_free_rate` (`Theorem.lean`).

I ran no Lean builds. Numerics are in `/tmp/claude-0/s/233208687311/scratchpad/ref483/num/checks.py` (numpy, 4 cores, about 2 min).

## Bottom line

The answer is sound. It is the first argument at formalisation level for Theorem 1′, and the core proofs hold up line by line:
- Lemma 8.4, the weighted Gaussian-score cancellation with a derivative;
- the relative shift-error record (62), closed by γ_i b_{a_i} = b_{b_i};
- the conversion to the quantifier order (A).

Two findings matter most for the repo:
1. **The "inverted ratio" is in the prompt's prose, not in Lean.** Lean defines `edgeRatio j = √(n_inputClass/n_outputClass)` = √(fan-in/output). That is the answer's (1). The prompt's √(n_target/n_source), read with Lean's matrix `source`/`target` (or the edge `(input, output)`), is the inverse. The landed Theorem 1 is unaffected and correct. The §2 counterexample only refutes the prompt's wording. Numerically, Ave z₂ → 2.006 at m = 4n, against Lean's γ = 2 and the inverted 0.5.
2. **Most of the answer's generality is outside Lean's scope.** Lean's `Admissible` requires `simplePrefix`, so every orientation (matrix, transpose flag) is used at most once. Hence F_i = ∅, every Gram is the scalar q, the partner set R_i has at most one element, and `pivot = E φ²`.
   - Lemma 5.3 / Cor 5.4, §10 (singular representatives), the §11.4 covariance qualification and the regression edges in β are all correct but vacuous for the current Lean.
   - In Lean's setting: β = α, L^β = `pathWeight`, and the answer's (8)–(10) equal Lean's `pathWeight`/`refocusSum` (via `budget_close`).

Two counterexamples are real, and I recomputed both exactly and by simulation:
- §6.2: moments are not polynomial in Λ alone. This refutes the P479 referee's own sketch line "q_max and the row moments, both poly(Λ)". On D_R the qualitative constant `moments` B₄(R) is at least (4/π²)e^{R²/2}.
- §6.1: `lower` has no polynomial version.

The replacement for `lower` is qualitative: mutual absolute continuity of the laws across profiles. The pivot floor becomes π_n by definition. P479 round 6's "π must include λ_min(Σ_B)" is unnecessary (Lemma 5.3).

Weak points:
- The exponents are explicit only through recursions (I give a closed form below). They are astronomically large.
- Lemma 8.3's a.e. completion and the stopping construction in §13 are sketches.
- §13 (block comparison and dyadic chaining) duplicates Lean's already-quantitative `projected_cube`. Lean only needs its moment input M made polynomial.

## Verdict table

| # | Answer's claim | Verdict | Reason / fix |
|---|---|---|---|
| 1 | §2: the Stein ratio is inverted; (A) is false with γ = √(n_out/n_fan-in) | ACCEPT | Exact: Ave_n z₂ = χ²_m/√(mn) → √(m/n). The inversion is in the prompt's prose. Lean's `edgeRatio` = √(n_in/n_out) = (1). Lean is right and Theorem 1 is untouched. `Source.lean` already formalises the different Convention-I obstruction. |
| 2 | (1) is the Gaussian-conditioning ratio (Lemma 12.1) | ACCEPT | (48) checked as an exact identity: max error 5e-16. |
| 3 | §6.1: no polynomial lower bound for arbitrary nonnegative tests | ACCEPT | z₂ = t + Z with Λ = 1+t and π = 1. E 1{z₂<0} = Φ(−t) ≤ e^{−t²/2}. The program is in Lean's `simplePrefix` and in D_R with R = t. |
| 4 | §6.2: moments are not polynomial in Λ alone | ACCEPT | Recomputed: d₄,₃ = √(2/π)p_t^{−1/2} and E z₄⁴ = 3 + 12/π + 4/(π²p_t). MC matches (table §3). Λ = 1+max(t,1). The P479 referee's "poly(Λ)" line is wrong. |
| 5 | Moments are polynomial in (Λ, 1/π) (Cor 9.4, (35)) | ACCEPT WITH FIXES | The induction is correct. Exponents are explicit only via the recursions (19)–(25). The closed form in §6 must be stated. |
| 6 | Lemma 5.3: ‖G_B^{-1}‖ ≤ (rM)^{r−1}l^{−r} from chronological pivots; Cor 5.4 | ACCEPT | det G_B = Π q_j and λ_min ≥ det/λ_max^{r−1}. 20 000 random Grams: min ratio 1.0000 (tight at r = 1). It is trivial in Lean's simple prefix (1×1). |
| 7 | Lemma 5.1: profile-independent supports and zero status | ACCEPT WITH FIXES | Correct. In Lean it reduces to "μ_n equivalent to Lebesgue on the positive-pivot coordinates", which gives a profile-independent zero status. That replaces `lower`. |
| 8 | §7: triangular growth, density derivative | ACCEPT WITH FIXES | Bounds check out. Differentiation under the integral is a sketch: write it as dominated convergence with the stated tail. |
| 9 | Lemma 8.4: weighted Gaussian-score cancellation with a derivative (28) | ACCEPT WITH FIXES | Rank-one split, (29), the direct and change-of-law split, and the induction on the first coordinate all verified. Fixes: τ must not depend on θ (it does not, τ = 1/(2x)); spell out the existence of z^a (explicit triangular solve). Lemma 8.3's a.e. completion is a sketch; in Lean's simple setting it is not needed (coordinate basis, pointwise `Osc`). |
| 10 | Lemma 8.5: vector form and representatives | ACCEPT | Finite-dimensional extension. Trivial with a coordinate basis. |
| 11 | §9: (34), (17), the population record | ACCEPT WITH FIXES | Correct. In Lean's simple setting (17) also follows from the existing route (centred coordinate (45) and Cancellation), without 8.4. |
| 12 | §10: a prescribed singular representative can violate the relative bound | ACCEPT | Correct, but needs a repeated orientation. Vacuous under `simplePrefix` (Lean sets stein = 0 at pivot 0). |
| 13 | §11.1–11.3: Transition, Backward with conditional paths L^β | ACCEPT | (42) checked. β = α under `simplePrefix`, so (44) is exactly Lean's `Backward` with constant B(p, y) poly. |
| 14 | §11.4: the raw-coordinate cancellation needs a covariance qualification | ACCEPT | The example z₁ = z₂ needs a reused orientation. Lean's `Cancellation` (partner-free t) is (45)/(47) with a singleton group and stays true. |
| 15 | §13: sampling (Lemmas 13.1–13.6, (56)) | ACCEPT WITH FIXES | 13.1 checked (2000 projectors, no violation); 13.2 and 13.3 arithmetic checked. Fix: write the stopped process. For Lean, use the existing explicit `projected_cube` instead. |
| 16 | §14: the induction with (59), (62), (66)–(68) | ACCEPT WITH FIXES | (59) holds iff the ratio is (1). (62) closes: (66) gives εW^{+b_a}, (67) gives γε_a = εb_b. Fix: 14.1 and R5 matter only for reuse. 14.4 needs 8.4's derivative version or the kernel-telescoping alternative in §5. |
| 17 | §15: (A) with c = (N+2)e, c₀ = 2c, C₀ = 16C², K = A_s + (2C)^{4⌈s⌉} | ACCEPT | π ≤ h², X ≤ H2^{N+2}(H²ρ)^{N+2}, P ≤ Cρ^c, small-ν branch: all checked. K does not depend on κ. J₀ ≤ √ν/2 is sufficient, not necessary: Pε ≤ ¼ only needs P ≤ ν^{3/8}/4. |
| 18 | §16: (C) table and the ν^{o(1)} corollary | ACCEPT | Correct. Both Λ and 1/π must be ν^{o(1)}; π is not controlled by Λ (row 4). |

## 1. Setting versus master

- **Ratio.** `Usage.edgeRatio j n = √(n(inputClass j)/n(outputClass j))`. `inputClass` is the class the gate reads (`Usage.causal`: `outputClass j = inputClass k` for j ∈ reads k), so it is the fan-in class. Convention II normalises by `inputClass` (`Program.normalizer .input`). So Lean γ = √(n_{a_i}/n_{b_i}) = answer (1).
  - The prompt's "√(n_target/n_source)" equals √(n_out/n_in) for forward uses in Lean's matrix vocabulary (W: target × source), and also for the edge `(inputClass, outputClass)`. The prompt is the inverted one.
  - Lean's sampling floor `floorScale i c = √(least/width c)` is the answer's b_c. P479's γ_kρ_{i_k} = ρ_{o_k} is (59), which holds only for (1).
  - The landed Theorem 1 compiles against the correct ratio and is not silently wrong.
- **Pivots.** `simplePrefix` = `InjOn cls (Iio K)`. Each orientation is used once, so F_i = ∅ and, by `pivot_eq`, `pivot n k = ∫ gate²`. The Gram diagonal floor D_s equals q_s, so π_n = min positive pivot.
  - The partner t of a return k is itself partner-free (k's orientation is used only once, at k > t). Hence z_t = g_t, and Lean's `stein` (`pivot·stein = γ_k ∫ z_t·gate_k`) is the answer's γ_i d_{i,u}.
- **Λ and D_R.** `DyckRegion` = every `Refocusing` monomial ≤ R, and `refocusSum` is a finite tree sum.
  - The answer's α_{t,i} = Σ_{u∈R_i, t∈S_u} γ_iW_{u,i} is Lean's `transfer`, and L_{t,j} is `pathWeight` (the same chains, recursed from the other end).
  - γ_iW_{u,i} = `refocusSum` is `budget_close`. The answer's caveat "the tree family must contain the trees of (8)–(10)" is met by Lean's `Refocusing`.
  - L ≤ (#trees·Λ)^K, so X = H(1+Λ)^{N+1}(1+1/π) dominates everything.
- **Zero branch.** Lean's `Channel.branch`: s = 0 ⇒ m = 0, a deleted coordinate. This is the answer's (15) with B_i = ∅.

## 2. Line-by-line notes

**§2.** Exact. One gap: "every fixed admissibility restriction eventually holds" needs ρ bounded, and it is (Λ = 3, π = 1).

**§3.** (11)–(14) are correct for reuse. Under `simplePrefix`, (14) is m_i = r_i. (12) is not unique only when an opposite group has ≥ 2 members.

**§4.** The polynomials are well defined, with nonnegative coefficients. (22) holds: E|Z|^j ≤ 2(j+1)!. Implicit: deg 𝒫 ("primitive recursion"). See §6 for the closed form.

**§5.**
- Lemma 5.1 is correct. The zero-pivot coefficients are fixed because the relation holds ρ_E-a.e. and ρ_E is profile-free. Lemma 5.3 is correct. Cor 5.4's list of uses is complete for this proof.
- (27) is correct: each term of W^{+b} − W has a factor b ≤ 1, and the coefficient sums are paid by H_tree.
- H_geom and H_tree are program constants, not explicit numbers. That is acceptable.

**§6.** Both recomputed (§3 numerics).
- §6.2 is inside Lean's setting: the `simplePrefix` A, Aᵀ, B, Bᵀ; Borel polynomially bounded gates (1, id, indicator, sign); R = t.
- Consequence for D_R: q₃ = Φ(−R), so on D_R the uniform pivot floor l(R) ≤ Φ(−R). Theorem 1's constants are at least exponential in R. Theorem 1′ must use ρ = Λ/π, not R.

**§7.**
- Lemma 7.1 checked: Y_j ≤ x^{10}(1+M)Y_{j−1}^{2N}, and 10(2N)^{N+1} ≤ D^{1/4} = (100N)^{5N}.
- Lemma 7.2 checked: the derivative formula and the bound x^{10}(1+|z|)^{4N}.
- Gap: differentiation under the integral is stated as "bounded balls and tails". Formalise it with `hasDerivAt_integral_of_dominated_loc_of_deriv_le` and the moment majorant.

**§8 (core).** Lemma 8.4 is checked step by step:
1. G' = G − τ²vvᵀ ≥ (2x)^{−1}I_E needs x ≥ ½ (true). E[Y | g] = τ⟨G⁺g, v⟩.
2. b(z^Y) = b(z^0), because the coordinates before m do not move. Y is independent of z^0, which gives (29).
3. y^a has shift r + Δ. Δ is triangular and vanishes through coordinate m.
4. The direct difference is a fixed displacement τav, so the a.e. directional oscillation applies, with the law of y^a ≪ Lebesgue.
5. (31) is the λ-derivative of the triangular density, ∂_λ log p = ⟨G'⁺(z − r_λ), Δ⟩.
6. Decomposition of Δ: the coefficients depend on coordinates before m_λ > m, so the induction index drops. The weight bookkeeping b'_{j_λ}Σ_{supp v_λ}p* ≤ Σ_l b'_l p*_l uses the support-monotone basis.
7. Σ_{t∈S}w_t + Σ_l b'_l p*_l = Σ_{t∈S}p*_t, because α_{t,l} = 0 unless t < l.

The derivative clause:
- τ is θ-free.
- The direct term's derivative is a Lemma 7.2 derivative of an integrand that already carries Σw.
- The change-of-law term's derivative is the inductive U̇.
- The coefficients of Lemma 8.3 are linear in Δ_θ with a θ-free basis. With r affine in θ they are differentiable.

The recurrence (23) dominates: deg_x T_l = 1 + D^{30} + D^{10}deg T_{l−1}.

- Gap 1: Lemma 8.3's choice of w for a.e. bounds is a sketch. In Lean, `Osc` is pointwise, so it is not needed.
- Gap 2: (30) says "Lemmas 7.1 and 7.2 applied to the shifted law" without the exponent. It is ≤ F(x_a) as claimed; I checked the degrees.

Lemma 8.5 is correct.

**§9.**
- Lemma 9.1 is correct, using π ≥ 1/X and Lemma 5.3.
- Lemma 9.2 is correct. With the test h_i and w = 1_{S_i}, p*_u = W_{u,i}.
- Cor 9.4 is a polynomial in X.
- (36) is right and shows where the exponential enters the qualitative route.

**§10, §11.4.** Correct and outside `simplePrefix` (see row 12/14).

**§11.1–11.3.** (40)–(44) are correct.
- In the mean-change step of (42), subtracting f(v, 0) is legitimate because the oscillation in the last coordinate is w_i.
- Degree p_a = (d+1)^a p + Σ_{j≤a}(d+1)^j is explicit.
- (45)/(46): with m_t = 0, E[z_t f] = E[z_t(g(·, z_t) − g(·, 0))], which gives the weight Σ_j L_{t,j}w_j. In Lean's setting this is the entire `Cancellation`. Lean's `first_kernel` is exactly this step.

**§12.**
- (48) is exact, checked numerically.
- (51) is correct: for u < l it is the normal equation; for l < u it is the transpose identity minus the normal equation at u, using γ_u = γ_l^{−1}.

**§13.**
- 13.1 is correct: det(I − P_BB) ≥ 1 − tr ≥ ½, (I − P_BB)^{−1} ≥ I, density ratio ≤ √2, and ≤ 4K+1 blocks. The comparison also absorbs the variance deficit q̂P_ii, a nice point.
- 13.2: the word count and Hölder step are correct.
- 13.3: the chaining sum L_rν^{−r/4}(1 + 2^{2r}Σ2^{−l(r−b)}) ≤ 2^{2r+2}L_rν^{−r/4} holds for r ≥ b+2, and 1 + Σ2^{−l/2} < 4.
- 13.4: dim ≤ 2K² + K ≤ D. The gates are never differentiated, which is correct.
- 13.5: the telescoping is right. The fitted step-j parameters are past-measurable and later ones are covered by the sup over the cube. Spell out the telescoping sum Φ_j.
- Gap: "stopped at the first bad history" must be a defined stopped process.
- Lean already has P479 Lemma 3 with explicit costs: `projected_cube` gives `boundedCost p r·(L²/(nη²))^r + tailCost p·M/(nη²L^{q−2})`, and `projected_floor` gives the floor version. Only M must become Bρ^c.

**§14.**
- (61): 8P² ≤ √ν/2 ⇒ P ≤ ν^{1/4}/4 ⇒ Pε ≤ ν^{−1/8}/4 ≤ ¼.
- 14.2: the convex combination keeps λ_min.
- 14.3: 4Y² ≤ P because V ≥ F^{[10]}.
- 14.4: the interpolation weights α + b_a give W^{+b_a} ≤ W + Xb_a by (27).
- 14.5: an absolute bound, made relative by γε_a = εb_b.
- 14.6 and 14.7 close at V^{[10]}.
- 14.8: P = V^{[10]}(x_K) ≥ (1+h)F^{[3]}(x_K).
- Everything checks. The leverage step uses only Pν^{−1/2} ≤ ½, which is far weaker than (60).

**§15.**
- π ≤ q_first ≤ φ(0)² ≤ h², since all earlier population gates vanish.
- 1+Λ ≤ 2H²ρ and 1+π^{−1} ≤ 2ρ.
- 𝒫(au) ≤ 𝒫(a)u^e for u ≥ 1.
- (2C)^{4⌈s⌉}ν^{−s} ≥ 1 for ν < (2C)^4.

All correct. The quantifier order ∃c,c₀,C₀ ∀κ ∀s ∃K ∀n matches P479 round 6.

## 3. Numerics (checks.py)

| Check | Result |
|---|---|
| §2, m = 4n, 20 seeds | Ave z₂ = 2.018±0.17 (n=100), 2.024±0.08 (400), 2.006±0.05 (1000). Lean γ = 2; the inverted ratio predicts 0.5. |
| §6.1 | Φ(−t) = 1.6e−1, 2.3e−2, 3.2e−5, 6.2e−16 at t = 1, 2, 4, 8; each ≤ e^{−t²/2}. At t = 8 it is below (1+t)^{−10} = 2.9e−10. |
| §6.2, n = 1500, m = t²n, 10 seeds | Ave z₄⁴: 9.02±0.58 vs population 9.37 (t=1); 12.82±0.40 vs 12.89 (t=1.5); 24.8±5.1 vs 24.6 (t=2). Lower bound 4/(π²p_t) = 2.6, 6.1, 17.8. |
| Lemma 5.3 | min λ_min/bound = 1.0000 over 20 000 Grams (r ≤ 5, chained rows); det = Π pivots. |
| Lemma 13.1 | 0 violations of (≤ 4K+1 blocks, det ≥ ½) over 2000 projectors with P_ii ≤ ½. |
| (48) | P_R(Z_i − Z_Fâ) − γH_RĜ_R^{−1}Ave[Z_Rh^⊥]: max error 5.0e−16. |
| Relative Stein, Borel gate | d = E[z₀ sign(g + γcz₀)] = √(2/π)γc/√(1+γ²c²). d/W → 0.6366 as γ → 0, so it is linear in the weight W = γ (MC agrees within noise). |

The answer lists no numerics of its own. Its "checks" (§17.1) are boundary cases, and all of them hold.

## 4. Exponents left implicit

Closed forms, with N = 10+K+d and D = (100N)^{20N}:
- deg T_l ≤ 4D^{10l+20};
- deg V ≤ 4D^{10N+120};
- e = deg 𝒫 ≤ (4D^{10N+120})^{10(K+1)};
- c = (N+2)e and c₀ = 2c.

B_p has degree pD^{1/4}·(deg V)^{10K} in X. These are astronomically large but finite and program-fixed, which is all (A) and the ν^{o(1)} corollary need.

Implicit, not numeric: H_geom, H_tree (finite maxima/sums over the program) and L_r (stated).

Every "similarly": none essential. The flagged sketches are Lemma 7.2's differentiation under the integral, Lemma 8.3's a.e. completion, §13's stopped process, and Lemma 14.1 (only needed for reuse).

## 5. A possible simplification (unverified)

Under `simplePrefix`, the partner u of i is partner-free.
- The population Stein bound needs no Lemma 8.4: (45) plus Lean's `Cancellation` suffice.
- 8.4's derivative is used only in Lemma 14.4. One could instead telescope μ̂ − μ kernel by kernel. Each Gaussian kernel difference has a mean-shift error ε(α_{·,j} + b) and a scale error ε. Then apply the existing `Cancellation` to the resulting function of z_{<j}.
- I have not checked that this closes with weight W + Xb_a. If it does, it avoids formalising the rank-one splitting. Otherwise formalise 8.4 in its diagonal form (§6, item 8).

## For the Lean rework

Notation:
- ρ_n := Λ_n/π_n, with Λ_n = 1 + max_{k<K, t, T : Refocusing U k t} T.monomial n;
- π_n = min{pivot n k : k < K, 0 < pivot n k}, or 1 if empty;
- ν = minDim n, b_c = `floorScale` = √(ν/n_c), ε = ν^{−3/8};
- `Ctl ρ q :≡ ∃ B c, 0 ≤ B ∧ ∀ i, |q i| ≤ B·ρ i ^ c`.

First prove ρ_n ≥ ρ₀ := 1/(1+max_k φ_k(0)²) > 0, via π ≤ φ_first(0)² and Λ ≥ 1. With it, `Ctl` is closed under +, ×, and composition with polynomials. Index set: all positive profiles. Constants are per profile through ρ, not uniform over D_R.

1. **RegularLaws.** `poly` is unchanged. `moments: ∀ p, Ctl ρ (fun i => ∫(1+‖u‖)^p ∂μ i)`. Drop `lower` and add `equiv: ∀ i j, μ i ≪ μ j`. `Transition.regular` propagates `equiv` (s > 0 gives a positive density; s = 0 with m = 0 gives the same graph). Survives (Lemma 5.1, Cor 9.4).
2. **PivotBounds.** `(∀ i, pivot i k = 0) ∨ (∀ i, 0 < pivot i k)`, from `equiv`: E φ² = 0 iff φ = 0 a.e. Add `Ctl ρ (pivot · k)`. The floor π_i ≤ pivot i k is then definitional. Survives (34).
3. **SteinBound.** `∃ B c, ∀ i, |stein i k t| ≤ B·ρ_i^c·refocusSum i k t`. Survives (17). The route is `relative_bound` with l replaced by π_i.
4. **Osc** is unchanged. **Transition:** `Channel V_i d l_i S_i` with per-profile constants, `Ctl ρ V`, `Ctl ρ S`, `Ctl ρ (1/l)`, and d fixed. Survives (41).
5. **Backward.** `∀ p, ∃ B c q, ∀ i A w f, Osc A p w f → ∃ g v, Osc (A·B·ρ_i^c) q v g ∧ v t ≤ budget i k t w ∧ (integral identity)`. Survives (44) with β = α and B(p, y) from (42)–(43).
6. **Cancellation.** `∀ p, ∃ B c, ∀ i t, t < k → partners t = ∅ → ∀ A w f, Osc A p w f → |∫ z_t f dμ_i| ≤ B·ρ_i^c·A·budget i k t w`. Survives (45)/(46). No covariance qualification is needed under `simplePrefix`.
7. **Cube lemma.** Keep `projected_cube`/`projected_floor` as they are. Feed M = B·ρ^c·n from the row moments (item 1).
8. **Leverage.** On the record, max_l P_ll ≤ B·ρ^c·n_a^{−1/2}, from (52) and (57) with Ĝ^{−1} ≤ 2/π. Off probability L_r m^{1−r/2}.
9. **Score lemma** (only if §5's alternative fails). Diagonal form. Take z_j = r_{θ,j}(z_{<j}) + σ_{θ,j}ξ_j, with σ_{θ,j} ∈ [1/x, x] or deleted, r affine in θ ∈ [0, 1], and pointwise oscillation of r_j in coordinate t ≤ x·α_{t,j}. Take f ∈ Osc(A, p, w), u partner-free, and b depending on z_{<u}. Then |∂_θ^{0,1} E_θ[(z_u − r_u)σ_u^{−2} b f]| ≤ A·B_b·T(x)·Σ_j L^{α}_{u,j}w_j, with T(x) a fixed polynomial.
10. **Induction record** at prefix j, on an event of probability ≥ 1 − K_s ν^{−s}, assuming ρ^{c₀} ≤ √ν/C₀:
    - |q̂_k − q_k| ≤ Bρ^c ε;
    - |γ_k(d̂_{k,t} − d_{k,t})| ≤ Bρ^c ε (refocusSum k t + b_{out k});
    - q̂_k > 0 iff q_k > 0;
    - parameters `Ctl ρ`.

    Survives (62)/(68) with the identity γ_k·b_{in k} = b_{out k} (a one-line lemma from `edgeRatio` and `floorScale`).
11. **Theorem 1′.** `∃ c c₀ C₀, ∀ κ ∈ (0, 1/8), ∀ s, ∃ K, ∀ n, 2 ≤ ν → ρ_n^{c₀} ≤ √ν/C₀ → law{ν^{−κ}ρ_n^c ≤ |Ave_c f − realLimit(moving U n) c f|} ≤ K ν^{−s}`. Survives (§15).

    Corollary: along profiles with ν → ∞ and Λ, 1/π = ν^{o(1)}, the error tends to 0 at every order.

Not to formalise now:
- Lemma 5.3, §10, the §11.4 qualification and the β regression edges. Keep them for a future reuse extension (P479's scope warning on two-step SGD).
- §13's block-comparison route, which duplicates `projected_cube`.
