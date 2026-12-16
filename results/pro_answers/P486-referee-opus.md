# Referee report: P486 (uniform nondegeneracy under reuse, Corollary 2*(2))

Checked against origin/master 630dcb77. Lean read: DyckTracking/{Reuse,Hat,HatChain,DualHat,Regression,Size,Paths,Uniform,Nondegenerate,Kernel}.lean, BorelFeedback/VarDim/{FrozenMoments,Refocusing}.lean, DyckRegion/PathSum.lean, Programs/{Defs,Measurable/Limit}.lean, and claims/dyck_tracking.py.

**Overall: the main theorem is correct.** Every load-bearing step holds, and I re-derived the constants. Five items need wording fixes or Lean-plan fixes. None is a gap in the mathematics. I found no counterexample to the one-profile-to-all-profiles step, and the reason is structural (§3 below).

## Per-claim verdicts

| # | Claim | Verdict | Note |
|---|---|---|---|
| 1 | Lemma 2.1, prefix consistency | correct | Lean already has this at the level of Gram entries (`scaled_population_gram_stage`, FrozenMoments.lean:120). |
| 2 | Lemma 2.2, retained set = I_k | correct, one fix | See §2. |
| 3 | Lemma 2.3, variational pivot | correct | In Lean, `cStar` is `solveMat` on the retained block. Identifying it with G⁻¹b needs `isUnit_det_gramMat_retained`, already used in Regression.lean:208. |
| 4 | §3.1, hats are correlated under reuse | correct, and no landed defect | See §5. |
| 5 | Lemma 3.1, eliminating the hats: Z_t = m_t(Z_<t) + ε_t | correct | Derived from `lawAt_eq_hat`, `hat_kernel` and `rowOf_append`. It needs a left inverse of `rowOf`: S(z)_a = z_a − r_a(z_<a). Lean's `limLaw` is already a triangular kernel with mean `meanStar`. Formula (11) gives the same kernel, so the two means agree ν-a.e. The answer needs (11) because `meanStar`'s Stein coefficients `dStar` are not among HatCtl's controls, while `hatCoef` and `yangLink` are. |
| 6 | Lemmas 3.2–3.3, Borel triangular translations preserve Lebesgue measure; positive density | correct | The Tonelli induction is right. The change of variables ∫f(Tx)p_ε(x)dx = ∫f(z)p_ε(Sz)dz is right. |
| 7 | Lemma 4.1 and Proposition 4.2, (LI) ⇔ positive at one profile ⇔ positive at all profiles | correct | See §3. |
| 8 | Lemma 5.1, the dual-function bound ‖v‖² ≤ tr(G_β⁻¹)·∫(vᵀF)²dβ | correct | Cauchy–Schwarz with D_a = Σ_b (G⁻¹)_ab F_b. β need not be a probability measure. |
| 9 | Lemma 5.2, ball radius T = √(1+2E/α) | correct | The tail is at most E‖v‖²/T² < α‖v‖²/2. At k = 0, E = 0 and T = 1. |
| 10 | Lemma 5.3, common density minorant (24) | correct | See §1. |
| 11 | Corollary 5.4, b_k = (α_k/2)·B^{−k/2}·exp(−kJ²(1+T_k)^{2d}/2δ) | correct | Taking v = (−c, 1) gives ‖v‖² ≥ 1, so no bound on c is needed. That is the right trick, because c can be unbounded (the witness in §8 has c = t). |
| 12 | Lemma 6.1, P_k from Cor 2*(1) | correct with fix | See §4. |
| 13 | Lemma 6.2, M = AB + B(1+AB), 1 + M = (1+B)(1+AB) | correct | Algebra checked. |
| 14 | Proposition 6.3, induction; Corollary 6.4, Gram blocks | correct, one fix | No circularity: size U k uses only pivots j < k (`pivotFloor` ranges over `range k`). Λ_{k,R} is `refocusMass_region` (Uniform.lean:66). The fix is the k = K edge case in §2. |
| 15 | §7, Lipschitz continuity on a bounded effective-parameter set | correct | Checked D = 1+A+2AB, the constant L, \|e^u − e^v\| ≤ (e^u+e^v)\|u−v\|, and the moment recursion (44). The bound evaluates gates at a fixed row, so gates need not be continuous. Not needed for the main proof. |
| 16 | §8.1, scalar counterexample | correct | It sits outside the setting, as the answer says. |
| 17 | §8.2, a repeated constant input | correct | — |
| 18 | §8.3, an inverse-polynomial floor in R is false | correct | See §4b. |
| 19 | §9, Lean plan | correct with fix | `PTransition.minor` (Nondegenerate.lean) needs a `PTransition` whose `osc_at` is a full `Osc` bound on the mean: growth **and** coordinate oscillation. "Only growth" holds mathematically, since `gaussMinor_le` reads only `.growth`, but the existing structure needs more. Either prove a direct minorant lemma from growth alone (recommended), or derive `Osc` for m_{t,n} from the gates' `Osc` and the controls on hatCoef and yangLink. The `Jet`/`Param` packaging of `PTransition` is built for the simple-usage population and does not fit the hat mean directly. |
| 20 | Theorem 1, "explicitly specified ℓ(U,K,R)" | overstated | Explicit only modulo the existential constants (B_r, c_r) of Cor 2*(1). In Lean the floor is existential. |

## 1. The common density minorant (attack 1)

**The answer proves it, with constants. It uses no law property that fails under reuse.**

The minorant uses three facts:

- the triangular kernel with independent innovations ε_t ~ N(0, q_t). This is the definition of `limLaw`/`stepRow` (Limit.lean:74–84), whatever the reuse pattern. Correlated hats never enter.
- the bounds q_t ≤ B, Σ|hatCoef| ≤ B and Σ|yangLink| ≤ B from `HatCtl.scale`, `.coef` and `.link` (HatChain.lean:85).
- the gate growth |g| ≤ A(1+‖u‖_∞)^d with d ≥ 1 (`gate_osc_all`).

Constants checked:

- (z_t − m)²/q_t ≤ (|z_t| + M W^d)²/δ, where W = 1 + ‖z‖_∞.
- |z_t| + M W^d ≤ J W^d.
- (2πq_t)^{−1/2} ≥ (2πB)^{−1/2}.
- The standard Gaussian density is at most (2π)^{−k/2}.

So (24) holds as stated. The constants are program constants (α_k, T_k, A, d) plus B_k and δ_k.

## 2. Lemma 2.2 and `mem_keep_iff_positive` (attack 2)

The exact statement (FrozenMoments.lean:155):

```
mem_keep_iff_positive (hB : P.jointBorel K) (hg : ∀ j < K, PolyBounded (P.freeze p j)) (hk : k < K) :
  j ∈ P.keep p k w ↔ j < k ∧ cls P.mat P.tr j = w ∧ 0 < P.pivot p j
```

- `keep` is `retained`: the j < k of class w with `cholRec (cls) (popGram …) j j ≠ 0`.
- The `_of_memLp` variant replaces `hg` with L²-membership of the inputs.

How the hypotheses are met:

- It holds at every `Scales p`, so at `moving U n` for every positive profile n.
- `Reusable.borel` supplies `jointBorel K`.
- `Reusable.growth n` (Regression.lean:179) supplies the growth hypothesis for each n.
- It does **not** require the earlier pivots to be positive.

This is exactly how Regression.lean:200–205 already uses it. The answer's use is legitimate at every profile.

**Fix.** The index condition is strict (k < K). Corollary 6.4's "any prefix" therefore cannot call this lemma at k = K. Either:

- state the Gram-block floor for prefixes k < K, or
- state it directly for the same-class sets {j < K : cls j = w}. Under positivity those sets are the retained blocks, and the floor follows from (37) via `scaled_population_gram_stage`.

## 3. One profile to all profiles, (LI) (attack 3)

**Verdict: correct.** I tried to break it and could not; the reason is structural.

- Under the no-zero-pivot hypothesis, ν_{n,k} has the everywhere-positive density (15) on all of ℝ^k, at every profile.
- The profile enters only through the finite Borel means m_{t,n} (Yang shifts and γ) and the variances q_t(n) > 0. Neither can create or remove null sets.
- So "g_k ∈ span{g_a : a ∈ I_k} ν_{n,k}-a.e." means the same thing as "… Lebesgue-a.e. on ℝ^k". This holds or fails independently of n.

**The measure behind "a.e."** It is Lebesgue measure on the full row space ℝ^k, equivalently N(0, I_k), not on the read coordinates. The two agree because the lifted gates are cylinder functions (Fubini).

**Correlated hats.** They are irrelevant, because the argument goes through the row kernel, not the hat law.

**The converse.** The largest-index argument is sound:

- If v ≠ 0 kills F_k, let j be the largest index with v_j ≠ 0.
- Every other index in the relation is in I_j: it is in J_k, so it has the same class as k, hence as j.
- Every function in the relation reads only z_{<j}. So the relation descends to η_j and then, by Lemma 3.3, to ν_{n0,j}.
- This forces q_j(n0) = 0, a contradiction.

**Attempted counterexamples, all of which fail:**

- Three steps with A, then Aᵀ, then A, where the gate is an indicator of the shifted coordinate. Positivity survives every γ; only the floor degrades, exactly as §8.3 shows.
- Reuse where the hat correlation is 1 (the §3.1 example). Pivots stay at 1 at every profile.

The statement is stronger than the question asked, but true.

## 4. Floor recursion and R-dependence (attack 4)

### 4a. Lemma 6.1 (fix)

`reuse_population` gives ∃ B c uniformly over the family it is applied to. To get program-only polynomials P_k, apply it to the family of all profiles with positive k-prefix pivots, with ρ = size U k. This gives |·| ≤ B·size^c, and B x^c is monotone for x ≥ size ≥ 1.

The answer's "fixed by the program" is then justified, but only existentially. Call ℓ "a positive floor computed by (32)–(34) from the constants of Cor 2*(1)", not "explicit".

### 4b. The counterexample in §8.3 (verified)

The program:

- z0 = A·1_m/√m
- z1 = Aᵀz0/√N
- z2 = B·1{z1 < 0}/√m, with N = t²m

The computation:

- q0 = 1.
- For instruction 1 there is no same-class earlier input, so q1 = E[Z0²] = 1.
- κ_{1,0} = E[(Ẑ0/q0)·Z0] = 1, and γ_1 = edgeRatio = √(N/m) = t. So Z1 = t + ξ.
- B is fresh, so q2 = Φ(−t) ≤ e^{−t²/2}.
- The only refocusing tree is the leaf 0 ∈ reads(1) with monomial edgeRatio(1) = t. So n ∈ D_t.

The indicator gate satisfies `Osc` with the `touched` weights, and `MomentFreeRegular`/`Reusable.of_moment_free` admits it. **So an inverse-polynomial floor in R is false. The example uses simple usage.**

### 4c. Open: the order in R

The answer's recursion puts 1/δ_k inside the exponent of b_k. That gives a tower-type floor in K: roughly δ_{k+1} ≈ exp(−poly(R, 1/δ_k)). §8.3 shows only exp(−Θ(R²)) at one level. Whether the tower is necessary is open.

A plausible mechanism exists: by Lemma 2*, Yang links can grow like poly(1/π), so one tiny pivot can shift a later mean by poly(1/π).

## 5. Do the landed Lemma 2* / Cor 2*(1) assume independent hats? (attack 5)

**No. There is no soundness issue in landed code.**

- `hatLaw U n k = CameronMartin.gaussLaw (hatMat U n k)` (Hat.lean:46) is the law of Lξ, i.e. N(0, LLᵀ). L = `cholStar` is the class-block Cholesky factor (`cholRec (cls …)` with off-diagonal same-class entries). So hats are correlated within a class and independent across classes.
- `dualAt` is (LLᵀ)⁻¹z (CameronMartin.lean:22), the full inverse covariance.
- `hat_kernel` (Hat.lean:526) is the correlated recursion Ẑ_k = hatCoef·Ẑ_{<k} + √q_k ξ.
- `DualHat`'s `hatIntegral` uses the mean c·x.
- The claim text of `dyck_reuse_population` says "the Gaussian hats push forward …" and "Y_t the t-th coordinate of the inverse hat covariance applied to the hats". Both are consistent with correlation.

The only inaccurate text is the P486 prompt's paraphrase ("hatLaw is a product of centred Gaussians whose variances are the earlier pivots"). Fix the prompt, or any doc carrying it, to: "hatLaw = N(0, LLᵀ), with independent innovations of variance q_j; independent across matrix/orientation classes only". VardimZdot.lean's "independent across matrix/orientation classes" is already correct.

## Refereed Corollary 2*(2), safe to formalise

**Setting.**

- `U : Usage C M 0`: no scalars, so moment-free.
- `h : Reusable U K`.
- `R : ℝ`, a finite bound.
- The region is `DyckRegion U K (R : WithTop ℝ)`.

**(a) Ratio independence.**

```
(∃ n₀ : PosProfile C, ∀ j < K, 0 < pivot U n₀ j) → ∀ n : PosProfile C, ∀ j < K, 0 < pivot U n j
```

**(b) Uniform floor.** Under the hypothesis of (a), or equivalently `∀ n ∈ DyckRegion U K R, ∀ j < K, 0 < pivot U n j` together with nonemptiness:

```
∃ ℓ > 0, ∀ n ∈ DyckRegion U K R,
  (∀ j < K, ℓ ≤ pivot U n j) ∧
  ∀ k < K, ∀ w : Fin (2*M), ∀ v : ℕ → ℝ,
    ℓ * ∑ a ∈ U.skeleton.keep (moving U n) k w, v a ^ 2 ≤
      ∑ a ∈ keep, ∑ b ∈ keep, v a * v b * popGram 1 (frz U n) (lawAt U n k) a b
```

The keep sets in (b) are those at prefix k < K, which is the range of `mem_keep_iff_positive`.

**Not to be claimed:**

- an explicit ℓ (only existential);
- any polynomial dependence on R (false by §8.3);
- anything with zero pivots (that is Cor 2*(3));
- anything with scalar feedback (L > 0).

**Optional, the exact structural condition (LI).** For every k < K, the family (g_a lifted to ℝ^k)_{a ≤ k, cls a = cls k} is linearly independent modulo Lebesgue-a.e. equality. Then (LI) ⇔ the hypothesis of (a). Formalise this only if a gate-level test is wanted. (a) is enough for (b).

**Proof route.**

1. Lemma 2.2 via `mem_keep_iff_positive`.
2. The kernel (12) via `lawAt_eq_hat`, `hat_kernel` and the left inverse of `rowOf`.
3. The positive density (Lemma 3.3). Transfer of a.e. linear independence through equivalent measures, giving (a).
4. A finite-family `floor_of_minor`: the dual-function Lemma 5.1 with β = the minorant. The linear independence it needs under β comes from positivity at one profile plus β ~ Lebesgue, as in `floor_of_minor`.
5. A minorant lemma from growth alone (Lemma 5.3 with the mean (11) and the bounds of Lemma 6.2).
6. A prefix induction as in `region_size` (Uniform.lean), calling `reuse_population` at prefix k with ρ = Λ_{k,R}/δ_k.

## Open

- Explicit constants for Cor 2*(1), and hence an explicit ℓ.
- Whether the floor's dependence on R really needs the tower or is a single exponential, exp(−poly R). §8.3 gives only the lower bound exp(−R²/2).
- The zero-pivot reuse case (Cor 2*(3)), where coordinates go dead and the minorant must use active sets, as `act` does in the simple case.
- Scalar feedback (L > 0).
- Decidability or certification of (LI) for concrete gates. It is a certificate, not an algorithm.

## Lean witnesses

In all three programs, A is an N×m matrix with input class "in" (width m) and output class "out" (width N), and t = √(N/m).

### (LI) holds: reused orientation, mean shifted by the profile

The program:

- instr 0: A·1 (gate g0 ≡ 1)
- instr 1: Aᵀ·z0 (gate g1(z) = z0)
- instr 2: A·z1 (gate g2(z) = z1). This reuses A in the forward orientation, so I_2 = {0}. The input z1 is in class "in", so the shapes match.

The pivots:

- q0 = 1.
- q1 = E[Z0²] = 1.
- Z1 = t + ξ1, so q2 = min_c E[(Z1 − c)²] = Var Z1 = 1 at **every** profile.
- The regression coefficient c = t is unbounded on the profiles. This is why Corollary 5.4 must use ‖(−c, 1)‖ ≥ 1 rather than a bound on c.

(LI) holds: H_2 = Gram of (1, z1) under N(0, I_2) is the identity.

As a Lean witness, compute the pivots at one profile, for example n₀ with N = m. Then (a) gives every profile.

### (LI) fails, although the gates are pointwise distinct and nonzero

The program:

- instr 0: A·1 (g0 ≡ 1)
- instr 1: Aᵀ·z0 (g1 = z0)
- instr 2: A·g2, with gate g2(z) = 1 + 1{z1 = 0}

g2 ≠ g0 on the hyperplane z1 = 0, but g2 = g0 Lebesgue-a.e. So q2 = min_c ∫(g2 − c)² dν = 0 at every profile, since ν has a positive density and Z1 = 0 is ν-null.

The Lean proof is `integral_eq_zero` with c = 1, using ν ≪ Lebesgue and the null set {z1 = 0}.

### A pure reuse-pattern violation

The program:

- instr 0: A·1 (g0 ≡ 1)
- instr 1: Aᵀ·z0 (g1 = z0)
- instr 2: A·z1 (g2 = z1)
- instr 3: A·(1 + z1) (g3 = 1 + z1)

Instrs 0, 2 and 3 share A's forward orientation, so I_3 = {0, 2}.

g3 = g0 + g2 identically, so q3 = min_c ∫(g3 − c0·g0 − c2·g2)² dν = 0 at every profile: take c0 = c2 = 1.

The Lean proof takes the trial vector (−1, −1, 1) in the variational form. No measure theory is needed.

Replace A at instr 3 by a fresh B: I_3 = ∅ and q3 = E[(1 + Z1)²] > 0, so (LI) holds. The same gates pass or fail depending only on the reuse pattern.
