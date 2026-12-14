# P484 referee (native Opus, 2026-12-14): answer P484_smooth_feedback_dyck_tracking.md

Givens read: the answer (`origin/pro-answers:results/pro_answers/P484_smooth_feedback_dyck_tracking.md`, all 2099
lines), its prompt (self-titled P482), P479-opus.md §3.2 (the literal Theorem 3 / Lemma 3.1 / (F0)–(F2), (Z)),
P479-referee-opus.md (T3 rows, fix list), P483 §1, §3–§4. Landed Lean on master: `Proofs/DyckTracking/{Kernel,
Nondegenerate, Paths, Backward, Cancellation, Bounds, Cube, Family, Fluctuation, Menu, Grid, Tracking, High}.lean`,
`Proofs/DyckRegion/PathSum.lean`. Numerics: `/tmp/claude-0/s/233208687311/scratchpad/ref484/num/{ce21,active,analytic,
paths,lem71}.py` (numpy/scipy/sympy, ≤ 1 core, small sizes).

## Bottom line

The answer is mathematically sound in its main line (Parts A, C, D). I found no wrong inequality. The parametrised
transition/backward/cancellation (§4), the derivative-weight Lemma 7.1, the cube-uniform local sampling events with
substitution of the random x̂ (§10), the three feedback errors (§11) and the backward tolerance recursion (§12–13) check
line by line. Two framing claims are overstated:

1. **"Closed centres" is not a correction to P479.** P479 already states (F3′) "for every θ ∈ K_{<s}" with K the
   *compact closure* of the centres, and (Z) on a neighbourhood of K. The §2.1–2.2 counterexample is correct
   (numerically confirmed) but refutes only the brief's paraphrase "at every centre".
2. **Adjoining the Gaussian transition parameters to the cube is sound, but not necessary.** Landed Theorem 1 handles the
   empirical (shift, scale) by a 2-D 4-adic grid with Tariffs (`Grid.lean`, `Menu.lean`, `Adaptive.lean`,
   `Movement.lean`). The cube route is the right extension for θ, because that grid's summability is tied to dimension 2.

The genuine new defect in P479 is the **ambient-Lebesgue (F3′)**. A gate that reads a deleted (Z) coordinate passes
P479's literal hypotheses on the closure and still fails. My combined counterexample (§3 below) refutes P479's Theorem 3
as literally stated. The answer's active-coordinate convention fixes it. Borel measurability of Φ (§2.3) is a minor real
fix.

L = 0 does **not** reproduce the landed invariants verbatim. The norms differ (ℓ¹ vs Lean's sup and max). The Transition
is the product-form special case with variance q, where Lean uses an arbitrary `Osc` mean with std s. Backward drops
Lean's ψ-pairing. The induction (Plain/Signed/Avoids over countable menus) is replaced, not extended. All of these are
restatements, not errors.

Smoothness: the main chain needs only mixed θ-derivatives of order ≤ L, plus one first derivative. The "+1" in C^{L+1}
is used only by optional derivative tests. So (F1) as stated is sufficient with room to spare.

## Verdict table

| # | Answer's claim | Verdict | Reason / fix |
|---|---|---|---|
| 1 | §2.1–2.2: finite-centre positivity fails; closure needed (Lemma 3.1 and Thm 3 "REFUTED as literally stated") | ACCEPT WITH FIXES | The example is correct: θ̂₂ = Ave z + Ave z²/N holds exactly, and P(θ̂₂<0) ≈ 0.35–0.42 for N = 4–24. But P479 already uses the closure K_{<s}, so this refutes only the brief's paraphrase. Bound (6) is vacuous for N < 40, though true. Relabel as "P479 statement confirmed; closure is essential". |
| 2 | §0.1, §2.4: Lebesgue measure on active coordinates only | ACCEPT | A genuine P479 defect. Lemma 3.1 fails (φ_s = u₁ with u₁ deleted). Theorem 3 also fails literally: see my counterexample in §3. |
| 3 | §2.3: Borel Φ, or else outer probability | ACCEPT | Minor. P479's (F0) never says Borel. |
| 4 | §2.4: same-orientation reuse breaks it | ACCEPT | Out of scope (simple usage). Correct. |
| 5 | §3: path weights D^b, P_i, Lemma 3.1a (11)–(13) | ACCEPT | D^P = Lean `pathWeight` (`pathWeight_rec`). P_i = `refocusSum i t(i)` (`refocusing_path_sum`). γ_t (named by the first use) equals the landed `edgeRatio` of the return. (11)–(13) hold on 3000 random structures. |
| 6 | §4: POsc, Lemmas 4.1–4.3, "L = 0 is exactly Osc/Transition/Backward/Cancellation" | ACCEPT WITH FIXES | Proofs check, and (26), the Hermite sums, G(p) and the (2N)^N count are verified. Not verbatim: ℓ¹ norms versus Lean's sup norm and max pair norm; product-form mean with variance q; no ψ-pairing in Backward. "Unread t" in (52)/(54) must read "first use" (`U.partners t = ∅`). |
| 7 | §5: compactness Lemmas 5.1–5.3 (corrected Lemma 3.1, both directions) | ACCEPT | Every limit, Scheffé and tail step checks. For the forward direction the minorant (32) supersedes it, as landed `Nondegenerate.lean` already does. The compactness route is needed only for the converse. |
| 8 | §6: explicit population constants (32)–(36) | ACCEPT | Acyclic. (32) > 0 by DCT continuity in η plus compactness of C_j. The floors ℓ_j and moduli δ_ℓ are functional data, not polynomial (as §14.1 says). |
| 9 | §7: w_v(∂_θH) ≤ 2AT_i\|a\|(w_v + w_i(1+\|a\|)1{v∈in(t′)}) for the mean-shift difference; §7.2 qualifications | ACCEPT | Proof checks. Numerics: osc(∂_θH)/\|a\| tends to 2.06 (v ∈ in(t′)) and 0.12 (v ∉ in(t′)) as a → 0. For a θ-dependent test, the full-integral version stays at 1.60 at a = 10⁻³, so §7.2 holds. P479's bound is right for θ-free G. |
| 10 | §8: adjoin (λ_i, q_i) to the cube; Lemma 8.1 | ACCEPT WITH FIXES | Sound. The cube is (θ, η, λ, q), dimension ≤ 2L + 2K, at most one derivative per coordinate. "Must" is too strong: landed Theorem 1 uses a 2-D grid. The index set (17) (aux order 2K+L+1) is over-generous; mixed order ≤ 2K suffices. |
| 11 | §9: Lemmas 9.1–9.2 (moment bound, rank-1 projected cube sampling) | ACCEPT | Constants re-derived. The greedy 4-group partition is verified. Redundant with landed `projected_cube`/`projected_floor`, which allow arbitrary rank with diag ≤ ½ and any Param p. Reuse those after an affine rescale. |
| 12 | §10: local events (48) as sup over the full rectangle, telescoping Lemma 10.1, (51)–(55) | ACCEPT | Substituting x̂ is legal because the event is a deterministic-rectangle sup. Class-c chains depend only on class-c rows and scalars (simple usage). Projection bias is absorbed by the density-ratio comparison. |
| 13 | §11: three extra errors (56), (58)–(60), (61)–(62) | ACCEPT | The quotient identity and C_path, C_tr dominance check. b_i = P_i + ρ keeps (60) meaningful at P_i = 0 and matches Lean `gain = budget + floorScale`. |
| 14 | §11.4: common null set for inactive gates at random θ̂ | ACCEPT | Countable dense D_i plus continuity in η plus per-row conditional absolute continuity (variance ≥ ℓ/4). Fills a gap P479 glossed. |
| 15 | §12: backward tolerances (63)–(64), Lemma 12.1 | ACCEPT | 2C_tr·e_{r−1} ≤ e_r; δ_ℓ > 0 by compactness. Only continuity *at* points of C^Φ is used (weaker than (F2)); the neighbourhood is used only for the Borel modification. |
| 16 | §13: final rate (68), θ̂ → θ* at every order | ACCEPT WITH FIXES | Correct. Simplifications: the first-η-derivative tests are unused in the main chain, so drop the (L+1) factor in N_loc and C^L in θ suffices. M_K(2mP) correctly absorbs C^{2mP}G(2mP). |
| 17 | §14.1: constants cannot be polynomial in K, L, R alone (Φ_M, φ_δ) | ACCEPT | Trivially correct. |

## 1. Statements against the landed Lean (task 1)

- **Osc** (`Kernel.lean`): growth `|f u| ≤ A(1+‖u‖)^p` and oscillation `A·w j·(1+‖(u,v)‖)^p`, with sup norm on
  `Row k` and max norm on pairs. The answer uses r(u) = 1+‖u‖₁ and r(u,v) = 1+‖u‖₁+‖v‖₁. The two agree only up to k^p.
  POsc with 𝒥 = {0} is Osc after switching to Lean's norms. The answer's inequalities survive that switch, since
  `growth_append` gives ‖append u y‖ ≤ ‖u‖+|y|. The constants C_i, T_i must be recomputed.
- **Transition** (`Nondegenerate.lean`): `Channel V d l S b m s` takes an arbitrary `Osc V d b` mean, the std s,
  the branch `l ≤ s ∨ (s=0 ∧ m=0)`, and `live` (all positive or all zero). The answer's (18)–(19) take the mean
  b_iλ_iφ_{t(i)}(u;θ) and the variance q ∈ [ℓ_i/2, 2S_i]. At L = 0 with fixed parameters this is the special case
  m = a*φ_t. Its weight vector is b = `transfer U n k` = P_k·1{j ∈ reads t(k)}, which is exactly what `cancel_step`
  passes. Change: Channel gains a parameter (θ, λ, q) and the product form. Switch to the std √q or restate the
  rectangle in s.
- **Backward** (`Backward.lean`): `∀p ∃B ∃q`, with the result g on `Row (t+1)` and the ψ-pairing
  `∫ψ(restr u)·f dμ_k = ∫ψ·g dμ_{t+1}` for bounded Borel ψ. The answer states only `∫F dμ_k = ∫F_t dμ_t`, with an
  explicit transform 𝒯_i. The weight Σ_v D^P_{tv}w_v is Lean's `budget U n k t w`, because `pathWeight_rec` is the
  recursion D = I + D·E^P with E^P_{vi} = refocusSum(i,t(i))·1{v ∈ reads t(i)}. The ψ-pairing follows from the same
  kernel identity and must be kept. Indices: Lean stops at t+1 (keeping coordinate t); the answer's F_t is the same
  object.
- **Cancellation** (`Cancellation.lean`): `|∫ eg u t·f dμ_i| ≤ B·A·budget(N i) k t w` for `U.partners t = ∅`. Answer
  (31) with b = P gives the same, with an explicit 𝓑_k(A,p), which is linear in A.
- **PivotBounds / SteinBound** (`Bounds.lean`): the same dichotomy. The answer supplies explicit l = ℓ_j (32), S_j (33)
  and B = (U_j−1) (34)–(36).
- **RegularLaws.lower**: the single-test form stays valid θ-free. §6.4's η² example correctly shows that it does not
  extend to families. The family form needs (32).
- **Induction**: landed `Tracks = Plain ∧ Signed ∧ Avoids` quantifies over countable menus with `Tariff` and the
  filter `high`. It controls the random (shift, scale) by the 2-D grid (`Grid.lean`, whose `edge_tariff` sums
  16^j·2^{−6j}). In L dimensions the same grid gives 4^{Lj}·2^{−6j}, which diverges for L ≥ 3. So it does not extend
  to θ without raising the floor order. The answer replaces this layer by the (48) cube events and telescoping. That
  is a replacement, which §14.2 admits.
- **Cube lemma**: `projected_cube` is indeed uniform over `Param p` (mixed partials via `Along acPair`, a common
  pointwise majorant `Family`). Landed Theorem 1 calls it only at p = 0, through `menu_bound`. The rework uses it at
  p = 2L+2K. The majorant comes from POsc growth: |∂^α G(u_a, m̂+√q̂ξ)| ≤ H·C^P·r(u_a)^{d′P}(1+|ξ|)^P, uniform in
  the cube.

## 2. Line-by-line notes (task 2)

**(A) §4.** The density derivative identity (26) and the Hermite coefficient bound are fine, and the T_i(p) amplitude is
dominating. The majorant for dominated differentiation, polynomial × e^{−y²/(8S)} from (y−m)² ≥ y²/2−m², is fine. In
(28), subtracting F(v,0) in the second line is legitimate because ∫∂^α_x p_{m,q}dy = 0. Lemma 4.2 is induction on the
suffix with the downward envelope; it is fine. In Lemma 4.3, the subtraction at the centred first-use coordinate holds
for every x, so it commutes with ∂_x; fine. Gap: Lemma 4.1 assumes F's derivatives are continuous in x for each row.
Continuity in x of K_iF's derivatives is by DCT with the same majorant; this should be stated. "Unread" means "first use"
throughout.

**(B) §5–6.** Lemma 5.1 gives pointwise convergence from continuity of φ in θ, the reverse-order normalisation by
Tonelli, and Scheffé through min(p_h,p_∞). Lemma 5.2: the tail ≤ AM/T, the Fatou moment bound and the DCT on {r ≤ T}
are all fine. Lemma 5.3 forward: contradiction at a limit centre in C_j; fine. Converse: choose n_h with
θ*(n_h) → η ∈ C_j; this needs the earlier floors, which are a hypothesis. Measurability: p_h is Borel, and g_h is
Borel as a composition. The forward direction is redundant given (32). The minorant h_{<j} matches Lean's `minor`.
(32) needs η ↦ ∫min(1,φ²)h to be continuous (DCT with majorant h) and positive on C_j, which is compact.
- **The closure counterexample.** n = (n_b, n_c, n_d) = (N, N³, N). The only tree monomial is
  `edgeRatio(return) = √(n_b/n_c) = 1/N`, so the profile is in D₁. The gate (η₂)₊⁶ is C⁵ ⊇ C^{L+1} for L ≤ 4. The test
  1{y=0} is Borel and bounded. The program violates P479's own (F3′), which is stated on the closure, at η₂ = 0. So it
  is excluded by P479, as intended.

**(C) §8–12.**
- (48): conditional on the transcript, a fresh row is √q̂·g with g iid. A return is m̂ + √q̂·((I−P_x)g)_a by (5). The
  Lemma 9.2 bound then covers (1/n)Σ[F_a(Y_a) − E F_a(G₀)] = μ̂_i G − μ̂_{i−1}K_i^{x̂_i}G. The projection bias is absorbed
  because, on each group, the density ratio relative to iid is ≤ √2.
- Telescoping (Lemma 10.1): the transition-i entries of x̂_k equal the executed (θ̂_{<i}, λ̂_i, q̂_i), because scalars
  are never overwritten. Fine.
- (56): this uses (53) at η = θ̂, which is legal because (53) is a sup over η.
- (58): γ_t·kτρ_{c(t)} = kτρ_{c(i)} by (13), and γ_t·W^b_t(2·1_{in(i)}) ≤ 2P_i + 2KD²ρ by (12). Fine.
- (60): â − a* = γ(Î−I*)/q̂_t + a*(q*_t−q̂_t)/q̂_t, verified. Also |a*| ≤ (U−1)P_i ≤ U·b_i and |q̂_t−q*_t| ≤ Δ (q is a
  cube coordinate). Fine.
- Leverage (49)–(50): P_aa ≤ 2A²/(ℓ√n). The cutoffs 16, 64, 1600 are verified, with bound ½ at each cutoff.
- (66): this uses the conditional variance ≤ q̂ ≤ 2S on E_{r−1}, which is measurable with respect to the transcript.
  Fine.
- Extra-error-2 claim: Lemma 7.1 proves the bound for the mean-shift difference H = ∫F[p_{ag,q}−p_{0,q}]. That is
  the object (59) needs. The main chain does not even need (59): (58) goes through (54)+(44).
- Cube dimension and smoothness: the cube is θ (L) + η (L) + λ_i (one per active return) + q_i (one per active
  step), ≤ 2L+2K. Mixed partials use each coordinate once, so per gate the θ-order is ≤ L and per test the η-order is
  ≤ L. FTC in (43)/(44) needs one first derivative of a population integral. C^L in θ therefore suffices. C^{L+1} is
  needed only for the "first η-derivative" tests, which feed only the optional (57)/(59). The Gaussian kernels are
  C^∞ in (λ, q), so adjoining them costs no hypothesis. It is sound.

**(D) §13.** (67): n_c^{−m}·ρ_c^{−2m} = ν^{−m}; fine. The count N_loc is a valid upper bound. Theorem 13.1: the final
error is Kτ + JH·e_M ≤ 2C_tr·e_M ≤ ε/2, and max|θ̂−θ*| ≤ e_M < ε, giving every order at B·ν^{−s} with m = ⌈s⌉. The
outer-probability remark via the Borel modification is fine.

Implicit constants: none hidden. B depends on ε through τ = e₀, and on the functional data ℓ_j (32), δ_ℓ (63) and
r_safe. The answer states this. No "similarly" carries a proof step.

## 3. Numerics and falsification (task 3)

- **CE 2.1/2.2** (`ce21.py`). The identity θ̂₂ = Ave z + Ave z²/N holds to 4e−16. P(θ̂₂<0) = 0.348, 0.372, 0.377, 0.394,
  0.418, 0.408 for N = 4, 6, 8, 12, 16, 24 (±0.015–0.04). The large-N limit is ½. Bound (6), P(G<−1) − N^{−1/2}, is
  negative (vacuous) for N < 40; that is true but weak. The population pivot is N^{−12}.
- **My counterexample to P479 Theorem 3 as literally stated** (`active.py`). Make step 0 inactive (gate ≡ 0, in Z,
  coordinate u₁ deleted). Take the final fresh gate φ(u;η) = (η₂)₊⁶ + u₁ with the §2.1 scalars. Ambient
  Leb{φ ≠ 0} > 0 for every η, so P479's (F3′) holds on the closure and the step is not in Z. The executed gate is
  (θ̂₂)₊⁶. The output is identically zero with probability 0.387 (N = 8) and 0.388 (N = 16), while the population output
  is N(0, N^{−12}). So the 1{y=0} test fails. The answer's active-coordinate (F3′) excludes this program.
- **Lemma 3.1 failure, ambient form**: φ_s = u₁ with u₁ deleted gives q*_s ≡ 0 although ambient (F3′) holds. This is
  analytic.
- **Analytic checks** (`analytic.py`). (26) holds symbolically for a < 4, c < 3. The Hermite coefficient sum is ≤ h! for
  h ≤ 24. G(0..3) = 2, 6, 100, 5768, and E(1+|G|)^p ≤ G(p) for p ≤ 25. The count Σ_k S(N,k)2^k ≤ (2N)^N holds for
  N ≤ 15. Lemma 9.1 Monte Carlo (Gaussian, centred exponential, Rademacher; m = 1–3; n ≤ 20): no violation beyond MC
  noise at m = 1, where it is an equality. The greedy partition never needs more than 4 groups (20 000 random v).
- **Lemma 3.1a** (`paths.py`): (11), (12) and (13) hold on 3000 random simple-usage structures; the worst slack is −30.
- **Lemma 7.1 / §7.2** (`lem71.py`): see verdict row 9.
- **§14.1 (Φ_M) and §10.4 ((1+θ)² variance)**: immediate, no numerics needed.

## 4. Compatibility with P483 (§3–§4)

- **Shared**: both use the explicit recursive path weights (P483 (8)–(10) ≈ D^P, P_i), Convention II ratios
  (`edgeRatio`), explicit transforms that are polynomial in (Λ, 1/π, envelopes) for fixed degrees, and a
  differentiated cancellation for random sample parameters. P484's 𝒯_i, 𝓑_k, S_j, U_j, M_j are polynomial in
  W ~ Λ, 1/ℓ ~ 1/π and A.
- **Differences to reconcile**:
  - Norms: P483 is Euclidean, P484 is ℓ¹, Lean is sup. Use sup.
  - Usage: P483 allows reuse with regression on the earlier same-orientation gates (its (13)–(15)). P484 is simple
    usage only, and its product mean b λ φ_t is the F_i = ∅ case of P483 (14).
  - Floor π: P483 derives it from chronological Gram pivots. P484 derives ℓ_j from the functional integral (32),
    which is non-polynomial because of θ. One invariant set can take π (= min ℓ_j) as a *numerical input*, supplied by
    either answer.
  - Rate: P483 gives an absolute rate (Pν^{−3/8}). P484 gives fixed ε at every order. Both come from the same local
    sampling events at different tolerances.

## For the Lean rework

Surviving statements, all in Lean's sup norms. Constants are explicit and polynomial in the listed numerical inputs
unless marked functional.

1. **Hypotheses (Theorem 3).**
   - Simple usage.
   - Gates, moments and tests are jointly Borel, C^{L+1} in θ (C^L mixed suffices for the main chain), with every
     θ-derivative polynomially bounded locally uniformly in θ.
   - Φ_ℓ is Borel and locally bounded, and continuous at every point of C^Φ_ℓ (a neighbourhood if Φ is not Borel).
   - Active/inactive dichotomy on **closed centres with active-coordinate Lebesgue measure**: inactive means
     φ_j(·;η) = 0 λ_act-a.e. for η in an open U_j ⊇ C_j; active means λ_act{φ_j(·;η) ≠ 0} > 0 for every η ∈ C_j, where
     C_j = closure{θ*_{<j}(n) : n ∈ D_R}.
2. **POsc** (replaces `Osc`). Jointly Borel F(u,x) with x in a rectangle X; mixed parameter derivatives indexed by
   masks (the `Jet`/`Mask` of `Cube.lean`) plus a first-derivative layer; growth A(1+‖u‖)^p and coordinate-j
   oscillation A·w̄_j^α(1+‖(u,v)‖)^p with downward envelopes. With p = 0 it is `Osc`.
3. **Parametrised Transition.** Mean m_i(u;x) = b_iλ_iφ_{t(i)}(u;θ) with |λ_i| ≤ U_i; std or variance in
   [ℓ_i/2, 2S_i]; the inactive branch is (20). Law identity (21) with Lean's ψ-pairing kept.
4. **Lemma 4.1 / 4.2 (parametrised Backward).** Amplitude-degree transform 𝒯_i (24). Weight at t ≤
   Σ_v D^b_{tv}·w̄_v^α. With b = P this is `budget` (`pathWeight_rec`, `refocusing_path_sum`).
5. **Lemma 4.3 (parametrised Cancellation)**, for `U.partners t = ∅`: |∂^α_x∫z_tF dμ_{k,x}| ≤ 𝓑_k(A,p)·W_t^b(w̄^α).
6. **Lemma 3.1a**: W^b ≤ W^P + 2KD²ρ_c, and γ_tW^b_t(2·1_{in(i)}) ≤ 2P_i + 2KD²ρ_{c(i)}, with b_i = P_i + ρ_{c(i)}
   and ρ_c = `floorScale`.
7. **Population constants**:
   - ℓ_j (32) (functional), via the landed `minor` minorant;
   - S_j (33), U_j (34), M_j (35);
   - Lemma 6.1 (36).
   The converse of Lemma 3.1 (Lemmas 5.1–5.3) is optional; formalise it only if necessity is wanted.
8. **Lemma 7.1**: the mean-shift difference bound (39). Needed only if (59) is used; the main chain does not need it.
9. **Lemma 8.1**: Lipschitz stability (43)/(44) in (x, η) with constant JH.
10. **Local sampling event (48)**: the sup over the full rectangle of (x, η), of dimension ≤ 2L+2K. Prove it with the
    landed `projected_floor` at p = 2L+2K after an affine rescale to [0,1]^p, at floor ρ_c, with the leverage event
    (49)/(50) supplying diag P ≤ ½. Lemma 9.2 need not be ported.
11. **Telescoping Lemma 10.1** with substitution of x̂ on the event, then (51)–(54). These replace
    `Plain`/`Signed`/`Tracks`. Grid, Menu, Adaptive and Movement become dead code if the cube route is adopted;
    delete them in the same change.
12. **Errors (56), (60), (61), (62)**, the common null set (§11.4), the tolerances (63)–(64) and Lemma 12.1.
13. **Theorem 13.1**: P(test error ≥ ε or max|θ̂−θ*| ≥ ε) ≤ B·ν^{−s} on D_R, with B from (68); N_loc may drop the
    factor (L+1).
14. **Quantitative merge.** Carry (Λ, π, A, degrees) as explicit inputs of items 2–6 and 9–11. P483 supplies π for
    general reuse, θ-free. P484 supplies ℓ_j from (32) and the moduli δ_ℓ (63), which are functional. With fixed ε
    and fixed θ-data, the bound is polynomial in (Λ, 1/π, A, 1/τ).
