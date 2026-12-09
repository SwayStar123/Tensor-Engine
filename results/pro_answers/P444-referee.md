# P444 referee report: VarDim beyond proportional schedules (G9)

Answers: **A** = `results/pro_answers/P444-neon.md`, **B** = `results/pro_answers/P444-carbon.md` (branch `pro-answers`).
Context checked on `claude/stoic-mccarthy-g877iz`: `docs/formalization.md` (G9), `Proofs/VardimRate/{Shared,SharedRate,Engine,Support}.lean`,
`Proofs/VardimPL/Moments.lean`. Numerical checks: `checks.py` (reproduced at the end).

Notation. D = number of MatMuls. A counts D in unfused syntax; B's fused horizon T equals D, so A's D and B's T are
the same quantity. ν = min n, q = p_ψ + 1, p_out = max(p_ψ, p) if ψ reads a terminal moment, else p_ψ. "β*" means the
sharp class exponent: P(dev ≥ ε) ≈ exp(−c ν^β) at fixed ε.

## 0. Bottom line

- **Both answers settle T1(c) and T2 correctly. Both prove the fixed-ε `K N^{-s}` shared-innovation rate for the Borel
  a.e.-continuous class (T3(a)) correctly.**
- **T1, transposed programs: A is right where they disagree.** A's bounds are valid and strictly stronger on both sides
  for bounded or Lipschitz tests. B's bounds are also valid, but weaker. B's polynomial-test witness adds a second upper
  bound that beats A's when p_ψ ≥ 2.
- **p = 0, p_ψ ≥ 1: A is right.** β* = min(1, 2/(p_ψ+1)). B's 1/(p_ψ+1) is a valid bound but not sharp.
- **T = 1 versus T ≥ 2 (forward):** there is no mathematical disagreement. Both say β_fwd = min(1, 2/(p_out+1)) at one
  MatMul and min(1, 1/(p+1), 2/(p_ψ+1)) from two MatMuls on. The difference is only bookkeeping: B's fused syntax puts
  "a terminal moment of g¹" at T = 2.
- **T3(a):** the rate in N holds with no margin condition. Slow decay of the limit mass near the discontinuities enters
  only the ε-dependent constants. B's sharper rates by envelope class are true. B's proof of the log-Weibull upper
  bound has a fixable gap.
- **B's Weierstrass–Dirichlet counterexample is true, but its proof has a real error:** the pigeonhole step controls a
  *difference* of times, not a time inside the swept window (confirmed numerically). It is fixable with syndetic
  recurrence of Kronecker flows.
- **A's Prop 3.1 is correct mathematics with a misleading label.** The Lean `ae_shared_zero_pivot` assumes
  `P : PLProgram` and is true. A's example refutes only its extension to Borel gates. That is still the useful point:
  the pivot route cannot be ported.
- **Overall: A is stronger, by a moderate margin (about 60/40).** A is sharper and cleaner on the main target T1(a)/(b)
  and more economical on T2. B contributes more side results (exact non-monotone schedule criterion, O(ν^{-1/2}) forward
  bias, rate classes for T3, the non-uniformity counterexample, and the `Typical`-on-a-filter Lean route). B also has
  more defective proof text: four lemmas contain mid-proof "Wait:" repairs, one of them a false statement.

## 1. Verdicts per theorem

Verdict key: **C** = correct; **CG** = correct with a fixable gap; **W** = wrong; **U** = unverifiable (too sketchy).

### T1(a): concentration

| Claim | A | B |
|---|---|---|
| Lipschitz program (p = 0) and Lipschitz test, with transposes and feedback, balanced box: C exp(−c ν min(ε², ε^{2/D})) | **C** (Lemma 1.1, Thm 1.1(1)) | **C** (Lemmas T1.3–T1.5, Thm T1.A1(1)) |
| p = 0 with a polynomial test, transposes allowed | **CG**: β = γ = 2/(p_ψ+1), or β = 1, γ = 2 at p_ψ = 1 (Thm 1.1(2), Lemma 1.3). **Sharp.** | **C but not sharp**: β = 1/(p_ψ+1), γ = 2/(p_ψ+1) (T1.A3(1)) |
| Forward PL, all profiles, no (G1) | **C**: β_fwd as above (Lemma 1.4, Thm 1.2) | **C**: same β (Lemmas T1.2, T1.6, T1.7, Thm T1.A2). Lemma T1.2 is false as stated for α ∈ (1,2), ε > 1 (see §2); only ε ≤ 1 is used. |
| General PL with transposes and feedback, balanced box | **CG**: β = min(1, 2/(p_out+1)) / (p+1)^{D−1} (Lemmas 1.5–1.6, Thm 1.3) | **C but weaker**: β = 1/Δ with Δ = (p_ψ+1)((p+1)^D − 1)/p (T1.A8, T1.A3(2)). The "radial refinement" 1/(max(q, 2)(p+1)^{D−1}) is an unproved remark. |
| Finite-n centring bias, general case | **C**: (G1) plus the median-anchor lemma (Lemma 0.2) anchors directly at ℓ(ρ_n). N₀(ε) is not explicit. | **C**: (G1) plus concentration (T1.5(1)). N₀(ε) is not explicit. |
| Forward Lipschitz bias, explicit | **C, weak**: (log ν/ν)^{2^{-D}} | **C**: O(ν^{-1/2}) on all profiles, using zero-pivot preservation for continuous gates plus Marcinkiewicz–Zygmund induction (T1.5(2)) |
| Schedule corollary: Σ exp(−c w_m^β) < ∞ for every c ⇒ complete convergence, hence a.s. under every coupling | **C** (Cor 1.4) | **C** (Cor T1.9) |

**Checked steps.**
- **Lipschitz case.** The surrogate is F_K = Ave ∘ Π_K, with Π_K the Euclidean projection onto the convex operator-norm
  ball. It is (1+K)^{D−1}/√ν-Lipschitz in the raw Gaussian seed. Gaussian concentration (Tsirelson–Ibragimov–Sudakov:
  P(|F − EF| ≥ t) ≤ 2 exp(−t²/2L²)) gives ν ε². The truncation bias is handled by Cauchy–Schwarz against the
  operator-norm tail. Both answers do this correctly.
- **A's ℓ_{2q}-ball lemma (Lemma 1.3).** This is the reason A gets 2/(q+1) where B gets 1/(q+1).
  - On C_M = {‖R̃‖_{2q,rms} ≤ M}, Ψ is M^q Λ/√ν-Lipschitz.
  - The norm ‖R̃‖_{2q,rms} is Λ ν^{-1/2q}-Lipschitz (Lemma 0.4), so P(C_M^c) ≤ exp(−ν^{1/q} M²/Λ²).
  - Balancing the two gives exp(−(νε)^{2/(q+1)}), which matches the single-big-jump lower bound.
  - B instead clips every coordinate at U, which costs U² ~ (νε²)^{1/(q+1)}: half the exponent.
- **Gap in A's Lemma 1.3, Step 1.** A asserts "ν^{1/q} ≥ ν^{2/(q+1)} ≥ X". This is false for q ≥ 2, since 2/(q+1) > 1/q.
  The needed bound E‖R̃‖ ≤ 3M/4 does hold if one compares with M instead of M*: Λ² ν^{-1/q} ≤ M² ⇔ Λ² ≤ (νε)^{2/(q+1)}, which
  follows from X/Λ² ≥ C₀. Fixable.
- **Arithmetic slip in A's Lemma 0.2.** It says 2e^{-2} < 1/4, but 2e^{-2} = 0.271. The intersection still has
  probability > 0.48 > 0, so the conclusion stands.
- **A's Thm 1.3 bookkeeping, re-derived.**
  - Λ_t² = Y^{(p+1)^{t−1}−1} and U_t = Y^{(p+1)^{t−1}/2}, so U_t²/Λ_t² = Y.
  - ν/Λ_D² ≥ Y because ν ≥ Y^{(p+1)^{D−1}}.
  - The ℓ_{2p} events need ν^{1/p}/Λ_s² ≥ Y for s ≤ D−1. This holds because (p+1)^{D−1}/p > (p+1)^{s−1} − 1.
  - The key device is valid: the moments are made Lipschitz on an ℓ_{2p} ball through McShane–Whitney, which avoids a
    U^p factor at every feedback moment.
  - Exchangeability of the surrogate holds because every map involved (projection, clip, radial projection,
    McShane–Whitney extension) is equivariant under within-class permutations. This gives the coordinate means needed
    for the union bound over coordinates.
- **B's ladder is valid but compounds U^p through moments and the test**, which produces the geometric sum Δ.
  - At p_ψ = 0, B's β = p/((p+1)^D − 1) < (p+1)^{-(D−1)} for every D ≥ 2.
  - At D = 1 and p_ψ = 0, B's "radial" formula gives 1/2 although β = 1 is trivially true. So it is visibly non-sharp.
- **Forward case (both answers).** The forward Cholesky resampling is exact: Gaussian conditioning on W x^a for earlier
  uses of the same matrix, as in Lean `VardimRate/Resampling`. The Gram integrand φ_aφ_b grows like |u|^{2(p+1)}, so
  its i.i.d. average has exponent min(1, 2/(2(p+1))) = 1/(p+1). The exponent is depth-independent because a supremum
  over a compact set of (Λ, μ) removes any need for Λ̂ to be independent of the rows. A's version: net plus
  Powers–Størmer. B's version: polar alignment plus a net over O(k). Both are rank-free.

### T1(b): sharpness and the "iff" results

| Claim | A | B |
|---|---|---|
| Lipschitz iff: one-matrix witness g = A1, ψ = x, product coupling | **C** (Thm 1.5) | **C** (Thm T1.B1) |
| Non-monotone w_m | **C**: monotone ⇔ w_m/log m → ∞; strict separation example (Lemma 1.7) | **C and sharper**: exact criterion lim_t t^{-β} log₊ #{m : w_m ≤ t} = 0, equivalent to (w*_m)^β/log m → ∞ for the increasing rearrangement (Lemma T1.10). The shell-counting proof checks. |
| Forward PL iff (witnesses W1: \|x\|^q; W2: \|g¹\|^{p+1} → g² with test min(\|x\|, 1)) | **C** (Thm 1.6). The constant is made small by shrinking ε or δ. | **C** (T1.B2(1)–(3)). B notices and fixes the same small-constant issue (δ-jump). |
| Transpose witness | **C**: β* ≤ (p+1)^{-⌊D/2⌋} with a *bounded Lipschitz* test (Thm 1.7) | **CG**: β* ≤ 2/((p_ψ+1)(p+1)^{⌊(D−1)/2⌋}) (Witness 4). Fixed ε is proved. The ε-dependence and the bulk-energy step are sketchy. |
| Open gap at D ≥ 3 (both answers state it honestly) | lower (p+1)^{-(D−1)}, upper (p+1)^{-⌊D/2⌋} | lower 1/Δ, upper as above |

- **Second Borel–Cantelli.** Every witness is applied under the product coupling, where the events {|dev_m| ≥ ε} depend
  on distinct coordinates and are therefore independent. Correct in both answers.
- **Mills ratio.** A uses 1 − Φ(t) ≥ t e^{-t²/2}/(√(2π)(t²+1)). B uses P(|Z| ≥ t) ≥ c_G e^{-t²} with
  c_G = 2e^{-2}/√(2π) ≈ 0.108. Numerically the minimum of the ratio over t is 0.786 ≥ c_G, so B's constant holds.
- **Single-big-jump checks.**
  - For q = 3, −log P(|g₁|³ ≥ n)/n^{2/3} → 0.50, confirming exponent 2/(p_ψ+1) and not 1/(p_ψ+1).
  - For ψ = x² at D = 1, the exact χ² tail gives −log P/n → 0.048 while −log P/√n grows. So β = 1 at p_ψ = 1, as A says,
    and not 1/2.
- **A's transpose witness is fully rigorous.**
  - The identity (A A^⊤ h)₁ = ‖v‖² h₁ + ⟨v, w⟩ holds, with v = row 1 independent of (h, rows 2..n).
  - The reflection v ↦ −v preserves ‖v‖² and flips ⟨v, w⟩. So P(g₁ ≥ h₁/2) ≥ 1/4 with no control of the bulk.
  - The variance readout through a fresh B (q̂ ≥ h₁²/n) converts the spike into a mean shift of a bounded test.
  - Simulation, spike h₁ ∈ {5, 20, 2√n}, n ∈ {200, 800}: P(g₁ ≥ h₁/2) ∈ [0.91, 1].
- **B's Witness 4** (MVT with φ' ≥ 1) is also correct at the spike step. Simulated: ≥ 0.985. Its step-4 bulk-energy
  control is an argument-by-decomposition with self-corrections. It is plausible but needs a clean write-up. A's
  reflection trick makes that step unnecessary.
- **Combined bound.** The two witnesses are the same refocusing mechanism (one power of p+1 per A^⊤ → A round trip). The
  best current upper bound is
  β*_⊤ ≤ min( (p+1)^{-⌊D/2⌋},  2/((p_ψ+1)(p+1)^{⌊(D−1)/2⌋}),  β_fwd ).
  B's term wins when p_ψ ≥ 2 and D is odd, or when p_ψ+1 > 2(p+1) and D is even.
- **Remark (mine, not in either answer).** When the spike exceeds √n, a nonlinear φ between A^⊤ and A amplifies again:
  (A φ(A^⊤ h))₁ ~ h^{p+1}/n^{p/2}. This regime might close part of the D ≥ 3 gap. Both answers keep their spikes below √n.

### T1(c)

| | A | B |
|---|---|---|
| Every coupling ⇔ product coupling ⇔ complete convergence | **C** (Thm 1.8) | **C** (Prop T1.C, with moving centres ℓ_m) |

The proof is: first Borel–Cantelli for (3)⇒(1); the product coupling exists for (1)⇒(2); the contrapositive of second
Borel–Cantelli for (2)⇒(3). Under shared innovations, a.s. convergence on the whole lattice does hold on slow schedules
where complete convergence fails. So "some coupling" is strictly weaker than "every coupling". A adds the correct remark
that for one fixed test a quantile coupling already gives a.s. convergence; the content of (G5) is one coupling serving
all profiles and all tests.

### T2

| Mode | A | B |
|---|---|---|
| Exchangeability at every profile | **C** | **C** (Lean has it: `outVec_permute`) |
| L^r, uniform single-row means, conditional L¹, on ratio schedules with w_m → ∞ and uniformly on balanced boxes (moving centre) | **C**: (G1) + (UM) by uniform integrability. Bounded tests need no (UM). | **C**: same route |
| Distinct rows jointly converge to i.i.d. frozen rows, uniformly over injections | **C, more economical**: tightness from the bounded Lipschitz cutoffs ψ_M via (G1) alone, so no (UM) (Lemma 2.3) | **C**: tightness via (UM) and Markov; Stone–Weierstrass with an explicit compact cutoff |
| Conditional a.s. under Σ w^{-s} < ∞ ((G1) at order 2s), under the T1 condition, and with one draw per profile (order 2(\|C\|+1) and a profile count) | **C** | **C** |
| Counterexample: conditional a.s. fails for adversarial two-atom B_m even under shared innovations, with a bounded test | **C**: holds whenever complete convergence fails; uses independent coordinates ξ_{M_m} and second Borel–Cantelli | **C**: typewriter intervals on the single U = Φ(E₁). Needs no independence, since the bounds use only X ≥ −1/4 on I_m and P(D_m) ≤ 3p_m. |
| (UM) source | cites Lean `uniform_moments_feedback` (exists; covers balanced boxes, transposes, PL feedback) | re-proves it (Lemma T1.8(3)): **U** as written (mid-proof "Wait", then defers to P71 Lemma 8). Unnecessary, because Lean already has it. |

- **Role of (UM).** (G1) alone does not give uniform integrability. A's toy example Y_n = e^{2n} 1_{A_n} with
  P(A_n) = e^{-n} is correct. (UM) plus (G1) gives L^r convergence through E|Y|^r ≤ η^r + (E Y^{2r})^{1/2} P(Y ≥ η)^{1/2}.
- **Sharpening (mine).** For bounded tests, "conditional a.s. for every coupling and every B_m" is *equivalent* to
  complete convergence:
  - (⇐) Lemma 2.4 gives P(|E[X|B] − ℓ| ≥ ε) ≤ (4‖ψ‖_∞/ε) P(|X − ℓ| ≥ ε/2).
  - (⇒) Take B_m = F under the product coupling.
  - So the answers' counterexamples matter for one reason: they show failure even on couplings where plain a.s. holds.

### T3

| Claim | A | B |
|---|---|---|
| T3(a): fixed-ε maximal rate K N^{-s}, Borel controlled a.e.-continuous forward gates and test, shared innovations, no margin | **C**: Pasch–Hausdorff Lipschitz envelopes + a net of the Gram shell + Powers–Størmer + Hoeffding + Marcinkiewicz–Zygmund (Lemmas 3.1–3.2, Thm 3.1) | **C**: grid step-function sandwich + compact orbit L·O(k) + Lebesgue number + polar alignment (Lemma T3.2, Thm T3.A1(1)) |
| Bounded class e^{-c(ε)N}; polynomial class e^{-c(ε)N^{β_fwd}} | **C** (remarks) | **C** |
| Controlled class: rate exp(−c(log N)^{2/β}), and it is sharp | lower bound only (**C**) | **CG**: the lower-bound witness ψ = exp((1+u²)^{β/2}) is **C**. The upper bound is true but the proof is broken (see §2). |
| Non-uniformity (Weierstrass cosine series + Dirichlet) | — | **CG**: true; the Dirichlet step is wrong as written; fix below |
| T3(b): margin (M1) plus an off-discontinuity modulus (M2): explicit K(ε, s) and D_N = O_P(N^{-γ}) for γ < ½(θ/2)^{D−1} | **CG/U**: Lemma 3.3 checks; Thm 3.2(2) contains an inline "wait — let's check" | **CG/U**: same exponent; proof with inline repairs |
| A's Prop 3.1: zero-pivot preservation fails for Borel gates | **C** as mathematics; **mislabelled** (see §2) | — |

- **Does slow limit-mass decay near discontinuities affect only constants? Yes.**
  - At fixed ε, the margin mass enters only through the choice of λ(f, ε) (A) or the mesh q(B₀) (B). These set the
    finite number J of bounded comparison functions and their sup M(ε).
  - The N-dependence comes only from (i) Hoeffding on finitely many bounded functions, giving e^{-c(ε)N}, and (ii) the
    envelope term W̃ or H_env, which is (Λ, μ)-independent and needs one maximal tail: Marcinkiewicz–Zygmund
    (`SharedRate.iid_average_tail_even`) gives N^{-s}, and a sub-Weibull bound gives e^{-cN^{α}}.
  - The induction over stages only shrinks the Gram tolerance η_k(ε) > 0.
  - Outer measure P* is handled by subadditivity.
  - Both answers handle the envelope tail correctly. It is controlled once, uniformly over the shell, by ‖Λξ‖ ≤ R_*‖ξ‖
    (A), or ‖Λ − B₀‖ ≤ 1 (B), together with E e^{2rB(R_*‖ξ‖)^β} < ∞ because β < 2.
- **Both proofs are pivot-free.** Neither tracks zero Cholesky pivots, and neither builds a Lipschitz bridge across the
  discontinuity set. Rank-freeness comes from Powers–Størmer (A) or polar alignment (B).
- **B's counterexample shows a margin alone cannot give ε-uniformity.** The test there is continuous everywhere, so the
  obstruction is the modulus of continuity, not the discontinuities. This supports A's remark that (M1) must be paired
  with an off-discontinuity modulus (M2).

### "Going further"

| Claim | Verdict |
|---|---|
| A, GF.1: unified pivot-free engine for locally controlled Borel forward feedback (rate on the whole lattice, one null set) | **U**: honestly labelled a sketch. Plausible; the joint continuity in (μ, u) and the local control near α are the right hypotheses. "What this buys" overstates "immediately". |
| A: Thm 1.2 subsumes `vardim_forward_rate` / `vardim_feedback_forward_rate` without ClipMom | **C** (it proves more) |
| B (1): forward schedule calculus with the iff | **C** (= T1.A2 + T1.B2(3)); the Gaussian-initial-rows extension is plausible and unproved |
| B (2): `Typical` on a filter, giving the Borel rate through the same Engine sandwich and deleting the zero-pivot dependency | **C as a route, and the best formalization plan.** `SharedRate.lean` already builds the rate filter (`exists_shared_filter`, via `exists_bound_filter`) and derives the PL rate from `empiricalAverage_tendsto_of`. The only pivot dependence is `hzero`. "3 lines" is optimistic. |
| B (3): stretched-exponential maximal shared rate for forward PL feedback | **C** (Lemma 1.4 / T1.2 with a union over M ≥ N) |

## 2. Overclaims and defects

**A**
1. **Prop 3.1 framing.** A says "`ae_shared_zero_pivot` is literally false for Borel a.e.-continuous gates". The Lean
   theorem (`Shared.lean:60`) is stated for `P : PLProgram S T L p` and is true. A's example
   (h² = 1{g¹ = 0}: limit pivot 0; on {g⁰ ≤ 0}, which has probability 2^{-n₀}, the empirical pivot is 1) refutes only
   the Borel generalization.
2. **Lemma 1.3, Step 1:** the false inequality ν^{1/q} ≥ ν^{2/(q+1)} for q ≥ 2. Fixable (§1).
3. **Lemma 0.2:** 2e^{-2} < 1/4 is false (0.271). The conclusion survives.
4. **"Sharp for every (p, p_ψ, D)"** is sharp for the class, not for each program. For example, at D ≥ 2 a MatMul of a
   constant vector has a deterministic Gram.
5. **Thm 3.2(2) and the summary table:** an unfinished "wait — let's check" inside a theorem. The table cites the wrong
   theorem numbers (1.6/1.7 for 1.5/1.6).
6. **The Remark after Thm 2.3** presents "conditional a.s. ⇔ complete convergence" as a dichotomy. For unbounded tests
   the sufficient direction needs Σ P^{1/2} < ∞, not Σ P < ∞.

**B**
1. **Lemma T1.2 is false as stated for α ∈ (1, 2), ε > 1.** The claimed exponent min(nε², (nε)^α) exceeds the true large
   deviation rate n ε^α (take all X_i ≈ ε). B notices this mid-proof ("Wait: for α > 1, nε^α ≤ (nε)^α!") and patches
   the remark. Every use has ε ≤ 1, so nothing downstream breaks.
2. **Lemma T3.1(3), log-Weibull upper bound.**
   - The proposed second truncation τ₀ = exp(c₀(log M)^{2/β−1}) works only if (2/β − 1)(2/β) > 1, that is β < 1.236.
   - The intermediate range (τ₀, Mη/4] is not handled.
   - Correct route: take τ₀ = exp(C(log M)^{β/2}) and count the exceedances of each dyadic level 2^l by a binomial bound,
     P ≤ (M p_l)^{x/(L 2^{l+1})}. The worst level gives exp(−c(log M)^{2/β}). Hoeffding below τ₀ gives
     exp(−cMη²/τ₀²) = exp(−M^{1−o(1)}). This is the subexponential one-big-jump principle (Nagaev). **The claim is true.**
3. **Prop T3.A2 (Dirichlet step).** Pigeonhole over t_r = a_E + 2πr gives two points in the same cell. That controls
   the *difference* d = 2π(r₂ − r₁), not t_* = a_E + d. The proof's t_* has no control: for N = 4 and a = 10⁶,
   max_i dist(t_* x_i, 2πℤ) = 2.94 and mean cos(t_* x_i) = −0.50.
   - **Fix:** the orbit closure of t ↦ t x on 𝕋^N is a subtorus and the flow on it is minimal. So the return times to the
     π/6-box form a syndetic set with a finite gap G(x) (Gottschalk–Hedlund). Choose g_k with P(G ≤ g_k) ≥ 15/16 (this
     depends only on N_k), then take m_k ≥ 4 g_k √M_k. The rest of the construction stands.
   - The column-0 sweep event is fine: simulated P ≈ 1 at M ∈ {2·10³, 2·10⁴}.
4. **Lemma T1.8(3)** (self-contained (UM)) is not a proof as written. Use `uniform_moments_feedback`.
5. **T1.A3 / summary item 4** state the radial-retraction refinement as a result. It is only a remark.
6. **Witness 4:** the ε-dependent form and the bulk-energy step are sketches.
7. **Minor:** three lines of agent chatter open the file; T3.B contains "LOOK AT THAT SIMPLIFICATION" and inline
   repairs; `ae_shared_zero_pivot` is located in `Support.lean` (it is in `Shared.lean`; `Support.lean` holds
   `ae_sample_zero_pivot`).

**Citations.** All named inequalities are used in valid forms: Borell–TIS (and Pisier's π²/8 version), Gordon's bound
E‖G‖ ≤ √a + √b (A), the 1/4-net operator-norm bound (B), Hoeffding, Marcinkiewicz–Zygmund at even order
E|avg − μ|^{2r} ≤ (4r)^{2r} E|Y|^{2r} n^{-r} (matching Lean `iid_average_tail_even`), Powers–Størmer
‖P^{1/2} − Q^{1/2}‖_F² ≤ √k ‖P − Q‖_F (A's proof checks), Löwner–Heinz (B), and both Borel–Cantelli lemmas. No misuse
was found beyond the items above.

## 3. Comparison

| Target | Correctness | Completeness | Rigour / formalizability | Honesty about gaps | Novelty | Edge |
|---|---|---|---|---|---|---|
| T1(a) | A ≥ B (both valid) | A: sharp p=0 polynomial and transposed bounds; B: weaker | A cleaner (ℓ_{2q}-ball, median anchor); B's Lemma T1.2 is defective | both state the D ≥ 3 gap | A: ℓ_{2q} McShane–Whitney; B: O(ν^{-1/2}) forward bias | **A** |
| T1(b) | both valid | A: bounded-test transpose witness (stronger); B: polynomial-test witness plus the exact non-monotone criterion | A's witness is fully rigorous; B's needs bulk control | both | B: sublevel-count criterion; A: reflection trick | **A** for witnesses, **B** for the schedule criterion |
| T1(c) | equal | equal | equal | — | — | tie |
| T2 | equal | A: modes 5 and bounded tests without (UM) | A cites Lean (UM); B re-proves it badly | both | B: independence-free counterexample | **A**, slightly |
| T3(a) | both valid | B: rate classes plus sharpness plus non-uniformity | A's envelope proof is tidy; B's grid route matches Lean's `Typical` | B has two broken sub-proofs | B | **B**, slightly |
| T3(b) | both plausible | same exponent | both sketchy | A flags the need for (M2) | — | tie |
| Going further | A: sketch; B: concrete Lean route | — | B (2) is directly actionable | A labels a sketch | B | **B** |

**Overall: A is stronger, roughly 60/40.** It wins the most important target, T1, on sharpness: on its transposed and
polynomial-test exponents, B's numbers are only valid weaker bounds. It also has fewer defective proofs. B is the better
source for the formalization route on T3 and for several refinements.

## 4. What is established (ranked by value to closing G9 in todo R3)

**1. Borel shared-innovation maximal rate (closes "port `vardim_shared_innovations_rate` off the pivot path").**
- **Statement.** Let S be a moment-free forward program with constant initial vectors. Let each σ_kφ_k and ψ be Borel
  with |f(u)| ≤ A exp(B‖u‖^β), β < 2, and continuous at L_kξ for γ_k-a.e. ξ.
- **Conclusion.** Under P72's shared-innovation coupling, for every class c, ε > 0 and s ∈ ℕ there is K with
  P*(∃n : min n ≥ N, |Ave_c(n; ψ) − ℓ_c(ψ)| ≥ ε) ≤ K N^{-s} for all N ≥ 1.
- **Route (B's).**
  - (i) Generalize `prefixAverage_sup_tail` from PL g to measurable g ∈ L^{2(s+2)}(γ_k). The proof uses only `MemLp`
    and measurability. Apply it to cell indicators and `expEnv`.
  - (ii) Restate the Engine sandwich that proves `vardim_shared_innovations_as` from `Typical`, for a filter on (n, E):
    "cell and `expEnv` prefix averages converge along l, and profiles are eventually positive".
  - (iii) Instantiate with `exists_shared_filter s`. The `hzero` / `ae_shared_zero_pivot` dependency disappears.
- **Alternative route:** A's Lemmas 3.1–3.2.
- **Bounded gates and test:** C(ε) e^{-c(ε)N} by the same proof with Hoeffding.

**2. TP3 modes beyond proportional schedules (closes "VarDim modes beyond proportional schedules").** Fix R ≥ 1 and a
PL program with feedback and transposes.
- **Uniformly on the balanced box** (min n → ∞), with centre ℓ_c(n/min n), assuming (G1) =
  `vardim_feedback_balanced_rate` and (UM) = `uniform_moments_feedback`:
  - exact exchangeability at every profile (`outVec_permute`);
  - L^r for all real r ≥ 1;
  - sup_α |Eψ(row_α) − ℓ| → 0;
  - conditional L¹ under every coupling and every family of sub-σ-algebras;
  - for any r rows, joint law → ν_{ρ_n}^{⊗r}, uniformly over injections. This needs no (UM): tightness from bounded
    Lipschitz cutoffs (A, Lemma 2.3).
- **On ratio schedules with w_m → ∞:** the same modes, at ℓ_c(ρ).
- **Conditional a.s. under every coupling and every B_m** holds when Σ w_m^{-s} < ∞ ((G1) at order 2s together with
  P(|E[X|B] − ℓ| ≥ ε) ≤ (2/ε)‖X − ℓ‖₂ P(|X − ℓ| ≥ ε/2)^{1/2}, as in `WidthConditioning`). It also holds for one draw per
  profile in a balanced box.
- **It fails in general:** two-atom B_m on the shared-innovation space give lim sup E[X_m|B_m] ≥ 1/6 a.s. on
  n(m) = ⌊log(m+3)⌋ (B's typewriter proof is the cleanest).
- **For bounded tests**, conditional a.s. for all couplings and all B_m ⇔ complete convergence.

**3. "Every coupling" ⇔ product coupling ⇔ complete convergence** (T1(c)), for any fixed marginals. This is pure
probability and cheap to formalize (`Measure.infinitePi` plus both Borel–Cantelli lemmas).

**4. Sharp forward theorem (answers "a.s. on ratio schedules without summable w^{-s}" for forward programs).**
- **Concentration.** For forward PL programs with feedback, on all positive profiles and with no (G1):
  P(|Ave − ℓ| ≥ ε) ≤ C exp(−c ν^{β_fwd} ε^{γ}) for ν ≥ N₀(ε), where
  - β_fwd = min(1, 2/(p_out+1)) at D = 1, and
  - β_fwd = min(1, 1/(p+1), 2/(p_ψ+1)) at D ≥ 2.
- **Iff.** On every ratio schedule: a.s. for the whole class under every coupling ⇔ Σ_m exp(−c w_m^{β_fwd}) < ∞ for every
  c > 0 ⇔ t^{-β_fwd} log₊ #{m : w_m ≤ t} → 0.
- **Route.**
  - Exact Cholesky resampling (Lean `Resampling`).
  - The sub-Weibull i.i.d. bound for ε ≤ 1 (B, Lemma T1.2, Case 2: truncated MGF). Elementary; no Borell–TIS needed.
  - A uniform LLN over a compact set of (Λ, μ) (A, Lemma 1.4) with Powers–Størmer or polar alignment.
  - Witnesses W1/W2 under the product coupling, with Mills and second Borel–Cantelli.
- **Lipschitz addition (B):** bias O(ν^{-1/2}) for moment-free forward programs.

**5. Lipschitz programs with transposes and feedback (p = 0).**
- **Concentration.** With p_out ≤ 1: P ≤ C exp(−c ν ε²) on balanced boxes for ν ≥ N₀(ε). With p_out ≥ 2:
  β = γ = 2/(p_out+1).
- **Iff (p_out ≤ 1):** Σ exp(−c w_m) < ∞ for every c > 0. The witness is g = A1 with ψ = x.
- **Route.** Gaussian concentration (Pisier's rotation proof is the cheapest to formalize) applied to Ave ∘ Π_K (the
  convex projection is already in Lean: `BalancedProjection.spectralProjection_retraction`), then the median anchor at
  ℓ(ρ_n) through (G1). For p_out ≥ 2, add A's ℓ_{2q}-ball lemma with the Step-1 fix.

**6. General PL with transposes.**
- **Proved bound:** β ≥ min(1, 2/(p_out+1)) (p+1)^{-(D−1)} on balanced boxes (A, Thm 1.3, after the Lemma 1.3 fix).
  This gives a.s. under every coupling on schedules with Σ exp(−c w_m^β) < ∞.
- **Witnesses:** β* ≤ min((p+1)^{-⌊D/2⌋}, 2/((p_ψ+1)(p+1)^{⌊(D−1)/2⌋})).
- **Status:** sharp at D = 1, and at D = 2 for p_out ≤ 1. Open for D ≥ 3. Worth stating in Lean as the two separate
  bounds.

**7. Refinements for T3, not needed to close G9.**
- Rate classes: bounded e^{-cN}, polynomial e^{-cN^{β_fwd}}, controlled exp(−c(log N)^{2/β}). This one is sharp, with the
  corrected dyadic proof from §2.
- Non-uniformity in ε: B's counterexample with the syndetic-recurrence fix. No rate for D_N without a modulus condition.
- Margin plus modulus: explicit K(ε, s) and D_N = O_P(N^{-γ}) for γ < ½(min(κ, α)/2)^{D−1}. Both sketches agree; this
  needs a clean write-up before formalization.

## Appendix: numerical checks (`checks.py`, numpy/scipy, seed 0)

```
1. min_t P(|Z|>=t)/e^{-t^2} = 0.786  >= c_G = 0.108
2. psi=x^2, D=1: -logP/n = 0.070, 0.055, 0.050, 0.048 (n=100..6400); -logP/sqrt(n) grows  => beta=1
3. psi=|x|^3: -logP_jump / n^{2/3} -> 0.50 (n=1e3..1e6)                                 => 2/(p_psi+1)
4. one A A^T round trip, P(g_1 >= h_1/2): identity mid 0.91-1.00; phi=u(1+|u|) mid 0.985-1.00
5. B's column-0 sweep: P(range sigma >= 1/(4 sqrt M)) = 1.00, P(step <= 4 log M / M) = 1.00
6. B's Dirichlet t* = a + 2pi(r2-r1): max dist(t* x_i, 2piZ) = 2.94, mean cos = -0.50 (difference d alone: 0.45 <= pi/6)
```
