# E3 — the dichotomy beyond width at fixed (k, B): countable unions, batch, positions / uses, depth

Nothing run. Sources read: `generic_dichotomy/{FRAMEWORK,RESULT,W1,W2 §1–5,W8 not needed}`, `audits/dichotomy_referee.md`, `docs/papers/{infinite_depth_dynamics,tp6,depthwise}.md`
(source-anchored transcriptions of the arXiv TeX; the TeX itself not re-read), premise texts on `origin/master:tensor_engine/assumptions.py`.
Notation: Theorem B / Lemma A / Lemma Z / M1 as in RESULT. "Component" = connected component of the good set. Outside facts from memory are marked (mem).

## 0. Verdicts

| # | Claim | Verdict |
|---|---|---|
| 1 | Countable union: full-measure G_δ of c with N_i(c) ≠ 0 for every i with N_i ≢ 0 on c's component | PROVED (§1); G is dense, comeagre, in general not open, gives no uniform lower bound, fails for uncountable index sets |
| 2a | Batch-mean program = weighted program; exact at every finite n | PROVED (§2.1) |
| 2b | Finite-support data law, iid sampling, population weights p: limit B → ∞ exists a.s., is analytic, dichotomy holds for it, tail-uniform bounds for a.e. c | PROVED (§2.2), given class (W) (checked for M1 by reading W2 §5.2(e)) and non-degeneracy at p |
| 2c | Annealed batch sum of a PSD kernel: B^{-1}k_d ≤ E A_B ≤ B^{-1}k_d + k̄, exactly | PROVED (§2.3) |
| 2d | Same uniform statement a.s. in the sample when the population gradient is centred | REFUTED (§2.4): exact cancellation recurs a.s. (symmetric data) |
| 2e | Continuous data law: carrier form of the data integrals, analyticity of the B → ∞ program | OPEN (§2.5): infinite-dimensional carriers, pivots → 0 |
| 3a | Positions with finitely many distinct local contexts (window, no absolute positions) | PROVED (§3.1) = 2b with the SLLN on w-dependent windows |
| 3b | Full causal attention, P → ∞; U → ∞ uses of a tied weight | OPEN (§3.2); tied weight at α = ½: sup_L N_L = ∞, REFUTED as a uniform statement (§3.3, mem) |
| 4a | Depth-limit scalar exists and is analytic for closed finite-dimensional kernel recursions (init, α = ½, any batch size) | PROVED (§4.2) |
| 4b | Same for trained NFD / DMFT (α = ½), nonlinear | OPEN (§4.3); literature proves it only under assumed existence and non-degeneracy |
| 4c | Dichotomy passes to depth limits for free / Lemma A gives an L-uniform radius | REFUTED (§4.4): ∫\|ρ_c\| = (cos φ)^{-L/2}; step-function counterexample |
| 5 | Premise map and rewordings | §5; nothing is "discharged" at the user's constants |

## 1. Countable unions

**Lemma 1.** Let U ⊂ ℝ^p be open, I a countable set. For i ∈ I let Ω_i ⊂ U be open with U∖Ω_i Lebesgue-null, f_i : Ω_i → ℝ real-analytic, and
(D_i) for every component C of Ω_i: f_i|_C ≡ 0, or Z(f_i|_C) is null. Put Z_i := ⋃{Z(f_i|_C) : C a component of Ω_i, f_i|_C ≢ 0},
Ω_i* := Ω_i∖Z_i, G := ⋂_{i∈I} Ω_i*. Then (a) each Ω_i* is open with null complement in U; (b) G is a dense G_δ, U∖G is null; (c) for every c ∈ G and i ∈ I,
f_i(c) ≠ 0 or f_i ≡ 0 on the component of Ω_i containing c. Nestedness of the Ω_i is not used; for Theorem B's nested sets Ω_k ⊃ Ω_{k+1} the statement is the special case.

*Proof.* Components of an open subset of ℝ^p are open and countably many (each contains a rational point). Z(f_i|_C) is relatively closed in C by continuity, and empty
on components where f_i ≡ 0. The components partition Ω_i into open sets; a set whose trace on each is relatively closed has open complement
Ω_i∖Z_i = ⋃_C (C∖Z(f_i|_C)) in Ω_i, so Z_i is closed in Ω_i and Ω_i* is open. Z_i is a countable union of null sets (D_i), so
U∖Ω_i* = (U∖Ω_i) ∪ Z_i is null. U∖G = ⋃_i (U∖Ω_i*) is a countable union of null sets. G is an intersection of countably many open sets. A null set has no interior, so
G meets every nonempty open set: dense. (c): c ∈ Ω_i*, so c ∉ Z_i; if f_i ≢ 0 on c's component C then c ∉ Z(f_i|_C). ∎

Lean form: `∀ (I : Type) [Countable I] (Ω : I → Set (Fin p → ℝ)) (f : I → (Fin p → ℝ) → ℝ), (∀ i, IsOpen (Ω i) ∧ volume (Ω i)ᶜ = 0 ∧ AnalyticOnNhd ℝ (f i) (Ω i) ∧ ∀ C, IsConnected C → C ∈ components (Ω i) → (∀ x ∈ C, f i x = 0) ∨ volume {x ∈ C | f i x = 0} = 0) → ∃ G, IsGδ G ∧ volume Gᶜ = 0 ∧ ∀ c ∈ G, ∀ i, c ∈ Ω i ∧ (f i c ≠ 0 ∨ ∀ x ∈ connectedComponentIn (Ω i) c, f i x = 0)`.
Hypotheses: countability of I necessary (below, (c)); "open with null complement" is the output of Theorem B; connectedness of U not needed.

**What it does not give (all checked by hand).**
(a) *Not open, no interior in general.* U = ℝ, I = ℕ, Ω_i = ℝ, f_i(c) = c − q_i, (q_i) an enumeration of ℚ. (D_i) holds, G = ℝ∖ℚ has empty interior.
So the countable-union good set is not a neighbourhood of the user's constants; "N_i(c₀) ≠ 0 for all i" cannot be certified by a ball.
(b) *No uniform lower bound.* f_i(c) = c/i on ℝ: G = ℝ∖{0}, inf_i |f_i(c)| = 0 for every c. Likewise f_i(c) = e^{-i c²}: positive everywhere, inf_i = 0 for c ≠ 0.
Positivity of every term of a sequence, even with a positive limit, is only a statement about inf over the indices after adding "limit > 0" (§2.2 (3)).
(c) *Uncountable index.* f_t(c) = c − t, t ∈ ℝ: every c has an index with f_t(c) = 0. A continuous axis (a real-valued ratio, a real-valued exponent) is not covered; only integer axes (k, B, P, L, uses) are.
(d) *The hypothesis "f_i ≢ 0 on c's component" is per index* and not implied by f_i → f_∞ ≢ 0: a limit gives it only for large i (§2.2).
(e) Dense G_δ = comeagre; measure and category agree here (both full), but nothing finer (Hausdorff dimension of U∖G, rate of the walls) is claimed.

## 2. Batch axis

### 2.1 Setting and the exact reduction

Order of limits: n → ∞ first (width limit of the training program at fixed batch B, fixed steps k, same batch at every step; P450 T1a Thm C under Tier 1 and NA), then B → ∞.
Fresh batches per step are P452's topic and excluded; for them B → ∞ would give the population-gradient (GD) program, a different statement.

Data: m distinct inputs ξ_1..ξ_m with labels y_a (c-free), population weights p ∈ Δ° := {p ∈ (0,1)^m : Σp_a = 1}. Sample a_1, a_2, … iid ~ p. The B-batch is (ξ_{a_1},…,ξ_{a_B}),
loss L_B(θ) = B^{-1}Σ_b ℓ(f(ξ_{a_b};θ), y_{a_b}). Composition r_B(a) := #{b ≤ B : a_b = a}/B ∈ Δ_m ∩ B^{-1}ℤ^m. For q ∈ ℝ^m_{>0} let L_q(θ) := Σ_a q_a ℓ(f(ξ_a;θ), y_a).

**Fact 0 (PROVED).** L_B = L_{r_B} as functions of θ. Hence for every n, every step and every optimizer, the trajectory of the B-batch equals that of the weighted program with weights r_B on the m distinct inputs;
duplicates have identical forward and backward vectors exactly (same input, same weights). Therefore the width-limit scalar of the B-batch is N_B(c) = N(c, r_B), where N(c, q) is the limit scalar of the weighted program.
*Proof.* L_B = B^{-1}Σ_a #{b : a_b = a} ℓ_a = Σ_a r_B(a) ℓ_a. The training map θ ↦ θ⁺ is a function of the loss function and the optimizer state only. ∎
(No TP argument is used; this avoids the rank-deficient pivots ≡ 0 of duplicate inputs, W2 §3.5(iii).)

**Class hypothesis (W).** Theorem B's conclusions hold for the weighted program with constants (c, q′), q′ = (q_1..q_{m−1}), q_m = 1 − Σq′, on the open connected set U × Δ̊ (Δ̊ ⊂ ℝ^{m−1} the open simplex):
open Ω^♯ ⊂ U×Δ̊, every limit scalar real-analytic on Ω^♯, per component ≡ 0 or null zero set. For M1 this holds by W2 §5.2 as read: the weight q_a enters only as a factor of the
carrier scale D_{lu} = η_U q_u χ_u^{(l)} s_l π^b and of the SGD coefficients κ, i.e. as an analytic nonvanishing factor (q_a > 0); the coefficient of X_{lu} in A_{k′}(x) stays c-free; forward / backward pivots are Gram determinants
of the same vectors; χ_u^{(l)} q_u has the zero set of χ_u^{(l)}. I re-read W2 §5.2(a)–(g) for this; I did not redo the W9-level referee check, and M2–M5 are not checked.
**(S)** The slice Ω_p := {c : (c, p′) ∈ Ω^♯} has null complement in U (the removal functions are ≢ 0 on the slice components). *Necessary for this proof*: a removal function that vanishes identically on {p} × U
but not jointly (a factor such as q_1 − q_2) is exactly the symmetric-data degeneracy of §2.4.

### 2.2 Theorem 2 (finite-support data law)

**Theorem 2.** Assume (W), (S), N ≥ 0 (take a mean square or |N|), and N(·, p′) ≢ 0 on a component C of Ω_p. Then
(1) *Existence of the limit.* For every c ∈ Ω_p, almost surely there is B_0(ω, c) with (c, r_B′) ∈ Ω^♯ for all B ≥ B_0, and N_B(c) → N(c, p′) as B → ∞. Mode: almost sure in the sample (SLLN), for each fixed c.
(2) *Dichotomy for the limit.* c ↦ N(c, p′) is real-analytic on Ω_p; on C its zero set is closed and null. The data measure adds no integrals: its integrals are the finite sums Σ_a p_a(…), p_a analytic coefficients.
(3) *Uniform bounds.* For every c ∈ C∖Z(N(·,p′)), almost surely there is B_0(ω,c) with 0 < inf_{B≥B_0} N_B(c) ≤ sup_{B≥B_0} N_B(c) < ∞. The exceptional c-set does not depend on ω.
(4) *All B ≥ 1.* If moreover (A) for every grid point r (all B, r ∈ Δ°) the slice program c ↦ N(c, r) satisfies Theorem B's conclusions with null-complement Ω_r and N(·, r) ≢ 0 on every component of Ω_r,
then there is a null set 𝒩 ⊂ U, independent of ω, such that for c ∉ 𝒩, almost surely inf_{B ≥ 1} N_B(c) > 0 (over the B with r_B ∈ Δ°) and sup_B N_B(c) < ∞.
(5) *Ratio form.* If N¹, N² ≥ 0 both satisfy the hypotheses, the ratio N¹_B/N²_B has a positive finite limit and, under (4), 0 < inf_B ≤ sup_B < ∞ for c ∉ 𝒩.

*Proof.* (1) The indicator sequences 1[a_b = a] are iid bounded, so r_B(a) → p_a a.s. for each a (SLLN), hence r_B′ → p′ a.s. Ω^♯ is open and contains (c, p′) for c ∈ Ω_p, so (c, r_B′) ∈ Ω^♯ for B ≥ B_0. N is analytic, hence jointly continuous, on Ω^♯,
and N_B(c) = N(c, r_B′) by Fact 0, so N_B(c) → N(c, p′). (2) c ↦ N(c, p′) is the restriction of a real-analytic function to an affine slice contained in Ω^♯, with Ω_p open; Lemma Z on the components of Ω_p. (3) N(c, p′) > 0, so N_B(c) > N(c,p′)/2 for B ≥ B_0′; a convergent sequence is bounded.
(4) The index set (the grid, a countable set of rational points) is countable, and N_B(c) = N(c, r_B′) is one of the countably many functions N(·, r). Apply Lemma 1 with I = grid: for c in the full-measure set G, N(c, r) ≠ 0 for all r by (A) and (c) of Lemma 1. With 𝒩 := U∖G ∪ Z(N(·,p′)|_C) ∪ (U∖Ω_p), for c ∉ 𝒩 every N_B(c) > 0; combine with (3): the finitely many B < B_0 contribute a positive minimum. The set G depends only on the grid. (5) quotient of convergent positive sequences. ∎

Hypotheses. (S) and N(·,p′) ≢ 0 (population non-degeneracy): *necessary* (§2.4). Class (W): for convenience of the proof, not shown necessary. Finite support: *necessary for this proof* (§2.5). Fixed batch across steps: *convenience* here (it makes Fact 0 exact).
(A) is a countable family of certificates and can fail at special compositions (hyperplanes such as r_1 = r_2); then replace "all B" by the B with r_B outside the exceptional set; (3) is unaffected.

**Quantitative corollary (PROVED, Hoeffding).** Since P(|r_B(a) − p_a| > ε) ≤ 2e^{−2Bε²}, if |N(c, q′) − N(c, p′)| ≤ Λ|q′ − p′|_∞ on a ball of radius ε_0 around p′ (Λ from an enclosure of ∂_q N on that ball), then with probability ≥ 1 − 2(m−1)e^{−2Bε²},
|N_B(c) − N(c,p′)| ≤ Λε for ε ≤ ε_0. This is the form an enclosure at the user's constants can certify; Theorem 2 itself gives no B_0.

### 2.3 Annealed batch sums (PROVED)

**Proposition 3.** Let K be a PSD measurable kernel on a space 𝒳, μ a probability law with k_d := ∫K(ξ,ξ)dμ < ∞, ξ_b iid ~ μ, A_B := B^{-2}Σ_{b,b′≤B} K(ξ_b, ξ_b′), k̄ := ∬K dμdμ. Then k̄ ≥ 0 and
E A_B = B^{-1}k_d + (1 − B^{-1})k̄, so B^{-1}k_d ≤ E A_B ≤ B^{-1}k_d + k̄ for all B.
*Proof.* Off-diagonal terms have expectation k̄ (independence; integrability by Cauchy–Schwarz for PSD K, |K(ξ,ξ′)| ≤ (K(ξ,ξ)K(ξ′,ξ′))^{1/2}); the diagonal gives k_d. A_B ≥ 0 (PSD), so E A_B ≥ 0 for all B; letting B → ∞ gives k̄ ≥ 0, and then both bounds. ∎
Reading: the CLT part of a batch-mean at init (K(ξ,ξ′) = σ²E[Z^{g(ξ)}Z^{g(ξ′)}], pairwise at init) is, on average over the sample, neither below the incoherent scale B^{-1}k_d nor above incoherent plus coherent k̄:
the two-sided "within a constant" form, uniform in B, holds *in expectation over the sample* with constants k_d and k_d + B k̄ (coherent when k̄ > 0, incoherent when k̄ = 0). Trained steps are not pairwise (the regression coefficients Ż see the whole batch), which is why §2.2 uses the weighted-program route.

### 2.4 Refutation: the centred case, almost surely in the sample

Toy (the engine realisation was not checked): per-example backward vectors g_b = ε_b g, ε_b iid ±1 (a symmetric dataset {x, −x} and an odd network), g a fixed Tier-1 vector. Then the CLT part of the batch-mean of W_0ᵀg_b has
A_B = σ²(Σ_{b≤B} ε_b)² E[g²]/B², with population mean zero (k̄ = 0).
(i) S_B := Σε_b is a simple random walk, which returns to 0 infinitely often almost surely (Pólya; mem), so A_B = 0 for infinitely many B almost surely: inf_B A_B = 0 and the ratio D_B/A_B of any full sum to its CLT part is 0/0 there.
(ii) By the law of the iterated logarithm (mem), limsup B·A_B/(σ²E g²·log log B) = 2 almost surely, so sup_B B·A_B = ∞ almost surely: the incoherent scale is not an a.s. upper bound either.
So the a.s.-in-the-sample uniform statement is *false* when the population gradient vanishes; Theorem 2's non-degeneracy N(·,p′) ≢ 0 (coherent regime) cannot be dropped, and (S) fails (the removal function r_1 − r_2 ≡ 0 on the slice p = (½,½)).
In that regime the correct statements are in expectation (Proposition 3), or in law after the √B normalisation (degenerate U-statistic limit); neither is an almost-sure uniform bound. (Whether the *ratio* of the full sum to its CLT part stays bounded away from 0 and ∞ a.s. in this regime is OPEN: both numerator and denominator vanish at the same B in the toy, but this was not shown in general.)

### 2.5 Continuous data law (OPEN) and what the engine's batch axis needs

(a) *Are the data integrals of carrier form?* For one example at a time yes: a per-example quantity F(c, ξ) = E_N[H(c, ξ, N)] is holomorphic in c on a ξ-independent polydisc with |F| ≤ C(1+|ξ|)^{q₁} (Cor A′, outer closure), so ∫F(c,ξ)dμ(ξ) is analytic when E|ξ|^{q₁} < ∞ (dominated convergence, Lemma P of W1). But the Gaussian families are shared across examples: a B-example program has a B-dimensional carrier chain whose
Cholesky pivots of Z^{g(ξ_b)} given the earlier ones tend to 0 as B grows for smooth kernels (the B×B Gram has eigenvalues ≈ B × the spectrum of the integral operator). Lemma A's radius R₁√(τ/Λ), Λ = max_j ‖D_j(c₀)^{-1}‖², goes to 0, and the limit chain is an infinite-dimensional Gaussian process whose c-dependent scalings are generally mutually singular (Feldman–Hájek; mem).
No uniform-in-B complex extension is available, so analyticity of the B → ∞ scalar is *OPEN* for a continuous law. A finite-m law has a finite-dimensional chain (m distinct vectors) and is covered by Theorem 2.
(b) Two-point integrals ∬ over (ξ, ξ′): pivots → 0 at ξ′ → ξ; the integrand is a Gaussian expectation with correlation → 1 (arcsin-type singularity); whether the diagonal being c-free keeps the double integral analytic is not settled.
(c) *What the engine's batch axis needs.* Constants uniform in B at each finite n over the range B ≤ B_max the transfer uses, with B as a scaling axis (SDE factors). Theorem 2 delivers: n → ∞ then B → ∞, finite support, fixed batch,
generic constants, tail bounds without a B_0. Joint scaling (B growing with n, e.g. B ≍ n^β), the regime B ≪ dataset size with a continuous law, and fresh batches are beyond TP (P450 T1a is at fixed B) and beyond this file. For B ≫ m (few distinct examples, many repetitions) Theorem 2 is the right regime.

## 3. Positions and uses

**3.1 (PROVED) finite local contexts.** Token sequences t_1..t_P iid over a vocabulary of size V, each position's output depends only on its window (t_{j−w+1..j}) (local attention or convolution of width w, no absolute positions, boundary windows padded by a fixed token). The position-p vectors are identical for equal windows (same argument as Fact 0), and the loss is the mean over positions and sequences, so the program is the weighted program on the ≤ V^w distinct windows with weights r = empirical window frequencies. Windows at positions ≡ j (mod w) of one sequence are disjoint token blocks, hence iid, and different sequences are independent, so the SLLN applies to each residue class and r_{B,P} → p (the window law) almost surely as B·P → ∞.
Theorem 2 applies with (W) for the weighted class; (3) holds for B·P ≥ B_0.
**3.2 (OPEN) what does not carry over.** Full causal attention: (i) positions are not exchangeable and no two positions share a vector (prefixes differ), so no finite-support reduction and the carrier chain has dimension growing with P (the pivots of Z at position p given the earlier positions → 0, as in §2.5(a)); (ii) a P → ∞ limit of position means needs the position-p quantities to converge as p grows (an infinite-context limit; uniform attention, i.e. the engine's SPREAD premise, would give it by the LLN, but then it is that premise, not a consequence);
(iii) Theorem T's Adam levels assume B·P ≤ V − 1 (H-V₁), so the index set {(B,P)} in Lemma 1 is finite there: the countable-union lemma gives nothing along P for Adam at fixed V. Under SGD (T-S) the hypotheses do not bound P, and Lemma 1 over P ∈ ℕ applies index by index (each P needs its own ≢ 0 certificate).
(iv) A shared weight with a *fixed* number U of uses is inside Theorem B (T, M5a: the uses are inputs of one Gaussian family); U → ∞ is a depth-type limit, §3.3 / §4.
**3.3 (REFUTED as a uniform statement, mem) depth-tied weight at α = ½.** x^L = (I + L^{-α}W)^L x_0 with one W (iid N(0,σ²/n), x_0 independent, ‖x_0‖² = n). As n → ∞ (mem: for the circular element τ(c*^j c^k) = δ_{jk}, Wick, only nested pairings survive)
N_L(σ) := lim_n ‖x^L‖²/n = Σ_{j=0}^L C(L,j)² (σ² L^{-2α})^j.
Each N_L is a polynomial in σ², positive: the dichotomy holds for every L. α = ½: terms ≈ (σ²)^j L^j/(j!)² peak at j ≈ σ√L, N_L ≈ e^{2σ√L} → ∞ for every σ > 0: sup_L N_L = ∞, no depth limit. α = 1: N_L → Σ_j σ^{2j}/(j!)² = I_0(2σ) finite. This matches TP VI's remark (tp6.md §5: for correlated weights "explosive for α=½ and stable for α=1"; the paper says the intuition "does not align with practical observations" for *untied* trained nets, which is why untied α = ½ has a limit). So for depth-tied uses the engine's "not adding coherently past a constant" is false at α = ½ and holds at α = 1 (in this linear model).

## 4. Sums over depth

### 4.1 What the papers prove about L → ∞ (docs/papers, exact)

- `infinite_depth_dynamics.md` (arXiv 2512.21075; stream SGD, one n×n matrix per block, α = ½, fixed K, n → ∞ then L → ∞): Assumption `assmp:eigenvalue`: "the NFD admits a solution on [0,1] and its covariance matrices are uniformly nondegenerate"; remark: "we leave a complete existence theory to future work" [train:335-337]. The finite-horizon width limit (their Prop. `prop:finite-horizon-width-correction`) "is derived for one update only" and for general K the same mechanism is asserted [proofs:2395-2399]. Conclusion (Cor. `cor:nfd-depth-rate`): W₂² ≤ C L^{-1}, under those assumptions. Proved unconditionally: initialisation only (Theorem init SDE, W₂² ≤ C(n^{-1}+L^{-1})); commutation of the limits is "proved only at initialization" (our 9a.6).
- `tp6.md` (TP VI): Claim E.1 (nonlinear Depth-μP limit): "No proof". Prop. 4.4: existence of the fixed point "not proved". Theorem C.3: Cauchy sequence for L = 2^k, *linear* SGD (appendix D takes η = a = 1).
- `depthwise.md`: "derived at the level of rigor of physics, rather than formal proof" [L:784].
So no published theorem gives existence of the nonlinear trained depth limit; the engine's L → ∞ statements rest on stated premises.

### 4.2 PROVED: closed finite-dimensional kernel recursions

**Lemma E (holomorphic Euler).** Let K ⊂ ℝ^p be compact, F(τ, c, y) ∈ ℂ^q continuous in τ ∈ [0,1], holomorphic in (c,y) on an open 𝒟 ⊂ ℂ^{p+q}, y⁰ holomorphic near K. Assume for real c ∈ K the ODE y′ = F(τ,c,y), y(0) = y⁰(c) has a solution on [0,1] whose graph {(c, y(τ;c))} lies in a compact subset of 𝒟, and that on a compact neighbourhood 𝒦 ⊂ 𝒟 of that set |F| ≤ M, |∂_yF| ≤ M, |F(τ,·)−F(τ′,·)| ≤ M|τ−τ′|.
Then there are ρ₁ > 0, L_0 such that for L ≥ L_0 the Euler iterates y_{l+1} = y_l + L^{-1}F(l/L, c, y_l), y_0 = y⁰(c), are holomorphic on K_{ρ₁} := {c ∈ ℂ^p : dist(c,K) < ρ₁}, converge to the holomorphic solution y(1;c) uniformly on K_{ρ₁}, with error ≤ C/L; hence lim_L y_L(c) is real-analytic on K.
*Proof.* (i) Holomorphic ODE solution: Picard iterates y^{(j+1)}(τ;c) = y⁰(c) + ∫_0^τ F(s,c,y^{(j)}) ds are holomorphic in c (parameter integrals of continuous-in-τ, holomorphic-in-c integrands: Lemma P of W1) and converge uniformly on 𝒦-tubes; by continuous dependence of solutions on the parameter (Gronwall, same constants M) the complex solution exists on [0,1] for c ∈ K_{ρ₁} and stays in 𝒦 (standard theorem, mem: Dieudonné, *Foundations of Modern Analysis*, 10.7.5). (ii) Error: with e_l := |y_l − y(l/L)|, y((l+1)/L) = y(l/L) + L^{-1}F(l/L, y(l/L)) + r_l and |r_l| ≤ (M + M²)/L² (|y′| ≤ M, Lipschitz in τ and y). As long as both stay in 𝒦, e_{l+1} ≤ (1 + M/L)e_l + (M+M²)/L², so e_l ≤ (1+M)(e^M − 1)/L =: C/L (discrete Gronwall, e_0 = 0); for L ≥ L_0 this is < the tube radius, which keeps the iterates in 𝒦 (induction on l). The constants are uniform in c ∈ K_{ρ₁} (compactness). (iii) Iterates are holomorphic in c (compositions); a uniform limit of holomorphic functions is holomorphic (Weierstrass). ∎

**Proposition D (init, α = ½, any batch).** Pre-activation residual stream h_l = h_{l−1} + a L^{-1/2} W_l φ(h_{l−1}), W_l iid N(0, σ_W²/n), h_0 Gaussian input, a φ Borel of polynomial growth, the B inputs fixed. At n → ∞ every W_l is used once as W and not yet as Wᵀ, so (P450) Ż = 0 and the forward kernel Φ_l(b,b′) = lim E[h_l(b)h_l(b′)] obeys the *closed* recursion
Φ_l = Φ_{l−1} + L^{-1}a²σ_W² M(Φ_{l−1}), M(Φ)(b,b′) = E[φ(g_b)φ(g_{b′})], g ~ N(0,Φ),
(h_{l−1} is Gaussian by induction) and the backward kernel, with independent-copy backward weights (Ż^{Wᵀg} = σ²E[∂Z^g/∂Ẑ^{Wa}]·Z^a with E[φ″(h) b] = 0, b centred independent), obeys Θ_{l−1} = Θ_l + L^{-1}a²σ_W² E[φ′(g_b)φ′(g_{b′})]⊙Θ_l (entrywise product), both Euler schemes of ODEs with analytic right-hand sides.
M is real-analytic on Φ ≻ 0 and holomorphic on complex symmetric Φ = R + iI, R ≻ 0, −tR ⪯ I ⪯ tR (T3 Lemma 1.4 / T1c Lemma G, quoted in FRAMEWORK §2; for polynomial-growth Borel φ). Lemma E applies on K ⊂ {Φ(0) ≻ 0 and the ODE solution stays ≻ 0}. *Conclusion:* every scalar that is a real-analytic function of the limit kernels (Φ_L, Θ_L), e.g. the batch-summed gradient second moments at init Σ_{b,b′} Θ_l(b,b′)Φ_{l−1}(b,b′) and their depth sums, converges as L → ∞ for every c in K, the limit is real-analytic on a neighbourhood of K, and the dichotomy (≡ 0 or closed null zero set) holds for it on every component of the set where the ODE solution stays ≻ 0. (Whether finite-L scalars equal the TP limit at finite n is P450 T1a; Prop. D is about the limit recursion.)
Hypotheses: Φ stays ≻ 0 along the ODE (necessary: Lemma G fails at the boundary, arcsin kernel); Re-holomorphy of M on a sector (convenience). Rate C/L: this is the O(L^{-1}) of the paper at init.

**Uniform in L, as in §2.2.** With N_L(c) ≥ 0 the finite-L scalars (each real-analytic, so by Lemma 1 over I = {L} positive for c in a full-measure G when each N_L ≢ 0 on c's component) and N_∞ the limit of Prop. D with N_∞ ≢ 0 on a component: for a.e. c on it, 0 < inf_{L≥L_0(c)} N_L(c) ≤ sup_L N_L(c) < ∞, and 0 < inf_L N_L(c) if every N_L ≢ 0 on the component. (Same proof as Theorem 2 (3), (4).)
α ∈ (½,1] at init: the forward stream converges to h_0 (variance increments L^{-2α}); the training part is a smooth ODE (TP VI §5.3, "smooth, no Brownian term") but its finite-L recursion is *not* closed at trained steps (non-Gaussian h^{(1)}), so Prop. D does not cover it.
Linear nets (φ = id, SGD): the finite-L recursion of TP VI App. D (Γ, C) is closed and polynomial in the constants, so each N_L is a polynomial in (η, a, …); the limit is analytic iff Theorem C.3's Cauchy estimates (proved for η = a = 1 only) hold on a complex neighbourhood: OPEN (unchecked).

### 4.3 OPEN: trained nonlinear limit (NFD, DMFT)

At steps k ≥ 1 and α = ½, the NFD (quoted above) is a McKean–Vlasov forward–backward system: the kernels Σ^{(i,k)}_t = E[φ(H^i_t)φ(H^k_t)] are expectations of non-Gaussian processes (H^{(1)} contains the drift Σ^{(0,1)}G^{(0)} with G^{(0)} a stochastic integral against φ′(H^{(0)})), the state is the whole law (infinite dimensional), and no closed Euler system exists.
Open route: (i) existence (assumed in the paper); (ii) analytic dependence of McKean–Vlasov laws on parameters entering the diffusion coefficient; for a fixed marginal the complex-time Gaussian composition (‖e^{zΔ}‖_{L^p} ≤ (cos arg z)^{-d/2} for Re z > 0, mem) has no accumulation in the number of steps, which suggests the marginals are analytic even though the path laws are not (§4.4), but the nonlinearity between steps destroys the semigroup property and I have no proof.

### 4.4 REFUTED: automatic transfer of the dichotomy to the depth limit

(a) *Lemma A has no L-uniform radius.* A depth chain has J = L fresh blocks with scales D_l(c) = L^{-α}d_l(c). Even when all L blocks have the *same* relative complex scale perturbation s = e^{iφ/2}, ∫|ρ_c| dx = Π_l |s|^{-1}Re(s^{-2})^{-1/2} = (cos φ)^{-L/2} (direct Gaussian integral, scalar blocks, s² = ρe^{iφ}), unbounded in L for every φ ≠ 0: absolute integrability of the complexified path density forces φ ≲ L^{-1/2}. Lemma D's constant C_0 = Π_j(8/7)^{K_j}3^{K_j/2} is also exponential in J. So the radius of Theorem A shrinks like L^{-1/2} for functionals of the whole path.
(b) *The limit of analytic functions need not be analytic or a.e. nonzero.* N_L(s) := P(s² Σ_{j≤L} N_j² / L ≤ 1) = F_{χ²_L}(L/s²) is real-analytic and > 0 for every s > 0, every L; as L → ∞, N_L(s) → 1[s < 1] (LLN, N_L(1) → ½): the limit is non-analytic at s = 1 and ≡ 0 on (1,∞) although every N_L > 0. The mechanism (a depth-averaged scalar becoming deterministic and then read by a non-smooth map, a kink coincidence as in W6 §3) is inside the engine's primitives (relu of a deterministic limit scalar). The limit's good set must therefore remove its own walls; nothing about it is inherited from the N_L. Hence "inf_L N_L > 0" cannot follow from item 1.

## 5. Premise map (texts verbatim from `origin/master:tensor_engine/assumptions.py`)

**SUMMED_BACKWARD_NONCANCELLATION** (line 702): "Where a stored parameter gradient upstream of a random init matrix's backward product W0^T g sums those vectors (batch, positions, a shared or depth-tied weight's uses), their Z-dot parts are read as neither cancelling the summed CLT parts nor adding coherently past a constant, at init and at training gradient scale: `random backward independence` for the sum, which claims.TRANSPOSE_EVENT_PROGRAM does not give (it bounds each vector, with probability >= 1 - delta and only at d_w >= 64 ln 9 (1 + rho) cap / eps^2 or more; task 129, P51 Theorem 1B). That the sum's coherent part keeps one use's is `use-sum noncancellation`."
Use: attached (`summed=`) to the backward-independence premises (lines 723, 733, 760): sets the scale of a stored gradient that sums backward products.
*Provable now:* (i) fixed (k, B, P, U, L), class members: the ratio D/A (full sum over its CLT part) is a limit scalar, finite, and ≠ 0 for a.e. c where certified (D2); (ii) batch: Theorem 2 for finite-support laws with non-vanishing population gradient (tail-uniform, a.s.); Proposition 3 in expectation otherwise; (iii) positions: §3.1 only for finite local contexts; (iv) depth: Proposition D at init, α = ½.
*Stays stated:* any statement at the user's constants (needs an enclosure at c₀; Theorem 2 gives no B_0); the centred regime almost surely (false, §2.4); continuous data laws, causal attention, trained depth limit, tied uses at α = ½ (false, §3.3).
**Proposed split** (the checkable part separated from the assumed part): "(a) At the stated batch, positions, uses and depth, the sum's limit mean square (width → ∞) is nonzero and finite (a limit scalar; certified for a.e. constants by Theorem B, at the user's constants by an enclosure). (b) For each scaled axis (batch, positions, depth) the ratio of the sum's mean square to its summed CLT part stays between two positive constants as the axis grows: proved for batch (iid finite-support law, coherent population gradient, B ≥ B_0, almost surely; in expectation over the sample otherwise) and for init depth sums at α = ½; stated elsewhere. At training gradient scale all of it is stated." The old premise is (a) ∧ (b) at every axis.

**NONCANCELLING_CHANGE_TERMS** (line 2134): "the terms a sum's or a product's change rule adds (an input's change beside another's, a factor's change on the other factor, their second-order product: `add_bound`, `mul_delta`, `gain_delta`) are pairwise nonnegatively correlated, so each is attained (`noncancel_sum`); a tie between anticorrelated terms can cancel below it".
Use: `TIES_CONDITIONAL` rows (positivity.py:788, 879–1217): an op's two or three change terms, K fixed; and the depth / stream sums marked `_DEPTH_CLT` (streammix.py:445) "upper_only … not proved for later steps". The conclusion the engine reads is *attained at the scale exponent*: E(ΣX_j)² ≥ c E X_i² with some c > 0 independent of the width, not the sign of the correlations.
*Provable now:* at fixed K the sum's limit ms is ≢ 0 or ≡ 0 per component (Theorem B), and nonzero for a.e. c; for K = depth, Proposition D at init (α = ½, closed kernels).
**Proposed reword:** "each sum of change terms has limit mean square at least c times that of its attained term, c > 0 not depending on the width (pairwise nonnegative correlation, the Lean claim `noncancel_sum`, is a sufficient condition). For sums over depth, copies or batch, c is also read as independent of the number of terms." Fixed-K rows then need only a nonvanishing certificate; the count-growing rows keep the stated clause. A sign premise is not needed by the engine and not proved.

**PRODUCT_CHANGE_MOMENTS** (line 1246): "Each term of a product's change (da b, a db, da db) has mean square within constant factors of the product of its factors' mean squares: no magnitude conspiracy between a change and what it multiplies (training correlates them; this bounds the derived change) and no change concentrated where the other factor is small, as a gate can do (this makes the largest term attained). In a summed bilinear op Cauchy-Schwarz bounds each kept index's sum, but the operands typically share kept axes (batch), and the mean over them is this assumption."
Use: attend, contract, gain, hyper_residual, lerp, mix, mul, pool, route (each `assumes=`).
*Provable now:* with r := E[(da b)²]/(E da² · E b²): the upper half is finite at the width limit for Tier-1 factors (all Gaussian moments finite, r ≤ (E da⁴ E b⁴)^{1/2}/(E da² E b²)), a constant depending on the constants, not uniform over axes; the lower half r > 0 iff da·b ≢ 0 (D2 certificate; a.e. c). The quartic moment is a growth-4 Moment kernel: the P450 identification beyond Tier 1 needs (RS_lim), not NA alone. Batch-mean reading with finite-support data: the per-example scalars at init do not depend on the composition, so for u_a = E da_a², v_a = E b_a² > 0 and r_a > 0 the ratio Σr_B(a)w_a / (Σr_B(a)u_a · Σr_B(a)v_a) is continuous and positive on the closed simplex, hence bounded between two constants *for all B* (compactness; w_a = E[da_a²b_a²]); trained changes depend on the composition and fall under Theorem 2. Gates (SwiGLU) are O2 (open) and are not covered.
**Proposed reword:** split the lower and upper halves: "r is finite (kurtosis of the factors at the limit) and r > 0 (da·b ≢ 0), both at the stated axes; for the batch mean the constants are uniform in B where the per-example scalars are positive." The "no change concentrated where the other factor is small" clause is the lower half and is a nonvanishing statement, certifiable, where the gate class is admissible.

No premise is discharged: Theorem B and §§2–4 give statements for a.e. constants in a component, at fixed or limiting axes as stated, none at the user's c₀, none for the release SwiGLU models.

## 6. What was not done; most valuable next step

Not done: (i) a class check of (W) beyond M1 (M2–M5 not re-read); (ii) any bound on B_0 beyond the Hoeffding corollary; (iii) the continuous-law batch limit (§2.5), causal attention (§3.2), trained NFD analyticity (§4.3); (iv) the ratio form in the centred regime; (v) the tied-weight moment formula is from memory.
Most valuable next step: a uniform-in-m analysis for finite-support laws (the pivot spectrum of a kernel Gram matrix), since it would connect Theorem 2 to a continuous law with a quantitative B_0; or, for the engine, the cheaper action of certifying at the user's c₀ with an enclosure of N and of ∂_q N, which gives the batch statement with explicit probability (Hoeffding corollary) without any dichotomy.
