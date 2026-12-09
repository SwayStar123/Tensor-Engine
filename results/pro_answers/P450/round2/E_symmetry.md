# P450 round 2 — E: the open parts of T2

Scripts and raw outputs: `P450/scripts/round2/e/` (`cxd.py`→`cxd.out`, `d2_tanh.py`→`d2_tanh.out`,
`progG.py`→`progG.out`, `ce1_open.py`→`ce1_open.out`). Notation as in T2 (γ_N, He_α, Z, ρ̄). "Per-coordinate limit
Gaussians" means the finite vector of base Gaussians Ẑ that one coordinate's limit integrand depends on.

## Verdicts

| Item | Verdict |
|---|---|
| 1. Theorem W beyond layer 1, no normalisers: zeros = C2 (+C3, +κ-dependent reflections)? | **REFUTED.** D2 (§1.1): a frozen two-layer sum S = ⟨Wh, Wφ(h) − (Wh)⊙φ′(h)⟩, no normaliser, every variance, input and multiplier free, ρ̄ ≡ 0 for every φ ≠ cx (Gaussian integration by parts; b ≡ 0 iff φ = cx). Even φ gives a C2 zero. For non-even φ with E φ‴(sZ) ≠ 0 (x³; tanh at every s > 0) it is not explained: the radial moment E[H R²] = −σ_W²s⁴E φ‴ ≠ 0 excludes every compact group of linear maps of the limit Gaussians (κ-dependent allowed), and E[F³] ≠ 0 (x³ exact; tanh off isolated s) excludes every law-preserving map. It is a limit-only Stein zero: **E[S] = −σ_W²s⁴E φ‴(sZ) ≠ 0 at every n**, so no group of law-preserving maps of the init (finite or compact, linear or not, Haar O(n)×O(n) on W included) and no single τ with S∘τ = −S explains it at finite n. **Replacement criterion, PROVED for weight-reuse-free deeper layers (Theorem W-copies, §1.3):** for frozen normaliser-free programs with clique first-layer blocks, any first-layer activations and polynomial activations above layer 1, and no deeper matrix applied to a vector depending on its own outputs, ρ̄ ≡ 0 on an open set ⟺ after Isserlis integration of the deeper blocks, the copy integrand's average over Π_b O(m+1) (rotations of iid first-layer copies) vanishes, i.e. its conditional expectation onto the complete sufficient statistic (Z_bZ_bᵀ)_b is 0. It replaces the conjecture; it does not rescue it (the group acts on moment copies, not on the program's limit Gaussians). With m = 0 this is Cor W2. Weight reuse (likely removable), non-polynomial deeper activations, trained programs: **OPEN**. |
| 2. Program G: "independent blocks + exact width centring" certificate | **PROVED sound** (C6, §2.2; by Lemma F, or by a conditional-variance bound that also covers random-limit coefficients). Checked first: the not-re-refereed T1c claims (χ₁ limit, interval (0.7663, 0.9396), zero w.p. → 1) hold, with an elementary proof (§2.1). **C1–C5 + C6 do not explain Program G fully.** The term α₂ → 0 is a sign-arithmetic zero that no symmetry certificate reaches. With C8 (regime-sign certificate, with Ψ allowed to depend on the regime label; PROVED sound) plus the tight-coefficient rule, Program G is fully explained: S/n = α₂·(…) + tT₀ − tσ₁T₁, with T₀ certified by C2, T₁ by C6 and α₂ by C8. C8 certifies a computation, not a symmetry. |
| 3. Q3 for the fixed primitives | **OPEN in general.** PROVED: (i) Thm Q3.1: when N is a Noetherian function, "N ≡ 0" reduces to zero-tests of finitely many explicit constants at one base point (D^β over words). (ii) Prop Q3.2: **frozen** polyhedral programs (polynomial and step/relu-family activations with every step argument piecewise affine in the base Gaussians on the current cells; frozen GELU) are Noetherian on their general-position domain. For SGD-trained polyhedral programs this is a **sketch** (the Ż face-integral form is unargued). (iii) Cor Q3.3: bias-free frozen relu-family programs whose expectations involve ≤ 3 independent cell forms are decidable, **conditional on Schanuel's conjecture and on a cited, unchecked decidability theorem** for Th(ℝ, exp, sin\|[0,n]) (SGD scope inherited from (ii)). (iv) Modulo Bianconi's theorem (cited from memory, unchecked): the limit scalars are ℝ_an-definable but not ℝ_exp-definable, so Macintyre–Wilkie for ℝ_exp does not apply directly. Still OPEN: arity ≥ 4 (dilogarithmic constants), biases (Φ-values), and coordinatewise tanh / sigmoid / SiLU, for which not even a Noetherian description is known. |
| 4. CE1 off the data subvariety | **PROVED**, as a corollary of CE1 (limit form, open set, every k, SGD). With x_q = U₀ξ₀ + U₁(ζ_q − ζ̄), at every n the program equals in law CE1's frozen-input program with Gram C, realised by ξ̃_q = (ξ₀, ζ_q − ζ̄) in dimension d₀ + d₁, and C1 = c1 identically. In P1's model the zero set in data space at k = 2 is exactly {C1 = c1}. Finite n: the lift U₁ ↦ −U₁ is exact at the first read with zero-init W_Q; later its F-√n defect decays numerically. With nonzero-init W_Q it numerically fails even the √n form at k ≥ 2 (§4). |
| 5. Q3 for all k | **OPEN.** (i) The problem is co-r.e. (ii) T2 Prop 4.2 decides it when the limit closes on a finite polynomial state. Obstruction (§5): TP limits of SGD with a hidden matrix used forward and transposed add a fresh Gaussian at every alternation, so no finite state is available; even with finitely many base Gaussians the degrees grow like (deg φ)^k. |

## 0. Two general lemmas

**Lemma F (group-average forcing).** Let T_n be statistics of the init ω_n, with T_n → c deterministic in L¹. Let G_n be finite (or compact, Haar) groups of law-preserving maps with avg_{G_n} T_n∘τ = 0 a.s. Then c = 0.
*Proof.* T_n∘τ =_d T_n, so E|avg T_n∘τ − c| ≤ avg E|T_n∘τ − c| = E|T_n − c| → 0. Hence |c| = E|0 − c| → 0. ∎
Unlike Lemma 3.9, |G_n| may grow with n. L¹ holds when T_n → c in probability and sup_n E T_n² < ∞. That is true for
every certificate below, since |T_n| ≤ (|a|²/n)^{½}(|b|²/n)^{½} with Gaussian moment bounds.

**Lemma G (when group averages are complete).** Let 𝓕 be a family of centred Gaussian laws on ℝ^N, P₀ ∈ 𝓕, and
G the compact group of linear maps preserving every P ∈ 𝓕. Shrink 𝓕 so that every likelihood ratio ℓ_P = dP/dP₀ is in
L²(P₀). For H ∈ L²(P₀), "E_P H = 0 ∀P" ⟺ H ⊥ span{ℓ_P}, and "the G-average of H is 0" ⟺ H ⊥ L²_G (G-invariants).
Every ℓ_P is G-invariant, so G-explained zeros are zeros. **Every** zero is G-explained ⟺ the closed span of
{ℓ_P} equals L²_G.
*Proof.* The G-average is the orthogonal projection onto L²_G. Use ⊥ and closure. ∎
Theorem W (clique form), Prop W-scale and Theorem W-copies (reuse-free) below are the three cases where I can prove span = L²_G. CX3
(pinned variances) and D2 (curved deeper family) are cases where it fails.

## 1. Item 1 — beyond the first layer, without normalisers

### 1.1 Counterexample D2 (Stein zero; REFUTES the conjecture)

**Program.** Frozen, d = 1 (scalar input ξ ≠ 0; d ≥ 2 changes nothing below except adding C3 maps that fix h).
- h = Uξ with U ∈ ℝ^{n×1} iid N(0, σ_U²), so Z^h ~ N(0, s²) with s² = σ_U²ξ².
- W is n×n iid N(0, σ_W²/n).
- φ is any a.c. activation with φ, φ′ polynomially bounded, **not of the form cx** (then b ≡ 0). Multipliers inside φ are
  allowed: φ′ is its true derivative.
- a = Wh, b = Wφ(h) − a⊙φ′(h), and S = ⟨a, b⟩.
- Trained lift (as for CX3): feed a to a trained V with a probe head. Under SGD / Muon at B = 1, ΔV_k = u_k aᵀ/n and
  ΔV_k·b = u_k⟨a, b⟩/n.

**Exact zero.** (g, g′) := (Z^{Wφ(h)}, Z^{Wh}) is centred Gaussian, independent of Z^h, with covariance
σ_W²[[Eφ², E hφ], [E hφ, s²]]. Hence
E[Z^aZ^b] = E[g g′] − E[g′²]E[φ′(h)] = σ_W²(E[hφ(h)] − s²E[φ′(h)]) = 0
by Stein's identity, for every κ = (σ_U, σ_W, ξ, multipliers) and every φ.
- *Liveness.* E(Z^a)² = σ_W²s² > 0 and E(Z^b)²/σ_W² = Eφ² − 2s²(Eφ′)² + s²E φ′² = (Eφ² − (E hφ)²/s²) + s²Var φ′(h).
  Both terms are ≥ 0 (Cauchy–Schwarz), and the sum is 0 iff φ(x) = cx: the second forces φ affine, and then the first is
  the squared constant term. For φ = cx, b ≡ 0. Otherwise both factors are live, and S ≠ 0 a.s. at every n.
- *Even φ* gives a C2 zero: φ(h) carries 0 and φ′(h) carries e_U, so a carries e_W + e_U and b carries e_W, and the U-flip
  negates S. The "not explained" claims below need **non-even φ with E φ‴(sZ) ≠ 0**. Here E φ‴(sZ) means
  s⁻²E[He₂(Z)φ′(sZ)] (Gaussian integration by parts). It is 6 for x³. For tanh it is < 0 at every s > 0:
  s²E tanh‴(sZ) = Cov(Z² − 1, sech²(sZ)), a covariance of an increasing and a strictly decreasing non-constant function of
  |Z|.

**Not explained.** H := g g′ − g′²φ′(h), on the per-coordinate limit Gaussians (h, g, g′). Let R be the norm in
whitened coordinates.
- *Single maps.* For φ = x³ (`cxd.py`): E[H³] = −3240 s¹²σ_W⁶ ≠ 0. For tanh at σ_W = 1 (`d2_tanh.py`):
  E[H³] = 0.0019, 0.151, −23.7 at s = 0.5, 1, 2 (referee quadrature: 0.00190, 0.15121, −23.71788). E[H³] is analytic in
  s and not ≡ 0, so H is law-asymmetric off isolated s, and no law-preserving map negates it (T2 referee (c)).
- *Compact groups of linear maps at fixed κ (T2 C4′).*
  - φ = x³: E[H R²] = −6σ_W²s⁴. The homogeneous parts in whitened coordinates have means +3 (degree 2) and −3
    (degree 4).
  - General φ: E[H R²] = −σ_W²s⁴E[φ‴(h)]. For tanh this is 0.0624, 0.364, 1.228 at s = 0.5, 1, 2, and it is > 0 at
    every s > 0 (above).
  - Nonzero ⇒ E[H | R] ≢ 0, so no average over any closed subgroup of the orthogonal group of the whitened law (finite
    groups, C2/C3 flips, κ-dependent reflections) vanishes.
- *Certificates.*
  - C2 is silent for odd φ: h carries e_U, φ(h) carries e_U and φ′(h) carries 0, so a and b both have support
    {e_W + e_U}. (For φ neither even nor odd, e.g. x³ + x², φ(h) and φ′(h) carry {0, e_U} and the supports still meet.)
  - C3 is silent: there is no data-fixing reflection at d = 1, and at d ≥ 2 such reflections fix h.
  - C4 does not apply (second-layer Gaussians), and C1 has no scale invariance to use.
  - For tanh, C5 does not apply either (φ is not polynomial).
- *Finite n: no group explains it exactly.* Conditioning on h, E[(Wh)_i(Wφ(h))_i | h] = σ_W²n⁻¹⟨h, φ(h)⟩ and
  E[(Wh)_i² | h] = σ_W²n⁻¹|h|², so E[S | h] = σ_W²n·D_n(h) with D_n(h) := n⁻¹⟨h, φ(h)⟩ − (n⁻¹|h|²)(n⁻¹Σ_iφ′(h_i)).
  With iid coordinates, E D_n = n⁻¹(s²Eφ′ − E[h²φ′(h)]) = −s⁴E φ‴(sZ)/n. Hence
  **E[S] = −σ_W²s⁴E φ‴(sZ) at every n** (and every d, with s² the input variance).
  - For any group G (finite, or compact with Haar measure) of law-preserving maps of the init randomness (U, W), linear or
    not, E[avg_G S] = E[S] ≠ 0, so avg_G S ≢ 0. This includes the signed entry permutations of U and W, W ↦ Wᵀ, and
    W ↦ O₁WO₂ with Haar O(n)×O(n).
  - For any single law-preserving τ with S∘τ = −S, E[S] = 0. So no such τ exists either.
  - Checks (`ref_e/d2_check.out`, x³, s = 1.1, σ_W = 0.9, predicted −7.1155): E[S] = −7.119 ± 0.086 at n = 10 and
    −6.92 ± 0.32 at n = 40.
  - So the zero is limit-only: the bias of S is O(1), against O(√n) fluctuations of S and the O(n) scale of a live
    numerator. Numerics (`d2_tanh.py`, 40 reps): √n·sd(ρ) = 1.57, 1.66, 1.65 at n = 500, 2000, 4000.

D2 also holds under every multiplier and variance: the identity is Stein's, not a tuning. So **normalisers are not the
only source of non-symmetric zeros**. Deeper layers can produce them, because a hidden Gaussian's variance is a moment of
the layer below: after W is integrated out, the first-layer integrand hφ(h) − s²φ′(h) carries the moment s², the
κ-dependent-integrand obstruction T2 flagged as (W2)'s necessity example.

### 1.2 D1 (moment swap): explained only by a larger finite group

Same h and W as D2, x = h⊙h, y = h, a = (Wx)⊙y − (Wy)⊙x, b = (Wx)⊙y + (Wy)⊙x, so
S = ⟨a, b⟩ = Σ_i (Wx)_i²y_i² − (Wy)_i²x_i², with limit integrand H = g²y² − g′²x², g = Z^{Wx}, g′ = Z^{Wy}.
- Liveness: E[gg′] = σ_W²E h³ = 0, so E(Z^a)² = E(Z^b)² = σ_W²(E x²E y² + E y²E x²) = 6σ_W²s⁶ > 0.
- E[H] = σ_W²(E x²E y² − E y²E x²) = 0 for all κ.
- Whitened form: σ_W²s⁶(3X²Y² − X⁴Z²), with E[F R²] = −6 and E[F³] = −132840 (`cxd.py`). So no linear limit group
  explains it, and C2 is silent.
- At finite n it **is** a finite-group zero. Averaging over column flips of W gives
  Σ_{ij}W_ij²A_ij with A_ij = x_j²y_i² − y_j²x_i² antisymmetric. Adding W ↦ Wᵀ symmetrises W_ij², so the average is
  exactly 0 (Lemma F applies). Referee check at n = 5: column flips alone average to −5.84, adding W ↦ Wᵀ to
  3.6·10⁻¹⁵.
- So the finite-n class must contain the entry symmetries of a single tensor (§2.2). D2 shows that no group of
  law-preserving init maps is enough in general.

### 1.3 Theorem W-copies (PROVED for weight-reuse-free deeper layers; a replacement criterion)

**Setting.** A frozen program (no training: init-time sums or frozen-feature contractions).
- (H1) *First layer, clique blocks.* Independent first-layer blocks z_b ∈ ℝ^{p_b} (one per first-layer init matrix and
  its inputs), centred Gaussian, with κ ↦ (Σ_b(κ))_b having image with nonempty interior in Π_b PD(p_b).
  - This holds when d ≥ p_b and the inputs and σ_U range over open sets.
  - *Necessary for this group:* on the non-clique path a–b–c, the zero E[z_az_c] is explained by a κ-dependent
    reflection instead (T2 Cor W2).
- (H2) *Above the first layer.* Each deeper matrix W is frozen, iid N(0, σ_W²/n) and used forward only. Every vector
  above layer 1, and the integrand H, is a polynomial in deeper Gaussians whose coefficients are fixed, κ-independent,
  Borel, polynomially bounded functions of z = (z_b). This allows arbitrary first-layer activations, polynomial
  activations above, gates, residual adds and fixed multipliers. *For convenience:* with non-polynomial deeper
  activations the proof's Isserlis step fails, and that case is OPEN.
  - *No weight reuse.* No deeper matrix is applied to a vector that depends, directly or through other matrices, on that
    matrix's own outputs (W φ(Wh) and W₁φ(W₂φ(W₁h)) are excluded). *For convenience:* the proof's induction needs it;
    an induction over vectors in topological order (W's outputs are jointly Gaussian with a Γ whose later entries are
    expectations over earlier outputs) would likely remove it, but I have not written that proof.
- (H3) *No normaliser, no moment fed back into a vector.* *Necessary:* CX-T.

**Copy expansion (lemma).** There are m ∈ ℕ and κ-independent, polynomially bounded H̃_d with
E_κ[H] = Σ_d σ^d E[H̃_d(z^{(0)}, …, z^{(m)})], where z^{(c)} are iid copies of z and σ^d ranges over monomials in the
σ_W's.
*Proof.* Say W′ reads through W if some input of W′ depends on an output of W. By no weight reuse this relation is
acyclic (a cycle W → W′ → … → W makes an input of W depend on W's own output), so some W is read through by no matrix.
Induct on the number of deeper matrices, removing such a W.
1. W's inputs x_j do not depend on W's outputs, so they are functions of the rest. Given the rest,
   g_W = (Z^{Wx_j})_j ~ N(0, σ_W²Γ) with Γ_jl = E[Z^{x_j}Z^{x_l}] deterministic, independent of the rest (W is fresh;
   TP). Nothing else depends on g_W except H.
2. H is polynomial in g_W, so Isserlis gives E[H | rest] = Σ_r σ_W^{2r} Σ_{pairings} c(rest)·ΠΓ_{jl}, with c(rest) of
   the (H2) form.
3. Each Γ_jl is the expectation of a polynomial of the (H2) form, so by induction it is Σσ^{d′}E[X̃(copies)].
4. A product of expectations is the expectation over fresh independent copies of the product.
5. E over the rest of c(rest)·const is handled by the induction hypothesis. The number of copies stays finite. ∎

**Theorem W-copies.** Assume (H1)–(H3) (including no weight reuse) and let 𝒞 be open. Let G = Π_b O(m+1) act by rotating the copy index:
Z_b := [z_b^{(0)} … z_b^{(m)}] ↦ Z_bO_b. Then
**E_κ[H] ≡ 0 on 𝒞 ⟺ for every σ-monomial d, the G-average of H̃_d vanishes a.e.**
- If the σ_W's are not free, read this with the single H̃ = Σ_dσ^dH̃_d.
- Equivalently, E[H̃_d | (Z_bZ_bᵀ)_b] = 0.
- For m = 0 (first-layer integrands), G = Π_b O(1) is the group of blockwise flips: this is T2 Cor W2 for cliques.

*Proof.*
1. A polynomial in the free σ's vanishes on an open set only if each coefficient E[H̃_d] vanishes on the open
   projection of 𝒞 in the Σ variables. This uses a product neighbourhood in (σ, Σ), which holds by (H1) because the
   σ_W are separate coordinates of κ.
2. The joint density of the copies is Π_b c(Σ_b)exp(−½ tr(Σ_b⁻¹ Z_bZ_bᵀ)), which is G-invariant. So for
   F = H̃_d, E_Σ F = E_Σ F̂, where F̂ is the Haar average.
3. The G-orbits are exactly the fibres of T_b = Z_bZ_bᵀ (Z′Z′ᵀ = ZZᵀ ⟹ Z′ = ZO for some O ∈ O(m+1), by polar
   decomposition). So F̂ = f(T) for a polynomially bounded f.
4. E_Σ F̂ = Π_b c(Σ_b)·∫ f(T) e^{−½Σ_b tr(Σ_b⁻¹T_b)} μ(dT), with μ the Σ-free pushforward of Lebesgue measure. This is a
   Laplace transform in (Σ_b⁻¹/2), analytic on its tube of convergence.
5. It vanishes on an open set, hence identically, and uniqueness of Laplace transforms of measures gives fμ = 0. So
   F̂ = 0 a.e.
6. Converse: E F = E F̂ = 0. ∎

**D2 under the theorem.** Integrating out W gives H̃ = σ_W²(h₁φ(h₁) − h₁²φ′(h₀)), with m = 1.
- H̃ = σ_W²[−L(h₁φ(h₀)) + (h₁φ(h₁) − h₀φ(h₀))], where L = h₁∂_{h₀} − h₀∂_{h₁} is the rotation generator. The first
  term is a rotation coboundary and the second is odd under the copy swap. So the O(2)-average of H̃ is 0 pointwise.
- Checked for tanh at r = 0.3, 1, 2.5, 6: |avg| ≤ 4·10⁻¹⁵ (`d2_tanh.py`).
- D1 gives H̃ ∝ h₀²h₁⁴ − h₀⁴h₁², which is odd under the copy swap.

**What the theorem is.** The G-average is the conditional expectation onto T = (Z_bZ_bᵀ)_b, a complete sufficient
statistic of the Wishart-type copy family. So the theorem is a completeness criterion, and it holds for any copy
representation (even F(z^{(0)}) alone). Under T2 §0's rule (the integrand is canonical and maps act on the program's own
limit Gaussians) it **replaces** the conjecture as a decision criterion, computable for polynomial H̃; it does not
rescue it. Its group acts on moment copies, is compact and infinite (O(2) for D2), and by §1.1 no group of init maps
does its job at finite n.

**Prop W-scale (PROVED; pinned shape, free scales).** Let the base covariance family be {⊕_b s_b²M_b : s in an open
box}, with M_b ≻ 0 fixed, and let H be κ-independent and polynomially bounded. Then E ≡ 0 ⟺ the average over
Π_b O(M_b) (O(M) = M^{½}O(N)M^{−½}) vanishes a.e. ⟺ the block-radial projection E[H | |M_b^{−½}z_b|, b ≤ B] = 0.
*Proof.* Write z_b = s_bM_b^{½}r_bθ_b and g(ρ) = E_θ H(ρ_bM_b^{½}θ_b). Then Π_b s_b^{N_b}·E = c∫g(ρ)Πρ_b^{N_b−1}e^{−Σλ_bρ_b²}dρ
with λ_b = 1/(2s_b²): a Laplace transform in u_b = ρ_b². It vanishes on an open λ-set, so g = 0 a.e. ∎
This covers deeper blocks whose Gram shape is fixed by the architecture (e.g. W applied to h and relu(h) at one input)
when every block scale is free.

**Still OPEN.**
- Non-polynomial activations above layer 1: the Gram entries enter non-polynomially, the deeper copy family is curved,
  and Lemma G's span criterion is undecided.
- Trained programs: Ż terms and scalar feedback make the coefficients κ-dependent.
- Weight reuse (the induction over vectors, above).
- The finite-n exact form is answered negatively by E[S] ≠ 0 (§1.1), Haar O(n)×O(n) included. Whether some group gives
  an F-√n statement (exact up to o(√n)) is a separate question and is unknown (it would need the trained CLT of
  §3.1(f)).

## 2. Item 2 — Program G

### 2.1 The program and the zero (re-derived; the T1c numbers were not re-refereed)

**Program.**
- Init: x = relu(Uξ) with Var Z^{Uξ} = 1; u = relu(Wx) with W iid N(0, 1/n), so Var Z^{Wx} = E x² = ½. R₀ ~ N(0, I).
- Parameters: c₀ = 0, α₀ = 0. Outputs y = x + αu + c and f = ⟨R, y⟩/n. Loss ½(f − 1)², χ = f − 1.
- Optimizer: sign descent with step t, sign(0) = 0.
- Gradients: ∂_R = χy/n, ∂_c = χR/n, ∂_α = χ⟨R, u⟩/n.

**Step 0.** f₀ = ⟨R₀, x⟩/n → 0, so P(sign χ₀ = −1) → 1. Then R₁ = R₀ + t1[x>0], c₁ = t sign R₀, α₁ = −ts₁ with
s₁ := sign(χ₀⟨R₀, u⟩) = ±1.

**Step 1.** f₁ = A + s₁B, where A = ⟨R₁, x + t sign R₀⟩/n and B = −t⟨R₁, u⟩/n. Both are frozen piecewise TP sums, so they
converge in probability whatever s₁ is.
- A → tE x + tE|R| = 3t/√(2π) = 1.19683t.
- B → −t²P(x>0)E u = −t²/(4√π) = −0.141047t². This uses E[1[x>0]u] = P(x>0)E u (Z^{Wx} ⊥ Z^x) and
  E[R₀x] = E[R₀u] = E[1[x>0]sign R₀] = 0.
- So χ₁ − χ̄₁(t, s₁) → 0 in probability, with χ̄₁(t, s₁) = 1.19683t − 0.141047s₁t² − 1.
- The roots are t = 0.76633 (s₁ = −1) and 0.93958, 7.5457 (s₁ = +1). On I := (0.76633, 0.93958), χ̄₁(t, −1) > 0 and
  χ̄₁(t, +1) < 0, i.e. sign χ̄₁ = −s₁.

**Step 2.** s₂ = sign(χ₁⟨R₁, u⟩/n), and ⟨R₁, u⟩/n → t/(4√π) > 0, so P(s₂ = −s₁) → 1 on I. Then
- α₂ = −t(s₁ + s₂) = 0 with probability → 1;
- c₂ = t sign R₀ − tσ₁ sign R₁, where σ₁ := sign χ₁.

Hence, on an event of probability → 1,
**S/n = α₂·n⁻¹⟨u, u − ū⟩ + tT₀ − tσ₁T₁, where T_j = n⁻¹⟨v_j, u − ū⟩, v₀ = sign R₀, v₁ = sign(R₀ + t1[x>0]).**

T_j → Cov(Z^{v_j}, Z^u) = 0, because Z^u = relu(Z^{Wx}) is independent of (Z^{R₀}, Z^x). Liveness:
- rms(Δ₃y)² = rms(c₂)² → t²E(sign R₀ ± sign R₁)², which is > 0 in both regimes (for s₁ = −1 it is
  4t²·½P(−t < R₀ < 0) > 0);
- sd(u) > 0.

So ρ₃ → 0 in probability for every t ∈ I: **the T1c claim is correct.** Numerics (`progG.out`, t = 0.85 and 0.9,
n = 10⁴…10⁶, 6 seeds each): α₂/t = 0 in every run, σ₁ = −s₁ in every run, √n|ρ₃| ≤ 3.7, and √n|T₁| ≤ 0.85. (The
`perm-avg` column of `progG.out` averages over 200 random permutations: it is Monte Carlo noise, not a check.) The
referee's independent run with a genuine n×n W (`ref_e/progG_check.out`) reproduces the decomposition to ≤ 2·10⁻¹⁷.

### 2.2 C6: row-permutation (exchangeable-block) centring — PROVED sound

**Rule.** Let S = ⟨a, b⟩ and W an init matrix with iid rows. Fire if
- a is W-free, i.e. measurable with respect to 𝒢 = σ(all other init tensors, inputs); and
- b = r − r̄1 with r_i = F(W_{i·}, 𝒢) for one fixed function F. Rows enter only through their own coordinate, e.g.
  r = ψ(Wx₁, …, Wx_m) coordinatewise with x_j 𝒢-measurable.

The dual variant (b = r W-row-local and a exactly centred, ⟨a, 1⟩ = 0) is the same rule.

*Soundness.* Let Sym(n) act by W ↦ P_πW. This is law-preserving, fixes 𝒢, and sends r ↦ P_πr.
- avg_π ⟨a, P_πr − r̄1⟩ = ⟨a, r̄1 − r̄1⟩ = 0 exactly at every n.
- S/n converges to a deterministic limit in probability (TP) and is bounded in L². By Lemma F, the limit is 0.
- Equivalently, E[S | 𝒢] = 0. ∎

*Second proof (referee's; no TP master theorem, covers random limits).* Given 𝒢 the r_i are iid with mean μ(𝒢) and
variance v(𝒢); assume n⁻¹|a|² and v are O_P(1). Write S/n = n⁻¹⟨a, r − μ1⟩ − n⁻¹⟨a, 1⟩(r̄ − μ). The first term has
conditional mean 0 and conditional variance n⁻²|a|²v = O_P(1/n); the second is O_P(1)·O_P(n^{−½}) the same way. So S/n → 0 in probability, also when a carries 𝒢-measurable
CLT-scale scalars, where Lemma F's deterministic limit is unavailable.

**Tight-coefficient rule.** If S/n = Σ_j c_jT_j + o_P(1) with c_j tight random scalars (e.g. regime signs) and each T_j
certified, then S/n → 0 in probability.

**C6 is not C2.** T₁'s limit integrand F = V(relu G − m), with V = sign(R₀ + t1[h>0]) and G ~ N(0, ½) independent, has
- E[F³] = E[V]·E[(relu G − m)³] = 0.0349 ≠ 0;
- E[F R²] = 0.0853 ≠ 0 at t = 0.85 (`progG.py`).

So T₁ is neither law-symmetric nor radially null: no involution and no linear group of its limit Gaussians explains
it. C2 is silent: x = relu(Uξ) carries {0, e_U}, so v₁ has support in span{e_R, e_U} and u − ū in span{e_W, e_U}, and
these meet only at 0.

### 2.3 Does C1–C5 + C6 explain Program G? No; C8 closes it

- T₀ is certified by C2 (R₀ ↦ −R₀, or by C6). T₁ is certified by C6 only.
- The term α₂·n⁻¹⟨u, u − ū⟩ needs α₂ → 0, which is a **sign-arithmetic** zero. It holds because both regime limits
  satisfy sign χ̄₁(t, s₁) = −s₁ on I.
- No certificate in C1–C6 sees this. It is not a symmetry, and it holds on an open set only because sign limits are
  locally constant.

**C8 (regime-sign certificate, PROVED sound).** Let e_n be a random regime label with values in a finite set E (e.g.
s₁, whose argument is CLT-scale and so cannot be one of the A_n^i). Let a scalar ζ_n = Ψ_{e_n}(sign(A_n¹), …,
sign(A_n^r)), with Ψ_e fixed functions. Suppose A_n^i − Ā^i_{e_n} → 0 in probability, with Ā^i_e ≠ 0 for every e and i,
and Ψ_e(sign Ā_e) = 0 for every e. Then ζ_n → 0 in probability.
*Proof.* P(sign A_n ≠ sign Ā_{e_n}) ≤ Σ_{e∈E}Σ_i P(|A_n^i − Ā^i_{e_n}| ≥ |Ā^i_e|, e_n = e) → 0, a union bound over
finitely many regimes and arguments. ∎
- In Program G: e = s₁, A_n = χ₁⟨R₁, u⟩/n (sign s₂), and α₂ = −t(s₁ + s₂) = Ψ_{s₁}(s₂).
- The certificate data are the regime limits and their signs. In Program G these are the polynomial inequalities
  χ̄₁(t, −1) > 0 > χ̄₁(t, +1) on I, which are exactly checkable.

**Verdict.** S/n = α₂(C8)·O_P(1) + tT₀(C2) − tσ₁T₁(C6, tight σ₁). Program G is **fully explained by C2 + C6 + C8 + the
tight-coefficient rule**, and not by C1–C6. C8's data are the regime limits themselves: it certifies a computation,
not a symmetry.

## 3. Item 3 — Q3 for the fixed primitives

### 3.1 Reduction to constants (PROVED)

**Thm Q3.1.** Let D ⊂ ℝ^m be connected and open, and let f: D → ℝ^r be analytic with ∂_jf = P_j(κ, f), P_j ∈ K[κ, y]^r,
for a computable field K ⊂ ℝ (a Noetherian chain). Let N = Q(κ, f) with Q ∈ K[κ, y].
- Put D_j = ∂_{κ_j} + Σ_i P_{j,i}∂_{y_i} and I_ℓ = ⟨D^βQ : β a word of length ≤ ℓ⟩, D^β = D_{β_1}⋯D_{β_t}. Words are
  needed: the D_j need not commute as derivations of K[κ, y], only on the graph y = f(κ).
- The first ℓ₀ with I_{ℓ₀+1} = I_{ℓ₀} is computable (Gröbner bases, ideal membership), and the chain is constant from
  ℓ₀ on.
- For any κ₀ ∈ D: N ≡ 0 on D ⟺ D^βQ(κ₀, f(κ₀)) = 0 for all words β of length ≤ ℓ₀.

*Proof.*
1. If I_{ℓ+1} = I_ℓ and g ∈ I_{ℓ+1}, then g = Σa_th_t with h_t words of length ≤ ℓ applied to Q, and
   D_jg = Σ(D_ja_t)h_t + a_tD_jh_t ∈ I_{ℓ+1}, since D_jh_t is a word of length ≤ ℓ + 1. So I_{ℓ+2} = I_{ℓ+1}.
2. Termination follows from Noetherianity.
3. By the chain rule, ∂_{β_1}⋯∂_{β_t}N = (D^βQ)(κ, f) for every word β. If the generators of I_{ℓ₀} vanish at
   (κ₀, f(κ₀)), so does every element of I_{ℓ₀} = ∪_ℓ I_ℓ, hence every partial derivative of N at κ₀. Then N ≡ 0 near κ₀
   (analyticity), hence on D.
4. The converse is immediate. ∎

So "ρ̄ ≡ 0 on 𝒞" is decidable **relative to zero-testing of polynomials over K in the constants f(κ₀)**. It is
unconditionally decidable when some κ₀ ∈ D has f(κ₀) ∈ ℚ̄(π^{½}), because π is transcendental. Example: first-layer
relu programs with coordinate cells at Σ = I, where all values lie in ℚ[(2π)^{−½}].

### 3.2 Polyhedral programs are Noetherian (PROVED for frozen programs; sketch for SGD)

**Class 𝒫𝒜.**
- Nonlinearities are polynomials and the unit step: relu = x·1[x>0], leaky relu, |·|, relu^p and relu′. Frozen GELU is
  also allowed: xΦ(x) = E_ν[x1[x − ν > 0]] with a fresh N(0,1) ν per use, and GELU′ adds xp_ν(x) = E_ν[xδ(x − ν)], a face
  term.
- (PA) Every step argument is piecewise affine in the base Gaussians Ĝ on the current cells (those cut out by earlier
  steps). Example: relu-SGD's h₁ = h₀ + c·1[h₀ > 0]·g is affine on {h₀ > 0} and on {h₀ ≤ 0}, so 1[h₁ > 0] is allowed;
  1[x³ + g > 0] is not.
- (GP) On D, for every expectation the linear parts of the forms bounding its cells and faces are linearly independent,
  and the covariance of the base Gaussians is nonsingular. *Necessary for analyticity:* CE-3a (two parallel forms; C²
  but not analytic at the threshold).

**Lemma (piecewise polynomial form; frozen programs).** Every vector's limit is a polynomial in Ĝ on each cell of a finite
partition cut out by affine forms ℓ_i(Ĝ) = a_iᵀĜ + c_i, with coefficients polynomial in κ and earlier limit scalars.
So every limit scalar is E[F(Ĝ)] with F piecewise polynomial on these cells.
*Proof.* Induction along the program. In a frozen program each MatMul output Z^{Wx} is a new base Gaussian (Ẑ only, no
Ż), with covariances σ_W²E[Z^xZ^{x′}], which are earlier scalars. Polynomials, products and sums of piecewise
polynomials stay piecewise polynomial on the common refinement. A step 1[y > 0] with y affine on each cell (PA) refines
each cell by one affine form. Frozen GELU adds ν to Ĝ. ∎

**Chain elements.** For an expectation with forms indexed by J, let Y = ℓ_J(Ĝ) ~ N(m, G). Here m is affine in the
constants c_i and G = a_JΣa_Jᵀ ≻ 0 by (GP); both are polynomial in κ and earlier scalars. For disjoint A ⊔ B ⊆ J put
  Φ_{A,B}(m, G) := ∫_{y_A > 0} p_{m,G}(y_A, y_B = 0) dy_A = p_{Y_B}(0)·P(Y_A > 0 | Y_B = 0).
- Φ_{∅,B} is the face density ψ_B = (2π)^{−|B|/2}det(G_BB)^{−½}exp(−½m_BᵀG_BB⁻¹m_B). For |B| = 1 it is the conditional
  face density (2π)^{−½}v^{−½}e^{−m²/2v} with m, v the form's mean and variance, which are polynomial in the chain.
- Densities multiply along faces: p_{Y_B}(0)·p_{Y_j | Y_B = 0}(0) = p_{Y_{B∪j}}(0).
- Also adjoin 1/det G_KK for every K ⊆ J.

**Prop Q3.2 (frozen 𝒫𝒜 programs; PROVED).** On D, every limit scalar is Q(κ, f(κ)) for an explicit Noetherian chain f
over ℚ, consisting of the Φ_{A,B}, the inverse determinants, and the same for every earlier expectation.
*Proof.*
1. **Reduction to form moments.** Write Ĝ = μ + ΣaᵀG⁻¹(Y − m) + R, with R Gaussian, independent of Y, and of covariance
   Σ − ΣaᵀG⁻¹aΣ. A polynomial in Ĝ expands into polynomials in Y times moments of R, which are polynomial in Σ and G⁻¹.
   So every limit scalar is a polynomial in the chain and in M_{A,B,α} := ∫ y_A^α 1[y_A > 0] p_{m,G}(y_A, y_B = 0) dy_A,
   with B = ∅ for cells and B ≠ ∅ for GELU′ face terms. (Cells with ℓ_i ≤ 0 are complements: 1[ℓ ≤ 0] = 1 − 1[ℓ > 0] a.s.)
2. **Degree reduction (terminates).** Given Y_B = 0, X = Y_A ~ N(m′, G′) with m′, G′ rational in (m, G) and G′ ≻ 0, and
   M_{A,B,α} = ψ_B·E[X^α1[X > 0]]. Gaussian integration by parts with the boundary term:
   E[(X − m′)_i g(X)1[X > 0]] = Σ_j G′_ij(E[∂_jg·1[X > 0]] + E[g(X)δ(X_j)1[X_{A∖j} > 0]]),
   and ψ_B·E[gδ(X_j)1[X_{A∖j} > 0]] is a moment M_{A∖j,B∪j,·} of g restricted to the face (densities multiply). Writing
   X^α = ((X − m′) + m′)^α, each step lowers |α| or moves an index from A to B, so it terminates: |α| ≥ 0 and
   |B| ≤ |J|. At |α| = 0 it ends in Φ_{A′,B′}. So each M is a polynomial over ℚ in m, G, the inverse determinants and the
   Φ_{A′,B′} with B′ ⊇ B.
3. **Derivative closure (no δ′ term).** The density satisfies ∂_{m_i}p = (G⁻¹(y − m))_i·p and
   ∂_{G_ij}p = ½∂_{y_i}∂_{y_j}p = ½[(G⁻¹(y − m))_i(G⁻¹(y − m))_j − (G⁻¹)_ij]·p (the heat equation; ∂_{G_bb} = ½∂²_{m_b}).
   Differentiating Φ_{A,B} under the integral (dominated on compact subsets of {G ≻ 0}) gives
   ∫_{y_A>0} q(y_A, 0)p(y_A, 0)dy_A with q a polynomial of degree ≤ 2 in y, polynomial in m and G⁻¹. This is a sum of
   moments M_{A,B,α}, so by step 2 a polynomial in the chain. The derivative across a face, which in a distributional
   computation would be a δ′ term, is never formed: the y_B-derivatives act on p's explicit Gaussian form evaluated at
   y_B = 0, not on an indicator. Also ∂(1/det G_KK) = −(∂det G_KK)/det² is polynomial in the chain. The set of elements
   is finite (pairs A ⊔ B ⊆ J), so the chain closes.
4. **Recursion.** (m, G) of each expectation are polynomials in κ and earlier scalars, which are chain values. If f is a
   chain in κ and g a chain in u, then g∘U with U polynomial in (κ, f) has ∂_κ(g∘U) = Σ(∂_ug)(U)∂_κU, polynomial in
   (κ, f, g∘U). So the union over the program is a chain.
5. **Analyticity on D.** Under (GP), G ≻ 0, and each Φ_{A,B} is a Gaussian integral over a fixed orthant of a density
   analytic in (m, G) with locally uniform Gaussian tails, hence analytic. ∎

**SGD-trained programs (sketch, not proved).** With (PA) imposed on the trained program, two steps are asserted, not
argued: (a) given 3.1(a)/(b) (piecewise NETSOR⊤⁺ with KinksOK), every limit scalar is E[F(Ĝ)] with F piecewise polynomial
on cells of affine forms whose coefficients are earlier scalars; (b) the Ż terms are face integrals of the same kind
(population-regression form). Given (a) and (b), steps 1–5 apply unchanged.

### 3.3 Decidability verdicts

**Cor Q3.3 (conditional on Schanuel's conjecture and on a cited, unchecked theorem).** Take a frozen 𝒫𝒜 program (for
SGD-trained ones this inherits the sketch status of §3.2) that is bias-free (all forms linear, m = 0) and in which every
expectation involves at most 3 independent cell forms.
- Then every Φ_{A,B} is a face density ψ_B = (2π)^{−|B|/2}det(G_BB)^{−½} times a centred orthant probability of dimension
  ≤ 3 − |B|: 1, 1/2, 1/4 + arcsin(ρ)/(2π) or 1/8 + Σarcsin(ρ_ij)/(4π), with ρ the (algebraic) conditional correlations.
  Referee check of the trivariate formula: 0.140327 against scipy's 0.140328 (`ref_e/q3_check.out`).
- So N is an explicit term in +, ×, ÷, √, arcsin and π, all definable in (ℝ, sin|[0,4]) (exp is not needed): π is the
  zero of sin in [3, 4], and arcsin inverts sin on [0, π/2], extended to [−π/2, 0] by oddness.
- "N ≡ 0 on 𝒞" is equivalent to the sentence ∀κ ∈ B: N(κ) = 0 for a rational box B ⊂ 𝒞 ∩ D, by analyticity on the
  connected D.
- Th(ℝ, exp, sin|[0,n]) is decidable assuming Schanuel's conjecture. *Cited, unchecked:* I recall it as the
  Macintyre–Wilkie method extended to restricted sine (attributed to Macintyre–Wilkie, with the extension indicated by
  van den Dries); neither I nor the referee could verify the attribution.

**Not ℝ_exp-definable (PROVED modulo Bianconi's theorem, which is cited from memory and unchecked).**
- Bianconi (JSL 62, 1997): no restriction of sin to an open interval is definable in (ℝ, exp), with real parameters.
- The relu arc-cosine kernel k(ρ) = E[relu(X)relu(Y)] = (√(1−ρ²) + (π − arccos ρ)ρ)/(2π) (unit variances, correlation ρ)
  is a limit scalar, and ρ ranges over an open interval as the inputs vary.
- Suppose k|_I were ℝ_exp-definable for an open I ∌ 0 (parameter π allowed). Then arccos ρ = π − (2πk(ρ) − √(1−ρ²))/ρ is
  definable on I; so is its inverse cos|_J with J = arccos(I) ⊂ (0, π) open; and so is sin|_J = √(1 − cos²) (sin > 0 on
  J). This contradicts Bianconi.
- arccos on [−1, 1] is ℝ_an-definable: arccos x = π/2 − 2 arctan(x/(1 + √(1−x²))), with arctan restricted to [−1, 1] and
  the parameter π. So the scalars of Cor Q3.3's class are ℝ_an-definable but not ℝ_exp-definable, and Macintyre–Wilkie
  for ℝ_exp does not apply directly. This does not exclude other reductions: Thm Q3.1 itself reduces the question to
  constant tests.

**OPEN, with precise obstructions.**
- (a) Arity ≥ 4: 4-dimensional orthant probabilities (spherical-simplex volumes, dilogarithmic) are not known to be
  definable in (ℝ, exp, sin|). Thm Q3.1 still reduces the question to constants, but these are periods of increasing
  depth, outside Schanuel's scope.
- (b) Biases: Φ(β) values appear. Their algebraic relations are not covered by Schanuel.
- (c) Coordinatewise tanh, sigmoid or SiLU on Gaussians: E[σ(a + sZ)] is not known to satisfy any algebraic ODE in s.
  So even the Noetherian reduction is unavailable. o-minimality (ℝ_an on compact boxes) gives finiteness, not an
  algorithm.
- Softmax over positions and norms (rsqrt) applied to program **scalars** are harmless: they compose chains
  algebraically or by exp.

## 4. Item 4 — CE1 off the data subvariety (PROVED, as a corollary of CE1)

**Construction.**
- U₀ ∈ ℝ^{n×d₀} and U₁ ∈ ℝ^{n×d₁} are frozen and independent.
- x_q = U₀ξ₀ + U₁(ζ_q − ζ̄) for q ≤ P, with ζ̄ the position mean. U₀, U₁ are used only here.
- Then Z^{x_q} are centred Gaussians with
  C_qr = σ₀²|ξ₀|²/d₀ + σ₁²⟨ζ_q − ζ̄, ζ_r − ζ̄⟩/d₁.
- Since Σ_r(ζ_r − ζ̄) = 0, C1 = (Pσ₀²|ξ₀|²/d₀)·1 for **every** constant.

**Claim.** Under CE1's remaining hypotheses (bidirectional mask, H_unif, independent W_Q, W_K, W_V, any TP-expressible
downstream trained by SGD, path live), s̄_k ≡ 0 and dS̄^{(k)} ≡ 0 for every k on the open set of constants
(σ₀, σ₁, ξ₀, (ζ_q), lrs, downstream constants) where the path is live.
*Proof.*
1. U₀, U₁ are frozen and never transposed: no gradient flows through them, since they are not trained.
2. At every n, the x_q have iid Gaussian rows with covariance exactly C. So the program equals in law CE1's
   frozen-input program with Gram C, realised by the inputs ξ̃_q = (ξ₀, ζ_q − ζ̄) in dimension d₀ + d₁ (with the
   corresponding block scaling of the input matrix).
3. C1 = c1 holds identically, so CE1 (a given, §3.2) applies at every point. ∎
The content is only that the data constraint C1 ∈ ℝ1 is moved into the graph (exact position centring).

The mechanism is R_q := Z^{V_q} − Z^{V̄}, which is uncorrelated with, hence independent of, (Z^{V̄}, rest). The limit
form holds via the involution R ↦ −R.

**Sharpness (off the subvariety the zero is lost).** In P1's model (a given) with uniform P:
- Pᵀc₀ = (Σ_pc₀ₚ/P)1, so h = CPᵀc₀ ∝ C1.
- dS̄^{(2)}(p,q) = −3ηc₁ₚ(h_q − h̄)/P ≠ 0 ⟺ C1 ∉ ℝ1 (given Σc₀ₚ ≠ 0 and c₁ₚ ≠ 0).
- So at k = 2 the data-space zero set is exactly {C1 = c1}. The construction moves this constraint from the data into
  the graph (exact position centring).

**Finite n (`ce1_open.py`, P = 3, tanh downstream, SGD, 8 seeds).** τ = (U₁ ↦ −U₁) sends x_q ↦ 2x̄ − x_q and
V_q ↦ 2V̄ − V_q. The statistic is the score-gradient sum ⟨g₀, V₀ − h₀⟩.

| | k = 1 | k = 2 | k = 3 | k = 4 |
|---|---|---|---|---|
| W_Q zero-init, rms √nρ_k (n = 400 / 1000 / 2500) | 1.26 / 0.94 / 0.87 | 1.35 / 1.38 / 1.23 | 1.25 / 1.21 / 1.10 | 1.29 / 1.28 / 1.15 |
| W_Q zero-init, rms √n(ρ_k + ρ_k∘τ) | 0 / 0 / 0 | .0022 / .0017 / .0006 | .0014 / .0011 / .0003 | .0016 / .0012 / .0006 |
| W_Q ~ N(0, 1/n), rms √nρ_k | 1.25 / 0.93 / 0.87 | 1.41 / 1.34 / 1.26 | 1.35 / 1.22 / 1.17 | 1.45 / 1.33 / 1.29 |
| W_Q ~ N(0, 1/n), rms √n(ρ_k + ρ_k∘τ) | .027 / .009 / .009 | .14 / .27 / .28 | .38 / .53 / .55 | .58 / .77 / .81 |

Reading of the table:
- √nρ_k = O(1) in all cases, so the limit zero holds.
- With zero-init W_Q, τ is exact at k = 1: the scores are exactly 0, P is exactly uniform, h = W_Vx̄ is τ-invariant, and
  V₀ − h₀ = W_V·U₁(ζ₀ − ζ̄) is odd. At k ≥ 2 it is not exact, but √n(ρ + ρ∘τ) decays with n (local exponents between
  0.3 and 1.1 over these three widths; no rate is claimed), so the F-√n form holds numerically.
- With nonzero W_Q init, the init score non-uniformity ⟨W_Qr_p, W_Kr_q⟩/n is τ-even. τ then fails the F-√n form at
  k ≥ 2 numerically (no decay; 0.3–0.8 against √nρ ≈ 1.2).
- So the open-set CE1 zero is a limit-symmetric zero. Whether some other τ ∈ 𝒯 satisfies F-√n is OPEN: it needs the
  trained-program CLT (§3.1(f)).

## 5. Item 5 — Q3 for all k (OPEN; obstruction)

**What is proved.**
- (i) For polynomial φ and SGD, "∃k: N_k ≢ 0" is r.e.: enumerate k and use T2 §4a. So "∀k N_k ≡ 0" is co-r.e.
- (ii) T2 Prop 4.2 decides it whenever the limit closes on a finite polynomial state s_{k+1} = Φ(s_k, κ). This covers
  frozen features with a trained readout and scalar or kernel models.
- (The first version's claim that some K with "∀k N_k ≡ 0 ⟺ ∀k ≤ K N_k ≡ 0" exists is withdrawn as vacuous: such a K
  always exists trivially. The open question is a bound on K computable from graph data.)

**Obstruction.** In TP, each use W₀ᵀ(W₀x) of a frozen-init hidden matrix along a trained path creates a Gaussian
Ẑ^{W₀ᵀy} that is independent of all earlier Ẑ^{W₀·} (TP's Ẑ construction). Every hidden matrix of an MLP trained by
SGD alternates in this way at every step, so the base-Gaussian family grows with k.
- Even with finitely many base Gaussians (a two-layer net with a trained first layer, p = deg φ), the degrees obey
  d_h′ = d_v + (p − 1)d_h and d_v′ = p·d_h, with leading eigenvalue p: for p = 3 they run 1, 3, 9, 27, …, so the degree
  grows like p^k (as in T2 §4a).
- So the natural state space is ℚ[κ][x₁, x₂, …], where ascending chains of ideals need not stabilise. Prop 4.2's
  argument has no finite ring to run in.

**Not shown.** I prove neither that some program's scalar sequence admits no finite polynomial realisation, nor an
undecidability reduction. Undecidability via Thm 4.4 needs non-polynomial scalar dependence, which polynomial φ does not
provide.

**Possible route.** Noetherianity up to symmetry (Cohen; Aschenbrenner–Hillar; Draisma) would apply if the fresh
Gaussians entered symmetrically, but they enter with a time order. So the problem remains **OPEN**.

## Engine consequences

- "No symmetry found" must never be read as "aligned", even without normalisers. D2's zero holds for every φ ≠ cx,
  appears at depth 2, and is not exact for any group of init maps at finite n.
- New sound certificates:
  - C6 (row permutations / entry symmetries of one init tensor, with Lemma F);
  - block integration + Theorem W-copies (decides frozen sums with polynomial deeper layers and no weight reuse);
  - C8 (regime signs, Ψ per regime label; certifies a computation, not a symmetry);
  - the tight-coefficient rule.
- Decidability: the engine can decide frozen polyhedral / relu sums up to constant zero-tests (Thm Q3.1 / Prop Q3.2);
  SGD-trained polyhedral programs rest on the §3.2 sketch. It must report **undetermined** for coordinatewise tanh / SiLU
  and for k_S = ∞ beyond finite-state dynamics.

## Changes after referee

Referee report: `P450/referee/E_symmetry_referee.md` (scripts in `scripts/round2/ref_e/`). All items accepted; no
disagreement on substance. Where I chose between the referee's options, the choice is stated.

- **M1 (W-copies, weight reuse).** Added the hypothesis "no deeper matrix applied to a vector depending on its own
  outputs" to (H2), marked *for convenience*, and made the induction's choice of W explicit (the reads-through relation
  is acyclic, so a sink exists). I did not redo the induction over vectors; weight reuse is listed as OPEN. Verdict:
  PROVED for weight-reuse-free deeper layers.
- **M2 (Prop Q3.2).** Split into PROVED for frozen programs and a sketch for SGD-trained programs. The frozen proof now
  has: a piecewise-polynomial lemma; chain elements Φ_{A,B}, including the face densities (2π)^{−|B|/2}det^{−½}e^{−…}
  (for |B| = 1 the referee's (2π)^{−½}v^{−½}e^{−m²/2v}); degree reduction with termination (each step lowers |α| or
  raises |B| ≤ |J|); and derivative closure via the heat equation ∂_{G_ij}p = ½∂_i∂_jp (so ∂_{G_bb} = ½∂²_{m_b}).
  Differentiating the explicit density under the integral means no δ′ term is ever formed. The class condition is now
  (PA), "every step argument is piecewise affine in the base Gaussians on the current cells", which admits relu-SGD's
  step 2. Cor Q3.3 is restricted to frozen programs, with the SGD case inheriting the sketch.
- **S1 (D2 liveness).** Required φ ≠ cx, with the two-term decomposition of E(Z^b)². Noted that even φ gives a C2 zero,
  and that "not explained" needs non-even φ with E φ‴ ≠ 0. Added a proof that E tanh‴(sZ) < 0 for every s > 0 (a
  covariance of monotone functions of |Z|), so for tanh the radial exclusion holds at every s.
- **S2 (finite n).** Replaced the G_max signed-permutation argument with E[S] = −σ_W²s⁴E φ‴(sZ) at every n. This excludes
  every group of law-preserving init maps (Haar O(n)×O(n) included) and every anti-invariant τ. It answers the §1.3
  O(n)×O(n) exactness question negatively; F-√n stays OPEN.
- **S3.** "Generically" became "can produce", tied to T2's (W2) necessity example.
- **S4 (D1).** Stated the pairing a = (Wx)⊙y − (Wy)⊙x, b = (Wx)⊙y + (Wy)⊙x and its liveness (6σ_W²s⁶). The averaging
  is now over column flips (row flips act trivially on squares).
- **S5.** W-copies is now presented as a completeness criterion (conditional expectation onto the complete sufficient
  statistic T = ZZᵀ). It replaces the conjecture and does not rescue it.
- **S6.** Corrected the C2 supports: v₁ ⊂ span{e_R, e_U}, u − ū ⊂ span{e_W, e_U}.
- **S7.** C8 now has Ψ_e depending on a random regime label e_n, with A_n^i − Ā^i_{e_n} → 0, and a union-bound proof.
  Noted that C8 certifies a computation, not a symmetry.
- **S8.** In Thm Q3.1, D^β now ranges over words.
- **S9 (citations).** Bianconi is flagged as from memory and unchecked. I spelled out the step arccos|_I → cos|_J →
  sin|_J = √(1 − cos²) with parameter π. The conclusion is now "ℝ_an- but not ℝ_exp-definable; Macintyre–Wilkie for
  ℝ_exp does not apply directly", and "does not reduce" is withdrawn. Cor Q3.3 now reads "conditional on Schanuel and on
  a cited, unchecked theorem". The arcsin definability uses oddness, and exp is not needed.
- **S10.** Q3 all-k (ii) is withdrawn as vacuous. The open question is a bound on K computable from graph data.
- **S11.** The degree growth is corrected to p^k (eigenvalues p and −1 of d′ = [[p − 1, 1], [p, 0]]d).
- **Item 4.** Presented as a corollary of CE1 (exact equality in law, ξ̃_q = (ξ₀, ζ_q − ζ̄)). "n^{−0.7}" became
  "decays" (local exponents 0.3 to 1.1).
- **Minor.** Dropped the perm-avg column as evidence (it is Monte Carlo noise; the `progG.py` docstring was corrected,
  output unchanged). Adopted the referee's conditional-variance proof of C6 as a second proof covering random-limit
  coefficients. Added the product-neighbourhood remark to W-copies' proof, step 1.

## Summary (10 lines)

1. Item 1 REFUTED: D2's Stein zero holds for every φ ≠ cx; even φ is a C2 zero; non-even φ with E φ‴ ≠ 0 is unexplained.
2. D2 at finite n: E[S] = −σ_W²s⁴E φ‴ ≠ 0 at every n, so no group of init maps (Haar O(n)×O(n) included) explains it.
3. Theorem W-copies: PROVED for weight-reuse-free deeper layers; a completeness criterion that replaces the conjecture.
4. Prop W-scale, Lemmas F and G: PROVED. D1 is a finite-n entry-symmetry zero (column flips + transpose) with no limit group.
5. Program G: the T1c claims are PROVED; C6 is sound (two proofs); C8 (Ψ per regime) and the tight-coefficient rule are sound.
6. Program G is fully explained by C2 + C6 + C8 + tight coefficients, not by C1–C6; C8 certifies a computation.
7. Q3 fixed k: OPEN. Thm Q3.1 is PROVED (words); Prop Q3.2 is PROVED for frozen polyhedral programs and a sketch for SGD.
8. Cor Q3.3 is conditional on Schanuel and on an unchecked citation; ℝ_an- but not ℝ_exp-definable, modulo unchecked Bianconi.
9. Item 4 (CE1 off the subvariety): PROVED as a corollary of CE1; the finite-n F-√n defect decays with zero-init W_Q.
10. Item 5 (Q3 all k): OPEN; co-r.e.; (ii) withdrawn; obstruction is a fresh Gaussian per Wᵀ alternation; degrees grow like p^k.
