# P450 T1(a): deterministic limits under NA (revised after referee)

> **Status note.** Some verdicts here are superseded by later P450 parts; `../P450.md` (§1 verdicts, §9 cross-check) is authoritative.

## Verdicts

1. **Kernel class 𝒦 — PROVED** (Def 1.1, Lemma 1.3, Prop 1.4).
   - Members: Adam (Q_{ε_n} → Q₀), sign, Lion, and unit steps / relu′ composed with these.
   - Muon enters through P448's exact reduction.
   - Adam needs supp a ⊆ supp b. Muon needs τ̊ > 0.
   - Under NA, H_ε is needed only at each tensor's own gradient-entry scale.
   - (K1) is necessary, shown by Adam with β₂ = 0 < β₁ under a conditional-law condition (S1).
2. **a.e. outer LLN — PROVED** (Thm A, Cor A′). It uses only the convergence of empirical measures supplied by the induction hypothesis.
3. **Master Theorem — PROVED for Tier 1; OPEN beyond it, pending (MB).**
   - Tier 1 (Thm C): vector kernels of linear growth, moment kernels and tests of quadratic growth. This covers every optimizer update kernel, Adam/sign/Lion-trained norm gains, and every ρ_k(S) of a Tier-1 program.
   - Polynomial growth is PROVED only conditional on (MB) (Tier 2). This covers gates, GLU, polynomial φ and SGD-trained norm gains.
   - Removing (MB) is OPEN. So "products / gates" in the end-goal list are covered only conditionally.
   - ND is not needed. Rank stability is not needed in Tier 1.
4. **Closure — PROVED** in the form "continuous off a μ-null Borel set N", with N = {x : μ^{⊗r}(D_x) > 0} (Fubini condition). **REFUTED** in the form "continuous off a closed null set" (Ex 4.2).
5. **Checkable NA — PROVED**, after correcting the structural face pairs (M1).
   - Lemma 5.1 (fresh pivot).
   - Lemma 5.2 (bilinear forms of independent piecewise-linear-Gaussian rows). Exact criterion: Σ_R^½ diag χ̊ Σ_S^½ ≠ 0 for Gaussian rows; for relu, the restricted form is nonzero on every positive-mass face pair whose active sets meet.
   - Lemma 5.3 (piecewise analytic along a fresh line).
   - The Lion and later-step Adam criteria are **sufficient** conditions only (step 0 via Lemma 5.2, later steps via Lemma 5.3).
   - OPEN: analyticity of general later-step outer functions.
6. **"Every NA failure is a scalar argument with zero limit" — REFUTED within NE⊗OR⊤ programs** (Ex 6.4, 6.5, with a proof that the limits are random and have no limit in probability, Prop 6.6). For training programs it is OPEN: no instance is known, and the obvious zero-init candidates reduce to class (i).
   - Thm 6.1 PROVED under (I) for two-sided maps: every (K2)-failure is a derived coefficient with zero limit.
   - Prop 6.2 PROVED: such a failure is harmless (deterministic limit) when the vanishing coefficient vector has a deterministic limiting direction. Only failures without one can give random limits.
   - Dead-relu atoms are structural (Prop 6.3).
   - The classification beyond (I) and the fluctuation-rank statements for trained programs are heuristic.
7. **Lean.** A new frozen master theorem with Outer instructions and Borel kernels is needed (L0), bridging to `netsor_measurable_master_rate`. With it, L1–L10 close Tier 1. (MB) (L11) is OPEN.

Numbers below were computed with `python3`, 20 seeds per row (`scripts/t1a/num.py`, `scripts/t1a/num2.py`). The referee reproduced them.

---

## 0. Standing tools

- **W_q convergence.** μ_n → μ in W_q ⇔ weak convergence + ∫|x|^q dμ_n → ∫|x|^q dμ. This makes |x|^q uniformly integrable (UI) along μ_n (Villani, Def 6.8 / Thm 6.9).
- **(T1) Skorokhod–ECMT–Vitali.** Let ν_n ⇒ ν on ℝ^m, h_n, h Borel, and E Borel with ν(E) = 1, such that h_n(z_n) → h(z) whenever z ∈ E and z_n → z. If |h_n(Z_n)| is UI, then ∫h_n dν_n → ∫h dν, and (h_n)_#ν_n ⇒ h_#ν.
  *Proof.* By Skorokhod, there are Z_n ~ ν_n and Z ~ ν with Z_n → Z a.s. On {Z ∈ E}, h_n(Z_n) → h(Z). Conclude by Vitali. ∎
- **(T2) Products.** If ν_n → ν in W_q, then ν_n^{⊗r} → ν^{⊗r} in W_q: weak convergence by Billingsley (1999) Thm 2.8, and (1+Σ_i|s_i|)^q ≤ r^{q−1}Σ_i(1+|s_i|)^q gives the moments.
- **(T3) Subsequence principle.** Convergence in probability holds iff every subsequence has an a.s.-convergent further subsequence.
  - Use the metric ρ(α, β) = Σ_k 2^{−k} min(1, |∫f_k d(α−β)|) + Σ_{q≤Q} 2^{−q} min(1, |∫|x|^q d(α−β)|). Here {f_k} is a countable convergence-determining family of bounded Lipschitz functions.
  - Q = ∞ metrises "W_q for every q". Q = 2 metrises W₂ (used in Tier 1).
- **Gaussian operator norm.** For W with i.i.d. N(0, σ²/n) entries, P(‖W‖_op ≥ 2σ + t) ≤ e^{−nt²/(2σ²)}.

---

## 1. The kernel class 𝒦

Let 𝒩 = ℕ ∪ {∞}, the one-point compactification. A kernel of order r on rows in ℝ^d with scalars in ℝ^m is a family ψ_n(x; s; c), n ∈ 𝒩, with x ∈ ℝ^d, s ∈ (ℝ^d)^r, c ∈ ℝ^m. Write Ψ(n, x, s, c) := ψ_n(x; s; c).

**Definition 1.1 (𝒦_r(μ, c̊), growth p).** Let μ be a law on ℝ^d with all moments.
- **(K0)** Every ψ_n is Borel.
- **(K1)** |ψ_n(x; s; c)| ≤ C(1 + |x| + Σ_i|s_i|)^p for all n ≥ n₀ (including ∞) and all |c − c̊| ≤ δ.
- **(K2)** There is a Borel D with μ^{⊗(1+r)}(D) = 0 such that Ψ is continuous at (∞, x, s, c̊) for every (x, s) ∉ D.

The problem's version (closed D, locally uniform convergence and a continuous limit on D^c) implies (K2). The *row* is the row of base coordinates (G-vars and outer outputs). Entrywise maps are inlined.

**Remark 1.2 (structural zeros).** Where Ψ is eventually locally constant, (K2) holds trivially, with ψ_∞ equal to that constant. This is NA's clause "exact zeros are the same structural zeros, read identically". It forces Q_ε(0) = 0 = Q₀(0) (with 0/0 := 0), and sign(0) = 0 at both finite n and the limit.

**Lemma 1.3 (composition).**
- *Setting.* Let κ ∈ 𝒦_r(μ, c̊) be ℝ^m-valued, with sets D^i and growth p. Let Φ_n(v; c) be Borel with |Φ_n| ≤ C(1+|v|)^{p′}, converging continuously at every (∞, v, c̊) with v ∉ E. Let S be the open set where Φ_n(κ_n; c) is eventually locally constant.
- *Claim.* If D_{Φ∘κ} := (∪_i D^i ∪ κ_∞^{−1}(E)) \ S is μ^{⊗(1+r)}-null, then Φ∘κ ∈ 𝒦_r(μ, c̊) with growth pp′.

*Proof.* On S, use Remark 1.2. Off S ∪ D^i ∪ κ_∞^{−1}(E), the composition of continuous convergences converges continuously. ∎

PL kernels are in 𝒦 with D = ∅. 𝒦 is closed under sums, products and continuous maps of polynomial growth.

**Proposition 1.4 (members).**

(a) **Adam.** Each tensor T has a gradient-entry scale λ_T(n): n^{−1} for hidden matrices, other powers for vector, input/output and scalar parameters. Write the history as g = λ_T γ with γ = O(1). Q is 0-homogeneous, so Q_{ε_n}(g) = Q_{ε̃_n}(γ) with **ε̃_n := ε_n/λ_T(n)**, defined per tensor.
- **Condition.** Assume a_l ≠ 0 ⇒ b_l > 0. This holds for β₂ ∈ (0, 1) and for sign descent.
- **Discontinuity set.** Let v(γ) = Σ_l b_l γ_l² and E = {γ_l = 0 ∀ l ∈ supp b}.
- **Bound.** |Q_ε(γ)| ≤ (Σ_{supp a} a_l²/b_l)^{½} for every ε ≥ 0 (Cauchy–Schwarz).
- **Regimes.**
  - If ε̃_n → 0, Q_{ε̃_n} → Q₀ continuously off E: the denominator tends to √v(γ) > 0.
  - If ε̃_n → ε̃ > 0, the convergence is continuous everywhere (E = ∅); this is §3.1(d).
  - If ε̃_n → ∞, ε̃_n Q_{ε̃_n}(γ) → Σ_l a_l γ_l continuously (degree 1).
- **Structural zeros.** Q_ε(0) = 0 = Q₀(0), so structural zeros of γ lie in S.
- **CLT-scale entries.** Only γ̊ ∉ E enters (K2). Damped entries (|γ| ≲ ε̃_n) form a vanishing fraction under NA, and the kernel is bounded. So the CLT clause of H_ε matters only when NA fails.

  **(K1) is necessary (corrected).** Let β₂ = 0 < β₁, so b = b_t e_t and Q₀ = (Σ_l a_l γ_l)/(√b_t |γ_t|). Then Q₀ is unbounded, but this alone does not break the theorem: if the history is collinear (γ_l = γ_t for all l), Q₀ = (Σ_l a_l) sign(γ_t)/√b_t is bounded.
  *Condition:* the conditional law of N := Σ_{l<t} a_l γ̊_l given γ̊_t ∈ (−δ, δ) is not concentrated at 0. For example, (γ̊_{t−1}, γ̊_t) has a joint density positive near (c, 0) with c ≠ 0.
  *Consequence:* E|Q₀(γ̊)| ≥ c′ ∫_{−δ}^{δ} du/|u| = ∞, so F is not defined. At finite n the theorem fails, not only (K1).
  *Example:* a vector parameter, whose order-0 kernel has i.i.d.-like rows. The average (1/n)Σ_i |Q_{ε̃_n}(γ_i)| has expectation ≍ log(1/ε̃_n) → ∞. At ε_n = 0 it is ≍ log n in probability, because 1/|γ_t| is in the domain of attraction of a 1-stable law.

- **Update kernel.** The update kernel of ΔW·x is ψ_n(b; b′; c) = −η Q_{ε̃_n}(γ(b, b′; c)) x(b′), with γ_l = Σ_u χ^{(l)}_u r^{(l)}_u(b) s^{(l)}_u(b′). It lies in 𝒦₁ with linear growth and D = {γ̊ ∈ E} \ S. The transposed use is the same with the copies swapped. A bias gives the order-0 kernel Q(Σ_u χ_u r_{u,i}). A scalar parameter gives a scalar map, continuous iff its limit history is ∉ E.

(b) **Sign descent**: g/(|g| + ε) → sign(g) continuously off {0}.

(c) **Lion** (m₀ = 0): the argument is λ·γ, with λ_t = 1 − β₁ and λ_l = β₁(1 − β₂)β₂^{t−1−l}. The map sign(λ·γ) is continuous off {λ·γ = 0}.

(d) **Steps, relu′**: heav is continuous off {0}. On {h < 0}, relu′ ≡ 0 nearby for every n, so composites with relu′ lie in S there.

(e) **Muon.**
- **Reduction (P448).** M = AQBᵀ/n and τ = ‖M‖_F = tr(QᵀG_A Q G_B)^{½}. NS_K maps AQ̃Bᵀ/n to AQ′Bᵀ/n, with Q′ polynomial in (Q/τ, G_A, G_B).
- **Kernel.** ΔW v = −η Σ_j [Q′(Bᵀv/n)]_j a_j. This is an order-0 *linear* kernel whose coefficients are functions of Moments, continuous wherever τ > 0. So it is in 𝒦₀ with D = ∅ if τ̊ > 0 at every Muon step.
- **Necessity.** τ̊ > 0 is necessary in general: the Lean degenerate example has τ̊ = 0 and no limit in probability. ∎

---

## 2. The a.e. outer LLN

**Theorem A (deterministic).** Assume 1 ≤ p ≤ q, μ_n → μ in W_q, c_n → c̊, and ψ ∈ 𝒦_r(μ, c̊) with growth p. Define
- G_n(x) = ∫ψ_n(x; s; c_n) μ_n^{⊗r}(ds), which equals n^{−r}Σ_β ψ_n(x; x_{β₁}, …; c_n) when μ_n is the empirical measure of rows x_β;
- F(x) = ∫ψ_∞(x; s; c̊) μ^{⊗r}(ds);
- N = {x : μ^{⊗r}(D_x) > 0}.

Then:
- **(i)** μ(N) = 0. F is Borel with |F| ≤ C′(1 + |x|)^p, and F is continuous off N.
- **(ii)** G_n(x_n) → F(x) for every x ∉ N and every x_n → x.
- **(iii)** ∫φ(x, G_n(x)) dμ_n → ∫φ(x, F(x)) dμ for every continuous φ with |φ| ≤ C(1 + |x| + |y|)^{q/p}.
- **(iv)** If π_n are couplings of (μ_n, μ̃_n) with π_n → Δ_μ in W_q, then ∫|G_n(x) − F(x̃)|^{q/p} dπ_n → 0.

*Proof.*
- **(i)** Tonelli gives μ(N) = 0. For continuity, take x ∉ N and x_k → x. For s ∉ D_x, (K2) with n = ∞ gives ψ_∞(x_k; s; c̊) → ψ_∞(x; s; c̊). Conclude by dominated convergence.
- **(ii)** Put k_n(s) = ψ_n(x_n; s; c_n). For s ∉ D_x and s_n → s, k_n(s_n) → ψ_∞(x; s; c̊) by (K2). By (T2) and (K1), |k_n| is UI under μ_n^{⊗r}. Apply (T1) with E = D_x^c.
- **(iii)** Put h_n(x) = φ(x, G_n(x)). By (ii), h_n(x_n) → h(x) for x ∉ N. Moreover |h_n| ≤ C″(1 + |x|)^q, which is UI under W_q. Apply (T1).
- **(iv)** Put H_n = |G_n(x) − F(x̃)|^{q/p}. For z ∉ N and (x_n, x̃_n) → (z, z): G_n(x_n) → F(z) by (ii), and F(x̃_n) → F(z) by (i). The set {(z, z) : z ∉ N} has Δ_μ-mass 1, and H_n is UI. Apply (T1). ∎

**Corollary A′ (induction-hypothesis form).** Let x_α be the rows of a program (not i.i.d. at finite n). Assume (1/n)Σ_α δ_{x_α} → μ in W_q in probability, that is, averages of every test of growth ≤ q converge (see S15 in the changes section), and c_n → c̊ in probability. Then
  (1/n)Σ_α φ(x_α, n^{−r}Σ_β ψ_n(x_α; x_β; c_n)) → E φ(Z, F(Z)) in probability.
The coupling form (iv) holds as well.
*Proof.* (T3) plus Thm A, applied pathwise. ∎

Only three things are used:
- the induction hypothesis's empirical-measure convergence;
- the identity "V-statistic = integral against μ̂_n^{⊗r}" (diagonal terms included; U-statistics differ by O(n^{−1}));
- the null-D condition.

**Check** (B = 2 bilinear sign kernel). The predicted limit is ½.

| n | mean | sd |
|---|------|-----|
| 500 | 0.5086 | 0.039 |
| 2000 | 0.5027 | 0.013 |
| 8000 | 0.4985 | 0.0072 |

---

## 3. Master Theorem for 𝒦 with scalar feedback

**Program class.** Gaussian n×n matrices and initial Gaussian rows, with these instructions:
- MatMul: Wx or Wᵀx;
- Nonlin: ψ_n(b_α; θ);
- Moment: (1/n)Σ_α ψ_n(b_α; θ);
- Scalar: s_n(θ);
- Outer: n^{−r}Σ_β ψ_n(b_α; b_β; θ).

Training at a fixed batch by SGD/Adam/sign/Lion/Muon is such a program:
- W_k x = W₀x + Σ_l ΔW_l x;
- ΔW_l x is an Outer (entrywise optimizers) or an order-0 Nonlin with Moment coefficients (Muon);
- loss factors χ are Scalars.

**Limit recursion.**
- MatMul: the population regression of §3.1(a), giving Z = Ẑ + Ż with no derivatives.
- Nonlin: Z ↦ (Z, ψ_∞(Z; θ̊)).
- Moment: θ̊ = Eψ_∞(Z; θ̊).
- Scalar: θ̊ = s_∞(θ̊).
- Outer: Z ↦ (Z, F(Z)).

**Hypotheses.**
- **(NA_𝒦)**: every kernel is in 𝒦(μ_a, θ̊_a) at its instruction a. Scalar maps are continuous at θ̊.
- **(G1) (Tier 1)**: Nonlin and Outer kernels have growth 1; Moment kernels have growth ≤ 2.
- **(MB) (Tier 2)**: for every q, (1/n)Σ_α |b_α|^q = O_P(1) for the executed rows. Kernels may then have any polynomial growth.

**Theorem C.** Under (NA_𝒦) and (G1):
- θ_n → θ̊;
- W₂(μ̂_n, μ_K) → 0;
- (1/n)Σ_α φ(b_α) → Eφ(Z) for every Borel φ that is μ_K-a.e. continuous with |φ| ≤ C(1 + |x|)²;
- (1/n)Σ_α |b_α − b̃_α|² → 0, where b̃ is the frozen ideal program.

All convergences are in probability. Under (NA_𝒦) and (MB), the same holds with W_q for every q and every polynomially bounded test. No rank, pivot or ND hypothesis is used.

*Proof.*
- **Ideal program P̃_n.** Use the same matrices and initial vectors. Freeze scalars at θ̊, replace ψ_n by ψ_∞(·; θ̊), and replace each Outer by the entrywise map F. Then P̃_n is a NETSOR⊤ program with Borel, polynomially bounded nonlinearities (Thm A(i)) and no feedback. §3.1(a) gives convergence of every Borel, polynomially bounded test, to the recursion above. So μ̃_n → μ_a in W_q for all q.
- **Induction hypothesis (H_a).** θ_n → θ̊ and e_n := (1/n)Σ_α |b_α − b̃_α|² → 0. Initially e_n = 0. By (T3), work pathwise on a sub-subsequence.
- **Lemma B.** W₂(π_n, (id, id)_#μ̃_n) ≤ e_n^{½} and W₂((id, id)_#μ̃_n, Δ_μ) = √2 W₂(μ̃_n, μ). So π_n → Δ_μ in W₂. Under (MB) this holds in every W_q.
- **Steps.**
  - MatMul: (1/n)|W(x − x̃)|² ≤ ‖W‖²_op e_n.
  - Nonlin and Outer: Thm A(iv) with exponent 2.
  - Moment: Thm A(iv) with exponent 1, plus §3.1(a) for the Borel test ψ_∞(·; θ̊).
  - Scalar: (K2).
- **Tests.** Thm A(iii) with r = 0. ∎

**Corollary C.1.** For a Tier-1 program, ρ_k(S) → ρ̄_k(S) (deterministic) whenever its denominator's limit is > 0. ρ_k(S) is a ratio of growth-2 averages and V-statistics such as (1/n²)Σ_{ij} Q(γ_ij)². In a Tier-2 program the same holds conditional on (MB).

### 3.1 Where §3.1(d) used Lipschitzness, and the replacement

1. **The ideal program had to be a PL program.** The limit outer functions were required to be Lipschitz (`Fform_pl`, `outerLim_pl`, `jointPL_idealPhi`).
   *Replacement:* the ideal program is frozen, so §3.1(a) applies to Borel F. Neither §3.1(b) nor §3.1(c) applies to F. For example, F(r) = √(2/π)⟨χ∘r, C_{·ξ}⟩/|χ∘r|_C jumps at r = 0.
2. **Executed → ideal transfer of outer rows** used `Regular`/`OuterLipT` (`adam_lipT`, `elementwise_form_regular`, which need ε > 0).
   *Replacement:* Thm A(iv).
3. **Uniform conditional LLN** (`unif_lln`, which needs PLn kernels).
   *Replacement:* Thm A(ii), continuous convergence at a.e. x.

Also, `adS_plip` (needs ε > 0) is replaced by Prop 1.4(a).

### 3.2 How §3.1(b) and §3.1(c) sit inside

- §3.1(c) is the case D = ∅.
- §3.1(b)'s kernels are in 𝒦 by Lemma 1.3, with D the kink sets. These are null under KinksOK.
- `LocReg` and `stabAlong_heav_expr` are the order-0 case of Thm A(iv).

### 3.3 Decisions, coverage and hypotheses

- **ND: not needed.** Ż is a population regression (an L² projection). ND enters only through NA certificates, as positivity of the pivots that are used (§5).
- **Rank stability: not needed** in Tier 1. It can only enter Tier 2 through (MB).
- **Tier 1 covers:**
  - all optimizer update kernels (bounded × linear);
  - relu, relu′ ⊙ (·), Lipschitz φ;
  - RMSNorm/LayerNorm normalisation (x / rms, where rms is a Scalar);
  - **norm gains trained by Adam/sign/Lion**: g_i = g₀ − ηΣ_l Q(·) is a bounded order-0 kernel, so g ⊙ x̂ has growth 1;
  - attention with fixed positions (scores and softmax are Moments/Scalars, outputs are linear in the values);
  - residual adds, means, and ρ_k(S) built from these.
- **Tier 2 (conditional on (MB)) covers:**
  - products of two vectors (gates, GLU);
  - polynomial φ of degree ≥ 2;
  - **SGD-trained norm gains**: the gain update χ·dy ⊙ x̂ has growth 2, so g ⊙ x̂ has growth ≥ 2.

| Hypothesis | Status |
|---|---|
| (K2) a.e. continuity | necessary (Ex 2.4; the two-step example; Ex 6.4, 6.5) |
| (K2) continuity in scalars | necessary (Muon with τ̊ = 0) |
| (K1) | necessary (Prop 1.4(a) under the conditional-law condition) |
| Nullness of D | necessary (Ex 6.5, order 0). An order-≥1 example separating the product law from other couplings is not given. The product law is the law under which the outer sum is evaluated. |
| (G1) | Defines Tier 1. Extending beyond it needs (MB). |
| (MB) | Not known to be necessary. Removing it is **OPEN**: `momBdd_xO`'s clipping needs Lipschitz registers, and ‖We‖_q is not controlled by ‖e‖₂. |
| H_ε | Only ε̃_n → ε̃ ∈ [0, ∞] per tensor is needed. NA is needed only at ε̃ = 0. |

**§3.4 survival.**
- Ex 2.4, the two-step example (§6) and the degenerate ε = 0 examples violate (K2).
- Ex 6.2 Adam (zero numerator at v > 0) lies inside 𝒦 and has limit 0.
- Ex 6.2 Lion violates (K2) (class ii).
- The SGD/relu examples lie inside 𝒦.

---

## 4. Closure

**Theorem 4.1.**
- F is Borel, of growth p, and continuous off N.
- μ(N) = 0 ⇔ μ^{⊗(1+r)}(D) = 0.
- So F ∈ 𝒦₀ with D_F = N.
- For a later kernel ψ′ ∈ 𝒦(μ′) with μ′ = (id, F)_#μ, the map x ↦ ψ′(x, F(x)) is continuous off N ∪ {(x, F(x)) ∈ D_{ψ′}}, which is null.

So NA is checked instruction by instruction on the limit law.
*Proof.* Thm A(i) and Tonelli. ∎

**Ex 4.2 (the closed-set form fails).** Take D = ∪_k({q_k} × [0, 2^{−k}]) ∪ (ℝ × {0}), with {q_k} an enumeration of ℚ, μ = N(0, 1) and ψ = 1_D.
- D is closed and μ⊗μ-null, and ψ is continuous off D.
- F(q_k) = μ[0, 2^{−k}] > 0, and F = 0 off ℚ.
- So disc F = ℚ, which is dense and null.

---

## 5. Checkable NA

NA for an optimizer map means ν({κ̊ ∈ E} \ S) = 0, where ν is the product law of the independent row copies.

**Lemma 5.1 (fresh pivot).** Let Z^g = P + Lξ, with ξ ⊥ past and L > 0 (`NonSmooth/NoAtom.lean`). If κ̊ = A Z^g + B with A and B functions of the past and of the other copies, then P(κ̊ = 0) = P(A = 0 = B).
*Proof.* Conditionally Gaussian. ∎

**Lemma 5.2 (bilinear forms).** Let R and S be independent finite mixtures, R ~ Σ_b p_b ρ_b and S ~ Σ_a q_a σ_a. Each ρ_b is absolutely continuous on a linear subspace V_b, and each σ_a on U_a; V = {0} is allowed. Then
  P(RᵀMS = 0) = Σ_{a,b} p_b q_a 1[P_{V_b} M P_{U_a} = 0].
*Proof.* A nonzero polynomial on V_b × U_a has a null zero set. ∎

**Scope (S11).** The rows must be piecewise-linear functions of Gaussians: linear layers, relu, relu′ ⊙ (Gaussian). A linear image of a Gaussian restricted to an open polyhedral cell is absolutely continuous on a subspace. Rows of smooth nonlinear φ on a rank-deficient batch (e.g. h₂ = 2h₁, so s = φ(h) lies on a curve) are not of this form, and need Lemma 5.3. Hidden forward columns φ(h) are Gaussian only for linear φ.

**Applications at step 0.** The argument is γ̊ = Rᵀ diag(χ̊) S. Under the product law, R (outer copy) and S (summed copy) are independent even when r and s are correlated within a row.

- **Gaussian rows.** P(γ̊ = 0) ∈ {0, 1}, and P(γ̊ = 0) = 0 ⇔ Σ_R^½ diag(χ̊) Σ_S^½ ≠ 0, singular covariances allowed. This is A1's condition, for any batch. With tied inputs (ξ₁ = ξ₂) it becomes χ̊₁ + χ̊₂ ≠ 0.
- **relu layers (corrected, M1).** Take R = relu′(H) ⊙ X and S = relu(H′).
  - *Face pairs.* On a face pair (B, A), B the backward active set and A the forward active set, both open cells, the executed argument is *exactly* γ_n = Σ_{u∈A∩B} χ_{n,u} r_u s_u on a neighbourhood, for every n and c.
  - *Structural pairs.* The pair is structural (in S) iff A ∩ B ∩ {u : χ_u not structurally 0} = ∅. For example, B = {1}, A = {2} has mass 1/16 at B = 2 with independent coordinates, and is structural.
  - *Non-structural pairs.* If A ∩ B ≠ ∅, γ_n is a nonconstant polynomial near points where γ̊ = 0, so the pair is not in S unless the relevant χ vanish structurally.
  - **Corrected criterion:** NA ⇔ P_{V_B} diag(χ̊) P_{U_A} ≠ 0 for every face pair of positive mass with A ∩ B ∩ {χ not structurally 0} ≠ ∅. Here V_B ⊆ span{e_u : u ∈ B} and U_A ⊆ span{e_u : u ∈ A} are the supports, so the operator only involves u ∈ A ∩ B.
- **Adam history.** Here E = {γ_l = 0 ∀ l ∈ supp b}, so on a cell it suffices that *one* step's form has a null zero set there.
  - *Sufficient condition:* β₂ ∈ (0, 1), and the step-0 corrected criterion holds on every non-structural step-0 face pair. This gives NA on those cells at every later step.
  - Cells that become active later need that step's argument. After step 0 the rows contain outer outputs, whose laws are not of Lemma 5.2's form, so only Lemma 5.3 applies there, when its hypotheses hold.
  - `Adam/FrzNull.lean` is the companion no-atom fact for preactivations.
- **Sign descent** has no memory, so each step's own form must satisfy the criterion. Beyond step 0 this needs Lemma 5.3.
- **Lion.** At step 1, the stacked step-0/step-1 Gaussian-or-piecewise-linear rows with M = diag(λ_l χ̊^{(l)}_u) satisfy the criterion. This is a **sufficient** condition (S10). At later steps, use Lemma 5.3. Ex 6.2 is a case where M restricted to the supports vanishes.
- **Muon**: τ̊ > 0.

**Lemma 5.3 (piecewise analytic along a fresh line, corrected S12).** Let ξ_j have positive pivot. Suppose that for a.e. ξ_{−j}, ℝ is covered, up to a countable set, by a **countable locally finite** family of open intervals. On each interval the section t ↦ κ̊(ξ_{−j}, t) is real-analytic and either not ≡ 0, or ≡ 0 with the interval inside S. Then ν(κ̊ = 0, non-structural) = 0.
*Proof.* Each section's zero set is countable. Conclude by Fubini (`stdPi_null_of_sections`). ∎

The hypotheses hold for compositions of analytic φ, cells of steps, polynomial arguments, and outer functions analytic on cells. An example is the Gaussian-column F of Thm 4.1 (P448), analytic off its cone.

**OPEN:** analyticity on cells of a general later-step F (the obstacle in T1(c)).

---

## 6. Where NA fails

Reduce to E a linear subspace and project, so E = {0}. A map Q is **two-sided** if Q(v) ≠ Q(0) for every v ∉ E. Sign, Q₀ and Lion are two-sided; heav is not.

**Theorem 6.1 (finite-coefficient dichotomy; scoped per S5a).**
*Assumptions.*
- Open cells U_A cover supp ν up to a null set.
- On each cell, κ_n = Σ_k a_{A,k}(n, c) m_{A,k}(w), with fixed Borel m and coefficients continuous at (∞, c̊).
- **(I)**: Σ_k b_k m_{A,k} = 0 on a ν-positive subset of U_A only if b = 0.

*Conclusion, for two-sided Q.* (K2) fails with the naive limit kernel Q∘κ̊ iff some cell of positive mass has ā_A = 0 and a_A(n, c) ≠ 0 at (n, c) arbitrarily close to (∞, c̊).
*For one-sided Q (heav).* Replace the second condition by "Q∘κ_n is not eventually locally constant". Example: κ_n = −a(n)m with a(n), m > 0 is in S.

*Proof.*
- If ā_A ≠ 0, (I) gives a null zero set.
- If ā_A = 0 and a_A ≠ 0 nearby, then for two-sided Q, Q(κ_n) ≠ Q(0) = ψ_∞ at points of a ν-positive set of nearby w. Two-sidedness forbids local constancy at the value Q(0). ∎

Under (I), (K2)-failures are derived coefficients with zero limit:
- **(i) A program scalar.**
  - Ex 2.4.
  - The Lean two-step example (corrected S4). There errorAt(z) = z²(z − m) has a double zero at the init logit 0 and a simple zero at the first trained centre. So χ₀ ~ n^{−1} with a deterministic sign and χ₁ ~ n^{−½}·Gaussian (`relative_first_error`: χ₀/χ₁ → 0). *Both* history scalars vanish. With β₂ > 0 a single vanishing one would leave v > 0, consistent with E = {all γ_l = 0}.
  - Degenerate ε = 0 (χ̊₀ = 0).
  - Muon with τ̊ = 0.
- **(ii) A cancellation of nonzero program scalars.**
  - Lion Ex 6.2 type: the coefficient β₁(1 − β₂)χ₀ + (1 − β₁)χ₁(η) vanishes at a tuned η.
  - Batch cancellation: tied inputs with χ̊₁ + χ̊₂ = 0.

**Proposition 6.2 (harmless failures: renormalisation by 0-homogeneity; S5b).** Suppose Q is 0-homogeneous in its whole argument, and κ_n = Σ_k a_k(n, c) m_k with one global coefficient vector a (the Adam history included, since Q₀ is jointly 0-homogeneous over the history). Assume:
- P(a(n, c_n) = 0) → 0;
- â_n := a(n, c_n)/|a(n, c_n)| → â in probability, with â deterministic;
- the renormalised kernel Q(Σ_k â_k m_k) satisfies (K2), with the scalar â.

Then Q(κ_n) = Q(Σ_k â_{n,k} m_k) exactly on {a ≠ 0}. So Thm C applies to the rewritten program and the limit is **deterministic**.
*Proof.* This is an exact identity at finite n on an event of probability → 1. Then apply Thm C. ∎

So a (K2)-failure is *harmful* (can produce a random limit) only if the direction of the vanishing coefficient vector has no deterministic limit, or if the renormalised argument itself fails NA.
- **Step 0 of the two-step example.** sign(χ₀) is eventually deterministic, so it is harmless and the first logit converges.
- **Step 1.** â_n = (χ₀, χ₁)/|·| → (0, ±1) with a *random* sign. This is harmful, and the result is the two-point law.
- **Lesson for T1(b).** The minimal extra data include the **relative vanishing rates and directions** of the history scalars (here n^{−1} vs n^{−½}), not just one joint √n fluctuation.
- "Harmful ⇒ random limit" is not claimed in general: a symmetry (Thm 3.11(a)) can make a random direction yield a deterministic limit.

**Proposition 6.3 (dead-relu atoms are structural).** On {h < 0} the executed argument is exactly 0 nearby for every n and c, so these atoms are never failures. Check, with Z^y carrying an atom of mass ½ at 0:

| test | limit | n = 500 | n = 2000 | n = 8000 |
|------|-------|---------|----------|----------|
| (1/n)Σ y_α d_α | 1/π = 0.3183 | 0.3149 | 0.3177 | 0.3176 |
| (1/n)Σ sign(y_α) d_α | 0.3989 | 0.3947 | 0.3985 | 0.3998 |

Without (I), there are failures with no scalar argument, in NE⊗OR⊤ programs.

**Ex 6.4 (class (iv): a vector argument with zero limit).** Let r, s₁, s₂ be initial vectors with i.i.d. N(0, 1) rows. The program is:
- y_α = (1/n)Σ_β sign(r_α + s_{1β}) s_{2β}, a 𝒦 kernel with D = {r + s₁ = 0};
- z = sign(y);
- θ = (1/n)Σ_α z_α r_α.

Here F ≡ 0.

**Ex 6.5 (class (iii): a non-structural atom of a live vector).** Take y′ = y + 1[|r| > 1] r and θ′ = (1/n)Σ_α sign(y′_α) cos r_α. Then Z^{y′} = R·1[|R| > 1] is live, with an atom at 0 of mass ≈ 0.683.

**Proposition 6.6 (random limits, proved; S8).** θ_n ⇒ T(G) and θ′_n ⇒ T′(G), where
- G is the centred Gaussian process on ℝ with covariance ρ(r, r′) = 1 − 2|Φ(r) − Φ(r′)|;
- T(g) = ∫ sign(g(r)) r φ(r) dr;
- T′(g) = ∫_{|r|≤1} sign(g(r)) cos(r) φ(r) dr.

Both limits are nondegenerate: Var T(G) ≥ 4/(π²√3) ≈ 0.234 (sd ≥ 0.484) and Var T′(G) ≥ 0.127 (sd ≥ 0.356). Neither θ_n nor θ′_n converges in probability to any constant. Under the nested coupling (one infinite i.i.d. array) they do not converge in probability to any random variable.

*Proof.*
1. **Donsker.** Write G_n(r) := n^{−½}Σ_β f_r(s_{1β}, s_{2β}), with f_r = sign(r + s₁)s₂. Then E f_r = 0. For r < r′, |f_r − f_{r′}| ≤ 2|s₂| 1[s₁ ∈ (−r′, −r]], whose L² norm is 2P(S₁ ∈ (−r′, −r])^{½}. So N_[](ε) = O(ε^{−2}) and the bracketing integral is finite. Hence G_n ⇒ G in ℓ^∞(ℝ) (van der Vaart 1998, Thm 19.5), with Cov = E[sign(r+S)sign(r′+S)] = 1 − 2|Φ(r) − Φ(r′)|. G has ρ-continuous paths.
2. **Reduction.** y_α = n^{−½}G_n(r_α), and G_n does not involve the vector r, which is independent of (s₁, s₂). Conditional on (s₁, s₂), the r_α are i.i.d. N(0, 1), so E[(θ_n − T(G_n))² | s] ≤ E R²/n = 1/n.
   For Ex 6.5: ‖G_n‖_∞ = O_P(1), so for |r| > 1 we have sign(y′) = sign(r) for all r once n^{−½}‖G_n‖_∞ < 1. Hence θ′_n = T′(G_n) + ∫_{|r|>1} sign(r) cos(r) φ(r) dr + o_P(1), and the middle term is 0 by symmetry.
3. **Continuous mapping.** T is continuous at every g with Leb{g = 0} = 0, by dominated convergence. E Leb{G = 0} = ∫P(G(r) = 0) dr = 0, since Var G(r) = 1. So T(G_n) ⇒ T(G) (van der Vaart–Wellner Thm 1.3.6), and likewise for T′.
4. **Variance bound.** E[sign G(r) sign G(r′)] = (2/π) arcsin ρ(r, r′). Expand arcsin x = Σ_{m odd} c_m x^m, with c_m > 0 and c₁ = 1. Each ρ^m is positive semidefinite (Schur). Hence Var T(G) ≥ (2/π)E_S[J(S)²], with J(S) = ∫rφ(r) sign(r + S) dr = 2φ(S). So Var T(G) ≥ (2/π)·4E[φ(S)²] = 4/(π²√3).
   For T′: J′(S) = ∫_{−1}^{1} cos r φ(r) sign(r + S) dr equals ∫_{−1}^{1} cos·φ = 0.588 for S > 1. Numerically (2/π)E J′² = 0.127. The referee's numerical limit sds, 0.5237 and 0.3853, respect these bounds.
5. **No limit in probability.** With an infinite i.i.d. array, G_{2n} = (G_n + G″_n)/√2, where G″_n comes from rows n+1, …, 2n and is independent of G_n. So (θ_n, θ_{2n}) ⇒ (T(G), T(H)) with H = (G + G′)/√2 and G′ an independent copy. Convergence in probability would force T(G) = T(H) a.s., hence E T(G)T(H) = E T(G)². But corr(G(r), H(r′)) = ρ/√2, so
   E T(G)² − E T(G)T(H) = (2/π)Σ_m c_m (1 − 2^{−m/2}) ∫∫ g g′ ρ^m ≥ (2/π)(1 − 2^{−½}) E J² > 0,
   with g(r) = rφ(r) (resp. cos r φ(r) 1[|r| ≤ 1]). This is a contradiction. T is bounded, so all moments exist. ∎

Measured θ over 20 seeds (Ex 6.4, Ex 6.5); the referee's runs at n ≤ 16000 agree:

| n | Ex 6.4 mean | Ex 6.4 sd | Ex 6.5 mean | Ex 6.5 sd |
|---|---|---|---|---|
| 500 | 0.108 | 0.52 | 0.045 | 0.32 |
| 2000 | 0.136 | 0.50 | 0.018 | 0.44 |
| 8000 | 0.040 | 0.53 | 0.105 | 0.29 |

**Scope (S7).** The refutation holds for NE⊗OR⊤ programs. A training instance is **not exhibited**, and the earlier "ΔW·x(ξ), ξ ⊥ ξ_u" instance is withdrawn. Its independence claim fails once the input layer is trained by a sign-type optimizer (N2 mechanism), and no map takes that vector alone as its argument.
- *Heuristic (sketch, not proved):* the obvious candidate is a zero-initialised hidden matrix W₂ with odd φ and φ(0) = 0, read through relu′ at the next step. At step 1, h2 ≡ 0, so the backward rows dh2_u ∝ χ_u·(one common vector). Then G₂ has rank one, sign(G₂) factorises, and ΔW₂x(ξ) is a common vector times one CLT-scale scalar. That is class (i), not (iv).
- Whether a training program realises classes (iii)/(iv) is **OPEN**.

**Classification (with status).**
- *PROVED:* under (I), for two-sided maps, (K2)-failures are exactly the zero-limit derived coefficients (classes i, ii), and they are harmless when the coefficient direction has a deterministic limit (Prop 6.2).
- *PROVED:* dead-relu atoms are never failures.
- *PROVED by example, without (I):* failures with no scalar argument exist (Ex 6.4, 6.5).
- *Heuristic (S6):*
  - Beyond (I), the vanishing object is a nonzero combination of base vectors (y, or e.g. y − r when F(r) = r on a cell), not necessarily a single one.
  - Its fluctuation is "an infinite-rank Gaussian process (finite rank iff the kernel has finite rank in the summed row)". This is proved only at init with i.i.d. rows (Prop 6.6). For trained programs it rests on the open trained-program CLT (§3.1(f)).

---

## 7. Lean 4 + Mathlib lemmas (revised S13)

**L0 (new, the main piece).** A frozen master theorem for programs with Outer instructions and Borel kernels. The program type must carry Outer instructions, and the frozen limit rows must obey the LLN for Borel, polynomially bounded tests. This generalises `frozen_close` / `netsorPW_master_frozen`, which are stated for NETSOR⊤⁺ programs with `pwFun` nonlinearities, have no Outer instruction, and whose frozen LLN is `lln_frozen_expr`.

Its ingredients:
- a bridge from the ideal program (Outer ↦ entrywise F) to the G-var program of `netsor_measurable_master_rate` (hypotheses: `Measurable` + `PolyBounded` only);
- the executed → ideal mean-square closeness induction, with MatMul by operator norm and the other steps by L4 / L5.

**Lemmas:**
1. **L1 `KClass`** (Def 1.1), or its envelope form `LocRegJ`: `LocReg` with row perturbations. Use the u.s.c. oscillation envelopes u_j, together with limsup_n ∫u_j dμ_n ≤ ∫u_j dμ (via `limsup_measure_closed_le_of_tendsto` and UI).
2. **L2 `lawConv_aecont`**: `LawConv` implies convergence of averages of a.e.-continuous, polynomially bounded tests.
3. **L3 `lawConv_vstat_ae`**: V-statistics of `KClass` kernels converge (generalises `Vstat.lean`).
4. **L4 `stabAlong_of_KClass`**: Thm A(iv) with r = 0.
5. **L5 `avgStabAlong_outer_KClass`**: Thm A(iv); replaces `OuterLipT` / `unif_lln`.
6. **L6 `frozen_good_borel`**: an instance of L0 via `netsor_measurable_master_rate`, once L7 holds.
7. **L7 `outerLim_contAt_of_null_slice`**, plus measurability and polynomial boundedness of `outerLim`.
8. **L8 `KClass.comp`** (Lemma 1.3), including the structural set S.
9. **L9 instances**: `adam_eps_KClass` (per-tensor ε̃), `sign_KClass`, `lion_KClass`, `muon_coeff_contAt`.
10. **L10 NA certificates**:
    - `bilinear_noatom_faces`, with the corrected structural rule: the face pair is structural iff A ∩ B = ∅. It needs a small "zero set of a nonzero polynomial on a subspace is null" lemma.
    - `stdPi_zero_null_of_affine` (exists).
    - `analytic_section_null`, with locally finite intervals, via `AnalyticOnNhd.preimage_zero_mem_codiscrete`.
11. **L11 `momBdd_KClass`**: (MB). **OPEN.**

L0 is the substantial new formal development. L1–L10 are cleanly formalisable as stated.

---

## 8. Next steps

- Prove or refute (MB) for 𝒦-programs (gates under Adam).
- Establish analyticity of later-step outer functions on cells.
- For T1(b): the extra data must include the directions of vanishing coefficient vectors (Prop 6.2) and, outside (I), Gaussian-process fluctuations (Prop 6.6).
- Find a training-program instance of classes (iii)/(iv), or prove there is none.

---

## Changes after referee

- **M1 (accepted).** Corrected the relu face-pair rule: a pair is structural iff the active sets are disjoint (restricted to χ not structurally 0). The NA criterion is restated over positive-mass pairs with A ∩ B ≠ ∅. The Adam and Lion bullets inherit the correction.
- **S1 (accepted).** The (K1)-necessity example now requires a conditional law of the history numerator that is not concentrated at 0 near γ_t = 0. It also states that the theorem itself fails: the average grows like log(1/ε̃_n), or log n at ε = 0.
- **S2 (accepted).** (MB) is relabelled "not known to be necessary; removal OPEN".
- **S3 (accepted).** Verdict 3 and §3.3 now separate Tier 1 from Tier 2. Adam-family norm gains are Tier 1; SGD gains, gates, GLU and polynomial φ are Tier 2.
- **S4 (accepted).** The two-step example has χ̊₀ = χ̊₁ = 0, with rates n^{−1} vs n^{−½}. Added the relative-rate lesson for T1(b).
- **S5 (accepted).** Thm 6.1 is restricted to two-sided maps. Added Prop 6.2 (renormalisation): (K2)-failure with a deterministic coefficient direction is harmless, so NA failure is not the same as a random limit.
- **S6 (accepted).** The classification beyond (I) and the fluctuation-rank claims are marked heuristic.
- **S7 (accepted).** Verdict 6 is scoped to NE⊗OR⊤ programs. The training instance is withdrawn. Added a heuristic for why zero-init candidates are class (i). For training programs the question is OPEN.
- **S8 (accepted).** Prop 6.6 proves weak convergence to the nondegenerate T(G), with explicit variance lower bounds (sd ≥ 0.484 and ≥ 0.356, consistent with the referee's 0.5237 and 0.3853). It also proves no limit in probability, even under the nested coupling.
- **S9 (accepted).** Dropped "product" from the necessity claim; Ex 6.5 shows only that nullness of D is necessary.
- **S10 (accepted).** The Lion and later-step Adam statements are now sufficient conditions.
- **S11 (accepted).** Scoped Lemma 5.2 to piecewise-linear functions of Gaussians; noted the curve case and that hidden forward columns are non-Gaussian.
- **S12 (accepted).** Lemma 5.3 now uses countable locally finite interval families.
- **S13 (accepted).** Added L0, a new frozen master theorem with Outer instructions and Borel kernels.
- **S14 (accepted).** ε̃ is defined per tensor by its own gradient-entry scale.
- **S15 (partly disagree).** The repository's "PL of degree p" means growth p + 1, so "degree < q" already includes |x|^q (degree q − 1). The text now says "growth ≤ q" to avoid the ambiguity. Accepted that Tier 1 uses the W₂ metric in (T3) (Q = 2).
