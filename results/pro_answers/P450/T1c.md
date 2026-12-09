# P450 T1(c) and §6.2: (LA) for scale-invariant optimizers

> **Status note.** Some verdicts here are superseded by later P450 parts; `../P450.md` (§1 verdicts, §9 cross-check) is authoritative.

Scope: T1(c) items 1–4 and deliverable §6.2. Revised after the referee (changes listed at the end). Black boxes: (A) = T1(a) Thm C; (B) = only the PROVED replacements in T1(b) (Thms 2.1, 2.2, 3.4, 4.2, 5.1–5.3), never the "stable ξ ⇒ F(ξ)" form, which T1(b) leaves OPEN. Exact forms in §1.
Numerics: scripts in `scripts/t1c/`. Every number below was computed, not predicted.

**Scope inherited from T1(a) (applies to every PROVED verdict below).** T1(a)'s Thm C proves (A) in Tier 1 only (G1): Nonlin / Outer kernels of linear growth, Moment kernels of growth ≤ 2. That covers globally Lipschitz φ (relu, leaky relu, GELU, SiLU, tanh), RMSNorm / LayerNorm, attention over fixed positions, residual adds, means, every bounded optimizer kernel (sign, Adam, Lion, Muon) times a linear factor, and norm gains trained by sign / Adam / Lion. Products of two vectors (gates, GLU), polynomial φ of degree ≥ 2 and SGD-trained norm gains are Tier 2: every claim about them is **conditional on (MB)**, which is OPEN (T1a §3.3). The same holds for T1(b)'s results cited here.

## 0. Verdicts

| # | Claim | Verdict |
|---|---|---|
| 1 | Thm 3.5 (small η) for sign / Adam / Lion | **PROVED** in Tier 1 (products and polynomial φ conditional on (MB)), for Adam with β₂ > 0 unless β₁ = 0 (necessary, T1a Prop 1.4(a)). Sequential form: ρ_k(S)(t_nη̂) → ρ̄_* for every t_n ↓ 0. ρ̄_* is an explicit init-limit expectation, independent of k ≥ 2, β₁, β₂ and ε. NA at η = 0 reduces to a checkable NA₀ at init, with dead relu rows as structural zeros. NA₀(iii) excludes every scalar with zero-limit init gradient upstream of S (all H_sym gates / logits); the extension there (a finite mixture over T1b Thm 2.1 regimes) is a sketch. (LA) on (0, t₀(k)) is **PROVED** under NA at the trained points; without it only a δ-uniform form follows, and §2.5 shows the sequential statement cannot give more. Side result: **Thm 4.1's P = 1 formula needs a factor P(Z^{x_u} ≠ 0)^{−½}** when the column law has an atom (relu features); it changes the constant only, never a zero / nonzero verdict. |
| 2 | Cells for Adam / sign / Lion | **PROVED** in Tier 1: ΔW·x, ΔWᵀ·dz, relu change, residual adds (k_S = 2, deterministic, small η), the final-norm projection ⟨y, dy⟩ under H_sym (k_S = 2 via a **descent identity**, as a statement about ρ̄_k(t)), and first-order vanishing of mean-type sums at every k. Vector gates / products: same, **conditional on (MB)**. **W₀·Δx_built: the earlier "k_S = ∞" is withdrawn** (vacuous for square W₀; the engine reads the built part with the coherent gain); built-share liveness for fan_in > fan_out is **OPEN** (sketch only). Scalar gates / logits under H_sym: **PROVED** in law at k = 2 (T1b Thm 2.2). **REFUTED**: "(LA) at every k ≥ k_S" for them: with S = ⟨Δy, u − ū⟩ and a trained zero-init bias, (LA) fails at k = 3 with probability ½ for sign and Lion on an open interval of t (t < 0.766 and 0.940 < t < 7.55; on (0.766, 0.940) ρ₃ → 0 with probability 1), and for Adam on the curve β₂ = β₁(2 + β₁). Replacement: check (LA) per k from the regime law; the good steps form a set K_S, not a half-line. Attention score change: **PROVED** in law at k = 2 (T1b Thm 3.4 + 2.2); k ≥ 3 is a sketch (OPEN). k_S = 3 for mean-type sums: **OPEN**. |
| 3 | Analytic dichotomy | **PROVED** for the piecewise-affine class in Tier 1 (Thm 3.3), under generic NA: a step argument whose limit vanishes identically on a component must be an exact structural zero read identically (necessary: Ex 2.4 lies in the class and violates it). PA programs with polynomial φ: conditional on (MB). For sign-type optimizers PA means B = 1 sign descent, or Adam / Lion at k = 2, B = 1. Certificates of the form E[F(Gaussian)] with the constants entering only the law (C1 / C2 formulas, Thm 4.1, A1) are analytic (Lemma G); the general tangent program is a sketch. **REFUTED** (CE-3a, every optimizer including SGD): "(LA) at every k ≥ k_S with j₀ computed on the factors"; CE-3a does not refute the per-component dichotomy (its zero is an exact structural zero of the sum). **REFUTED** (CE-3b): my candidate sufficient condition "nondegenerate step arguments ⇒ analytic"; CE-3b is consistent with the dichotomy and shows the degree-≤1 rule is needed for pointwise analyticity. **OPEN**: curved discontinuity boundaries (Adam / Lion beyond step 1, B > 1 sign with non-Gaussian columns, gated nets). T1a conjecture (relu, SGD): weak form **PROVED** under generic NA (analytic off a closed countable null set of finite Cantor–Bendixson rank); discreteness **OPEN**; non-analytic points in (0, ∞) exist. |
| 4 | Certificate | **PROVED**: level 0 (ρ̄_* ≠ 0) and level 1 (c₁ ≠ 0, kink-free backward path; a statement about ρ̄_k(t), not sequential). In-law cells at k = 2: Var ξ > 0 plus the descent identity. Level 2 (flip-surface terms) and in-law cells at k ≥ 3: **OPEN**. |
| 5 | §6.2 table | §6. Thm E item 1 (in-law limits) is restricted to T1b Thm 2.1 / 2.2 cases. |

## 1. Setting, notation, and the exact forms of (A), (B) used

Fixed batch of B inputs. Trained tensors p ∈ 𝒯 (n×n, n×d, vectors, scalars). Optimizer per tensor: O_p ∈ {sign, Adam(β₁, β₂), Lion(β₁, β₂)} with β₁, β₂ ∈ [0,1), and for Adam **β₂ > 0 unless β₁ = 0**. That condition is necessary: it is T1a Prop 1.4(a)'s supp a ⊆ supp b, i.e. (K1). With β₂ = 0 < β₁ a row whose gradient dies, history (g, 0), reads a₁g/ε_n, which is unbounded, and Lemma 1.1's bound Σa_l/√b_l is infinite. Learning rates are η_p = t·η̂_p (η̂ fixed, t > 0), in the engine's parametrisation (H-scale: every program vector is O(1) after rescaling).

Step m (m = 1, 2, …) reads θ_{m−1} and writes θ_m = θ_{m−1} − tη̂U^{(m)}. A statistic S "at step k" reads θ_{k−1}. Gradient kernels: G^{(m)}_{ij} = Σ_u χ^{(m)}_u r^{(m)}_{u,i} s^{(m)}_{u,j}. Init limits: χ̊_u, G₀ := G^{(1)} limit. r = rows (backward), s = columns (forward).

**Bias correction.** Standard Adam at step m (1-based, history g₁..g_m): a_l = (1−β₁)β₁^{m−l}/(1−β₁^m), b_l = (1−β₂)β₂^{m−l}/(1−β₂^m), so Σa_l = Σb_l = 1. Read literally, the prompt's §2.2 formula (history g₀..g_t, normaliser 1−β^t) does not give weights summing to 1: T1b verdict 5(ii) evaluates it as a₁ = b₁ = 1 at t = 1, and it is undefined at t = 0. T1b and this note both use the standard correction 1 − β^m, m the number of gradients seen (torch). Nothing below depends on it beyond positive constants (Lemma 1.1).

**(A), parametric form used.** The program may contain input scalars c_n → c̊ in probability. Kernels ψ_n(row; rows; c) converge, as (n, c) → (∞, c̊), locally uniformly off a closed set D, null under the limit law at c̊ after the map is written as a function of the atomless program variables it composes. Growth: Tier 1 (G1) — Nonlin / Outer kernels of linear growth, Moment kernels of growth ≤ 2, uniformly for c near c̊; beyond that, (MB). Then every scalar converges in probability to the recursion's value at c̊ (with Q₀ in place of Q_{ε_n}).

This is T1a Def 1.1 ((K2) is joint continuity at (∞, x, s, c̊)) with Thm C, which allows Scalar instructions s_n → s_∞; so a deterministic t_n → 0 is admissible and Thm C delivers the sequential convergence at c̊ = (t = 0) within Tier 1, given NA of the t = 0 law. Thm C uses no rank, pivot or ND hypothesis; ND would in any case fail at t = 0, where the step-m copies of init variables coincide.

**(B).** T1b shows the task's form ("stable √n-limit ξ, no atom on the discontinuity set ⇒ F(ξ)") is OPEN for programs. I use only:
- **T1b Thm 2.1** (finite regimes): a degenerate read that depends on its scalars through a finite regime variable E_n, each regime program satisfying (A); then Θ_n − F(E_n) → 0.
- **T1b Thm 2.2** (Gaussian split): degenerate scalars exactly (1/n)YᵀR, R a Gaussian init tensor, Y computed without R, Gram limit K ≻ 0, NA of the blown-up program at a.e. z; then (Θ_n, ξ_n) ⇒ (F(ξ), ξ), R may be read anywhere else.
- **T1b Thm 3.4** (A1 at step 1, must-fix 7 closed), **Thm 4.2** (scalar-read Gaussian factor, every step), **Thm 5.1** (other attention layers, own update only), **Prop 5.2** (Adam β₁ ∈ (0,1), step 2), **Lion**, **Thm 5.3** (Muon, τ* = 0 from a degenerate core).

All of these inherit T1(a)'s Tier-1 scope. Vector-level failures (T1a classes iii/iv) are covered by none of them.

## 2. Item 1: Thm 3.5 for sign / Adam / Lion

### 2.1 Statement

**The statistic S.** S is a contraction at step k of two factors F₁, F₂ (scalar type: Σ_i F₁F₂; matrix-vector type: Σ_i A_{ji}b_i). Each factor is one of:
- *full*: a forward or backward program vector at θ_{k−1};
- *forward trained part*: Δ_kY := Y(θ_{k−1}) − Y(θ₀) of a forward vector Y (any composition of matmuls, entrywise φ, residual adds, RMSNorm/LayerNorm, attention over fixed positions, fixed-P means, depth softmax, norm gains trained by sign / Adam / Lion; products of two vectors only conditional on (MB));
- *matrix trained part*: ΔW_{k−1} = W_{k−1} − W₀.

**Hypotheses.**
- (A) as in §1.
- H_ε at the training scale.
- **NA₀** (NA at init, composed form):
  - (i) Every kink or step argument at θ₀ (relu′, kinks of φ, the forward kinks) has an atomless limit, or is an exact structural zero read identically. φ must be globally Lipschitz (Tier 1; locally Lipschitz with polynomially bounded local constant conditional on (MB)) and C¹ off a closed set N_φ (relu: N_φ = {0}).
  - (ii) For each trained tensor, write G₀(r,s) = Σ_u χ̊_u ι_u(r) w_u(r) κ_u(s) σ_u(s). Here ι, κ ∈ {0,1} are products of indicators 1[h > 0] of atomless variables (for example relu′ and the relu of the column), and w, σ are continuous in atomless variables. Let A(r,s) := {u : ι_uκ_u = 1}. Require P(A ≠ ∅, Σ_{u∈A} χ̊_u w_u σ_u = 0) = 0.
  - (iii) Scalar-parameter gradients have nonzero limits ḡ_p, and normaliser energies have positive limits. This excludes every model with a scalar of zero-limit init gradient upstream of S: under H_sym, every scalar gate, depth logit and router logit (L1). Theorem 1 says nothing there; see the extension in §2.3.
- **(L) liveness.** Every trained tensor entering S has a live init gradient: P(G₀^p ≠ 0) > 0, and ḡ_p ≠ 0 for scalars. The limit factors F_i^* below are live.

**Limit factors.**
- Full factor: F^* := Z^{F(θ₀)}.
- Forward trained part: F^* := (k−1)·T_Y, where T_Y is the *tangent* of Y at θ₀ in direction D^{(1)} := (−η̂_p sign G₀^p)_{p∈𝒯}. It is computed by the tangent recursion:
  - T(W₀x) = W₀T_x for a frozen matrix, giving Ẑ, Ż as usual.
  - For a trained W: T(Wx) = W₀T_x + Ψ_W[x₀], with Ψ_W[x₀](r) := −η̂_W E_s[sign G₀^W(r,s) Z^{x₀}(s)].
  - T(φ(x)) = φ′(Z^{x₀})T_x; T(x⊙y) = T_x Z^{y₀} + Z^{x₀}T_y; residual and means are linear.
  - T(x/rms x) = (T_x − Z^{x₀}E[Z^{x₀}T_x]/E[(Z^{x₀})²])/‖Z^{x₀}‖.
  - Softmax and attention: chain rule over the fixed positions.
  - Trained vectors and scalars: T_b = −η̂_b sign(g₀^b).
- Matrix trained part: kernel ψ_*(r,s) := −(k−1)η̂_W sign G₀^W(r,s).

**Theorem 1.** Under these hypotheses, for every k ≥ 2:
- (a) For every sequence t_n ↓ 0, ρ_k(S)(t_nη̂) → ρ̄_*(S) in probability. Here:
  - scalar type: ρ̄_* = E[F₁^*F₂^*]/(‖F₁^*‖‖F₂^*‖);
  - matrix-vector type: ρ̄_* = ‖E_s[ψ_*(r,s)Z^b(s)]‖_{L²(r)}/(‖ψ_*‖_{L²(r⊗s)}‖Z^b‖), with Z^b = Z^{b(θ₀)}.
- (b) ρ̄_* is independent of k ≥ 2, of β₁, β₂ and of ε (under H_ε). It depends on η̂ only through the ratios η̂_p/η̂_q.
- (c) Whenever the limit ρ̄_k(S)(tη̂) exists (for example under NA at θ_{k−1}, by (A)), ρ̄_k(S)(tη̂) → ρ̄_* as t → 0⁺.
- (d) δ-uniform (LA), with no existence assumption: for all δ > 0 there is t₀ > 0 such that for every t ∈ (0, t₀), limsup_n P(|ρ_k(S)(tη̂) − ρ̄_*| > δ) ≤ δ.
- (e) If ρ̄_* ≠ 0 and NA holds at θ₁..θ_{k−1} for t ∈ (0, t₁), then there is t₀(k) > 0 such that (LA) holds at step k for every t ∈ (0, t₀(k)): P(|ρ_k| ≥ |ρ̄_*|/2) → 1.

Since every trained part is nonzero from θ₁ under (L), j₀ = 1, so "k ≥ j₀ + 1" is k ≥ 2. This j₀ is computed on the factors; CE-3a (§4.1) shows that (LA) at step k additionally needs the *sum's* support to be live at k. A factor that is a structural zero at init (for example a zero-init readout) is a trained part, Δ_kR = R_{k−1}.

### 2.2 Lemmas

**Lemma 1.1 (constant histories; no momentum cancellation).** Let g ≠ 0 and the history be (g, …, g) of length m.
- Bias-corrected Adam: Q₀ = (Σa_l)g/√((Σb_l)g²) = sign g, exactly. Without bias correction it is c_m sign g with c_m = (1−β₁^m)/√(1−β₂^m) > 0.
- Sign: sign g.
- Lion: the argument is β₁m_{m−1} + (1−β₁)g with m_{m−1} = (1−β₂^{m−1})g, that is (1 − β₁β₂^{m−1})g, with coefficient > 0 since β₁ < 1. So Lion also gives sign g.
- Q₀ is continuous at (g, …, g) (Adam: denominator |g| > 0; Lion: argument ≠ 0). For |g| bounded below, Q_ε → Q₀ uniformly as ε → 0.
- Every bound used: |Q_ε| ≤ |Q₀| ≤ Σ_l a_l/√b_l (Cauchy–Schwarz), finite iff supp a ⊆ supp b, i.e. β₂ > 0 unless β₁ = 0. ∎

Hence every step's update tends to a *positive* multiple of sign G₀. Accumulated updates cannot cancel at small η. This is consistent with Ex 6.2, whose cancellation is at η* = χ₀(1+β₁)/m₁, bounded away from 0.

**Lemma 1.2 (the quotient program 𝒫^t).** For t > 0 write θ_m = θ₀ + tD_m with D_m := −η̂Σ_{l≤m}U^{(l)}, which has bounded entries. 𝒫^t has input scalar t and contains:
- (i) *Plain* copies of every forward and backward vector of steps 0..k−1. A trained matmul is written W_m x = W₀x + t·V_m x, where V_m x = −(η̂/n)Σ_jΣ_{l≤m}U^{(l)}_{ij}x_j is an OuterNonlin with kernel U^{(l)}_{ij} = O_l((G^{(p)}_{ij})_{p≤l}). Vectors and scalars are θ₀ + tD_m.
- (ii) *Quotients* δY := Δ_kY/t for every forward trained part, defined by:
  - δ(Wx) = W₀δx + V_{k−1}(x₀ + tδx);
  - δφ(x) = φ^Δ_t(x₀, δx) := (φ(x₀ + tδx) − φ(x₀))/t;
  - δ(x⊙y) = δx⊙y_t + x₀⊙δy;
  - RMSNorm, softmax and means: the same with scalar quotients, which are smooth where the energies are > 0.

At every finite n and t > 0 these are identities. ρ is invariant under scaling one factor by t > 0, so ρ_k(S) computed from 𝒫^t equals the true ρ_k(S). Backward vectors are carried only as plain variables. Their quotients involve (1[h₀ + tδ > 0] − 1[h₀ > 0])/t, which has rms of order t^{−½} and is not polynomially bounded uniformly in t. Theorem 1 therefore needs only continuity in t of backward quantities, never differentiability. ∎

**Lemma 1.3 (𝒫^t is in (A)'s class at c̊ = (t = 0, χ̊, …), and NA at t = 0 is NA₀).**
- *Quotient maps.* For globally L-Lipschitz φ, |φ^Δ_t(x, δ)| ≤ L|δ| (linear growth, Tier 1). For locally Lipschitz φ with polynomial local constant, |φ^Δ_t(x, δ)| ≤ L(1 + |x| + |δ|)^q|δ| for t ≤ 1, which is Tier 2 (conditional on (MB)); so is the product rule δ(x⊙y) = δx⊙y_t + x₀⊙δy (growth 2). Trained norm gains: δg is bounded (|δg| ≤ (k−1)η̂Σa/√b), so δ(g⊙x̂) = δg⊙x̂_t + g₀⊙δx̂ has growth 1. For x₀ ∉ N_φ, φ^Δ_t(x, δ) = ∫₀¹φ′(x + stδ)δ ds → φ′(x₀)δ₀ locally uniformly. D = N_φ × ℝ is closed, and null since the limit of x₀ has no atom on N_φ, by NA₀(i).
- *Plain steps* 1[h^{(m)} > 0]. At t = 0 the recursion gives Z^{h^{(m)}} = Z^{h^{(0)}}. Induction: Z^{x^{(m)}} = Z^{x^{(0)}} makes Ẑ^{W₀x^{(m)}} perfectly correlated with Ẑ^{W₀x^{(0)}}, and the Ż parts agree. So D = {h₀ = 0}, which is null.
- *Optimizer kernels.* |K| ≤ Σa/√b, which is bounded since β₂ > 0 unless β₁ = 0 (T1a (K1)). Write K as a function of the atomless variables (h_u^{(p)}, w_u^{(p)}) (rows) and (h_{s,u}^{(p)}, …) (columns). At t = 0 the limit law sits on the diagonal (all copies equal). At a diagonal point:
  - (α) All kink arguments are ≠ 0, A ≠ ∅, G₀ ≠ 0. The indicators are locally constant and every G^{(p)} is near G₀ ≠ 0, so K is continuous by Lemma 1.1. This uses χ̊_u for u ∈ A and Q_ε → Q₀ (H_ε).
  - (β) All kink arguments are ≠ 0 and A = ∅. In a neighbourhood every ι_uκ_u = 0, so every G^{(p)} ≡ 0 and K ≡ O(0, …, 0) = 0. At finite n these entries are exact zeros, read as 0/(0+ε) = 0 and sign 0 = 0.
  - Remaining set D = {some kink argument = 0} ∪ {A ≠ ∅, G₀ = 0}. It is closed: the first part is closed, and the second is relatively closed in the open set where the indicators are locally constant. It is null by NA₀(i), (ii).
- *Scalar maps* (sign of a scalar gradient, 1/rms): continuous at nonzero limits, by NA₀(iii). ∎

**Dead rows.** A row dead at init (h₀ < 0) has G ≡ 0 at every step while h^{(m)} < 0. Rows near the kink can revive or die: the flipping rows are {|h₀| ≲ t|δh|}. A revived row has history (0, …, 0, g, …), which gives Adam the factor Σ_{l≥l₀}a_l/√Σ_{l≥l₀}b_l ≠ 1 (for example √(1+β₂)/(1+β₁) at l₀ = 2). A dying row has history (g, 0): Adam reads a₁g/√(b₁g²) = (a₁/√b₁)sign g, bounded because β₂ > 0 (§1; at β₂ = 0 < β₁ it is a₁g/ε_n, unbounded), and Lion continues on its momentum.
- *Rigorous:* these rows do not affect the t → 0 limit. Every kernel is bounded once β₂ > 0 unless β₁ = 0, and T1a Thm A(iv) with D = {h₀ = 0}, null by NA₀(i), gives the limit at c̊ = (t = 0).
- *Heuristic (not proved):* at fixed small t they contribute O(t) to ρ̄_k(t). That would need a bounded density of Z^{h₀} near 0 and a conditional moment bound on δh given h₀. It is consistent with the t-dependence at t = 2 in §2.6, nothing more.

An atom of G₀ at 0 that is *not* of type (β) violates NA₀(ii), and the conclusion then fails (§2.4).

**Lemma 1.4 (the limit at t = 0).** The recursion of 𝒫⁰ gives:
- plain variables of every step equal their init values;
- U^{(l)} → sign G₀ (Lemma 1.1, bias-corrected), so V_{k−1} → −(k−1)η̂ sign G₀;
- the quotient variables follow the tangent recursion along D_{k−1} → (k−1)D^{(1)}. Each map of that recursion is linear in the direction (φ′(x₀)·, bilinear products, linear Ẑ/Ż, outer integrals), so δY → (k−1)T_Y.

So ρ_k(S) is a continuous function, at nonzero denominators (by (L)), of finitely many moments of 𝒫^t, including the outer double averages n^{−2}Σ_{ij}K_{ij}² for rms(ΔW). By (A) these moments converge to their 𝒫⁰ values. ∎

**Lemma 1.5 (diagonal).** Let X_n(t) be random, L ∈ ℝ, and suppose X_n(t_n) → L in probability for every t_n ↓ 0. Then:
- (i) ∀δ ∃t₀ ∀t < t₀: limsup_n P(|X_n(t) − L| > δ) ≤ δ.
- (ii) If X_n(t) → L(t) for each t, then L(t) → L.

Proof of (i). If not, there are t_m ↓ 0 and n₁ < n₂ < … with P(|X_{n_m}(t_m) − L| > δ) > δ. Set t'_n := t_m for n_m ≤ n < n_{m+1}. Then t'_n ↓ 0, but X_n(t'_n) does not converge to L along n_m, a contradiction.

Proof of (ii). Apply (i) with δ ↓ 0. ∎

**Proof of Theorem 1.**
- (a): Lemmas 1.2–1.4.
- (b): the formula contains only init laws, sign χ̊_u, |χ̊_u| (inside sign G₀ at B > 1) and η̂-ratios. The factor (k−1) cancels in ρ.
- (c), (d): Lemma 1.5.
- (e): by (c), ρ̄_k(t) → ρ̄_* ≠ 0, so |ρ̄_k(t)| ≥ ¾|ρ̄_*| for t < t₀, and convergence in probability at fixed t gives (LA). ∎

### 2.3 Remarks on the hypotheses (each marked necessary or for convenience)

- **(L), live init gradient: necessary.** Ex 2.4 has a zero-limit scalar gradient: a two-point law, not a deterministic limit. In Ex 4.6, ‖1[h₀ > 0]T_h‖ = 0, so the normalised factor is 0/0 and the true change is Θ(t^{3/2}).
- **NA₀(ii): necessary.** Take B = 2 and a bias b ∈ ℝⁿ right before the readout, so g_i = Σ_u χ_u R_i 1[h_{u,i} > 0], with targets tuned so that χ̊₁ + χ̊₂ = 0. On {both inputs active}, of positive probability, g_i = (χ₁+χ₂)R_i with χ₁ + χ₂ = O_P(n^{−½}). The update there is ±η sign R_i with one random global sign, so (1/n)Σ_i R_iΔb_i 1[both active] → ∓ηE|R|P(both active), a two-point law. The same mechanism with a scalar argument is Ex 2.4.
- **NA₀(i): necessary in general.** On an atom of a kink argument, the t → 0 limit of the step depends on the sign of the O(t) perturbation. Exact structural zeros read identically are allowed.
- **H_ε: needed for the formula only.** If ε̊ > 0 relative to G₀, replace sign by the damped map G₀/(|G₀| + ε̊). The proof is unchanged, and NA₀(ii) is not needed because the map is continuous (given (d)).
- **Bias correction: for convenience** (k-independence only). Without it, D_{k−1} → −Σ_p η̂_p C_{k−1}^{(p)} sign G₀^p with C^{(p)}_{k−1} = Σ_{m<k}c_m^{(p)}. ρ̄_* then depends on k only if groups with different β's enter S.
- **t₀ depends on k.** No uniformity in k is claimed: at fixed t, training moves O(kt).
- **NA at the trained point** (for (e) only). Scalar arguments are covered: χ^{(m)}(t) → χ̊ ≠ 0. Entrywise atoms at small t > 0 are not excluded by NA₀ in general. In the piecewise-affine class in Tier 1 (Thm 3.3), NA holds on the whole good set Ω *under generic NA*, so (e) needs no further NA_t there. For sign-type optimizers PA means B = 1 sign descent at any k, or Adam / Lion at k = 2 with B = 1; elsewhere (e) keeps NA_t as a hypothesis.
- **β₂ > 0 unless β₁ = 0 (Adam): necessary** (T1a Prop 1.4(a); the dying-row read a₁g/ε_n of §2.2).
- **Tier 1: for the proof.** Globally Lipschitz φ and no vector products keep every quotient map of linear growth (Lemma 1.3), which is what T1a Thm C covers. Polynomial φ and products are conditional on (MB); whether (MB) is necessary is OPEN (T1a §3.3).
- **NA₀(iii): necessary for a deterministic limit.** A scalar with ḡ = 0 (H_sym gates and logits) reads sign of a √n-scale fluctuation (Ex 2.4). *Extension (sketch, not claimed).* If the vanishing scalars are of T1b Thm 2.2 form (exactly (1/n)⟨R, v⟩ with v R-free), the regime variable is their sign pattern, which is finite. Each regime program is deterministic, so for fixed t, ρ_k ⇒ Σ_e p_e δ_{ρ̄^e_k(t)} (T1b Thm 2.1 / 2.2, NA of each regime program at t). As t → 0, ρ̄^e_k(t) → ρ̄^e_* would follow from Theorem 1 applied per regime, *if* the later gradients of those scalars, divided by t, have nonzero regime-wise limits. That is not automatic: their quotient contains (1/n)⟨R₀, v⟩/t, so the statement is only about ρ̄^e_k(t) (n → ∞ first), never sequential, and the per-regime NA₀(iii) must be checked. Prop 3.1 shows the mixture can carry an atom at 0.
- **Muon tensors mixed in.** Muon's small-t direction is −η̂ NS_K(G₀/‖G₀‖_F) at every step, a continuous map under (H-Mu) at init (P448). Theorem 1 holds verbatim with these tensors added.

### 2.4 Correction to Thm 4.1 (P = 1)

With ψ_* = −(k−1)η̂ sign χ̊ · sign r · sign s, we get ‖ψ_*‖ ∝ P(r ≠ 0)^{½}P(s ≠ 0)^{½} and the numerator ∝ P(r ≠ 0)^{½}|E[sign Z^{x_u} Z^x]|. So

  ρ̄_*(ΔW·x) = |E[sign(Z^{x_u}) Z^{x(ξ)}]| / ( P(Z^{x_u} ≠ 0)^{½} ‖Z^{x(ξ)}‖ ).

Thm 4.1 omits P(Z^{x_u} ≠ 0)^{½}. The factor is > 0, so it changes the constant only, never a zero / nonzero verdict. It matters numerically for relu features, where P = ½. Example: relu features of a Gaussian layer with corr(h_u, h_ξ) = c gives E[1[X > 0]Y⁺] = (1+c)/(2√(2π)) and ρ̄_* = (1+c)/√(2π).

### 2.5 What the sequential statement cannot give

Lemma 1.5 is sharp. A family with an atom at 0 of mass p(t) → 0 in the limit law at each t > 0 satisfies (a) and violates (LA) at every t. So (LA) at a fixed small t needs existence and atom-freeness at t (hypothesis of (e)). I know no program instance at small t.

### 2.6 Numerics (shipped update formulas, finite n)

These use Adam β = (0.9, 0.999) bias-corrected with ε = 10^{−30}, sign descent, and Lion β = (0.9, 0.99). W and the readout R are trained, μP.

- B = 1, relu features, c = 0.3 (`sim1.py`): prediction (1+c)/√(2π) = 0.5186.
  - n = 8000 (4 seeds): 0.5187 ± 0.011.
  - n = 4000: 0.5207; n = 1000: 0.5231.
  - Uncorrected Thm 4.1 gives 0.3667.
- B = 2, not rank one (`sim2.py`): limit ρ̄_* by Monte Carlo of the formula, two MC seeds: 0.367, 0.377. At n = 1500 (2 seeds):

| optimizer | t | k = 2 | k = 3 | k = 5 |
|---|---|---|---|---|
| sign | 0.01 | 0.3688 | 0.3688 | 0.3685 |
| sign | 2 | 0.3688 | 0.3044 | 0.2946 |
| Adam | 0.01 | 0.3688 | 0.3688 | 0.3686 |
| Lion | 0.01 | 0.3688 | 0.3689 | 0.3686 |

  The k-independence at small t and the departure at t = 2 match Theorem 1.

## 3. Item 2: the cells

Statistics are those of §2.3 of the prompt. "Small η" means Theorem 1: (LA) on (0, t₀(k)) under NA_t, plus the δ-uniform form. Hypotheses common to all deterministic rows: (A) in Tier 1 (C5(a) under (MB)), H_ε, NA₀, (L), β₂ > 0 unless β₁ = 0.

### C1. ΔW·x (hidden W, matrix trained part × x at θ_{k−1})

- k_S = 2, deterministic.
- ρ̄_* = ‖E_s[sign G₀(r,s)Z^{x₀}(s)]‖_{L²(r)} / (P(G₀ ≠ 0)^{½}‖Z^{x₀}‖).
- B = 1: the corrected formula of §2.4.
  - relu features: ρ̄_* = E[1[h_u > 0]relu(h)]/(P(h_u > 0)^{½}‖relu h‖) > 0 always.
  - Gaussian features: ρ̄_* ∝ |Cov(Z^{s_u}, Z^x)|.
  - Odd φ with ξ ⊥ ξ_u and no biases: 0, consistent with Thm 3.11(b).
- B > 1 with Gaussian columns: Thm 4.1's F(r).
- Checkability: NA₀(i) from pivots (a nonzero limit pivot means atomless; given (b)'s tool). NA₀(ii): for B = 1 it is automatic once χ̊ ≠ 0. For B > 1 it holds if (a) χ̊_u ≠ 0 for all u, (b) P(w_u = 0) = 0, and (c) the batch Gram of the column preactivations (h_{s,u})_u is nonsingular. Under (c), on {A = A₀} the vector (σ_u)_{u∈A₀} = (h_{s,u}) restricted to an orthant is absolutely continuous and independent of the row, so ⟨χ̊w, σ⟩_{A₀} ≠ 0 a.s.
- For n×d input layers the columns are data: NA₀(ii) means Σ_{u∈A₀}χ̊_u ξ_{u,j} ≠ 0 for every active set A₀ of positive probability, a finite check.

### C2. Trained backward gain ΔWᵀ·dz

- Same as C1 with rows and columns swapped: ρ̄_* = ‖E_r[sign G₀(r,s)Z^{dz₀}(r)]‖_{L²(s)}/(P(G₀ ≠ 0)^{½}‖Z^{dz₀}‖).
- B = 1: |E[sign(Z^{r_u})Z^{dz₀}]|/(P(Z^{r_u} ≠ 0)^{½}‖Z^{dz₀}‖).
- Under H_sym both r_u and dz₀ are odd in R, so the integrand is even and there is no parity obstruction. Last hidden layer: E|R|·P(h_u > 0, h > 0) > 0.
- k_S = 2, deterministic.

### C3. W₀·Δx_built (frozen W₀ × the part of Δx built through W₀ᵀ) — OPEN; earlier "k_S = ∞" withdrawn

- **What the engine reads.** `Propagation` in `tensor_engine/assumptions.py`: a change dx splits into the part built through W₀ᵀ (an upstream update's gradient passed back through this use's own transpose) and an independent rest. W₀ acts on the rest with the CLT gain and on the built part with the *coherent* (operator-norm) gain. The default share is 0 (the whole change is built: the worst case). Only uses with fan_in > fan_out on some axis are sensitive.
- **The earlier verdict was vacuous.** ρ ≤ ‖W₀‖_op/‖W₀‖_F = O(n^{−½}) holds for *every* vector b when W₀ is square, so it says nothing about the built part. In the square case the two gains have the same order and the cell has no content. Where it matters (fan_out ≪ fan_in), ‖W₀‖_op/‖W₀‖_F ≈ fan_out^{−½} does not tend to 0 and the bound gives nothing. **k_S = ∞ must not be fed to the engine.**
- **The real question (OPEN):** is the built share live, i.e. does W₀ act coherently on it with a nonzero limit coefficient, when fan_in/fan_out → ∞?
- *Sketch (square case only, not claimed):* at small η, Z^{W₀T_x} = Ẑ + Ż, where the population-regression coefficients of Ż are init-limit expectations, e.g. E[sign(Ẑ)Ẑ] = √(2/π)‖Ẑ‖ for a sign-trained upstream weight, nonzero when the path through W₀ᵀ is live. A fixed-ratio TP limit does not reach fan_in/fan_out → ∞, which is the regime the engine's assumption is about.

### C4. relu (or any φ) entrywise, the change rule

- Statistic: ρ = ⟨Δa, Δh⟩/(n·rms Δa·rms Δh), with a = φ(h), both factors trained parts.
- Small η: Δa/t → φ′(Z^{h₀})·(k−1)T_h, so ρ̄_* = E[φ′(Z^{h₀})T_h²]/(‖φ′(Z^{h₀})T_h‖‖T_h‖). For relu, ρ̄_* = ‖1[h₀ > 0]T_h‖/‖T_h‖.
- k_S = 2 iff P(h₀ > 0, T_h ≠ 0) > 0. For the layer's own W this holds automatically: T_h = Ψ_W is supported on active rows.
- If 1[h₀ > 0]T_h = 0 a.s.: Ex 4.6 (Δa = Θ(t^{3/2}), outside Theorem 1).

### C5. Products / gates

- **(a) Vector gate y = g⊙x, both live.** T_y = T_g Z^{x₀} + Z^{g₀}T_x. The cell is (LA) for sums reading Δy, which needs NC: ‖T_y‖ > 0, an init-limit L² norm, checkable. k_S = 2, deterministic, **conditional on (MB)** (a product of two vectors is Tier 2). A gain trained by sign / Adam / Lion times a vector is Tier 1 (δg bounded) and needs no (MB).
- **(b) Scalar gates, depth logits, router logits** (gradient = backward·forward width sum). Under H_sym, L1 gives ḡ = 0, so this is the in-law Proposition 3.1 below.

### C6. Residual adds x_{l+1} = x_l + f_l

- T_{x_{l+1}} = T_{x_l} + T_{f_l}. The NC check is ‖T_{x_l} + T_{f_l}‖ > 0.
- Exact cancellation needs T_{f_l} = −T_{x_l} a.s., an identity between init laws, checkable as one L² norm.
- k_S = 2, deterministic.

### C7. RMSNorm projection ⟨y, dy⟩ (full × full)

- Under H_sym, E[y₀ dy₀] = 0 (L1), so ρ̄_* = 0 and the cell is decided at first order.
- If the backward path from the loss to dy is kink-free, the backward quotients are in (A)'s class (Lemma 1.2 with smooth maps). Then ρ̄_k(t)/t → (k−1)c₁ as t → 0, with c₁ = (E[T_y Z^{dy₀}] + E[Z^{y₀}T_{dy}])/(‖y₀‖‖dy₀‖).
- **This is a statement about ρ̄_k(t) (n → ∞ first), not sequential.** ρ_k(t_n)/t_n contains ⟨y₀, dy₀⟩/(n t_n) = O_P(n^{−½}/t_n), which diverges for t_n ≪ n^{−½}. Proof: the quotient scalar q_n(t) := (⟨y, dy⟩_{θ_{k−1}} − ⟨y₀, dy₀⟩)/(nt) has no such term and converges sequentially to (k−1)c₁‖y₀‖‖dy₀‖ (Lemmas 1.2–1.4); Lemma 1.5(ii) moves this to lim_n q_n(t), which equals ρ̄_k(t)·‖y‖‖dy‖/t because ⟨y₀, dy₀⟩/n → 0. Existence of ρ̄_k(t) needs NA_t.
- **Descent identity (Prop 3.2).** Under Theorem 1's hypotheses, (L(θ_{k−1}(t_n)) − L(θ₀))/t_n → −(k−1)Σ_p η̂_p E|G₀^p|, in normalised units: E_{r⊗s}|G₀| for matrices, E|g₀(r)| for vectors, |ḡ| for scalars. This is < 0 iff some trained tensor has a live gradient. For B = 1 the same holds for the output: Δf/t → −(k−1)sign(χ̊)Σ_p η̂_p E|∇_p f|.

  *Proof.* The loss is a forward quantity, so by Lemmas 1.2–1.4 the quotient converges to (k−1)∂L[D^{(1)}]. This is also the limit of the finite-n tangent program at θ₀, which equals forward-mode AD. Forward-mode AD equals ⟨∇L(θ₀), D^{(1),n}⟩ a.s., since θ₀ is a.s. a differentiability point (Gaussian kink arguments). With D^{(1),n}_p = −η̂_p G/(|G| + ε_n), that pairing is −Σ_p η̂_p Σ G²/(|G| + ε_n), which converges to −Σ η̂_p E|G₀^p| by (A) at init and H_ε. ∎
- For the final norm before a μP readout, dy = χR and S/n = χf. By the descent identity, c₁ = −Σ_p η̂_p E|∇_p f|/(‖y₀‖‖R₀‖) ≠ 0, so **k_S = 2, deterministic** (B = 1). For B > 1, c₁ = −Σ_p η̂_p E[∇_p f_v·sign(Σ_u χ̊_u∇_p f_u)]/(…), which is checkable.
- With kinks in the backward path, c₁ acquires flip-surface terms (one-sided densities at the kink): **OPEN**.

### C8. Width / position / batch means of hidden preactivations (fixed P)

- **Prop 3.3 (PROVED in Tier 1).** Assume zero-mean symmetric readout R, independent of the rest, zero-init biases, and Theorem 1's hypotheses. Then mean_k(t_n)/t_n → 0 for every k ≥ 2.

  *Proof.* Hidden-tensor gradients are χ̊·(linear in R)⊗(free of R), so sign G₀ is odd in R. The readout's own change does not reach hidden preactivations at first order. So T_h = Ẑ^{W₀T_x} + Ż + Ψ_W[x₀] is a centred Gaussian plus terms odd in R, and E[T_h] = 0. Then mean_k/t → (k−1)E[T_h] = 0. ∎
- Hence k_S ≥ 3 at small η: the first order vanishes at *every* k, which is stronger than L3.10 at θ₁.
- Whether k_S = 3 is **OPEN**. The second order involves flip-surface terms: the R update flips sign(dh) on rows with |R| < t, biased toward sign ΔR.
- Measured (`sim4.py`; B = 1, relu, n = 3000, 3 seeds; mean at θ_{k−1} minus mean at θ₀):

| k | optimizer | mean/t at t = 0.25 / 0.5 / 1 | mean/t² at t = 0.25 / 0.5 / 1 |
|---|---|---|---|
| 2 | sign | 0.0011 at every t (finite-n level) | |
| 3 | sign | 0.031 / 0.053 / 0.077 | 0.124 / 0.107 / 0.077 |
| 3 | Adam | | 0.069 / 0.054 / 0.034 |

  Local exponents of mean_3 (sign): 1.77 (t = 0.25 → 0.5) and 1.54 (t = 0.5 → 1), from 3 seeds at n = 3000. The order is between 1 and 2; t^{3/2}-type terms (Ex 4.6) are not excluded. k_S = 3 stays **OPEN**.

### C9. Attention score change (H_ind, H_unif)

- Under H_unif the init score gradient has limit 0. The step-1 W_Q, W_K updates are signs of √n-scale fluctuations: in law.
- **k = 2: PROVED in law** (Tier 1: attention over fixed positions). T1b Thm 3.4 (A1's setting, first step of sign / Adam / Lion, H_ε; must-fix 7 is closed there) gives ΔS ⇒ Φ(ξ). Under H_sym, ξ̃ = √n dS converges by T1b Prop 3.1 (the Gaussian split, Thm 2.2). Φ(ξ) ≠ 0 a.s. by the descent identity ⟨ξ, Φ(ξ)⟩ < 0 (T1b Thm 5.1, any input law), so (LA) holds at k = 2. Other layers: T1b Thm 5.1, own update only (the total with the input change is OPEN there). Adam β₁ ∈ (0,1) at step 2: T1b Prop 5.2; Lion: T1b; Muon: T1b Thm 5.3.
- **k ≥ 3: sketch, OPEN.** Heuristically the step-m gradients (m ≥ 2) have deterministic O(t) parts that dominate the O(n^{−½}) part at fixed t, suggesting F_k(ξ) = t[Φ̃(ξ) + Ψ̃_k] + o(t), Adam's weight for a history (≈0, Γ, …) being Σ_{l≥2}a_l(l−1)/√Σ_{l≥2}b_l(l−1)², and "(LA) iff Φ̃(ξ) has no atom at −Ψ̃_k". None of this is proved: existence of the in-law limit at k ≥ 3 needs at least T1b Thm 4.2 (whose hypothesis fails once a matrix next to the readout is trained entrywise by sign) or Thm 2.3 (AEC, OPEN in general), and the o(t) term can create atoms the "iff" ignores.
- Entrywise cancellations sign Ξ_{ij} = −sign Γ_{ij} occur on a fraction of entries only, so the scalar-gate obstruction below does not transfer automatically.
- **Order of limits matters:** n → ∞ first, then t → 0. Theorem 1's "every t_n → 0" fails here, because t_n ≪ n^{−½} changes the regime.
- If H_unif is dropped (score scale 1/√n), the init score gradient is live and Theorem 1 applies: k_S = 2, deterministic.

### Prop 3.1 (in-law scalar gates; k = 2 PROVED, "every k ≥ k_S" REFUTED)

Let α be a scalar with gradient g_α = χ·(1/n)⟨R, v⟩, where v does not depend on R, under H_sym.

- **(i) Gaussian split (PROVED).** Given everything except R, √n(1/n)⟨R, v⟩ is exactly N(0, σ_R²(1/n)Σ_i v_i²), and the conditional variance converges to σ_R²E[(Z^v)²]. This is exactly T1b Thm 2.2's (S1) with Y = v, so for E[(Z^v)²] > 0 and NA of the blown-up program at a.e. z, the program converges jointly in law with ξ_α ~ N(0, χ̊²σ_R²E[(Z^v)²]).
- **(ii) k = 2 (PROVED, T1b Thm 2.2).** Under H_ε at the CLT scale (√n ε_n → 0, T1b's ε-regimes), α₁ − α₀ = −tη̂ sign(ξ_α) + o_P(t). Every sum whose trained factor contains Δα·u (u live) has |ρ₂| → a deterministic nonzero value: (LA) holds at k = 2, in law, with deterministic |ρ|. Under SGD the same α has Δα₁ → 0, giving k_S = 3.
- **(iii) k = 3 (REFUTED).**

  *Program G.* x = relu(Uξ) and u = relu(Wx) with U, W frozen; a zero-init trained bias c ∈ ℝⁿ; y = x + αu + c; f = (1/n)⟨R, y⟩ with R ~ N(0,1) trained; α trained, zero init; loss ½(f − 1)². B = 1, one optimizer, η̂ = 1 for R, α and c. Tier 1. Statistic S = ⟨Δ₃y, u − ū⟩ with Δ₃y = y(θ₂) − y(θ₀) = (α₂ − α₀)u + c₂ and ū the width mean of u; both factors are live.

  *Why the bias.* With the trained factor Δα·u alone, ρ is invariant under scaling Δα, so ρ₃ = ±ρ(u, u − ū) whenever Δα₂ ≠ 0 and the only failure is the 0/0 event Δα₂ = 0 exactly. Adam on its curve and sign with executed ε_n > 0 make Δα₂ small but not zero, so that statistic does not fail (referee: ρ₃ = −1.000 for Adam (0.1, 0.21)). With c, the zero event gives Δ₃y = c₂, and ⟨c₂, u − ū⟩/n → Cov(c₂, u) = 0, because c₂ depends only on (R₀, x) and Z^u = relu(Ẑ^{Wx}) is independent of them in the limit.

  *Computation (limits; E x = 1/√(2π), E|R| = √(2/π), m := P(x > 0)E[u] = 0.1410).*
  - Step 1 is sign for every optimizer (Lemma 1.1). χ₀ → −1. s₁ := sign g_α(θ₀) = −sign⟨R₀, u⟩ is ±1 with probability ½ at every n. α₁ = −ts₁, R₁ = R₀ + t1[x > 0], c₁ = t sign R₀.
  - f₁ → (E x + E|R|)t − m s₁t² = 1.1968t − 0.1410s₁t², so χ₁(t, s₁) → 1.1968t − 0.1410s₁t² − 1.
  - g_α(θ₁) = χ₁[(1/n)⟨R₀, u⟩ + t(1/n)Σ_i 1[x_i > 0]u_i] → m t χ₁, so s₂ := sign g_α(θ₁) → sign χ₁(t, s₁), a nondegenerate read off the roots of χ₁.
  - Step 2 moves α by −t c₂ s₂ + o_P(t): c₂ = 1 for sign, and for Lion because m₁ = (1−β₂)g₁ = O_P(n^{−½}); for Adam c₂ = a₂/√b₂ = √(1+β₂)/(1+β₁) (T1b Prop 5.2(a): the CLT-scale g₁ is forgotten), which is 1 iff β₂ = β₁(2 + β₁).
  - Hence Δα₂/t → −(s₁ + c₂s₂). Off the zero event ρ₃ → (Δα₂/t)Var(u)/(rms(Δ₃y/t)·sd(u)) ≠ 0; on it ρ₃ → 0.
  - Rigour: T1b Thm 2.2 with Y = u (K = E[(Z^u)²] > 0); for t off the roots of χ₁ the blown-up program satisfies NA (sign R₀, R₁, y₁ atomless; dead entries x = 0 are exact zeros read identically), so each regime s₁ = ±1 is a deterministic Tier-1 program (T1b Thm 2.1 for exact sign).

  *Conclusion (c₂ = 1: sign, Lion, Adam on the curve).* χ₁(t, −1) < 0 iff t < 0.766; χ₁(t, +1) < 0 iff t < 0.940 or t > 7.55.
  - t ∈ (0, 0.766): Δα₂/t → 1 − s₁ ∈ {0, 2}. P(ρ₃ → 0) = ½: **(LA) fails at k = 3 for every t in this interval.**
  - t ∈ (0.766, 0.940): Δα₂/t → 0 in both regimes, so ρ₃ → 0 in probability on an open interval of t with both factors live. Unlike CE-3a this is not an exact zero at finite n: it comes from Δα₂ = 0 plus Cov(c₂, u) = 0 (independence). Its bearing on T2 is not analysed here.
  - t ∈ (0.940, 7.55): Δα₂/t → {0, −2}, again probability ½.
  So for sign and Lion the failure holds on an open set of constants; for Adam only on the curve β₂ = β₁(2 + β₁), a null set. For Adam (0.9, 0.999), c₂ = 0.7441 ≠ 1, so Δα₂/t ≠ 0 in every regime and (LA) holds at k = 3 for every t off the roots of χ₁; at t < 0.766 the limits are c₂ − s₁ ∈ {1.744, −0.256}.

  *Numerics* (`t1c/gate3.py`, the shipped update formulas with ε = 0, n = 2·10⁵):
  - t = 0.4, 8 seeds. χ₁ = −0.493…−0.501 (s₁ = −1) and −0.542…−0.544 (s₁ = +1); limits −0.4987, −0.5438.
    - Sign: Δα₂/t ∈ {0 (3 seeds), 2 (5)}; ρ₃ = −0.0036, −0.0019, −0.0014 on the zero branch, 0.368…0.375 otherwise.
    - Lion (0.9, 0.99): same Δα₂/t; ρ₃ = −0.0034, −0.0018, −0.0017 and 0.371…0.374.
    - Adam (0.1, 0.21): Δα₂/t ∈ {−0.0097, −0.0001, −0.0034} and 2.0006…2.0044; ρ₃ = −0.0059, −0.0020, −0.0023 and 0.390…0.392.
    - Adam (0.9, 0.999): Δα₂/t ∈ {−0.318, −0.257, −0.278} and 1.748…1.774; ρ₃ = −0.073…−0.058 and 0.345…0.348.
  - Sign, t = 0.1 (8 seeds): zero branch on 3 seeds with |ρ₃| ≤ 0.0036, else 0.368…0.371.
  - Sign, t = 0.85 (6 seeds): Δα₂ = 0 on all six, |ρ₃| ≤ 0.0041; χ₁ = 0.114…0.121 and −0.082…−0.083 (limits 0.119, −0.085).
  - Sign, t = 1.2 (6 seeds): Δα₂/t ∈ {0 (3), −2 (3)}, ρ₃ = 0.000…0.001 and −0.556.
  - The earlier n = 3000 Adam (0.9, 0.999) values (−0.28…−0.94 on the negative branch) were finite-n: the CLT term (1/n)⟨R₀, u⟩ is anti-correlated between g₁ and g₂. The referee's n = 10⁶ runs give −0.261…−0.272 and 1.744…1.765.

  *Strongest true replacement.* At an in-law cell, (LA) at step k is decided from the regime law (T1b Thm 2.1 / 2.2): with regime limits ρ̄^e_k(t) and probabilities p_e, (LA) holds at k iff Σ_{e: ρ̄^e_k(t) = 0} p_e = 0. The good steps form a set K_S(t), not a half-line {k ≥ k_S}: here 2 ∈ K_S, 3 ∉ K_S, and by the formula Δα_{k−1}/t → −(s₁ + Σ_{m=2}^{k−1}c_m s_m(s₁, t)) the steps k ≥ 4 must be checked one by one. That closed formula is specific to Program G (s_m is regime-deterministic for m ≥ 2); the regime-law check is general.

## 4. Item 3: analytic dichotomy

### 4.1 Counterexamples

**CE-3a (refutes "(LA) at every k ≥ k_S with j₀ computed on the factors", under every optimizer).**
- Program: scalar input; h = u ξ with u frozen and iid N(0,1); a = relu(h + b₁), a' = relu(−h + b₂). The biases b₁, b₂ are scalars with init β₀ > 0. Output f = (1/n)Σ(a_i + a'_i), loss ½f² (χ₀ = f₀ > 0). S = Σ_i a_i a'_i.
- Any of SGD, sign, Adam or Lion lowers both biases: under sign descent, β_{k−1} = β₀ − (k−1)t.
- For t > β₀/(k−1), S = 0 *exactly at every n*, while a and a' are live. For t < β₀/(k−1), ρ̄_k = E[relu(Z+β)relu(β−Z)]/E[relu(Z+β)²] > 0.
- E[relu(Z+β)relu(β−Z)] = (2√2/(3√π))β³ − (√2/(15√π))β⁵ + O(β⁶) for β > 0, and 0 for β ≤ 0 (sympy). So it is C² and not analytic at the threshold.
- The same holds under SGD, with threshold β₀/(χ₀P(Z > −β₀)) at k = 2 and an analogous one at each k.
- **What it refutes.** j₀ computed on the factors is 0 (a, a' are live at init), so §2.3's rule gives k_S = 2. Yet at every fixed t, (LA) fails at every k > 1 + β₀/t (sign; analogous thresholds under SGD, Adam, Lion): the good steps are {k < 1 + β₀/t}, not a half-line. The structural-zero pass must run on the *sum's* support, per step and per constant region.
- **What it does not refute.** The per-component dichotomy: removing the threshold point leaves two components, ρ̄_k ≡ 0 on one and > 0 on the other. Its zero is an exact structural zero of the sum (S = 0 at every n, disjoint supports), which T2's setting excludes. It does meet the prompt's literal wording ("a zero on a set of constants with nonempty interior that no symmetry explains"), but the explanation (training-created disjoint support) is structural and graph-checkable per constant region, so I do not count it against the dichotomy or T2.

**CE-3b (non-degenerate step arguments do not give analyticity; consistent with the dichotomy).**
- Program: Z₁, Z₂ independent G-vars; x = Z₂² (polynomial φ); κ = Z₁ − c·x; s = 1[κ > 0]; θ = (1/n)Σs. KinksOK holds (κ is atomless for every c); the program is frozen, so T1a §3.1(a) applies and θ(c) = P(Z₁ > cZ₂²) = E[Φ̄(cZ₂²)].
- θ is C^∞, with θ^{(m)}(0) = E[Z₂^{2m}]Φ̄^{(m)}(0) (dominated differentiation). The Taylor coefficient of c^{2k+1} is −(−1)^k(4k+1)!!/(√(2π)k!(2k+1)2^k).
- Computed ratios |a_{k+1}/a_k| = 2.5, 9.45, 17.0, 24.8, 32.6, 40.5, 48.5, 56.4 grow like 8k, so the radius is 0 and θ is not analytic at c = 0.
- Partial sums at c = 0.1 behave asymptotically: 0.4601, 0.4611, 0.46101, 0.461025, 0.461021 against mpmath 0.4610219.
- At c = 0 the boundary {z₁ = 0} is smooth and transversal in ℝ². The degeneracy is at infinity (the parabola flips).
- **Whose statement it refutes.** Not the prompt's: it refutes my candidate sufficient condition for pointwise analyticity ("analytic wherever every step argument is nondegenerate: no atom, nonsingular covariance"). The bump (CE-3a) refutes it too: each argument is nondegenerate, and the joint covariance of (h + b₁, −h + b₂) is singular for *every* constant, which makes the joint version vacuous.
- **Consistent with the dichotomy.** θ(c) is analytic for c ≠ 0 (complex c with Re c > 0 or Re c < 0 keeps the integrand dominated), so its single non-analytic point is closed and null.
- **Realisable.** Two independent first-layer branches give Z₁, Z₂; φ = square on one branch with constant multiplier −c, a residual add, relu and a width mean give E[(Z₁ − cZ₂²)⁺], which has the same divergent series. At init this is a frozen program, so T1a §3.1(a) applies without (MB) (square has growth 2).
- **Its value.** It shows that Thm 3.3's degree-≤1 rule inside kink arguments is needed for pointwise analyticity: a degree-2 kink argument already breaks it.

### 4.2 Lemma G (Gaussian law trick) — PROVED

For Borel F with |F(y)| ≤ C(1 + |y|)^q, the map (m, Σ) ↦ E[F(m + Σ^{½}N)] is real-analytic on ℝ^d × S^d_{++}.

*Proof.* Write it as ∫F(y)(2π)^{−d/2}det(P)^{½}exp(−(y−m)ᵀP(y−m)/2)dy with P = Σ^{−1}. Extend to complex symmetric P and complex m with |P − P₀| < δ, |Im m| < δ. Then Re[(y−m)ᵀP(y−m)] ≥ (λ_min(P₀) − Cδ)|y|² − Cδ(1 + |y|), so the integrand is dominated by C(1+|y|)^q e^{−λ|y|²/4}. det(P)^{½} is analytic near P₀ ≻ 0. Dominated convergence and Morera give holomorphy, and P ↦ P^{−1} is an analytic diffeomorphism. ∎

*Shear corollary.* If X = pζ + R(c, Y), with ζ ~ N(0,1) independent of Y, p analytic and ≠ 0, R analytic in c for fixed Y, and |R(c,Y) − R(c₀,Y)| ≤ δ(1 + |Y|) on the complexification, then E[G(X, Y)] is analytic for any polynomially bounded Borel G. *Proof:* substitute w = X, so the c-dependence moves into the density φ((w − R)/p)/|p|, and apply the bound above. ∎

*Application.*
- **PROVED** for every certificate of the form E[F(Ĝ(c))], where F is a fixed Borel map (compositions of sign, relu′, φ) and c enters only through the covariance of the init Gaussians Ĝ and through analytic prefactors. sign χ̊ is locally constant off {χ̊ = 0}. Instances:
  - the B = 1 formulas of C1 and C2 for features φ(h) of Gaussian preactivations;
  - Thm 4.1's Gaussian-column F(r);
  - A1's Φ;
  - the B > 1 kernels, where χ̊_u multiplies an R-linear backward signal and is absorbed into the law (χ̊_u w_u is Gaussian with covariance diag(χ̊)Cov(w)diag(χ̊)).

  On {all init covariances ≻ 0, χ̊_u ≠ 0}, whose complement is closed and null, such a certificate is either ≡ 0 or nonzero off a closed null set. ρ̄_* does not depend on β's, ε or k (Theorem 1(b)).
- **Sketched only** (not claimed): the general tangent program, deeper layers with Ż terms. It reduces to the form above by successive shears: a backward Ẑ^{Wᵀy} is independent of Ẑ^{Wx}, and its Ż shift has linear growth. The inductive bookkeeping is not written out.

### 4.3 Lemma P (polyhedra) — PROVED

Let ℓ_j(c,x) = ⟨a_j(c), x⟩ + b_j(c) for j ∈ J, and f(c,x) a polynomial in x, with all coefficients analytic on U ⊂ ℝ^p. Let â_j = (a_j, b_j) ∈ ℝ^{M+1} and e = (0, …, 0, 1). Define Ω_P := {c : every minor of the matrix with rows {â_j} ∪ {e} is either ≠ 0 at c or ≡ 0 near c}. Then I(c) := ∫_{{ℓ_j > 0 ∀j}} f γ_M dx is analytic on Ω_P.

*Proof.*
1. **Homogenise.** Let K(c) = {(x,τ) : ⟨â_j, (x,τ)⟩ ≥ 0, τ ≥ 0}. Then I = ∫ f γ 1[(x,1) ∈ K]dx, since boundaries are null.
2. **Remove the lineality space.** L = span{â_j, e}^⊥ ⊂ ℝ^M × {0}. Its rank is locally constant on Ω_P, so the projector and an orthonormal frame of L^⊥ are analytic (a fixed basis subset with nonzero minor, then Gram–Schmidt). Integrate the L-coordinates out: Gaussian moments give a polynomial with analytic coefficients. The reduction preserves the oriented matroid. Now K is pointed and of full rank.
3. **Rays.** Extreme rays are v_S(c) = the cofactor vector of a fixed basis B ⊂ S, for S of rank M'. Which ±v_S lies in K, and the ray–facet incidences, are signs of minors det[â_j; â_B], which are constant near c. So the face lattice is constant.
4. **Slice.** Take u = Σ_j â_j(c₀). It is in int K*(c₀) and stays there near c₀. Π(c) = K ∩ {⟨u,·⟩ = 1} is a polytope with analytic vertices v_S/⟨u, v_S⟩ and constant face lattice.
5. **Barycentric subdivision.** For faces F let b_F := the mean of F's vertices; b_F is analytic and in relint F. Then {conv(b_{F₀}, …, b_{F_{M'}}) : flags F₀ ⊂ … ⊂ F_{M'} = Π} is a triangulation of Π. *Proof by induction:* Π is the union of the pyramids conv(b_Π ∪ G) over its facets G, with disjoint interiors, because each ray from the interior point b_Π leaves Π through exactly one point; triangulate each G by induction. The vertices are affinely independent since b_{F_i} ∉ aff F_{i−1}. So K is the union of simplicial cones C_𝔣 = cone(g₀, …, g_{M'}) with disjoint interiors.
6. **Dehomogenise.** g_i = (y_i, τ_i) with τ_i ≥ 0, and τ_i = 0 iff F_i ⊂ {τ = 0}, which is combinatorial. C_𝔣 ∩ {τ = 1} = conv{y_i/τ_i : τ_i > 0} + cone{y_i : τ_i = 0}. This is A_𝔣(c)(Δ_s × ℝ₊^q) + p₀(c) with A_𝔣 invertible (the g_i are independent) and analytic, and s + q = M'.
7. **Holomorphy of each piece.** Each piece contributes ∫_{Δ_s×ℝ₊^q} f(c, z)γ(z)|det A_𝔣|dw with z = A_𝔣w + p₀. For complex c near c₀, let z₀ be the real point. Then Re(zᵀz) ≥ |z₀|² − 2|z₀||z − z₀| − |z − z₀|², with |z − z₀| ≤ δ(1 + |w|) and |z₀| ≥ κ|w| − C. So the integrand is dominated by C(1 + |w|)^q e^{−κ²|w|²/4}, and the piece is holomorphic. ∎

### 4.4 Theorem 3.3 (per-component dichotomy, piecewise-affine class) — PROVED under generic NA, in Tier 1

**Class PA.**
- Limit recursion: NETSOR⊤⁺, identified with the program by T1a Thm C (Tier 1, no rank hypothesis). Polynomial nonlinearities of degree ≥ 2 are Tier 2: for them the theorem is conditional on (MB) (or on rank stability, if given (b) is used instead).
- Nonlinearities: polynomials, and x·1[κ > 0], 1[κ > 0], sign κ, |κ|, leaky relu, where every step argument κ is *cell-wise affine*: affine in the standardised base Gaussians on each cell of the current arrangement.
- Outer kernels: SGD / Muon outer products (moments times vectors), and sign(χ)sign(r)sign(s) at B = 1.

**Graph-checkable sufficient condition.** Track "degree ≤ 1 inside kink arguments": G-vars, piecewise-linear maps of degree-≤1 variables, products with indicators, and SGD / Muon / sign-B=1 updates of degree-≤1 rows. A product of two non-constant G-derived variables entering a kink argument is excluded.

**Members (Tier 1).** relu, leaky-relu and abs MLPs and resnets, LayerNorm / RMSNorm (scalar divisors), attention over fixed positions with non-gated values, means, and depth softmax, trained by:
- SGD ± momentum ± wd;
- Muon under H-Mu;
- sign descent at B = 1;
- Adam / Lion at k = 2, B = 1.

**Non-members.** Gated MLPs (SwiGLU) and Adam / Lion histories of length ≥ 2 or B > 1 outer integrals of signs, which produce curved boundaries. So for sign-type optimizers PA means B = 1 sign descent (any k) or Adam / Lion at k = 2, B = 1.

**Generic NA (GNA, hypothesis).** Every sign or step argument (kink arguments, scalar gradients read by sign / Adam / Lion, loss factors χ̊ inside sign(χ)sign(r)sign(s), normaliser energies) whose limit vanishes identically on a component of the current good set Ω_j is an exact structural zero, read identically at finite n. *Necessary:* Ex 2.4 (a zero-init scalar shift trained by sign descent at B = 1, ḡ ≡ 0 for all constants) is a PA member that violates it, and its limit is a two-point law on all of U₀. Every H_sym scalar gate or depth logit, and attention under H_unif, violates it the same way; those are the in-law cells (Prop 3.1, C9).

**Theorem.** For a PA program satisfying GNA, on a connected open domain U₀ of constants (lrs, multipliers, β's, wd, input coordinates, targets, init variances):
- There is an open Ω ⊂ U₀ with U₀∖Ω closed and null, on which every limit scalar and every ρ̄_k is real-analytic and NA (KinksOK) holds.
- On each connected component of Ω, each such function is ≡ 0 or vanishes only on a relatively closed null set. In one variable (η on an interval of Ω), its zeros are isolated.

*Proof (induction over instructions).* Invariant at stage j:
- Ω_j is open with closed null complement;
- the base Gaussian N ∈ ℝ^{M_j} is standard;
- there is a list of affine forms with coefficients analytic on Ω_j;
- each variable is, cell-wise, a polynomial in N with analytic coefficients;
- each scalar computed so far is analytic on Ω_j;
- every minor of the homogenised arrangement (Lemma P) is, on each component of Ω_j, either ≡ 0 or nonzero.

The instructions:
- **Moment.** A sum over cells of ∫_cell poly·γ, analytic on Ω_j by Lemma P.
- **MatMul.** New Ẑ with covariance from moments, which are analytic. Do an analytic Cholesky step with pivot² p_j(c). On a component, p_j ≡ 0 means the coordinate is dependent and is dropped; otherwise remove the closed null set Z(p_j). Ż uses population-regression coefficients, which are moments (given (a)), so it stays cell-wise affine.
- **Polynomial.** Trivial.
- **Step / relu of a cell-wise affine κ.** Add the forms κ_cell. Remove the zero sets of the new minors that are not ≡ 0. Remove the zero sets of nonzero constant parts of κ_cell whose linear part is ≡ 0; if the constant part is ≡ 0 too, the argument is an exact structural zero read identically, by GNA (a hypothesis, not a step of the proof). On the resulting set every step argument is atomless, so KinksOK holds and T1a Thm C identifies the limit with the recursion.
- **Outer kernels and scalar reads.** These reduce to moments times variables. Remove {χ̊ = 0}, {ḡ = 0} and {energies = 0} where these functions are ≢ 0 on the component; where one is ≡ 0, GNA makes it an exact zero read identically.

Each stage removes a relatively closed null set, so Ω := Ω_final has a closed null complement. A one-variable analytic function on an interval is either ≡ 0 or has isolated zeros. ∎

### 4.5 T1a conjecture (relu under SGD: analytic in η on (0,∞) off a discrete set)

- **Weak form PROVED** under GNA (Theorem 3.3 with c = η; relu nets under SGD are Tier 1): analytic on (0,∞)∖E. E = ∪_{j≤J}E_j, where E_j is discrete in (0,∞)∖∪_{i<j}E_i. So E is closed and countable with Cantor–Bendixson rank ≤ J, the number of instructions. On each component, (LA) at step k holds off a discrete set once ρ̄_k ≢ 0 there.
- **Non-analytic points in (0,∞) exist:** CE-3a under SGD has a C² kink at η* = β₀/(χ₀P(Z > −β₀)). A Model-D-type cancellation of a Gaussian coefficient at ηα = 1 gives flat terms e^{−β²/2α(η)²} (a vertex escaping to infinity in Lemma P).
- **Discreteness OPEN.** The precise obstruction: stage-(j+1) bad points could accumulate at a stage-j bad point η_s. Excluding this needs one-sided expansions of the stage-j functions at η_s (analytic + flat or Puiseux monomials) in a class with isolated zeros: a quasi-analyticity theorem for Gaussian polyhedral integrals with degenerating vertices. o-minimality would also suffice, but parametric multivariate Gaussian polyhedral integrals are not known to be definable in an o-minimal structure; the Pfaffian closure contains erf but is not known to be closed under parametric integration.

### 4.6 What remains OPEN for scale-invariant optimizers beyond PA

Adam histories of length ≥ 2 (Q₀ = Σag/√Σbg² is analytic off 0 but not piecewise polynomial), Lion's bilinear sign arguments, and B > 1 sign with non-Gaussian columns all make later kink arguments curved: for example h + ηF(r) with F(r) = E_s[sign⟨χ̊∘r, σ(s)⟩x(s)].

- The shear corollary still gives analyticity when each kink argument has its own fresh Gaussian coordinate with nonzero pivot and its shift has linear growth.
- It fails when two moving kinks share a fresh coordinate (max/min of moving thresholds), and CE-3b shows that growth or tangency at infinity breaks analyticity.

*Conjectured sufficient condition:* the boundaries are smooth and mutually transversal, the leading homogeneous parts have constant degree, and they are transversal on the sphere at infinity.

## 5. Item 4: certificates — PROVED (levels 0, 1)

**Theorem 4.** Assume Theorem 1's hypotheses for S at step k (Tier 1; C5(a) conditional on (MB)).
- **Level 0 (trained-part cells C1, C2, C4–C6).** If ρ̄_*(S) ≠ 0, where ρ̄_* is the explicit init-limit expectation of §2.1:
  - (LA) holds at step k for every t ∈ (0, t₀(k)) under NA_t, and in the δ-uniform form without it.
  - If the program is PA and satisfies GNA (Theorem 3.3), then on every component C of Ω ∩ (0,∞) meeting (0, t₀(k)), ρ̄_k ≢ 0. So (LA) holds deterministically at all t ∈ C off a discrete set. Other components (e.g. CE-3a's t > β₀/(k−1)) are not certified: the structural-zero pass on the sum's support decides them.
  - Where Lemma G applies (§4.2), ρ̄_* is analytic in the remaining constants. One nonzero evaluation at a point of the good set certifies all constants off a closed null set of that component, uniformly in k ≥ 2, β's and ε.
- **Level 1 (full cells with zero init limit, kink-free backward path; C7).** c₁ ≠ 0 implies ρ̄_k(t) = (k−1)c₁t + o(t) wherever ρ̄_k(t) exists (NA_t), so the same conclusions hold with k_S = 2. Unlike level 0 this is not sequential in t_n (C7). The descent identity gives c₁ ≠ 0 for the loss and, at B = 1, for the output.
- **Level 2 (mean-type cells C8; RMSNorm with kinks).** Level 1 is ≡ 0 (Prop 3.3), and the second-order coefficient contains flip-surface terms of the form p_{h₀}(0)·E[· | h₀ = 0⁺/0⁻] and p_R(0)·…: **OPEN**. The analogue of SGD's η-jet is therefore not a Taylor jet: ρ̄_k(t) has non-analytic terms at t = 0 (Ex 4.6: t^{3/2}).
- **In-law cells (C5b, C9), k = 2.** The certificate is Var ξ > 0, checkable because ξ is conditionally Gaussian under H_sym (T1b Thm 2.2 / Prop 3.1(i)), plus the descent identity of A1 (C9). **k ≥ 3:** where the regimes are finite and each regime program is deterministic (Prop 3.1), check per k that the regime law puts no mass on {ρ̄^e_k = 0}; K_S is a set, not a half-line. Elsewhere (C9 at k ≥ 3) **OPEN**.

## 6. §6.2: the combined end-goal theorem as the engine uses it

**Theorem E.** Take a program from the primitives in T1(a)'s Tier 1 (rows marked (MB) are conditional on it), trained by optimizer O at fixed batch (Adam: β₂ > 0 unless β₁ = 0), with H-scale, and a cell S with hypotheses as in the row below.
1. ρ_k(S) converges:
   - deterministically by (A) (T1a Thm C) under NA (for SGD and Muon, P448's existence results);
   - in law, F(ξ), **only** in the T1b Thm 2.1 / 2.2 cases: finitely many vanishing scalars at √n scale (T1a classes i/ii), Gaussian-linear in an init tensor or with finitely many regimes, NA of the blown-up program at a.e. z. That covers step 1 of H_sym gates / logits and of attention under H_unif (T1b Thm 3.4), and later steps of Thm 4.2-type programs. Vector-level failures (T1a classes iii/iv) and general later steps are a **sketch / OPEN**.
2. (LA) holds at the listed k:
   - for t ∈ (0, t₀(k)) (Theorem 1 / Theorem 4);
   - in the PA class under GNA, additionally at every constant of a component of Ω meeting small t, off a discrete set in η (Theorem 3.3);
   - except where the row says otherwise.
3. **k_S is a set.** The engine should record the set K_S of steps at which (LA) holds, not a threshold: K_S need not be upward-closed (Prop 3.1 for in-law cells; CE-3a for deterministic ones). The structural-zero pass runs on each sum's support, per step and per constant region, not only on its factors.
4. Models with an H_sym scalar gate or logit upstream of S violate NA₀(iii): the "D" entries do not apply to them as stated (§2.3, extension sketched).

Column key: D = deterministic, L = in law. "graph" = checkable from the graph and init specification; "law" = checkable from the init limit law.

| Cell S | SGD (± mom, wd) | Adam / sign (H_ε) | Lion (H_ε) | Muon (H-Mu) | Hypotheses (where checkable) |
|---|---|---|---|---|---|
| ΔW·x | 2, D (Thm 3.1 / P2 generic) | 2, D; ρ̄_* of §2.4 / C1 | 2, D (same ρ̄_*) | 2, D (P448 Thm 3.3 / 3.5) | NA₀(i) law (pivots); NA₀(ii) law (B = 1 automatic; B > 1: batch Gram ≻ 0, χ̊_u ≠ 0); live G₀ law; H_ε graph (exponents); β₂ > 0 unless β₁ = 0 graph |
| ΔWᵀ·dz (backward gain) | 2, D | 2, D | 2, D | 2, D | same; H_sym causes no obstruction |
| W₀·Δx_built | square W₀: no content (CLT and coherent gains coincide in order) | same | same | same | fan_in > fan_out: built-share liveness **OPEN** (sketch only); the engine keeps its `Propagation` reading (coherent gain on the built part). No k_S = ∞ is output |
| relu / φ change rule (φ globally Lipschitz) | 2, D if 1[h₀ > 0]T_h ≢ 0, else Ex 4.6 | 2, D, same test with T_h from sign G₀ (automatic for the layer's own W) | 2, D | 2, D | NA₀(i) law; liveness law |
| vector gates / products **(MB)** | 2, D (NC) | 2, D (NC: ‖T_gx₀ + g₀T_x‖ > 0) | 2, D | 2, D | NC law; conditional on (MB) |
| scalar gates, depth / router logits (H_sym) | 3, D | sign: 2, L (\|ρ\| deterministic); **(LA) fails at k = 3 w.p. ½** on an open set of t (Prop 3.1, S = ⟨Δy, u − ū⟩ with a trained bias). Adam: 2, L; at k = 3 the same failure on the curve β₂ = β₁(2+β₁) (c₂ = 1), (LA) holds at k = 3 off it in Prop 3.1's program | 2, L; **(LA) fails at k = 3 w.p. ½** on an open set of t (Prop 3.1) | n/a (scalars); matrix logits 2, L (T1b Thm 5.3) | H_sym graph; Var ξ > 0 law; H_ε at the CLT scale graph; K_S from the regime law, per k (law) |
| residual adds | 2, D (NC) | 2, D (NC) | 2, D | 2, D | NC law |
| RMSNorm projection ⟨y, dy⟩ (H_sym) | 2 if the first η-jet coefficient ≠ 0 (P448 certificate) | 2, D in ρ̄_k(t) (not sequential): c₁ ≠ 0, automatic for a final norm before the readout (descent identity); with kinks in the backward path, OPEN | 2, D (same) | 2, D (P448) | H_sym graph; kink-free path graph; c₁ law; NA_t |
| width / position / batch means of preactivations (zero-mean readout) | 3, measured (P448) | ≥ 3, D: first order ≡ 0 at every k (Prop 3.3); k_S = 3 OPEN (measured local order in t of mean_3: 1.5–1.8, C8) | same | ? | L3.10 hypotheses graph; NA₀ law |
| attention score change (H_ind, H_unif) | 3, D (L2, C1, P1) | 2, L (T1b Thm 3.4 + 2.2; Adam β₁: Prop 5.2); k ≥ 3: sketch, OPEN | 2, L (T1b Lion) | 2, L (T1b Thm 5.3: ⟨G, NS_K G⟩ > 0) | H_ind / H_unif graph; ξ nondegenerate law. Other layers: own update only (T1b Thm 5.1). Without H_unif: 2, D by Thm 1 |
| odd-network centring / means, symmetric cells (Thm 3.11) | ∞ | ∞ (Thm 3.11(a)) | ∞ | ∞ | involution graph |
| CE1 (mean-blind attention, C1 = c1) | ∞ | OPEN (CE1's mechanism uses linearity in the gradient) | OPEN | OPEN | data subvariety law |
| training-created disjoint supports (CE-3a) | K_S = {k < threshold(t)}: factors live (k_S = 2 from factors) but S ≡ 0 beyond | same (sign: k < 1 + β₀/t) | same | same | structural-zero pass on the sum's support, per step and constant region |

Where each hypothesis is checked:
- **From the graph:** j₀, the sum's support per step and constant region (CE-3a), GNA (identically vanishing arguments must be exact zeros), Tier 1 vs (MB) (growth of each kernel), H_sym, H_ind, H_unif, the ε exponent against the gradient exponent (H_ε, at both the training and the CLT scale), whether a gradient is a backward·forward width sum (in-law cells), the PA class (degree tracking), bias correction and β's (β₂ > 0 unless β₁ = 0; the Adam atom curve).
- **From the init limit law:** atomlessness of kink arguments (pivots), batch Gram ≻ 0, active-set sums ≠ 0, liveness, ρ̄_* ≠ 0, c₁ ≠ 0, Var ξ > 0, the regime law's mass on zero-limit regimes per k (in-law cells), and the analytic good set Ω (minors).
- **Never from a training run.**

## 7. Lean and next steps

**Formalisable now.**
- Lemma 1.1 (sums of the bias-correction weights; Lion coefficient).
- Lemma 1.5 (diagonal argument).
- The finite-n half of the descent identity (forward-mode = reverse-mode on the a.e. derivative).
- Prop 3.1(i), conditional Gaussianity of √n⟨R, v⟩/n, and the exact sign arithmetic of Prop 3.1(iii) (Δα₂/t = −(s₁ + c₂s₂) and the χ₁ root conditions).
- CE-3a (finite-n disjointness).
- Lemma G (Mathlib: `hasDerivAt_integral_of_dominated_loc_of_deriv_le`, then `DifferentiableOn.analyticAt` over ℂ).

**Not cleanly formalisable yet.** Lemma P needs polytope face lattices and barycentric triangulations, which are absent from Mathlib. Theorem 1 additionally needs (A).

**Most valuable next result.**
1. A *second-order small-η jet for sign-type optimizers with flip-surface terms*. It would make k_S = 3 for mean-type sums a theorem (C8), close C7 with kinks, and is the true analogue of SGD's jet certificate.
2. A pivot-slope lemma: NA₀ ⇒ NA_t for small t, which makes Theorem 1(e) free of NA_t outside PA.
3. Built-share liveness (C3) for fan_in/fan_out → ∞: the one cell where the engine's `Propagation` reading is sensitive and no limit theorem exists.
4. Removing (MB) (T1a §3.3): it would move gates / GLU and polynomial φ from conditional to PROVED.
5. A quasi-analyticity theorem for Gaussian polyhedral integrals with degenerating vertices. It would settle T1a's discreteness and extend Theorem 3.3 to curved, transversal-at-infinity boundaries.

## Changes after referee

**Must-fix.**
- **M1 (accepted).** Added T1(a)'s Tier-1 scope paragraph. Theorem 1 and the C1, C2, C4, C6, C7, C8 rows are PROVED for globally Lipschitz φ, norms, attention over fixed positions, residuals, means and sign/Adam/Lion-trained gains; products, polynomial φ, C5(a) and Lemma 1.3's polynomial quotient bound are conditional on (MB).
- **M2 (accepted).** (B) is no longer used as stated. Prop 3.1 cites T1b Thm 2.2 (and 2.1 for exact sign); C9 at k = 2 cites T1b Thm 3.4 + 2.2, with Thm 5.1 / Prop 5.2 / Lion / Thm 5.3 for the extensions. C9 at k ≥ 3 and Thm E item 1 beyond the Thm 2.1 / 2.2 cases are now sketch / OPEN.
- **M3 (accepted).** Gate refutation repaired with a zero-init trained bias and S = ⟨Δy, u − ū⟩. Re-derived the limits, including χ₁(t, s₁) → 1.1968t − 0.1410s₁t² − 1, and re-ran (`t1c/gate3.py`, n = 2·10⁵) for sign, Lion, Adam on the curve and Adam (0.9, 0.999). Adam (0.9, 0.999) limits corrected to {1.744, −0.256}; the n = 3000 values are labelled finite-n. Strengthened beyond the referee: for sign / Lion / Adam-on-curve the failure holds with probability ½ for t ∈ (0, 0.766) ∪ (0.940, 7.55), and ρ̄₃ ≡ 0 deterministically on (0.766, 0.940) (both regimes zero; measured at t = 0.85).
- **M4 (accepted).** Table row fixed: sign fails at k = 3 with probability ½ on an open set of t, like Lion; Adam only on its curve.
- **M5 (accepted).** Thm 3.3 now assumes generic NA (shown necessary by Ex 2.4) and identifies limits through T1a Thm C (Tier 1; polynomial φ under (MB) or rank stability). §4.5, §2.3's remark on Theorem 1(e) and Theorem 4 / Theorem E inherit it, with PA's restriction to B = 1 (Adam / Lion only at k = 2) stated.
- **M6 (accepted).** C3's "k_S = ∞, PROVED" withdrawn. The cell is moot for square W₀; the engine's `Propagation` reads the built part with the coherent gain; built-share liveness for fan_in > fan_out is OPEN (sketch only). The table no longer outputs k_S = ∞, and the inequality was dropped from the Lean list.
- **M7 (accepted).** Adam requires β₂ > 0 unless β₁ = 0, stated in §1, Lemma 1.1, Lemma 1.3, §2.3 and Theorem E.
- **M8 (accepted, with one remark).** CE-3a is relabelled. It refutes "(LA) at every k ≥ k_S with j₀ computed on the factors" (every optimizer, SGD included), not the per-component dichotomy. *Remark:* it does meet the prompt's literal counterexample wording ("a zero on a set of constants with nonempty interior that no symmetry explains"). I do not count it against the dichotomy or T2, because its zero is an exact, graph-checkable structural zero of the sum.

**Should-fix.**
- **S1 (accepted).** NA₀(iii) now states that it excludes H_sym gates and logits upstream of S. The regime-mixture extension is a sketch, with the reason: it holds for ρ̄^e_k(t) only and needs per-regime NA₀(iii) (§2.3; Theorem E item 4).
- **S2 (accepted).** Dead-row remark split. The t → 0 vanishing is rigorous (T1a Thm A(iv), bounded kernels after M7); the O(t) contribution at fixed t is heuristic.
- **S3 (accepted).** Level 1 (C7, Thm 4) is stated for ρ̄_k(t) with NA_t, with a proof via the quotient scalar and Lemma 1.5(ii) and the reason it is not sequential.
- **S4 (accepted; one refinement).** CE-3b is attributed to my own candidate condition, marked consistent with the dichotomy (analytic for c ≠ 0), and shown realisable, with its role stated: the degree-≤1 rule is needed. *Refinement:* at init the realisation is a frozen program, so T1a §3.1(a) gives the limit without (MB), even though square has growth 2.
- **S5 (accepted).** The replacement is now general: (LA) per k from the regime law, with K_S a set (Prop 3.1, Thm 4, Theorem E item 3). The Σc_m s_m formula is marked program-specific.
- **S6 (accepted).** sim4 now reports local exponents of 1.77 and 1.54; t^{3/2} terms are not excluded and k_S = 3 stays OPEN.
- **S7 (accepted).** The Thm 4.1 factor changes the constant only.
- **S8 (accepted).** The bias-correction wording is aligned with T1b verdict 5(ii).

