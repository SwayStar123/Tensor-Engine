# P452 — Five gaps between P450 and the engine: vocabulary cross-entropy, onset with sums, fresh batches, the trained CLT for AdamW, and ε at the CLT scale

You are a research mathematician (probability, Tensor Programs, empirical processes, ODE comparison). An engine derives
width-scaling exponents for neural networks from theory alone. A refereed answer (P450, summarised in §3) settled much
of when training aligns each width sum. Five of its results do not yet cover what the engine meets. **Close these five gaps.**
Everything you need is below; you see nothing else.

Rules:
- Label every claim **PROVED** (complete enough for a referee), **REFUTED** (with an explicit counterexample and the
  strongest true replacement) or **OPEN** (what you could show, and the precise obstruction).
- For each target aim at the complete end-goal theorem below, not the next increment. Then go further: generalise,
  harden, turn hypotheses into conditions checkable from (graph, optimizer, init law, data law), and say what else is
  most valuable.
- Mark each hypothesis *necessary* (with an example showing it cannot simply be dropped) or *for convenience*.
- State theorems precisely enough to formalise in Lean 4 + Mathlib: every hypothesis explicit, every limit's mode
  (a.s., in probability, in law) and order of limits (n → ∞ before t → 0, or sequential) stated, no "standard
  arguments" at a central step. Cite outside results with their exact statement and hypotheses.
- The givens of §3 are refereed: use them, do not re-derive them. Results marked *unrefereed* are suggestions to check.
- Targets are ordered by value (§4); spend effort accordingly. Numerical checks are welcome as confirmation, never as
  proof; give scripts and seeds.

## 1. Why this matters

The engine computes, for each width sum S (a contraction over a growing axis) at each training step k, an order of
magnitude: **aligned** (law of large numbers: the sum is n times the product of its factors' rms) or **unaligned**
(central limit: √n times). It must never fill in a constant from a run. P450 showed that the steps at which a sum is
aligned form a set K_S, not a half-line, and supplied certificates for k ∈ K_S and K_S = ∅. Five engine changes wait on
mathematics P450 did not do:
- **T1.** The final-norm projection ⟨y, dy⟩ is certified aligned from step 2 by an Euler identity when the output is
  1-homogeneous in y. P450 proved it for one scalar output per example; language models have a V-way softmax
  cross-entropy over a vocabulary.
- **T2.** Quantities that start below their steady order grow at a rate the engine writes as a monomial. P450 proved an
  exact onset window for one monomial per quantity; the engine's increments are sums of monomials.
- **T3.** P450 trains on one fixed batch. The engine assumes a fresh batch at every step.
- **T4.** Where a sum is unaligned the engine may read it at CLT size only if a trained-program CLT holds. P450 proved one
  only for SGD / Muon on matrices; the release models train every hidden matrix with AdamW.
- **T5.** Sources whose initial gradient has limit 0 step "in law" only if Adam's ε is below the gradient's CLT size. The
  engine sizes ε at the trained gradient. Which comparison is right, step by step, is not settled.

## 2. Setting

### 2.1 Programs and training

Width n → ∞; along a scaling ray every growing size is a fixed power of n. Square matrices W with iid N(0, σ_W²/n)
entries, mutually independent, each used any number of times as W or Wᵀ. Initial vectors with iid rows (Gaussian init,
input layers Uξ with U ∈ ℝ^{n×d}, readouts, biases). Instructions (NETSOR⊤⁺ / NE⊗OR⊤): MatMul g = Wx or Wᵀx; Nonlin
x_i = φ(g¹_i, …, g^m_i; θ) rowwise; Moment θ = (1/n)Σ_i ψ(g_i; θ′) (scalar feedback); OuterNonlin
y_i = n^{−r}Σ_{j₁…j_r} ψ(x_i; x_{j₁}; …; x_{j_r}; c). The Master Theorem gives each vector a limit random variable
Z = Ẑ + Ż (Ẑ Gaussian, Ż the transpose correction) and each scalar a limit θ̊: the **TP limit**.

**Fixed-batch training (P450's setting).** k steps on one batch of B inputs ξ_u ∈ ℝ^d (d fixed), fixed numbers of
positions. Loss factor χ_u = ℓ′(f(ξ_u), y_u). A matrix gradient is a finite sum of outer products
G = n^{−1}Σ_u χ_u r_u s_uᵀ (backward rows r_u, forward columns s_u). Step m (m = 1, 2, …) reads θ_{m−1} and writes
θ_m. A statistic "at step k" reads θ_{k−1}. Learning rates η_p = t·η̂_p with t > 0 a common factor and η̂ fixed;
"small η" means t → 0.

**Fresh-batch training (FB, the engine's setting).** Step m uses a batch of B inputs ξ^{(m)}_1, …, ξ^{(m)}_B drawn iid
from a data law ν on ℝ^d (with labels), independent of the init and of the other steps. Statistics are read either on
the current batch or on a further independent input (a "fresh input"). ν may be continuous, or atomic: tokens are
one-hot vectors, so events such as ξ ⊥ ξ_u have positive probability.

### 2.2 Optimizers

Per entry, bias-corrected Adam at step m with history g_1..g_m: a_l = (1−β₁)β₁^{m−l}/(1−β₁^m),
b_l = (1−β₂)β₂^{m−l}/(1−β₂^m), Q_ε(g) = Σ_l a_l g_l/(√(Σ_l b_l g_l²) + ε) (torch's ε outside the root); Q₀ the ε = 0 map
with 0/0 := 0. Require **β₂ > 0 unless β₁ = 0** (else the map is unbounded). AdamW adds decoupled weight decay:
W ← (1 − tη̂λ)W − tη̂ Q_ε(…). Sign descent is β₁ = β₂ = 0. Lion: sign(β₁m + (1−β₁)g), then m ← β₂m + (1−β₂)g. Muon:
momentum, then K fixed quintic Newton–Schulz steps on M/‖M‖_F. Sign / Adam at ε = 0 / Lion / Muon are 0-homogeneous in
the gradient ("scale-invariant"). Applied entrywise to an n×n matrix, an Adam / sign / Lion update read on a vector is an
**Outer** instruction: (ΔW x)_i = −(tη̂/n)Σ_j Q((G^{(l)}_{ij})_{l≤m}) x_j, a kernel in a row variable and a column
variable. For B = 1 at step 1 it factors as sign(χ)sign(r_i)sign(s_j) (rank one).

**ε regimes (T1b).** The engine's ε has its own width exponent. Let s_n be the training-scale size of the gradient
entries ε is added to. **H_ε**: ε_n/s_n → 0. For a gradient whose limit is 0 and whose fluctuation is CLT-size,
n^{−½}u·M with u a blown-up (√n-scaled) scalar and M at scale s_n: positive homogeneity gives Q_{ε_n}(n^{−½}uM) = Q_{√n ε_n}(uM), so three regimes:
- √n ε_n/s_n → 0 ("H_ε at the CLT scale"): germ Q₀(uM); NA is needed in the blow-up;
- √n ε_n/s_n → ε̃ ∈ (0, ∞): continuous kernel Q_ε̃(uM); the limit is in law, no NA needed;
- √n ε_n/s_n → ∞: damped; the step is ≈ g/ε_n, degree 1, and vanishes relative to the training scale.

### 2.3 Alignment and K_S

For a contraction S at step k: a scalar S = Σ_{i≤n} a_i b_i has ρ_k(S) = S/(n·rms(a)·rms(b)); a matrix–vector
S_j = Σ_i A_{ji}b_i has ρ_k(S) = rms_j(S_j)/(n·rms(A)·rms(b)). ρ̄_k(S) is its limit in probability when deterministic.
For an Adam / sign-type A_{ij} = n^{−1}ψ(r_i, s_j): ρ̄ = ‖E_s[ψ(r, s)Z^b(s)]‖_{L²(r)}/(‖ψ‖_{L²(r⊗s)}‖Z^b‖).
- **(LA) at step k**: |ρ_k(S)| is bounded away from 0 in probability (∀δ ∃c > 0: P(|ρ_k(S)| ≥ c) ≥ 1 − δ for large n).
  This admits random limits without an atom at 0.
- **K_S(t)** := {k ≥ 2 : (LA) holds at step k}. "Aligned" = k ∈ K_S; "never aligned" = K_S = ∅ (formerly k_S = ∞).
- **Live**: a factor with ‖Z‖ > 0.

### 2.4 Hypotheses used by the givens

- **H_sym**: the readout R is symmetric in law (R ↦ −R), independent of everything else, and the output → 0 at init.
  Then every width sum (1/n)⟨dz, a⟩ of a backward against a forward vector at θ₀ has limit 0 (L1).
- **H_unif**: attention scores at scale 1/n (uniform attention at init). **H_ind**: W_Q, W_K independent.
- **NA₀** (no atoms at init): (i) every kink argument at θ₀ has an atomless limit or is an exact structural zero read
  identically; (ii) for each trained tensor, writing G₀(r, s) = Σ_u χ̊_u ι_u(r)w_u(r)κ_u(s)σ_u(s) (ι, κ products of
  indicators, w, σ continuous) and A(r, s) = {u : ι_uκ_u = 1}: P(A ≠ ∅, Σ_{u∈A}χ̊_u w_u σ_u = 0) = 0, and an A = ∅ row
  passes only as an exact finite-n zero; (iii) scalar-parameter init gradients have nonzero limits and normaliser
  energies positive limits. **NA_t**: NA at the trained points θ₁..θ_{k−1}.
- **(L)**: every trained tensor entering S has a live init gradient.
- **(RS)** rank stability: for each W and orientation, every MatMul input is either retained (the limit Gram of the
  retained inputs, it included, is nonsingular) or an exact linear combination of earlier retained inputs.
- **Tier 1**: Nonlin / Outer kernels of linear growth, Moment kernels of growth ≤ 2 (globally Lipschitz φ: relu, GELU,
  SiLU, tanh; norms; attention over fixed positions; residual adds; bounded optimizer kernels times a linear factor).
  Beyond Tier 1 the Master Theorem needs (RS_lim): limit Grams of each two-sided matrix's query families nonsingular
  after structural zeros. Programs whose kernels and backward derivatives are all pseudo-Lipschitz need neither.
- **Row-wise class 𝒫**: programs trained by SGD ± momentum ± weight decay or Muon (H-Mu) on matrices and by any entrywise
  rule on vectors and scalars. Entrywise rules (Adam / sign / Lion) on hidden matrices are excluded: they are Outer.

## 3. Givens (P450, refereed)

### 3.1 Small-η alignment, the descent identity, the Euler identity (for T1, T3)

- **Lemma 1.1 (constant histories).** For a history (g, …, g) with g ≠ 0, bias-corrected Adam, sign and Lion all give
  sign g, and Q₀ is continuous there. So at fixed batch and small η every step's update tends to a positive multiple of
  sign G₀: no momentum cancellation.
- **Tangent.** T_Y := the derivative of a forward vector Y at θ₀ along D^{(1)} := (−η̂_p sign G₀^p)_p, computed by the
  tangent recursion (frozen W: W₀T_x; trained W: W₀T_x + Ψ_W[x₀], Ψ_W[x₀](r) = −η̂_W E_s[sign G₀^W(r, s)Z^{x₀}(s)];
  T(φ(x)) = φ′(Z^{x₀})T_x; products by Leibniz; RMSNorm: (T_x − Z^{x₀}E[Z^{x₀}T_x]/E[(Z^{x₀})²])/‖Z^{x₀}‖).
- **T1c Theorem 1 (small η, sign / Adam / Lion, fixed batch, Tier 1, NA₀, (L), H_ε).** For every k ≥ 2:
  (a) for every t_n ↓ 0, ρ_k(S)(t_nη̂) → ρ̄_*(S) in probability, ρ̄_* the init-limit correlation of the limit factors
  (a forward trained part has limit factor (k−1)T_Y; a matrix trained part has kernel −(k−1)η̂ sign G₀);
  (b) ρ̄_* is independent of k ≥ 2, β₁, β₂ and ε; (c) where ρ̄_k(S)(tη̂) exists, it → ρ̄_* as t → 0⁺; (e) if ρ̄_* ≠ 0
  and NA_t holds, (LA) holds at step k for t ∈ (0, t₀(k)). **Corrected Thm 4.1** (ΔW·x, B = 1):
  ρ̄_* = |E[sign(Z^{x_u})Z^{x(ξ)}]|/(P(Z^{x_u} ≠ 0)^{½}‖Z^{x(ξ)}‖); for general B with Gaussian columns of Gram C, the
  row function F(r) = √(2/π)⟨χ∘r, C_{·ξ}⟩/((χ∘r)ᵀC(χ∘r))^{½} is nonzero in L²(r) iff C_{·ξ} ≠ 0.
- **Lemma 1.5 (diagonal).** If X_n(t_n) → L in probability for every t_n ↓ 0, then ∀δ ∃t₀ ∀t < t₀:
  limsup_n P(|X_n(t) − L| > δ) ≤ δ; and if X_n(t) → L(t) for each t, then L(t) → L.
- **Descent identity (T1c Prop 3.2).** Under Theorem 1's hypotheses, (L(θ_{k−1}(t_n)) − L(θ₀))/t_n →
  −(k−1)Σ_p η̂_p E|G₀^p| (normalised units: E_{r⊗s}|G₀| for matrices, E|g₀(r)| for vectors, |ḡ| for scalars). For B = 1
  the same for the output: Δf/t → −(k−1)sign(χ̊)Σ_p η̂_p E|∇_p f|. *Proof:* the quotient program's limit is the
  finite-n tangent at θ₀, i.e. forward-mode AD, which equals ⟨∇L(θ₀), D^{(1),n}⟩ a.s.; with D^{(1),n}_p =
  −η̂_p G/(|G| + ε_n) this is −Σ_p η̂_p ΣG²/(|G| + ε_n) → −Σ_p η̂_p E|G₀^p|. For B > 1 the first-order change of example
  v's output is −Σ_p η̂_p E[∇_p f_v · sign(Σ_u χ̊_u ∇_p f_u)]: a cross term with no sign guarantee.
- **Euler identity (R2-C §3.1, PROVED, finite n, any program).** If the output f_u is positively p-homogeneous in the
  norm output y_u (all else fixed) and locally Lipschitz, then a.s. ⟨y_u, dy_u⟩ = χ_u⟨y_u, ∇_y f_u⟩ = pχ_u f_u.
  - p = 1 (bias-free relu / leaky relu / abs / linear / residual sums within the y-branch up to a linear readout):
    K_S ⊇ {2, 3, …} at small η, B = 1. *Argument:* ⟨y, dy⟩/n = χf exactly; apply Lemma 1.5(ii) to
    X_n(t) = (f_{k−1} − f₀)/t, which converges sequentially to −(k−1)sign(χ̊)Σ_p η̂_p E|∇_p f| and to f̄_{k−1}(t)/t at
    fixed t (f̄₀ = 0); with χ̄_{k−1}(t) → χ̊ ≠ 0 the limit numerator is −(k−1)|χ̊|Σ_pη̂_pE|∇_pf|·t + o(t) ≠ 0, wherever
    ρ̄_k(t) exists (NA_t). A statement about ρ̄_k(t) (n → ∞ first), not sequential: ⟨y₀, dy₀⟩/(nt_n) = O_P(n^{−½}/t_n).
  - p = 0 (every path from y meets a scale-invariant normaliser first): ⟨y, dy⟩ ≡ 0, K_S = ∅.
  - Pre-norm residual branch g(y) joining the stream: ⟨y, dy⟩ = ⟨g(y), dx_{l+1}⟩ exactly; no sign guarantee.
  - Otherwise: the level-1 coefficient c₁ with flip-surface terms (Thm K1, FGR₁ cells); never read a sign-type level-1
    zero as K_S = ∅.
- **L1 / Theorem E item 4.** Under H_sym the init limit of ⟨y, dy⟩ is 0; a scalar gate or logit with zero-limit init
  gradient upstream makes downstream cells in law.

### 3.2 The onset LP (for T2)

Model (one monomial per row): ẋ_i = c_i(t, x)Π_j x_j^{A_ij}, A ≥ 0, c_i ∈ [c₋, c₊] ⊂ (0, ∞) (any absolutely continuous
solution), x_i(0) ∈ [a, b]·n^{−d_i}, d_i > 0; onset T = first time max_i x_i ≥ ε₀ (ε₀ < 1 fixed).
- **Definition.** σ*(A, d) := max{σ : (A − I)δ ≥ σ1, 0 ≤ δ ≤ d} = min_{y∈Δ} Σ_i d_i[((Aᵀ − I)y)_i]_+ (Δ the simplex;
  strong duality; σ* ≥ 0).
- **Theorem 1.1 (R2-G, PROVED).** For every A ≥ 0: c·n^{σ*} ≤ T ≤ C·n^{σ*}log n, both ends attained;
  T ≤ (Σ_i y_i d_i + o(1))n^{σ*}log n/(c₋a^{Σw⁺}) for any dual optimum y, w = (Aᵀ − I)y. *Lower bound:* bootstrap with
  B_i = 2bn^{−δ*_i} (δ*_i > 0) or ε₀/2 (δ*_i = 0). *Upper bound:* Φ = Σ_i y_i log x_i; Jensen gives
  Φ̇ ≥ c₋e^{wᵀu} ≥ c′n^{−σ*}. *Euler steps* x_{k+1} = x_k + ηc_iΠx^A: same bounds, by the convexity of
  v ↦ log(1 + ηc₋e^v); ≤ Cn^{σ*}log n/η steps.
- **Cor 1.2.** With α := (A − I)⁻¹1 > 0 and I* = argmin d_i/α_i: σ* = min_i d_i/α_i iff some y ≥ 0, y ≠ 0 has
  (Aᵀ − I)y ≥ 0 supported in I*.
- **Prop 1.3 (no log).** α > 0, c_i ≥ c₋, A_ij ∈ {0} ∪ [1, ∞), and the activation closure of I* (repeatedly add j with
  A_jj = 0 whose other inputs are in the set) is everything: T = Θ(n^{σ*}).
- **Counterexamples.** A = [[0,3],[1,2]], d = (1,10): T ≍ n^{11} (not n², not the Perron rule);
  A = [[0,0,2],[1,0,2],[0,1,0]], d = (1,10,10): T/n^{11/3} → 3.210196; A = [[0,2],[1,1]], d = (1,10): T/(n ln n) → 9
  (the log is real); A = [[0,3],[1,0]], d = (1,2): T/n^{½} → 2.204879.
- **Gain-1 components** (rows with A = e_i, linear growth): onset ½ ln n/ln r + O_P(1) with r = κ* − 1, proved for
  finitely closed programs, deep linear μP nets and two-layer nonlinear μP nets, and only when the loop gain κ* > 2
  (κ* < 2: no onset). Deep nonlinear: OPEN (needs a quantitative Master Theorem; out of scope here, §5).

**Engine rows.** Along a ray, each quantity q_i left below its steady order at the engine's fixed point has a per-step
increment that the engine writes as a max-plus sum of monomials: ord Δq_i = max_{m∈M_i}(b_{im} + Σ_j A^{(m)}_{ij} ord q_j).
In normalised units x_i = q_i/steady_i this is Δx_i ≍ Σ_{m∈M_i} c_{im}·n^{−e_{im}}Π_j x_j^{(A^{(m)})_{ij}}, with
A^{(m)} ≥ 0, offsets e_{im} ≥ 0 (0 for terms leading at the steady state), deficits d_i = steady_i − fixed_i > 0, and
coefficients c_{im} whose sign and lower bound rest on alignment (k ∈ K_S of the sum each term reads). Quantities at
their steady order are constants. The engine's step is a unit Euler step (η fixed, not small).

### 3.3 Certificates and models (for T3)

- **Theorem E (P450's combined theorem), items 2–3.** At a deterministic cell, (LA) holds at the listed k for
  t ∈ (0, t₀(k)) when the init-limit certificate is nonzero (level 0: ρ̄_* ≠ 0; level 1: c₁ ≠ 0 with flip-surface
  terms; level 2 on FGR₂ cells or in MM) and NA_t holds. K_S is a set: (LA) is decided per k; the structural-zero pass
  runs on each sum's support per step and per region of constants. Cells: ΔW·x, ΔWᵀ·dz, relu change, residual adds,
  vector gates: 2 ∈ K_S, deterministic, small η. ⟨y, dy⟩: §3.1. Width / position / batch means of preactivations
  (zero-mean symmetric independent readout, zero-init biases): first order ≡ 0 at every k (T1c Prop 3.3), so
  2 ∉ K_S; 3 ∈ K_S in the minimal model MM below. Scalar gates / logits under H_sym: 2 ∈ K_S in law.
- **C1 (identity).** A one-parameter linear group e^{sA} on the tensors of S with S = ⟨Ax, ∇_x L⟩ and L(e^{sA}x) ≡ L
  (normaliser scale, LayerNorm shift, softmax shift, weights whose only consumer is a scale-invariant normaliser):
  S = 0 at every n, θ, k.
- **C2 (character support over GF(2)^P).** Each init tensor with centred symmetric law gets a generator e_p; propagate
  Fourier supports over the unrolled forward, backward and update program (linear use of W: shift by e_W; sum: union;
  bilinear: sumset; polynomial Nonlins expanded with exact cancellation; any nonlinear map: span; odd maps on a coset
  c + V, c ∉ V: c + V; all optimizer maps are odd). Certificate: disjoint supports of the two factors. Sound at every k
  (deterministic limits by Lemma 3.9: a statistic with symmetric law and a deterministic limit has limit 0; in-law
  limits with characters fixing the regime variable).
- **C3 (reflections fixing the data).** An orthogonal involution O of input space with Oξ_u = ξ_u for every input
  (only signed coordinate permutations when the input layer is trained entrywise), acting U ↦ UO, adds a generator to
  C2. It certifies, e.g., ΔW·x(ξ) never aligned for odd φ, no biases, ξ ⊥ every training input, under SGD / Muon.
- **C6 (row-permutation centring).** S = ⟨a, r − r̄1⟩ with a W-free and r_i = F(W_{i·}, 𝒢) for one fixed F (𝒢 = all
  other init tensors and inputs): S/n → 0 in probability (E[S | 𝒢] = 0; also with 𝒢-measurable CLT-scale scalars).
- **C8 (regime signs).** A scalar ζ_n = Ψ_{e_n}(sign A_n¹, …, sign A_n^r) with a finite regime label e_n,
  A_n^i − Ā^i_{e_n} → 0, every Ā^i_e ≠ 0, and Ψ_e(sign Ā_e) = 0 for every e: ζ_n → 0 in probability.
- **Tight-coefficient rule.** S/n = Σ_j c_jT_j + o_P(1) with tight random c_j and each T_j certified ⇒ S/n → 0.
- **Lemma F.** T_n → c in L¹ and finite or compact groups G_n of law-preserving maps (|G_n| may grow) with
  avg_{G_n} T_n∘τ = 0 a.s. ⇒ c = 0.
- **M4 (Lion, relu, frozen readout; exact).** In MM with b = 0 and Lion: on {χ₀, …, χ_{j−1} < 0}, at every finite n,
  (1/n)Σ_i(h_{j,i} − h_{0,i}) = jtc_n(1/n)Σ_i sign(v_i)1[h_{0,i} > 0]: every row's gradients are nonnegative multiples
  of one vector −sign(v)x, so the Lion argument keeps one sign. K_S = ∅ on that set of t.
- **MM (minimal model).** B = 1, test = train, frozen x with mean|x| → α > 0, h = Wx, f = n⁻¹vᵀψ(h), MSE, W and v
  trained (lrs tη̂_W/n, tη̂_v), ψ relu or in 𝒮 (C³, sign ψ(g) = sign g, ψ′ with one simple zero g* < 0: SiLU, GELU).
  Exact row reduction: every update is (row scalar)·sign(x_j). Mean-type cell at k = 3 has leading order t² for sign
  and Lion and t² log(1/t) for Adam with β₁ ≠ β₂, with explicit positive coefficients (b = η̂_v > 0), so 3 ∈ K_S.
- **Program G.** x = relu(Uξ), u = relu(Wx) (U, W frozen), zero-init trained bias c ∈ ℝⁿ and scalar α, y = x + αu + c,
  f = (1/n)⟨R, y⟩ with R ~ N(0, 1) trained, loss ½(f − 1)², B = 1, η̂ = 1. S = ⟨Δ₃y, u − ū⟩. Step 1:
  s₁ = −sign⟨R₀, u⟩ = ±1 w.p. ½; χ₁ → χ̄₁(t, s₁) = 1.19683t − 0.141047s₁t² − 1; s₂ → sign χ̄₁; Δα₂/t → −(s₁ + c₂s₂)
  (c₂ = 1 for sign / Lion; √(1+β₂)/(1+β₁) for Adam). For c₂ = 1, (LA) fails at k = 3 w.p. ½ for t < 0.766 and
  0.940 < t < 7.55, and w.p. 1 on (0.766, 0.940) (C2 + C6 + C8 + tight coefficients).
- **W₀·Δx_built (R2-G Thm 2.1).** For the first upstream update on one sample, one use per matrix, W₀ iid Gaussian
  n_out × n_in, fan_in = κ fan_out: ‖W₀b‖² = ⟨a, b⟩² + ‖W_⊥b‖² exactly (a = W₀ᵀĝ); the built share is live iff
  E[Zψ(Z, ζ)] ≠ 0, true for every odd nondecreasing step map ψ ≢ 0. Later steps and batches: OPEN.
- **Growing batch (T3 Prop 3.1, R2-F Thm 4.1 / Cor 4.2).** With P = n^c iid inputs: at layer 1 at init the batch mean is
  coherent (γ = 1) iff M = E_{ξ,ξ′}K(ξ, ξ′) > 0, and incoherent (γ = ½) if the population mean vanishes exactly at every
  n. For trained two-layer mean-field nets (full-batch GD, bounded data), E|S/P − c|_n ≤ C^k(n^{−½} + P^{−½})K₁, so
  γ = 1 iff the population coherent part M_k ≠ 0, else γ ≤ max(½, 1 − 1/(2c)). Deep nets: OPEN.

### 3.4 The trained CLT (for T4)

- **Lemma R (exact iid-row law).** For a program in 𝒫 and a MatMul g = Wx with earlier forward inputs X (answers Y = WX)
  and transposed inputs U (answers V = WᵀU), on full column rank, given everything computed before g:
  g =_d Yc + Ud + s(e − Uβ), c = (XᵀX/n)⁻¹(Xᵀx/n), d = (UᵀU/n)⁻¹(Vᵀ(x − Xc)/n), s² = σ²‖x − Xc‖²/n,
  β = (UᵀU/n)⁻¹(Uᵀe/n), e ~ N(0, I_n) fresh. Hence every vector is x_i = X(ω_i; ϑ_n) and every scalar an empirical mean
  of such rows or a map of earlier scalars, with ω_i iid. The population version is the TP limit.
- **Lemma Z (sequential plug-in CLT).** ϑ_{n,k} = P_n h_k(·; ϑ_{n,<k}) or S_k(ϑ_{n,<k}); if h_k is C¹ in ϑ with
  |h_k| + |∇h_k| ≤ M_k(ω), EM_k² < ∞, and S_k is C¹: √n(ϑ_n − ϑ̊) = 𝔾_n IF + o_P(1), IF_k = h_k − ϑ̊_k + Σ_{l<k}J_{kl}IF_l.
- **Theorem 1 (PROVED).** Programs in 𝒫 with C¹ polynomially bounded maps, (RS), Gaussian matrices, n-independent
  constants: √n(Θ_n − Θ̊) ⇒ N(0, Var IF), **centred at the TP limit** Θ̊; transpose terms change the covariance only.
- **Lemma Z′ / Theorem 3 (PROVED).** C¹ replaced by (BL) (an L² bracketing modulus P sup_{|ϑ−ϑ′|≤r}|Δh|² ≤ Cr^α) and
  (D) (the population map ϑ ↦ Ph_k(·; ϑ) differentiable at ϑ̊). Each discontinuity adds a flip-surface Jacobian term
  E[(h₊ − h₋)δ(κ)∂κ]. Prop 4.2: (BL), (D) hold when every kink argument is κ = B(ω′; ϑ) + s(ϑ)z with z the fresh
  innovation of its MatMul and s̊ ≠ 0 (single kinks; nested kinks a sketch). Adam rows satisfy them when two history
  entries carry independent innovations, or one at k = 0.
- **Prop 4.4 (D fails ⇒ other rates).** (1/n)Σ sign(a_i + ξ/√n): a = Z₁Z₂ (log-singular density) gives rate √n/log n;
  a = Z³ gives n^{1/6} and a non-Gaussian limit; an atom gives an O(1) in-law limit. All three are programs in 𝒫.
- **Theorem 2(i) (in-law, row-wise class).** For a block of zero-limit scalars b_n, ζ_n = √nb_n, read by a discontinuous
  continuation: (Θ_n(ζ_n), ζ_n) ⇒ (F(ζ), ζ), NA needed only ζ-a.e. on the graph. **Cor 5.2:** a first-generation
  degenerate scalar with CLT variance σ² > 0 read by a 0-homogeneous map at n-independent constants has sign law ½/½.
  Second-generation degeneracies: P(b′ > 0) → 0.7144 in a counterexample (drift of blown-up rows); OPEN.
- **Prop 6.3 (mixed Adam, row-wise).** A row with any training-scale history entry forgets its CLT-scale entries
  (Q₀ continuous at a nonzero argument); a row with all entries at CLT scale reads its germ Q₀((∇_ϑG_l·ζ)_l).
- **§4.5, the obstruction (OPEN).** Adam / sign / Lion on a hidden W read (ΔWx)_i = (1/n)Σ_j Q((c_ur_{u,i}s_{u,j})_u)x_j, a
  V-statistic kernel indexed by r_i. One Outer level with a smooth continuation reduces to a Hoeffding projection
  ({s ↦ Q(c·(r⊗s))} is VC). After one Outer step the row function is ω_i ↦ F_n(ω_i) = (1/n)Σ_jQ(·)x_j: an n-dependent
  random function, not h(ω_i; finite ϑ). The next Outer level, or a discontinuous read of it, needs a functional
  Lemma Z′: a Z-estimation CLT with an infinite-dimensional nuisance F_n, (BL) / (D) for discontinuous Q composed with
  F_n, and moment bounds for nested U-statistics. Covered: factorising histories (B = 1 at step 1; histories
  proportional to one rank-one pattern), where 0-homogeneity pulls the pattern out.
- **Master Theorem (T1a, R2-A).** For the kernel class 𝒦 (Borel, polynomial growth, continuity off a product-null Borel
  set; contains Adam Q_{ε_n} → Q₀ under H_ε, sign, Lion, relu′ composites, Muon at τ̊ > 0) the NE⊗OR⊤ Master Theorem
  with feedback holds in Tier 1, and beyond under (RS_lim). So the LLN exists for AdamW-trained hidden matrices; the
  CLT does not.

### 3.5 ε at the CLT scale (for T5)

- **Prop 1.2 (rescaling is free).** For a_n = å + n^{−½}ξ_n, ξ_n → u, and L with a homogeneous germ L^♭ of degree γ off
  Q's discontinuity set: Q(L(x; a_n)) = Q(n^{γ/2}L(x; å + n^{−½}ξ_n)) → Q(L^♭(x; u)).
- **T1c Prop 3.1(ii).** A scalar α with gradient χ·(1/n)⟨R, v⟩ (v R-free, H_sym): √n·grad ⇒ N(0, χ̊²σ_R²E[(Z^v)²]).
  Under √n ε_n → 0 relative to it, α₁ − α₀ = −tη̂ sign(ξ_α) + o_P(t), and 2 ∈ K_S in law with deterministic |ρ₂|.
  Under SGD the same α has Δα₁ → 0 and 3 ∈ K_S.
- **Step 2 under Adam (T1b Prop 5.2).** A step-1 CLT-scale entry is forgotten once a training-scale entry arrives:
  the step-2 weight is c₂ = a₂/√b₂ = √(1+β₂)/(1+β₁) times the sign of the new entry.
- **Optimizer bounds (P448).** Adam's update order ≤ the lr order by Cauchy–Schwarz over its history; damped:
  λ + min(0, max_{l≤k}ord G_l − ord ε).
- **Engine practice.** The engine sizes each ε at the parameter's **trained** gradient (its order at the steady state).
  The specs propose: a source steps in law only if ε is below its **init** gradient's CLT size; otherwise it steps
  linearly and reads "3, deterministic" (the SGD row). This proposal is unrefereed.

## 4. Targets

### T1 (first). Euler p = 1 for vocabulary cross-entropy

**Setting.** The last block ends in y_u = RMSNorm(x_u) ∈ ℝⁿ per position u (no gain, or a gain; say which). Logits
z_u = (1/n)W_out y_u ∈ ℝ^V (μP readout; W_out iid N(0, 1) or zero-init, possibly tied to the input embedding),
V fixed. Loss ℓ_u = −log softmax(z_u)_{label_u}, total L = Σ_u ℓ_u over B·T positions. χ_u := ∇_zℓ_u =
softmax(z_u) − e_{label_u}. The statistic is the per-position width sum S_u = ⟨y_u, dy_u⟩ that RMSNorm's backward reads.
Euler (vector form): if z_u is positively 1-homogeneous in y_u, then ⟨y_u, dy_u⟩ = ⟨χ_u, z_u⟩ exactly.

**End goal.** A theorem deciding, for every k ≥ 2 and every position u, whether k ∈ K_{S_u}, under sign / Adam
(H_ε) / Lion / Muon / SGD, at fixed batch first:
1. **B·T = 1, small η.** Prove lim_n ⟨χ_{k−1}, z_{k−1}⟩ = −(k−1)t·Σ_pη̂_pE|G₀^p| + o(t) (sign-type; the SGD and Muon
   analogues), so K_S ⊇ {2, 3, …} on (0, t₀(k)) under NA_t. The scalar argument (§3.1) used X_n(t) = (f_{k−1} − f₀)/t;
   here ⟨χ, z⟩ is not linear in z, and z₀ = O_P(n^{−½}) under H_sym (exactly 0 for a zero-init readout). Settle the
   order of limits; give the sequential statement if one holds.
2. **Per position at B·T > 1.** The descent identity controls only the batch total. Per position the first-order term
   is the cross term −Σ_pη̂_pE[∇_pℓ_u·sign(Σ_{u′}∇_pℓ_{u′})] (sign-type) or −Σ_pη̂_p⟨∇_pℓ_u, Σ_{u′}∇_pℓ_{u′}⟩ (SGD).
   Decide when it is nonzero: always, generically in the constants and the data, or never on some open set. Give a
   counterexample (a position whose loss is first-order unchanged, or a sum live in total but dead per position) if
   one exists, and the checkable condition that excludes it.
3. **Fixed t.** Beyond small η: is ⟨χ_{k−1}, z_{k−1}⟩ ≠ 0 off a closed null (or discrete) set of t? An overshooting step
   can land on the hypersurface ⟨softmax(z) − e_ℓ, z⟩ = 0. Prove the dichotomy where P450's analytic tools apply
   (piecewise-affine class, two-layer nets on lr rays), or give the counterexample.
4. **Which downstream maps.** Find the weakest condition on the map y ↦ z that keeps the conclusion. Candidates:
   asymptotic 1-homogeneity at the init logits (Dz(y)·y = z + o(|z|) as z → 0, which covers a tanh logit soft-cap after
   a linear readout); label smoothing and z-loss (ℓ + λ(log Σe^z)²) change χ, not z. Decide each, and settle what
   happens when z₀ does not → 0 (readout at 1/√n, or an O(1) init logit): then ⟨χ₀, z₀⟩ is an O(1) random variable and
   the step-1 reading is in law.
5. **Vocabulary as a growing axis** (stretch): V = n^c. Then ⟨χ, z⟩ is itself a sum over V; give its order.

If p = 1 fails anywhere in 1–4, give the counterexample with exact limits and the strongest true replacement (for
instance a level-1 coefficient the engine can compute from init-limit expectations).

### T2 (second). The onset window for sums of monomials

**Model.** ẋ_i = Σ_{m∈M_i} c_{im}(t, x)·n^{−e_{im}}Π_j x_j^{(A^{(m)})_{ij}} for i ≤ N (and the unit-step Euler version
x_{k+1} = x_k + RHS, the engine's), A^{(m)} ≥ 0, e_{im} ≥ 0, x_i(0) ∈ [a, b]n^{−d_i}, d_i > 0. Onset of quantity i:
T_i = first time x_i ≥ ε₀. Report T_i for each i and T = max_i T_i (every quantity at steady), not only the first.

**End goal.** An exact window for every T_i: its exponent (lim log T_i/log n), when it is Θ(n^σ), when Θ(n^σ log n),
and when the data determine only an interval of exponents.

1. **Positive coefficients** (c_{im} ∈ [c₋, c₊] ⊂ (0, ∞)). *Unrefereed route to check:* σ* := max{σ :
   ((A^{(m)} − I)δ)_i + e_{im} ≥ σ ∀(i, m), 0 ≤ δ ≤ d} = min_{y∈Δ(pairs)}[Σ_j d_j w_j⁺ + Σ_{im}y_{im}e_{im}],
   w = Σ_{im}y_{im}(A^{(m)} − I)_{i·}ᵀ; the lower bound is R2-G's bootstrap with every term's constraint; the upper bound
   is Jensen with weights y_{im} over (row, term) pairs, since u̇_i ≥ Σ_m(y_{im}/y_i)c_{im}e^{…}. Confirm or correct
   this, extend Cor 1.2 and Prop 1.3 (no log factor) to sums, and give per-quantity exponents σ*_i (the quantity whose
   onset is slowest need not be the one the LP's value describes). Expect this part to be short.
2. **Cancellation** (signed c_{im}). This is the hard part. A term of either sign whose size the engine knows but
   whose sign it does not, or two terms of opposite sign and equal order. The bootstrap lower bound survives with
   |c_{im}|; the growth upper bound does not (exact cancellation can stop growth). Give: (a) the weakest checkable
   dominance condition (from exponents, signs and coefficient bounds) under which σ* is unchanged; (b) the sound
   interval [σ_lo, σ_hi] when only magnitudes are known, and whether σ_hi can be finite without a dominance condition;
   (c) counterexamples where cancellation changes the exponent.
3. **Coefficients not bounded below.** c_{im} that vanish on some steps (the sum a term reads is aligned only for k in
   a set K_S), that are positive only on a cone of directions of x, or that are random with an atom at 0 (in-law
   cells). Which of these change σ*, and how.
4. **Discrete steps and gain-1 rows.** The engine steps with η = 1. Rows with a pure linear term (A^{(m)} = e_i,
   exponential growth) mixed with superlinear terms: when is the log factor present, when does a gain-1 loop give
   ½ ln n/ln r (needs r > 1, i.e. κ* > 2), and what happens at κ* ≤ 2 inside a larger system.
5. **Rays.** With d = Dr and e = Er linear in the ray direction r: prove σ*(r) is concave, piecewise linear and
   positively homogeneous (or correct this), and give the exact rational certificate (primal δ, dual y) a checker can
   verify in exact arithmetic.

State every theorem for the ODE and for unit Euler steps. A matching exact rational certificate for each bound is part
of the answer: the engine verifies (δ, y) in a verified checker.

### T3 (third). Fresh batches

Under (FB), decide for each of P450's results whether it holds **verbatim** (conditional on the data), holds with a
**changed formula or premise** (give it), or **fails** (counterexample). Fix k and B; the step-m batch is fresh.
1. **What survives conditioning.** At fixed k and B, a fresh-batch run is a fixed-batch program on kB inputs in which
   step m reads only batch m, with the data as random n-independent constants. Make this precise, and state the right
   notion of (LA) and K_S when the limits are deterministic only given the data: for a.e. data, with probability
   → 1 over (data, init), or a data-probability of each regime. K_S becomes data-dependent; say what the engine should
   certify (for instance "k ∈ K_S for ν-a.e. data", or "P_data(k ∉ K_S) = 0").
2. **Small η (T1c Theorem 1).** Lemma 1.1 needs a constant history; under (FB) the history is (G₀^{(1)}, …, G₀^{(m)}),
   one init gradient per batch. So ρ̄_* may now depend on k, β₁, β₂ and ε, momentum cancellation becomes possible at
   small η, and NA₀(ii) must be checked for Q₀ of the history. Give the new limit factor and ρ̄_*, and the new NA₀.
3. **Descent identity and Euler p = 1** (with T1). At step k the norm statistic is read on batch k, the step moved along
   batch 1..k−1's directions: the first-order change of ℓ on a new example is a kernel cross term, not a descent.
   Decide whether 2 ∈ K_S for ⟨y, dy⟩ under (FB), generically in ν, or give the counterexample.
4. **Certificates.** C1, C2, C3 (generically void for continuous ν once kB ≥ d, not for one-hot ν), C6, C8, the tight-coefficient rule, M4 (its "one vector −sign(v)x" fails when the frozen features change
   with the batch), the MM k = 3 formulas, Program G's regime analysis, and the support pass (disjoint supports per
   region of constants). Which stay sound for K_S = ∅ under (FB)?
5. **Fresh test input and growing B·T.** C1 (ΔW·x) at an input not in the update's batch: nonzero iff the cross Gram
   C_{·ξ} ≠ 0 (Thm 4.1); give P_ν(C_{·ξ} = 0) for continuous and one-hot ν. When B·T = n^c, what replaces the fixed-B
   statement (the population coherent part, T3.3 / Cor 4.2), and does the per-position alignment of T1.2 decay like
   (B·T)^{−½}?
6. **Trained CLT, in-law cells, ½-law** under (FB): conditional versions, and whether data randomness can create atoms
   at 0 that fixed data cannot.

### T4 (fourth). The trained CLT for AdamW on hidden matrices

The release models train every hidden matrix with bias-corrected AdamW (β₁ ∈ (0, 1), β₂ ∈ (0, 1), decoupled weight
decay, ε under H_ε or at a fixed relative ε̃ > 0), vectors and scalars with Adam, SwiGLU / SiLU MLPs, RMSNorm, attention
over fixed positions, fixed batch.

**End goal.** √n(Θ_n − Θ̊) ⇒ N(0, Σ), centred at the TP limit, for every scalar of such a program after k steps, with Σ
computable from init-limit quantities (an influence recursion, as Lemma Z gives in 𝒫), under hypotheses checkable on
the graph and the limit law.

1. Prove it, first at fixed relative ε̃ > 0 (Q_ε̃ is Lipschitz with constant ∝ 1/ε̃), then under H_ε (Q₀, discontinuous
   at 0), then for sign and Lion. Name the analogue of (D) and (BL) for Outer kernels. The functional Lemma Z′ of §3.4
   is one route; a conditional-Gaussian (Lemma R-type) representation for entrywise updates, a Hoeffding / Hájek
   projection with a uniform remainder, or Stein's method are others. Use whichever closes.
2. **The weakest statement the engine needs.** The engine reads an unaligned sum at CLT size as an **upper bound**. So
   it needs only the rate: every scalar with zero TP limit is O_P(n^{−½}) (tightness of √n(Θ_n − Θ̊)), not Gaussianity.
   Prove this weaker statement if the full CLT does not close, and give the weakest premise under which it holds (a
   crossing-density condition at Q's discontinuity set, rank stability of each two-sided matrix, or another). Prop 4.4
   shows the premise cannot be dropped for sign-type maps: say whether Adam with β₂ > 0 (continuous off the zero
   history) needs it at all.
3. If it fails, give the precise obstruction and a program (AdamW on a hidden matrix) whose zero-limit scalar is not
   O_P(n^{−½}), with its exact rate.
4. Consequences: which of Theorem 2(i), Cor 5.2 (½-law) and Prop 6.3 (mixed Adam) extend to AdamW on matrices with your
   theorem, and with which premises.

### T5 (fifth). Comparing ε with the init gradient or the trained gradient

Setting: a trained parameter p whose init gradient has limit 0 and a first-generation CLT fluctuation of size
σ_n = n^{−½}s_n (s_n the size of p's gradient at the training scale), such as a scalar gate under H_sym or W_Q, W_K under
H_unif. Its optimizer is Adam (ε outside the root, bias-corrected), sign with executed ε_n, or Lion.

**End goal.** For each position of ε_n relative to the two scales σ_n ≤ s_n (below σ_n; comparable to σ_n; between;
comparable to s_n; above), and for each step k ≥ 1: the order and the law (deterministic, in law, atom at 0) of p's
step-k update, and the resulting membership k ∈ K_S of every downstream sum, including Adam's history in which
damped CLT-scale entries meet later training-scale ones. Then:
1. Prove or refute the engine's proposal (§3.5): the step-1 classification (in law vs linear) depends only on
   lim √n ε_n/s_n, i.e. ε against the init gradient's CLT size; later steps compare ε with the gradient at θ_{k−1};
   and a source damped at step 1 reads "3, deterministic" downstream, as under SGD. Find where it fails (a step-2
   gradient that is itself zero-limit, as when the H_sym parity persists; a matrix source whose entries are CLT-scale
   only on a subset of rows).
2. The boundary regime √n ε_n/s_n → ε̃ ∈ (0, ∞): is 2 ∈ K_S in law with no atom, and what is the regime law (is it still
   the ½-law)?
3. When the fluctuation is smaller than CLT size (CLT variance 0: second generation, or an exact parity), what scale
   must ε be compared with, and how is it computed from the graph?
4. For damped steps the engine runs a damped recurrence (orders λ + min(0, ord G − ord ε)). Prove that this
   recurrence is an upper bound step by step for sources with zero-limit init gradients, or give the counterexample.

## 5. Out of scope

- Quantitative Master Theorems (W_q rates, non-Gaussian matrix entries, error C^k n^{−½} for n×n programs): asked
  separately. T2 concerns the ODE / Euler model, whose link to networks the engine states as an assumption.
- Tuning or estimating base constants. The engine's coefficients come from theory only.
- Re-deriving the givens of §3.

## 6. What to return

1. Per target: the verdict; the end-goal theorem with exact hypotheses, each marked necessary (with its example) or for
   convenience; complete proofs of the key steps; counterexamples with exact limits and the strongest true replacement.
2. For each target, the decision the engine can make: what it computes from (graph, optimizer, init law, data law),
   what it must state as an assumption, and what stays undetermined.
3. Which results are cleanly formalisable in Lean 4 + Mathlib as stated, and the lemmas a formalisation would need
   (T2's LP bounds and certificates first).
4. The most valuable next result, and anything further you found on the way.
