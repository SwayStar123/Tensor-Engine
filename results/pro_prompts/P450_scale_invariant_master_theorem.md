# P450 — Scale-invariant optimizers in the Tensor Programs limit: a no-atom Master Theorem with limits in law, and the symmetry-or-generic conjecture

Please give complete proofs or explicit counterexamples, with every key step. For each target give a verdict:
**PROVED** (with exactly the hypotheses used, each marked *necessary*, with an example showing it cannot simply be
dropped, or *for convenience*), **REFUTED** (with a concrete counterexample and the strongest true replacement), or
**OPEN** (with what you could show and the precise obstruction). Aim for the complete end-goal theorem of each target,
not the next increment, and go further where the mathematics leads: generalise, turn hypotheses into conditions
checkable on (graph, optimizer, init law, data), and say what the most valuable next result is. The givens in §3 are
refereed or proved in Lean: use them, do not re-derive them. Targets are ordered by value; spend effort accordingly.

## 1. Why this matters

An engine derives width-scaling exponents (init, multipliers, learning rates, Adam ε) for any network built from a fixed
set of primitives. Its rules are computed at a steady state in which every sum that training correlates is read
**aligned** (law of large numbers). On 130 models / 566 uses it cannot derive *when* training builds that alignment and
states it as an assumption. Your earlier answer (P448, summarised in §3) reduced removing that assumption to one
per-sum input, (LA) below, plus graph data. For SGD with polynomial φ, (LA) is generic by a polynomial dichotomy. For
Adam / sign / Lion with ε below the gradient (the optimizer the engine meets most often) even the existence of the
width limit is open, because the update map is discontinuous at 0, and some limits are random. Target T1 closes this.
Target T2 would let the engine decide "never aligned" (k_S = ∞) from the graph instead of stating it.

## 2. Setting

### 2.1 Programs

Width n → ∞; every width-sized axis is n. Square matrices W with iid N(0, σ_W²/n) entries, mutually independent,
used any number of times as W or Wᵀ; initial vectors with iid N(0,1) rows; a fixed number of instructions.
- **NETSOR⊤⁺** (TP3, TP4): MatMul g = W x or Wᵀx; Nonlin x_α = φ(g¹_α, …, g^k_α; θ); Moment
  θ = (1/n)Σ_α ψ(g_α; θ′) (scalar feedback). Limits: every vector has a random variable Z = Ẑ + Ż (Ẑ Gaussian
  families, independent across matrices; Ż the transpose correction), every scalar a deterministic θ̊.
- **NE⊗OR⊤** (TP4b, Def 2.6.1): adds OuterNonlin y_α = n^{−r} Σ_{β₁…β_r} ψ(x_α; x_{β₁}; …; x_{β_r}; c), whose limit is
  Z^y = E ψ(Z^x; Z^{x,(1)}; …; Z^{x,(r)}; c̊) over independent copies. TP4b's Master Theorem (Thm 2.6.10) assumes every
  ψ pseudo-Lipschitz (PL; Setup 2.6.3(4)); its Remark 2.8.4 expects relaxations to φ = relu and Q = sgn but does not
  prove them.
- **Training as a program.** A fixed number k of steps on a fixed batch of B inputs ξ_u ∈ ℝ^d (d fixed) and a fixed
  number of positions. The loss factor χ_u = ℓ′(f(ξ_u), y_u) is a scalar. A matrix gradient is a finite sum of outer
  products G = n^{−1}Σ_u χ_u r_u s_uᵀ, with backward rows r_u = (dh_{u,i})_i and forward columns s_u = (x_{u,j})_j.

### 2.2 Optimizer maps

Bias-corrected Adam at step t with history g_0..g_t (per entry): a_l = (1−β₁)β₁^{t−l}/(1−β₁^t),
b_l = (1−β₂)β₂^{t−l}/(1−β₂^t), Q_ε(g) = Σ_l a_l g_l / (√(Σ_l b_l g_l²) + ε) (ε outside the root as shipped; TP4b's
m/√(v+ε²) is equivalent for this target). Q₀ := the ε = 0 map, with 0/0 := 0; |Q₀| ≤ Σ_l a_l/√b_l by Cauchy–Schwarz.
Sign descent is β₁ = β₂ = 0. Lion: sign(β₁m + (1−β₁)g), then m ← β₂m + (1−β₂)g. Muon: heavy-ball momentum M, then
K fixed quintic Newton–Schulz steps X ↦ aX + b XXᵀX + c (XXᵀ)²X, (a, b, c) = (3.4445, −4.7750, 2.0315), on M/‖M‖_F.
These maps are 0-homogeneous (scale-invariant) in the gradient.

So an entrywise optimizer's update of an n×n matrix applied to a vector is an OuterNonlin of order 1:
(ΔW x)_i = −(η/n) Σ_j Q((G^{(l)}_{ij})_{l≤t}) x_j with G^{(l)}_{ij} = Σ_u χ^{(l)}_u r^{(l)}_{u,i} s^{(l)}_{u,j}: a kernel
ψ(R_i, S_j; χ) of a row variable, a column variable and scalars. For B = 1 and t = 0 it factors as
sign(χ)sign(r_i)sign(s_j) (rank one, NETSOR⊤⁺ suffices); otherwise it is genuinely outer.

**ε regime.** The engine's ε has its own width exponent. **H_ε**: ε_n divided by the size of the gradient entries it is
added to tends to 0, including entries at the CLT scale (n^{−½} below the training scale). At finite n the executed map
is Q_{ε_n}: PL for each n, converging to Q₀ off {all g_l = 0}. Without H_ε at a CLT-scale gradient the update is
damped, degree 1 (g/ε), and inherits the zeros of the SGD limit.

### 2.3 Alignment and the activation step

For a contraction S at step k (the step reading θ_{k−1}): scalar S = Σ_{i≤n} a_i b_i has
ρ_k(S) = S/(n·rms(a)·rms(b)); matrix–vector S_j = Σ_i A_{ji}b_i has ρ_k(S) = rms_j(S_j)/(n·rms(A)·rms(b)).
- ρ̄_k(S) := the limit in probability when deterministic: E[Z^aZ^b]/(‖Z^a‖‖Z^b‖) for scalars; for an SGD/Muon-type
  A = n^{−1}Σ_{l≤r} α_l c_l d_lᵀ it is ‖Σ_l α_l Z^{c_l} E[Z^{d_l}Z^b]‖/((αᵀ(K^c∘K^d)α)^{½}‖Z^b‖); for an Adam/sign-type
  A_{ij} = n^{−1}ψ(r_i, s_j) it is ‖E_s[ψ(r,s)Z^b(s)]‖_{L²(r)}/(‖ψ‖_{L²(r⊗s)}‖Z^b‖), r and s independent.
- A vector is *live* if ‖Z‖ > 0; a sum's path is live if both factors are. *Aligned at step k* means ρ̄_k(S) ≠ 0.
- **(LA)**, in the weakened form the referee required: for every k ≥ k_S, |ρ_k(S)| is bounded away from 0 in
  probability (∀δ ∃c > 0: P(|ρ_k(S)| ≥ c) ≥ 1 − δ for large n). This admits random limits with no atom at 0.
- **Activation step.** k_S = max(2, j₀(S), 1 + j_src(S)): j₀(S) the first step both factors are nonzero (exact
  structural-zero pass); j_src(S) the first step some gradient building S's trained factor is aligned in the limit
  (deterministic ρ̄ ≠ 0 for SGD; nonzero in law with no atom at 0 for scale-invariant optimizers under H_ε). Under SGD
  and H_sym, sums built from step-1 updates whose gradients are backward·forward width sums (attention scores, depth
  logits, router logits, scalar gates) have k_S = 3; mean-type sums (LayerNorm centring, width / position means of
  preactivations) have k_S = 3 under zero-mean readout init; under Adam / sign / Lion / Muon score and logit changes have k_S = 2 in law (A1);
  k_S = ∞ under the law symmetries of §3.2.

### 2.4 Hypotheses

- **H_sym**: the readout R is symmetric in law (R ↦ −R) and independent of everything else, and the output → 0 at init.
- **H_ind**: W_Q and W_K are independent (no shared q = k). **H_unif**: score scale 1/n (uniform attention at init).
- **H_ε**: §2.2.
- **NA** (P448 T1a §2.3): every discontinuous map in the program, written as a function of the atomless program
  variables it is composed with, is continuous off a closed set of limit-law measure 0; at finite n the exact zeros of
  its argument are the same structural zeros, read identically (e.g. Adam's 0/(0+ε) = 0).
- **ND** (same place): the limit Gaussians Ẑ that a discontinuous map depends on have nonsingular covariance. Decide
  whether ND is needed: the population-regression form of Ż in §3.1(a) needs no derivative of the map.
- **H-scale**: the engine's scales define a stable parametrisation (rescaled scalars converge). This is the upper
  bound itself: if a true order exceeds the engine's, the rescaled limit is just 0.

## 3. Givens

### 3.1 Master Theorems already proved (Lean, in the repository)

(a) **Borel, moment-free.** TP3's NETSOR⊤ hypotheses (Borel, polynomially bounded φ and tests, any transposes, no
scalar feedback): average deviation O(n^{−2}) in probability, a.s. under every coupling; the limit is the population
regression recursion (equal to Yang's Z for PL φ).
(b) **Piecewise NETSOR⊤⁺ with feedback.** Nonlinearities built from PL maps and unit steps 1[κ > 0] of earlier
expressions, moments read back as parameters. Hypotheses: rank stability (or degenerate uses not reading moments), and
**KinksOK**: P(κ(limit row; limit moments) = 0) = 0 for every step. Conclusion: PL and kink-free piecewise tests and
every moment converge in probability. Route: local regularity |F(θ,e) − F(θ*,e)| ≤ D_j(e) for ‖θ − θ*‖ ≤ 1/(j+1),
envelopes D_j → 0 a.e. under one polynomial bound; for steps D_j = 1[|F*| ≤ D′_j]. No-atom tool: a G-var coordinate is
affine in its fresh Gaussian with slope its limit pivot, so a nonzero pivot gives an atomless law. Instances: relu MLPs
under SGD for T steps, one input and batches (the batch case under KinksOK).
(c) **NE⊗OR⊤, PL.** Jointly PL kernels of any order and degree, any reuse and transposes, Avg scalars fed back, no rank
hypothesis: scalars converge a.s. on the given space; PL readouts in probability / completely.
(d) **Adam at fixed relative ε > 0** (the "ε comparable to the gradient" regime): limits for general Adam nets (matrix
and vector parameters, arbitrary horizons), attention, RMSNorm gains, relu with no atom at the kinks. Route: a frozen
ideal program whose outer averages are replaced by limit outer functions; these are Lipschitz (constant ∝ 1/ε) and
consistent. The Lean notes name the missing piece for ε = 0 beyond one step: **an a.e. version of the outer LLN**.
(e) **Adam at ε = 0, partial.** (i) T = 1, batch 1, act, act′, ℓ′ Lipschitz, act′ bounded, ℓ′(0) ≠ 0, act and act′
vanishing only on null sets: limits in probability (the step is NETSOR⊤⁺ with sign maps). (ii) One hidden layer
(vector parameters only), every finite T: TP4b's u,v recursion with Q₀, if every coordinate of the population first
backward pass is a.s. nonzero. (iii) Muon at T = 1: a limit when the momentum's Frobenius limit τ* > 0.
(f) **Fluctuations.** Joint CLTs of Gram matrices and test statistics at init for layered programs; a history CLT for
used-once NETSOR programs; fresh readout CLTs of executed programs with reuse and transposes. **Open**: the CLT of a
trained program after one or more SGD steps (shared-weight correlations, Ż terms).

### 3.2 P448 alignment results (refereed)

- **Existence.** SGD ± momentum, fixed batch: TP4 Master Theorem. Muon: exact reduction, X = AQBᵀ/n ↦ AQ′Bᵀ/n with
  Q′ = aQ + bQG_BQᵀG_AQ + c(QG_BQᵀG_A)²Q, G_A = AᵀA/n, G_B = BᵀB/n, and ‖ACBᵀ/n‖_F² = tr(CᵀG_ACG_B); needs
  (H-Mu): that trace's limit > 0 at every step. Adam with ε̃ > 0: TP4b.
- **Thm 3.1 / Cor 3.2 (polynomial dichotomy).** SGD ± heavy ball ± weight decay, polynomial φ, polynomial ℓ′ (MSE):
  every limit scalar is a polynomial with rational coefficients in (η_p, β ∈ [0,1), wd, σ_p² ≥ 0, input coordinates
  ξ_a ∈ ℝ^d, y_a) (coordinates, not Gram entries: rank-deficient batches lie on a subvariety). So each numerator N is
  ≡ 0 or vanishes only on a closed null set, with ≤ deg N zeros on each line; one nonzero Taylor coefficient certifies
  N ≢ 0. **Thm 3.3**: Muon, real-analytic on each connected component of {every momentum's Frobenius limit > 0}.
  **P2**: SGD with softmaxes, normalisers, CE: analytic in the lrs where normaliser energies are positive; ≡ 0 iff all
  Taylor coefficients at η = 0 vanish, on the component containing η = 0. Smooth non-polynomial φ: OPEN.
- **Thm 3.5 (small η)**, with the fix: if every trained part entering S has a live init-limit gradient, then
  ρ̄_k(S)(tη̂) → ρ̄_*(S) as t → 0⁺ for every k ≥ j₀+1, ρ̄_* independent of k. PROVED for polynomial-φ SGD and Muon.
  For sign / Adam / Lion the normalised trained part tends to −(k−1)η̂ n^{−1}sign(G₀) (momentum cancellation is
  impossible at small η and fixed batch), but the theorem is OPEN (existence, continuity, NA at η = 0).
- **Thm 4.1 (Adam/sign, conditional on existence).** ρ̄_*(ΔW·x) at P = 1 is |E[sign(Z^{x_u})Z^{x(ξ)}]|/‖Z^{x(ξ)}‖; for
  general P with Gaussian columns of Gram C the row function F(r) = √(2/π)⟨χ∘r, C_{·ξ}⟩/((χ∘r)ᵀC(χ∘r))^{½} is nonzero
  in L²(r) iff C_{·ξ} ≠ 0, given full support of the row law.
- **L1 (readout parity).** Under H_sym every width sum (1/n)⟨dz, a⟩ of a backward vector against a forward vector at θ₀
  → 0 a.s., for all constants (the backward is linear in R, the forward does not see R). Transient: from step 2 the
  cross terms are even in R. Sufficient, not necessary (parity survives tied embeddings with a linear residual path;
  a final norm before a tied readout breaks it).
- **L2.** Under H_ind, H_unif, SGD: the limit score is a continuous function of the past score-gradient limits dS̄⁽ʲ⁾
  vanishing when all vanish. **C1**: the step-1 score change is o(1) in every layer (Θ(n^{−½}) measured only).
- **P1.** Frozen inputs with Gram C, uniform init attention: dP̄⁽²⁾(p,q) = −3η c₁ₚ (CPᵀc₀)_q, so
  dS̄⁽²⁾(p,q) = −3η c₁ₚ P_pq [h_q − Σ_r P_pr h_r], h = CPᵀc₀, c₁ₚ = c₀ₚ + O(η).
- **A1.** One attention layer on inputs whose columns (x_{uj})_u are iid over j, N(0, Γ); keys K_{si} iid over i,
  N(0, Γ_K) given x; H_ind, H_unif; first step of Adam (β₁ ∈ [0,1)), sign or Lion under H_ε, W-lr η/√n. With
  √n·dS⁽¹⁾ → ξ in law (a nondegenerate Gaussian), the step-1 score change converges in law to Φ(ξ) = Φ^Q + Φ^K,
  Φ^Q_{ts′}(ξ) = −η√(2/π) E_κ[(Γa)_t κ_{s′}/√(aᵀΓa)], a = ξκ, κ ~ N(0, Γ_K), Φ^K symmetric. **Descent identity**:
  ⟨ξ, Φ(ξ)⟩ = −η√(2/π)(E_κ‖ξκ‖_Γ + E_q‖ξᵀq‖_{Γ_K}) < 0 whenever Γ^{½}ξΓ_K^{½} ≠ 0, so Φ(ξ) ≠ 0 a.s. Muon: for the
  quintic, p(x)/x = a + bx² + cx⁴ has b² − 4ac = −5.19 < 0, so ⟨G, NS_K(G)⟩ > 0 and the same conclusion holds. **Gap (must-fix 7)**:
  K and ξ̃ = √n dS depend on every column, so the "conditional LLN over iid columns" needs a leave-one-column-out
  decoupling or a TP-style argument. Deeper layers and β₁ > 0 beyond step 1: OPEN.
- **L3.10.** Zero-mean independent readout init, zero-init biases, fixed batch: every width mean of a hidden
  **preactivation** is 0 in the limit at θ₁, for every φ, η and optimizer in scope (sign / Adam need NA). Nonzero at
  θ₂: measured only.
- **Thm 3.11.** (a) A linear involution T of parameter space (± per tensor) preserving the init law and the loss and
  negating every hidden tensor in a set ℋ gives (θ_k)_k =_d (Tθ_k)_k for SGD, momentum, wd, Adam / sign / Lion, Muon;
  so every sum pairing h ∈ ℋ with a T-invariant vector has limit 0 for all k and constants (odd networks: LayerNorm
  centring and width means never aligned). (b) Test input ξ ⊥ every training input, odd φ, no biases (or biases that
  stay 0): ΔW·x(ξ) never aligned under SGD / Muon; under Adam / sign / Lion only if a signed coordinate permutation
  fixes every ξ_u and negates ξ. **Lemma 3.9**: a statistic with symmetric law and a deterministic limit has limit 0.
- **CE1 (mean-blind attention).** Frozen value inputs with Gram C, C1 = c1, bidirectional mask, H_unif, independent
  W_Q, W_K, W_V, any TP-expressible downstream trained by SGD: s̄_k ≡ 0 and dS̄⁽ᵏ⁾ ≡ 0 for every fixed k, while the path
  is live. Mechanism: E[Z^{V_q} | Z^{V̄}, rest] = Z^{V̄} for every q.
- **D1 (exact).** Depth softmax h = Σ_s α_s v_s, α = softmax(w·k_s): dl_s = α_s⟨g, v_s − h⟩, Σ_s dl_s = 0, and the query
  gradient is exactly 0 at a read whose support has one source, all keys equal, or all values equal.
- **Lemma 3.8.** For centred jointly Gaussian (X, Y), ∂_c E[f(X)g(Y)] = E[f′(X)g′(Y)]; strict monotonicity in the
  covariance for nondecreasing non-constant f, g.

### 3.3 P448 recurrence results (refereed)

- **Third recurrence** (lower orders): coherence γ^L_k(S) = 1 if k ≥ k_S, else the init reading or no bound.
  **Thm 1 (soundness)**: under step-one exactness, (LA), no leading cancellation at max-rules (NC), sound per-rule
  lower bounds and the upper bounds at normaliser inputs, L_k ≤ truth ≤ U_k at every fixed k.
  **Thm 4**: plus (M) (every normaliser input inert: equal lower and upper orders), integer slopes (I) and a post-fixed
  steady state (ST), the third recurrence reaches the aligned fixed point by k* ≤ K + ℓ under unit cycle slopes (H7),
  K = max_S k_S, ℓ the longest simple path; k* ≤ K + |V| + q·Σ_v(x̄_v − m_v) in general. **Thm 9**: with no
  zero-weight cycle of the aligned map inside the deficit set, truth = steady state at every fixed k ≥ K + ℓ.
- **T3 Thm 1 (interval recurrence)**: carrying an upper order for every node and a lower order for every node used
  with a negative slope, φ^box(u, ℓ) = max_j(c_j + Σ_i(a⁺_{ji}u_i − a⁻_{ji}ℓ_i)) is an upper bound at every fixed k.
  **Thm 3**: if every negative-slope argument has a sound lower bound ≥ the aligned reading (M), the aligned recurrence
  is itself an upper bound; Cor 3b gives checkable conditions.
- **Optimizer bounds (no hypothesis)**: Adam ≤ λ by Cauchy–Schwarz over its history (damped:
  λ + min(0, max_{l≤k}G_l − ord ε)); sign / Lion ≤ λ; Muon ‖U‖_op ≤ 1.2024·η for every K ([0, 1.21] is invariant).

### 3.4 Counterexamples your results must survive

- **Ex 2.4 (NA cannot be dropped).** A zero-init scalar shift trained by sign descent whose gradient has limit 0
  (χ·(1/n)Σ_i dh_i, E[Z^{dh}] = 0) takes a ±η step with probability ½ each; later width averages converge in law to a
  two-point mixture (confirmed numerically). Under SGD the same shift → 0.
- **Two-step counterexample (Lean).** One softplus hidden layer, scalar input, bias-corrected Adam at ε = 0,
  β₁ = β₂ = ½, η = 1, a smooth quartic loss tuned so the step-2 limit loss factor is 0: every finite-width first gradient
  is a.s. nonzero, the first logit → its limit a.s., the second converges in distribution to a two-point law with
  masses ½ selected by the sign of a centred Gaussian, and in probability to nothing. So NA must hold at every step, at
  the trained point, and fails at tuned constants.
- **Degenerate ε = 0 (Lean).** Squared loss with target 0 (ℓ′(f̊₀) = 0): Adam's one-step test average and Muon's one-step
  output have no limit in probability at ε = 0 and limit 0 at every fixed relative ε > 0 (oddness under v ↦ −v). For
  Muon with ℓ′ = id, |·|, −|·| the deterministic limit program is identical, yet the executed limits are none, −λs_K
  and +λs_K: **the limit in law is
  not a function of the deterministic limit program**; it needs the fluctuation law and the germs of the maps at the
  degenerate point.
- **Ex 6.2 (Adam momentum cancellation).** Frozen features, readout under Adam ε → 0: the whole step-2 update has
  limit 0 at η* = χ₀(1+β₁)/m₁. For Adam this is a zero numerator at v > 0, not a discontinuity; for Lion the same
  cancellation sits on its discontinuity set.
- **Ex 3.6**: ΔW·x has ρ̄ = 0 exactly at η* = 4/3 with both factors live. **Ex 3.7**: φ = z² − 1 at one init variance
  kills a sum for every η with no symmetry. **Ex 6.1**: a dead gradient at η = 1/q.
- **Ex 4.6 (relu).** The linearised change rule is identically 0 while the true change is live with rms ∝ |η|^{3/2}
  (non-analytic at η = 0).
- **N2**: under sign descent the rotated orthogonal pair (2,1)/√5, (1,−2)/√5 is aligned (no signed permutation
  realises the reflection), while SGD is not: Adam can create alignment SGD cannot.
- **CE1** (§3.2) and **Model D** (at ηα = 1 a change cancels a normaliser input's init part; every coherence reading
  fails at that single lr).

## 4. Targets

### T1 (main). An extended Master Theorem for scale-invariant maps, with (LA) as its corollary

The end goal: **for every program built from the primitives (linear, entrywise incl. relu, products / gates, residual
adds, RMSNorm / LayerNorm, attention with fixed positions, means at fixed batch, softmax over depth), trained k steps
at fixed batch by SGD / Adam / sign / Lion / Muon under H_ε, every normalised statistic ρ_k(S) converges in law to a
computable limit, deterministic under NA, and (LA) holds at every k ≥ k_S with k_S given by §2.3, under hypotheses
checkable on the graph and the limit law.** Concretely:

**(a) Deterministic limits under NA.** Define the kernel class you need: OuterNonlin kernels ψ_n(row; rows; c),
polynomially bounded uniformly near the limit scalars, converging (in n, and as c → c̊) locally uniformly off a closed
set D, with D of measure 0 under the product of the limit row laws. It must contain Q_{ε_n} → Q₀ (Adam under H_ε),
sign, Lion, unit steps (relu′) composed with all of these, and Muon's normalised Newton–Schulz. Prove the NE⊗OR⊤ Master
Theorem with scalar feedback for this class (the a.e. outer LLN is the missing lemma). Also prove:
- *closure*: the limit outer function F(r) = E_s ψ(r, s; c̊) of such a kernel is again a.e.-regular, so NA can be
  checked instruction by instruction from the limit law;
- *checkable NA*: sufficient conditions in terms of pivots and fresh Gaussian coordinates (as KinksOK does for steps),
  e.g. when is P(Σ_u χ_u r_u s_u = 0) = 0 for the bilinear argument of an entrywise optimizer at batch B > 1;
- *exactly where NA fails*: is it always a scalar argument with zero limit (Ex 2.4, the two-step counterexample), or a
  cancellation on the discontinuity set (Lion at Ex 6.2), or can it fail with all scalar arguments nonzero?

**(b) Limits in law when NA fails.** When a 0-homogeneous map's scalar argument has limit 0, state the minimal extra
data (by the degenerate ε = 0 example, the deterministic limit program is not enough), and prove: given a joint
√n-fluctuation limit of those scalars, stable with respect to the program's row laws, and no atom of that limit on the
discontinuity set, every later scalar converges in law to F(ξ), where F is the TP recursion run with ξ as a random
parameter. Then:
- prove the fluctuation hypothesis at init (step-1 gradients read at θ₀) for general programs, including A1's
  leave-one-column-out decoupling (must-fix 7). A uniform Glivenko–Cantelli bound over halfspace-type classes may
  absorb the dependence of a and ξ̃ on the columns; check whether it does;
- say what later steps need: the open trained-program CLT of §3.1(f), unless the degeneracy can be shown to occur
  only at init or at a null set of constants. Prove what you can;
- extend A1 to every layer, β₁ ∈ (0, 1), Lion, and Muon with zero Frobenius limit.

**(c) (LA) for scale-invariant optimizers.** From (a) and (b), turn into theorems the cells P448 left at "small η" or
"OPEN, needs NA" for Adam / sign / Lion: ΔW·x, the trained backward gain, W₀·Δx_built, relu entrywise, products / gates,
residual adds, the RMSNorm projection ⟨y, dy⟩, position / batch means at fixed P, and the attention score change.
- *Small η*: prove Thm 3.5 for sign / Adam / Lion.
- *Generic constants*: is there a dichotomy (limits real-analytic on each component of an open set of full measure in
  the constants, so ≡ 0 or nonzero off a closed null set)? Gaussian integrals of polynomials times sign / step functions
  of moving semialgebraic regions are the obstacle; relu networks under SGD pose the same question (T1a's conjecture:
  analytic in η on (0, ∞) off a discrete set). Prove it, or give a counterexample (a zero on a set of constants with
  nonempty interior that no symmetry explains, or non-analyticity on a set of positive measure).
- *Certificate*: the engine certifies (LA) under SGD by the first nonzero coefficient of the TP limit's η-jet at η = 0.
  Give the analogue for scale-invariant optimizers (computable from init-limit expectations).

### T2. The symmetry-or-generic conjecture

Fix a program (graph, optimizer, step k, fixed batch) in the deterministic-limit regime (SGD ± momentum / wd, Muon
under H-Mu, Adam at fixed relative ε > 0), a sum S, and an open connected set 𝒞 of constants (lr and init multipliers,
β's, wd, input coordinates, targets) on which both factors are live and S_k is not a structural zero (not 0 a.s. at
every n). **Conjecture**: if ρ̄_k(S) = 0 on all of 𝒞, a law-preserving involution forces it. Two forms:
- *finite-n*: an involution τ of the init randomness (from a class 𝒯 generated by sign flips of init tensors and
  similar maps computable from the graph) preserving the init law, with ρ_k(S)∘τ = −ρ_k(S) + o_P(1);
- *limit*: a linear involution of the limit Gaussian families, preserving their joint law, under which the limit
  integrand of the numerator is odd.

Known instances: Thm 3.11(a) (τ commutes with training, every k); L1 and L3.10 (readout flip; oddness at one step only,
up to f₀ → 0); CE1 (limit form only, on the data subvariety C1 = c1: V = V̄ + R with R independent of V̄, R ↦ −R);
Thm 3.11(b) (on the subvariety ξ ⊥ ξ_u). Ex 3.7 is an accidental zero at one init variance, and the injectivity of the
Gaussian transform proves the conjecture for that sum.

Questions:
1. Prove or refute each form; identify the generating class 𝒯, and whether it is finite and computable from the graph.
2. On a proper subvariety of constants (data laws such as C1 = c1, ξ ⊥ ξ_u), what is true, given that accidental zeros
   exist on proper subvarieties (Ex 3.7)?
3. **Decidability.** For polynomial φ under SGD, N ≡ 0 is a polynomial identity in the constants (Thm 3.1) and can be
   tested from its Taylor jet. So the content is (i) the structural characterisation, (ii) non-polynomial φ (tanh, GELU,
   SiLU, relu), where no such test exists, and (iii) the engine's need for a graph-level procedure that returns
   k_S = ∞ with a certificate. Give such a procedure, or show none exists.
4. **In-law limits.** Under scale-invariant optimizers a symmetric law does not force 0 (A1: Φ(ξ) is symmetric in law
   and a.s. nonzero). State the right notion ("converges to 0 in probability for all constants") and the corresponding
   conjecture, and settle it.

### T3. Open cells most valuable to the engine (shorter answers welcome; verdict per item)

1. **Smooth non-polynomial φ (tanh, GELU, SiLU).** Prove analyticity of TP limits in the constants (or a quasi-analytic
   substitute giving "≡ 0 or a closed null zero set"), or a counterexample. At least prove continuity and C^m in η at
   η = 0 with formal-derivative coefficients, which gives the small-η statement for every k. The release models use
   SiLU / GELU, so the generic (g) cells currently rest on polynomial φ.
2. **Mean-type sums at j₀+2.** Prove that the width mean of a hidden preactivation is nonzero at θ₂ for generic
   constants (L3.10's sequel), so that k_S = 3 is a theorem for mean-type sums and not a measurement.
3. **Growing positions or batch, P = n^c (and the attention value sum over T = n^c positions).** No TP theorem covers a
   number of vectors growing with n. Define the coherence exponent γ of the weight gradient Σ_u dy_u x_uᵀ, of position
   / batch means and of the value sum, and determine it (or the obstruction).
4. **Gain-1 cycles in networks.** Prove uniform linearisation over C log n steps, giving Θ(log n) onset
   (k = d ln n / ln r + O(1)); it is proved for finite-dimensional loops only.
5. **General θ > 1 components** (beyond the symmetric m-factor saddle's n^{d(m−2)}): the onset exponent from the active
   slope matrix's Perron root.

## 5. Out of scope

Proving (M) on the engine's model zoo (the engine computes it); realising T2 Thm 6 as a network; Master-Theorem rates,
exponents, unbalanced widths and zero-pivot characterisations (asked separately).

## 6. What to return

1. Per target: the verdict; the theorem with exact hypotheses, each marked necessary (with its example) or for
   convenience; the proof with every key step; counterexamples with the strongest true replacement.
2. For T1, the statement of the combined end-goal theorem as the engine would use it: per primitive × optimizer, which
   hypotheses (NA, H_ε, H_sym, …) are checkable from the graph and the limit law, and the resulting k_S.
3. Which results are cleanly formalisable in Lean 4 + Mathlib as stated. The repository already has piecewise
   (local-regularity) NETSOR⊤⁺ and PL NE⊗OR⊤ Master Theorems in Lean, so say which new lemmas (e.g. the a.e. outer LLN)
   would close T1(a) on top of them.
4. The most valuable next result, and anything further you found on the way.
