# P448 / T1 (part b): nonvanishing width limits for attention, lookups, top-k, scans and depth softmax

Scope: target T1 (with the T4 cells) for attention (score gradient dP / dS, query/key gradient and score change, value
sum), lookups, top-k routing, scans / delta rule, softmax over depth sources; explanations of the §5 deficits.
Givens G1–G7 are used as stated. Step indexing follows §2: the step-k update uses ∇L(θ_{k−1}); "the gradient of step
k" is computed at θ_{k−1}.

## Summary of verdicts

| # | Statement | Verdict | Kind |
|---|---|---|---|
| L1 | **Readout-sign parity.** At step 1 every width sum pairing an n-scaled backward vector with a forward vector has limit 0 (attention dP, depth-read logit gradient, norm projection terms, …) | PROVED (H_sym) | all constants, exact limit 0 |
| L2 | **Score-change reduction.** With W_Q ⊥ W_K at init and 1/n scores, the limit score after k steps is a function of the earlier limit score gradients dS̄_j (j < k) that vanishes when they all vanish | PROVED (H_ind, H_unif) | all constants |
| C1 | Consequence: the step-1 score change is Θ(n^{−½}) in **every** layer under SGD (explains §5(b) layer 0) | PROVED (H_sym, H_ind, H_unif) | all constants |
| C2 | §5(b) "layer 1 aligned at step 1" | REFUTED under H_sym ∧ H_ind ∧ H_unif (finite-width runs agree: slopes −0.52…−0.57 in both layers); the TP reference must break a hypothesis or be wrong | — |
| P1 | Leading η-coefficient of dS̄ at step 2 (frozen-token one-layer model, any Gram C, any mask): dS̄⁽²⁾(p,q) = −3η c₀ₚ P_pq[h_q − ⟨h⟩_{P_p}] + O(η²), h = C Pᵀc₀ | PROVED | explicit |
| P2 | Generic nonvanishing of attention sums from step 2 (SGD, ± momentum) | PROVED for polynomial activations: off a closed null set of lr multipliers; smooth φ (tanh, GELU): small η only; ReLU: OPEN | |
| CE1 | **Mean-blind attention**: bidirectional mask, frozen value inputs with Gram C1 = c1, uniform init attention: dS̄_k = 0 and the limit scores stay 0 for **every** k, though the path is live | REFUTES T1 for attention without H_mb; measured (7 steps, slopes −0.48…−0.50) | distributional, permanent |
| A1 | Adam/sign/Lion (ε below the init-scale gradient) and Muon: the step-1 score change is Θ(1) with a **random** limit Φ(ξ) ≠ 0 a.s. (descent identity ⟨ξ, Φ(ξ)⟩ < 0) | PROVED for one attention layer on Gaussian-init inputs; measured (seed correlation ≈ 0 at n = 4096, magnitude flat) | in law, all constants |
| E(a) | §5(a): SGD's W_q/W_k deficit at steps 2–4 is a **small constant**, not Θ(log n) and not a zero: the step-2 coefficient is first order in η (measured a₂ ∝ η) and, with fresh uniform random labels, mean-zero over the data (population gradient vanishes at the init limit) | PROVED (structure) + measured (crossover width ∝ η^{−2}) | |
| D1 | Depth softmax: exact zero with one source; generalises to "every read's support has a single distinct key, or a single distinct value" | PROVED (structural) | exact, every n |
| K1 | Lookups: alignment = data exposure; Θ(1) at the first step after a use for a fixed vocabulary; not attained at fixed k for uniform ids with V = n^c | PROVED | |
| R1 | Top-k: with a positive limit margin the selection freezes and T1 reduces to the frozen-selection network; at μP router init (logits → 0) selection is random in the limit | PROVED (margin case) / statement about the tie case | |
| S1 | Linear-attention / delta-rule scans: as attention minus the centring nulls (CE1 cannot occur); cumsum/cumprod: invertible fixed maps | PROVED (same hypotheses as P2) | |

Hypotheses (all checkable on graph + init + data law):
- **H_sym**: the readout R (last linear map to the loss) has a sign-symmetric init law, independent of all other
  weights and the data; R is used nowhere else (untied); the output at init → 0 in probability (μP); ℓ′(·, y)
  continuous.
- **H_ind**: W_Q and W_K are distinct parameters with independent init (no shared-QK, no tie).
- **H_unif**: score multiplier 1/n (scores → 0 at init, attention uniform on its mask).
- **H_mb** (not mean-blind): causal (or any mask with rows of different supports), or C1 not ∝ 1, or a trainable path
  into the value inputs.
- **H_ε**: Adam's ε (resp. Muon's) is below the init-scale (CLT) gradient entry size. Otherwise the step is damped,
  degree 1, and behaves like SGD (G2 quantifies the intermediate regime).

---

## 1. Framework

For a width sum S = Σ_{i≤n} a_i b_i at the derived scales, the Tensor Programs Master Theorem (G7) gives
ρ_k(S) → ρ̄_k(S) = E[Z^a Z^b]/√(E(Z^a)² E(Z^b)²) almost surely. Each S below is an attention sum
dP_ts = Σ_i dO_ti V_si (backward against forward), a score q_t·k_s/n (forward against forward), or a query-gradient
pairing. "Aligned at step k" ⟺ ρ̄_k(S) ≠ 0. Sums over a fixed number of positions T, uses P or experts N are not width
sums: their "alignment" is the nonvanishing of a finite combination of limits.

The n-scaled backward vector of a tensor z is dz := n·∂L/∂z (Θ(1) coordinates in μP); its limit is Z^{dz}.
Attention: s_ts = q_t·k_s/n, P_t = softmax(s_t) on the mask M_t, A_t = Σ_s P_ts V_s,
dP_ts = (1/n)Σ_i dA_ti V_si, dS_ts = P_ts(dP_ts − Σ_r P_tr dP_tr), dq_t = Σ_s dS_ts k_s (n-scaled).

---

## 2. L1: readout-sign parity (PROVED)

**Theorem L1.** Assume H_sym and that the Master Theorem applies at init (true for any NETSOR⊤ network at init). Let
dz be the n-scaled backward vector of any hidden tensor z, computed at θ₀, and a any forward vector computed at θ₀.
Then (1/n)Σ_i dz_i a_i → 0 almost surely, for all values of the Θ(1) constants and every data batch.

*Proof.* The forward at θ₀ does not involve R except in the output f₀. The backward is linear in the output
cotangent: dz = L_z(Rᵀ ℓ′(f₀, y)), where L_z is a linear map built from the non-R weights and the data
(Jacobian-transpose products through linear maps, entrywise derivatives, softmax and norm Jacobians, all evaluated on
the forward, which is R-independent). Put F(R) := (1/n)⟨L_z(Rᵀ ℓ′(0, y)), a⟩. Then
|(1/n)⟨dz, a⟩ − F(R)| ≤ |ℓ′(f₀) − ℓ′(0)|·(1/n)‖L_z Rᵀ‖·‖a‖ → 0, because f₀ → 0, ℓ′ is continuous and the
normalised norms are O(1) (Master Theorem). By the Master Theorem F(R) → c* deterministic a.s. F is linear, so
F(−R) = −F(R); by H_sym, (R, rest) and (−R, rest) have the same law, so F(R) and −F(R) have the same law, hence their
a.s. limits agree in law: c* = −c*, c* = 0. ∎

**Consequences (step 1, all layers, all heads).** dP̄⁽¹⁾ = 0, so dS̄⁽¹⁾ = 0 and Z^{dq⁽¹⁾} = Σ_s dS̄ Z^{k_s} = 0: the
query/key gradients of step 1 sit at their CLT (init-coherence) scale, n^{−½} below the training scale. The same holds
for the depth-read logit gradient dl_s = α_s·(1/n)⟨g, v_s − h⟩ (§7), for the projection term (1/n)⟨x̂, dy⟩ of an
RMSNorm/LayerNorm backward, and for any gate-sum of a backward against a forward vector. This is a **distributional**
invariance (a symmetry of the init law), **transient**: from step 2 the updates of non-readout weights are odd in R
and their cross terms are even, so the parity no longer forces zeros. It is not a structural zero: at finite n the
sums are nonzero a.s.

**Each hypothesis is needed.**
- *Zero-init readout*: the first live backward (step 2) uses R₁ = −η Σ_u ℓ′(0, y_u) ĥ_uᵀ, built from forward
  features. Then dA = W_Oᵀ(J ᵀR₁ᵀ c) contains W_OᵀW_O A (Ż term ≈ A), so dP̄ = Θ(η) at the first live step: aligned at
  j₀, no deficit.
- *Θ(1) init output* (readout std n^{−½}): ℓ′(f₀) depends on R through f₀ = R·ĥ, the even part
  E[(R·ĥ_t) Rᵀ…] survives and dP has an O(1) part at step 1 (random through f₀).
- *Tied embeddings* (R = Eᵀ up to a multiplier): R ↦ −R also flips every input x = E[id]; the forward is not
  invariant and the argument fails.

---

## 3. L2: the score change is built only by the score gradient (PROVED)

**Theorem L2.** Assume H_ind, H_unif and SGD (± heavy-ball momentum) in μP, and a fixed number of steps (Master Theorem
as in G7). For every k, the limit score s̄_k(t,s) = E[Z^{q_t,k} Z^{k_s,k}] is a continuous function of
{dS̄⁽ʲ⁾}_{j≤k} that vanishes when they all vanish.

*Proof.* Write W_{Q,k} = W_Q + Σ_{j≤k} ΔW_{Q,j} with ΔW_{Q,j} = −η_Q Σ_u dq_u⁽ʲ⁾ a_uᵀ/n (a = the attention input;
momentum only takes fixed linear combinations over j). In NETSOR⊤, Z^{W_Q y} = Ẑ^{W_Q y} + Ż^{W_Q y} with
Ż^{W_Q y} = Σ_{u: W_Qᵀu used} Z^u E[∂Z^y/∂Ẑ^{W_Qᵀu}]. The only vectors sent through W_Qᵀ are the query gradients
dq⁽ʲ⁾ (to backpropagate into the attention input), with Z^{dq⁽ʲ⁾} = Σ_s dS̄⁽ʲ⁾_{ts} Z^{k_s}. Hence
Z^{q_t,k} = Ẑ^{W_Q a_t,k} + R_Q, where R_Q (the ΔW_Q terms and the Ż term) is linear in {dS̄⁽ʲ⁾}; the same holds for
keys with W_K. The Ẑ^{W_Q ·} family is a centred Gaussian family independent of the Ẑ^{W_K ·} family and of every
Z not built from W_Q (H_ind), so E[Ẑ^{W_Q a_t}Ẑ^{W_K a_s}] = 0, and E[Ẑ^{W_Q a_t} R_K] is a sum of terms each linear in
some dS̄⁽ʲ⁾. Therefore s̄_k = (terms each containing a factor dS̄⁽ʲ⁾). The init score is 0 by H_unif. ∎

**Corollary C1 (the §5(b) layer-0 deficit).** Under H_sym, H_ind and H_unif, s̄₁ = 0 in every layer: the score change of
step 1 is Θ(n^{−½}) (CLT), against the recurrence's n⁰. The two pieces of Δq that the finding names are exactly the two
terms above: W_QΔa against W_K a (independent matrices: CLT), and the part built through dq = Σ dS k, which carries k but
whose coefficient dS̄⁽¹⁾ vanishes by L1.

**The hypotheses cannot be dropped.** *Shared QK* (q = k, Reformer): s = ‖q‖²/n is coherent at init, and
Δs_ts = (2/n)⟨W_Q a_t, W_Q Δa_s⟩ + … → 2σ²⟨a_t, Δa_s⟩/n ≠ 0 whenever the input change correlates with the input
(e.g. a shared token): aligned at step 1. *Score multiplier n^{−½}*: the init scores are Θ(1) random, attention is not
uniform, and the CLT pieces are Θ(1) after the n^{−½} normalisation (the n^{−½}/n⁰ dichotomy changes meaning).

**C2 (§5(b) layer 1): REFUTED under the stated hypotheses.** L1 and L2 hold in every layer of a pre-norm stack, since
the forward is R-independent and every layer's W_Q, W_K are independent. Executed check (§9, `twolayer.py`): a 2-layer
causal transformer (attention + GELU MLP per layer, with and without pre-RMSNorm, trainable embedding, no positions,
SGD) gives step-1 score-change slopes −0.536 / −0.524 (no norm, η = 1), −0.529 / −0.520 (norm, η = 1) and −0.53 / −0.57
(η = 4) for layers 0 / 1. Layer 1 is not aligned at step 1 at finite width. So the TP reference's r⁰ for layer 1 either
comes from a program that breaks H_sym, H_ind or H_unif (tied or zero-init unembedding, Θ(1) init logits, shared q/k,
a non-1/n score scale), or it is an error in the reference. A direct check: under H_sym the reference must return
exactly 0 for every step-1 backward·forward pairing when its particles are paired antithetically (R, −R).

---

## 4. The leading η-coefficient and generic nonvanishing (P1, P2)

### 4.1 Explicit leading coefficient (PROVED)

Model (the repo's `Programs.AttnNet`, generalised): frozen inputs H_q with Gram C = lim H_qᵀH_{q'}/n, any mask, uniform
init attention P (H_unif), W_Q, W_K, W_V, W_O iid N(0,1), Q = W_Q H/√n (K, V alike), A = PV, readout
f_p = ⟨v, W_O A_p/√n⟩/n, loss Σ_p ℓ(f_p, y_p), SGD with lr ηn. c_{jp} := ℓ′(f̄_{jp}, y_p).

**Proposition P1.** dP̄⁽²⁾(p,q) = −3η c₁ₚ (C Pᵀ c₀)_q, hence
dS̄⁽²⁾(p,q) = −3η c₁ₚ P_pq [h_q − Σ_r P_pr h_r], h := C Pᵀc₀, and c₁ₚ = c₀ₚ + O(η).

*Proof.* At step 1 the limit backward is gA_p = c₀ₚ G with G = W_Oᵀv/√n a fresh standard Gaussian (E G² = 1); the
value gradients are dV_{q'} = Σ_p P_{pq'} c₀ₚ G. Then V⁽¹⁾_q = V_q − η Σ_{q'} C_{qq'} dV_{q'} (the W_V update read on
H_q). At θ₁, gA⁽¹⁾_p = c₁ₚ[G − 2η Σ_{p'} c₀ₚ′ A_{p'}] (the W_O and v updates: the repo's derivation, `attn_step2.py`).
With E[G V_q] = E[G A] = 0, E[G·dV_{q'}] = (Pᵀc₀)_{q'} and E[A_{p'} V_q] = (PC)_{p'q}:
dP̄⁽²⁾(p,q) = c₁ₚ[−η Σ_{q'}C_{qq'}(Pᵀc₀)_{q'} − 2η Σ_{p'} c₀ₚ′(PC)_{p'q}] = −3η c₁ₚ (CPᵀc₀)_q (C symmetric). The dS formula is the softmax backward. ∎

Checks: C = I reproduces the repo's dP₁ = −3η c₁ₚ g_q, g = Pᵀc₀. For S = 2, causal: dS̄⁽²⁾(1,0) = −(3/4)η y₀y₁ + O(η²),
giving the repo's leading score_2 = (3/2)η²y₀y₁. The coefficient vanishes iff for every p with c₀ₚ ≠ 0, h is constant
on supp P_p. Causal masks generically violate this (rows see nested prefixes). Bidirectional uniform P gives
h = c̄₀·C1: constant iff C1 ∝ 1 (or c̄₀ = 0, a degenerate case where in this model nothing moves at all).

### 4.2 Analyticity (P2)

**Theorem P2.** Fix k, SGD with heavy-ball momentum β ∈ [0, 1), μP, a NETSOR⊤ network whose entrywise maps are
**polynomials**, with softmaxes over fixed position, depth or vocabulary axes, normalisers, and a cross-entropy or MSE
loss. Then every limit sum E[Z^aZ^b] at step k is a real-analytic function of the lr multipliers η ∈ ℝ^m on the open
set where every normaliser's limit input energy is positive. Hence either it vanishes identically, or its zero set is a
closed null set (on every line, discrete). It vanishes identically iff every Taylor coefficient at η = 0 vanishes, and
these coefficients are init-limit expectations obtained by differentiating the recursion (P1 is the first one for dP).

*Proof.* By induction on the program, with polynomial nonlinearities every Z is a polynomial in the init Gaussians whose
coefficients are analytic functions of η and of earlier limit scalars. Gaussian expectations of such polynomials are
analytic in those coefficients. The scalar operations (softmax of limit scores, exp of logits, 1/√(E Z²) on a positive
energy, momentum's fixed linear combinations) are analytic on that set. A real-analytic function that is not identically
zero has a closed null zero set. ∎

*Smooth non-polynomial φ (tanh, GELU, SiLU).* The limit is C^∞ in η (differentiation under the Gaussian integral with
polynomially bounded derivatives), so a nonzero leading coefficient gives nonvanishing for 0 < |η| < η₀ along each
ray: a **small-η** statement, the same kind as G7's ∂³_η f̊₁ ≠ 0. Analyticity for these φ is OPEN: Cauchy estimates on
strips do not survive Gaussian tails under composition. *ReLU*: OPEN beyond continuity.

**Applied to attention (SGD, ± momentum).** dS̄⁽²⁾ ≢ 0 whenever P1's coefficient is nonzero, so the score gradient is
aligned at step 2 and the score change from the update of step 2 on (L2), for all lr multipliers off a closed null
set (polynomial φ). Step 1 is always unaligned (L1). k* = j₀ + 1 where j₀ is the first live step of the attention
backward. Momentum does not change this: m₁ = g₁ carries the step-1 zero, and m_k is a fixed linear combination.

---

## 5. CE1: mean-blind attention, a permanent distributional null (REFUTES T1 without H_mb)

**Theorem CE1.** One attention layer (any number of heads) whose **value inputs** x_q are frozen data vectors with Gram
C, C1 = c1 (c > 0), a **bidirectional** mask (every query sees every key), H_unif, W_Q, W_K, W_V independent Gaussian
init, values used only through the attention average, and any TP-expressible trainable network downstream (residual
reading the query's own input, MLPs, trainable readout) trained by SGD. Then for every fixed k: s̄_k ≡ 0 (attention stays
uniform in the limit) and dS̄⁽ᵏ⁾ ≡ 0. The query/key gradients and the score changes stay at the CLT scale at every
step, though at finite n they are nonzero a.s. (a live path) and no exact finite-n invariance forces them to 0.

*Proof.* Induction on k with the invariant
(a) P̄_j uniform for j < k; (b) Z^{V_q,j} = Z^{V_q,0} + Z^{U_j}, with U_j independent of q; (c) every other vector up to
θ_{k−1} depends on the family (Z^{V_q,0})_q only through Z^{V̄} = S^{−1}Σ_q Z^{V_q,0}, and otherwise on Z's independent
of that family; (d) dS̄⁽ʲ⁾ = 0 for j < k.
*Step.* With P̄ uniform, A_p = V̄ + U for every p, so (c) holds for everything downstream, including gA_p. The value
gradient dV_{q'} = S^{−1}Σ_p gA_p =: ḡ does not depend on q', so the W_V update moves V_q by −η Σ_{q'} C_{qq'} ḡ
= −ηc ḡ, the same for every q: (b). By (d) and L2's proof, Z^{dq} = 0 and the limit scores stay 0: (a). For (d):
dP̄(p,q) = E[Z^{gA_p}Z^{V_q,0}] + E[Z^{gA_p}Z^{U}]. The second term does not depend on q. For the first, condition on
Z^{V̄} and on the independent rest W. The V-family is centred Gaussian with covariance ∝ C, independent of W, so
E[Z^{V_q,0} | Z^{V̄}, W] = (Cov(V_q, V̄)/Var V̄)·Z^{V̄} = ((C1)_q/S)/(1ᵀC1/S²)·Z^{V̄} = Z^{V̄} when C1 = c1. Hence
dP̄(p,·) is constant in q and dS̄ = P̄∘(dP̄ − ⟨dP̄⟩) = 0. ∎

*Kind.* For all Θ(1) constants (all lr's, any loss), under the data law "value-input Gram with constant row sums"
(e.g. distinct tokens with a frozen embedding, with or without a frozen positional embedding; repeated tokens with
equal multiplicities). It is distributional (a symmetry of the limit law: the values are exchangeable given their mean),
permanent at every fixed k, and not structural.

*Measured (§9).* Bidirectional, frozen embedding, 8 distinct ids, B = 1: dS slopes −0.477, −0.485, −0.51, −0.547 (steps
1–4, η = 4), and −0.48 … −0.50 over 7 steps at η = 1, while the loss falls (3.47 → 1.12). ΔW_Q stays at −1.0 (CLT;
aligned −0.5). Controls that break exactly one hypothesis become aligned from step 2: repeated ids [0,0,0,1,…,5]
(C1 ∦ 1): dS slopes −0.49, −0.08, +0.07; causal mask: −0.42, −0.18, +0.02.

*Strongest true replacement.* Under H_mb, P1's coefficient is nonzero for generic C, y (it is a nonconstant linear
function of C1 on each row's support), so P2 applies. With a **trainable** embedding feeding the values, the symmetry is
broken only at higher order. Heuristic: the q-dependent input change −η c_q Rᵀ e reaches the values as W_V Rᵀ c_q and
meets gA through ΔW_O's A-component only at step 3, giving a coefficient O(η³) times the variation of c̄·c_q across q.
Measured: bidirectional + trainable embedding stays near −0.47 for 7 steps at η = 1 and reaches −0.33 at steps 4–7 at
η = 2. The coefficient is very small, so attainment is a small constant.

---

## 6. Adam / sign / Lion and Muon at step 1: Θ(1) score change with a random limit (A1)

L1 makes dS̄⁽¹⁾ = 0 but not dS⁽¹⁾: √n·dS⁽¹⁾ → ξ in law, a nondegenerate Gaussian. In the attention model of §4.1 the
backward is linear in R, which is Gaussian and independent of the rest, so dS⁽¹⁾ is exactly conditionally Gaussian given
the other weights, with a conditional covariance that converges by the LLN. A scale-invariant update discards the n^{−½}.

**Theorem A1.** One attention layer on inputs x_u (uses u = (batch, position)) whose coordinates (x_{uj})_u are iid
over j, N(0, Γ) (layer 0 at init: embedding columns), with keys K_{si} = (W_K x_s)_i/√n (iid over i, N(0, Γ_K) given x),
H_ind, H_unif. First step of Adam with β1 ∈ [0,1) (bias-corrected: sign at ε = 0), sign descent or Lion, in the regime
H_ε, with W-lr η/√n. Then the limit in law of the score change of step 1 is Φ(ξ) = Φ^Q(ξ) + Φ^K(ξ), with
Φ^Q_{ts'}(ξ) = −η√(2/π) E_κ[(Γ a)_t κ_{s'} / √(aᵀΓa)], a = ξκ, κ ~ N(0, Γ_K), and symmetrically for Φ^K. Moreover
⟨ξ, Φ(ξ)⟩ = −η√(2/π)(E_κ‖ξκ‖_Γ + E_q‖ξᵀq‖_{Γ_K}) < 0 whenever Γ^{½}ξΓ_K^{½} ≠ 0. Hence Φ(ξ) ≠ 0 a.s., and the
step-1 score change is Θ(1) in probability, with a random limit.

*Proof.* G_{ij} ∝ Σ_{u,s} dS_us K_si x_uj, and sign(G_{ij}) = sign(Σ_{u,s} ξ̃_us K_si x_uj) with ξ̃ = √n dS (positive
rescaling is irrelevant). Then ΔQ_{ti} = −(η/n)Σ_j sign(a_i·x_{·j}) x_tj with a_{iu} = Σ_s ξ̃_us K_si. Conditional on
(ξ̃, K), the average over j is an LLN over iid columns, uniform over a in compacts away from 0 (halfspace indicators form a
Glivenko–Cantelli class). Its limit is −η E[sign(a·X)X_t] = −η√(2/π)(Γa)_t/√(aᵀΓa), a Gaussian identity (checked
numerically to 3 digits). Averaging ΔQ_t·K_{s'} over i gives Φ^Q. The terms W_QΔx·K, ΔQ·ΔK and ΔW_QΔx·K vanish:
independent matrices, or an odd function of a Gaussian times an independent factor. Contracting with ξ:
Σ_{t,s'} ξ_{ts'}(Γa)_t κ_{s'} = aᵀΓa, so ⟨ξ, Φ^Q⟩ = −η√(2/π)E√(aᵀΓa) < 0 unless ξκ ∈ ker Γ a.s. Continuous mapping
with ξ̃ → ξ in law finishes the proof. ∎

**Muon.** NS applies an odd polynomial p_K to the singular values of G/‖G‖. For the quintic (3.4445, −4.7750, 2.0315),
p(x)/x = a + bx² + cx⁴ has discriminant b² − 4ac = −5.19 < 0, so p(x) > 0 for x > 0, and so does every iterate.
Hence ⟨G, NS_K(G)⟩ = Σ σ_i p_K(σ_i/‖G‖) > 0 whenever G ≠ 0: the same descent identity, so the Muon step-1 score
change is Θ(1) with a random, a.s. nonzero limit (left singular space ⊂ span{k_s}, right ⊂ span{x_u}). The step is
scale invariant, so the n^{−½} drops out as for Adam.

**H_ε cannot be dropped.** At fixed ε₀ with ε sized for the training-scale gradient, the step-1 W_Q gradient is n^{−½}
below ε. The update becomes G/ε (degree 1) and inherits L1's zero: this is the repo's TP limit (findings 2026-10-31)
and why the TP reference reports n^{−½} for Adam too.

**Measured (§9).** Adam, lr 0.02: ΔW_Q at −0.50 from step 1 (μ, trivially). The score-change slope is −0.089 at step 1
(SGD: −0.485) with dS at −0.465: Θ(1) although the gradient is at the CLT scale. Correlation of the step-1 score-change
matrices of two init seeds on the same data: −0.11, −0.04, −0.09 at n = 256, 1024, 4096 (step 2: −0.12, −0.05, 0.23),
with magnitude flat at 0.0039–0.0041. A random limit. SGD's step 3 converges to a deterministic limit instead
(correlations 0.39, 0.70, 0.96).

*Kind.* For all constants, given H_ε, at layer 0 with Gaussian-init inputs and Γ^{½}ξΓ_K^{½} ≠ 0. Deeper layers and
steps ≥ 2 with β1 > 0 are OPEN. G3's hypothesis (2) is the relevant caveat: an adversarial history can cancel the
momentum numerator (β1 = ½, history (2Z, −Z)). Note that ρ̄ in T1's deterministic sense does not exist here; T2 needs
"Θ(1) in probability with no atom at 0", which A1 gives.

---

## 7. Depth softmax (D1, exact) and its distributional behaviour

h = Σ_s α_s v_s, α = softmax_s(l), l_s = w·k_s (k_s = RMSNorm(v_s)), w zero-init. Backward:
dl_s = α_s⟨g, v_s − h⟩, dw = Σ_s dl_s k_s, and Σ_s dl_s = 0 (softmax centring).

**Theorem D1 (structural zero, every n, every step).** dw ≡ 0 at a read whenever its support (sources with α_s > 0,
i.e. all of them) has (i) one source, or (ii) all keys equal, k_s = k_{s'}, or (iii) all values equal, v_s = h.
*Proof.* (i) α ≡ 1, so dl = ⟨g, v − v⟩ = 0. (ii) dw = Σ_s dl_s k = (Σ_s dl_s)k = 0. (iii) dl_s = α_s⟨g, 0⟩ = 0. ∎
The query's gradient is the sum over reads/positions, so it is zero iff every read of that query meets (i)–(iii). The
same criterion gives attention's exact zeros: a causal row t = 0 (one visible key), and a row whose visible keys are
one tensor (e.g. equal token ids at layer 0 without positions, where dq_t = 0 exactly). Checkable rule for the engine's
structural-zero pass: *a softmax group whose support has a single distinct key expression or a single distinct value
expression (node identity, or proven equal, including several zero-init entries that are all exactly 0) gives its
logit parameters an exactly zero gradient.* Fuzz 34's `read3` is case (i), which the recurrence misses.

**Distributional (otherwise).** dl_s is a backward·forward width sum, so by L1 it vanishes in the limit at step 1, and
the logit change after step 1, Δl_s = −η Σ_{s'} dl_{s'}(k_{s'}·k_s)/n, is at the CLT scale. This matches the engine's
reading of r^{−3/2} at step 1 and r^{−1} later. From step 2 P2 applies (generic O(η) coefficient). A mean-blind analogue
of CE1 needs sources exchangeable given their mean, which blocks at different depths are not generically. The Adam/Muon
A1 mechanism applies verbatim at step 1.

---

## 8. Lookups, top-k, scans (K1, R1, S1)

**Lookups (K1, PROVED).** x_u = E[id_u]. The fan-in "sum" is a one-hot read, exact, with no coherence question. A row
changes only through its own uses: ΔE[v] = −η Σ_{j≤k} Σ_{u: id_u = v} dx_u⁽ʲ⁾, a finite sum over uses whose
n-scaled limit is a finite combination of backward limits. It is nonzero generically (P2; at step 1 dx_u is odd in R, so
pairings of ΔE[v] with forward vectors are 0 by L1 while the row's own norm is Θ(1)). What depends on the id law is the
*exposure*: the share of reads at step k + 1 whose row has moved is π_k = Σ_v p(v)(1 − (1 − p(v))^{kBT}).
- Fixed vocabulary, or any law with Θ(1) mass on a fixed finite set of ids (e.g. Zipf with exponent > 1 as V grows):
  π_k = Θ(1) for every k ≥ 1. Attained at step 1 after the first use.
- Uniform ids with V = n^c: π_k ≈ kBT/V → 0 at fixed k. Not attained at any width-independent step (a growing horizon:
  k ≍ V/(BT)). This is a data-exposure deficit, not an alignment deficit. The minimal hypothesis is
  liminf_n π_k > 0, i.e. the next read's id has positive probability of a past use.
- Tied embedding/readout breaks H_sym (§2).

**Top-k routing (R1).** out = c Σ_{e∈topk(s)} w_e v_e with N, k fixed.
- *Positive limit margin (PROVED).* If the limit router scores s̄_e (per use, deterministic) have no tie at the k-th
  boundary, then finite-n selections equal the limit selection with probability → 1 (scores converge, indicators are
  continuous off ties). All sums then have the limits of the network with the selection frozen, and T1 for the expert
  values reduces to the linear/entrywise primitives with data exposure Bk/N. Routing changes at step k in the limit iff
  s̄_k crosses the boundary, a deterministic event. With analytic dependence (P2) the tie set {η : s̄_e(η) = s̄_{e'}(η)}
  is closed and null, so for generic lr's routing changes only at width-independent steps, never after Θ(log n).
- *μP router at init (logits → 0, the readout-like scaling).* Every pair ties in the limit, and the init selection is
  decided by the n^{−½} fluctuations: a random selection in the limit (finitely many patterns). Statements hold
  conditionally on the pattern, for each pattern of positive limit probability. After step 1 the router change is Θ(1)
  and aligned (ΔW_r ∝ Σ dr_u x_uᵀ against x: a forward·forward sum, not subject to L1 since dr is a scalar per expert),
  so from step 2 the selection is deterministic for generic η. At finite n the fraction of swapping uses is
  ≍ (step/margin)·density(0), i.e. β = 1 in the engine's flip term for a margin law with continuous positive density at 0.
- Non-gradient balancing bias b: changes selection only. Covered by the margin statement at each step.

**Scans (S1).** Linear attention / gated delta rule unrolled: o_t = Σ_s β_s(q_t·Φ(t,s)k_s)v_s. The score-like width sum
and dP behave as in attention: L1 (step-1 zero), L2 (with independent q/k maps) and P2 (generic from step 2) hold
with the same proofs. Without a softmax there is **no centring**: dq_t = Σ_s dP_ts β_s Φ(t,s)k_s, so a q-constant dP
does not cancel and CE1 cannot occur (H_mb is not needed). Erasure terms k_t·S_{t−1}… are further width sums
(forward·forward: coherent where inputs coincide; backward·forward: L1). Decay and β gates are per-channel or per-head
sums over positions, not width sums. *Cumsum/cumprod* (fixed T): fixed linear maps (cumsum is invertible) or telescoping
products, so ρ̄ of the output is a fixed image of the input's and vanishes iff the input's does: PROVED, no extra
hypothesis.

**Value sum over positions** (A = PV, T fixed): not a width sum; Θ(1) whenever V is. For growing T (T = n^c) its
coherence is the average pairwise correlation of the V_s. At init with distinct tokens it is incoherent, and a trained
common component requires a common part of Σ_p P_pq gA_p across q: OPEN.

---

## 9. Experiments (what was run, what was found)

Scripts: `attn_exp.py`, `seedcorr.py`, `twolayer.py` (python3 + torch
2.15 CPU, float64).

**Model.** One causal head, μP in multiplier form, raw N(0,1) weights: x = E[id] (V = 32, T = 8, B = 4),
Q = xW_Qᵀ/√n (K, V alike), scores QKᵀ/n, A = PV, h = x + AW_Oᵀ/√n, logits hRᵀ/n, CE averaged over positions. SGD:
θ −= ηn∇θ on all parameters. Adam: β1 = 0, β2 = 0.99, ε = 1e−14, lr η for E and R, η/√n for W's. Widths 128–2048,
4 seeds, same data across widths. Reported: log–log slope of rms(dS) (gradient of the step), rms(ΔW_Q) and the
rms score change after the update, at steps 1–4. Aligned / CLT slopes: dS 0 / −½, ΔW_Q −½ / −1, score change 0 / −½.
The fit rms² = a² + b²/n per step separates the limit coefficient a from the CLT coefficient b.

| condition | dS slopes (steps 1–4) | ΔW_Q | score change |
|---|---|---|---|
| SGD fixed batch η = 0.5 | −.47 −.44 −.39 −.32 | −.96 −.94 −.88 −.81 | −.49 −.49 −.47 −.44 |
| SGD fixed batch η = 1 | −.47 −.39 −.27 −.18 | −.96 −.88 −.75 −.65 | −.49 −.47 −.41 −.33 |
| SGD fixed batch η = 4 | −.47 −.15 −.06 −.01 | −.96 −.62 −.53 −.49 | −.49 −.29 −.11 −.01 |
| SGD **fresh** random batches η = 4 | −.47 −.22 −.12 −.17 | −.96 −.74 −.62 −.65 | −.49 −.38 −.42 −.35 |
| Adam lr .02 fixed | −.47 −.46 −.44 −.42 | −.50 −.50 −.49 −.48 | **−.09** −.08 −.06 −.04 |
| bidir., frozen E, distinct ids (CE1) | −.48 −.49 −.51 −.55 | −.99 −.99 −1.01 −1.07 | −.52 −.53 −.54 −.63 |
| bidir., frozen E, ids 0,0,0,1..5 | −.49 −.08 +.07 +.06 | −.98 −.53 −.41 −.32 | −.43 +.01 … |
| causal, frozen E, distinct ids | −.42 −.18 +.02 −.06 | −.93 −.69 −.46 −.55 | −.45 −.21 +.04 … |

Step-2 limit coefficient vs lr (fixed batch, causal): √(a₂² − a₁²) = 0.47, 0.98, 2.0, 4.05, 7.8 (×10⁻⁴) at
η = 0.5, 1, 2, 4, 8, with b ≈ 5.2×10⁻³. So a₂ ≈ 1.0×10⁻⁴·η, **linear in η**, and the crossover width
n* = (b/a₂)² ≈ (52/η)²: 2700 at η = 1, 170 at η = 4. Some large-η runs (η ≥ 8, B = 1 at η = 4) overshoot by step 3–4.
Their late slopes are not used.

Two-layer runs (`twolayer.py`, causal, GELU MLP, ± pre-RMSNorm, 3 seeds): step-1 score-change slopes layer 0 / 1 =
−0.536 / −0.524 (η = 1), −0.53 / −0.57 (η = 4), −0.529 / −0.520 (norm, η = 1); dS slopes −0.44…−0.50 in both layers.

---

## 10. Explaining §5's measured deficits

**(a) SGD at lr 0.05, W_q/W_k at the unaligned order at steps 2–4; Adam at μ from step 1.**
1. *Step 1*: a zero limit coefficient (L1): the exact onset −1.5 is the truth, not a finite-size effect.
2. *Steps 2–4*: neither Θ(log n) nor a zero, but a **small constant**. The drive of dS is dP = ⟨dO, V⟩, built at
   first order by the step-1 updates of W_V, W_O, the readout and the embedding (P1), not by the q·k alignment itself. So
   there is no product saddle: the q·k score has no "both factors small" structure, since its gradient is dS·k whatever
   the existing q–k correlation. The coefficient is O(η) (measured a₂ ∝ η), and the crossover width is ∝ η^{−2}. The
   engine's run sharpens this. `sgd_onset_check` draws **fresh** uniform token ids and **uniform labels independent of
   the inputs** at each step. At the init limit (uniform softmax output), E_y ℓ′(0, y) = E_y[1/C − e_y] = 0: the
   population gradient vanishes, and each leading coefficient is a bilinear form in labels of different batches
   (c⁽¹⁾·c⁽²⁾ = δ_{y₁y₂} − 1/C, mean 0), carried only by token and label overlaps between batches. With widths 16–128
   (head_dim 8–64) and lr 0.05, the aligned part sits far below the CLT part n^{−½}. In my fresh-batch runs at η = 4
   the alignment is visibly weaker than on a fixed batch (slopes −0.22/−0.12/−0.17 vs −0.15/−0.06/−0.01).
   *Prediction*: on a fixed batch or a learnable task, at larger lr or larger width, steps ≥ 2 reach the aligned slope,
   with the crossover width scaling like η^{−2}.
3. *Adam*: the update is scale invariant, so "at μ from step 1" is automatic and is not evidence of alignment. But
   the score change also is Θ(1) from step 1 (A1), with a random direction set by the init fluctuation ξ: that is the
   real alignment content, and it holds only while ε is below the CLT gradient.

**(b) TP limit: layer-0 step-1 score change n^{−½}, layer 1 aligned.** Layer 0: a zero limit coefficient, by C1
(readout parity plus W_Q ⊥ W_K). Layer 1: C2. The same theorem forces n^{−½} in every layer, and finite-width execution
agrees, so the reference's layer-1 r⁰ must come from a broken hypothesis or a bug. The antithetic test of §3 decides
which.

---

## 11. Table: primitive × optimizer (k counted from j₀, the first live step of the path's backward)

| primitive / sum | SGD (± momentum) | Adam / sign / Lion | Muon |
|---|---|---|---|
| attention dP, dS (score gradient) | step 1: zero limit (L1, H_sym). Aligned at **j₀+1** off a null set of lr's (P2; polynomial φ; smooth φ: small η), coefficient O(η) (P1). **Not attained** under mean-blindness (CE1); hypothesis H_mb | gradient as SGD (the gradient is optimizer-independent at step 1) | as SGD |
| attention score change / ΔW_Q·x·k | update j₀ at CLT (C1). Aligned from update **j₀+1** (L2 + P2). Not attained under CE1. Hypotheses H_ind, H_unif | Θ(1) in law from update **j₀** (A1), random limit; deterministic part from j₀+1 once n ≫ (b/aη)². Hypotheses H_ε, Γ-nondegeneracy | as Adam (nuclear-norm descent identity), H_ε for Muon's ε |
| attention value sum, T fixed | not a width sum: Θ(1) whenever V is, at j₀ | same | same |
| attention value sum, T = n^c | OPEN | OPEN | OPEN |
| depth softmax (query gradient / logit change) | **exact zero, all steps** if every read has one source / one distinct key / one distinct value (D1). Else as attention: step j₀ CLT, aligned j₀+1 (P2) | logit change Θ(1) in law at j₀ (A1 mechanism), H_ε | as Adam |
| lookups (row change at next read) | Θ(1) at the step after a use iff liminf π_k > 0. Fixed V: step 1. Uniform ids, V = n^c: **not attained** at fixed k (growing horizon k ≍ V/BT) | same (exposure, not scale) | same |
| top-k routing | positive margin: selection frozen, reduces to linear/entrywise with exposure Bk/N; routing changes only at width-independent steps for generic lr. μP router at init: random selection, statements conditional on the pattern; deterministic from step 2 | same, conditional on H_ε for the router's step | same |
| linear attention / delta-rule scan | as attention without CE1: step j₀ zero (L1), aligned j₀+1 (P2, H_ind) | Θ(1) in law at j₀ (A1 argument, same proof with dP in place of dS) | as Adam |
| cumsum / cumprod scan | inherits its input's alignment exactly (fixed invertible map / telescoping) | same | same |

Nowhere in this scope is a Θ(log n) onset forced by the structure: the attention drive is first order in the other
updates. Θ(log n) arises only if a design makes dP itself a product of two small factors, e.g. zero-init W_O and zero-init
W_V together (dP ∝ ⟨W_Oᵀ…, W_V…⟩ with both factors starting at 0). That is the §5 product saddle, and the engine's
j₀ analysis sees the zero inits.

---

## 12. Third-recurrence rules for these primitives (input to T2)

With j₀ the first live step of the primitive's backward (from the engine's structural-zero pass, extended by D1), the
lower-bound alignment indicator a_k ∈ {0 (CLT), 1 (aligned)} per sum:
- attention dP/dS, depth-read dl, linear-scan dP: a_{j₀} = 0 under H_sym (else 1); a_k = 1 for k ≥ j₀+1 under H_mb
  (softmax cases) and nonvanishing of P1's coefficient (generic). Under CE1's data law, a_k = 0 for all k (state it).
- score / logit change: SGD: a_k = 1 iff some a_j = 1 for the score gradient with j < k (L2). Adam/Muon in the H_ε
  regime: 1 from j₀ (in law).
- lookups: a_k = 1 iff the exposure π_{k−1} is bounded below (fixed-V laws: k ≥ 2).
- top-k: inherit from the frozen-selection network when the margin is positive. Under limit ties, condition on the
  pattern.
- cumsum/cumprod: copy the input's indicator.
k* for these primitives is j₀ + 1 (SGD) or j₀ (scale-invariant optimizers, in law), except under CE1 or an exposure
deficit, where no width-independent k* exists.

---

## 13. Formalisability (Lean 4 + Mathlib)

Clean as stated:
1. **L1's core**: if X and −X have the same law and X → c in probability with c deterministic, then c = 0. A few lines
   with Mathlib's `MeasureTheory` (convergence in probability, `IdentDistrib`). The engine-side content (backward
   linear in R) is a statement about the repo's existing Lean ops: provable on `Ops/` attention programs.
2. **D1**: the softmax Jacobian's rows sum to 0, so dw = Σ dl_s k_s = 0 for one source, equal keys or equal values.
   Finite algebra. It certifies a new structural-zero rule for the engine's verified core (a decision procedure: "single
   distinct key or value expression in a softmax support").
3. **P1** for C = I is already the repo's `AttentionLimit/Step2.lean`. The Gram-C generalisation is the same
   computation with C in place of I.
4. **Muon positivity**: p(x)/x = a + bx² + cx⁴ > 0 by the discriminant, so ⟨G, NS_K(G)⟩ = Σσ p_K(σ) > 0. Needs the
   SVD/spectral theorem (Mathlib has `Matrix.IsHermitian.spectral_theorem`). Moderate.
5. **The Gaussian identity** E[sign(a·X)X] = √(2/π)Γa/√(aᵀΓa) and the descent identity ⟨ξ, Φ(ξ)⟩ < 0: moderate
   (Mathlib Gaussian measures). The limit exchange (Glivenko–Cantelli for halfspaces) is harder.
6. **CE1's finite-dimensional step**: E[V_q | V̄] = V̄ under C1 = c1, i.e. ((C1)_q/S)/(1ᵀC1/S²) = 1. Trivial. The
   full statement needs the TP induction (as hard as the repo's AttnNet limit proofs).
Hard: P2 (analyticity of TP limits in η) needs the Master Theorem in Lean.

**Most valuable next result.** (i) Run the antithetic-R check on the TP reference's 2-layer program (decides C2).
(ii) Add D1's criterion to the structural-zero pass (fixes the missed fuzz-34 zero). (iii) State H_mb, "not mean-blind",
as an assumption on fully visible attention over frozen value inputs, since no structural check can see the Gram.
(iv) Theory: extend A1 to steps ≥ 2 with β1 > 0 under a negation-invariance hypothesis à la G3(2), and prove
analyticity in η for tanh/GELU (or show it fails), which decides whether P2 holds for all but a null set of lr's or only
for small η.
