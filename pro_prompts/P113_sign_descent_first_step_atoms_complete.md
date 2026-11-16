# Sign descent's first step at a wide network's initialisation when the leading gradient has exact zeros: the complete theory and the engine rule

## What this is for

I'm building a scaling engine that derives, from a network's computation graph, the per-parameter rules (init scale, learning-rate multiplier, Adam ε, and so on) that make hyperparameters transfer across width, depth, batch size and training length. It takes the infinite-width limit with Tensor Programs. One quantity it needs is the first-step curvature-to-gain ratio of each parameter group h:

- θ_h ← θ_h − c·η_h·u_h, with u_h the step direction: sign descent sign(g), or damped Adam g/(|g| + ε_A);
- L_held(c) is the loss on an independent held-out batch after this one step from initialisation;
- a = −dL_held/dc and b = d²L_held/dc², both at c = 0; κ = E b / E a, so c* = E a/E b is the quadratic-model optimum.

The engine uses κ to transfer the base learning rate between architectures: for example from a dense Llama to a hybrid with gated-delta-rule layers. It computes E a and E b from the deterministic width limit, by exact kernel recursions where they exist and by a particle program elsewhere.

**The problem.** Under sign descent, sign(0) = 0. With a finite token vocabulary, some data events of positive probability make a gradient entry's leading-order (width-limit) value exactly 0 while its finite-width value is not. The finite-width sign is then decided by fluctuations. The limit computed with sign(0) = 0 is wrong, and the curvature changes at O(1). I need the complete theory: when this happens, what the correct limit is, how to detect it from the graph and the data law, and the finite-width corrections. The answer becomes an engine rule (derive with a stated correction, or refuse) and is later formalised in Lean 4 + Mathlib.

Please give the complete theory, as far as it goes. Be ambitious: prove the general theorems, not only the examples, and go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply; don't put proofs in attached files.

## Setting

- **Width.** m → ∞. Batch size B (N loss rows over the batch and its positions), K classes, depth and sequence length are fixed.
- **μP initialisation.** Hidden weights are i.i.d. N(0, σ²/fan_in). Token embeddings are i.i.d. N(0, 1) per coordinate. The readout is R = (λ_R/m) Z with Z i.i.d. N(0, 1). It is untied and read only at the output: logits f_i = R x_i, with x_i the final features. Call this a **BP-like readout**: its law is symmetric under R ↦ −R and nothing else reads it.
- **Learning rates.** Maximal update: each group's learning rate is set so that every intermediate tensor moves Θ(1) per coordinate per unit step. In particular no width-pooled scalar moves Θ(√m).
- **Data.** Inputs are token sequences from a finite vocabulary with a finite, rational data law, so identical rows occur with positive probability. Labels follow a declared law.
- **Notation.**
  - r = p − e_y and H = diag(p) − ppᵀ.
  - At the limit the logits vanish, so p = 1/K, r₀ = 1/K − e_y and H₀ = (I − 11ᵀ/K)/K.
  - The **leading gradient** of group h is G = Σ_i r₀ᵢᵀ R J_i, with J_i = ∂x_i/∂θ_h.
  - The **leading model** computes the limit with sign(G) and sign(0) = 0.
  - F = lim √m · P f_train is the readout fluctuation of the training logits (Gaussian, odd under R ↦ −R).
- **Kinds of tie.**
  - An **exact-tie atom** is a data event of positive probability on which G vanishes identically at every finite width. Example: N identical sequences with label counts balanced, n_k = N/K.
  - A **limit-only tie** is an event on which G vanishes in the normalised limit but not at finite width. Example: under uniform attention at initialisation, rows "AB" and "BA" at position 1 have the same limiting value input (e_A + e_B)/2, but their finite-width attention logits q·k/m differ.
  - **Whole-group** and **partial (per-coordinate)** atoms: a whole-group tie holds for every coordinate of the group; a partial atom holds only on some coordinates, for example on a ReLU activation stratum.

## What is known (refereed; you may quote these)

**Readout group.**
1. A Gaussian readout coordinate has an exact zero gradient only when its feature is zero on every training loss row. Leading-order atoms come from cancellation.
2. A readout class-k atom holds iff C_d r_k = 0, where C_d is the training-row feature Gram matrix and r_k the class-k residual column (analytic features). Equivalently, with row signatures sig_i, Σ_i r₀ᵢₖ sig_i = 0. The detector's arithmetic: Σ_i c_ik sig_i = (S − K·S_k)/K, and Σ_k (S − K S_k) = 0, so K − 1 checks suffice. Label balance is not the criterion: rows A, B, A + B with labels 1, 1, 2 form an atom.
3. **Correction for the readout:**
   - A_Gauss = A_zero;
   - B_Gauss = B_zero + E[WᵀH₀W];
   - W_k(F) = −λ E_ν[H·1{G_k(V) = 0}·sign(Vᵀ(F H₀)_{:k})];
   - the extra Gaussian environment has dimension ≤ rank(C_train)(K − 1);
   - it is evaluated through E[sign X · sign Y] = (2/π) arcsin ρ.

   Known example (one token, K = 2, B = 2, class-1 probability q, i.i.d. standard Gaussian features, λ = λ_R = 1, μ = √(2/π)):
   - A = λμ(2q−1)²;
   - B_zero = [q² + (1−q)²]λ²μ² and B_Gauss = λ²μ²;
   - Monte Carlo at m = 4096: 0.3671 / 0.6367 against 0.3692 / 0.6366.

   More goldens (zero / Gaussian readout): K = 3, B = 3, two tokens: 0.1377 / 0.1548; a rank-2 atom (K = 2, B = 4): 0.1421 / 0.1620; ReLU features (K = 2, B = 3, no label-balanced batch, so atoms are per-column strata): 0.1057 / 0.1124, with ΔB = (λ²μ²/16)·Σ_t tok_t·Pr(t forms a balanced pair) = 0.006714 exactly.
4. **Damped Adam with ε_A = ε*·s_m, ε* > 0** (s_m the gradient's typical scale): no correction, with an O(1/m) error. At ε_A/s_m ≍ m^{-1/2} the behaviour is intermediate: Monte Carlo goes from 0.4710 to 0.4874, between the sign value 0.6366 and the ε* > 0 value 0.3692.

**Hidden groups.**

5. **Class-permutation cancellation (proved).** On a whole-group exact tie, E[r₀ᵀT] = E[r₀ᵀQ] = 0 at every m, with no parity assumption: g(ΠR) = g(R) and T(ΠR) = ΠT(R). The atom's contribution to A → 0, and B → E[WᵀH₀W] when the pooled acceleration is o(√m).
6. **Local-averaging representation.** W = w(F) = lim (1/m) Σ_j b_j sign(q_jᵀF) holds for single-layer groups and for bias-vector groups. Sign-projection mean: E[z sign(zᵀv)] = μ v/‖v‖.
7. **Known counterexamples, all outside μP.** They all need a width-pooled scalar moving Θ(√m) per step: a full m×m group at step η/m giving E b_true = 0 while E[WᵀH₀W] = η²λ²/2; shared scalar gates giving p + 1 Gaussian modes. At maximal-update rates a shared or pooled scalar's tangent is O(m^{-1/2}): m·E[τ²] = 6.55 for p = 2 gates.
8. **Numerics at maximal-update rates (m up to 4096).** The rule B_true = B_lead + E[WᵀH₀W] held in every hidden case tested:
   - one token, K = 3, B = 3, labels (.5, .3, .2), x = tanh(h + ½), sign step on W_eff: B_lead = 0.0350, B_true = 0.0427 (= κ²/K with κ = ημ²λ_R E tanh′(Z + ½)), a₁ = 0.0178;
   - tanh bias vector, K = 2, B = 4, two tokens, label laws (.6, .4) and (.3, .7): ΔB = 0.0098, a₁ = 0.0100 (measured 0.0114 ± 0.0006);
   - ReLU bias, K = 2, B = 3 (per-coordinate atoms only, no whole-group tie): ΔB = 0.0034, a₁ = 0.0095.

   Whole-group ReLU ties have probability 2^{-m}, so ReLU hidden atoms are always partial.

**Detection.**

9. **Atomic independence (A1).** For analytic non-polynomial activations, pairwise non-parallel Gaussian ridges are linearly independent. A blanket version fails: norms make scale-only differences identical; softmax and LayerNorm shifts make relations; tanh(−t) = −tanh t and φ(t) − φ(−t) = t for SiLU/GELU. With identical token multisets under uniform attention, two sequences give identical features. With those merged, a depth-2 residual / RMSNorm / uniform-attention net has λ_min/λ_max = 8.2e-3 (tanh), 8.6e-3 (SiLU) at m = 2048.
10. **A working exact-vs-limit classifier.**
    - Finite level: value-number nodes with sums, means, residual adds, attention key sets and masks canonicalised as multisets, and linear maps expanded.
    - Limit level: additionally rewrite μP softmax attention to the uniform mean.
    - An atom is exact if its finite-level relation is 0, limit-only if only its limit-level relation is 0.

    It agrees with finite-width residual ratios on 8 worked examples. Enumerate batches as count vectors of (sequence, label) cells (C(V^T K + B − 1, B), not V^{BT}K^N). Under independent signatures the condition decouples into per-class label balance per signature class.
11. **ReLU strata.** Atom probability 13/32 = 5/16 (all-inactive) + 3/32 (active cancellation) in a worked case. All-inactive strata are harmless, since J = 0 there and the true gradient is exactly 0.

**Limit-only ties.**

12. On a limit-only tie the normalised gradient converges to O + E, and the limiting sign is sgn(O + E):
    - O = Σ_i r₀ᵢᵀ B_i is readout-**odd**, with B the readout contraction of the first hidden fluctuation;
    - E = Σ_i (H₀F_i)ᵀ A_i is readout-**even**, with A the leading readout contraction.

    With S_even = sgn E·1{|E| > |O|} and S_odd = sgn O·1{|O| > |E|}:
    - ΔE a = −E[r₀ᵀV(S_odd)];
    - ΔE a vanishes under an involution Y ↦ −Y fixing E, r₀, V and the leading signs. A counterexample to ΔE a = 0 exists, but it uses a √m-normalised contraction, which μP never has.

    Conjecture: in μP graphs, Y (√m times the first correction of the tie combination), given every law-of-large-numbers limit, is a centred Gaussian independent of the readout Gaussians, and enters V and the acceleration only at o(1). Then ΔE a = 0 and ΔE b = E[W_evenᵀH₀W_even] + E[W_oddᵀH₀W_odd] + 2E[r₀ᵀQ(S₀ + S_odd, S_even)].
13. **Worked limit-only example.** One causal attention layer, uniform in the limit, then a linear readout; K = 2; batch {AB, BA} with labels (1, 2) at position 1; sign step on W_V; v = λ_R σ_v, q = σ_q σ_k.
    - Gaussian embeddings: E b → η²λ²/π² · v/(v + q) and √m·E a → ηλ·E√(F² + Y²)/(2π), with F ~ N(0, v²) and Y ~ N(0, q²). Measured 0.05067 vs 0.05066 at v = q = 1.
    - Orthogonal block embeddings (‖e‖² = m): E b → η²λ²/π² · arctan(v/q).
    - So the constant depends on the embedding law and on other groups' base constants.
    - For uniform attention at init, Y = √m(ℓ_A − ℓ_B)/2 has variance σ_q²σ_k²‖e_A − e_B‖²/(2m), exactly.

**Finite-width corrections.**

14. Under a small-ball condition (SB), P(0 < |G| ≤ s) ≤ L s:
    - |E a_m − A₀| ≤ C_A/√m + 2M*𝒟₁/m, and the same for b; the certified constant is about 150× loose;
    - population integrals 𝒜(m^{-1/2}) and 𝓑(m^{-1/2}) are accurate to O(1/m).

    When SB fails, for example P(0 < S ≤ s) ∝ √s, the measured rate is m^{-0.28} against a predicted m^{-1/4}.
15. **The first-order gain term.** a₁ = −E[(H₀F_held)ᵀW] misses a **boundary term** α_bd on partial ties.
    - With identical rows, the tied class k's sign boundary p_k = 1/K moves by O(t), t = m^{-1/2}, through the second-order softmax term. For one token and Gaussian H:

      α_bd = −λλ_R√(2/π) · Σ_{k tied} (1/K − q_k)(K−2)/√(2πK(K−1)).

      Predicted 0.3308, measured 0.3306–0.3319.
    - α_bd vanishes at K = 2, on fully tied events, and when the held label law is uniform on the tied classes.
    - A K = 4 case: the measured √m coefficient is 0.6577 ± 0.0022 against 57/40·q* = 0.6564, with q* = √(2/(3π)).
    - Other examples:
      - (b) K = N = 4, V = (1, 3, 0, 0), H = 1, held label 1: α_bd = (21/20)·√(2/(3π))·λλ_R.
      - (c) K = N = 2, V = (1, 1+S), H = 1, S = 0 with probability ¼ and Uniform(0, 1] otherwise: α_bd = 2c₀E[(−Q/2)₊] with c₀ = ¾, Q ~ N(0, 2E(2+S)²), numerically 1.0147; b₁ = −1.015.
      - (d) one token, H ~ N(0,1), K = 4, training labels (1,1,2,3), held label law q = (0.1, 0.4, 0.4, 0.1): 0.0551.
    - b₁ = 0 only for the known example; at K = 4 it is 0.023.
16. **The particle estimator's bias.** The engine's particle estimator of E a, E b at virtual width V meets sign(·) of particle averages. E sign of a mean with population margin μ and standard deviation σ/√V has a V^{-1/2} term (coefficient −γφ(t)(1−t²)/3 from Edgeworth), uniform in μ only with care; √V·E sign → −0.2047 at t = 0 in a test. Integer-power Richardson extrapolation in V does not remove it.

## Targets

1. **The general hidden-group theorem.** For width-indexed groups at any depth of a μP MLP or transformer (MLP, SwiGLU, softmax attention, RMSNorm / LayerNorm with ε > 0, residual stream, masks), on whole-group exact ties:
   - prove W = w(F) by local averaging, with the backward field per unit as the local variable;
   - prove E a_true = E a_lead + O(m^{-1/2}) and E b_true = E b_lead + E[WᵀH₀W] + o(1);
   - state exactly which groups keep the rank(C)(K−1) dimension bound.
2. **Partial atoms.** Prove the same rule for per-coordinate atoms (ReLU strata, masks, partial label balance), under the condition that the quadratic atom term Σ_i (H₀F_i)ᵀR J_i is not identically zero on the atom coordinates. Give the rule when it is identically zero.
3. **Limit-only ties.** Prove or refute the μP symmetry conjecture (item 12). Say which primitives preserve it. Give the full correction: the corrected W, whether E a moves, the increment to E b, and the dimension of the Gaussian environment, through Tensor Programs second-order (fluctuation) quantities. Give Γ = lim m·Cov(Y), and say what is needed beyond the Tensor Programs master theorem to compute it. Derive the closed form for uniform-attention ties, for a general batch and for a sign step on any of W_Q, W_K, W_V, W_O, with and without a residual stream.
4. **Detection, complete and decidable.**
   - Prove finite-width atomic independence: at every finite m, almost surely, value-numbered row features satisfy no exact rational relation beyond those generated by linearity and the listed ridge identities. Prove the m → ∞ analogue through the NNGP kernel (|ρ| < 1 between distinct atom arguments).
   - Give the decision procedure (exact versus limit-only, with kink strata) and its complexity in (V^T, K, B): polynomial when signatures are independent, and the true complexity with rational relations.
5. **First-order corrections.** Give the general α_bd for readout and hidden groups (an atom-stratum term from the conditional density of the class margin at 0, plus a continuous term from G_k near 0), the analogous b₁, and explicit remainders under (SB). Give a decidable condition on the column law under which (SB) holds with an explicit constant, and the true rate when it fails.
6. **Damped Adam.** Give E a, E b as functions of ε* = lim ε_A/s_m on all the above events. Treat the intermediate scale ε_A/s_m ≍ m^{-1/2} as a function of the rescaled constant.
7. **The particle estimator near zero margin.** For G_i ∈ ℝ^D i.i.d. with mean g, u = sign(Ḡ_V), a_V = E[ℓᵀu] and b_V = E[uᵀMu]. Take a mean-field family in which the coordinate means have a density φ_g near 0 as D → ∞. Give the leading finite-V terms (order V^{-1/2} with coefficients set by φ_g(0) and the variances?), whether they cancel in κ_V = b_V/a_V, and the correct extrapolation rule in V, or a proof that none in powers of V^{-1/2} exists.
8. **The engine rule.** State, as a theorem with hypotheses an engine can check from the graph and the declared data law, the complete derive-or-refuse rule for a pure-sign or damped-Adam group: detect, classify, then derive the correction with its stated assumptions or refuse. Say which numbers the engine should report (A, B, the correction, a₁, α_bd, an error bound) and under which conditions.
