I need the leading-order cross-member correlation of the routed "weights' change times values' change" product in a top-k mixture-of-experts layer after one optimizer step, with explicit constants. A scaling engine reads the sum of these k terms as aligned (an upper bound); measured, it adds as sqrt(k) until a crossover it currently places with a fitted constant. I want that constant derived. The answer will be formalised in Lean 4 + Mathlib and checked against measurements.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If the target is false (no Θ(1/D) law, or a different scaling), say so, give the correct leading order with its constant, and the strongest true statement.

## Setting

Sizes: vocabulary V, stream width D, N experts, k selected per position (k < N), expert hidden width F, P positions per batch. Every position p carries a token t_p uniform on [V], independent across positions, and a target class c_p uniform on [V], independent of everything.

Parameters, all independent at init:
- embedding E ∈ ℝ^{D×V}, entries iid N(0, 1); h_p = E e_{t_p} (the token's column);
- RMSNorm with gain γ ∈ ℝ^D (init 𝟙): x_p = γ ⊙ h_p / rms(h_p), rms(u) = (|u|²/D)^{1/2};
- router W_r ∈ ℝ^{N×D}, entries iid N(0, 1/D); logits r_p = W_r x_p; scores s_{e,p} = sigmoid(r_{e,p});
- per expert e: W_g,e, W_u,e ∈ ℝ^{F×D} entries iid N(0, 1/D), W_d,e ∈ ℝ^{D×F} entries iid N(0, 1/F); member output v_e(x) = W_d,e (silu(W_g,e x) ⊙ (W_u,e x)) ∈ ℝ^D;
- selection S_p = the k largest s_{e,p} (ties have probability 0); unnormalised weights w_{e,p} = s_{e,p} for e ∈ S_p;
- routed output y_p = Σ_{e∈S_p} w_{e,p} v_e(x_p); stream z_p = h_p + y_p; final RMSNorm with gain γ_f (init 𝟙): o_p = γ_f ⊙ z_p / rms(z_p); logits ℓ_p = U o_p with U ∈ ℝ^{V×D}, entries iid N(0, 1/D);
- loss L = (1/P) Σ_p CE(ℓ_p, c_p).

Step: one Adam step from zero state with ε → 0, i.e. each parameter entry moves by −η_θ sign(∂L/∂θ) (sign(0) = 0), on one batch B of P positions. Learning rates η_θ are given per tensor (state the answer for general η_θ; the measured point uses η = 0.1 for every tensor except W_d, whose η is 0.1·(k/2)^{-1/2}).

Measurement: an independent fresh batch B' of P positions. At each p ∈ B', with the selection S_p held at its pre-step value, let Δw_{e,p} = s'_{e,p} − s_{e,p} (scores after minus before the step) and Δv_{e,p} = v'_e(x'_p) − v_e(x_p) (each member's output after minus before, at the post-step normalised input x'_p and pre-step x_p respectively). The routed product's terms are X_{e,p} = Δw_{e,p} Δv_{e,p} ∈ ℝ^D, e ∈ S_p.

## Quantity

The pairwise correlation over distinct selected members
  ρ = E[⟨X_e, X_f⟩] / E[|X_e|²]  (e ≠ f, both in S_p; expectation over init, both batches and the selection),
and the effective count K_eff = E|Σ_{e∈S_p} X_e|² / E Σ_{e∈S_p} |X_e|² = 1 + (k − 1)ρ.

## Target

1. The leading order of ρ as D → ∞ with k, N, F, P, V fixed (and, separately, with k, N → ∞ at fixed k/N and F = F_0/k, the "granularity" axis), with every constant explicit (Gaussian/sigmoid/silu moments may be left as named integrals, each defined). In particular: is ρ = c/D + o(1/D), and what is c in terms of k, N, F, P, V and the η_θ ratios?
2. Identify the mechanism: which shared quantity correlates X_e and X_f (the common output gradient through the final RMSNorm, whose gradient is orthogonal to z_p; the shared router input x_p and the shared batch through sign(·) of summed gradients; the members' common Δv component along the output gradient; or another). Separate the contribution of Δw's common part from Δv's.
3. Whether K_eff crosses from 1 (sqrt(k) addition of the X_e) to Θ(k) (aligned addition) at k ≍ D/c, and the crossover's form.

## Measurements (numerical, for calibration; not inputs to the derivation)

At V = 64, N = 2k, P = 32, F = 32·2/k, η as above, the expectation estimated over 8 seeds:
- D = 2, k = 4, 8, 16, 32, 64: ρ = 0.10, 0.12, 0.08, 0.05, 0.04 (standard errors 0.05, 0.04, 0.03, 0.015, 0.007); the pairwise correlation of the scalars Δw_e alone 0.06, 0.12, 0.17, 0.06, 0.05; of Δv_e alone 0.60, 0.51, 0.38, 0.22, 0.16; of the outputs v_e at init ≈ 0.
- D = 8, same k: ρ = 0.00, 0.03, 0.00, 0.012, 0.012 (s.e. 0.015, 0.014, 0.004, 0.003, 0.003); Δw_e 0.02, 0.02, 0.03, 0.02, 0.03; Δv_e 0.38, 0.26, 0.15, 0.06, 0.03.
- An earlier fit at D = 2 (24 seeds, η = 0.1 everywhere, k = 2..64) read K_eff rising from 1.0 to 3.0, summarised as 1 + c k/D with c ≈ 1/16; ρ·D ≈ 0.1 at k = 32-64 for both D. The fit is what is to be replaced.
