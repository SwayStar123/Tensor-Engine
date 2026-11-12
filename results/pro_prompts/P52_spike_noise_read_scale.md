I need the init read scale of a linear-attention / gated-recurrence state whose keys and values project the same inputs, for inputs between the fixed-rank and the iid spherical case. A scaling engine reads the scan's init read scale from Q = wᵀ(C∘C)w; an earlier answer settled both endpoints exactly, and real inputs (a low-rank signal plus diffuse noise) sit between them. It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If the target is false, give the counterexample and the strongest true replacement.

## Setting
Inputs x_1..x_T ∈ ℝ^d, Gram C_sr = x_sᵀx_r/d. Deterministic weights w_s ≥ 0, H_1 = Σ w_s, H_2 = Σ w_s², H_4 = Σ w_s⁴, w_* = max_s w_s. B = Σ_s w_s x_s x_sᵀ/d, Q = tr(B²) = wᵀ(C∘C)w. W_q, W_k, W_v independent with iid N(0, σ_p²/d) entries, W_q, W_k with n rows, W_v with m rows; the read at position t is o_t = β Σ_s w_s (q_tᵀk_s) v_s, q = W_q x, k = W_k x, v = W_v x.

## Take as given (proved; quote, do not re-derive)
- Exact read law (deterministic inputs and weights, ‖x_t‖² = d at the read position): for a unit probe u ∈ ℝ^m, uᵀo_t has the law β σ_qσ_kσ_v √(nQ) · R_n Z (Σ_i p_i Y_i²)^{1/2}, with R_n² ~ χ²_n/n, Z, Y_i iid N(0, 1) independent of R_n, p_i = λ_i(B)²/Q. Hence E(uᵀo_t)² = nσ_q²β²σ_k²σ_v² Q.
- Deterministic bounds when ‖x_s‖² = d for every s: max(H_2, H_1²/d) ≤ Q ≤ H_1², and Q = H_1²/r_eff(B) with r_eff(B) = tr(B)²/tr(B²) ≤ rank B. Rank alone does not fix Q: inputs spanning r dimensions but concentrated near one direction give Q arbitrarily close to H_1².
- iid inputs uniform on the radius-√d sphere: E C_sr² = 1/d (s ≠ r); the squared overlaps of two distinct pairs, even pairs sharing one index, are uncorrelated; E Q = (1 − 1/d)H_2 + H_1²/d; Var Q = 4(H_2² − H_4)(d − 1)/(d²(d + 2)); E|Q/E Q − 1| ≤ 2/d; P(‖B‖_op > 4H_1/d + 32w_*) ≤ e^{−(4 − log 9)d}. For inputs iid uniform on the radius-√d sphere of a fixed r-dimensional subspace, E Q is the same formula with r in place of d.

## Target
Inputs x_s = √d·y_s/‖y_s‖ with y_s = A z_s + τ ξ_s (so C_ss = 1): A ∈ ℝ^{d×r} with orthonormal columns, r fixed, z_s iid from a fixed law on ℝ^r with E z zᵀ = Σ_z (tr Σ_z = 1) and P(z = 0) = 0, ξ_s iid uniform on the unit sphere of ℝ^d independent of the z's, noise level τ ≥ 0 (possibly depending on d).
1. E Q and Var Q (exactly, or to leading order with explicit error) in terms of d, r, τ, the law of z, H_1, H_2, H_4, including the effect of the normalisation. The normalisation makes the cross term depend on the law of z beyond Σ_z: at τ = 0, E Q = (1 − c)H_2 + cH_1² with c = ‖E ẑẑᵀ‖_F², ẑ = z/‖z‖ (r = 2, Σ_z = I/2: z uniform on the circle gives c = ½; z = ±a e_1 w.p. 0.9, ±b e_2 w.p. 0.1, a² = 1/1.8, b² = 5, gives c = 0.82). Express the cross term through a law functional, e.g. to leading order m_τ = E[(z_sᵀz_r)²/((‖z_s‖² + τ²)(‖z_r‖² + τ²))] (s ≠ r), and state when it reduces to a function of Σ_z.
2. Concentration: Q / E Q → 1 along joint sequences d, T → ∞ with an explicit rate, stating any condition needed on w (e.g. w_*/√H_2 → 0) and on the law of z; or a counterexample.
3. The crossover: E Q ≍ max(H_2, H_1²·f) with f = f(τ, law of z, d) explicit, interpolating the fixed-rank (Q ≍ H_1²) and the spherical (Q ≍ max(H_2, H_1²/d)) endpoints.

Beyond: tokens from a vocabulary, x_s = e_{v_s} with rows e_v iid uniform on the radius-√d sphere and ids v_s iid with collision probability π = Σ_v P(v)²: E Q and its concentration in terms of π, d, H_1, H_2.
