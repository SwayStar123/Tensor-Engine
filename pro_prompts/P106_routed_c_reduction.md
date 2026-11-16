I need a reduction and closed form for a constant c that governs the cross-member correlation of a routed mixture-of-experts update under one sign-descent step at initialisation. A scaling engine uses it to state when the routed product's aligned gain is attained. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.


**Setting.** Positions p = 1..P carry i.i.d. uniform tokens t_p ∈ {1..V} and i.i.d. uniform labels c_p. For
members e = 1..N (N = k/κ), take independent arrays:
- z_{ev}, q_{ehv}, u_{ehv} ~ N(0, 1), h = 1..F;
- b_{av} ~ N(0, 1);
- M_{aeh} ~ N(0, 1/F).

Let I_pe be the top-k indicator of z_{e,t_p} over e. Let a_peh = silu(q_{eh t_p}) u_{eh t_p} and
s_pe = φ(z_{e t_p}), with φ = √softplus. The logits are ℓ_p = b_{:,t_p} + Σ_e I_pe s_pe M_e a_pe, and
δ_p = softmax(ℓ_p) − e_{c_p}. Put m_pe = M_eᵀδ_p and τ_pe = ⟨a_pe, m_pe⟩, and group by token:
- C^r_{ev} = Σ_{p: t_p = v} I φ'(z) τ;
- C^G_{ehv} = Σ_{p: t_p = v} I s m silu'(q) u;
- C^U_{ehv} = Σ_{p: t_p = v} I s m silu(q).

For C ∈ R^V put T_p(C) = √(2/π) C_{t_p}/‖C‖. Then d_pe = −φ'(z)T_p(C^r_e) and
β_peh = −silu'(q)u T_p(C^G_eh) − silu(q)T_p(C^U_eh). Define
c = F·E Σ_p Σ_{e≠f∈S_p} d_pe d_pf ⟨M_eβ_pe, M_fβ_pf⟩ / ((k − 1)·E Σ_p Σ_{e∈S_p} d_pe²‖β_pe‖²).

**Prove or refute, with explicit constants:**
1. c = 0 if ℓ_p omits the members' term.
2. c ≥ 0.
3. c = c₁F + O(1) as F → ∞, with c₁ a finite-dimensional (≤ V + O(P)) Gaussian integral computable by
   quadrature. Give it.
4. c = 0 (or its leading order) at V = 2.

Monte Carlo values for the check: c ≈ 0.010 / 0.031 / 0.075 / 0.17 / 0.33 / 0.74 / 1.40 at F = 1 / 2 / 4 / 8 / 16 /
32 / 64 (V = 4, P = 4, k = 2, κ = ½). c = 0.003 at V = 2.

