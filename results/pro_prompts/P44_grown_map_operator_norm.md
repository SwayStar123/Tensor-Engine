# Operator norm of a trained weight change, per update structure, against its aligned action

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Constants must be explicit or at least
independent of the dimensions.

## Setting

For A ∈ ℝ^{f_o × f_i} (fan-in f_i, fan-out f_o) and x ∈ ℝ^{f_i} write rms(x) = ‖x‖₂/√f_i and define the RMS operator
norm

  ‖A‖_{RMS→RMS} = sup_{x≠0} rms(Ax)/rms(x) = ‖A‖_op √(f_i/f_o).

All updates ΔW below are normalised to entry RMS 1, i.e. ‖ΔW‖_F² = f_i f_o. The engine assigns each update a
**structure** and reads its action on its tested input (an input of the kind the update was built from) with the gain
(RMS→RMS, as functions of f_i, f_o):

| structure | the update | engine gain γ |
|---|---|---|
| aligned | rank one u vᵀ built from past inputs (SGD at one position) | f_i |
| flat | Σ_{k≤r} s u_k v_kᵀ, orthonormal u_k, v_k, r = min(rank, f_i, f_o) (Muon's polar step) | f_i/√r |
| sign | sign(G), G = Σ_{p≤P} g_p x_pᵀ (Adam's first step, sign descent, Lion) | max(f_i/√P_eff, √f_i) |
| independent | entries iid, mean 0, variance 1, independent of the input | √f_i |

(For `flat`, ‖ΔW‖_op = √(f_i f_o / r).) The gain is an RMS action on the tested input, not an operator norm. A depth
rule needs the operator norm: a residual stream u_{l+1} = A_l u_l + d_l compounds stream changes through the blocks'
"grown maps" A_l = I + κ_l J_l, where J_l is the part of block l's input–output Jacobian created by the trained weight
changes, and the engine certifies ‖A_l − I‖_op ≤ K L^{−1} by bounding ‖J_l‖ with the gains above.

## Given results (you may use them)

- **Forced response (Lean, claim `forced_response_near_identity`).** If ‖A_l^{(L)} − I‖ ≤ K L^{p} for all L ≥ 1, l < L,
  with fixed K ≥ 0 and p ≤ −1, then every solution of u_{l+1} = A_l u_l + d_l satisfies ‖u_m‖ ≤ √2 e^K (forcing norm)
  for every m ≤ L, uniformly in L.
- **Sign update model and its coherence (claim `sign_update_coherence`; widened in P41).** Write G_ij = ⟨a_i, b_j⟩ with
  rows a_i = (g_{p,i})_p ∈ ℝ^P and b_j = (x_{p,j})_p ∈ ℝ^P. In the model, a_i iid N(0, Σ_a) over i and b_j iid
  N(0, Σ_b) over j, independent. For a tested input x = (x_{1,j})_j (one of the positions) the coherent fraction is
  μ = E[x sign(c x + R)] ≍ c/√(c² + v), with 1/P_eff = c²/(c² + v) for the regression of G_ij on x_j (P41 (1)–(4));
  then E‖sign(G)x‖² / ‖x‖² ≍ f_o (f_i + f_i²/P_eff)/f_i, i.e. the RMS action is ≍ max(f_i/√P_eff, √f_i).
- **Gaussian matrices.** For iid N(0, 1) entries, ‖A‖_op = √f_o + √f_i + O_P(1).

## Questions

1. **Aligned and flat.** Show ‖ΔW‖_{RMS→RMS} ≤ f_i for every update with entry RMS 1 (so the aligned gain is the
   largest possible and is an operator-norm bound for every structure), with equality iff ΔW has rank one; and
   ‖ΔW‖_{RMS→RMS} = f_i/√r exactly for `flat`. (Short; included so the theorem is complete per structure.)

2. **Independent.** Show ‖ΔW‖_{RMS→RMS} = (1 + √(f_i/f_o))√f_i (1 + o_P(1)), so the operator norm is within a constant
   of the gain √f_i iff f_i ≲ f_o, and exceeds it by √(f_i/f_o) otherwise. State the uniform version (all f_i, f_o
   large, exponential tail).

3. **Sign (the main part).** In the sign model, with f_i, f_o → ∞ at a fixed ratio:
   (a) P fixed: find the limit of ‖sign(G)‖_op / √(f_i f_o) in probability (we expect the top eigenvalue of the
   kernel operator (a, b) ↦ sign⟨a, b⟩ between N(0, Σ_a) and N(0, Σ_b), of order √(2/π)/√(effective rank of
   Σ_a^{1/2} Σ_b Σ_a^{1/2})), and identify the top singular direction.
   (b) Prove ‖sign(G)‖_{RMS→RMS} ≤ C max(f_i/√P*, √f_i (1 + √(f_i/f_o))) with P* the effective number of positions of
   the BEST-aligned input direction (define it: the inverse coherent fraction maximised over x), and the matching lower
   bound. Relate P* to the tested input's P_eff: is P* ≤ P_eff always, and when are they comparable? (If the operator
   norm can exceed every tested-input gain by a growing factor, give the family.)
   (c) P growing with the dimensions (P ≤ f_i): give the order of ‖sign(G)‖_op including the regime P ≍ f_i, where the
   matrix is close to a random sign matrix plus a low-rank coherent part. Explicit log factors are acceptable if
   unavoidable; say so.

4. **The grown map of a block.** Let a block's branch be b(x) = W_2 φ(W_1 x) with W_i = W_i⁰ + ΔW_i (W_i⁰ Gaussian
   init with entries N(0, 1/f_i), φ′ bounded by β), and let J = ΔW_2 D W_1⁰ + W_2⁰ D ΔW_1 + ΔW_2 D ΔW_1 with
   D = diag φ′(W_1 x) (the Jacobian change created by the weight changes, the change of D omitted; say whether that
   omission matters at first order). Bound ‖J‖_{RMS→RMS} by the per-matrix bounds of 1–3 and the init matrices'
   RMS operator norms, and state the resulting sufficient condition, in terms of the engine gains γ of ΔW_1, ΔW_2 and the
   step sizes, for ‖A_l − I‖_op ≤ K L^{−1}. Conclude: for which structures and fan ratios does the engine's check on the
   gains imply the operator-norm hypothesis of `forced_response_near_identity`?

## What it discharges

- **Engine assumption** (`tensor_engine/assumptions.py`): `GROWN_MAP_NEAR_IDENTITY` ("grown-map near identity": the
  grown map's full operator norm ‖A_l^{(L)} − I‖ is at most its engine-computed aligned action scale, not implied by one
  propagated direction or by low rank). Per structure, 1–3 replace "assumed" by a theorem (or by a stated fan-ratio
  condition where 2 or 3 shows the operator norm exceeds the gain). The engine side is separate: hyper_residual and
  depth_push skip the L^{−1} check today (a latent gap the triage found); with this theorem the check becomes a
  derived requirement for them too.
- **Shipped rule / claim tied:** `forced_response_near_identity` (read by `primitives/residual.py` `GROWN_RESPONSE`,
  which requires the per-block grown action ≤ L^{−1}), `aligned_update_action`, `flat_update_action`,
  `sign_update_coherence`, `independent_update_action` (the gains in `rules.update_gains`).
- **Reach:** grown-map near identity 65 models. Depends on P41 for the sign model's coherent fraction.
