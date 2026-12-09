## Focus (in priority order)

1. **T7, the characterisation.** Referee 1 rejected "exact characterisation" for Thm 7.1 (the Stein-graph box is only
   sufficient: g¹ = A^fwd 1, g² = A^bwd 1 makes the edge c→d unnecessary). Refine the edge set to support-reachable
   opposite-orientation uses (as G9's S̃ in the prompt's §1) and prove the sharp form: sufficiency on the refined box,
   and necessity in the form "for every usage graph and every edge of the refined set there are maps φ, ψ (in the
   stated class) that fail when that edge's ratio is unbounded". Write the active-window refactor of the
   design / leverage / M₄ machinery in full and prove explicitly that no step union-bounds over all N_n rows when N_n is
   super-polynomial in min n.
2. **Cor 7.2:** state and prove the moment-free zero-pivot exactness / rank stability on unbalanced boxes that it needs
   (Thm 2.1 is square; only a balanced analogue is given).
3. **Thm 7.3(2):** referee 2 found the parenthetical sufficient condition false and the non-degeneracy of transpose steps
   at σ*_m = 0 false. State the boundary hypothesis formally ((H1-comp) of the companion program in σ at σ* = 0, plus a
   no-reused-inexact-zero-pivot condition if needed), and prove the extension of Thm 7.1(1) to deterministic converging
   scalars σ(n) → σ* and the limit identification.
4. **T6:** write out Thm 6.1's Case 3 and Thm 6.3's port on class windows in full; Prop 6.5 with n_j(b) := ⌊j r_b⌋ and
   the scale factor in det G*_k(r); Thm 6.4 with the global polynomial bound in u_Z added as a hypothesis (or derived)
   and the exact cutoff lemma for perturbations δ_j‖u_P‖; CE 6B with k ≳ 5000 and the strengthening to every test
   degree > 2 (φ₄ = |u|^α sign: blow-up iff q > 2/(1 − α)), noting it refutes only the box/continuity form.
5. **T8:** CE 8.4 with D = {Z ≥ Z(ω)} (or {Z_m = Z_m(ω)}) in place of the minimal set; label heuristics. Then give a
   Lean-ready statement of Thm 8.1 and Cor 8.2 (fixed universe, measure-theoretic objects named as in Mathlib:
   `MeasureTheory.condExp`, `Summable`, `ae`, `∀ᵐ`), since T8 is the first formalisation target.
6. Most valuable next result toward the Master Theorems for transformer-shaped programs on unbalanced widths.
