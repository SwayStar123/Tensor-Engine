/- The flat run on the joint iid seed equals the decoder of the actual
   interleaved GenX program. Thus the product test applies before tiling. -/
import TensorEngine.Proofs.AdamTile.Law
import TensorEngine.Proofs.AdamTile.Run
import TensorEngine.Proofs.AdamNet.ProductLimit

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamTile.Rect

open AdamNet
open TensorEngine.Programs.Outer (row ordM)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Mat] [Fintype Vec]
  {p q : Mat → ℕ} (R : Rect p q Tag Vec) {n : ℕ}

/-- The source run, initialized from the dense iid family of seed_law. -/
def trained (T t : ℕ) (e : RE Tag Vec) (Ws : Idx (R.compile.nMat T) n → ℝ) : Fin n → ℝ :=
  let z := R.seed T Ws
  let S := R.run (denseW z) (seedV z) t
  R.reW S.W S.w e

variable {R} (hw : R.WF) {T t : ℕ}
include hw

lemma trained_eq (T t : ℕ) (e : RE Tag Vec) (Ws : Idx (R.compile.nMat T) n → ℝ) :
    R.trained T t e Ws = R.compile.trained T t (rename R.main e) Ws := by
  unfold trained
  dsimp only
  rw [rows_eq hw, split_seed]
  rfl

/-- All source rows (including products) at every coordinate and every
    step through the horizon; no regularity or distribution restriction. -/
theorem exec_eq (ht : t ≤ T) (Ws : Idx (R.compile.nMat T) n → ℝ) (e : RE Tag Vec) (i : Fin n) :
    R.trained T t e Ws i = R.compile.decode T t (rename R.main e)
      (row ordM R.compile.productKern (R.compile.productG T Ws) (2 * R.compile.K T) le_rfl i) := by
  rw [trained_eq hw, Net.decode_exec T Ws (compile_wf hw) ht]
  rfl

/-- The expected energy of a trained product VJP entry and its empirical
    energy have the same finite limit. Positivity still needs joint support. -/
theorem mul_backward_limit (hp : R.Poly) (ht : t ≤ T) {dy gate : RE Tag Vec}
    (hd : dy.Poly) (hb : gate.Poly) :
    let Z := fun e => R.compile.productRow T t (rename R.main e)
    let V := fun ξ => Ops.mulElem (Z dy ξ) (Z gate ξ)
    let c := ∫ ξ, V ξ ^ 2 ∂stdPi (2 * R.compile.K T)
    Integrable (fun ξ => V ξ ^ 2) (stdPi (2 * R.compile.K T)) ∧
    RowStats (M := R.compile.nMat T)
      (fun _ Ws i => Ops.mulElem (R.trained T t dy Ws i) (R.trained T t gate Ws i) ^ 2) c ∧
    (0 < c ↔ ∃ ξ, Z dy ξ ≠ 0 ∧ Z gate ξ ≠ 0) := by
  simp only [trained_eq hw]
  exact Net.mul_backward_limit (compile_poly hp) (compile_wf hw) ht
    (rename_poly _ _ hd) (rename_poly _ _ hb)

/-- Reassemble the full dense VJP. Its mean square averages channel
    energies, not amplitudes; one jointly supported channel suffices.
    This is not a lower bound for each channel. -/
theorem flat_limit (hp : R.Poly) (ht : t ≤ T) {d : ℕ} (hpos : 0 < d)
    (dy gate : Fin d → RE Tag Vec) (hd : ∀ a, (dy a).Poly) (hb : ∀ a, (gate a).Poly) :
    let Z := fun e => R.compile.productRow T t (rename R.main e)
    let c := (∑ a, ∫ ξ, Ops.mulElem (Z (dy a) ξ) (Z (gate a) ξ) ^ 2 ∂stdPi (2 * R.compile.K T)) / d
    InProb.ToConst (M := R.compile.nMat T) (fun n Ws =>
      Ops.meanSquare (n * d) (Blocks.flatIn n d fun i a =>
        Ops.mulElem (R.trained T t (dy a) Ws i) (R.trained T t (gate a) Ws i))) c ∧
    (0 < c ↔ ∃ a ξ, Z (dy a) ξ ≠ 0 ∧ Z (gate a) ξ ≠ 0) := by
  intro Z c
  let C := fun a => ∫ ξ, Ops.mulElem (Z (dy a) ξ) (Z (gate a) ξ) ^ 2 ∂stdPi (2 * R.compile.K T)
  have hc (a) : 0 ≤ C a := integral_nonneg fun _ => sq_nonneg _
  have h (a) := mul_backward_limit hw hp ht (hd a) (hb a)
  constructor
  · let X := fun a (n : ℕ) (Ws : Idx (R.compile.nMat T) n → ℝ) =>
      (∑ i, Ops.mulElem (R.trained T t (dy a) Ws i) (R.trained T t (gate a) Ws i) ^ 2) / n
    have hs := InProb.toZero_sum Finset.univ (Y := fun a n Ws => X a n Ws - C a)
      (P := matsLaw (R.compile.nMat T)) (fun a _ => (h a).2.1.empirical)
    unfold InProb.ToConst
    convert InProb.toZero_const_mul hs (d : ℝ)⁻¹ using 1
    funext n Ws
    dsimp only
    rw [Ops.meanSquare_eq, Blocks.sum_flat, Finset.sum_comm, Nat.cast_mul, Finset.sum_sub_distrib]
    simp only [Blocks.flatIn_flat (le_refl d), Fin.castLE_refl, X, ← Finset.sum_div, c, C]
    ring
  · have hC (a) : 0 < C a ↔ ∃ ξ, Z (dy a) ξ ≠ 0 ∧ Z (gate a) ξ ≠ 0 := (h a).2.2
    change 0 < (∑ a, C a) / d ↔ _
    rw [lt_div_iff₀ (Nat.cast_pos.mpr hpos : (0 : ℝ) < d), zero_mul,
      Finset.sum_pos_iff_of_nonneg (fun a _ => hc a)]
    simp only [Finset.mem_univ, true_and, hC]

end TensorEngine.Programs.AdamTile.Rect
