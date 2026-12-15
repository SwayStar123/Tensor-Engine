import TensorEngine.Proofs.BorelFeedback.VarDim.WickWalk
import TensorEngine.Proofs.DyckConverse.Variance

open MeasureTheory ProbabilityTheory Finset
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ}
variable (U : Usage C M 0)

namespace Dyck

variable (n : PosProfile C)

def output (l : List ℕ) : WalkRow M n := walk U n l fun _ _ => 1

lemma output_poly (l : List ℕ) (i) : PosPoly l.length (output U n l i) := by
  simpa only [zero_add,output] using walk_poly U n (x := fun _ _ => 1) (fun _ => .one) l i

lemma output_append (s t : List ℕ) :
    output U n (s ++ t) = walk U n t (output U n s) := walk_append U n s t _

def moment (c : C) (X : WalkRow M n) (p : ℕ) (W : Draw M n) :=
  (n.1 c : ℝ)⁻¹ * ∑ i, windowRows n c X i W ^ p

omit [DecidableEq C] [Nonempty C] in
lemma moment_poly {d} {X : WalkRow M n} (h : ∀ i, PosPoly d (X i)) (c : C) (p : ℕ) :
    PosPoly (d*p) (moment n c X p) :=
  .scale (by positivity) (.sum _ fun _ _ => (h _).power p)

omit [DecidableEq C] [Nonempty C] in
lemma moment_integral {d} {X : WalkRow M n} (h : ∀ i, PosPoly d (X i)) (c : C) (p : ℕ) :
    (∫ W, moment n c X p W ∂matsLaw M (Width n)) =
      (n.1 c : ℝ)⁻¹ * ∑ i, ∫ W, windowRows n c X i W ^ p ∂matsLaw M (Width n) := by
  unfold moment windowRows
  rw [integral_const_mul]
  congr 1
  exact integral_finsetSum _ fun i _ => ((h _).power p).integrable

/-- The chain's power test is the class moment of its walk output. -/
lemma power_eq (s : List ℕ) (k p : ℕ) (hc : (s ++ [k]).IsChain fun a b => a ∈ U.reads b) :
    chainPower U (s ++ [k]) k p n = moment n (U.skeleton.outputClass k) (output U n (s ++ [k])) p :=
  chain_average U n s (List.isChain_iff_pairwise.1 (hc.imp fun a b h => (U.causal b a h).1)) hc p

variable {r k : ℕ}

lemma moment_lower (T : Refocusing U k r) (p : ℕ) :
    (T.monomial U n)^p ≤
      ∫ W, moment n (U.skeleton.outputClass k) (output U n T.chain) p W ∂matsLaw M (Width n) := by
  have hm : T.monomial U n ≤ ∫ W, chainPower U T.chain k 1 n W ∂matsLaw M (Width n) :=
    refocusing_wick U T n
  rw [show chainPower U T.chain k 1 n = _ from power_eq U n T.derive.chain k 1
    (refocusing_chain_order U T).2.2, moment_integral n (output_poly U n _)] at hm
  simp only [pow_one] at hm
  rw [moment_integral n (output_poly U n _)]
  exact PosPoly.avg_power (n.2 _) (fun i => output_poly U n _ _) (T.monomial_pos U n).le hm p

omit [DecidableEq C] [Nonempty C] in
/-- Pair the last entries across two walks, keeping identical input indices. No freshness is needed. -/
lemma ladder {d} {X : WalkRow M n} (hx : ∀ i, PosPoly d (X i)) (a : ℕ) (i) :
    (∫ W, moment n (U.skeleton.inputClass a) X 2 W ∂matsLaw M (Width n)) ≤
      Var[walkStep U n X a i; matsLaw M (Width n)] := by
  let c := U.skeleton.inputClass a
  let l := Fin.castLE (le_outerWidth n.1 c)
  let F (j : Fin (n.1 c)) (W : Draw M n) := W (walkIndex U n a i (l j)) * X (l j) W
  have hF (j) : PosPoly (d+1) (F j) := .step _ (hx _)
  have hi (j : Fin (n.1 c)) : (∫ W, X (l j) W ^ 2 ∂matsLaw M (Width n)) ≤ Var[F j; matsLaw M (Width n)] := by
    let b := walkIndex U n a i (l j)
    have h : PosPoly 1 (fun W : Draw M n => W b) := by simpa using PosPoly.step b .one
    have hh := h.cov_products_one (hx (l j)) h (hx (l j))
    rw [cov_coord, ite_eq_left rfl, one_mul, covariance_self (h.mul (hx _)).memLp_two.aemeasurable] at hh
    have hh' : (∫ W, X (l j) W * X (l j) W ∂matsLaw M (Width n)) ≤ Var[F j; matsLaw M (Width n)] := hh
    simpa only [pow_two] using hh'
  unfold walkStep
  rw [moment_integral n hx, variance_const_mul, Real.sq_sqrt (by positivity)]
  exact mul_le_mul_of_nonneg_left ((sum_le_sum (s := univ) fun j _ => hi j).trans (PosPoly.variance_diagonal hF))
    (by positivity)

omit [DecidableEq C] [Nonempty C] in
lemma energy {d} {X : WalkRow M n} (hx : ∀ i, PosPoly d (X i)) (c : C) {b : ℝ}
    (h : ∀ i, b ≤ Var[X i; matsLaw M (Width n)]) :
    b ≤ ∫ W, moment n c X 2 W ∂matsLaw M (Width n) := by
  rw [moment_integral n hx]
  have hi (i : Fin (n.1 c)) : b ≤ ∫ W, windowRows n c X i W ^ 2 ∂matsLaw M (Width n) :=
    (h _).trans (variance_le_expectation_sq (hx _).memLp_two.aestronglyMeasurable)
  have hs := sum_le_sum (s := univ) fun i _ => hi i
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hs
  rwa [le_inv_mul_iff₀ (Nat.cast_pos.2 (n.2 c))]

lemma unit_floor (s : List ℕ) (a : ℕ) (i) : 1 ≤ Var[output U n (s ++ [a]) i; matsLaw M (Width n)] := by
  induction s using List.reverseRecOn generalizing a i with
  | nil =>
    refine le_trans ?_ (ladder U n (output_poly U n []) a i)
    simp [moment, windowRows, output, walk, (Nat.cast_pos (α := ℝ)).2 (n.2 _ ) |>.ne']
  | append_singleton s b ih =>
    rw [output_append U n (s ++ [b])]
    exact (energy n (output_poly U n _) _ (ih b)).trans (ladder U n (output_poly U n _) a i)

end Dyck

end TensorEngine.BorelFeedback.VarDim
