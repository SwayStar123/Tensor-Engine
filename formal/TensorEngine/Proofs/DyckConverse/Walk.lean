import TensorEngine.Proofs.BorelFeedback.VarDim.WickWalk
import TensorEngine.Proofs.DyckConverse.Variance

open MeasureTheory ProbabilityTheory Finset
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ}
variable (U : Usage C M)

/-- The empirical power test at the last instruction of the actual chain program. -/
def chainPower (l : List ℕ) (k p : ℕ) (n : PosProfile C) (W : Draw M n) : ℝ :=
  (chainProgram U l).average .input n (U.skeleton.outputClass k)
    (fun x : Row (k+1) × Row 0 => x.1 (Fin.last k) ^ p) W

namespace Dyck

variable (n : PosProfile C)

abbrev law (M : ℕ) (n : PosProfile C) := matsLaw M (Width n)

def output (l : List ℕ) : WalkRow M n := walk U n l fun _ _ => 1

lemma output_poly (l : List ℕ) (i) : PosPoly l.length (output U n l i) := by
  simpa only [zero_add,output] using walk_poly U n (x := fun _ _ => 1) (fun _ => .one) l i

lemma output_append (s t : List ℕ) :
    output U n (s ++ t) = walk U n t (output U n s) := walk_append U n s t _

def crop (c : C) (X : WalkRow M n) (i : Fin (n.1 c)) := X (Fin.castLE (le_outerWidth n.1 c) i)

def moment (c : C) (X : WalkRow M n) (p : ℕ) (W : Draw M n) :=
  (n.1 c : ℝ)⁻¹ * ∑ i, crop n c X i W ^ p

omit [DecidableEq C] [Nonempty C] in
lemma moment_poly {d} {X : WalkRow M n} (h : ∀ i, PosPoly d (X i)) (c : C) (p : ℕ) :
    PosPoly (d*p) (moment n c X p) :=
  .scale (by positivity) (.sum _ fun _ _ => (h _).power p)

omit [DecidableEq C] [Nonempty C] in
lemma moment_integral {d} {X : WalkRow M n} (h : ∀ i, PosPoly d (X i)) (c : C) (p : ℕ) :
    (∫ W, moment n c X p W ∂law M n) = (n.1 c : ℝ)⁻¹ * ∑ i, ∫ W, crop n c X i W ^ p ∂law M n := by
  unfold moment crop
  rw [integral_const_mul]
  congr 1
  exact integral_finsetSum _ fun i _ => ((h _).power p).integrable

lemma execution (s : List ℕ) (k p : ℕ)
    (hc : (s ++ [k]).IsChain fun a b => a ∈ U.reads b) :
    chainPower U (s ++ [k]) k p n = moment n (U.skeleton.outputClass k) (output U n (s ++ [k])) p := by
  have ho : (s ++ [k]).Pairwise (· < ·) :=
    List.isChain_iff_pairwise.1 (hc.imp fun a b h => (U.causal b a h).1)
  funext W
  let P := chainProgram U (s ++ [k])
  change winAvg (n.1 (P.outputClass k))
    (fun i => (P.mask (P.outputClass k) (P.run .input n (k+1) W i) (Fin.last k)) ^ p) = _
  have he : P.outputClass (Fin.last k) = P.outputClass k := rfl
  rw [winAvg_eq (le_outerWidth n.1 _)]
  simp only [Program.mask,he,ite_true]
  exact congrArg (_ * ·) (sum_congr rfl fun i _ => congrArg (· ^ p)
    (chain_execution U n ho hc s k [] rfl W _ i.isLt))

variable {r k : ℕ}

lemma mean_eq (T : Refocusing U k r) :
    chainMean U T.chain k n = moment n (U.skeleton.outputClass k) (output U n T.chain) 1 := by
  obtain ⟨ho,_,hc⟩ := refocusing_chain_order U T
  rw [Refocusing.chain, chain_average U n T.derive.chain ho hc]
  funext W
  simp only [moment, crop, output, pow_one]

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma monomial_pos (T : Refocusing U k r) : 0 < T.monomial U n := by
  apply List.prod_pos
  intro x hx
  obtain ⟨j,_,rfl⟩ := List.mem_map.1 hx
  exact Real.sqrt_pos.2 (div_pos (Nat.cast_pos.2 (n.2 _)) (Nat.cast_pos.2 (n.2 _)))

lemma moment_lower (T : Refocusing U k r) (p : ℕ) :
    (T.monomial U n)^p ≤ ∫ W, moment n (U.skeleton.outputClass k) (output U n T.chain) p W ∂law M n := by
  have hm := refocusing_wick U T n
  rw [mean_eq U n T, moment_integral n (output_poly U n _)] at hm
  simp only [pow_one] at hm
  rw [moment_integral n (output_poly U n _)]
  exact PosPoly.avg_power (n.2 _) (fun i => output_poly U n _ _) (monomial_pos U n T).le hm p

omit [DecidableEq C] [Nonempty C] in
/-- Pair the last entries across two walks, keeping identical input indices. No freshness is needed. -/
lemma ladder {d} {X : WalkRow M n} (hx : ∀ i, PosPoly d (X i)) (a : ℕ) (i) :
    (∫ W, moment n (U.skeleton.inputClass a) X 2 W ∂law M n) ≤
      Var[walkStep U n X a i; law M n] := by
  let c := U.skeleton.inputClass a
  let l := Fin.castLE (le_outerWidth n.1 c)
  let F (j : Fin (n.1 c)) (W : Draw M n) := W (walkIndex U n a i (l j)) * X (l j) W
  have hF (j) : PosPoly (d+1) (F j) := .step _ (hx _)
  have hi (j : Fin (n.1 c)) : (∫ W, X (l j) W ^ 2 ∂law M n) ≤ Var[F j; law M n] := by
    let b := walkIndex U n a i (l j)
    have h : PosPoly 1 (fun W : Draw M n => W b) := by simpa using PosPoly.step b .one
    have hh := h.cross_one (hx (l j)) h (hx (l j))
    rw [cov_coord, ite_eq_left rfl, one_mul, covariance_self (h.mul (hx _)).lp.aemeasurable] at hh
    simpa only [pow_two] using! hh
  unfold walkStep
  rw [moment_integral n hx, variance_const_mul, Real.sq_sqrt (by positivity)]
  exact mul_le_mul_of_nonneg_left ((sum_le_sum (s := univ) fun j _ => hi j).trans (PosPoly.diagonal hF))
    (by positivity)

omit [DecidableEq C] [Nonempty C] in
lemma energy {d} {X : WalkRow M n} (hx : ∀ i, PosPoly d (X i)) (c : C) {b : ℝ}
    (h : ∀ i, b ≤ Var[X i; law M n]) :
    b ≤ ∫ W, moment n c X 2 W ∂law M n := by
  rw [moment_integral n hx]
  have hi (i : Fin (n.1 c)) : b ≤ ∫ W, crop n c X i W ^ 2 ∂law M n :=
    (h _).trans (variance_le_expectation_sq (hx _).lp.aestronglyMeasurable)
  have hs := sum_le_sum (s := univ) fun i _ => hi i
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hs
  rwa [le_inv_mul_iff₀ (Nat.cast_pos.2 (n.2 c))]

lemma unit_floor (s : List ℕ) (a : ℕ) (i) : 1 ≤ Var[output U n (s ++ [a]) i; law M n] := by
  induction s using List.reverseRecOn generalizing a i with
  | nil =>
    refine le_trans ?_ (ladder U n (output_poly U n []) a i)
    simp [moment, crop, output, walk, (Nat.cast_pos (α := ℝ)).2 (n.2 _ ) |>.ne']
  | append_singleton s b ih =>
    rw [output_append U n (s ++ [b])]
    exact (energy n (output_poly U n _) _ (ih b)).trans (ladder U n (output_poly U n _) a i)

end Dyck

end TensorEngine.BorelFeedback.VarDim
