import TensorEngine.Proofs.DyckConverse.Walk

open MeasureTheory ProbabilityTheory
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Dyck

open Programs VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M k r : ℕ}
variable (U : Usage C M 0) (n : PosProfile C) (T : Refocusing U k r)

private lemma terminal {a b : ℝ} (l : List ℕ) (c : C) (p : ℕ) (ha : 0 ≤ a)
    (hv : ∀ i, a ≤ Var[output U n l i; matsLaw M (Width n)]) (hb : 0 ≤ b)
    (hl : b ≤ ∫ W, moment n c (output U n l) 2 W ∂matsLaw M (Width n)) :
    a * b^p / n.1 c ≤ Var[moment n c (output U n l) (p+1); matsLaw M (Width n)] := by
  rw [moment_integral n (output_poly U n _)] at hl
  exact PosPoly.readout_floor (X := windowRows n c (output U n l)) (n.2 _)
    (fun _ => output_poly U n _ _) ha (fun _ => hv _) hb hl p

/-- At the closing class one copy supplies the ladder and the remaining p copies supply the gain. -/
lemma closing (p : ℕ) :
    ((T.monomial U n)^2)^p / n.1 (U.skeleton.outputClass k) ≤
      Var[moment n (U.skeleton.outputClass k) (output U n T.chain) (p+1); matsLaw M (Width n)] := by
  simpa only [one_mul] using terminal U n T.chain _ p zero_le_one
    (unit_floor U n T.derive.chain k) (sq_nonneg _) (moment_lower U n T 2)

/-- Every downstream row inherits the full second moment, even on paths with reuse. -/
lemma propagate (t : List ℕ) (a : ℕ)
    (hc : (k :: (t ++ [a])).IsChain fun i j => i ∈ U.reads j) (i) :
    (T.monomial U n)^2 ≤ Var[output U n ((T.chain ++ t) ++ [a]) i; matsLaw M (Width n)] := by
  induction t using List.reverseRecOn generalizing a i with
  | nil =>
    rw [output_append U n (T.chain ++ [])]
    refine le_trans ?_ (ladder U n (output_poly U n _) a i)
    have h : k ∈ U.reads a := by simpa [List.isChain_pair] using hc
    rw [List.append_nil, ← (U.causal _ _ h).2]
    exact moment_lower U n T 2
  | append_singleton t b ih =>
    rw [output_append U n (T.chain ++ (t ++ [b]))]
    refine le_trans ?_ (ladder U n (output_poly U n _) a i)
    have h : ((k :: t) ++ b :: a :: []).IsChain fun i j => i ∈ U.reads j := by simpa using hc
    have h' := (List.isChain_append_cons_cons.1 h)
    rw [← List.append_assoc]
    exact energy n (output_poly U n _) _ (ih b (by simpa using h'.1))

lemma downstream (t : List ℕ) (a p : ℕ) (hp : 0 < p)
    (hc : (k :: (t ++ [a])).IsChain fun i j => i ∈ U.reads j) :
    ((T.monomial U n)^2)^p / n.1 (U.skeleton.outputClass a) ≤
      Var[moment n (U.skeleton.outputClass a) (output U n ((T.chain ++ t) ++ [a])) p; matsLaw M (Width n)] := by
  cases p with
  | zero => omega
  | succ p =>
    rw [pow_succ']
    have hv := propagate U n T t a hc
    exact terminal U n _ _ p (sq_nonneg _) hv (sq_nonneg _) (energy n (output_poly U n _) _ hv)

end TensorEngine.BorelFeedback.VarDim.Dyck
