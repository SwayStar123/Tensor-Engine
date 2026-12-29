/- One free coordinate for each empirical regression coefficient, one per
   innovation scale. Bounds do not depend on the sampled prefix. -/
import TensorEngine.Proofs.DyckTracking.EmpBackward
import TensorEngine.Proofs.DyckTracking.Affine
import TensorEngine.Proofs.DyckTracking.PathBorel

open MeasureTheory Finset
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX AllRoots

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p : ℕ}
  {U : Usage C M 0} {n : PosProfile C}

lemma Nice.add {F G : Row k → Jet p} (hf : Nice F) (hg : Nice G) :
    Nice fun u => F u + G u := by
  obtain ⟨A, q, ha⟩ := hf
  obtain ⟨B, r, hb⟩ := hg
  refine ⟨A+B, max q r, add_nonneg ha.nonneg hb.nonneg, ha.meas.add hb.meas,
    fun u => (ha.reg u).add (hb.reg u), fun u b z hz => ?_⟩
  rw [add_mul]
  exact (abs_add_le _ _).trans (add_le_add
    ((enlarge ha le_rfl (le_max_left q r)).growth u b z hz)
    ((enlarge hb le_rfl (le_max_right q r)).growth u b z hz))

lemma Nice.sum {ι : Type} (S : Finset ι) {f : ι → Row k → Jet p} (hf : ∀ i ∈ S, Nice (f i)) :
    Nice fun u => ∑ i ∈ S, f i u := by
  induction S using Finset.induction_on with
  | empty =>
    simp only [sum_empty]
    exact ⟨0, 0, le_rfl, fun _ => measurable_const, fun _ => JReg.zero, fun _ _ _ _ => by simp⟩
  | @insert i S hi ih =>
    simp only [sum_insert hi]
    exact (hf i (mem_insert_self _ _)).add (ih fun j hj => hf j (mem_insert_of_mem hj))

lemma Nice.affine {f : Row k → ℝ} (hm : Measurable f) (hf : PolyBounded f) (j : Fin p) (B : ℝ) :
    Nice fun u a z => f u * affJ j (-B) (2*B) a z := by
  obtain ⟨A, hA, q, ha⟩ := hf.exists_nonneg
  refine ⟨A * (|-B| + |2*B|), q, by positivity, fun a =>
    (hm.comp measurable_fst).mul ((measurable_affJ _ _ _ a).comp measurable_snd),
    fun u => (JReg.affJ _ _ _).smul (f u), fun u a z hz => ?_⟩
  rw [abs_mul, mul_right_comm A]
  exact mul_le_mul (ha u) (abs_affJ_le _ _ _ a hz) (abs_nonneg _) (by positivity)

lemma Nice.fixed {f : Row k → ℝ} (hm : Measurable f) (hf : PolyBounded f) :
    Nice (p := p) (fun u => constJ (f u)) := by
  obtain ⟨A, hA, q, ha⟩ := hf.exists_nonneg
  refine ⟨A, q, hA, fun b => ?_, fun _ => JReg.constJ _, fun u b z _ => ?_⟩
  · by_cases hb : b = base p
    · simpa only [constJ, hb, ite_true, Function.comp_def] using
        (hm.comp (measurable_fst (α := Row k) (β := Param p)))
    · simp [constJ, hb]
  · unfold constJ
    split
    · exact ha _
    · rw [abs_zero]
      positivity

/-- None is the scale. The two other groups are the earlier outputs and
the opposite use inputs, respectively. -/
abbrev Slot (K : ℕ) := Option (Bool × Fin K)
abbrev dim (K : ℕ) := Fintype.card (Fin K × Slot K)

def addr (j : Fin K) (l : Slot K) := Fintype.equivFin (Fin K × Slot K) (j,l)

def pick (K : ℕ) (b : Bool) (r : ℕ) : Slot K := if h : r < K then some (b,⟨r,h⟩) else none

def affineMean (U : Usage C M 0) (n : PosProfile C) (B : ℝ) (hj : k < K) (u : Row k) : Jet (dim K) :=
  (∑ j ∈ prev U n k, fun b z => eg u j * affJ (addr ⟨k,hj⟩ (pick K false j)) (-B) (2*B) b z) +
   ∑ r ∈ basisAt U n k, fun b z => xg U k r u * affJ (addr ⟨k,hj⟩ (pick K true r)) (-B) (2*B) b z

lemma affine_nice (h : FreeReusable U K) (hk : k < K) (n : PosProfile C) (B : ℝ) :
    Nice (affineMean U n B hk) := by
  have hf := prefix_free h hk
  let I := ContinuousLinearMap.id ℝ (Row k)
  refine Nice.add (Nice.sum _ fun j _ => Nice.affine (measurable_eg k j) (polyBounded_eg j) _ B)
    (Nice.sum _ fun r hr => ?_)
  have hrk := (mem_retained_iff.mp hr).1.le
  exact Nice.affine ((PathJet.regular_xg hf I).meas r hrk) (PathJet.polynomial_xg hf I r hrk) _ B

lemma affine_reads (U : Usage C M 0) (hk : k < K) (n : PosProfile C) (B : ℝ) (z : Param (dim K)) :
    Reads U (U.skeleton.outputClass k) (fun u => affineMean U n B hk u (base _) z) := by
  intro u v huv
  simp only [affineMean, Pi.add_apply, Finset.sum_apply]
  refine congrArg₂ (· + ·) (sum_congr rfl fun j hj => ?_) (sum_congr rfl fun j hj => ?_)
  · obtain ⟨hl, he, _⟩ := mem_retained_iff.mp hj
    rw [GenX.eg_fin _ hl, GenX.eg_fin _ hl, huv _ (outputClass_eq_of_same (P := U.skeleton) he)]
  · have ht := U.mem_partners.mp (basis_subset hj)
    have he := Link.read (U := U) (t := j) (k := k) (Or.inr ht) 0 u v huv
    simp only [feature, dite_eq_left ht.1] at he
    rw [xg, xg, dite_eq_left ht.1.le, dite_eq_left ht.1.le]
    exact congrArg (· * _) he

end TensorEngine.DyckTracking.Empirical
