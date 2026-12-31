/- The relu Adam limit claims, from the batch relu limit (`AdamBatch.adam_batch_relu_limit_disjoint`) at B = d = 1
   through the MLP-batch bridge (`Programs/Adam/Limit.lean`): at B = 1 the disjoint-support hypothesis is vacuous, the
   no-atom sets of h1*_r (r ≤ T) and h2*_t (t ≤ T) are the batch ones read on the first K coordinates, and the limit
   of the executed output and of the trained averages transfers. -/
import TensorEngine.Proofs.AdamBatch.ReluLimit
import TensorEngine.Proofs.AdamRelu.Cfg
import TensorEngine.Proofs.Programs.Adam.Limit

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth InProb
open Limits (PseudoLipschitz)

variable {dl : ℝ → ℝ} {η β₁ β₂ ε : ℝ} (hdl : GenX.Lip dl) (T : ℕ)
  (hne : ∀ t < T, dl (outStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
    (Gstar (rcfg dl η β₁ β₂ ε) T) t) ≠ 0) (hη : η ≠ 0) (hβ0 : 0 ≤ β₁) (hβ1 : β₁ < 1)
  (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε)

include hdl hβ₂ hβ₂' hε in
lemma regA_rcfg : RegA (rcfg dl η β₁ β₂ ε) := ⟨lip_relu, hdl, hβ₂, hβ₂', hε⟩

include hdl hβ₂ hβ₂' hε in
/-- **A consistent pair of Lipschitz limit outer functions exists** (relu). -/
theorem relu_pair : OuterPL (Fstar (rcfg dl η β₁ β₂ ε) T) ∧ OuterPL (Gstar (rcfg dl η β₁ β₂ ε) T) ∧
      Consistent (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T) (Gstar (rcfg dl η β₁ β₂ ε) T) :=
  ⟨(outerPL_star (e := .step (.var 0)) (regA_rcfg hdl hβ₂ hβ₂' hε) trivial (eval_step_var rfl) T).1,
    (outerPL_star (e := .step (.var 0)) (regA_rcfg hdl hβ₂ hβ₂' hε) trivial (eval_step_var rfl) T).2, consistent_star _ T⟩

/-- The conclusion: the executed output after t ≤ T steps, and every degree-1 pseudo-Lipschitz average of the
    network's trained quantities, converge in probability to their limits over the limit rows. -/
def ReluConcl (c : Cfg) (T : ℕ) : Prop :=
  (∀ t ≤ T, CvP (matsLaw (K T + 1)) (fun _ Ws => netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
      (run c (init c T Ws) t).v x0) (outStar c T (Fstar c T) (Gstar c T) t)) ∧
  (∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ T) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    PseudoLipschitz f L 1 →
    CvP (matsLaw (K T + 1)) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))))

include hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε

omit hne in
lemma relu_disj : AdamBatch.ReluDisj (toBatch (rcfg dl η β₁ β₂ ε)) :=
  ⟨rfl, rfl, fun _ _ => hdl, hη, hβ0, hβ1, hβ₂, hβ₂', hε, fun _ _ h => by simpa using congrFun h 0,
    fun _ hb _ hb' hbb => absurd ((Nat.lt_one_iff.1 hb).trans (Nat.lt_one_iff.1 hb').symm) hbb⟩

omit hdl hη hβ0 hβ1 hβ₂ hβ₂' hε in
lemma relu_hne : ∀ t < T, ∀ b < (toBatch (rcfg dl η β₁ β₂ ε)).B, (toBatch (rcfg dl η β₁ β₂ ε)).dl b
    (AdamBatch.outStar (toBatch (rcfg dl η β₁ β₂ ε)) T (AdamBatch.Fstar (toBatch (rcfg dl η β₁ β₂ ε)) T)
      (AdamBatch.Gstar (toBatch (rcfg dl η β₁ β₂ ε)) T) t b) ≠ 0 := fun t ht b hb => by
  obtain rfl : b = 0 := Nat.lt_one_iff.1 hb
  rw [outStar_b _ T ht.le]
  exact hne t ht

/-- **No atom at 0 for the limit pre-activation h2*_t** (t ≤ T). -/
theorem relu_null_h2 {t : ℕ} (ht : t ≤ T) :
    stdPi (K T) {ξ | h2 (rcfg dl η β₁ β₂ ε) (uStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
        (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) (zStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
        (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) t = 0} = 0 :=
  null_h2_b _ T ht ((AdamBatch.adam_batch_relu_null (relu_disj hdl hη hβ0 hβ1 hβ₂ hβ₂' hε)
    (relu_hne T hne) one_pos).2 t ht)

/-- **No atom at 0 for the limit pre-activation h1*_s** (s ≤ T). -/
theorem relu_null_h1 {s : ℕ} (hs : s ≤ T) :
    stdPi (K T) {ξ | h1 (rcfg dl η β₁ β₂ ε) (uStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
        (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) (zStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
        (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) s = 0} = 0 :=
  null_h1_b _ T hs ((AdamBatch.adam_batch_relu_null (relu_disj hdl hη hβ0 hβ1 hβ₂ hβ₂' hε)
    (relu_hne T hne) one_pos).1 s hs)

/-- **The infinite-width limit of T executed μP Adam steps of the relu MLP**, any 0 ≤ β₁ < 1 (ℓ'(f*_t) ≠ 0,
    t < T, is its only condition on the limit rows). -/
theorem relu_adam_limit : ReluConcl (rcfg dl η β₁ β₂ ε) T := by
  have L := AdamBatch.adam_batch_relu_limit_disjoint (relu_disj hdl hη hβ0 hβ1 hβ₂ hβ₂' hε)
    (relu_hne T hne)
  have hd : Measurable (rcfg dl η β₁ β₂ ε).dact := measurable_dact (e := .step (.var 0)) trivial (eval_step_var rfl)
  have ha : Measurable (rcfg dl η β₁ β₂ ε).act := (Lip.continuous lip_relu).measurable
  have hl : Measurable (rcfg dl η β₁ β₂ ε).dl := (Lip.continuous hdl).measurable
  exact ⟨fun t ht => out_of_batch ha hd hl ht (L.1 t ht 0 one_pos), fun sel hsel f L' hf =>
    avg_of_batch ha hd hl sel hsel hf (L.2 (fun d => ((sel d).1, (sel d).2, 0)) hsel (fun _ => one_pos) f L' hf)⟩

end TensorEngine.Programs.AdamRelu
