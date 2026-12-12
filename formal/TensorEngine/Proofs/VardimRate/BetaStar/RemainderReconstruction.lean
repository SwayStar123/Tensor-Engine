-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.ReverseBasis
import TensorEngine.Proofs.VardimRate.BetaStar.FitQueryIndices
import TensorEngine.Proofs.VardimRate.BetaStar.InputFitCross

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Scale-normalized population/sample mismatch in one Stein coefficient. -/
def steinSampleError (n : C → ℕ) (x : P.Sample n) (θ : P.Params) (t s : Fin P.T) : ℝ :=
  let c := P.spec.inputClass t
  let d := Real.sqrt (n (P.spec.source (P.spec.mat t)))
  (n c/d)*(P.rowAverage n x c (fun z => z s*P.rowH θ z t) -
    P.rowMean c (fun z => z s*P.rowH θ z t)) +
    ⟪P.G n x s,P.hError n x θ t⟫_ℝ/d

/-- The direct projection terms of the inverse-free correction; no inverse or rank bound enters. -/
def projectionTerms (n : C → ℕ) (x : P.Sample n) (t s : ℕ) : ℝ :=
  let Q := P.queries n
  let h := P.inputs n x.1
  let u := Q.unit h
  let G := P.G n x
  (∑ r ∈ Q.prev s true,Q.coeff h t r*⟪u r,G s⟫_ℝ) +
  ((∑ r ∈ (Q.prev t false).filter (s < ·),Q.coeff h t r*⟪u s,G r⟫_ℝ)
    + Q.diag h t*⟪u s,G t⟫_ℝ)

private theorem source_hatScale (n : C → ℕ) (hn : ∀ c, 0 < n c) (t : Fin P.T) :
    P.spec.hatScale (VardimRate.minimumRatios n) t =
      (n (P.spec.inputClass t):ℝ)/n (P.spec.source (P.spec.mat t)) := by
  have hν : 0 < minDim n := (lt_inf'_iff _).2 fun c _ => hn c
  unfold Spec.hatScale VardimRate.minimumRatios
  rw [div_div_div_cancel_right₀ (by exact_mod_cast hν.ne')]

private theorem predicted_rowG (n : C → ℕ) (x : P.Sample n) (θ : P.Params) (t : Fin P.T)
    (hA : ∀ s : Fin P.T, θ.a t s = if t=s then (P.queries n).diag (P.inputs n x.1) t
      else if s ∈ P.same t then (P.queries n).coeff (P.inputs n x.1) t s else 0) :
    let Q := P.queries n
    let h := P.inputs n x.1
    let c := P.spec.outputClass t
    embed n c (fun i => P.rowG θ (P.gaussianRow n x c i) t) =
      (∑ r ∈ Q.prev t false,Q.coeff h t r • P.G n x r) + Q.diag h t • P.G n x t +
        ∑ r ∈ P.opposite t, θ.gamma t r • embed n (P.spec.inputClass r)
          (fun i => P.rowH θ (P.gaussianRow n x (P.spec.inputClass r) i) r) := by
  let Q := P.queries n
  let h := P.inputs n x.1
  let c := P.spec.outputClass t
  let E := embedLinear n c
  have ht : t ∉ P.same t := fun h => (lt_irrefl t) ((mem_filter.mp h).2.1)
  have hsame : (P.same t).map Fin.valEmbedding = Q.prev t false := by
    simpa only [if_false,Bool.false_eq_true] using P.previous_set_map n t false
  change embed n c (fun i => P.rowG θ (P.gaussianRow n x c i) t) =
    (∑ r ∈ Q.prev t false,Q.coeff h t r • P.G n x r) + Q.diag h t • P.G n x t +
     ∑ r ∈ P.opposite t, θ.gamma t r • embed n (P.spec.inputClass r)
       (fun i => P.rowH θ (P.gaussianRow n x (P.spec.inputClass r) i) r)
  rw [← hsame,sum_map]
  have hblocks (r : Fin P.T) (hr : r ∈ P.same t) : P.spec.outputClass r = c := by
    obtain ⟨_,hm,htr⟩ := (mem_filter.mp hr).2
    simp only [c,Spec.outputClass,← hm,← htr]
  have hPred (i : Fin (n c)) : P.rowG θ (P.gaussianRow n x c i) t =
      (∑ r ∈ P.same t,Q.coeff h t r*P.gaussianRow n x c i r) +
      Q.diag h t*P.gaussianRow n x c i t +
        ∑ r ∈ P.opposite t, θ.gamma t r*P.rowH θ (P.gaussianRow n x c i) r := by
    rw [P.rowG_eq,hats,sum_insert ht,hA t,if_pos rfl,add_comm (Q.diag h t*_)]
    congr 2
    refine sum_congr rfl fun r hr => ?_
    rw [hA r,if_neg (mem_filter.mp hr).2.1.ne',if_pos hr]
  have hv : (fun i : Fin (n c) => P.rowG θ (P.gaussianRow n x c i) t) =
      ((∑ r ∈ P.same t,Q.coeff h t r • (fun i => P.gaussianRow n x c i r)) +
        Q.diag h t • (fun i => P.gaussianRow n x c i t) +
        ∑ r ∈ P.opposite t, θ.gamma t r • (fun i => P.rowH θ (P.gaussianRow n x c i) r)) := by
    funext i
    simpa only [Pi.add_apply,Finset.sum_apply,Pi.smul_apply,smul_eq_mul] using hPred i
  change E (fun i => P.rowG θ (P.gaussianRow n x c i) t) = _
  rw [hv,map_add,map_add,map_sum,map_sum,map_smul]
  congr 1
  · have he : E (fun i => P.gaussianRow n x c i t) = P.G n x t := P.innovation_as_class n x t c rfl
    rw [he]
    congr 1
    refine sum_congr rfl fun r hr => ?_
    have hx : E (fun i => P.gaussianRow n x c i r) = P.G n x r :=
      P.innovation_as_class n x r c (hblocks r hr)
    rw [map_smul,hx]
    rfl
  · refine sum_congr rfl fun r hr => ?_
    rw [map_smul]
    have hc : P.spec.inputClass r = c := (P.reverse_classes hr).1
    exact congrArg (fun k => θ.gamma t r • embed n k (fun i => P.rowH θ (P.gaussianRow n x k i) r)) hc.symm

/-- The fitted output remainder is exactly the earlier H-errors plus the scalar projection errors. -/
theorem output_fit_identity (n : C → ℕ) (hn : ∀ c, 0 < n c) (x : P.Sample n) (θ : P.Params) (t : Fin P.T)
    (hA : ∀ r ≤ t, ∀ s : Fin P.T,
      θ.a r s = if r=s then (P.queries n).diag (P.inputs n x.1) r
        else if s ∈ P.same r then (P.queries n).coeff (P.inputs n x.1) r s else 0)
    (hS : P.SteinAt (VardimRate.minimumRatios n) θ t) :
    P.gError n x θ t =
      (∑ r ∈ P.opposite t, θ.gamma t r • P.hError n x θ r) +
      ∑ s ∈ P.opposite t, (P.steinSampleError n x θ t s-P.projectionTerms n x t s) •
        (P.queries n).unit (P.inputs n x.1) s := by
  let Q := P.queries n
  let h := P.inputs n x.1
  let O := P.opposite t
  let c := P.spec.inputClass t
  let w := n (P.spec.source (P.spec.mat t))
  let d := Real.sqrt (w:ℝ)
  let e (s : ℕ) := if hs : s < P.T then P.steinSampleError n x θ t ⟨s,hs⟩ else 0
  let γ (s : ℕ) := if hs : s < P.T then θ.gamma t ⟨s,hs⟩ else 0
  have hmap : O.map Fin.valEmbedding = Q.prev t true := P.previous_set_map n t true
  have hs (s : ℕ) (hs' : s ∈ Q.prev t true) : s < P.T :=
    ((Q.mem_prev_reverse.mp hs').1).trans t.isLt
  have hCoef (r s : Fin P.T) (hr : r ∈ O) :
      Q.entry h r s = if s ≤ r then θ.a r s else 0 :=
    (P.query_entry_eq n x θ r s (hA r ((mem_filter.mp hr).2.1.le) s)).symm
  have hInner (s : ℕ) (hs' : s ∈ Q.prev t true) :
      ⟪P.G n x s,h t⟫_ℝ/d = d*(∑ r ∈ Q.prev t true,Q.entry h r s*γ r)+e s := by
    let j : Fin P.T := ⟨s,hs s hs'⟩
    have hj : j ∈ O := (P.opposite_iff_prev n t j).2 hs'
    have hclass : P.spec.outputClass j = c := (P.reverse_classes hj).2
    have hwin : (0:ℝ) < w := by exact_mod_cast hn _
    have hd : 0 < d := Real.sqrt_pos.mpr hwin
    have hd2 : d^2 = w := Real.sq_sqrt hwin.le
    have hn' : (0:ℝ) < n c := by exact_mod_cast hn c
    have hpop : (∑ r ∈ Q.prev t true,Q.entry h r s*γ r) =
        ((n c:ℝ)/w)*P.rowMean c (fun z => z j*P.rowH θ z t) := by
      rw [← hmap,sum_map]
      have hStein := hS j hj
      have hmask (z : Fin P.T → ℝ) :
          P.mask c z j*P.rowH θ (P.mask c z) t = z j*P.rowH θ z t := by
        rw [show P.mask c z j = z j from if_pos hclass]
        exact congrArg (z j * ·) ((P.row_class_local θ _ _ t).2 (fun i hi => if_pos hi))
      have hMean : P.rowMean c (fun z => z j*P.rowH θ z t) =
          ∫ z, z j*P.rowH θ z t ∂Programs.stdPi P.T := by simp only [rowMean,hmask]
      rw [hMean,← P.source_hatScale n hn t,hStein]
      refine sum_congr rfl fun r hr => ?_
      change Q.entry h r j * γ r = _
      rw [hCoef r j hr]
      simp only [γ,dif_pos r.isLt]
    let H := embed n c (fun i => P.rowH θ (P.gaussianRow n x c i) t)
    have hh : h t = H+P.hError n x θ t := by unfold H hError h; abel
    have hG : ⟪P.G n x s,H⟫_ℝ/d =
        (n c/d)*P.rowAverage n x c (fun z => z j*P.rowH θ z t) := by
      unfold H
      rw [inner_right_embed]
      simp only [rowAverage,gaussianRow,j]
      field_simp [hn'.ne',hd.ne']
    rw [hh,inner_add_right,add_div,hG,hpop]
    have he : d*((n c:ℝ)/w) = (n c:ℝ)/d := by
      field_simp [hd.ne',hwin.ne']
      nlinarith only [hd2]
    have he' : e s = ((n c:ℝ)/d) *
        (P.rowAverage n x c (fun z => z j*P.rowH θ z t) -
          P.rowMean c (fun z => z j*P.rowH θ z t)) + ⟪P.G n x s,P.hError n x θ t⟫_ℝ/d := by
      simp only [e,dif_pos (hs s hs')]
      rfl
    rw [← mul_assoc,he,he']
    ring
  have hInv := Q.inverse_free_stein (P.weights n x.1) h (P.noise n x) t (hn _) γ e hInner
  change P.outputs n x.1 t = _ at hInv
  have hG : Q.innovation (P.weights n x.1) h (P.noise n x) = P.G n x := rfl
  simp only [hG] at hInv
  have hPred := P.predicted_rowG n x θ t (hA t le_rfl)
  unfold gError
  rw [hInv,hPred]
  simp_rw [← hmap,sum_map]
  simp only [Fin.valEmbedding_apply,e,γ,dif_pos (Fin.isLt _)]
  let B (r : Fin P.T) := embed n (P.spec.inputClass r)
    (fun i => P.rowH θ (P.gaussianRow n x (P.spec.inputClass r) i) r)
  let E (s : Fin P.T) := (P.steinSampleError n x θ t s-P.projectionTerms n x t s) • Q.unit h s
  have hX : (∑ s ∈ O,
      (P.steinSampleError n x θ t s -
        (∑ r ∈ Q.prev s true,Q.coeff h t r*⟪Q.unit h r,P.G n x s⟫_ℝ) -
        ((∑ r ∈ (Q.prev t false).filter (s.val < ·), Q.coeff h t r*⟪Q.unit h s,P.G n x r⟫_ℝ)+
          Q.diag h t*⟪Q.unit h s,P.G n x t⟫_ℝ)) • Q.unit h s) = ∑ s ∈ O, E s := by
    refine sum_congr rfl fun s _ => ?_
    simp only [E,projectionTerms,sub_sub, Q,h]
  rw [hX]
  have hh : (∑ r ∈ O, θ.gamma t r • P.hError n x θ r) =
      (∑ r ∈ O, θ.gamma t r • h r)-(∑ r ∈ O, θ.gamma t r • B r) := by
    simp only [B,h,hError,smul_sub,sum_sub_distrib]
  rw [hh]
  abel

end TensorEngine.VardimReal.BetaStar.Program
