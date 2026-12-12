import TensorEngine.Proofs.Programs.Measurable.CondStep
import TensorEngine.Proofs.VardimRate.BorelTails.ProjectedTail
import Mathlib.Probability.Independence.InfinitePi

open MeasureTheory ProbabilityTheory Matrix Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {n r : ℕ}

private lemma sum_window (hr : r ≤ n) (f : Fin n → ℝ) (hf : ∀ i, r ≤ i.val → f i = 0) :
    (∑ i, f i) = ∑ i : Fin r, f (Fin.castLE hr i) := by
  rw [← sum_filter_of_ne (p := fun i : Fin n => i.val < r) (fun i _ h => lt_of_not_ge (mt (hf i) h)),
    filter_val_lt hr, sum_map]
  rfl

lemma projU_trace (x : ℕ → Fin n → ℝ) (S : Finset ℕ) (hD : IsUnit (gramOn x S).det) :
    (projU x S).trace = S.card := by
  rw [gramOn_eq_smul,det_smul] at hD
  have hd := isUnit_of_mul_isUnit_right hD
  rw [projU,trace_mul_comm,← Matrix.mul_assoc,Matrix.mul_nonsing_inv _ hd, Matrix.trace_one]
  simp

/-- Compress a padded projection before applying the product bound, keeping the active denominator. -/
lemma projected_window (hr : r ≤ n) (hr₀ : 0 < r)
    (P : Matrix (Fin n) (Fin n) ℝ) (hs : P.transpose = P) (hp : P * P = P)
    (hd : ∀ i, P i i ≤ 1/4) (hz : ∀ i j, r ≤ j.val → P i j = 0)
    (a : Fin n → ℝ) (s M t : ℝ) (hs₀ : 0 < s) (hM : 0 < M) (ht : 0 < t)
    (f : Fin n → ℝ → ℝ) (hf : ∀ i, Measurable (f i)) (hb : ∀ i x, |f i x| ≤ M) :
    stdPi n {e | t + 4*M*P.trace/r ≤ |winAvg r fun i =>
      f i (a i + s * (e i - (P *ᵥ e) i)) - ∫ z, f i (a i + s*z) ∂gaussianReal 0 1|} ≤
      ENNReal.ofReal (2*Real.exp (-((r:ℝ)*t^2/(4*M^2)))) := by
  let ι := Fin.castLE hr
  let Q : Matrix (Fin r) (Fin r) ℝ := P.submatrix ι ι
  have hq : Q.transpose = Q := by
    change P.transpose.submatrix ι ι = _
    rw [hs]
  have hq₂ : Q*Q = Q := by
    ext i j
    have hh := congrFun (congrFun hp (ι i)) (ι j)
    rw [mul_apply, sum_window hr _ (fun l hl => by rw [hz _ l hl,zero_mul])] at hh
    exact hh
  have htr : Q.trace = P.trace :=
    (sum_window hr (fun i => P i i) (fun i hi => hz i i hi)).symm
  let R := fun e : Fin n → ℝ => fun i => e (ι i)
  have hl : MeasurePreserving R (stdPi n) (stdPi r) := by
    refine ⟨measurable_pi_iff.2 (fun _ => measurable_pi_apply _),?_⟩
    simpa only [Measure.infinitePi_eq_pi,Fin.castLEEmb_apply,R,ι,stdPi] using
      Measure.map_infinitePi_infinitePi_of_inj
        (P := fun _ : Fin n => gaussianReal 0 1) (Fin.castLEEmb hr).injective
  let B := {e : Fin r → ℝ | t + 4*M*Q.trace/r ≤
    |((∑ i, f (ι i) (a (ι i)+s*(((1 : Matrix (Fin r) (Fin r) ℝ)-Q) *ᵥ e) i)) -
      ∑ i, ∫ z, f (ι i) (a (ι i)+s*z) ∂gaussianReal 0 1) / r|}
  have hm : MeasurableSet B := by
    apply measurableSet_le measurable_const
    refine (Measurable.div_const (Measurable.sub_const
      (Finset.measurable_sum _ fun i _ => (hf _).comp ?_) _) _).abs
    unfold mulVec dotProduct
    fun_prop
  have hval (e : Fin n → ℝ) (i : Fin r) :
      (((1 : Matrix (Fin r) (Fin r) ℝ)-Q) *ᵥ R e) i = e (ι i) - (P *ᵥ e) (ι i) := by
    rw [sub_mulVec,one_mulVec,Pi.sub_apply]
    have he := sum_window hr (fun l => P (ι i) l * e l) (fun l hl => by rw [hz _ l hl,zero_mul])
    exact congrArg (e (ι i) - ·) he.symm
  have htail : stdPi r B ≤ _ := projected_bounded_tail hr₀ Q hq hq₂ (fun i => hd (ι i))
    (fun i => a (ι i)) s M t hs₀ hM ht (fun i => f (ι i)) (fun _ => hf _) (fun _ => hb _)
  rw [← hl.measure_preimage hm.nullMeasurableSet] at htail
  refine le_trans (measure_mono ?_) htail
  intro e he
  simp only [Set.mem_preimage, B, Set.mem_ofPred, hval, htr, winAvg_eq hr, sum_sub_distrib,
    div_eq_inv_mul] at he ⊢
  exact he

end TensorEngine.Programs.Measurable
