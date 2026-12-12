-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.DrivenSplit
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.Programs.Stability.Perturb
import TensorEngine.Proofs.StableDegree.Domination
import TensorEngine.Proofs.Programs.NoRank.Zdot

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

/-- The empty prefix, with a parameter-only initial moment. -/
lemma driven_stage_zero (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center) (S : Set ℕ) :
    DrivenStage e W Θ S 0 := by
  let f (θ : Fin l → ℝ) := e.ψ 0 (0, θ) 0
  have hct : ContinuousAt f e.center := by
    obtain ⟨ξ, hξ⟩ := (he.moments 0 (Nat.zero_le _)).continuous.exists
    have hc : ((fun b : Fin 0 => e.limit.mstar b) : Fin 0 → ℝ) = 0 := Subsingleton.elim _ _
    have hz : e.limit.row 0 ξ = 0 := Subsingleton.elim _ _
    rw [hc, hz] at hξ
    have happ : Continuous fun θ : Fin l → ℝ => (((0 : Fin 0 → ℝ), θ), (0 : Fin 0 → ℝ)) :=
      (continuous_const.prodMk continuous_id).prodMk continuous_const
    exact hξ.comp (x := e.center) happ.continuousAt
  have hlim : e.limit.mstar 0 = f e.center := by
    unfold Spec.mstar momStar
    have heq : (fun ξ : Fin 0 → ℝ =>
        e.limit.ψ 0 (fun b : Fin 0 => pg (e.limit.star 0) 4 b b) (e.limit.row 0 ξ)) =
        fun _ => f e.center := by
      funext ξ
      change e.ψ 0 ((fun b : Fin 0 => pg (e.limit.star 0) 4 b b), e.center) (e.limit.row 0 ξ) = _
      rw [Subsingleton.elim (e.limit.row 0 ξ) 0,
        Subsingleton.elim (fun b : Fin 0 => pg (e.limit.star 0) 4 b b) 0]
    rw [heq]
    simp
  refine ⟨?_, ?_, fun j => j.elim0⟩
  · intro b hb
    have hb0 : b = 0 := Nat.eq_zero_of_le_zero hb
    subst b
    intro ε hε
    obtain ⟨δ, hδ, hsmall⟩ := Metric.continuousAt_iff.1 hct ε hε
    refine rateIdeal_probRate.mono_eventually (fun n => prob_le_one)
      ((eventually_ge_atTop (1 : ℕ)).mono fun n hn => measure_mono fun ω hω => ?_) (hΘ δ hδ)
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
    have heq : (e.atParam (Θ n ω)).moment 0 0 n (W.weights n ω) = f (Θ n ω) := by
      unfold Spec.moment
      rw [momF_eq, dif_pos le_rfl]
      have hterm (i : Fin n) : (e.atParam (Θ n ω)).ψ 0
          (fun b : Fin 0 => momF (e.atParam (Θ n ω)).ψ ((e.atParam (Θ n ω)).rows 0 n (W.weights n ω)) b)
          (fun j : Fin 0 => (e.atParam (Θ n ω)).rows 0 n (W.weights n ω) i (Fin.castLE le_rfl j)) = f (Θ n ω) :=
        congrArg₂ (fun m u => e.ψ 0 (m, Θ n ω) u) (Subsingleton.elim _ _) (Subsingleton.elim _ _)
      simp_rw [hterm]
      simp [Finset.sum_const, nsmul_eq_mul, hn']
    by_contra hnot
    have hδ' : dist (Θ n ω) e.center < δ := by simpa only [dist_eq_norm] using lt_of_not_ge hnot
    have : |f (Θ n ω) - f e.center| < ε := by simpa only [Real.dist_eq] using hsmall hδ'
    exact (not_le_of_gt this) (by simpa only [Set.mem_ofPred_eq, heq, hlim] using hω)
  · refine (CvI.const rateIdeal_probRate 0).congr fun n ω => ?_
    have hvec (i : Fin n) : (e.atParam (Θ n ω)).rows 0 n (W.weights n ω) i -
        e.limit.frozenRows 0 n (W.weights n ω) i = 0 := Subsingleton.elim _ _
    simp only [hvec, norm_zero, zero_pow two_ne_zero, Finset.sum_const_zero, zero_div]

/-- Pathwise propagation by the same matrix and orientation, valid without resampling. -/
lemma propagate_driven_input {a : ℕ} (ha : a < e.K)
    (hx : CvI ProbRate (fun _ => P) (fun n ω =>
      (∑ i, |xin (xM e.σ (e.atParam (Θ n ω)).φ (e.atParam (Θ n ω)).ψ)
        ((e.atParam (Θ n ω)).rows a n (W.weights n ω)) a i -
        xin (xM e.σ (phiFrozen e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K) e.limit.ψ)
          (e.limit.frozenRows a n (W.weights n ω)) a i|^2) / n) 0) :
    CvI ProbRate (fun _ => P) (fun n ω =>
      (∑ i, |(e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i (Fin.last a) -
        e.limit.frozenRows (a+1) n (W.weights n ω) i (Fin.last a)|^2) / n) 0 := by
  let B (n : ℕ) := {ω | ¬ Stab.OpNormLe (fun i j => blk (W.weights n ω) (e.mat a) i j / Real.sqrt n) 8}
  have hB : ProbRate fun n => P (B n) := by
    refine rateIdeal_probRate.mono (fun n => ?_) (Stab.opNormBoundC_eight M (e.mat a))
    let A := {X : Idx M n → ℝ | ¬ Stab.OpNormLe (fun i j => blk X (e.mat a) i j / Real.sqrt n) 8}
    have hm := Measure.le_map_apply (μ := P) (W.measurable n).aemeasurable A
    rw [W.marginal n] at hm
    exact hm
  have hh := (CvI.const (μ := fun _ => P) rateIdeal_probRate ((8 : ℝ)^2)).mul rateIdeal_probRate hx
  rw [mul_zero] at hh
  refine CvI.of_dom rateIdeal_probRate hB hh fun n ω hω => ?_
  rw [abs_of_nonneg (by positivity)]
  let X : InMap := fun {d} => xM e.σ (e.atParam (Θ n ω)).φ (e.atParam (Θ n ω)).ψ (n := d)
  let X' : InMap := fun {d} => xM e.σ
    (phiFrozen e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K) e.limit.ψ (n := d)
  have hnorm : Stab.OpNormLe (fun i j => blk (W.weights n ω) (e.mat a) i j / Real.sqrt n) 8 :=
    not_not.mp hω
  have hle (i : Fin n) :
      gvarsT e.mat e.tr X n (a+1) (W.weights n ω) i (Fin.last a) = _ := Stab.gvars_col e.mat e.tr X (W.weights n ω) (Nat.lt_succ_self a) i
  have hle' (i : Fin n) :
      gvarsT e.mat e.tr X' n (a+1) (W.weights n ω) i (Fin.last a) = _ := Stab.gvars_col e.mat e.tr X' (W.weights n ω) (Nat.lt_succ_self a) i
  change (∑ i, |gvarsT e.mat e.tr X n (a+1) (W.weights n ω) i (Fin.last a) -
    gvarsT e.mat e.tr X' n (a+1) (W.weights n ω) i (Fin.last a)|^2) / n ≤ _
  simp only [sq_abs]
  simp_rw [hle, hle']
  exact Stab.ms_op_sub_le (e.tr a)
    (blk (W.weights n ω) (e.mat a))
    (xin X (gvarsT e.mat e.tr X n a (W.weights n ω)) a)
    (xin X' (gvarsT e.mat e.tr X' n a (W.weights n ω)) a) hnorm


/-- Mean-square discrepancy of the two executed inputs on the shared width draw. -/
abbrev DrivenInputClose (a : ℕ) :=
  CvI ProbRate (fun _ => P) (fun n ω =>
    (∑ i, |xin (xM e.σ (e.atParam (Θ n ω)).φ (e.atParam (Θ n ω)).ψ)
      ((e.atParam (Θ n ω)).rows a n (W.weights n ω)) a i -
      xin (xM e.σ (phiFrozen e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K) e.limit.ψ)
        (e.limit.frozenRows a n (W.weights n ω)) a i|^2) / n) 0

/-- The input mean-square error differs from the scalar map error by σ². -/
lemma scale_driven_input {a : ℕ} (ha : a < e.K)
    (h : CvI ProbRate (fun _ => P) (fun n ω => (∑ i,
      readError 2 (e.φ a) (drivenParams e W Θ a) ((fun b => e.limit.mstar b), e.center)
        (drivenRows e W Θ a) (drivenFrozen e W a) n ω i) / n) 0) :
    DrivenInputClose e W Θ a := by
  have hv := (CvI.const (μ := fun _ => P) rateIdeal_probRate (|e.σ a|^2)).mul rateIdeal_probRate h
  rw [mul_zero] at hv
  refine hv.congr fun n ω => ?_
  rw [← mul_div_assoc, Finset.mul_sum]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  rw [xin_xM _ _ _ _ le_rfl, xin_xM _ _ _ _ le_rfl]
  simp only [readError, drivenParams, drivenRows, drivenFrozen, ExtSpec.atParam, phiFrozen, if_pos ha,
    Fin.castLE_refl, ← mul_sub, abs_mul, mul_pow]

lemma driven_input_close (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    {S : Set ℕ} {a : ℕ} (ha : a < e.K) (h : DrivenStage e W Θ S a)
    (hi : Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a)) :
    DrivenInputClose e W Θ a :=
  scale_driven_input e W Θ ha (driven_raw_input_close e W Θ he hΘ ha h hi)

/-- Combine old-prefix and last-coordinate estimates using the finite sup norm. -/
lemma driven_grow_close {a : ℕ} {S : Set ℕ} (ha : a < e.K) (h : DrivenStage e W Θ S a)
    (hlast : CvI ProbRate (fun _ => P) (fun n ω =>
      (∑ i, |(e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i (Fin.last a) -
        e.limit.frozenRows (a+1) n (W.weights n ω) i (Fin.last a)|^2) / n) 0) :
    RowsClose (fun _ => P) (fun n ω => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω))
      (fun n ω => e.limit.frozenRows (a+1) n (W.weights n ω)) := by
  have hh := h.2.1.add rateIdeal_probRate hlast
  rw [add_zero] at hh
  refine CvI.zero_of_abs_le rateIdeal_probRate hh fun n ω => ?_
  rw [abs_of_nonneg (by positivity), ← add_div, ← Finset.sum_add_distrib]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
  let g := (e.atParam (Θ n ω)).rows a n (W.weights n ω) i -
    e.limit.frozenRows a n (W.weights n ω) i
  let v := (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i -
    e.limit.frozenRows (a+1) n (W.weights n ω) i
  have hv (j : Fin a) : v j.castSucc = g j := by
    change (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i j.castSucc -
        e.limit.frozenRows (a+1) n (W.weights n ω) i j.castSucc = g j
    simp only [Spec.rows, Spec.frozenRows, gvarsT, Fin.snoc_castSucc] <;> rfl
  have hn : ‖v‖ ≤ max ‖g‖ |v (Fin.last a)| := by
    refine (pi_norm_le_iff_of_nonneg (le_max_of_le_left (norm_nonneg _))).2 fun j => ?_
    refine Fin.lastCases ?_ (fun b => ?_) j
    · rw [Real.norm_eq_abs]
      exact le_max_right _ _
    · rw [hv]
      exact (norm_le_pi_norm g b).trans (le_max_left _ _)
  change ‖v‖^2 ≤ ‖g‖^2 + |v (Fin.last a)|^2
  refine (pow_le_pow_left₀ (norm_nonneg _) hn 2).trans ?_
  rcases le_total ‖g‖ |v (Fin.last a)| with h1 | h2
  · rw [max_eq_right h1]
    exact le_add_of_nonneg_left (sq_nonneg _)
  · rw [max_eq_left h2]
    exact le_add_of_nonneg_right (sq_nonneg _)

end TensorEngine.Programs.GenX.ParamControlled
