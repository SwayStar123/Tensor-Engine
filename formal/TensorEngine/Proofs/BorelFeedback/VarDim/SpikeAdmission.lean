import Mathlib.Basic.Real.Sign
import TensorEngine.Proofs.BorelFeedback.VarDim.FirstColumn
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowContinuity
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowModulus

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- The threshold gate which turns off on the critical population ratio. -/
def criticalGate (z m : ℝ) : ℝ :=
  if m ≠ 3/2 ∧ |m-3/2|⁻¹ < z then 1 else 0

/-- Signed Hölder gate in the second multiply by the independent matrix. -/
def signedPower (α x : ℝ) : ℝ := Real.sign x * |x| ^ α

/-- Two matrices: A1, Aᵀg¹, B threshold(g²,m), Bᵀ signedPower(g³). -/
def program6B (α : ℝ) : Program (Fin 2) 2 1 where
  mat k := if k < 2 then 0 else 1
  tr k := decide (k = 1 ∨ k = 3)
  source _ := 0
  target _ := 1
  time _ := 2
  ordered := fun _ _ _ => le_rfl
  scalar _ := .moment fun x => x.1 1
  momentClass _ := 0
  φ k x :=
    if k = 0 then 1
    else if k = 1 then eg x.1 0
    else if h : k = 2 then criticalGate (eg x.1 1) (x.2 ⟨0, h.ge⟩)
    else if k = 3 then signedPower α (eg x.1 2)
    else 0

/-- The q-degree observable on the last transpose. -/
def test6B (q : ℝ) (x : Row 4 × Row 1) : ℝ := |x.1 3| ^ q

/-- At each ratio the threshold has an H-cont envelope; the zero-coordinate bound is global near the scalar. -/
def SpikeAdmissible (α q : ℝ) : Prop :=
  let P := program6B α
  let f := test6B q
  ∀ r ∈ ratioBox 2,
      (∀ k < 4, HCont 1 (P.pop (P.balanced r) k).law (P.pop (P.balanced r) k).θ
        (fun x => P.gate k x.1 x.2)) ∧
      HCont 2 (P.pop (P.balanced r) 2).law (P.pop (P.balanced r) 2).θ
        (fun x => x.1 1) ∧
      RealHCont q (P.pop (P.balanced r) 4).law (P.pop (P.balanced r) 4).θ (P.classTest 0 f) ∧
      RestrictedHyp P (P.balanced r) 4 ∧ P.zeroOsc (P.balanced r) (P.classTest 0 f)

lemma critical_gate_eq (z m : ℝ) :
    criticalGate z m = if 1 < |m-3/2| * z then 1 else 0 := by
  by_cases h : m = 3/2
  · simp [criticalGate,h]
  have ha := abs_pos.2 (sub_ne_zero.2 h)
  simp only [criticalGate,h,ne_eq,not_false_eq_true,true_and,← one_div,div_lt_iff₀ ha,mul_comm z]

lemma signed_cont {α : ℝ} (hα : 0 < α) : Continuous (signedPower α) := by
  have he : signedPower α = (fun x : ℝ => (max x 0)^α - (max (-x) 0)^α) := by
    funext x
    rcases lt_trichotomy x 0 with hx | rfl | hx
    · simp [signedPower,Real.sign_of_neg hx,max_eq_right hx.le,max_eq_left (neg_nonneg.2 hx.le),
        Real.zero_rpow hα.ne',abs_of_neg hx]
    · simp [signedPower]
    · simp [signedPower,Real.sign_of_pos hx,max_eq_left hx.le,max_eq_right (neg_nonpos.2 hx.le),
        Real.zero_rpow hα.ne',abs_of_pos hx]
  rw [he]
  exact ((continuous_id.max continuous_const).rpow_const (fun _ => Or.inr hα.le)).sub
    ((continuous_id.neg.max continuous_const).rpow_const (fun _ => Or.inr hα.le))

private lemma coord_power_bound {k d : ℕ} (u : Row k) (i : Fin k)
    {q : ℝ} (hq : 0 ≤ q) (hd : q ≤ d) : |u i| ^ q ≤ (1+‖u‖)^d := by
  have hi : |u i| ≤ 1+‖u‖ := by
    rw [← Real.norm_eq_abs]
    exact (norm_le_pi_norm u i).trans (le_add_of_nonneg_left zero_le_one)
  exact (Real.rpow_le_rpow (abs_nonneg _) hi hq).trans
    ((Real.rpow_le_rpow_of_exponent_le (by simp) hd).trans_eq (Real.rpow_natCast _ _))

private lemma signed_bound {k : ℕ} (u : Row k) (i : Fin k) {α : ℝ} (hα : 0 < α) (ha : α ≤ 1) :
    |signedPower α (u i)| ≤ (1+‖u‖)^1 := by
  have hs : |Real.sign (u i)| ≤ 1 := by
    rcases Real.sign_apply_eq (u i) with h | h | h <;> simp [h]
  rw [signedPower,abs_mul,abs_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _)]
  exact (mul_le_of_le_one_left (by positivity) hs).trans (coord_power_bound u i hα.le (by simpa using ha))

/-- The active return coordinate has no atoms whenever its innovation is positive. -/
lemma population_avoids_null {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {p : Scales} (hB : P.jointBorel K) (hk : k < K) (hp : 0 < P.pivot p k)
    {T : Set ℝ} (hT : MeasurableSet T) (hn : volume T = 0) :
    ∀ᵐ u ∂(P.pop p (k+1)).law, u (Fin.last k) ∉ T := by
  let μ := (P.pop p k).law
  let f := stepRow P.mat P.tr p.σ (P.freeze p) p.γ μ
  have hf : Measurable f := measurable_population_step hB hk
  have hM : MeasurableSet {u : Row (k+1) | u (Fin.last k) ∉ T} :=
    (hT.preimage (measurable_pi_apply _)).compl
  rw [population_step_law]
  apply (ae_map_iff hf.aemeasurable hM).2
  apply (Measure.ae_prod_iff_ae_ae (hf hM)).2
  refine ae_of_all _ fun u => ?_
  apply ae_iff.2
  let m := meanStar P.mat P.tr p.σ (P.freeze p) p.γ μ u
  change gaussianReal 0 1 {z | ¬ f (u,z) (Fin.last k) ∉ T} = 0
  have hlast (z : ℝ) : f (u,z) (Fin.last k) = m + Real.sqrt (P.pivot p k) * z := by
    simp [f,m,Program.pivot,μ,stepRow]
  rw [show {z | ¬ f (u,z) (Fin.last k) ∉ T} =
    (fun z => m + Real.sqrt (P.pivot p k) * z) ⁻¹' T by
      ext z
      simp [hlast]]
  exact gaussian_affine_preimage_null (Real.sqrt_pos.2 hp).ne' hn

lemma spike_first_return {α : ℝ} {r : Fin 2 → ℝ} (hr : r ∈ ratioBox 2) :
    let P := program6B α
    let p := P.balanced r
    0 < P.pivot p 0 ∧ 0 < P.pivot p 1 := by
  intro P p
  have hpos (i : Fin 2) : 0 < r i := zero_lt_one.trans_le (hr.1 i).1
  have hs : p.σ 0 = 1 := by
    change √(r 0/r 0) = 1
    rw [div_self (hpos _).ne',Real.sqrt_one]
  have hs' : 0 < p.σ 1 := Real.sqrt_pos.2 (div_pos (hpos 1) (hpos 0))
  constructor
  · change 0 < qStar P.mat P.tr p.σ (P.freeze p) (Measure.dirac Fin.elim0)
    have h0 (u) : P.freeze p 0 u = 1 := rfl
    simp [qStar,resStar,retained,inp,h0,hs]
  · have he : P.keep p 1 (cls P.mat P.tr 1) = ∅ := by
      apply Finset.eq_empty_of_forall_notMem
      intro i hi
      obtain ⟨hlt,hcls,_⟩ := mem_retained_iff.1 hi
      have hh := ((cls_eq_iff P.mat P.tr).1 hcls).2
      interval_cases i
      exact Bool.false_ne_true hh
    have hr (u : Row 1) : resStar P.mat P.tr p.σ (P.freeze p) (P.pop p 1).law u = p.σ 1 * u 0 := by
      change inp p.σ (P.freeze p) 1 1 u -
        ∑ i ∈ P.keep p 1 (cls P.mat P.tr 1), P.coef p 1 i * inp p.σ (P.freeze p) 1 i u = _
      rw [he,Finset.sum_empty,sub_zero]
      rfl
    change 0 < qStar P.mat P.tr p.σ (P.freeze p) (P.pop p 1).law
    simp only [qStar,hr,mul_pow,integral_const_mul,
      first_unit_integral P p (fun _ => rfl) hs ((measurable_pi_apply 0).pow_const 2)]
    rw [integral_sq_std,mul_one]
    exact sq_pos_of_pos hs'

set_option maxHeartbeats 850000 in
/-- Conditional Gaussian envelopes at and away from the critical threshold. -/
lemma spike_admissible (q : ℝ) (hq : 2 < q) : SpikeAdmissible ((q-2)/(2*q)) q := by
  let α := (q-2)/(2*q)
  let P := program6B α
  have hα : 0 < α := div_pos (by linarith) (by linarith)
  have ha : α ≤ 1 := (div_le_iff₀ (by linarith : 0 < 2*q)).2 (by linarith)
  have hq' : 0 ≤ q := by linarith
  let F (x : Row 2 × Row 1) := |x.2 0 - 3/2| * x.1 1
  have hc : Continuous F := by
    unfold F
    fun_prop
  have he : (fun x : Row 2 × Row 1 => P.gate 2 x.1 x.2) =
      fun x => if 1 < F x then 1 else 0 :=
    funext fun x => critical_gate_eq (x.1 1) (x.2 0)
  have hB : P.jointBorel 4 := by
    refine ⟨⟨?_,?_⟩,fun _ => trivial⟩
    · intro k hk
      interval_cases k
      · exact measurable_const
      · exact (measurable_pi_apply 0).comp measurable_fst
      · rw [he]
        exact Measurable.ite (measurableSet_lt measurable_const hc.measurable) measurable_const measurable_const
      · exact (signed_cont hα).measurable.comp ((measurable_pi_apply 2).comp measurable_fst)
    · intro j
      change Measurable (fun x : Row 2 × Row 1 => x.1 1)
      fun_prop
  intro r hr
  let p := P.balanced r
  have hg (j : ℕ) (hj : j < 4) : PolyBounded (P.freeze p j) := by
    interval_cases j
    · exact PolyBounded.const 1
    · exact polyBounded_eg 0
    · refine ⟨1,0,fun u => ?_⟩
      change |criticalGate (u 1) ((P.pop p 2).θ 0)| ≤ _
      unfold criticalGate
      split <;> simp
    · exact ⟨1,1,fun u => (signed_bound u 2 hα ha).trans_eq (one_mul _).symm⟩
  have : IsProbabilityMeasure (P.pop p 1).law := population_probability hB (by decide : 1 ≤ 4)
  have : IsProbabilityMeasure (P.pop p 2).law := population_probability hB (by decide : 2 ≤ 4)
  have hi (k : ℕ) (hk : k < 4) :
      HCont 1 (P.pop p k).law (P.pop p k).θ (fun x => P.gate k x.1 x.2) := by
    interval_cases k
    · exact hcont_const _ _ 1 _
    · exact hcont_coord _ _ (0 : Fin 1) le_rfl
    · rw [he]
      apply hcont_threshold (polynomial_population hB hg (by decide : 2 ≤ 4)) hc
      let a := |(P.pop p 2).θ 0 - 3/2|
      have hp : 0 < P.pivot p 1 := (spike_first_return hr).2
      filter_upwards [population_avoids_null hB (by decide : 1 < 4) hp
        (measurableSet_singleton a⁻¹) (measure_singleton _)] with u hu
      change a * u 1 ≠ 1
      intro hx
      have hne : a ≠ 0 := left_ne_zero_of_mul_eq_one hx
      apply hu
      change u 1 = a⁻¹
      exact mul_left_cancel₀ hne (hx.trans (mul_inv_cancel₀ hne).symm)
    · exact hcont_of_continuous (polynomial_population hB hg (by decide : 3 ≤ 4))
        ((signed_cont hα).comp ((continuous_apply (2 : Fin 3)).comp continuous_fst))
          (fun u _ => signed_bound u 2 hα ha)
  have hm := hcont_coord (P.pop p 2).law (P.pop p 2).θ 1 (by decide : 1 ≤ 2)
  have ht : RealHCont q (P.pop p 4).law (P.pop p 4).θ (P.classTest 0 (test6B q)) := by
    change RealHCont _ _ _ (fun x : Row 4 × Row 1 => |x.1 3|^q)
    apply real_hcont_of_continuous hq' (polynomial_population hB hg le_rfl)
    · exact ((continuous_apply _).comp continuous_fst).abs.rpow_const (fun _ => Or.inr hq')
    · intro u _
      rw [abs_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _)]
      apply Real.rpow_le_rpow (abs_nonneg _) _ hq'
      rw [← Real.norm_eq_abs]
      exact (norm_le_pi_norm u _).trans (le_add_of_nonneg_left zero_le_one)
  exact ⟨hi,hm,ht,⟨⟨fun _ => (by decide : 2 ≤ 4),fun _ => trivial⟩,
    fun k hk => (hi k hk).osc hB hg hk.le (fun _ _ _ => Set.mem_univ _),
    fun _ => hm.osc hB hg (by decide : 2 ≤ 4) (fun _ _ _ => Set.mem_univ _)⟩,
    ht.ceil.osc hB hg le_rfl (fun _ _ _ => Set.mem_univ _)⟩

#print axioms spike_admissible

end TensorEngine.BorelFeedback.VarDim
