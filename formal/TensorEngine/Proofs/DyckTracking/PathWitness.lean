/- A discontinuous gate behind a discarded copy, propagated by two links of a single
   label. Its first parameter derivative vanishes, but the second is strictly positive. -/
import TensorEngine.Proofs.DyckTracking.PathBorel
import TensorEngine.Proofs.StepConstants.ChiMean

open MeasureTheory ProbabilityTheory Filter Real Finset
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.DyckTracking.PathJet

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

private def step (t : ℝ) : ℝ := if 0 < t then 1 else 0

private lemma step_bound (t) : |step t| ≤ 1 := by
  unfold step
  split <;> simp

private lemma step_meas : Measurable step :=
  Measurable.ite (measurableSet_lt measurable_const measurable_id) measurable_const measurable_const

/-- Two forward applications on ones, then alternating orientations. -/
def repeatProgram : Program Bool 1 0 where
  mat _ := 0
  tr k := decide (k = 2 ∨ k = 4 ∨ k = 6)
  source _ := false
  target _ := true
  time := Fin.elim0
  ordered j := j.elim0
  scalar j := j.elim0
  momentClass := Fin.elim0
  φ k p := if k < 2 then 1 else if k = 2 then step (eg p.1 1) else eg p.1 (k-1)

def repeatUsage : Usage Bool 1 0 where
  skeleton := repeatProgram
  reads k := if 2 ≤ k ∧ k ≤ 6 then {k-1} else ∅
  causal := by
    intro k j hj
    by_cases hk : 2 ≤ k ∧ k ≤ 6
    · obtain rfl : j = k-1 := by simpa [hk] using hj
      obtain ⟨hl,hu⟩ := hk
      interval_cases k <;> exact ⟨by decide,rfl⟩
    · simp [hk] at hj

local notation "V" => repeatUsage

lemma repeat_free : FreeReusable V 7 := by
  refine FreeReusable.of_moment_free ⟨fun j hj => ?_, fun j hj => ?_⟩ fun j hj x y he => ?_
  · interval_cases j
    · exact measurable_const
    · exact measurable_const
    · exact step_meas.comp (measurable_pi_apply (1 : Fin 2))
    · exact measurable_eg 3 2
    · exact measurable_eg 4 3
    · exact measurable_eg 5 4
    · exact measurable_eg 6 5
  · interval_cases j
    · exact PolyBounded.const 1
    · exact PolyBounded.const 1
    · exact ⟨1,0,fun x => by
        rw [pow_zero,mul_one]
        exact step_bound (x 1)⟩
    · exact polyBounded_eg 2
    · exact polyBounded_eg 3
    · exact polyBounded_eg 4
    · exact polyBounded_eg 5
  · interval_cases j
    · rfl
    · rfl
    · exact congrArg step (he 1 (by simp [repeatUsage]))
    · exact he 2 (by simp [repeatUsage])
    · exact he 3 (by simp [repeatUsage])
    · exact he 4 (by simp [repeatUsage])
    · exact he 5 (by simp [repeatUsage])

lemma repeat_zero (n : PosProfile Bool) : pivot V n 1 = 0 := by
  refine le_antisymm ?_ (integral_nonneg fun _ => sq_nonneg _)
  have he := pivot_le_integral_sq (n := n) repeat_free (by decide : 1 < 7)
    {0} (by
      simp only [mem_singleton]
      rintro j rfl
      exact ⟨by decide,rfl⟩) (fun _ => 1)
  refine he.trans_eq (integral_eq_zero_of_ae (ae_of_all _ fun u => ?_))
  beta_reduce
  rw [sum_singleton, one_mul, inpAt_eq (by decide : 0 ≤ 1), inpAt_eq (by decide : 1 ≤ 1)]
  change ((1:ℝ) - 1)^2 = 0
  norm_num

lemma repeat_discontinuous : ¬ Continuous (gate₀ V 2) := by
  intro hc
  have hlim : Tendsto (fun n : ℕ => fun _ : Fin 2 => (1:ℝ) / (n+1)) atTop (𝓝 0) :=
    tendsto_pi_nhds.mpr fun _ => tendsto_one_div_add_atTop_nhds_zero_nat
  have ht := (hc.tendsto 0).comp hlim
  have he : Tendsto (fun n : ℕ => gate₀ V 2 (fun _ => (1:ℝ)/(n+1))) atTop (𝓝 1) :=
    tendsto_const_nhds.congr fun n => by
      change 1 = step ((1:ℝ)/(n+1))
      exact (ite_eq_left (by positivity)).symm
  have h : step 0 = 1 := tendsto_nhds_unique ht he
  simp [step] at h

/-- The second output copies the first, so the support is singular. -/
def copyRow : Row 6 →L[ℝ] Row 6 :=
  ContinuousLinearMap.pi fun i => ContinuousLinearMap.proj (if i = 1 then 0 else i)

def both : Row 6 := fun i => if i.val ≤ 1 then 1 else 0

def twice : Table 1 := fun _ j r => if j = 3 then (if r = 2 then 1 else 0)
  else if j = 5 then (if r = 4 then 1 else 0) else 0

lemma copy_apply (x : Row 6) (i : Fin 6) : copyRow x i = x (if i = 1 then 0 else i) := rfl

lemma copy_singular : ¬ Function.Injective copyRow := by
  intro h
  have he : copyRow (Pi.single 1 1) = copyRow 0 := by
    funext j
    by_cases hj : j = 1 <;> simp [copy_apply, hj]
  have := congrFun (h he) 1
  simp at this

private lemma field_eval (z : Row 6) (l : Fin 1) (j : Fin 6) :
    field V twice (xg V 6) l z j =
      if j.val = 3 then step (z 1) else if j.val = 5 then z 3 else 0 := by
  have h3 : 2 ∈ repeatUsage.partners 3 := repeatUsage.mem_partners.mpr ⟨by decide,rfl⟩
  have h5 : 4 ∈ repeatUsage.partners 5 := repeatUsage.mem_partners.mpr ⟨by decide,rfl⟩
  have h2 : xg V 6 2 z = step (z 1) := by
    rw [xg,dite_eq_left (by decide : 2 ≤ 6)]
    rfl
  have h4 : xg V 6 4 z = z 3 := by
    rw [xg,dite_eq_left (by decide : 4 ≤ 6)]
    rfl
  fin_cases j <;> simp [field,twice,ite_mul,h3,h5,h2,h4]

lemma repeat_compatible : Compatible V twice both copyRow (xg V 6) := by
  refine ⟨fun i x y h => ?_, fun x => ?_, ?_, fun l => ae_of_all _ fun z => ?_⟩
  · rw [copy_apply, copy_apply]
    exact h _ (by split <;> omega)
  · funext i
    fin_cases i <;> simp [copy_apply]
  · funext i
    fin_cases i <;> simp [copy_apply,both]
  · funext i
    fin_cases i <;> simp [copy_apply,field_eval]

def repeatMean := inputMean V twice both copyRow (ContinuousLinearEquiv.refl ℝ _) ((√(2 * π))⁻¹ ^ 6)

private lemma output (p : Knobs 1) (x : Row 6) :
    xg V 6 6 (copyRow (forward (drift V twice both copyRow (xg V 6) p) x 6)) =
      x 5 + p.2 0 * (x 3 + p.2 0 * step (x 0 + p.1)) := by
  let z := forward (drift V twice both copyRow (xg V 6) p) x 6
  have h (j : Fin 6) : z j = x j + (p.1 * both j + p.2 0 * field V twice (xg V 6) 0 (copyRow z) j) := by
    have := congrFun ((strict_drift repeat_compatible (reads_xg repeat_free) p).fixed x) j
    simpa [drift,shift,Fin.sum_univ_one,z] using this
  have h₀ : z 0 = x 0 + p.1 := by simpa [both,field_eval] using h 0
  have h₃ : z 3 = x 3 + p.2 0 * step (x 0 + p.1) := by simpa [both,field_eval,copy_apply,h₀] using h 3
  rw [xg,dite_eq_left (by decide : 6 ≤ 6)]
  change z 5 = _
  simpa [both,field_eval,copy_apply,h₃] using h 5

private lemma gaussian_expectation {K : ℕ} (f : Row K → ℝ) :
    (∫ x, f x * gaussian (ContinuousLinearEquiv.refl ℝ _) ((√(2 * π))⁻¹ ^ K) x) =
    ∫ x, f x ∂stdPi K := by
  have hm : Measurable fun x : Row K => ∏ i, gaussianPDF 0 1 (x i) :=
    Finset.measurable_prod _ fun i _ => (measurable_gaussianPDF 0 1).comp (measurable_pi_apply i)
  unfold stdPi
  rw [StepConstants.pi_gaussian_withDensity, integral_withDensity_eq_integral_toReal_smul hm
    (ae_of_all _ fun x => ENNReal.prod_lt_top fun i _ => by simp [gaussianPDF]), ← volume_pi]
  refine integral_congr_ae (ae_of_all _ fun x => ?_)
  beta_reduce
  rw [smul_eq_mul, mul_comm, ENNReal.toReal_prod]
  simp_rw [gaussianPDF_def, ENNReal.toReal_ofReal (gaussianPDFReal_nonneg _ _ _), gaussianPDFReal_def]
  simp only [gaussian, ContinuousLinearEquiv.refl_apply, NNReal.coe_one, mul_one, sub_zero, prod_mul_distrib,
    prod_const, card_univ, Fintype.card_fin, ← Real.exp_sum]
  rw [mul_sum]
  exact congrArg (· * f x) (congrArg (_ * ·) (congrArg exp
    (sum_congr rfl fun _ _ => by ring)))

private def mass (t : ℝ) := ∫ x : Row 6, step (x 0 + t) ∂stdPi 6

private lemma coord_int (i : Fin 6) : Integrable (fun x : Row 6 => x i) (stdPi 6) :=
  (memLp_coord i).integrable one_le_two

private lemma repeat_mean_eq (p : Knobs 1) : repeatMean p = p.2 0 * (p.2 0 * mass p.1) := by
  have hs : Integrable (fun x : Row 6 => step (x 0 + p.1)) (stdPi 6) :=
    Integrable.mono' (integrable_const 1)
      (step_meas.comp ((measurable_pi_apply _).add_const _)).aestronglyMeasurable
      (ae_of_all _ fun _ => step_bound _)
  unfold repeatMean inputMean
  simp_rw [output]
  have hi : Integrable (fun x : Row 6 => x 3 + p.2 0 * step (x 0 + p.1)) (stdPi 6) :=
    (coord_int 3).add (hs.const_mul _)
  rw [gaussian_expectation, integral_add (coord_int 5) (hi.const_mul _),
    integral_const_mul, integral_add (coord_int 3) (hs.const_mul _), integral_const_mul, integral_coord,
    integral_coord, zero_add, zero_add]
  rfl

private def slope₀ := ∫ x : Row 6, step (x 0) * x 0 ∂stdPi 6

private lemma slope_pos : 0 < slope₀ := by
  have hint : Integrable (fun x : Row 6 => step (x 0) * x 0) (stdPi 6) :=
    (coord_int 0).mono ((step_meas.comp (measurable_pi_apply 0)).mul
      (measurable_pi_apply 0)).aestronglyMeasurable
      (ae_of_all _ fun x => by
        simp only [Real.norm_eq_abs,abs_mul]
        exact mul_le_of_le_one_left (abs_nonneg _) (step_bound _))
  have : (gaussianReal 0 1).IsOpenPosMeasure :=
    ⟨fun S ho hn hz => ho.measure_ne_zero volume hn (gaussianReal_absolutelyContinuous' 0 one_ne_zero hz)⟩
  have : (stdPi 6).IsOpenPosMeasure := by
    unfold stdPi
    infer_instance
  refine (integral_pos_iff_support_of_nonneg (fun x => ?_) hint).mpr ?_
  · unfold step
    change (0 : ℝ) ≤ _
    split <;> simp
    linarith
  · have hs : IsOpen {x : Row 6 | 0 < x 0} := isOpen_lt continuous_const (continuous_apply _)
    refine (hs.measure_pos (stdPi 6) ⟨fun _ => 1,by simp⟩).trans_le (measure_mono ?_)
    intro x hx
    have hx' : 0 < x 0 := hx
    simp [Function.mem_support, step, hx', hx'.ne']

private lemma mass_deriv : HasDerivAt mass slope₀ 0 := by
  have hb (x : Row 6) : |step (x 0)| ≤ 1 * exp (∑ i, |x i|) := by
    rw [one_mul]
    exact (step_bound _).trans (one_le_exp (sum_nonneg fun _ _ => abs_nonneg _))
  have h := AdamSde.hasDerivAt_shift (Pi.single (0 : Fin 6) 1)
    (F := fun x => step (x 0)) (step_meas.comp (measurable_pi_apply _)) hb 0
  unfold mass slope₀
  simpa [Pi.single_apply, ite_mul, stdPi, AdamSde.N1] using h

private def atLabel (a : ℝ) : Knobs 1 := (0, fun _ => a)

private lemma first_response (a : ℝ) : D source repeatMean (atLabel a) = a * (a * slope₀) := by
  have he (r : ℝ) : repeatMean (atLabel a + r • source) = a * (a * mass r) := by
    simp [repeat_mean_eq, atLabel, source]
  simp only [D, lineDeriv, he]
  exact ((mass_deriv.const_mul a).const_mul a).deriv

private lemma second_response (a : ℝ) :
    D (axis 0) (D source repeatMean) (atLabel a) = a * slope₀ + a * slope₀ := by
  have he (r : ℝ) : atLabel a + r • axis 0 = atLabel (a+r) := by
    ext i
    · simp [atLabel,axis]
    · fin_cases i
      simp [atLabel,axis]
  change deriv (fun r : ℝ => D source repeatMean (atLabel a + r • axis 0)) 0 = _
  simp_rw [he, first_response]
  have h := (hasDerivAt_id' (0:ℝ)).const_add a
  simpa using! (h.mul (h.mul_const slope₀)).deriv

private lemma twice_needed : ¬ ∃ ls, Path V twice both 6 ls ∧ ∀ i, ls.count i ≤ [0].count i := by
  rintro ⟨ls,hp,hn⟩
  cases hp with
  | @start _ j hj hd =>
    have hv : j.val = 5 := by simpa [repeatUsage] using hj
    exact hd (by simp [both,hv])
  | @link _ r j l ls hj _ hb ht =>
    have hv : j.val = 5 := by simpa [repeatUsage] using hj
    obtain rfl : r = 4 := by simpa [twice,hv] using hb
    cases ht with
    | @start _ i hi hd =>
      have hu : i.val = 3 := by simpa [repeatUsage] using hi
      exact hd (by simp [both,hu])
    | @link _ _ _ l' _ _ _ _ _ =>
      have := hn 0
      simp [Subsingleton.elim l 0,Subsingleton.elim l' 0] at this

/-- A singular reconstruction with a read copy and a threshold gate. A single derivative
does not suffice for the repeated link, and two give a strictly positive result. -/
theorem repeat_witness : FreeReusable V 7 ∧ ¬ Continuous (gate₀ V 2) ∧
    (∀ n : PosProfile Bool, pivot V n 1 = 0) ∧ ¬ Function.Injective copyRow ∧
    Compatible V twice both copyRow (xg V 6) ∧ HasJets repeatMean ∧
    (¬ ∃ ls, Path V twice both 6 ls ∧ ∀ i, ls.count i ≤ [0].count i) ∧
    response [0] repeatMean 0 = 0 ∧ 0 < response [0,0] repeatMean 0 := by
  refine ⟨repeat_free,repeat_discontinuous,repeat_zero,copy_singular,repeat_compatible,
    (usage_path_jets repeat_free repeat_compatible _ _).1,twice_needed,
    usage_face repeat_free repeat_compatible _ _ (fun _ => Or.inl rfl) twice_needed, ?_⟩
  have he (r : ℝ) : (0 : Knobs 1) + r • axis 0 = atLabel r := by
    ext i
    · simp [atLabel,axis]
    · fin_cases i
      simp [atLabel,axis]
  change 0 < deriv (fun r : ℝ => D (axis 0) (D source repeatMean) (0 + r • axis 0)) 0
  simp_rw [he, second_response]
  have h := (hasDerivAt_id' (0:ℝ)).mul_const slope₀
  rw [(h.fun_add h).deriv]
  simpa using add_pos slope_pos slope_pos

end TensorEngine.DyckTracking.PathJet
