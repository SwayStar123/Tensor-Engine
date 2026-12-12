import TensorEngine.Proofs.BorelFeedback.VarDim.BoundedModeTransfer
import TensorEngine.Proofs.BorelFeedback.VarDim.PolynomialModesCore
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowTruncation

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
  {P : Program C M L} {v : Convention} {c : C} {f : Row K × Row L → ℝ}

/-- The empirical envelope remains a globally polynomial test. -/
lemma mode_envelope_global (q : ℕ) :
    GlobalPoly (fun x : Row K × Row L => (1+‖x.1‖+‖x.2‖)^q) := by
  refine ⟨2^q,q,fun z => ?_⟩
  let u : Row K := fun i => z (Fin.castAdd L i)
  let t : Row L := fun j => z (Fin.natAdd K j)
  have hu : ‖u‖ ≤ ‖z‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun _ => norm_le_pi_norm z _
  have ht : ‖t‖ ≤ ‖z‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun _ => norm_le_pi_norm z _
  change |(1+‖u‖+‖t‖)^q| ≤ _
  rw [abs_of_nonneg (by positivity),← mul_pow]
  exact pow_le_pow_left₀ (by positivity) (by linarith [norm_nonneg z]) _

lemma empiricalEnvelope_measurable (hp : P.jointBorel K) (d : ℕ) (n : PosProfile C) :
    Measurable (empiricalEnvelope P v c K d n) :=
  measurable_active_average (v := v) (c := c) (f := fun x => (1+‖x.1‖+‖x.2‖)^d) hp (by
    have h₁ : Measurable (fun x : Row K × Row L => ‖P.mask c x.1‖) :=
      ((measurable_mask c).comp measurable_fst).norm
    exact (((measurable_const (a := (1 : ℝ))).add h₁).add measurable_snd.norm).pow_const d) n

lemma empiricalEnvelope_nonneg (d : ℕ) (n : PosProfile C) (W : Draw M n) :
    0 ≤ empiricalEnvelope P v c K d n W := by
  unfold empiricalEnvelope
  exact winAvg_nonneg _ (fun i => by positivity)

lemma empiricalEnvelope_integrable (hp : P.jointBorel K) (h : P.globalPoly K)
    (d q : ℕ) (n : PosProfile C) :
    Integrable (fun W => empiricalEnvelope P v c K d n W^q) (matsLaw M (Width n)) := by
  obtain ⟨A,hA,e,hM⟩ := width_poly_integrable
    (global_average_width_budget (P := P) (v := v) (c := c) h (mode_envelope_global d))
    (empiricalEnvelope_measurable hp d) q
  have hh : Integrable (fun W => |empiricalEnvelope P v c K d n W|^q) (matsLaw M (Width n)) := (hM n).1
  simpa only [abs_of_nonneg (empiricalEnvelope_nonneg (P := P) (c := c) (v := v) (K := K) d n _)] using hh

/-- The active average of an arbitrary globally polynomial test is bounded
    by one member of the common empirical envelope family. -/
lemma abs_average_le_empiricalEnvelope (hf : GlobalPoly f) :
    ∃ A : ℝ, 0 ≤ A ∧ ∃ d : ℕ, ∀ n W, |P.average v n c f W| ≤ A*empiricalEnvelope P v c K d n W := by
  obtain ⟨A,hA,d,hd⟩ := globalPoly_growth hf
  refine ⟨A,hA,d,fun n W => ?_⟩
  unfold Program.average empiricalEnvelope
  rw [← winAvg_const_mul_window]
  exact (abs_winAvg_le _ _).trans (winAvg_mono _ fun i _ => hd _ _)

/-- One active row is integrable whenever its envelope average is integrable. -/
lemma polynomial_active_row_integrable (hp : P.jointBorel K) (h : P.globalPoly K)
    (hf : GlobalPoly f) (hm : Measurable (P.classTest c f)) (n : PosProfile C) (i : Fin (n.1 c)) :
    Integrable (fun W => f (Program.observe P v c n W (Fin.castLE (le_outerWidth n.1 c) i))) (matsLaw M (Width n)) := by
  obtain ⟨A,hA,d,hd⟩ := globalPoly_growth hf
  let H (W : Draw M n) (j : Fin (n.1 c)) :=
    (1+‖(Program.observe P v c (k := K) n W (Fin.castLE (le_outerWidth n.1 c) j)).1‖+
      ‖(Program.observe P v c (k := K) n W (Fin.castLE (le_outerWidth n.1 c) j)).2‖)^d
  have hI := (empiricalEnvelope_integrable (P := P) (v := v) (c := c) hp h d 1 n)
  simp only [pow_one] at hI
  refine (hI.const_mul (A*(n.1 c : ℝ))).mono' (measurable_observed_test hp hm n _).aestronglyMeasurable
    (ae_of_all _ fun W => ?_)
  rw [Real.norm_eq_abs]
  refine (hd _ _).trans ?_
  have hW : H W i ≤ ∑ j, H W j := Finset.single_le_sum (fun _ _ => by dsimp [H]; positivity) (mem_univ i)
  refine (mul_le_mul_of_nonneg_left hW hA).trans_eq ?_
  unfold empiricalEnvelope
  rw [winAvg_eq (le_outerWidth n.1 c)]
  change A*(∑ j, H W j) = (A*(n.1 c : ℝ))*((n.1 c : ℝ)⁻¹ * (∑ j, H W j))
  field_simp [Nat.cast_ne_zero.2 (n.2 c).ne'] <;> ring

/-- Empirical envelope moments plus a bounded centre imply uniform centred
    moments for any globally polynomial observable on that family. -/
lemma centered_envelope_moments {ι : Type*} (n : ι → PosProfile C) (p : ι → Scales)
    (hp : P.jointBorel K) (hm : Measurable (P.classTest c f)) (h : P.globalPoly K) (hf : GlobalPoly f)
    (hE : EnvelopeMoments P v c (K := K) n)
    {A : ℝ} (hA : 0 ≤ A) (hCenter : ∀ j, |P.realLimit (p j) c f| ≤ A) :
    ∀ q : ℕ, ∃ B : ℝ, 0 ≤ B ∧ ∀ j,
      Integrable (fun W => |P.average v (n j) c f W-P.realLimit (p j) c f|^q) (matsLaw M (Width (n j))) ∧
      (∫ W, |P.average v (n j) c f W-P.realLimit (p j) c f|^q ∂matsLaw M (Width (n j))) ≤ B := by
  obtain ⟨C₀,hC₀,d,hd⟩ := abs_average_le_empiricalEnvelope (P := P) (v := v) (c := c) hf
  intro q
  obtain ⟨H,hH⟩ := hE d q
  let T := (2:ℝ)^(q-1)
  refine ⟨T*(C₀^q*max 0 H+A^q),by positivity,fun j => ?_⟩
  let μ := matsLaw M (Width (n j))
  let Y := empiricalEnvelope P v c K d (n j)
  let Z (W : Draw M (n j)) := P.average v (n j) c f W-P.realLimit (p j) c f
  have hY : Integrable (fun W => Y W^q) μ := empiricalEnvelope_integrable hp h d q (n j)
  have hZ : Measurable Z := (measurable_active_average hp hm (n j)).sub measurable_const
  have hI : Integrable (fun W => T*(C₀^q*Y W^q+A^q)) μ :=
    ((hY.const_mul (C₀^q)).add (integrable_const (A^q))).const_mul T
  have hb (W : Draw M (n j)) : |Z W|^q ≤ T*(C₀^q*Y W^q+A^q) := by
    refine (pow_le_pow_left₀ (abs_nonneg _) ((abs_sub _ _).trans (add_le_add (hd _ _) (hCenter j))) _).trans ?_
    simpa only [T,mul_pow] using add_pow_le (mul_nonneg hC₀ (empiricalEnvelope_nonneg d _ _)) hA q
  have hZ' : Integrable (fun W => |Z W|^q) μ :=
    hI.mono' (hZ.abs.pow_const q).aestronglyMeasurable (ae_of_all _ fun W => by
      rw [Real.norm_of_nonneg (by positivity)]
      exact hb W)
  refine ⟨hZ',(integral_mono hZ' hI hb).trans ?_⟩
  rw [integral_const_mul,integral_add (hY.const_mul _) (integrable_const _),
    integral_const,probReal_univ,one_smul,integral_const_mul]
  have hh : (∫ W, Y W^q ∂μ) ≤ max 0 H := (hH j).2.trans (le_max_right _ _)
  exact mul_le_mul_of_nonneg_left (add_le_add (mul_le_mul_of_nonneg_left hh (pow_nonneg hC₀ _)) le_rfl) (by positivity)

/-- All marginal modes share the same first mean and conditional contraction. -/
lemma polynomial_marginal_of_tails {ι : Type*} (F : Filter ι)
    (n : ι → PosProfile C) (p : ι → Scales)
    (hp : P.jointBorel K) (hm : Measurable (P.classTest c f))
    (h : P.globalPoly K) (hf : GlobalPoly f)
    (hE : EnvelopeMoments P v c (K := K) n)
    {A : ℝ} (hA : 0 ≤ A) (hCenter : ∀ j, |P.realLimit (p j) c f| ≤ A)
    (ht : ∀ ε > (0 : ℝ), Tendsto (fun j => matsLaw M (Width (n j))
      {W | ε ≤ |P.average v (n j) c f W-P.realLimit (p j) c f|}) F (𝓝 0)) :
    MarginalModes P v c f F n p := by
  let μ (j : ι) := matsLaw M (Width (n j))
  let Z (j : ι) (W : Draw M (n j)) := P.average v (n j) c f W-P.realLimit (p j) c f
  letI (j : ι) : IsProbabilityMeasure (μ j) := inferInstanceAs (IsProbabilityMeasure
    (matsLaw M (Width (n j))))
  have hZ (j : ι) : Measurable (Z j) := (measurable_active_average hp hm (n j)).sub measurable_const
  have hMom := centered_envelope_moments n p hp hm h hf hE hA hCenter
  have hP (r : ℝ) (hr : 1 ≤ r) :=
    real_moments_of_tails (μ := μ) (Z := Z) hZ hMom ht hr
  obtain ⟨_,_,hI⟩ := hMom 1
  have hZ' (j : ι) : Integrable (Z j) (μ j) := by
    apply (integrable_norm_iff (hZ j).aestronglyMeasurable).1
    simpa only [pow_one,Real.norm_eq_abs] using (hI j).1
  have hA' (j : ι) : Integrable (P.average v (n j) c f) (μ j) :=
    ((hZ' j).add (integrable_const (P.realLimit (p j) c f))).congr
      (ae_of_all _ fun _ => sub_add_cancel _ _)
  refine marginal_modes_of_moments F n p hp hm
    (fun j l => polynomial_active_row_integrable hp h hf hm (n j) l) hA' (fun r hr => ⟨?_,hP r hr⟩)
  obtain ⟨_,_,hi⟩ := moments_real_of_nat hZ hMom (zero_le_one.trans hr)
  exact Eventually.of_forall fun j => (hi j).1

/-- Conditional tail truncation uses a selectable cutoff and just one second moment. -/
lemma conditional_tail_second {Ω : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {m : MeasurableSpace Ω} (hm : m ≤ mΩ) {X : Ω → ℝ} (hX : Measurable[mΩ] X)
    (hI : Integrable X μ) (c : ℝ) {A B ε : ℝ} (hA : 0 ≤ A) (hB : 0 < B) (hε : 0 < ε)
    (h₂ : Integrable (fun w => |X w-c|^2) μ)
    (h₂' : (∫ w, |X w-c|^2 ∂μ) ≤ A) :
    μ {w | ε ≤ |μ[X | m] w-c|} ≤ ENNReal.ofReal (B/(ε/2))*μ {w | ε/2 ≤ |X w-c|} +
      ENNReal.ofReal (A/(B*(ε/2))) := by
  letI : MeasurableSpace Ω := mΩ
  let E := {w | ε/2 ≤ |X w-c|}
  let T := {w | ε ≤ |μ[X | m] w-c|}
  have hG := ProgramsModes.condMean_deviation_mul_le_tail hm hX hI c hε
  have hPt (w : Ω) : |X w-c| ≤ B+B⁻¹*|X w-c|^2 := by
    by_cases hw : |X w-c| ≤ B
    · exact hw.trans (le_add_of_nonneg_right (by positivity))
    · apply (le_add_of_nonneg_left hB.le).trans' _
      rw [← div_eq_inv_mul,le_div_iff₀ hB,sq]
      exact mul_le_mul_of_nonneg_left (le_of_not_ge hw) (abs_nonneg _)
  have hKT : Integrable (fun w => B+B⁻¹*|X w-c|^2) μ :=
    (integrable_const B).add (h₂.const_mul B⁻¹)
  have hM : (∫ w in E, |X w-c| ∂μ) ≤ B*μ.real E+B⁻¹*A := by
    calc
      _ ≤ ∫ w in E, B+B⁻¹*|X w-c|^2 ∂μ := integral_mono
        (hI.sub (integrable_const c)).abs.integrableOn
        hKT.integrableOn hPt
      _ = B*μ.real E + B⁻¹*(∫ w in E, |X w-c|^2 ∂μ) := by
        rw [integral_add (integrable_const B) ((h₂.const_mul B⁻¹).integrableOn),
          integral_const_mul,setIntegral_const,smul_eq_mul,mul_comm (μ.real E)]
      _ ≤ _ := add_le_add le_rfl (mul_le_mul_of_nonneg_left
        ((setIntegral_le_integral h₂ (ae_of_all _ fun _ => by positivity)).trans h₂') (by positivity))
  have hR : μ.real T ≤ (B/(ε/2))*μ.real E+A/(B*(ε/2)) := by
    refine ((le_div_iff₀ (half_pos hε)).2 (hG.trans hM)).trans_eq ?_
    field_simp [hB.ne',hε.ne'] <;> ring
  rw [← ENNReal.ofReal_toReal (measure_ne_top μ T)]
  refine (ENNReal.ofReal_le_ofReal hR).trans_eq ?_
  rw [ENNReal.ofReal_add (by positivity) (by positivity),ENNReal.ofReal_mul (by positivity),
    measureReal_def,ENNReal.ofReal_toReal (measure_ne_top μ E)]

/-- The conditional rate is uniform in the coupling and sub-σ-algebra, for any profile index. -/
lemma polynomial_conditional_rate {ι : Type} (hp : P.jointBorel K) (hm : Measurable (P.classTest c f))
    (h : P.globalPoly K) (hf : GlobalPoly f)
    (n : ι → PosProfile C) (p : ι → Scales)
    (hE : EnvelopeMoments P v c (K := K) n)
    {A : ℝ} (hA : 0 ≤ A) (hc : ∀ j, |P.realLimit (p j) c f| ≤ A)
    (hTail : ∀ ε > (0 : ℝ), ∀ s : ℕ, ∃ B : ℝ≥0∞, B ≠ ⊤ ∧ ∀ j,
      matsLaw M (Width (n j)) {W | ε ≤ |P.average v (n j) c f W-P.realLimit (p j) c f|} ≤
        B/(minDim (n j).1 : ℝ≥0∞)^s)
    {Ω : Type u} [m : MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (W : ∀ j, Ω → Draw M (n j))
    (hW : (∀ j, Measurable (W j)) ∧ ∀ j, μ.map (W j) = matsLaw M (Width (n j)))
    (B : ι → MeasurableSpace Ω) (hB : ∀ j, B j ≤ m) (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ j,
      (μ {w | ε ≤ |(μ[(fun z => P.average v (n j) c f (W j z)) | B j]) w -
        P.realLimit (p j) c f|}).toReal ≤ C*((minDim (n j).1 : ℝ)⁻¹)^s := by
  obtain ⟨H,hH,hMom⟩ := centered_envelope_moments n p hp hm h hf hE hA hc 2
  let X (j : ι) (w : Ω) := P.average v (n j) c f (W j w)
  let a (j : ι) := P.realLimit (p j) c f
  let Y (j : ι) (w : Ω) := (μ[X j | B j]) w-a j
  have hXm (j : ι) : Measurable (X j) := (measurable_active_average hp hm (n j)).comp (hW.1 j)
  have hCouple (j : ι) : MeasurePreserving (W j) μ (matsLaw M (Width (n j))) := ⟨hW.1 j,hW.2 j⟩
  have hM₂ (j : ι) : Integrable (fun w => |X j w-a j|^2) μ :=
    (hCouple j).integrable_comp_of_integrable (hMom j).1
  have hM₂' (j : ι) : (∫ w, |X j w-a j|^2 ∂μ) ≤ H := by
    have hm : Measurable (fun w => |P.average v (n j) c f w-a j|^2) :=
      ((measurable_active_average hp hm (n j)).sub measurable_const).abs.pow_const _
    have he := integral_map (μ := μ) (hW.1 j).aemeasurable hm.aestronglyMeasurable
    rw [hW.2 j] at he
    exact he.symm.trans_le (hMom j).2
  have hI (j : ι) : Integrable (X j) μ := by
    have hX : Integrable (fun w => X j w-a j) μ := by
      refine ((integrable_const 1).add (hM₂ j)).mono' ((hXm j).sub measurable_const).aestronglyMeasurable
        (ae_of_all _ fun w => ?_)
      rw [Real.norm_eq_abs,Pi.add_apply]
      nlinarith [sq_nonneg (|X j w-a j|-1)]
    exact (hX.add (integrable_const (a j))).congr (ae_of_all _ fun _ => sub_add_cancel _ _)
  obtain ⟨C₀,hC₀,hZero⟩ := hTail (ε/2) (half_pos hε) (2*s)
  let t (j : ι) : ℝ := (minDim (n j).1 : ℝ)^s
  let C := C₀.toReal/(ε/2)+H/(ε/2)
  have hC : 0 ≤ C := by dsimp [C]; positivity
  have hp (j : ι) : 0 < (minDim (n j).1 : ℝ) := Nat.cast_pos.2 (minDim_pos (n j).2)
  have hPt (j : ι) : (μ {w | ε ≤ |Y j w-0|}).toReal ≤
      C*((minDim (n j).1 : ℝ)⁻¹)^s := by
    let E := {w | ε/2 ≤ |X j w-a j|}
    have hRaw := Measure.le_map_apply (μ := μ) (hW.1 j).aemeasurable
      {W | ε/2 ≤ |P.average v (n j) c f W-a j|}
    rw [hW.2 j] at hRaw
    have hE : μ E ≤ C₀/(minDim (n j).1 : ℝ≥0∞)^(2*s) := hRaw.trans (hZero j)
    have hδ : (minDim (n j).1 : ℝ≥0∞)^(2*s) ≠ 0 :=
      pow_ne_zero _ (Nat.cast_ne_zero.2 (minDim_pos (n j).2).ne')
    have hE' := ENNReal.toReal_mono (ENNReal.div_ne_top hC₀ hδ) hE
    rw [ENNReal.toReal_div,ENNReal.toReal_pow,ENNReal.toReal_natCast] at hE'
    have ht : 0 < t j := pow_pos (hp j) _
    have hBnd := conditional_tail_second (hB j) (hXm j) (hI j) (a j) hH ht hε (hM₂ j) (hM₂' j)
    have hFin : ENNReal.ofReal (t j/(ε/2)) * μ E + ENNReal.ofReal (H/(t j*(ε/2))) ≠ ⊤ :=
      ENNReal.add_ne_top.2 ⟨ENNReal.mul_ne_top ENNReal.ofReal_ne_top
      (measure_ne_top μ E),ENNReal.ofReal_ne_top⟩
    have hBnd' := ENNReal.toReal_mono hFin hBnd
    simp only [ENNReal.toReal_add (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top μ E))
      ENNReal.ofReal_ne_top,ENNReal.toReal_mul,ENNReal.toReal_ofReal (div_nonneg ht.le (half_pos hε).le),
      ENNReal.toReal_ofReal (div_nonneg hH (mul_nonneg ht.le (half_pos hε).le))] at hBnd'
    simp only [sub_zero,Y]
    refine hBnd'.trans ((add_le_add (mul_le_mul_of_nonneg_left hE' (by positivity)) le_rfl).trans_eq ?_)
    dsimp only [t,C]
    rw [show 2*s=s+s by omega,pow_add,inv_pow]
    field_simp [(hp j).ne',hε.ne'] <;> ring
  exact ⟨C,hC,fun j => by simpa only [sub_zero] using hPt j⟩

/-- For polynomial tests, higher moments and two tail orders control
    conditional almost-sure tracking along the same summable schedule. -/
lemma polynomial_conditional_of_profile_rates (hp : P.jointBorel K) (hm : Measurable (P.classTest c f))
    (h : P.globalPoly K) (hf : GlobalPoly f)
    (n : ℕ → PosProfile C) (p : ℕ → Scales)
    (hE : EnvelopeMoments P v c (K := K) n)
    {A : ℝ} (hA : 0 ≤ A) (hc : ∀ j, |P.realLimit (p j) c f| ≤ A)
    (hTail : ∀ ε > (0 : ℝ), ∀ s : ℕ, ∃ B : ℝ≥0∞, B ≠ ⊤ ∧ ∀ j,
      matsLaw M (Width (n j)) {W | ε ≤ |P.average v (n j) c f W-P.realLimit (p j) c f|} ≤
        B/(minDim (n j).1 : ℝ≥0∞)^s)
    (hSum : ∃ s : ℕ, Summable (fun j => ((minDim (n j).1 : ℝ)⁻¹)^s)) :
    ConditionalAS.{u} P v c f n p := by
  obtain ⟨s,hs⟩ := hSum
  intro Ω _ μ _ W hW B hB
  let Y (j : ℕ) (w : Ω) :=
    (μ[(fun z => P.average v (n j) c f (W j z)) | B j]) w - P.realLimit (p j) c f
  have hTail' (ε : ℝ) (hε : 0 < ε) : (∑' j, μ {w | ε ≤ |Y j w-0|}) ≠ ⊤ := by
    obtain ⟨C,_,hPt⟩ := polynomial_conditional_rate hp hm h hf n p hE hA hc hTail μ W hW B hB ε hε s
    simp only [sub_zero]
    have hs' : Summable (fun j => C*((minDim (n j).1 : ℝ)⁻¹)^s) := hs.mul_left C
    apply ne_top_of_le_ne_top hs'.tsum_ofReal_ne_top
    apply ENNReal.tsum_le_tsum
    intro j
    rw [← ENNReal.ofReal_toReal (measure_ne_top μ _)]
    exact ENNReal.ofReal_le_ofReal (hPt j)
  exact ProgramsAS.ae_tendsto_of_summable (μ := fun _ => μ) hTail' μ
    (fun _ => id) (fun _ => measurable_id) (fun _ => Measure.map_id)

/-- Uniform integrability needs only polynomial width growth and bounded moving centres. -/
lemma polynomial_envelope_moments (hp : P.jointBorel K) (h : P.globalPoly K)
    {B : Set (PosProfile C)} {p : PosProfile C → Scales} {C₀ : ℝ} (hC₀ : 0 ≤ C₀)
    (D : ℕ) (hw : ∀ n ∈ B, 1 + (Width n : ℝ) ≤ C₀ * (minDim n.1 : ℝ)^D)
    (ht : ∀ d : ℕ, let g := fun x : Row K × Row L => (1 + ‖x.1‖ + ‖x.2‖)^d
      (∃ A : ℝ, ∀ n ∈ B, |P.realLimit (p n) c g| ≤ A) ∧
        P.Tails (Filter.principal B) v K c g p (allDraws M)) :
    EnvelopeMoments P v c (K := K) (fun n : B => n.val) := by
  intro d q
  let g := fun x : Row K × Row L => (1 + ‖x.1‖ + ‖x.2‖)^d
  obtain ⟨⟨A,hA⟩,hT⟩ := ht d
  have hTail : Rate (Filter.principal B) (fun n => matsLaw M (Width n)
      {W | |A| + 1 < empiricalEnvelope P v c K d n W}) := by
    intro s
    obtain ⟨H,hH,hE⟩ := profile_average_tail P v c g hT 1 one_pos s
    refine ⟨H,hH,Filter.eventually_principal.2 fun n hn => (measure_mono ?_).trans (hE n hn)⟩
    intro W hW
    change |A| + 1 < P.average v n c g W at hW
    change 1 ≤ |P.average v n c g W - P.realLimit (p n) c g|
    apply le_trans _ (le_abs_self _)
    have hle := (le_abs_self _).trans (hA n hn)
    linarith [le_abs_self A]
  obtain ⟨H,_,hH⟩ := uniform_moments_of_width_tail
    (empiricalEnvelope_measurable (v := v) (c := c) hp d)
    (global_average_width_budget h (mode_envelope_global d))
    (empiricalEnvelope_nonneg d) (add_nonneg (abs_nonneg _) zero_le_one) hTail hC₀ D hw q
  exact ⟨H,fun j => hH j.val j.property⟩

/-- Only the Lʳ estimate needs the restricted profile index; row integrability holds everywhere. -/
lemma polynomial_marginal_on_box (hp : P.jointBorel K) (hm : Measurable (P.classTest c f))
    (h : P.globalPoly K) (hf : GlobalPoly f)
    {B : Set (PosProfile C)} {p : PosProfile C → Scales}
    (hE : EnvelopeMoments P v c (K := K) (fun n : B => n.val))
    {A : ℝ} (hA : 0 ≤ A) (hc : ∀ n ∈ B, |P.realLimit (p n) c f| ≤ A)
    (ht : P.Tails (Filter.principal B) v K c f p (allDraws M)) :
    MarginalModes P v c f (comap (fun n : PosProfile C => minDim n.1) atTop ⊓
      Filter.principal B) id p := by
  let G := comap (fun n : PosProfile C => minDim n.1) atTop ⊓ Filter.principal B
  let N : B → PosProfile C := Subtype.val
  have hN : Tendsto N (comap N G) G := tendsto_comap
  have hMean := polynomial_marginal_of_tails (comap N G) N (p ∘ N) hp hm h hf hE hA
    (fun j => hc _ j.property) (fun ε hε => (profile_average_tendsto P v c f ht ε hε).comp hN)
  apply marginal_modes_of_moments G id p hp hm
    (fun n => polynomial_active_row_integrable hp h hf hm n)
  · intro n
    have hu := measurable_active_average (v := v) hp hm
    obtain ⟨_,_,_,hI⟩ := width_poly_integrable (global_average_width_budget h hf) hu 1
    apply (integrable_norm_iff (hu n).aestronglyMeasurable).1
    simpa only [Real.norm_eq_abs,pow_one,id_eq] using (hI n).1
  · intro r hr
    have hB : B ∈ G := (show G ≤ Filter.principal B from inf_le_right) (Filter.mem_principal.2 Set.Subset.rfl)
    have hMap : Filter.map N (comap N G) = G :=
      map_comap_of_mem (by simpa only [N,Subtype.range_coe] using hB)
    rw [← hMap]
    exact ⟨eventually_map.2 (hMean.1 r hr).1,tendsto_map'_iff.2 (hMean.1 r hr).2⟩

/-- Uniform centre bounds come from the closed parameter box, not the empirical tail estimate. -/
lemma balanced_center_bound {R : ℝ} (hc : CentersContinuous P (ratioBox R) P.balanced c f) :
    ∃ A : ℝ, 0 ≤ A ∧ ∀ n ∈ widthBox R, |P.realLimit (P.balanced (minimumRatios n.1)) c f| ≤ A := by
  obtain ⟨hG,hr,_⟩ := balanced_geometry (C := C) R
  obtain ⟨B,hB⟩ := hG.exists_bound_of_continuousOn hc.2
  refine ⟨|B|,abs_nonneg _,fun n hn => ?_⟩
  simpa only [Real.norm_eq_abs] using (hB _ (hr n hn)).trans (le_abs_self B)

/-- The box bounds the moments of a class envelope independently of any terminal test. -/
lemma balanced_envelope_moments {R : ℝ} (hR : 1 ≤ R)
    (hp : P.jointBorel K) (hg : P.globalPoly K)
    (henv : ∀ q : ℕ, let g := fun x : Row K × Row L => (1 + ‖x.1‖ + ‖x.2‖)^q
      CentersContinuous P (ratioBox R) P.balanced c g ∧ BoxTails P R c g (allDraws M)) :
    EnvelopeMoments P .source c (K := K) (fun n : widthBox (C := C) R => n.val) := by
  let p := fun n : PosProfile C => P.balanced (minimumRatios n.1)
  have hw (n : PosProfile C) (hn : n ∈ widthBox R) :
      1 + (Width n : ℝ) ≤ (1+R) * (minDim n.1 : ℝ)^1 := by
    obtain ⟨i,_,hi⟩ := Finset.exists_mem_eq_sup Finset.univ Finset.univ_nonempty n.1
    have hmin : (1 : ℝ) ≤ minDim n.1 := by exact_mod_cast minDim_pos n.2
    rw [show Width n = n.1 i from hi,pow_one,add_mul,one_mul]
    exact add_le_add hmin (hn i)
  have hE : EnvelopeMoments P .source c (K := K) (fun n : widthBox (C := C) R => n.val) := by
    apply polynomial_envelope_moments (p := p) hp hg (by linarith : 0 ≤ 1 + R) 1 hw
    intro q
    obtain ⟨A,_,hA⟩ := balanced_center_bound (henv q).1
    exact ⟨⟨A,hA⟩,(henv q).2⟩
  exact hE

/-- Polynomial envelope truncation and the same conditional estimate work on a balanced box. -/
lemma balanced_polynomial_modes {R : ℝ}
    (hp : P.jointBorel K) (hm : Measurable (P.classTest c f))
    (hg : P.globalPoly K) (hf : GlobalPoly f)
    (hc : CentersContinuous P (ratioBox R) P.balanced c f)
    (ht : BoxTails P R c f (allDraws M))
    (hE : EnvelopeMoments P .source c (K := K) (fun n : widthBox (C := C) R => n.val)) :
    BalancedModes.{u} P .source c f R := by
  let p := fun n : PosProfile C => P.balanced (minimumRatios n.1)
  obtain ⟨A,hA,hb⟩ := balanced_center_bound hc
  refine ⟨polynomial_marginal_on_box hp hm hg hf hE hA hb ht,?_⟩
  intro n hn hs
  have he : EnvelopeMoments P .source c (K := K) n := by
    intro q t
    obtain ⟨H,hH⟩ := hE q t
    exact ⟨H,fun j => hH ⟨n j,hn j⟩⟩
  intro Ω m μ hμ W hW T hT
  refine polynomial_conditional_of_profile_rates.{u} (v := .source) hp hm hg hf n (p ∘ n)
    he hA (fun j => hb _ (hn j)) ?_ hs μ W hW T hT
  intro ε hε s
  obtain ⟨H,hH,hT⟩ := profile_average_tail P .source c f ht ε hε s
  exact ⟨H,hH,fun j => hT _ (hn j)⟩

end TensorEngine.BorelFeedback.VarDim
