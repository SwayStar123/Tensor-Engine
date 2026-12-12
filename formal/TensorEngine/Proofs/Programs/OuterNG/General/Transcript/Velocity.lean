import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Pairing
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Synthesis
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.VelocityDual
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.VelocityRemainder

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def transcriptPath (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (θ : ℝ)
    (z : MixDraw M V n) : EuclideanSpace ℝ (Fin n × Fin K) :=
  euclideanRows (matMulOutputs P K c (mixDraw θ z))

def transcriptVelocity (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (θ : ℝ)
    (z : MixDraw M V n) : EuclideanSpace ℝ (Fin n × Fin K) :=
  deriv (fun t => transcriptPath P K c t z) θ

lemma path_regular (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) (n : ℕ) (τ : ℝ) :
    MeshRegular (mixLaw E V n) (transcriptPath P K c) (transcriptVelocity P K c) τ := by
  exact stoppedProgramPath_regular P hs c E n τ

/-- Centre only the terms of order zero and one in H, with the e-th mean removed from both terms. -/
lemma truncated_pairing (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) (n : ℕ) (θ L : ℝ) (hb : 0 < Real.cos θ)
    (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K)) (hφ : boundedTest φ) :
    let μ := mixLaw E V n
    let a := Real.sin θ
    let b := Real.cos θ
    (∫ z, ∑ e, (b * z.1.2 e - a * z.2 e) * goodTest P c L φ e (mixDraw θ z) ∂μ) =
      b * ∫ r in (0 : ℝ)..1, ∑ e, ∫ z,
        let u := z.2 e
        let x := a * u
        (u * x^2 * (1 - r) - a * x) *
          iteratedDeriv 2 (meanTest (goodTest P c L φ e) z.1 (a • z.2) b e) (r * x)
        ∂drawLaw E V n := by
  exact truncated_pairing_from_frame P hs c E n θ L hb φ hφ

set_option maxHeartbeats 2400000 in
/-- Bound the cubic term through the projected likelihood; keep all vectors at the same base draw. -/
lemma common_base_synthesis (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) {κ ρ γ ε p : ℝ} (hκ : 0 < κ) (hκ' : κ < 1 / 2)
    (hρ : 0 < ρ) (hγ : 0 < γ) (hgap : ρ + γ < κ) (hε : 0 < ε) (hp : 2 ≤ p)
    {C₀ : ℝ} (hC₀ : 0 < C₀) :
    ∃ C : ℝ, ∀ᶠ n : ℕ in atTop, ∀ θ ∈ Icc 0 (stopAngle κ n), ∀ r ∈ Icc (0 : ℝ) 1,
      ∀ φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K), boundedTest φ →
      let a := Real.sin θ
      let b := Real.cos θ
      let L := C₀ * (n : ℝ)^(-1 + 2 * γ)
      let μ := drawLaw (truncated E ρ) V n
      |∑ e, ∫ z, let u := z.2 e
                 let x := a * u
                 (u * x^2 * (1 - r) - a * x) *
                   iteratedDeriv 2 (meanTest (goodTest P c L φ e) z.1 (a • z.2) b e) (r * x) ∂μ|
        ≤ (ENNReal.ofReal (C * (n : ℝ)^(2 * γ + ε) / b^2) *
          eLpNorm (fun z => φ ((mixDraw θ z).1, matMulOutputs P K c (mixDraw θ z)))
            (ENNReal.ofReal (p / (p - 1))) (mixLaw (truncated E ρ) V n)).toReal := by
  classical
  obtain ⟨B, D, hB, hframe⟩ := transcript_fibre_frame P hs c
  let E' := truncated E ρ
  have hp₂ : 1 ≤ 2*p := by linarith
  obtain ⟨C_f, hF⟩ := uniform_frameSize P hs c E' D hp₂ hε
  choose W hW hWeight using (fun (h : Fin (K+1)) (i : Fin 3) =>
    weightedScore_lp (K := K) (P := P) (c := c) (E := E) (C₀ := C₀) hC₀ hκ' hρ hgap hp₂ h.val i.val)
  let C_hi := fun (h : Fin (K+1)) (i : Fin 3) =>
    B * max C_f 0 * (Real.sqrt M * W h i) * (1+Real.sqrt C₀)^2
  have hC_hi (h : Fin (K+1)) (i : Fin 3) : 0 ≤ C_hi h i := by
    unfold C_hi
    exact mul_nonneg (mul_nonneg (mul_nonneg hB (le_max_right _ _))
      (mul_nonneg (Real.sqrt_nonneg _) (hW h i))) (sq_nonneg _)
  have hAll := eventually_all.2 fun h => eventually_all.2 (hWeight h)
  refine ⟨∑ h, ∑ i, C_hi h i, ?_⟩
  filter_upwards [hF, hAll, eventually_ge_atTop (1 : ℕ)] with n hFn hWn hn
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast zero_lt_one.trans_le hn
  have hn₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn
  obtain ⟨A, hAm, hAf⟩ := hframe n (zero_lt_one.trans_le hn)
  intro θ hθ r hr φ hφ
  dsimp only
  let a := Real.sin θ
  let b := Real.cos θ
  let L := C₀ * (n : ℝ)^(-1+2*γ)
  let μ := mixLaw E' V n
  let Y := mixDraw (M := M) (V := V) (n := n) θ
  let Φ := fun z : MixDraw M V n => φ ((Y z).1, matMulOutputs P K c (Y z))
  let g := fun z : MixDraw M V n => (frameSize P K c (Y z))^D
  let w := fun (h : Fin (K+1)) (i : Fin 3) (e : Idx M n) => weightedScore (K := K) P c L θ r h.val i.val e
  let X := fun (h : Fin (K+1)) (i : Fin 3) (z : MixDraw M V n) =>
    ∑ e, w h i e z • A (Y z) h e
  let f := fun z : MixDraw M V n => ∑ h, ∑ i, X h i z
  let σ := Real.sqrt L / b
  let Cg := max C_f 0 * (n : ℝ)^ε
  let R := (n : ℝ)^(2*γ) / b^2
  have hb : 0 < b := (Real.rpow_pos_of_pos hn₀ _).trans_le (stopAngle_cos_lower hn hκ' hθ)
  have hb₁ : b ≤ 1 := Real.cos_le_one _
  have hσ : 0 ≤ σ := div_nonneg (Real.sqrt_nonneg _) hb.le
  have hCg : 0 ≤ Cg := by dsimp [Cg]; positivity
  have hR : 0 ≤ R := by dsimp [R]; positivity
  have hY : Measurable Y := (mixDraw_law E' (fun _ => θ) V n).measurable
  let point := fun z : MixDraw _ _ _ => ((Y z).1, matMulOutputs P K c (Y z))
  have hM : Measurable point := (measurable_fst.prodMk (measurable_matMulOutputs P K c n)).comp hY
  have hΦ : Measurable Φ := hφ.1.comp hM
  have hg : Measurable g := (((measurable_Lambda P K c n).add measurable_fst.norm).comp hY).pow_const D
  have hw (h : Fin (K+1)) (i : Fin 3) (e : Idx _ n) : Measurable (w h i e) :=
    measurable_weightedScore (K := K) P c L θ r h.val i.val e
  have hXm (h : Fin (K+1)) (i : Fin 3) : Measurable (X h i) :=
    Finset.measurable_sum _ (fun e _ => (hw h i e).smul ((hAm h e).comp hY))
  have hm : Measurable f := Finset.measurable_sum _ fun h _ => Finset.measurable_sum _ fun i _ => hXm h i
  have hg_b : eLpNorm g (ENNReal.ofReal (2*p)) μ ≤ ENNReal.ofReal Cg :=
    (hFn θ).trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left C_f 0) (by positivity)))
  have hw_b (h : Fin (K+1)) (i : Fin 3) (e : Idx _ n) :
      eLpNorm (w h i e) (ENNReal.ofReal (2*p)) μ ≤ ENNReal.ofReal (W h i * σ^(2-i.val)) :=
    hWn h i θ hθ r hr e
  have hFrame (z : MixDraw _ _ _) (h : Fin (K+1)) (i : Fin 3) :
      ‖X h i z‖ ≤ (B * (n : ℝ)^(-(h.val : ℝ)/2)) *
        (g z * Real.sqrt (∑ e, (w h i e z)^2)) := by
    have hh := ((hAf (Y z)).2 h).1 (fun e => w h i e z)
    unfold X g
    simp only [dotProduct, pow_two] at hh ⊢
    convert hh using 1 <;> ring
  have hcard := sqrt_card_entries M n
  have hX (h : Fin (K+1)) (i : Fin 3) :
      eLpNorm (X h i) (ENNReal.ofReal p) μ ≤ ENNReal.ofReal (C_hi h i * (n : ℝ)^ε * R) := by
    by_cases hi : i.val ≤ h.val
    · have hL : 0 ≤ L := mul_nonneg hC₀.le (by positivity)
      have hs : 0 ≤ B * (n : ℝ)^(-(h.val : ℝ)/2) := by positivity
      have hw₀ : 0 ≤ W h i * σ^(2-i.val) := mul_nonneg (hW h i) (pow_nonneg hσ _)
      have hraw := eLpNorm_frame_synthesis_le μ (by linarith : 1 ≤ p) (hw h i)
        (fun e => (hAm h e).comp hY) hg hs hCg hw₀ (fun z => hFrame z h i) hg_b (hw_b h i)
      refine hraw.trans (ENNReal.ofReal_le_ofReal ?_)
      have hσ' : σ = Real.sqrt C₀ * ((n : ℝ)^(-(1/2 : ℝ)+γ)/b) := by
        unfold σ L
        rw [sqrt_stopLeverage hC₀.le, mul_div_assoc]
      have hi₂ : i.val ≤ 2 := Nat.le_of_lt_succ i.isLt
      have hroot : (Real.sqrt C₀)^(2-i.val) ≤ (1+Real.sqrt C₀)^2 :=
        (pow_le_pow_left₀ (Real.sqrt_nonneg _) (by linarith [Real.sqrt_nonneg C₀]) _).trans
          (pow_le_pow_right₀ (le_add_of_nonneg_right (Real.sqrt_nonneg C₀)) (Nat.sub_le _ _))
      rw [hcard, hσ', mul_pow]
      unfold Cg C_hi R
      have hh := synthesis_power_bound hn₁ hb hb₁ hγ.le hi hi₂
      calc
        _ = (B * max C_f 0 * (Real.sqrt M * W h i) * (Real.sqrt C₀)^(2-i.val)) * (n : ℝ)^ε *
            ((n : ℝ)^(-(h.val : ℝ)/2) * ((n : ℝ)^(-(1/2 : ℝ)+γ)/b)^(2-i.val) * n) := by ring
        _ ≤ (B * max C_f 0 * (Real.sqrt M * W h i) * (1+Real.sqrt C₀)^2) * (n : ℝ)^ε *
            ((n : ℝ)^(2*γ) / b^2) := by
          have hbase : 0 ≤ B * max C_f 0 * (Real.sqrt M * W h i) :=
            mul_nonneg (mul_nonneg hB (le_max_right _ _))
              (mul_nonneg (Real.sqrt_nonneg _) (hW h i))
          exact mul_le_mul
            (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hroot hbase)
              (Real.rpow_nonneg hn₀.le _)) hh (by positivity)
            (mul_nonneg (hC_hi h i) (Real.rpow_nonneg hn₀.le _))
    · have hzero (e : Idx M n) (z : MixDraw M V n) : w h i e z = 0 := by
        simp [w, weightedScore, taylorWeight, Nat.descFactorial_eq_zero_iff_lt.mpr (lt_of_not_ge hi)]
      rw [show X h i = fun _ => 0 by
        funext z
        simp [X, hzero], eLpNorm_fun_zero]
      exact bot_le
  let Ctotal := ∑ h : Fin (K+1), ∑ i : Fin 3, C_hi h i
  have hnorm : eLpNorm f (ENNReal.ofReal p) μ ≤ ENNReal.ofReal (Ctotal * (n : ℝ)^ε * R) := by
    rw [show f = ∑ h : Fin (K+1), ∑ i : Fin 3, X h i by
      funext z
      simp only [f, Finset.sum_apply]]
    have hp₁ : 1 ≤ ENNReal.ofReal p := ENNReal.one_le_ofReal.2 (by linarith)
    refine (eLpNorm_sum_le hp₁).trans ?_
    calc
      _ ≤ ∑ h : Fin (K+1), ∑ i : Fin 3, ENNReal.ofReal (C_hi h i * (n : ℝ)^ε * R) :=
        Finset.sum_le_sum fun h _ => (eLpNorm_sum_le hp₁).trans
          (Finset.sum_le_sum fun i _ => hX h i)
      _ = _ := by
        let U := fun (h : Fin (K+1)) (i : Fin 3) => C_hi h i * (n : ℝ)^ε * R
        have hU (h : Fin (K+1)) (i : Fin 3) : 0 ≤ U h i :=
          mul_nonneg (mul_nonneg (hC_hi h i) (Real.rpow_nonneg hn₀.le _)) hR
        have hsum (h : Fin (K+1)) : (∑ i : Fin 3, ENNReal.ofReal (U h i)) =
            ENNReal.ofReal (∑ i : Fin 3, U h i) :=
          (ENNReal.ofReal_sum_of_nonneg (fun i _ => hU h i)).symm
        change (∑ h : Fin (K+1), ∑ i : Fin 3, ENNReal.ofReal (U h i)) = _
        simp_rw [hsum]
        rw [← ENNReal.ofReal_sum_of_nonneg (fun h _ => Finset.sum_nonneg fun i _ => hU h i)]
        congr 1
        simp only [U, Ctotal, Finset.sum_mul]
  have h2 : ENNReal.ofReal (2*p) = 2 * ENNReal.ofReal p := by
    rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]
  letI : ENNReal.HolderTriple (2 * ENNReal.ofReal p) (2 * ENNReal.ofReal p) (ENNReal.ofReal p) := ⟨by
    rw [ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), ← add_mul,
      ENNReal.inv_two_add_inv_two, one_mul]⟩
  have hgLp : MemLp g (2*ENNReal.ofReal p) μ :=
    h2 ▸ hg_b.trans_lt ENNReal.ofReal_lt_top
  obtain ⟨Cφ, hCφ⟩ := hφ.2
  have hI (e : Idx M n) (h : Fin (K+1)) (i : Fin 3) :
      Integrable (fun z => w h i e z * ⟪Φ z, A (Y z) h e⟫) μ := by
    let Q := fun z => |w h i e z|
    have hW' : MemLp (w h i e) (2 * ENNReal.ofReal p) μ :=
      h2 ▸ (hw_b h i e).trans_lt ENNReal.ofReal_lt_top
    have hQ : MemLp Q (2*ENNReal.ofReal p) μ := by simpa only [Real.norm_eq_abs] using hW'.norm
    have hint := (hgLp.mul hQ).integrable (ENNReal.one_le_ofReal.2 (by linarith : 1 ≤ p))
    let Lcol := |Cφ| * B * (n : ℝ)^(-((h.val : ℝ)+1)/2)
    refine (hint.const_mul Lcol).mono' ((hw h i e).mul (hΦ.inner ((hAm h e).comp hY))).aestronglyMeasurable ?_
    refine ae_of_all _ fun z => ?_
    have hcol := ((hAf (Y z)).2 h).2 e
    rw [Real.norm_eq_abs, abs_mul]
    calc
      _ ≤ |w h i e z| * (‖Φ z‖ * ‖A (Y z) h e‖) :=
        mul_le_mul_of_nonneg_left (abs_real_inner_le_norm _ _) (abs_nonneg _)
      _ ≤ |w h i e z| * (|Cφ| * (B * g z * (n : ℝ)^(-((h.val : ℝ)+1)/2))) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul ((hCφ _).trans (le_abs_self _)) hcol (norm_nonneg _) (abs_nonneg _))
          (abs_nonneg _)
      _ = _ := by
        unfold Lcol Q
        simp only [Pi.mul_apply]
        ring
  have hbridge := common_base_pairing_eq P c E' L θ r hb φ hφ A hAm
    ⟨B,D,hAf⟩ hI
  rw [hbridge]
  let q := p/(p-1)
  have hconj : q.HolderConjugate p :=
    (Real.HolderConjugate.conjExponent (p := p) (by linarith)).symm
  have hΦLp : MemLp Φ (ENNReal.ofReal q) μ :=
    MemLp.of_bound hΦ.aestronglyMeasurable Cφ (ae_of_all _ fun z => hCφ _)
  have hLp : MemLp f (ENNReal.ofReal p) μ :=
    hnorm.trans_lt ENNReal.ofReal_lt_top
  refine (abs_integral_inner_le_eLpNorm hconj hΦLp hLp).trans ?_
  apply ENNReal.toReal_mono
  · exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top hΦLp.eLpNorm_ne_top
  · rw [mul_comm (ENNReal.ofReal _)]
    refine mul_le_mul' le_rfl (hnorm.trans_eq ?_)
    unfold R
    rw [← mul_div_assoc, mul_assoc Ctotal, ← Real.rpow_add hn₀]
    congr 2
    unfold Ctotal
    ring

set_option maxHeartbeats 2400000 in
/-- Uniform Euclidean projected speed, only up to the cut b ≥ n^(−1/2+κ). -/
lemma stopped_velocity (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (hnd : NonDegenerateKets P K c) (E : EntryLaws M) {κ ρ γ ε p : ℝ}
    (hκ : 0 < κ) (hκ' : κ < 1 / 2) (hρ : 0 < ρ) (hγ : 0 < γ) (hgap : ρ + γ < κ)
    (hε : 0 < ε) (hp : 2 ≤ p) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n : ℕ in atTop, ∀ θ ∈ Icc 0 (stopAngle κ n),
      let b := Real.cos θ
      (n : ℝ)^(-(1 / 2 : ℝ) + κ) ≤ b ∧
        eLpNorm (markedMean (mixLaw (truncated E ρ) V n) (fun z => z.1.1)
          (transcriptPath P K c θ) (transcriptVelocity P K c θ)) (ENNReal.ofReal p)
          (mixLaw (truncated E ρ) V n) ≤ ENNReal.ofReal (C * (1 + (n : ℝ)^(2 * γ + ε) / b)) := by
  obtain ⟨C₀, hC₀, hLev⟩ := uniform_leverage P hs c hnd (truncated E ρ) hγ
  obtain ⟨C_g, hg⟩ := common_base_synthesis P hs c E hκ hκ' hρ hγ hgap hε hp hC₀
  let E' := truncated E ρ
  have hpRaw : 2 ≤ 2*p := by linarith
  obtain ⟨C_v, hC_v, hRaw⟩ := raw_velocity_lp P hs E' c hpRaw hε
  let α := (2*p)*(1+ε)
  obtain ⟨C_B, hBad⟩ := hLev α
  let Cbad := C_v * (max C_B 0)^(1/(2*p))
  let C := max C_g 0 + Cbad
  have hCbad : 0 ≤ Cbad := mul_nonneg hC_v (Real.rpow_nonneg (le_max_right _ _) _)
  have hC : 0 ≤ C := add_nonneg (le_max_right _ _) hCbad
  refine ⟨C, hC, ?_⟩
  filter_upwards [hg, hRaw, hBad, eventually_ge_atTop (1 : ℕ)] with n hgn hVn hBn hn θ hθ
  dsimp only
  refine ⟨stopAngle_cos_lower hn hκ' hθ, ?_⟩
  let a := Real.sin θ
  let b := Real.cos θ
  let L := C₀*(n : ℝ)^(-1+2*γ)
  let μ := mixLaw E' V n
  let Y := mixDraw (M := M) (V := V) (n := n) θ
  let point := fun z : MixDraw M V n => ((Y z).1, matMulOutputs P K c (Y z))
  let Z := fun z : MixDraw M V n => (z.1.1, transcriptPath P K c θ z)
  let μm := μ.map Z
  let v := transcriptVelocity P K c θ (n := n)
  let m := fun s => ∫ u, u ∂condDistrib v Z μ s
  let good := point ⁻¹' goodLeverage P c L
  let bad := goodᶜ
  let vb := bad.indicator v
  let vg := good.indicator v
  let q := p/(p-1)
  let R := (n : ℝ)^(2*γ+ε)/b
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast zero_lt_one.trans_le hn
  have hb : 0 < b := (Real.rpow_pos_of_pos hn₀ _).trans_le (stopAngle_cos_lower hn hκ' hθ)
  have hp₀ : 0 < p := by linarith
  have hR : 0 ≤ R := by dsimp [R]; positivity
  have hY : Measurable Y := (mixDraw_law E' (fun _ => θ) V n).measurable
  have hpnt : Measurable point := (measurable_fst.prodMk (measurable_matMulOutputs P K c n)).comp hY
  have hgood : MeasurableSet good := hpnt (measurableSet_goodLeverage P c n K L)
  have hbad := hgood.compl
  have hReg := path_regular P hs c E' n (stopAngle κ n)
  have hv : Measurable v := hReg.measurable_v θ
  have hZ : Measurable Z := measurable_fst.fst.prodMk (hReg.measurable_X θ)
  have : IsProbabilityMeasure μm := (Measure.isProbabilityMeasure_map_iff hZ.aemeasurable).2 inferInstance
  have hM : Measurable m := (stronglyMeasurable_id.integral_kernel (κ := condDistrib v Z μ)).measurable
  have hV : eLpNorm v (ENNReal.ofReal (2*p)) μ ≤ ENNReal.ofReal (C_v * (n : ℝ)^(1+ε)) := hVn θ
  have hV₂ : MemLp v 2 μ := by
    refine (show MemLp v (ENNReal.ofReal (2*p)) μ from
      hV.trans_lt ENNReal.ofReal_lt_top).mono_exponent ?_
    rw [← ENNReal.ofReal_ofNat]
    exact ENNReal.ofReal_le_ofReal (by linarith)
  have hBN : μ bad ≤ ENNReal.ofReal (max C_B 0 * (n : ℝ)^(-α)) :=
    (hBn θ).trans (ENNReal.ofReal_le_ofReal
      (mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity)))
  have hVB : eLpNorm vb (ENNReal.ofReal p) μ ≤ ENNReal.ofReal Cbad := by
    refine (eLpNorm_indicator_half_order hp₀ hv.aestronglyMeasurable hbad).trans ?_
    refine (mul_le_mul' hV (ENNReal.rpow_le_rpow hBN (by positivity))).trans_eq ?_
    have hQ : 0 ≤ max C_B 0 * (n : ℝ)^(-α) := by positivity
    rw [ENNReal.ofReal_rpow_of_nonneg hQ (by positivity),
      Real.mul_rpow (le_max_right _ _) (Real.rpow_nonneg hn₀.le _),
      ← Real.rpow_mul hn₀.le]
    rw [show -α*(1/(2*p)) = -(1+ε) by dsimp [α]; field_simp]
    rw [← ENNReal.ofReal_mul (mul_nonneg hC_v (Real.rpow_nonneg hn₀.le _))]
    unfold Cbad
    congr 1
    rw [show C_v*(n : ℝ)^(1+ε)*((max C_B 0)^(1/(2*p))*(n : ℝ)^(-(1+ε))) =
      (C_v*(max C_B 0)^(1/(2*p))) * ((n : ℝ)^(1+ε)*(n : ℝ)^(-(1+ε))) by ring]
    rw [← Real.rpow_add hn₀, add_neg_cancel, Real.rpow_zero, mul_one]
  have hVBp : MemLp vb (ENNReal.ofReal p) μ := hVB.trans_lt ENNReal.ofReal_lt_top
  change eLpNorm (m ∘ Z) (ENNReal.ofReal p) μ ≤ _
  rw [← eLpNorm_map_measure hM.aestronglyMeasurable hZ.aemeasurable]
  apply eLpNorm_le_of_bounded_inner μm hM (by linarith : 1 < p) (mul_nonneg hC (by positivity))
  intro ψ hψ hψb
  obtain ⟨Dψ, hDψ⟩ := hψb
  let Ψ := ψ ∘ Z
  let φ := fun s : Inputs V n × Rows n K => ψ (s.1, euclideanRows s.2)
  have hEu : Measurable (euclideanRows : Rows n K → EuclideanSpace ℝ (Fin n × Fin K)) :=
    (PiLp.continuous_toLp 2 _).measurable.comp (measurable_pi_iff.2 fun ij =>
      (measurable_pi_apply ij.2).comp (measurable_pi_apply ij.1))
  have hφ : boundedTest φ := ⟨hψ.comp (measurable_fst.prodMk (hEu.comp measurable_snd)),
    Dψ, fun s => hDψ _⟩
  have hΨ : Measurable Ψ := hψ.comp hZ
  have hΨp : MemLp Ψ (ENNReal.ofReal q) μ :=
    MemLp.of_bound hΨ.aestronglyMeasurable Dψ (ae_of_all _ fun z => hDψ (Z z))
  have hΨ₂ : MemLp Ψ 2 μ :=
    MemLp.of_bound hΨ.aestronglyMeasurable Dψ (ae_of_all _ fun z => hDψ (Z z))
  have hconj : q.HolderConjugate p := (Real.HolderConjugate.conjExponent (p := p) (by linarith)).symm
  have hΦnorm : eLpNorm Ψ (ENNReal.ofReal q) μ = eLpNorm ψ (ENNReal.ofReal q) μm :=
    (eLpNorm_map_measure hψ.aestronglyMeasurable hZ.aemeasurable).symm
  rw [← hΦnorm, integral_inner_distribution_mean μ hZ hV₂ hψ hDψ]
  have hSplit : v = vg + vb := by
    funext z
    by_cases hz : z ∈ good <;> simp [vg,vb,bad,hz]
  have hi_test (u : MixDraw M V n → EuclideanSpace ℝ (Fin n × Fin K)) (hu : MemLp u 2 μ) :
      Integrable (fun z => ⟪Ψ z, u z⟫) μ := by
    refine (L2.integrable_inner (hΨ₂.toLp Ψ) (hu.toLp u)).congr ?_
    filter_upwards [hΨ₂.coeFn_toLp, hu.coeFn_toLp] with z h₁ h₂
    rw [h₁, h₂]
  have hiG := hi_test vg (hV₂.indicator hgood)
  have hiB := hi_test vb (hV₂.indicator hbad)
  have hSum : (∫ z, ⟪Ψ z,v z⟫ ∂μ) =
      (∫ z, ⟪Ψ z,vg z⟫ ∂μ) + (∫ z, ⟪Ψ z,vb z⟫ ∂μ) := by
    simp only [hSplit, Pi.add_apply, inner_add_right]
    exact integral_add hiG hiB
  have habsB : |∫ z, ⟪Ψ z,vb z⟫ ∂μ| ≤ Cbad * (eLpNorm Ψ (ENNReal.ofReal q) μ).toReal := by
    refine (abs_integral_inner_le_eLpNorm hconj hΨp hVBp).trans ?_
    have hh := ENNReal.toReal_mono (ENNReal.mul_ne_top hΨp.eLpNorm_ne_top ENNReal.ofReal_ne_top)
      (mul_le_mul' le_rfl hVB)
    simpa only [ENNReal.toReal_mul, ENNReal.toReal_ofReal hCbad, mul_comm _ Cbad] using hh
  let F := fun r : ℝ => ∑ e : Idx M n, ∫ z,
    let u := z.2 e
    let x := a*u
    (u*x^2*(1-r)-a*x) * iteratedDeriv 2
      (meanTest (goodTest P c L φ e) z.1 (a • z.2) b e) (r*x) ∂drawLaw E' V n
  have heqG : (∫ z, ⟪Ψ z,vg z⟫ ∂μ) = b * ∫ r in (0 : ℝ)..1, F r := by
    refine Eq.trans ?_ (truncated_pairing P hs c E' n θ L hb φ hφ)
    apply integral_congr_ae
    refine ae_of_all _ fun z => ?_
    have hΨz : Ψ z = φ (point z) := rfl
    change ⟪Ψ z, vg z⟫ = _
    rw [hΨz]
    by_cases hz : z ∈ good
    · have hz' : point z ∈ goodLeverage P c L := hz
      change ⟪φ (point z), good.indicator v z⟫ = _
      rw [Set.indicator_of_mem hz]
      change ⟪φ (point z), deriv (fun t => euclideanRows (matMulOutputs P K c (mixDraw t z))) θ⟫ = _
      rw [stoppedProgramVelocity_coordinate_sum P hs c θ z]
      have hw (e : Idx M n) :
          goodTest P c L φ e (mixDraw θ z) =
            ⟪φ (point z), transcriptTangent P K c (mixDraw θ z) e⟫ := by
        change (goodLeverage P c L).indicator
          (fun _ => ⟪φ (point z), transcriptTangent P K c (mixDraw θ z) e⟫) (point z) = _
        exact Set.indicator_of_mem hz' _
      simp only [inner_sum, real_inner_smul_right, hw]
    · have hz' : point z ∉ goodLeverage P c L := hz
      change ⟪φ (point z), good.indicator v z⟫ = _
      rw [Set.indicator_of_notMem hz, inner_zero_right]
      have hw (e : Idx M n) : goodTest P c L φ e (mixDraw θ z) = 0 := by
        change (goodLeverage P c L).indicator
          (fun _ => ⟪φ (point z), transcriptTangent P K c (mixDraw θ z) e⟫) (point z) = 0
        exact Set.indicator_of_notMem hz' _
      simp only [hw, mul_zero, Finset.sum_const_zero]
  let Cg := max C_g 0
  let K_g := Cg*(n : ℝ)^(2*γ+ε)/b^2
  have hKg : 0 ≤ K_g := by dsimp [K_g,Cg]; positivity
  have hFg (r : ℝ) (hr : r ∈ Icc 0 1) :
      |F r| ≤ K_g * (eLpNorm Ψ (ENNReal.ofReal q) μ).toReal := by
    refine (hgn θ hθ r hr φ hφ).trans ?_
    have hfun : (fun z : MixDraw M V n =>
        φ ((mixDraw θ z).1, matMulOutputs P K c (mixDraw θ z))) = Ψ := rfl
    rw [hfun]
    change (ENNReal.ofReal (C_g*(n : ℝ)^(2*γ+ε)/b^2) *
      eLpNorm Ψ (ENNReal.ofReal q) μ).toReal ≤ _
    have hcoeff : ENNReal.ofReal (C_g*(n : ℝ)^(2*γ+ε)/b^2) ≤ ENNReal.ofReal K_g :=
      ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right
        (le_max_left _ _) (Real.rpow_nonneg hn₀.le _)) (sq_nonneg _))
    have hh := ENNReal.toReal_mono (ENNReal.mul_ne_top ENNReal.ofReal_ne_top hΨp.eLpNorm_ne_top)
      (mul_le_mul' hcoeff (le_rfl (a := eLpNorm Ψ (ENNReal.ofReal q) μ)))
    simpa only [ENNReal.toReal_mul, ENNReal.toReal_ofReal hKg] using hh
  have habsG : |∫ z, ⟪Ψ z,vg z⟫ ∂μ| ≤ Cg*R*(eLpNorm Ψ (ENNReal.ofReal q) μ).toReal := by
    rw [heqG, abs_mul, abs_of_pos hb]
    have hh : |∫ r in (0 : ℝ)..1, F r| ≤ K_g * (eLpNorm Ψ (ENNReal.ofReal q) μ).toReal := by
      by_cases hi : IntervalIntegrable F volume 0 1
      · refine (intervalIntegral.abs_integral_le_integral_abs (by norm_num : (0 : ℝ) ≤ 1)).trans ?_
        exact (intervalIntegral.integral_mono_on (by norm_num : (0 : ℝ) ≤ 1)
          hi.abs intervalIntegrable_const hFg).trans_eq (by simp)
      · rw [intervalIntegral.integral_undef hi, abs_zero]
        positivity
    refine (mul_le_mul_of_nonneg_left hh hb.le).trans_eq ?_
    unfold R K_g
    field_simp [hb.ne']
  change |∫ z, ⟪Ψ z,v z⟫ ∂μ| ≤ C * (1+R) * (eLpNorm Ψ (ENNReal.ofReal q) μ).toReal
  rw [hSum]
  refine (abs_add_le _ _).trans ((add_le_add habsG habsB).trans ?_)
  rw [← add_mul]
  apply mul_le_mul_of_nonneg_right _ ENNReal.toReal_nonneg
  change Cg*R+Cbad ≤ (Cg+Cbad)*(1+R)
  nlinarith [mul_nonneg (show 0 ≤ Cg from le_max_right _ _) hR, mul_nonneg hCbad hR,
    show 0 ≤ Cg from le_max_right _ _]

end TensorEngine.Programs.OuterNG.Transcript
