/- The law component's moment facts: a Gaussian scale mixture's second and fourth moments from its mixing law, the
   entry fourth moment bounding the mean square's (`ms_sq_of_m4`), and the effective one `Cert.m4e` sound from a
   certificate's law facts and upper constant. -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.AbsInt.Net
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Limits.Gaussian

namespace TensorEngine.AbsInt

open Rules MeasureTheory ProbabilityTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- `E_{N(0,v)} ofReal(g²) = ofReal(E_{N(0,v)} g²)` for `g²` integrable. -/
theorem lintegral_sq_gauss {g : ℝ → ℝ} {v : NNReal} (hg : Integrable (fun z => g z ^ 2) (gaussianReal 0 v)) :
    ∫⁻ z, ENNReal.ofReal (g z ^ 2) ∂gaussianReal 0 v = ENNReal.ofReal (∫ z, g z ^ 2 ∂gaussianReal 0 v) :=
  (ofReal_integral_eq_lintegral_ofReal hg (Filter.Eventually.of_forall fun _ => sq_nonneg _)).symm

/-- A Gaussian mixture's second moment is its mixing law's mean. -/
theorem lintegral_sq_gaussMix (ρ : Measure NNReal) :
    ∫⁻ z, ENNReal.ofReal (z ^ 2) ∂gaussMix ρ = ∫⁻ v, ENNReal.ofReal v ∂ρ := by
  have hmz : Measurable fun z : ℝ => ENNReal.ofReal (z ^ 2) := (measurable_id.pow_const 2).ennreal_ofReal
  rw [gaussMix, Measure.lintegral_bind measurable_gaussianReal_var.aemeasurable hmz.aemeasurable]
  refine lintegral_congr fun v => ?_
  have hsq : Integrable (fun z : ℝ => z ^ 2) (gaussianReal 0 v) :=
    (memLp_id_gaussianReal (μ := 0) (v := v) 2).integrable_sq
  rw [lintegral_sq_gauss hsq]
  simpa using congrArg ENNReal.ofReal (integral_sq_gaussianReal_zero v)

/-- A Gaussian mixture's fourth moment is three times its mixing law's second (`E Z⁴ = 3 v²`). -/
theorem lintegral_four_gaussMix (ρ : Measure NNReal) :
    ∫⁻ z, ENNReal.ofReal (z ^ 4) ∂gaussMix ρ = ∫⁻ v, ENNReal.ofReal (3 * (v : ℝ) ^ 2) ∂ρ := by
  have hmz : Measurable fun z : ℝ => ENNReal.ofReal (z ^ 4) := (measurable_id.pow_const 4).ennreal_ofReal
  rw [gaussMix, Measure.lintegral_bind measurable_gaussianReal_var.aemeasurable hmz.aemeasurable]
  refine lintegral_congr fun v => ?_
  have h4 : Integrable (fun z : ℝ => z ^ 4) (gaussianReal 0 v) :=
    (Limits.integrable_abs_pow_gaussian 4 v).congr (Filter.Eventually.of_forall fun z => Even.pow_abs ⟨2, rfl⟩ z)
  rw [← ofReal_integral_eq_lintegral_ofReal h4 (Filter.Eventually.of_forall fun z => by positivity),
    Limits.integral_pow_four_gaussianReal]

/-- On a Gaussian mixture whose mixing law has finite mean and `MixRatio a`: `z⁴` is integrable with
    `E z⁴ ≤ 3 a E z²`. -/
theorem gaussMix_four {ρ : Measure NNReal} {a : ℝ} (ha : 0 ≤ a) (hfin : ∫⁻ v, ENNReal.ofReal v ∂ρ ≠ ⊤)
    (hmix : MixRatio a ρ) :
    Integrable (fun z : ℝ => z ^ 4) (gaussMix ρ) ∧ ∫ z, z ^ 4 ∂gaussMix ρ ≤ 3 * a * ∫ z, z ^ 2 ∂gaussMix ρ := by
  have hmz : Measurable fun z : ℝ => ENNReal.ofReal (z ^ 4) := (measurable_id.pow_const 4).ennreal_ofReal
  have hle : ∫⁻ z, ENNReal.ofReal (z ^ 4) ∂gaussMix ρ ≤
      ENNReal.ofReal (3 * a) * ∫⁻ z, ENNReal.ofReal (z ^ 2) ∂gaussMix ρ := by
    have h3 : ∫⁻ v, ENNReal.ofReal (3 * (v : ℝ) ^ 2) ∂ρ = ENNReal.ofReal 3 * ∫⁻ v, ENNReal.ofReal ((v : ℝ) ^ 2) ∂ρ := by
      rw [← lintegral_const_mul _ (measurable_coe_nnreal_real.pow_const 2).ennreal_ofReal]
      exact lintegral_congr fun v => ENNReal.ofReal_mul (by norm_num)
    rw [lintegral_four_gaussMix, h3, lintegral_sq_gaussMix, ENNReal.ofReal_mul (by norm_num), mul_assoc]
    gcongr
    exact hmix
  have hfin' : ENNReal.ofReal (3 * a) * ∫⁻ z, ENNReal.ofReal (z ^ 2) ∂gaussMix ρ ≠ ⊤ := by
    rw [lintegral_sq_gaussMix]
    exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top hfin
  have hi : Integrable (fun z : ℝ => z ^ 4) (gaussMix ρ) :=
    (integrable_toReal_of_lintegral_ne_top hmz.aemeasurable (ne_top_of_le_ne_top hfin' hle)).congr
      (Filter.Eventually.of_forall fun z => ENNReal.toReal_ofReal (by positivity))
  refine ⟨hi, ?_⟩
  rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun z => by positivity)
      hi.aestronglyMeasurable,
    integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun z => sq_nonneg z)
      (measurable_id.pow_const 2).aestronglyMeasurable]
  refine (ENNReal.toReal_mono hfin' hle).trans_eq ?_
  rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (by positivity)]

/-- On entries of laws `γ i`, an entrywise map's mean square is integrable, with expectation the average of
    `E_{γ i} g²`. -/
theorem ms_comp_laws {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ} {γ : ℕ → Measure ℝ} {g : ℝ → ℝ}
    (hlaw : ∀ i < d, HasLaw (fun ω => x ω i) (γ i) μ) (hg : ∀ i < d, Integrable (fun z => g z ^ 2) (γ i)) :
    Integrable (fun ω => ms d fun i => g (x ω i)) μ ∧
      ∫ ω, ms d (fun i => g (x ω i)) ∂μ = (∑ i ∈ Finset.range d, ∫ z, g z ^ 2 ∂γ i) / d := by
  have hint : ∀ i ∈ Finset.range d, Integrable (fun ω => g (x ω i) ^ 2) μ := fun i hi =>
    (hlaw i (Finset.mem_range.mp hi)).integrable_comp (hg i (Finset.mem_range.mp hi))
  have heq : ∀ i ∈ Finset.range d, ∫ ω, g (x ω i) ^ 2 ∂μ = ∫ z, g z ^ 2 ∂γ i := fun i hi =>
    (hlaw i (Finset.mem_range.mp hi)).integral_comp (hg i (Finset.mem_range.mp hi)).aestronglyMeasurable
  refine ⟨(integrable_finsetSum _ hint).div_const _, ?_⟩
  simp only [ms]
  rw [integral_div, integral_finsetSum _ hint, Finset.sum_congr rfl heq]

/-- An integrable mean square makes each of its entries' squares integrable under the entry's law. -/
theorem sq_integrable_of_ms {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ} (hms : Integrable (fun ω => ms d (x ω)) μ)
    {γ : Measure ℝ} {i : ℕ} (hi : i < d) (hlaw : HasLaw (fun ω => x ω i) γ μ) :
    Integrable (fun z : ℝ => z ^ 2) γ := by
  have hd : (0 : ℝ) < d := Nat.cast_pos.mpr (Nat.zero_lt_of_lt hi)
  have hx : Integrable (fun ω => x ω i ^ 2) μ := (hms.const_mul d).mono'
    (hlaw.aemeasurable.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), ms, mul_div_cancel₀ _ hd.ne']
      exact Finset.single_le_sum (f := fun j => x ω j ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_range.mpr hi))
  rw [← hlaw.map_eq]
  exact (integrable_map_measure (by rw [hlaw.map_eq]; exact (measurable_id.pow_const 2).aestronglyMeasurable)
    hlaw.aemeasurable).mpr hx

/-- Squared entries of a tensor with an integrable mean square are integrable. -/
theorem memLp_of_ms {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ} (hms : Integrable (fun ω => ms d (x ω)) μ) {j : ℕ}
    (hj : j < d) (hm : AEStronglyMeasurable (fun ω => x ω j) μ) : MemLp (fun ω => x ω j) 2 μ := by
  have hd : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  refine (memLp_two_iff_integrable_sq hm).mpr ((hms.const_mul d).mono' (hm.pow 2)
    (Filter.Eventually.of_forall fun ω => ?_))
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), ms, mul_div_cancel₀ _ hd]
  exact Finset.single_le_sum (f := fun j => x ω j ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_range.mpr hj)

/-- `ms(x)² ≤ ms4(x)` (Cauchy–Schwarz). -/
theorem ms_sq_le (d : ℕ) (x : ℕ → ℝ) : ms d x ^ 2 ≤ ms4 d x := by
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simp [ms, ms4]
  have hd' : (0 : ℝ) < d := Nat.cast_pos.mpr hd
  have h := sq_sum_le_card_mul_sum_sq (s := Finset.range d) (f := fun i => x i ^ 2)
  have h4 : ∀ i, (x i ^ 2) ^ 2 = x i ^ 4 := fun i => by ring
  simp only [Finset.card_range, h4] at h
  rw [ms, ms4, div_pow, div_le_div_iff₀ (by positivity) hd']
  calc (∑ i ∈ Finset.range d, x i ^ 2) ^ 2 * d ≤ (d * ∑ i ∈ Finset.range d, x i ^ 4) * d := by gcongr
    _ = _ := by ring

/-- An entry fourth moment bound bounds the mean square's: on measurable entries with `ms4` integrable of
    expectation at most `B`, `ms²` is integrable of expectation at most `B` (`ms_sq_le`). -/
theorem ms_sq_of_m4 {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ} (hm : Measurable fun ω (j : Fin d) => x ω j) {B : ℝ}
    (hi : Integrable (fun ω => ms4 d (x ω)) μ) (hle : ∫ ω, ms4 d (x ω) ∂μ ≤ B) :
    Integrable (fun ω => ms d (x ω) ^ 2) μ ∧ ∫ ω, ms d (x ω) ^ 2 ∂μ ≤ B := by
  have hI : Integrable (fun ω => ms d (x ω) ^ 2) μ := hi.mono' ((measurable_ms hm).pow_const 2).aestronglyMeasurable
    (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact ms_sq_le d (x ω))
  exact ⟨hI, (integral_mono hI hi fun ω => ms_sq_le d (x ω)).trans hle⟩

/-- On Gaussian-mixture entries whose mixing laws have finite mean and `MixRatio a`, with an integrable mean
    square: `ms4(x)` is integrable with `E ms4(x) = avg E x_i⁴ ≤ 3 a E ms(x)`. -/
theorem ems4_gaussMix_le {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ} {ρ : ℕ → Measure NNReal} {a : ℝ}
    (ha : 0 ≤ a)
    (hlaw : ∀ i < d, HasLaw (fun ω => x ω i) (gaussMix (ρ i)) μ ∧ ∫⁻ t, ENNReal.ofReal t ∂ρ i ≠ ⊤ ∧
      MixRatio a (ρ i))
    (hint : Integrable (fun ω => ms d (x ω)) μ) :
    Integrable (fun ω => ms4 d (x ω)) μ ∧ ∫ ω, ms4 d (x ω) ∂μ ≤ 3 * a * ∫ ω, ms d (x ω) ∂μ := by
  have F := fun i (hi : i < d) => gaussMix_four ha (hlaw i hi).2.1 (hlaw i hi).2.2
  have h4 : ∀ i ∈ Finset.range d, Integrable (fun ω => x ω i ^ 4) μ := fun i hi =>
    (hlaw i (Finset.mem_range.mp hi)).1.integrable_comp (F i (Finset.mem_range.mp hi)).1
  have hE : ∀ i ∈ Finset.range d, ∫ ω, x ω i ^ 4 ∂μ = ∫ z, z ^ 4 ∂gaussMix (ρ i) := fun i hi =>
    (hlaw i (Finset.mem_range.mp hi)).1.integral_comp (measurable_id.pow_const 4).aestronglyMeasurable
  have hx := (ms_comp_laws (g := id) (fun i hi => (hlaw i hi).1) fun i hi =>
    sq_integrable_of_ms hint hi (hlaw i hi).1).2
  simp only [id] at hx
  refine ⟨(integrable_finsetSum _ h4).div_const _, ?_⟩
  calc ∫ ω, ms4 d (x ω) ∂μ = (∑ i ∈ Finset.range d, ∫ z, z ^ 4 ∂gaussMix (ρ i)) / d := by
        simp only [ms4]
        rw [integral_div, integral_finsetSum _ h4, Finset.sum_congr rfl hE]
    _ ≤ (∑ i ∈ Finset.range d, 3 * a * ∫ z, z ^ 2 ∂gaussMix (ρ i)) / d := by
        gcongr with i hi
        exact (F i (Finset.mem_range.mp hi)).2
    _ = 3 * a * ∫ ω, ms d (x ω) ∂μ := by
        rw [hx, ← Finset.mul_sum]
        ring

/-- `c X` of a Gaussian mixture `X` is one, its mixing law pushed forward by `c²`. -/
theorem hasLaw_gaussMix_const_mul {μ : Measure Ω} {X : Ω → ℝ} {ρ : Measure NNReal} (h : HasLaw X (gaussMix ρ) μ)
    (c : ℝ) : HasLaw (fun ω => c * X ω) (gaussMix (ρ.map fun v => (c ^ 2).toNNReal * v)) μ := by
  have hc : Measurable fun z : ℝ => c * z := measurable_const_mul c
  refine ⟨hc.comp_aemeasurable h.aemeasurable, ?_⟩
  rw [show (fun ω => c * X ω) = (c * ·) ∘ X from rfl,
    ← AEMeasurable.map_map_of_aemeasurable hc.aemeasurable h.aemeasurable, h.map_eq]
  ext s hs
  rw [Measure.map_apply hc hs, gaussMix, gaussMix, Measure.bind_apply (hc hs) measurable_gaussianReal_var.aemeasurable,
    Measure.bind_apply hs measurable_gaussianReal_var.aemeasurable,
    lintegral_map (f := fun v : NNReal => gaussianReal 0 v s)
      ((Measure.measurable_coe hs).comp measurable_gaussianReal_var) (measurable_const_mul _)]
  refine lintegral_congr fun v => ?_
  rw [← Measure.map_apply hc hs, gaussianReal_map_const_mul, mul_zero, Real.toNNReal_of_nonneg (sq_nonneg c)]

/-- The pushed-forward mixing law of `c X` (`hasLaw_gaussMix_const_mul`): finite mean if `ρ`'s is, and
    `MixRatio (b a)` from `MixRatio a` when `c² ≤ b`. -/
theorem mix_map_const_mul {ρ : Measure NNReal} {a b c : ℝ} (hfin : ∫⁻ v, ENNReal.ofReal v ∂ρ ≠ ⊤)
    (h : MixRatio a ρ) (hcb : c ^ 2 ≤ b) :
    ∫⁻ v, ENNReal.ofReal v ∂(ρ.map fun v => (c ^ 2).toNNReal * v) ≠ ⊤ ∧
      MixRatio (b * a) (ρ.map fun v => (c ^ 2).toNNReal * v) := by
  have hg : Measurable fun v : NNReal => (c ^ 2).toNNReal * v := measurable_const_mul _
  have h1 : ∫⁻ v, ENNReal.ofReal v ∂(ρ.map fun v => (c ^ 2).toNNReal * v) =
      ENNReal.ofReal (c ^ 2) * ∫⁻ v, ENNReal.ofReal v ∂ρ := by
    rw [lintegral_map measurable_coe_nnreal_real.ennreal_ofReal hg,
      ← lintegral_const_mul _ measurable_coe_nnreal_real.ennreal_ofReal]
    exact lintegral_congr fun v => by simp [Real.coe_toNNReal _ (sq_nonneg c), ENNReal.ofReal_mul (sq_nonneg c)]
  have h2 : ∫⁻ v, ENNReal.ofReal ((v : ℝ) ^ 2) ∂(ρ.map fun v => (c ^ 2).toNNReal * v) =
      ENNReal.ofReal (c ^ 4) * ∫⁻ v, ENNReal.ofReal ((v : ℝ) ^ 2) ∂ρ := by
    rw [lintegral_map (measurable_coe_nnreal_real.pow_const 2).ennreal_ofReal hg,
      ← lintegral_const_mul _ (measurable_coe_nnreal_real.pow_const 2).ennreal_ofReal]
    refine lintegral_congr fun v => ?_
    rw [← ENNReal.ofReal_mul (by positivity)]
    simp only [NNReal.coe_mul, Real.coe_toNNReal _ (sq_nonneg c)]
    ring_nf
  refine ⟨by rw [h1]; exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top hfin, ?_⟩
  unfold MixRatio at h ⊢
  rw [h1, h2]
  calc ENNReal.ofReal (c ^ 4) * ∫⁻ v, ENNReal.ofReal ((v : ℝ) ^ 2) ∂ρ
      ≤ ENNReal.ofReal (c ^ 4) * (ENNReal.ofReal a * ∫⁻ v, ENNReal.ofReal v ∂ρ) := by gcongr
    _ ≤ ENNReal.ofReal (b * a) * (ENNReal.ofReal (c ^ 2) * ∫⁻ v, ENNReal.ofReal v ∂ρ) := by
      rw [← mul_assoc, ← mul_assoc]
      refine mul_le_mul_of_nonneg_right ?_ zero_le
      rcases le_or_gt a 0 with ha | ha
      · rw [ENNReal.ofReal_of_nonpos ha, mul_zero]
        exact zero_le
      · rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by nlinarith [sq_nonneg c])]
        exact ENNReal.ofReal_le_ofReal (by nlinarith [sq_nonneg c, mul_le_mul_of_nonneg_left hcb (sq_nonneg c)])

variable {A : Finset String} {r : String → ℝ}

/-- **The effective entry fourth moment is sound**: from a certificate's law facts, upper constant and entries with
    a mean square integrable beyond its threshold, `c.m4e` is an entry fourth moment bound (`m4`, or `3 T hi` from
    `gmix = T`). -/
theorem m4e_sound {μ : Measure Ω} {d : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ} {c : Cert}
    (hint : ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N → Integrable (fun ω => ms (d N) (v N ω)) μ)
        (hc : Holds A r (ems μ d v) c)
    (hl : LawHolds μ d v (Exp.val A r c.exp) c.N0 c.law) :
    LawHolds μ d v (Exp.val A r c.exp) c.N0 { m4 := c.m4e } := by
  refine ⟨fun M hM N hN hN0 => ?_, fun T hT => by simp at hT, fun _ h => by simp at h⟩
  simp only [Cert.m4e] at hM
  cases hq : c.law.m4 with
  | some M0 =>
    simp only [hq, Option.some_or, Option.some.injEq] at hM
    subst hM
    exact hl.1 _ hq N hN hN0
  | none =>
    simp only [hq, Option.none_or, Option.map_eq_some_iff] at hM
    obtain ⟨T, hT, rfl⟩ := hM
    obtain ⟨ρ, hρ⟩ := hl.2.1 T hT N hN hN0
    have hN' : 0 < N := by linarith
    have hp : 0 ≤ N ^ (2 * Exp.val A r c.exp) := Real.rpow_nonneg hN'.le _
    obtain ⟨hi4, hE4⟩ := ems4_gaussMix_le (mul_nonneg (le_max_right T 0) hp)
      (fun i hi => ⟨(hρ i hi).1, (hρ i hi).2.1, (hρ i hi).2.2.trans (by gcongr; exact le_max_left _ _)⟩)
          (hint N hN hN0)
    refine ⟨hi4, hE4.trans ?_⟩
    have h4 : N ^ (4 * Exp.val A r c.exp) = N ^ (2 * Exp.val A r c.exp) * N ^ (2 * Exp.val A r c.exp) := by
      rw [← Real.rpow_add hN']
      ring_nf
    rw [h4]
    calc 3 * (max T 0 * N ^ (2 * Exp.val A r c.exp)) * ems μ d v N
        ≤ 3 * (max T 0 * N ^ (2 * Exp.val A r c.exp)) * (c.hi * N ^ (2 * Exp.val A r c.exp)) :=
          mul_le_mul_of_nonneg_left (hc.2 N hN hN0).1 (by positivity)
      _ = _ := by ring

/-- An entry fourth moment bound `M N^(4e)` has `0 ≤ M`. -/
theorem m4_nonneg {μ : Measure Ω} {d : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ} {e N0 M : ℝ} {L : Law}
    (h : LawHolds μ d v e N0 L) (hM : L.m4 = some M) : 0 ≤ M := by
  have hN : (1 : ℝ) ≤ max N0 1 := le_max_right _ _
  obtain ⟨-, hle⟩ := h.1 M hM _ hN (le_max_left _ _)
  exact nonneg_of_mul_nonneg_left ((integral_nonneg fun ω => ms4_nonneg _ _).trans hle)
    (Real.rpow_pos_of_pos (by linarith) _)

end TensorEngine.AbsInt
