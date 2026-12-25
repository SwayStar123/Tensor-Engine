import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.IntegrableOn
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Moment laws of a row's mean square

Bounds on the attenuation `E[m / (m + ε)]` of a nonnegative random variable `m` from its first two moments, and the
contraction of `E m² / (E m)²` under nondecreasing star-shaped maps.
-/

namespace TensorEngine.Core.RowMoment

open MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {m : Ω → ℝ} {ε : ℝ}

omit [IsProbabilityMeasure μ] in
private lemma aesm_atten (hm : Integrable m μ) : AEStronglyMeasurable (fun ω => m ω / (m ω + ε)) μ :=
  (hm.aemeasurable.div (hm.aemeasurable.add_const ε)).aestronglyMeasurable

private lemma integrable_atten (hε : 0 < ε) (h0 : ∀ ω, 0 ≤ m ω) (hm : Integrable m μ) :
    Integrable (fun ω => m ω / (m ω + ε)) μ := by
  refine Integrable.of_bound (aesm_atten hm) 1 (Filter.Eventually.of_forall fun ω => ?_)
  have := h0 ω
  rw [Real.norm_of_nonneg (by positivity), div_le_one (by positivity)]
  linarith

/-- Jensen: the mean attenuation is at most the attenuation at the mean (`assumptions._FLOOR_OUTPUT`'s upper bound
    under every row law, for the `m + ε` divisor; a clamp's attenuation min(1, m/ε) is not below a/(a+ε)). -/
theorem atten_le (hε : 0 < ε) (h0 : ∀ ω, 0 ≤ m ω) (hm : Integrable m μ) :
    ∫ ω, m ω / (m ω + ε) ∂μ ≤ (∫ ω, m ω ∂μ) / ((∫ ω, m ω ∂μ) + ε) := by
  have ha : 0 ≤ ∫ ω, m ω ∂μ := integral_nonneg h0
  set a := ∫ ω, m ω ∂μ with ha_def
  have hdiff : Integrable (fun ω => ε / (a + ε) ^ 2 * (m ω - a)) μ :=
    (hm.sub (integrable_const a)).const_mul _
  have hle : ∫ ω, m ω / (m ω + ε) ∂μ ≤ ∫ ω, (a / (a + ε) + ε / (a + ε) ^ 2 * (m ω - a)) ∂μ := by
    refine integral_mono (integrable_atten hε h0 hm) ((integrable_const _).add hdiff) fun ω => ?_
    have hω := h0 ω
    have key : a / (a + ε) + ε / (a + ε) ^ 2 * (m ω - a) - m ω / (m ω + ε)
        = ε * (m ω - a) ^ 2 / ((a + ε) ^ 2 * (m ω + ε)) := by
      have h1 : a + ε ≠ 0 := by positivity
      have h2 : m ω + ε ≠ 0 := by positivity
      field_simp
      ring
    have : 0 ≤ ε * (m ω - a) ^ 2 / ((a + ε) ^ 2 * (m ω + ε)) := by positivity
    show m ω / (m ω + ε) ≤ a / (a + ε) + ε / (a + ε) ^ 2 * (m ω - a)
    linarith
  rw [integral_add (integrable_const _) hdiff, integral_const_mul, integral_sub hm (integrable_const a)] at hle
  simpa [← ha_def] using hle

/-- The second-moment floor of the mean attenuation. -/
theorem atten_ge (hε : 0 < ε) (h0 : ∀ ω, 0 ≤ m ω) (hm : Integrable m μ) (hm2 : Integrable (fun ω => m ω ^ 2) μ)
    (ha : 0 < ∫ ω, m ω ∂μ) :
    (∫ ω, m ω ∂μ) ^ 2 / ((∫ ω, m ω ^ 2 ∂μ) + ε * ∫ ω, m ω ∂μ) ≤ ∫ ω, m ω / (m ω + ε) ∂μ := by
  have hs : 0 ≤ ∫ ω, m ω ^ 2 ∂μ := integral_nonneg fun ω => sq_nonneg _
  set a := ∫ ω, m ω ∂μ with ha_def
  set s := ∫ ω, m ω ^ 2 ∂μ with hs_def
  set l := a / (s + ε * a) with hl
  have hi1 : Integrable (fun ω => (2 * l - l ^ 2 * ε) * m ω) μ := hm.const_mul _
  have hi2 : Integrable (fun ω => l ^ 2 * m ω ^ 2) μ := hm2.const_mul _
  have hle : ∫ ω, ((2 * l - l ^ 2 * ε) * m ω - l ^ 2 * m ω ^ 2) ∂μ ≤ ∫ ω, m ω / (m ω + ε) ∂μ := by
    refine integral_mono (hi1.sub hi2) (integrable_atten hε h0 hm) fun ω => ?_
    have hω := h0 ω
    have key : m ω / (m ω + ε) - ((2 * l - l ^ 2 * ε) * m ω - l ^ 2 * m ω ^ 2)
        = m ω * (1 - l * (m ω + ε)) ^ 2 / (m ω + ε) := by
      have h2 : m ω + ε ≠ 0 := by positivity
      field_simp
      ring
    have : 0 ≤ m ω * (1 - l * (m ω + ε)) ^ 2 / (m ω + ε) := by positivity
    show (2 * l - l ^ 2 * ε) * m ω - l ^ 2 * m ω ^ 2 ≤ m ω / (m ω + ε)
    linarith
  rw [integral_sub hi1 hi2, integral_const_mul, integral_const_mul, ← ha_def, ← hs_def] at hle
  refine le_of_eq_of_le ?_ hle
  have h3 : s + ε * a ≠ 0 := by positivity
  rw [hl]
  field_simp
  ring

/-- The attenuation read: a relative second moment at most `κ` floors the mean attenuation. -/
theorem atten_read {κ : ℝ} (hε : 0 < ε) (h0 : ∀ ω, 0 ≤ m ω) (hm : Integrable m μ)
    (hm2 : Integrable (fun ω => m ω ^ 2) μ) (ha : 0 < ∫ ω, m ω ∂μ)
    (hκ : ∫ ω, m ω ^ 2 ∂μ ≤ κ * (∫ ω, m ω ∂μ) ^ 2) :
    min 1 ((∫ ω, m ω ∂μ) / ε) / (κ + 1) ≤ ∫ ω, m ω / (m ω + ε) ∂μ := by
  refine le_trans ?_ (atten_ge hε h0 hm hm2 ha)
  have hs : 0 ≤ ∫ ω, m ω ^ 2 ∂μ := integral_nonneg fun ω => sq_nonneg _
  set a := ∫ ω, m ω ∂μ
  set s := ∫ ω, m ω ^ 2 ∂μ
  have hκ0 : 0 ≤ κ := nonneg_of_mul_nonneg_left (hs.trans hκ) (by positivity)
  set r := min 1 (a / ε)
  have hr1 : r ≤ 1 := min_le_left _ _
  have hr2 : r * ε ≤ a := (le_div_iff₀ hε).1 (min_le_right _ _)
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have h1 : r * s ≤ s := mul_le_of_le_one_left hs hr1
  have h2 : r * ε * a ≤ a * a := mul_le_mul_of_nonneg_right hr2 ha.le
  linarith

/-- A nondecreasing star-shaped map lies above the ray of slope `l` everywhere, or crosses it once, at level `c`. -/
private lemma single_crossing {F : ℝ → ℝ} {l : ℝ} (hl : 0 ≤ l) (hF0 : ∀ t, 0 ≤ t → 0 ≤ F t)
    (hmono : MonotoneOn F (Set.Ici 0)) (hstar : ∀ t u, 0 < t → t ≤ u → F u * t ≤ F t * u) :
    (∀ t, 0 ≤ t → l * t ≤ F t) ∨ ∃ c, ∀ t, 0 ≤ t → 0 ≤ (F t - c) * (l * t - F t) := by
  set S : Set ℝ := {t | 0 ≤ t ∧ l * t ≤ F t} with hS
  have hdown : ∀ t u, 0 ≤ t → t ≤ u → u ∈ S → t ∈ S := by
    rintro t u ht htu ⟨hu, hlu⟩
    refine ⟨ht, ?_⟩
    rcases ht.eq_or_lt with rfl | ht'
    · simpa using hF0 0 le_rfl
    · have hu' : 0 < u := ht'.trans_le htu
      have h1 := hstar t u ht' htu
      have h2 : l * u * t ≤ F u * t := mul_le_mul_of_nonneg_right hlu ht
      exact le_of_mul_le_mul_right (by linarith) hu'
  have hne : (0 : ℝ) ∈ S := ⟨le_rfl, by simpa using hF0 0 le_rfl⟩
  by_cases hb : BddAbove S
  · right
    refine ⟨l * sSup S, fun t ht => ?_⟩
    have hT : 0 ≤ sSup S := le_csSup hb hne
    have habove : ∀ u, sSup S < u → F u ≤ l * u := fun u hu =>
      le_of_not_ge fun h => (le_csSup hb ⟨hT.trans hu.le, h⟩).not_gt hu
    -- below the crossing the map stays under its level, above it over it
    have hup : ∀ t, 0 ≤ t → t ≤ sSup S → F t ≤ l * sSup S := fun t ht htT => by
      refine le_of_forall_pos_le_add fun δ hδ => ?_
      have hd : 0 < δ / (l + 1) := by positivity
      have h1 := habove (sSup S + δ / (l + 1)) (by linarith)
      have h2 := hmono (Set.mem_Ici.2 ht) (Set.mem_Ici.2 (by linarith : 0 ≤ sSup S + δ / (l + 1))) (by linarith)
      have h3 : l * (δ / (l + 1)) ≤ δ := by
        rw [← mul_div_assoc, div_le_iff₀ (by positivity)]
        linarith
      linarith
    have hlow : ∀ t, sSup S ≤ t → l * sSup S ≤ F t := fun t htT => by
      rcases hl.eq_or_lt with rfl | hl'
      · simpa using hF0 t (hT.trans htT)
      rw [mul_comm, ← le_div_iff₀ hl']
      refine csSup_le ⟨0, hne⟩ fun u hu => ?_
      rw [le_div_iff₀ hl', mul_comm]
      have hut := (le_csSup hb hu).trans htT
      exact hu.2.trans (hmono (Set.mem_Ici.2 hu.1) (Set.mem_Ici.2 (hu.1.trans hut)) hut)
    rcases lt_trichotomy t (sSup S) with h | h | h
    · obtain ⟨u, hu, htu⟩ := exists_lt_of_lt_csSup ⟨0, hne⟩ h
      have h1 := (hdown t u ht htu.le hu).2
      exact mul_nonneg_of_nonpos_of_nonpos (by linarith [hup t ht h.le]) (by linarith)
    · have : F t = l * sSup S := le_antisymm (hup t ht h.le) (hlow t h.ge)
      simp [this]
    · exact mul_nonneg (by linarith [hlow t h.le]) (by linarith [habove t h])
  · left
    intro t ht
    obtain ⟨u, hu, htu⟩ := not_bddAbove_iff.1 hb t
    exact (hdown t u ht htu.le hu).2

omit [IsProbabilityMeasure μ] in
/-- A nonnegative nondecreasing star-shaped map never raises the relative second moment `E m² / (E m)²`. -/
theorem star_contracts {F : ℝ → ℝ} (h0 : ∀ ω, 0 ≤ m ω) (hm : Integrable m μ)
    (hm2 : Integrable (fun ω => m ω ^ 2) μ) (ha : 0 < ∫ ω, m ω ∂μ) (hF0 : ∀ t, 0 ≤ t → 0 ≤ F t)
    (hmono : MonotoneOn F (Set.Ici 0)) (hstar : ∀ t u, 0 < t → t ≤ u → F u * t ≤ F t * u)
    (hFi : Integrable (fun ω => F (m ω)) μ) (hFi2 : Integrable (fun ω => F (m ω) ^ 2) μ) :
    (∫ ω, F (m ω) ^ 2 ∂μ) * (∫ ω, m ω ∂μ) ^ 2 ≤ (∫ ω, m ω ^ 2 ∂μ) * (∫ ω, F (m ω) ∂μ) ^ 2 := by
  have hb : 0 ≤ ∫ ω, F (m ω) ∂μ := integral_nonneg fun ω => hF0 _ (h0 ω)
  set a := ∫ ω, m ω ∂μ with ha_def
  set b := ∫ ω, F (m ω) ∂μ with hb_def
  set l := b / a with hl_def
  have hla : l * a = b := div_mul_cancel₀ _ ha.ne'
  have hlm : Integrable (fun ω => l * m ω) μ := hm.const_mul l
  have hlm2 : Integrable (fun ω => l ^ 2 * m ω ^ 2) μ := hm2.const_mul _
  suffices h : ∫ ω, F (m ω) ^ 2 ∂μ ≤ l ^ 2 * ∫ ω, m ω ^ 2 ∂μ by
    calc (∫ ω, F (m ω) ^ 2 ∂μ) * a ^ 2 ≤ (l ^ 2 * ∫ ω, m ω ^ 2 ∂μ) * a ^ 2 :=
          mul_le_mul_of_nonneg_right h (sq_nonneg a)
      _ = (∫ ω, m ω ^ 2 ∂μ) * (l * a) ^ 2 := by ring
      _ = _ := by rw [hla]
  rw [← integral_const_mul]
  rcases single_crossing (div_nonneg hb ha.le) hF0 hmono hstar with habove | ⟨c, hc⟩
  · have hz : ∫ ω, (F (m ω) - l * m ω) ∂μ = 0 := by
      rw [integral_sub hFi hlm, integral_const_mul, ← ha_def, ← hb_def, hla, sub_self]
    have hae := (integral_eq_zero_iff_of_nonneg
      (fun ω => sub_nonneg.2 (habove (m ω) (h0 ω))) (hFi.sub hlm)).1 hz
    refine (integral_congr_ae ?_).le
    filter_upwards [hae] with ω hω
    have : F (m ω) = l * m ω := sub_eq_zero.1 hω
    rw [this]
    ring
  · have hd : Integrable (fun ω => 2 * c * (l * m ω - F (m ω))) μ := (hlm.sub hFi).const_mul _
    have hz : ∫ ω, 2 * c * (l * m ω - F (m ω)) ∂μ = 0 := by
      rw [integral_const_mul, integral_sub hlm hFi, integral_const_mul, ← ha_def, ← hb_def, hla, sub_self, mul_zero]
    have hle : ∫ ω, (F (m ω) ^ 2 + 2 * c * (l * m ω - F (m ω))) ∂μ ≤ ∫ ω, l ^ 2 * m ω ^ 2 ∂μ := by
      refine integral_mono (hFi2.add hd) hlm2 fun ω => ?_
      show F (m ω) ^ 2 + 2 * c * (l * m ω - F (m ω)) ≤ l ^ 2 * m ω ^ 2
      linarith [hc (m ω) (h0 ω), sq_nonneg (l * m ω - F (m ω))]
    rwa [integral_add hFi2 hd, hz, add_zero] at hle

/-- A normaliser never raises the relative second moment, at any `ε`. -/
theorem norm_contracts (hε : 0 < ε) (h0 : ∀ ω, 0 ≤ m ω) (hm : Integrable m μ)
    (hm2 : Integrable (fun ω => m ω ^ 2) μ) (ha : 0 < ∫ ω, m ω ∂μ) :
    (∫ ω, (m ω / (m ω + ε)) ^ 2 ∂μ) * (∫ ω, m ω ∂μ) ^ 2
      ≤ (∫ ω, m ω ^ 2 ∂μ) * (∫ ω, m ω / (m ω + ε) ∂μ) ^ 2 := by
  refine star_contracts (F := fun t => t / (t + ε)) h0 hm hm2 ha (fun t ht => by positivity) ?_ ?_
    (integrable_atten hε h0 hm) ?_
  · intro t ht u hu htu
    have ht' : 0 ≤ t := ht
    have hu' : 0 ≤ u := hu
    show t / (t + ε) ≤ u / (u + ε)
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    linarith [mul_le_mul_of_nonneg_right htu hε.le]
  · intro t u ht htu
    have hu : 0 < u := ht.trans_le htu
    show u / (u + ε) * t ≤ t / (t + ε) * u
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div, mul_comm u t]
    exact div_le_div_of_nonneg_left (by positivity) (by positivity) (by linarith)
  · refine Integrable.of_bound ((aesm_atten hm).pow 2) 1 (Filter.Eventually.of_forall fun ω => ?_)
    have := h0 ω
    rw [Real.norm_of_nonneg (by positivity)]
    exact pow_le_one₀ (by positivity) ((div_le_one (by positivity)).2 (by linarith))

end TensorEngine.Core.RowMoment
