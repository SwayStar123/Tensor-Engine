/- Positive profiles, ratio charts and their normalization factors. -/
import TensorEngine.Proofs.VardimRate.BalancedProfile
import TensorEngine.Proofs.VardimRate.BorelLimit

open MeasureTheory Filter Finset
open scoped ENNReal NNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs Programs.Measurable VardimRate

section Limits

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] (S : Spec C) {T : ℕ}

/-- The minimum-normalised ratios ρ / min ρ. -/
abbrev normalise (ρ : C → ℝ) : C → ℝ := fun b => ρ b / univ.inf' univ_nonempty ρ

omit [DecidableEq C] in
lemma inf'_pos {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) : 0 < univ.inf' univ_nonempty ρ := (lt_inf'_iff _).2 fun b _ => hρ b

/-- The limit depends on ρ only through ρ / min ρ. -/
lemma realLimit_normalise {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (c : C) (ψ : (Fin T → ℝ) → ℝ) :
    S.realLimit (normalise ρ) c ψ = S.realLimit ρ c ψ := by
  rw [show normalise ρ = fun b => (univ.inf' univ_nonempty ρ)⁻¹ * ρ b from funext fun b => div_eq_inv_mul _ _]
  exact S.realLimit_smul ρ (inv_ne_zero (inf'_pos hρ).ne') c ψ

variable (C) in
/-- The positive profiles whose minimum-normalised ratios tend to ρ. -/
abbrev ratioFilter (ρ : C → ℝ) : Filter (PosProfile C) := comap (fun z => minimumRatios z.1) (𝓝 ρ)

/-- a/(s √(a/s) √(b/s)) = √(a/b). -/
lemma div_mul_sqrt_div {a b s : ℝ} (ha : 0 < a) (hb : 0 < b) (hs : 0 < s) :
    a / (s * (√(a / s) * √(b / s))) = √(a / b) := by
  rw [Real.sqrt_div ha.le, Real.sqrt_div hb.le, Real.sqrt_div ha.le]
  have h1 := Real.mul_self_sqrt ha.le
  have h2 := Real.mul_self_sqrt hs.le
  have := Real.sqrt_pos.2 ha
  have := Real.sqrt_pos.2 hb
  have := Real.sqrt_pos.2 hs
  field_simp
  nlinarith

variable {S} {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c)
include hρ

omit [DecidableEq C] in
/-- n_w/(n_s x) = r_w/(r_s x) → ρ_w/(ρ_s x) along the ratio filter. -/
lemma tendsto_ratio_div (w s : C) {x : ℝ} (hx : x ≠ 0) :
    Tendsto (fun z : PosProfile C => (z.1 w : ℝ) / (z.1 s * x)) (ratioFilter C ρ) (𝓝 (ρ w / (ρ s * x))) := by
  have hr : Tendsto (fun z : PosProfile C => minimumRatios z.1) (ratioFilter C ρ) (𝓝 ρ) := tendsto_comap
  refine ((tendsto_pi_nhds.1 hr w).div ((tendsto_pi_nhds.1 hr s).mul_const x)
    (mul_ne_zero (hρ s).ne' hx)).congr fun z => ?_
  have := (Nat.cast_pos.2 (minDim_pos z.2) : (0 : ℝ) < minDim z.1)
  have := (Nat.cast_pos.2 (z.2 s) : (0 : ℝ) < z.1 s)
  simp only [minimumRatios, Pi.div_apply]
  field_simp

omit [DecidableEq C] in
/-- N ≤ K n_w eventually along the ratio filter. -/
lemma eventually_outerWidth_le (w : C) : ∃ K : ℝ, ∀ᶠ z in ratioFilter C ρ, (outerWidth z.1 : ℝ) ≤ K * z.1 w := by
  have hr : Tendsto (fun z : PosProfile C => minimumRatios z.1) (ratioFilter C ρ) (𝓝 ρ) := tendsto_comap
  set R := ∑ c, ρ c + 1
  have hR : 0 < R := add_pos_of_nonneg_of_pos (sum_nonneg fun c _ => (hρ c).le) one_pos
  refine ⟨2 * R / ρ w, (eventually_all.2 fun c => (tendsto_pi_nhds.1 hr c).eventually
    (Metric.ball_mem_nhds _ (lt_min one_pos (half_pos (hρ w))))).mono fun z hz => ?_⟩
  obtain ⟨c₀, -, hc₀⟩ := exists_mem_eq_sup univ univ_nonempty z.1
  have hm : (0 : ℝ) < minDim z.1 := Nat.cast_pos.2 (minDim_pos z.2)
  have h0 := abs_sub_lt_iff.1 (Real.dist_eq _ _ ▸ hz c₀)
  have hw := abs_sub_lt_iff.1 (Real.dist_eq _ _ ▸ hz w)
  have hc : ρ c₀ ≤ ∑ c, ρ c := single_le_sum (fun c _ => (hρ c).le) (mem_univ c₀)
  have h1 : (z.1 c₀ : ℝ) / minDim z.1 ≤ R := by
    have := min_le_left 1 (ρ w / 2)
    simp only [minimumRatios] at h0
    linarith
  have h2 : ρ w / 2 ≤ (z.1 w : ℝ) / minDim z.1 := by
    have := min_le_right 1 (ρ w / 2)
    simp only [minimumRatios] at hw
    linarith
  rw [div_le_iff₀ hm] at h1
  rw [le_div_iff₀ hm] at h2
  rw [outerWidth, hc₀]
  calc (z.1 c₀ : ℝ) ≤ R * minDim z.1 := h1
    _ = 2 * R / ρ w * (ρ w / 2 * minDim z.1) := by field_simp [(hρ w).ne']
    _ ≤ 2 * R / ρ w * z.1 w := mul_le_mul_of_nonneg_left h2 (by positivity [(hρ w)])

/-- The weight limits of the local design along the ratio filter. -/
lemma localLimits : WeightLimits S S.tr (localScale S ρ) (localTheta S S.tr ρ) (ratioFilter C ρ) where
  gram a := by
    set c := cls S.mat S.tr a
    have e : ρ (classWin S c) / (ρ (S.source (classMat S c)) * (localScale S ρ c * localScale S ρ c)) = 1 := by
      rw [localScale, Real.mul_self_sqrt (div_nonneg (hρ _).le (hρ _).le), mul_div_cancel₀ _ (hρ _).ne',
        div_self (hρ _).ne']
    have h := tendsto_ratio_div hρ (classWin S c) (S.source (classMat S c))
      (mul_ne_zero (localScale_pos hρ c).ne' (localScale_pos hρ c).ne')
    rw [e] at h
    exact h.congr fun z => by rw [sq, padScale_mul_div (fun c => (localScale_pos hρ c).ne') z.2 rfl]
  dscale k _ := by
    have hm := (classMat_cls S S.tr k).trans (classMat_opp S S.tr k).symm
    have e : ρ (classWin S (cls S.mat S.tr k)) / (ρ (S.source (classMat S (cls S.mat S.tr k))) *
        (localScale S ρ (cls S.mat S.tr k) * localScale S ρ (oppClass S.mat S.tr k))) = localTheta S S.tr ρ k := by
      rw [localScale, localScale, ← hm, div_mul_sqrt_div (hρ _) (hρ _) (hρ _)]
      rfl
    have h := tendsto_ratio_div hρ (classWin S (cls S.mat S.tr k)) (S.source (classMat S (cls S.mat S.tr k)))
      (mul_ne_zero (localScale_pos hρ (cls S.mat S.tr k)).ne' (localScale_pos hρ (oppClass S.mat S.tr k)).ne')
    rw [e] at h
    exact h.congr fun z => by rw [padScale_mul_div (fun c => (localScale_pos hρ c).ne') z.2 hm]
  width k _ := eventually_outerWidth_le hρ _

end Limits

variable {C : Type} [Fintype C] [Nonempty C]

/-- Ratios with every coordinate ≥ 1 and one equal to 1 are their own minimum normalisation. -/
lemma normalise_eq {r : C → ℝ} (h1 : ∀ c, 1 ≤ r c) (h2 : ∃ c, r c = 1) : normalise r = r := by
  obtain ⟨c, hc⟩ := h2
  have h : univ.inf' univ_nonempty r = 1 := le_antisymm (hc ▸ inf'_le _ (mem_univ c)) (le_inf' _ _ fun b _ => h1 b)
  funext b
  show r b / univ.inf' univ_nonempty r = r b
  rw [h, div_one]

/-- ρ / min ρ has every coordinate ≥ 1 and one equal to 1. -/
lemma normalise_normal {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) : (∀ c, 1 ≤ normalise ρ c) ∧ ∃ c, normalise ρ c = 1 := by
  obtain ⟨c, -, hc⟩ := exists_mem_eq_inf' univ_nonempty ρ
  refine ⟨fun b => (one_le_div (inf'_pos hρ)).2 (inf'_le _ (mem_univ b)), c, ?_⟩
  show ρ c / univ.inf' univ_nonempty ρ = 1
  rw [hc, div_self (hρ c).ne']

lemma minimumRatios_eq (n : C → ℕ) : minimumRatios n = normalise fun c => (n c : ℝ) := by
  funext c
  show (n c : ℝ) / (minDim n : ℕ) = (n c : ℝ) / univ.inf' univ_nonempty fun c => (n c : ℝ)
  rw [minDim, apply_inf'_eq_inf'_comp univ_nonempty (Nat.cast : ℕ → ℝ) fun x y => Nat.cast_min x y]
  rfl

lemma minimumRatios_normal {n : C → ℕ} (hn : ∀ c, 0 < n c) :
    (∀ c, 1 ≤ minimumRatios n c) ∧ ∃ c, minimumRatios n c = 1 := by
  rw [minimumRatios_eq]
  exact normalise_normal fun c => Nat.cast_pos.2 (hn c)

lemma normalise_div {v : C → ℝ} {κ : ℝ} (hκ : 0 < κ) : normalise (fun b => v b / κ) = normalise v := by
  have h : univ.inf' univ_nonempty (fun b => v b / κ) = univ.inf' univ_nonempty v / κ :=
    (apply_inf'_eq_inf'_comp univ_nonempty (· / κ) fun x y => (min_div_div_right hκ.le x y).symm).symm
  funext b
  show v b / κ / univ.inf' univ_nonempty (fun b => v b / κ) = v b / univ.inf' univ_nonempty v
  rw [h, div_div_div_cancel_right₀ hκ.ne']

lemma continuousAt_normalise {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) : ContinuousAt normalise ρ :=
  continuousAt_pi.2 fun b => (continuous_apply b).continuousAt.div
    (ContinuousAt.finset_inf'_apply univ_nonempty fun c _ => (continuous_apply c).continuousAt) (inf'_pos hρ).ne'

/-- The profiles ⌈j r⌉ have minimum j and ratios → r: they reach every neighbourhood of a normalised r at every
    minimum width. -/
lemma exists_profile_near {r : C → ℝ} (h1 : ∀ c, 1 ≤ r c) (h2 : ∃ c, r c = 1) {V : Set (C → ℝ)} (hV : V ∈ 𝓝 r)
    (M : ℕ) : ∃ n : C → ℕ, (∀ c, 0 < n c) ∧ minimumRatios n ∈ V ∧ M ≤ minDim n := by
  obtain ⟨c₀, hc₀⟩ := h2
  let n (j : ℕ) (c : C) : ℕ := ⌈r c * j⌉₊
  have hle (j : ℕ) (c : C) : j ≤ n j c := by
    have : (j : ℝ) ≤ r c * j := le_mul_of_one_le_left (Nat.cast_nonneg j) (h1 c)
    exact_mod_cast this.trans (Nat.le_ceil _)
  have hmin (j : ℕ) : minDim (n j) = j :=
    le_antisymm ((minDim_le (n j) c₀).trans_eq (by simp [n, hc₀])) ((le_inf'_iff _ _).2 fun c _ => hle j c)
  have hr : Tendsto (fun j : ℕ => minimumRatios (n j)) atTop (𝓝 r) := tendsto_pi_nhds.2 fun c =>
    ((tendsto_nat_ceil_mul_div_atTop (zero_le_one.trans (h1 c))).comp tendsto_natCast_atTop_atTop).congr fun j => by
      rw [Function.comp_apply, minimumRatios, hmin]
  obtain ⟨j, hjV, hj⟩ := ((hr.eventually hV).and (eventually_ge_atTop (max M 1))).exists
  have hj1 : 1 ≤ j := (le_max_right M 1).trans hj
  exact ⟨n j, fun c => hj1.trans (hle j c), hjV, (hmin j).symm ▸ (le_max_left M 1).trans hj⟩

end TensorEngine.VardimReal.Forward
