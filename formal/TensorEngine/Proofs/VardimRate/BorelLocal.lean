/- The local VarDim theorem in population form (gaps G5a, G9): for a moment-free program with Borel polynomially
   bounded gates and any transposes, class averages converge at rate (min n)⁻ˢ, with one constant on a
   neighbourhood of a ratio vector ρ, to their means under the population law μ^ρ.

   Along minimum-normalised ratios r = n / min n → ρ, the design `vardimDesign` with σ_c = √(ρ_w/ρ_s) (w the window
   of class c, s the source of its matrix) and θ_k = √(ρ_in/ρ_out) (the windows of k's input and output) has
   κ_a = r_w/(r_s σ_c²) → 1, ω_k ω_U n_in/N = r_in/(r_s σ_c σ_c') → θ_k and N ≤ K n_w (`localLimits`), so
   `vardimDesign_rate` holds eventually along the filter, that is on a neighbourhood of ρ with one constant
   (`vardim_borel_local_rate`). -/
import TensorEngine.Proofs.VardimRate.BalancedProfile
import TensorEngine.Proofs.VardimRate.Borel

open MeasureTheory Filter Finset
open scoped ENNReal NNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs Programs.Measurable VardimRate

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] (S : Spec C) {T : ℕ}

/-- The class scale σ_c = √(ρ_w/ρ_s) at ratios ρ (w the window of c, s the source of its matrix). -/
def localScale (ρ : C → ℝ) (c : Fin (2 * S.M)) : ℝ := √(ρ (classWin S c) / ρ (S.source (classMat S c)))

/-- The cross scale θ_k = √(ρ_in/ρ_out) at ratios ρ (the windows of k's input and output). -/
def localTheta (ρ : C → ℝ) (k : ℕ) : ℝ :=
  √(ρ (classWin S (cls S.mat S.tr k)) / ρ (classWin S (oppClass S.mat S.tr k)))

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

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma localScale_ne (c : Fin (2 * S.M)) : localScale S ρ c ≠ 0 :=
  (Real.sqrt_pos.2 (div_pos (hρ _) (hρ _))).ne'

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
lemma localLimits : WeightLimits S S.tr (localScale S ρ) (localTheta S ρ) (ratioFilter C ρ) where
  gram a := by
    set c := cls S.mat S.tr a
    have e : ρ (classWin S c) / (ρ (S.source (classMat S c)) * (localScale S ρ c * localScale S ρ c)) = 1 := by
      rw [localScale, Real.mul_self_sqrt (div_nonneg (hρ _).le (hρ _).le), mul_div_cancel₀ _ (hρ _).ne',
        div_self (hρ _).ne']
    have h := tendsto_ratio_div hρ (classWin S c) (S.source (classMat S c))
      (mul_ne_zero (localScale_ne hρ c) (localScale_ne hρ c))
    rw [e] at h
    exact h.congr fun z => by rw [sq, padScale_mul_div (localScale_ne hρ) z.2 rfl]
  dscale k _ := by
    have hm := (classMat_cls S S.tr k).trans (classMat_opp S S.tr k).symm
    have e : ρ (classWin S (cls S.mat S.tr k)) / (ρ (S.source (classMat S (cls S.mat S.tr k))) *
        (localScale S ρ (cls S.mat S.tr k) * localScale S ρ (oppClass S.mat S.tr k))) = localTheta S ρ k := by
      rw [localScale, localScale, ← hm, div_mul_sqrt_div (hρ _) (hρ _) (hρ _)]
      rfl
    have h := tendsto_ratio_div hρ (classWin S (cls S.mat S.tr k)) (S.source (classMat S (cls S.mat S.tr k)))
      (mul_ne_zero (localScale_ne hρ (cls S.mat S.tr k)) (localScale_ne hρ (oppClass S.mat S.tr k)))
    rw [e] at h
    exact h.congr fun z => by rw [padScale_mul_div (localScale_ne hρ) z.2 hm]
  width k _ := eventually_outerWidth_le hρ _

variable (S)

/-- **The local VarDim theorem, Borel class 𝒫**: for a moment-free program with Borel polynomially bounded gates and
    any transposes, a Borel polynomially bounded test ψ, ratios ρ > 0, ε > 0 and every s, there are a neighbourhood U
    of ρ and K ≥ 0 with P(|(1/n_c) Σ_i ψ(Z_i) − μ^ρ ψ_c| ≥ ε) ≤ K (min n)⁻ˢ at every positive profile n whose
    minimum-normalised ratios lie in U; μ^ρ is the limit law at σ_c = √(ρ_w/ρ_s) and θ_k = √(ρ_in/ρ_out). -/
theorem vardim_borel_local_rate (P : MeasProgram S T)
    (hφ : ∀ k < T, PolyBounded fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) (c : C) {ψ : (Fin T → ℝ) → ℝ}
    (hψm : Measurable ψ) (hψ : PolyBounded ψ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ U ∈ 𝓝 ρ, ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ, (∀ b, 0 < n b) → minimumRatios n ∈ U →
      law S n {W | ε ≤ |executedAverage S n c ψ W - ∫ u, classTest S c ψ u
        ∂limLaw S.mat S.tr (fun a => localScale S ρ (cls S.mat S.tr a)) (rowGate S T) (localTheta S ρ) T|}
        ≤ ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))) := by
  obtain ⟨K, hK, h⟩ := vardimDesign_rate (fun _ _ => rfl) P (localScale_ne hρ) (localLimits hρ)
    (polyClass (measurable_rowGate S P) (rowGate_mem S (fun _ => PolyBounded.const 0)
      (fun hf r hr => hf.comp r hr) hφ)) c hψm (hψ.comp _ (norm_classTest_arg_le S c)) hε s
  obtain ⟨U, hU, hsub⟩ := mem_comap.1 h
  refine ⟨U, hU, K.toReal, ENNReal.toReal_nonneg, fun n hn hnU => (@hsub ⟨n, hn⟩ hnU).trans_eq ?_⟩
  have hm : (0 : ℝ) < minDim n := Nat.cast_pos.2 (minDim_pos hn)
  rw [zpow_neg, zpow_natCast, ← div_eq_mul_inv, ENNReal.ofReal_div_of_pos (pow_pos hm s),
    ENNReal.ofReal_toReal hK, ENNReal.ofReal_pow hm.le, ENNReal.ofReal_natCast]

end TensorEngine.VardimReal.Forward
