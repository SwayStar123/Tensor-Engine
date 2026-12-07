/- The local VarDim theorem (gaps G5a, G9): for a moment-free program with Borel polynomially bounded gates and any
   transposes, class averages converge at rate (min n)⁻ˢ, with one constant on a neighbourhood of a ratio direction ρ,
   to the real-ratio recursion's limit `S.realLimit ρ c ψ`.

   Along minimum-normalised ratios r = n / min n → ρ, the design `vardimDesign` with σ_c = √(ρ_w/ρ_s) (w the window
   of class c, s the source of its matrix) and θ_k = √(ρ_in/ρ_out) (the windows of k's input and output) has
   κ_a = r_w/(r_s σ_c²) → 1, ω_k ω_U n_in/N = r_in/(r_s σ_c σ_c') → θ_k and N ≤ K n_w (`localLimits`), so
   `vardimDesign_rate` holds eventually along the filter, that is on a neighbourhood of ρ with one constant. Its centre
   E_μ^ρ ψ_c is `S.realLimit ρ c ψ` (`integral_limLaw_eq_realLimit`). -/
import TensorEngine.Proofs.VardimRate.BalancedProfile
import TensorEngine.Proofs.VardimRate.Borel

open MeasureTheory Filter Finset
open scoped ENNReal NNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs Programs.Measurable VardimRate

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

variable (S)

/-- **The local VarDim theorem, Borel class 𝒫**: for a moment-free program (gates ignore their moment argument) with
    Borel polynomially bounded gates and any transposes, a Borel polynomially bounded test ψ, ratios ρ > 0, ε > 0 and
    every s, there are a neighbourhood U of ρ / min ρ and K ≥ 0 with P(|(1/n_c) Σ_i ψ(Z_i) − realLimit ρ ψ_c| ≥ ε)
    ≤ K (min n)⁻ˢ at every positive profile n whose minimum-normalised ratios n / min n lie in U. -/
theorem vardim_borel_local_rate (P : MeasProgram S T)
    (hφ : ∀ k < T, PolyBounded fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) (c : C) {ψ : (Fin T → ℝ) → ℝ}
    (hψm : Measurable ψ) (hψ : PolyBounded ψ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ U ∈ 𝓝 (normalise ρ), ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ, (∀ b, 0 < n b) →
      minimumRatios n ∈ U → law S n {W | ε ≤ |executedAverage S n c ψ W - S.realLimit ρ c ψ|}
        ≤ ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))) := by
  have hρ' (b : C) : 0 < normalise ρ b := div_pos (hρ b) (inf'_pos hρ)
  have hT := polyClass (mat := S.mat) (tr := S.tr) (σ := fun a => localScale S (normalise ρ) (cls S.mat S.tr a))
    (θ := localTheta S S.tr (normalise ρ)) (measurable_rowGate S P)
    (rowGate_mem S (fun _ => PolyBounded.const 0) (fun hf r hr => hf.comp r hr) hφ)
  obtain ⟨K, hK, h⟩ := vardimDesign_rate (fun _ _ => rfl) P (fun c => (localScale_pos hρ' c).ne') (localLimits hρ')
    hT c hψm (hψ.comp _ (norm_classTest_arg_le S c)) hε s
  rw [integral_limLaw_eq_realLimit S (fun _ _ => rfl) P hρ' hT c hψm, realLimit_normalise S hρ] at h
  obtain ⟨U, hU, hsub⟩ := mem_comap.1 h
  refine ⟨U, hU, K.toReal, ENNReal.toReal_nonneg, fun n hn hnU => (@hsub ⟨n, hn⟩ hnU).trans_eq ?_⟩
  have hn0 : (0 : ℝ) < minDim n := Nat.cast_pos.2 (minDim_pos hn)
  rw [zpow_neg, zpow_natCast, ← div_eq_mul_inv, ENNReal.ofReal_div_of_pos (pow_pos hn0 s),
    ENNReal.ofReal_toReal hK, ENNReal.ofReal_pow hn0.le, ENNReal.ofReal_natCast]

end TensorEngine.VardimReal.Forward
