/- Square input-map clipping hypotheses and inequalities for integrating the profile defect bound. -/
import TensorEngine.Proofs.Programs.ClipMom.Seed

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.ClipMom

/-- A bounded, Lipschitz, row-equivariant, measurable input map, on the inputs before T. -/
structure BLip (Y : GenX.InMap) (T : ℕ) (ℓ β : ℝ) : Prop where
  ℓ_nonneg : 0 ≤ ℓ
  β_nonneg : 0 ≤ β
  lip : ∀ n a, a < T → ∀ G G' : Fin n → Fin a → ℝ, vn (Y a G - Y a G') ≤ ℓ * ∑ b, vn fun i => G i b - G' i b
  bdd : ∀ n a, a < T → ∀ (G : Fin n → Fin a → ℝ) j, |Y a G j| ≤ β
  equiv : Equivariant Y
  meas : GenX.Meas Y

/-- Clipped inputs have polynomial Lipschitz bounds and fourth-power defects controlled by the prefix moments. -/
structure Clippable (X : GenX.InMap) (Xc : ℝ → GenX.InMap) (T : ℕ) (Λ : ℝ) (P : ℕ) : Prop where
  clipped : ∀ K : ℝ, 1 ≤ K → BLip (Xc K) T (Λ * K ^ P) (Λ * K ^ P)
  meas : GenX.Meas X
  defect : ∀ s : ℕ, ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ K : ℝ, 1 ≤ K → ∀ n a, a < T → ∀ G : Fin n → Fin a → ℝ,
    ((∑ j, (X a G j - Xc K a G j) ^ 2) / n) ^ 2 ≤ C / K ^ s * (1 + ∑ b, (∑ i, |G i b| ^ m) / n)

/-- Integrating a pointwise bound c₀ g₀ + Σ c_i g_i term by term. -/
lemma lintegral_ofReal_le {Ω ι : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f g₀ : Ω → ℝ} {g : ι → Ω → ℝ}
    (s : Finset ι) {c₀ b₀ : ℝ} {c b : ι → ℝ} (hc₀ : 0 ≤ c₀) (hb₀ : 0 ≤ b₀) (hc : ∀ i, 0 ≤ c i)
    (hb : ∀ i, 0 ≤ b i) (hg₀ : Measurable g₀) (hg : ∀ i, Measurable (g i)) (h0 : ∀ ω, 0 ≤ g₀ ω)
    (hpos : ∀ i ω, 0 ≤ g i ω) (hf : ∀ ω, f ω ≤ c₀ * g₀ ω + ∑ i ∈ s, c i * g i ω)
    (hI₀ : ∫⁻ ω, ENNReal.ofReal (g₀ ω) ∂μ ≤ ENNReal.ofReal b₀)
    (hI : ∀ i ∈ s, ∫⁻ ω, ENNReal.ofReal (g i ω) ∂μ ≤ ENNReal.ofReal (b i)) :
    ∫⁻ ω, ENNReal.ofReal (f ω) ∂μ ≤ ENNReal.ofReal (c₀ * b₀ + ∑ i ∈ s, c i * b i) := by
  have hpt : ∀ ω, ENNReal.ofReal (f ω) ≤
      ENNReal.ofReal c₀ * ENNReal.ofReal (g₀ ω) + ∑ i ∈ s, ENNReal.ofReal (c i) * ENNReal.ofReal (g i ω) :=
    fun ω => by
      refine (ENNReal.ofReal_le_ofReal (hf ω)).trans_eq ?_
      rw [ENNReal.ofReal_add (mul_nonneg hc₀ (h0 ω)) (sum_nonneg fun i _ => mul_nonneg (hc i) (hpos i ω)),
        ENNReal.ofReal_mul hc₀, ENNReal.ofReal_sum_of_nonneg fun i _ => mul_nonneg (hc i) (hpos i ω)]
      simp only [ENNReal.ofReal_mul (hc _)]
  refine (lintegral_mono hpt).trans ?_
  rw [lintegral_add_left (hg₀.ennreal_ofReal.const_mul _),
    lintegral_finsetSum _ fun i _ => ((hg i).ennreal_ofReal.const_mul _), lintegral_const_mul _ hg₀.ennreal_ofReal]
  simp only [lintegral_const_mul _ (hg _).ennreal_ofReal]
  rw [ENNReal.ofReal_add (mul_nonneg hc₀ hb₀) (sum_nonneg fun i _ => mul_nonneg (hc i) (hb i)),
    ENNReal.ofReal_mul hc₀, ENNReal.ofReal_sum_of_nonneg fun i _ => mul_nonneg (hc i) (hb i)]
  simp only [ENNReal.ofReal_mul (hc _)]
  gcongr with i hi
  exact hI i hi

/-- AM–GM with weight t: x y ≤ t x² / 2 + y² / (2 t). -/
lemma mul_le_amgm {x y t : ℝ} (ht : 0 < t) : x * y ≤ t / 2 * x ^ 2 + y ^ 2 / (2 * t) := by
  have e : t / 2 * x ^ 2 + y ^ 2 / (2 * t) - x * y = (t * x - y) ^ 2 / (2 * t) := by
    field_simp
    ring
  have : 0 ≤ (t * x - y) ^ 2 / (2 * t) := by positivity
  linarith

end TensorEngine.Programs.ClipMom
