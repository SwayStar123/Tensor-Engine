/- The iid standard Gaussian probability space the non-vacuity witnesses of the frozen-filter claims run on: n coordinates
   of `gaussPi`, read as the innovations `gxi n k` (zero beyond n). -/
import TensorEngine.Proofs.TrainedRules.WitnessSpace

open MeasureTheory ProbabilityTheory TensorEngine.Rules.Trained.Witness

namespace TensorEngine

abbrev GOm (n : ℕ) : Type := Fin n → ℝ

noncomputable instance (n : ℕ) : MeasureSpace (GOm n) := ⟨gaussPi (Fin n)⟩

instance (n : ℕ) : IsProbabilityMeasure (volume : Measure (GOm n)) := by
  show IsProbabilityMeasure (gaussPi (Fin n))
  infer_instance

/-- The k-th innovation: the k-th coordinate (zero for k ≥ n). -/
def gxi (n k : ℕ) (ω : GOm n) : ℝ := if h : k < n then ω ⟨k, h⟩ else 0

lemma gxi_eq {n k : ℕ} (hk : k < n) : gxi n k = fun ω => ω ⟨k, hk⟩ := by
  funext ω
  simp [gxi, hk]

lemma gxi_measurable (n k : ℕ) : Measurable (gxi n k) := by
  by_cases hk : k < n
  · rw [gxi_eq hk]
    exact measurable_pi_apply _
  · have : gxi n k = fun _ => 0 := by
      funext ω
      simp [gxi, hk]
    rw [this]
    exact measurable_const

lemma gxi_iIndep (n : ℕ) : iIndepFun (fun k : Fin n => gxi n k) := by
  have : (fun k : Fin n => gxi n k) = fun (k : Fin n) (ω : GOm n) => ω k := by
    funext k
    exact gxi_eq k.2
  rw [this]
  exact iIndep_coord

lemma gxi_indep {n i j : ℕ} (hi : i < n) (hj : j < n) (hij : i ≠ j) : IndepFun (gxi n i) (gxi n j) := by
  rw [gxi_eq hi, gxi_eq hj]
  exact iIndep_coord.indepFun (fun h => hij (congrArg Fin.val h))

lemma gxi_law (n : ℕ) (k : Fin n) : HasLaw (gxi n k) (gaussianReal 0 1) volume := by
  rw [gxi_eq k.2]
  exact hasLaw_coord k

lemma gxi_memLp {n k : ℕ} (hk : k < n) : MemLp (gxi n k) 2 := by
  rw [gxi_eq hk]
  exact memLp_coord (⟨k, hk⟩ : Fin n)

lemma gxi_mean {n k : ℕ} (hk : k < n) : ∫ ω, gxi n k ω = 0 := by
  show ∫ ω, gxi n k ω ∂(gaussPi (Fin n)) = 0
  simp only [gxi_eq hk]
  exact integral_coord (⟨k, hk⟩ : Fin n)

lemma gxi_sq {n k : ℕ} (hk : k < n) : ∫ ω, gxi n k ω ^ 2 = 1 := by
  show ∫ ω, gxi n k ω ^ 2 ∂(gaussPi (Fin n)) = 1
  simp only [gxi_eq hk]
  exact integral_coord_sq (⟨k, hk⟩ : Fin n)

end TensorEngine
