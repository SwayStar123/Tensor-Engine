import TensorEngine.Proofs.CLT.JointGaussian
import TensorEngine.Proofs.VardimRate.Initial

open MeasureTheory ProbabilityTheory Matrix Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.TPCor.GP.VariableWidth

open Programs VardimReal

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {T b r : ℕ}
  (I : GaussianInputs C) (S : Spec C) (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ)
  (cls : Fin r → C) (reader : Fin b → Fin r) (scale : Fin r → ℝ)
  (F : Fin b → (Fin (I.d + T) → ℝ) → ℝ)

abbrev Sample (N : C → ℕ) := I.Rows N × (WIdx S N → ℝ)

def coefficients (N : C → ℕ) (q : Sample I S N) :
    Matrix (Fin b) (Σ j : Fin r, Fin (N (cls j))) ℝ := fun a ji =>
  let c := cls ji.1
  let u := Fin.append (q.1 c ji.2) (history S c (I.executeWithInputs S φ N q.1 q.2 T) ji.2)
  if reader a = ji.1 then scale ji.1 * F a u / Real.sqrt (N c) else 0

def kernel : Matrix (Fin b) (Fin b) ℝ := fun a a' =>
  let j := reader a
  if j = reader a' then scale j ^ 2 * (I.encoded S φ).realLimit (fun _ => 1) (cls j)
    (I.encodedTest (cls j) (fun u => F a u * F a' u)) else 0

local notation "A" => coefficients I S φ cls reader scale F
local notation "G" => kernel I S φ cls reader scale F

theorem coefficients_measurable
    (hm : ∀ j < T, Measurable (fun u => S.σ j * φ j u)) (hF : ∀ a, Measurable (F a)) (N : C → ℕ) :
    Measurable (A N) := by
  sorry

variable (hf : S.Forward T) (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
  (hF : ∀ a, ∃ L p, Limits.PseudoLipschitz (F a) L p)
include hf hφ hF

/-- P72 Thm 1(2), R2 transfers its profile bounds to the full conditional covariance [L:3763-3786]. -/
theorem gram_profile (a a' : Fin b) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun N => I.inputLaw S N {q | ε ≤ |(A N q * (A N q).transpose) a a' - G a a'|} := by
  sorry

variable (N : ℕ → C → ℕ) (hN : ∀ m c, 0 < N m c)
include hN

theorem gram_cvp (hmin : Tendsto (fun m => minDim (N m)) atTop atTop) (a a' : Fin b) :
    CvP (fun m => I.inputLaw S (N m)) (fun m q => (A (N m) q * (A (N m) q).transpose) a a') (G a a') := by
  sorry

/-- TP1 `cor:GPConvergence` [L:538,3771,3873], PL networks and arbitrary diverging class widths (P72). -/
theorem gp_marginal (hmin : Tendsto (fun m => minDim (N m)) atTop atTop) :
    Matrix.PosSemidef G ∧
    TendstoInDistribution (fun m (p : Sample I S (N m) × ((Σ j : Fin r, Fin (N m (cls j))) → ℝ)) =>
      A (N m) p.1 *ᵥ p.2) atTop WithLp.ofLp
      (fun m => (I.inputLaw S (N m)).prod (stdG (Σ j : Fin r, Fin (N m (cls j)))))
      (multivariateGaussian 0 G) := by
  have hg := gram_cvp I S φ cls reader scale F hf hφ hF N hN hmin
  refine ⟨CLT.gram_limit_posSemidef (fun m => A (N m)) hg, ?_⟩
  exact CLT.gaussian_matrix_clt _ _ (fun m => coefficients_measurable I S φ cls reader scale F
    (fun j hj => by
      obtain ⟨_, _, h⟩ := hφ j hj
      exact h.continuous.measurable)
    (fun a => by
      obtain ⟨_, _, h⟩ := hF a
      exact h.continuous.measurable) (N m)) _
    hg

/-- Corrected TP1 [L:3811], all kernel entries converge a.s. on summable schedules (P72 Thm 1(3)). -/
theorem kernel_ae {s : ℕ} (hs : (∑' m, ((minDim (N m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (q : ∀ m, Ω → Sample I S (N m))
    (hq : ∀ m, MeasurePreserving (q m) ν (I.inputLaw S (N m))) :
    ∀ᵐ ω ∂ν, ∀ a a', Tendsto (fun m => (A (N m) (q m ω) * (A (N m) (q m ω)).transpose) a a')
      atTop (𝓝 (G a a')) := by
  apply ae_all_iff.2
  intro a
  apply ae_all_iff.2
  intro a'
  exact ProgramsAS.ae_tendsto_of_summable (fun ε hε =>
    (gram_profile I S φ cls reader scale F hf hφ hF a a' hε s).tsum_ne_top N hN hs)
    ν q (fun m => (hq m).measurable) (fun m => (hq m).map_eq)

end TensorEngine.TPCor.GP.VariableWidth
