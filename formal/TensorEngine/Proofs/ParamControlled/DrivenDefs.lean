-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.ExternalDefs
import TensorEngine.Proofs.ParamControlled.FrozenExecution

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

/-- The executed input map, including any upstream moment reads, is Θ-free before the selected use. -/
def PrefixFree (S : Set ℕ) : Prop :=
  ∀ c < e.K, c ∈ S → ∀ a ≤ c, ∀ θ n (G : Fin n → Fin a → ℝ) i,
    xin (xM e.σ (e.atParam θ).φ (e.atParam θ).ψ) G a i =
      xin (xM e.σ e.limit.φ e.limit.ψ) G a i

/-- The R3 pivot condition applies to the driven program, only for needed opposite classes. -/
def DrivenOpp (S : Set ℕ) : Prop :=
  ∀ c < e.K, c ∈ S → ∀ t < c, cls e.mat e.tr t = oppClass e.mat e.tr c →
    (e.limit.pivotStar t ≠ 0 ∨ ProbRate
      (fun n => P {ω | (e.atParam (Θ n ω)).pivot n t (W.weights n ω) ≠ 0})) ∧
    PureGrowth (e.φ t) ((fun b => e.limit.mstar b), e.center) S

/-- Degree cap for local growth in a parameter neighbourhood. -/
def DegreeAtMost {A : Type*} [NormedAddCommGroup A] {k : ℕ}
    (d : ℕ) (f : A → (Fin k → ℝ) → ℝ) (a₀ : A) : Prop :=
  ∃ δ > 0, ∃ C ≥ (0 : ℝ), ∀ a u, ‖a - a₀‖ ≤ δ → |f a u| ≤ C * (1 + ‖u‖)^d

lemma empty_admissible {A : Type*} [NormedAddCommGroup A] [MeasurableSpace A] {k q d : ℕ}
    {f : A → (Fin k → ℝ) → ℝ} {a₀ : A} {z : (Fin k → ℝ) → Fin k → ℝ}
    (hr : LocalRegAt f a₀ z) (hg : DegreeAtMost d f a₀) (hq : q = 1 ∨ q = 2) (hd : q*d = 2) :
    Admissible ∅ q f a₀ z := by
  obtain ⟨δ, hδ, C, hC, hb⟩ := hg
  have hexp : (d : ℝ) = 2 / (q : ℝ) := by
    have hq0 : (q : ℝ) ≠ 0 := by rcases hq with rfl | rfl <;> norm_num
    apply (eq_div_iff hq0).2
    rw [mul_comm, ← Nat.cast_mul, hd]
    norm_num
  refine ⟨hr, δ, hδ, C, 0, 0, 0, hC, le_rfl, ?_, ?_⟩
  · rcases hq with rfl | rfl <;> norm_num
  intro a u ha
  apply (hb a u ha).trans
  have hu : maskedNorm (∅ : Set ℕ)ᶜ u = ‖u‖ := by simp [maskedNorm]
  have hcrit : Real.rpow (1 + ‖u‖) (2 / (q : ℝ)) = (1 + ‖u‖)^d := by
    rw [← hexp]
    exact Real.rpow_natCast _ _
  have hzero : Real.rpow (1 + ‖u‖) 0 = 1 := Real.rpow_zero _
  simp only [hu, pow_zero, hzero, hcrit, mul_one]
  exact mul_le_mul_of_nonneg_left (by linarith) hC

/-- Executed and frozen row discrepancies plus tightness on the selected prefix coordinates. -/
def DrivenStage (S : Set ℕ) (a : ℕ) : Prop :=
  (∀ b ≤ a, CvI ProbRate (fun _ => P)
    (fun n ω => (e.atParam (Θ n ω)).moment a b n (W.weights n ω)) (e.limit.mstar b)) ∧
  RowsClose (fun _ => P) (fun n ω => (e.atParam (Θ n ω)).rows a n (W.weights n ω))
    (fun n ω => e.limit.frozenRows a n (W.weights n ω)) ∧
  MaskedMomBdd (fun _ => P) S (fun n ω => (e.atParam (Θ n ω)).rows a n (W.weights n ω))

end TensorEngine.Programs.GenX.ParamControlled
