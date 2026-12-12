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

/-- Only the opposite-class pivots used by selected coordinates require control. -/
def DrivenOpp (S : Set ℕ) : Prop :=
  ∀ c < e.K, c ∈ S → ∀ t < c, cls e.mat e.tr t = oppClass e.mat e.tr c →
    (e.limit.pivotStar t ≠ 0 ∨ ProbRate
      (fun n => P {ω | (e.atParam (Θ n ω)).pivot n t (W.weights n ω) ≠ 0})) ∧
    PureGrowth (e.φ t) ((fun b => e.limit.mstar b), e.center) S

/-- Degree cap for local growth in a parameter neighbourhood. -/
def DegreeAtMost {A : Type*} [NormedAddCommGroup A] {k : ℕ}
    (d : ℕ) (f : A → (Fin k → ℝ) → ℝ) (a₀ : A) : Prop :=
  ∃ δ > 0, ∃ C ≥ (0 : ℝ), ∀ a u, ‖a - a₀‖ ≤ δ → |f a u| ≤ C * (1 + ‖u‖)^d

/-- A joint degree cap gives admissibility for any selected set. -/
lemma degree_admissible {A : Type*} [NormedAddCommGroup A] [MeasurableSpace A]
    {a q d : ℕ} {f : A → (Fin a → ℝ) → ℝ} {c : A} {z : (Fin a → ℝ) → Fin a → ℝ}
    (S : Set ℕ) (hq : q = 1 ∨ q = 2) (hd : q*d = 2)
    (hR : LocalRegAt f c z) (hD : DegreeAtMost d f c) : Admissible S q f c z := by
  obtain ⟨δ, hδ, C, hC, hb⟩ := hD
  have hexp : (d : ℝ) = 2 / (q : ℝ) := by
    have hq0 : (q : ℝ) ≠ 0 := by rcases hq with rfl | rfl <;> norm_num
    apply (eq_div_iff hq0).2
    rw [mul_comm, ← Nat.cast_mul, hd]
    norm_num
  refine ⟨hR, δ, hδ, C, 0, d, 0, hC, le_rfl, ?_, ?_⟩
  · rcases hq with rfl | rfl <;> norm_num
  intro m u hm
  classical
  have hpos (T : Set ℕ) : 0 ≤ maskedNorm T u := norm_nonneg _
  have hcoord (T : Set ℕ) (i : Fin a) (hi : (i : ℕ) ∈ T) : ‖u i‖ ≤ maskedNorm T u := by
    let v (j : Fin a) : ℝ := if (j : ℕ) ∈ T then u j else 0
    have hv : v i = u i := ite_eq_left hi
    calc
      ‖u i‖ = ‖v i‖ := congrArg norm hv.symm
      _ ≤ maskedNorm T u := norm_le_pi_norm v i
  have hs : ‖u‖ ≤ max (maskedNorm S u) (maskedNorm Sᶜ u) := by
    refine (pi_norm_le_iff_of_nonneg ((hpos S).trans (le_max_left _ _))).2 fun i => ?_
    by_cases hi : (i : ℕ) ∈ S
    · exact (hcoord S i hi).trans (le_max_left _ _)
    · exact (hcoord Sᶜ i hi).trans (le_max_right _ _)
  have hp : (1 + ‖u‖)^d ≤ (1 + maskedNorm S u)^d + (1 + maskedNorm Sᶜ u)^d := by
    rcases le_total (maskedNorm S u) (maskedNorm Sᶜ u) with h | h
    · rw [max_eq_right h] at hs
      exact (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hs) d).trans
        (le_add_of_nonneg_left (pow_nonneg (add_nonneg zero_le_one (hpos S)) d))
    · rw [max_eq_left h] at hs
      exact (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hs) d).trans
        (le_add_of_nonneg_right (pow_nonneg (add_nonneg zero_le_one (hpos Sᶜ)) d))
  have hz : Real.rpow (1 + maskedNorm Sᶜ u) 0 = 1 := Real.rpow_zero _
  have ht : Real.rpow (1 + maskedNorm Sᶜ u) (2 / (q : ℝ)) = (1 + maskedNorm Sᶜ u)^d := by
    rw [← hexp]
    exact Real.rpow_natCast _ _
  exact (hb m u hm).trans (mul_le_mul_of_nonneg_left
    (by rw [hz, ht, pow_zero, one_mul]; linarith) hC)

/-- Executed and frozen row discrepancies plus tightness on the selected prefix coordinates. -/
def DrivenStage (S : Set ℕ) (a : ℕ) : Prop :=
  (∀ b ≤ a, CvI ProbRate (fun _ => P)
    (fun n ω => (e.atParam (Θ n ω)).moment a b n (W.weights n ω)) (e.limit.mstar b)) ∧
  RowsClose (fun _ => P) (fun n ω => (e.atParam (Θ n ω)).rows a n (W.weights n ω))
    (fun n ω => e.limit.frozenRows a n (W.weights n ω)) ∧
  MaskedMomBdd (fun _ => P) S (fun n ω => (e.atParam (Θ n ω)).rows a n (W.weights n ω))

end TensorEngine.Programs.GenX.ParamControlled
