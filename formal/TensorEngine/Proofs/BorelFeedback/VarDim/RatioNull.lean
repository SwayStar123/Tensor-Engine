import TensorEngine.Proofs.BorelFeedback.VarDim.Hypotheses

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool}
variable {φ : (k : ℕ) → Row k → ℝ} {σ τ : Fin (2*M) → ℝ} {γ δ : ℕ → ℝ}

/-- Both population measures have the same null sets. -/
def SameNull {α : Type*} [MeasurableSpace α] (μ ν : Measure α) : Prop := μ ≪ ν ∧ ν ≪ μ

local notation "s₁" => (fun j => σ (cls mat tr j))
local notation "s₂" => (fun j => τ (cls mat tr j))
local notation "μ₁" => limLaw mat tr s₁ φ γ
local notation "μ₂" => limLaw mat tr s₂ φ δ

/-- Reweighting an orientation block does not affect exact input span relations under equivalent prefix laws. -/
lemma same_null_step_regression (hφ : ∀ k, Measurable (φ k)) (hg : ∀ k, PolyBounded (φ k))
    (hσ : ∀ w, σ w ≠ 0) (hτ : ∀ w, τ w ≠ 0) (k : ℕ) (h : SameNull (μ₁ k) (μ₂ k)) :
    (∀ w, retained mat tr s₁ φ (μ₁ k) w = retained mat tr s₂ φ (μ₂ k) w) ∧
    (qStar mat tr s₁ φ (μ₁ k) = 0 ↔ qStar mat tr s₂ φ (μ₂ k) = 0) ∧
    (qStar mat tr s₁ φ (μ₁ k) = 0 → cStar mat tr s₁ φ (μ₁ k) = cStar mat tr s₂ φ (μ₂ k)) := by
  sorry

/-- The zero step is the same graph map; the positive step has fibre laws equivalent to Lebesgue. -/
lemma same_null_gaussian_step (hφ : ∀ k, Measurable (φ k)) (hg : ∀ k, PolyBounded (φ k))
    (k : ℕ) (h : SameNull (μ₁ k) (μ₂ k))
    (hret : ∀ w, retained mat tr s₁ φ (μ₁ k) w = retained mat tr s₂ φ (μ₂ k) w)
    (hq : qStar mat tr s₁ φ (μ₁ k) = 0 ↔ qStar mat tr s₂ φ (μ₂ k) = 0)
    (hc : qStar mat tr s₁ φ (μ₁ k) = 0 → cStar mat tr s₁ φ (μ₁ k) = cStar mat tr s₂ φ (μ₂ k)) :
    SameNull (μ₁ (k+1)) (μ₂ (k+1)) := by
  sorry

/-- Measurable pushforwards preserve mutual absolute continuity. -/
lemma same_null_map {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    {μ ν : Measure α} {g : α → β} (h : SameNull μ ν) (hg : Measurable g) :
    SameNull (μ.map g) (ν.map g) := by
  sorry

/-- P446 2.2: arbitrary cross factors, nonzero class scales, and class laws given by mask pushforwards. -/
theorem vardim_null_ratio_invariance (hφ : ∀ k, Measurable (φ k)) (hg : ∀ k, PolyBounded (φ k))
    (hσ : ∀ w, σ w ≠ 0) (hτ : ∀ w, τ w ≠ 0) (k : ℕ) :
    SameNull (μ₁ k) (μ₂ k) ∧
    (∀ w, retained mat tr s₁ φ (μ₁ k) w = retained mat tr s₂ φ (μ₂ k) w) ∧
    (qStar mat tr s₁ φ (μ₁ k) = 0 ↔ qStar mat tr s₂ φ (μ₂ k) = 0) ∧
    (qStar mat tr s₁ φ (μ₁ k) = 0 → cStar mat tr s₁ φ (μ₁ k) = cStar mat tr s₂ φ (μ₂ k)) ∧
    (∀ {C : Type} [DecidableEq C] (out : ℕ → C) (c : C),
      SameNull ((μ₁ k).map (fun u j => if out j = c then u j else (0 : ℝ) : Row k → Row k))
        ((μ₂ k).map (fun u j => if out j = c then u j else (0 : ℝ) : Row k → Row k))) := by
  have hl (i : ℕ) : SameNull (μ₁ i) (μ₂ i) := by
    induction i with
    | zero => exact ⟨Measure.AbsolutelyContinuous.rfl, Measure.AbsolutelyContinuous.rfl⟩
    | succ i hi =>
      obtain ⟨hr,hq,hc⟩ := same_null_step_regression hφ hg hσ hτ i hi
      exact same_null_gaussian_step hφ hg i hi hr hq hc
  obtain ⟨hr,hq,hc⟩ := same_null_step_regression hφ hg hσ hτ k (hl k)
  refine ⟨hl k, hr, hq, hc, ?_⟩
  intro C _ out c
  apply same_null_map (hl k)
  exact measurable_pi_iff.2 fun j => by
    split_ifs <;> first | exact measurable_pi_apply j | exact measurable_const

section Prefix

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C]
variable {S : Spec C} {T : ℕ} {r : C → ℝ}

/-- Local measurable prefix support on the dummy padded rows, before taking the output-class mask. -/
def LocalPrefixSupport (S : Spec C) (T : ℕ) (r : C → ℝ) (s : ℕ) : Prop :=
    ∃ Ω : ∀ n : PosProfile C, Set (Fin (Width n) → Row T), (∀ n, MeasurableSet (Ω n)) ∧
      (∀ n, RestrictedAC (Limits.weightLaw (Width n) T)
        (limLaw S.mat S.tr (fun a => localScale S r (cls S.mat S.tr a)) (rowGate S T) (localTheta S S.tr r) T)
        (Ω n) (fun i E => GenX.resGen S.mat S.tr (paddedInput S T n.1) T E i)) ∧
      ∃ U ∈ 𝓝 r, ∃ B : ℝ≥0∞, B ≠ ⊤ ∧
        ∀ n : PosProfile C, VardimRate.minimumRatios n.1 ∈ U →
          Limits.weightLaw (Width n) T (Ω n)ᶜ ≤ B / (minDim n.1 : ℝ≥0∞) ^ s

/-- P446 2.3 prefix extraction: use P76's padded rows, before cropping to an active window. -/
theorem vardim_local_prefix_event (P : MeasProgram S T) (hr : ∀ b, 0 < r b)
    {A : (k : ℕ) → (Row k → ℝ) → Prop}
    (hA : TestClass S.mat S.tr (fun a => localScale S r (cls S.mat S.tr a))
      (rowGate S T) (localTheta S S.tr r) A) (s : ℕ) : LocalPrefixSupport S T r s := by
  obtain ⟨Ω, hm, hrate, hac⟩ := (prefixInvariant_all
    (vardimDesign (fun _ _ => rfl) P (fun w => (localScale_pos hr w).ne') (localLimits hr))
    (measurable_rowGate S P) hA T).event
  obtain ⟨B,hB,h⟩ := hrate s
  obtain ⟨U,hU,hs⟩ := mem_comap.1 h
  exact ⟨Ω, hm, hac, U, hU, B, hB, fun n hn => @hs n hn⟩

end Prefix
end TensorEngine.BorelFeedback.VarDim
