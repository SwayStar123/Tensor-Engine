import TensorEngine.Proofs.BorelFeedback.ReducedAppendLaw
import TensorEngine.Proofs.BorelFeedback.VarDim.Model
import TensorEngine.Proofs.BorelFeedback.VarDim.NullRegression
import TensorEngine.Proofs.VardimRate.BorelLocal

open Filter MeasureTheory ProbabilityTheory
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
  have T₁ := polyClass (mat := mat) (tr := tr) (σ := s₁) (θ := γ) hφ hg
  have T₂ := polyClass (mat := mat) (tr := tr) (σ := s₂) (θ := δ) hφ hg
  have L₁ := fun j => T₁.memLp_inp (k := k) hφ j
  have L₂ := fun j => T₂.memLp_inp (k := k) hφ j
  have hr (w : Fin (2*M)) : retained mat tr s₁ φ (μ₁ k) w = retained mat tr s₂ φ (μ₂ k) w := by
    ext j
    simp only [mem_retained_iff]
    constructor
    · rintro ⟨hj,hw,hp⟩
      exact ⟨hj,hw,fun hz => hp (zero_pivot_change_measure hj L₂ L₁ (hτ _) h.1 hz)⟩
    · rintro ⟨hj,hw,hp⟩
      exact ⟨hj,hw,fun hz => hp (zero_pivot_change_measure hj L₁ L₂ (hσ _) h.2 hz)⟩
  let J := retained mat tr s₁ φ (μ₁ k) (cls mat tr k)
  have hj₁ (j : ℕ) (hj : j ∈ J) : j ≤ k ∧ cls mat tr j = cls mat tr k := by
    have hm := mem_retained_iff.1 hj
    exact ⟨hm.1.le,hm.2.1⟩
  have hj₂ : J ⊆ retained mat tr s₂ φ (μ₂ k) (cls mat tr k) := by
    simpa only [← hr (cls mat tr k), J] using (Finset.Subset.refl J)
  have e12 (h₀ : qStar mat tr s₁ φ (μ₁ k) = 0) :
      ∀ᵐ u ∂(μ₂ k), inp s₂ φ k k u =
        ∑ j ∈ J, cStar mat tr s₁ φ (μ₁ k) j * inp s₂ φ k j u := by
    apply inp_relation_change_measure le_rfl J hj₁ (hσ _) h.2
    filter_upwards [resStar_ae_zero (T₁.integrable_resStar_sq hφ) h₀] with u hu
    exact sub_eq_zero.mp hu
  have c12 (h₀ : qStar mat tr s₁ φ (μ₁ k) = 0) :
      cStar mat tr s₁ φ (μ₁ k) = cStar mat tr s₂ φ (μ₂ k) := by
    have hu := exact_coefficients_of_ae (μ₂ k) J hj₂ L₂ (cStar mat tr s₁ φ (μ₁ k)) (e12 h₀)
    funext j
    by_cases hj : j ∈ J
    · simpa only [cStar, ← hr (cls mat tr k), J] using hu j hj
    · have hj' : j ∉ retained mat tr s₂ φ (μ₂ k) (cls mat tr k) := by rwa [← hr]
      exact (solveMat_of_not_mem hj).trans (solveMat_of_not_mem hj').symm
  refine ⟨hr, ⟨?_, ?_⟩, c12⟩
  · intro hz
    unfold qStar
    refine (integral_congr_ae (g := fun _ => 0) ?_).trans (by simp)
    filter_upwards [e12 hz] with u hu
    rw [c12 hz] at hu
    dsimp only [J] at hu
    rw [hr (cls mat tr k)] at hu
    simp [resStar, hu]
  · intro hz
    have e : ∀ᵐ u ∂(μ₁ k), inp s₁ φ k k u =
        ∑ j ∈ J, cStar mat tr s₂ φ (μ₂ k) j * inp s₁ φ k j u := by
      apply inp_relation_change_measure le_rfl J hj₁ (hτ _) h.1
      filter_upwards [resStar_ae_zero (T₂.integrable_resStar_sq hφ) hz] with u hu
      unfold resStar at hu
      have hzero' := sub_eq_zero.mp hu
      rwa [← hr (cls mat tr k)] at hzero'
    have hc : ∀ j ∈ J, cStar mat tr s₂ φ (μ₂ k) j = cStar mat tr s₁ φ (μ₁ k) j :=
      exact_coefficients_of_ae (μ₁ k) J subset_rfl L₁ _ e
    unfold qStar
    refine (integral_congr_ae (g := fun _ => 0) ?_).trans (by simp)
    filter_upwards [e] with u hu
    have hs : (∑ j ∈ J, cStar mat tr s₂ φ (μ₂ k) j * inp s₁ φ k j u) =
        ∑ j ∈ J, cStar mat tr s₁ φ (μ₁ k) j * inp s₁ φ k j u :=
      Finset.sum_congr rfl fun j hj => by rw [hc j hj]
    rw [hs] at hu
    dsimp only [J] at hu
    simp [resStar, hu]

/-- Measurable pushforwards preserve mutual absolute continuity. -/
lemma same_null_map {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    {μ ν : Measure α} {g : α → β} (h : SameNull μ ν) (hg : Measurable g) :
    SameNull (μ.map g) (ν.map g) := by
  constructor
  · intro A hA
    obtain ⟨B, hAB, hB, hνB⟩ := exists_measurable_superset_of_null hA
    refine measure_mono_null hAB ?_
    rw [Measure.map_apply hg hB]
    apply h.1
    rwa [← Measure.map_apply hg hB]
  · intro A hA
    obtain ⟨B, hAB, hB, hμB⟩ := exists_measurable_superset_of_null hA
    refine measure_mono_null hAB ?_
    rw [Measure.map_apply hg hB]
    apply h.2
    rwa [← Measure.map_apply hg hB]

/-- The zero step is the same graph map; the positive step has fibre laws equivalent to Lebesgue. -/
lemma same_null_gaussian_step (hφ : ∀ k, Measurable (φ k)) (hg : ∀ k, PolyBounded (φ k))
    (k : ℕ) (h : SameNull (μ₁ k) (μ₂ k))
    (hret : ∀ w, retained mat tr s₁ φ (μ₁ k) w = retained mat tr s₂ φ (μ₂ k) w)
    (hq : qStar mat tr s₁ φ (μ₁ k) = 0 ↔ qStar mat tr s₂ φ (μ₂ k) = 0)
    (hc : qStar mat tr s₁ φ (μ₁ k) = 0 → cStar mat tr s₁ φ (μ₁ k) = cStar mat tr s₂ φ (μ₂ k)) :
    SameNull (μ₁ (k+1)) (μ₂ (k+1)) := by
  suffices he : ∀ A : Set (Row (k+1)), MeasurableSet A → (μ₁ (k+1) A = 0 ↔ μ₂ (k+1) A = 0) by
    constructor
    · intro A hA
      obtain ⟨B, hAB, hB, hz⟩ := exists_measurable_superset_of_null hA
      exact measure_mono_null hAB ((he B hB).2 hz)
    · intro A hA
      obtain ⟨B, hAB, hB, hz⟩ := exists_measurable_superset_of_null hA
      exact measure_mono_null hAB ((he B hB).1 hz)
  intro A hA
  by_cases hz : qStar mat tr s₁ φ (μ₁ k) = 0
  · have h₁ := (polyClass (mat := mat) (tr := tr) (σ := s₁) (θ := γ) hφ hg).integrable_resStar_sq (k := k) hφ
    have h₂ := (polyClass (mat := mat) (tr := tr) (σ := s₂) (θ := δ) hφ hg).integrable_resStar_sq (k := k) hφ
    have hrow : zeroRow (mat := mat) (tr := tr) (σ := s₁) (φ := φ) (μ₁ k) =
        zeroRow (mat := mat) (tr := tr) (σ := s₂) (φ := φ) (μ₂ k) := by
      funext x
      simp only [zeroRow, hret, hc hz]
    rw [limLaw_succ_apply_of_qStar_eq_zero hφ h₁ hz hA,
      limLaw_succ_apply_of_qStar_eq_zero hφ h₂ (hq.1 hz) hA, hrow]
    exact ⟨fun hz => h.2 hz, fun hz => h.1 hz⟩
  · have hn₁ : (0 : ℝ) ≤ qStar mat tr s₁ φ (μ₁ k) := integral_nonneg fun _ => sq_nonneg _
    have hn₂ : (0 : ℝ) ≤ qStar mat tr s₂ φ (μ₂ k) := integral_nonneg fun _ => sq_nonneg _
    have hq₁ := (Real.sqrt_pos.2 (lt_of_le_of_ne hn₁ (Ne.symm hz))).ne'
    have hq₂ := (Real.sqrt_pos.2 (lt_of_le_of_ne hn₂ (Ne.symm (fun h₂ => hz (hq.2 h₂))))).ne'
    let m₁ := meanStar mat tr s₁ φ γ (μ₁ k)
    let m₂ := meanStar mat tr s₂ φ δ (μ₂ k)
    let f₁ := fun x : Row k × ℝ => (x.1, m₁ x.1 + √(qStar mat tr s₁ φ (μ₁ k)) * x.2)
    let f₂ := fun x : Row k × ℝ => (x.1, m₂ x.1 + √(qStar mat tr s₂ φ (μ₂ k)) * x.2)
    have hm₁ : Measurable m₁ := measurable_meanStar hφ _
    have hm₂ : Measurable m₂ := measurable_meanStar hφ _
    have hf₁ : Measurable f₁ := measurable_fst.prodMk
      ((hm₁.comp measurable_fst).add (measurable_const.mul measurable_snd))
    have hf₂ : Measurable f₂ := measurable_fst.prodMk
      ((hm₂.comp measurable_fst).add (measurable_const.mul measurable_snd))
    have hn₁ := gaussian_append_null_sets (μ₁ k) (u := id) measurable_id hm₁ hq₁
    have hn₂ := gaussian_append_null_sets (μ₂ k) (u := id) measurable_id hm₂ hq₂
    simp only [Measure.map_id] at hn₁ hn₂
    have hprod : SameNull (((μ₁ k).prod (gaussianReal 0 1)).map f₁)
        (((μ₂ k).prod (gaussianReal 0 1)).map f₂) :=
      ⟨hn₁.1.trans ((h.1.prod Measure.AbsolutelyContinuous.rfl).trans hn₂.2),
        hn₂.1.trans ((h.2.prod Measure.AbsolutelyContinuous.rfl).trans hn₁.2)⟩
    let pack : Row k × ℝ → Row (k+1) := fun x => Fin.snoc x.1 x.2
    have hmap := same_null_map hprod (measurable_snoc k)
    change SameNull (((μ₁ k).prod (gaussianReal 0 1)).map f₁ |>.map pack)
      (((μ₂ k).prod (gaussianReal 0 1)).map f₂ |>.map pack) at hmap
    rw [Measure.map_map (measurable_snoc k) hf₁, Measure.map_map (measurable_snoc k) hf₂] at hmap
    have hstep : SameNull (μ₁ (k+1)) (μ₂ (k+1)) := hmap
    exact ⟨fun hz => hstep.2 hz, fun hz => hstep.1 hz⟩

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
