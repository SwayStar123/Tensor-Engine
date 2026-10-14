/- Round 3, composition: an L-layer MLP at init (any depth, any widths), exact second moments by induction over the
   layers with conditioning on the earlier layers (a filtration argument: layer l's pre-activation is measurable
   w.r.t. the σ-algebra of W_0 .. W_l, which is independent of W_{l+1}).

   Network (widths n 0 (input), n 1, n 2, ...; layer l maps width n l to n (l + 1)):
     h 0 = linear (k 0) W_0 x,   h (l + 1) = linear (k (l + 1)) W_{l+1} (act ∘ h l).
   Proved: every h l is square-integrable, W_{l+1} ⟂ h l, the exact one-layer step
   E (h (l+1))_i² = k² s² Σ_j E act(h l j)² (any measurable act with act(z)² ≤ C z²), the bound
   E (h l)_i² ≤ k0² s0² |x|² Π_t (k² s² n C), and, for act in the flip class act(z)² + act(-z)² = c z² with
   symmetric weight laws, E act(h)² = (c/2) E h² and the closed form with C replaced by c/2 (exact). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.Composition3.Layer

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace Comp3

open Ops

set_option linter.unusedSectionVars false

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- The σ-algebra of the first l + 1 weight matrices. -/
abbrev pastSigma {β : ℕ → Type*} [mβ : ∀ l, MeasurableSpace (β l)] (W : (l : ℕ) → Ω → β l) (l : ℕ) :
    MeasurableSpace Ω :=
  ⨆ j ∈ Set.Iic l, MeasurableSpace.comap (W j) (mβ j)

/-- W_{l+1} is independent of anything measurable w.r.t. the σ-algebra of W_0 .. W_l. -/
theorem indepFun_of_pastSigma {β : ℕ → Type*} [mβ : ∀ l, MeasurableSpace (β l)] {γ : Type*} [MeasurableSpace γ]
    (W : (l : ℕ) → Ω → β l) (hWm : ∀ j, Measurable (W j)) (hind : iIndepFun W) (y : Ω → γ) (l : ℕ)
    (hy : @Measurable Ω γ (pastSigma W l) _ y) : IndepFun (W (l + 1)) y := by
  have hiI : iIndep (fun j => MeasurableSpace.comap (W j) (mβ j)) volume := (iIndepFun_iff_iIndep _ _ _).mp hind
  have hI := indep_iSup_of_disjoint (fun j => (hWm j).comap_le) hiI (S := {l + 1}) (T := Set.Iic l)
    (by simp)
  rw [IndepFun_iff_Indep]
  exact indep_of_indep_of_le_right (indep_of_indep_of_le_left hI (le_iSup₂_of_le (l + 1) rfl le_rfl)) hy.comap_le

section DeepMlp

variable (n : ℕ → ℕ) (k s : ℕ → ℝ) (act : ℝ → ℝ) (x : Fin (n 0) → ℝ)
  (W : (l : ℕ) → Ω → Fin (n (l + 1)) → Fin (n l) → ℝ) (h : (l : ℕ) → Ω → Fin (n (l + 1)) → ℝ)

/-- The map (pre-activation of layer l, W_{l+1}) ↦ pre-activation of layer l + 1. -/
theorem measurable_deep_step (l : ℕ) (kk : ℝ) (hact : Measurable act) :
    Measurable (fun q : (Fin (n (l + 1)) → ℝ) × (Fin (n (l + 2)) → Fin (n (l + 1)) → ℝ) =>
      Ops.linear kk q.2 (fun j => act (q.1 j))) := by
  rw [show (fun q : (Fin (n (l + 1)) → ℝ) × (Fin (n (l + 2)) → Fin (n (l + 1)) → ℝ) =>
      Ops.linear kk q.2 (fun j => act (q.1 j))) = fun q i => (∑ j, q.2 i j * act (q.1 j)) * kk from
    funext fun q => funext fun i => linear_apply _ _ _ _]
  fun_prop

theorem deep_past_measurable (hact : Measurable act)
    (h0 : ∀ ω, h 0 ω = Ops.linear (k 0) (W 0 ω) x)
    (hrec : ∀ l ω, h (l + 1) ω = Ops.linear (k (l + 1)) (W (l + 1) ω) (fun j => act (h l ω j))) :
    ∀ l, @Measurable Ω _ (pastSigma W l) _ (h l) := by
  intro l
  induction l with
  | zero =>
    have hW0 : @Measurable Ω _ (pastSigma W 0) _ (W 0) :=
      Measurable.of_comap_le (le_iSup₂_of_le 0 (Set.mem_Iic.mpr le_rfl) le_rfl)
    have hF : Measurable (fun M : Fin (n 1) → Fin (n 0) → ℝ => Ops.linear (k 0) M x) := by
      rw [show (fun M : Fin (n 1) → Fin (n 0) → ℝ => Ops.linear (k 0) M x)
          = fun M i => (∑ j, M i j * x j) * k 0 from funext fun M => funext fun i => linear_apply _ _ _ _]
      fun_prop
    rw [show h 0 = fun ω => Ops.linear (k 0) (W 0 ω) x from funext h0]
    exact hF.comp hW0
  | succ l ih =>
    have hx : @Measurable Ω _ (pastSigma W (l + 1)) _ (h l) :=
      ih.mono (biSup_mono fun j (hj : j ≤ l) => (show j ≤ l + 1 by omega)) le_rfl
    have hW : @Measurable Ω _ (pastSigma W (l + 1)) _ (W (l + 1)) :=
      Measurable.of_comap_le (le_iSup₂_of_le (l + 1) (Set.mem_Iic.mpr le_rfl) le_rfl)
    rw [show h (l + 1) = fun ω => Ops.linear (k (l + 1)) (W (l + 1) ω) (fun j => act (h l ω j)) from funext (hrec l)]
    exact (measurable_deep_step n act l (k (l + 1)) hact).comp (hx.prodMk hW)

/-- The deep MLP at init: square-integrability, the conditioning (W_{l+1} ⟂ h l), the exact one-layer step and the
    bound for act(z)² ≤ C z², and the exact closed form for the flip class with symmetric weight laws. -/
theorem deep_mlp_init (C c : ℝ) (hact : Measurable act) (hC : ∀ z, act z ^ 2 ≤ C * z ^ 2)
    (hWm : ∀ l, Measurable (W l)) (hind : iIndepFun W)
    (hL2 : ∀ l i j, MemLp (fun ω => W l ω i j) 2) (hrow : ∀ l i, iIndepFun (fun j ω => W l ω i j))
    (hmean : ∀ l i j, ∫ ω, W l ω i j = 0) (hvar : ∀ l i j, ∫ ω, (W l ω i j) ^ 2 = s l ^ 2)
    (h0 : ∀ ω, h 0 ω = Ops.linear (k 0) (W 0 ω) x)
    (hrec : ∀ l ω, h (l + 1) ω = Ops.linear (k (l + 1)) (W (l + 1) ω) (fun j => act (h l ω j))) :
    (∀ l i, MemLp (fun ω => h l ω i) 2) ∧
    (∀ l, IndepFun (W (l + 1)) (h l)) ∧
    (∀ l i, ∫ ω, (h (l + 1) ω i) ^ 2 = k (l + 1) ^ 2 * (s (l + 1) ^ 2 * ∑ j, ∫ ω, act (h l ω j) ^ 2)) ∧
    (∀ l i, ∫ ω, (h l ω i) ^ 2 ≤ k 0 ^ 2 * (s 0 ^ 2 * ∑ j, x j ^ 2)
        * ∏ t ∈ Finset.range l, (k (t + 1) ^ 2 * (s (t + 1) ^ 2 * ((n (t + 1) : ℝ) * C)))) ∧
    ((∀ z, act z ^ 2 + act (-z) ^ 2 = c * z ^ 2) →
      (∀ l i j, Measure.map (fun ω => -W l ω i j) volume = Measure.map (fun ω => W l ω i j) volume) →
      (∀ l j, ∫ ω, act (h l ω j) ^ 2 = c / 2 * ∫ ω, (h l ω j) ^ 2) ∧
      (∀ l i, ∫ ω, (h l ω i) ^ 2 = k 0 ^ 2 * (s 0 ^ 2 * ∑ j, x j ^ 2)
        * ∏ t ∈ Finset.range l, (k (t + 1) ^ 2 * (s (t + 1) ^ 2 * ((n (t + 1) : ℝ) * (c / 2)))))) := by
  have hpast := deep_past_measurable n k act x W h hact h0 hrec
  have hhm : ∀ l, Measurable (h l) := fun l =>
    (hpast l).mono (iSup₂_le fun j _ => (hWm j).comap_le) le_rfl
  have hindep : ∀ l, IndepFun (W (l + 1)) (h l) := fun l => indepFun_of_pastSigma W hWm hind (h l) l (hpast l)
  have hWij : ∀ l i j, Measurable (fun ω => W l ω i j) := fun l i j =>
    (measurable_pi_apply j).comp ((measurable_pi_apply i).comp (hWm l))
  -- the row of layer l + 1 against the activations of layer l
  have hrowY : ∀ l i, IndepFun (fun ω j => W (l + 1) ω i j) (fun ω j => act (h l ω j)) := fun l i =>
    (hindep l).comp (φ := fun M : Fin (n (l + 2)) → Fin (n (l + 1)) → ℝ => M i)
      (ψ := fun v : Fin (n (l + 1)) → ℝ => fun j => act (v j)) (measurable_pi_apply i)
      (Measurable.of_eval fun j => hact.comp (measurable_pi_apply j))
  have hunc : ∀ l i, ∀ j j', j ≠ j' → ∫ ω, W l ω i j * W l ω i j' = 0 := fun l i =>
    uncorrelated_of_iIndep (fun j ω => W l ω i j) (hL2 l i) (hrow l i) (hmean l i)
  have hstepEq : ∀ l ω i, h (l + 1) ω i = (∑ j, W (l + 1) ω i j * act (h l ω j)) * k (l + 1) := by
    intro l ω i; rw [hrec l ω]; simp only [linear_apply]
  have h0Eq : ∀ ω i, h 0 ω i = (∑ j, W 0 ω i j * x j) * k 0 := by
    intro ω i; rw [h0 ω]; simp only [linear_apply]
  -- (0) square-integrability
  have hmem : ∀ l i, MemLp (fun ω => h l ω i) 2 := by
    intro l
    induction l with
    | zero =>
      intro i
      simp_rw [h0Eq]
      exact (memLp_finsetSum _ fun j _ => (hL2 0 i j).mul_const (x j)).mul_const _
    | succ l ih =>
      intro i
      simp_rw [hstepEq l]
      exact layer_memLp (k (l + 1)) (fun j ω => W (l + 1) ω i j) (fun j ω => act (h l ω j)) (hL2 (l + 1) i)
        (fun j => act_memLp_of_sq_le act hact C hC _ (ih j)) (hrowY l i)
  -- the exact one-layer step
  have hstep : ∀ l i, ∫ ω, (h (l + 1) ω i) ^ 2 = k (l + 1) ^ 2 * (s (l + 1) ^ 2 * ∑ j, ∫ ω, act (h l ω j) ^ 2) := by
    intro l i
    simp_rw [hstepEq l]
    exact layer_second_moment (k (l + 1)) (s (l + 1)) (fun j ω => W (l + 1) ω i j) (fun j ω => act (h l ω j))
      (hL2 (l + 1) i) (fun j => act_memLp_of_sq_le act hact C hC _ (hmem l j)) (hrowY l i) (hunc (l + 1) i)
      (hvar (l + 1) i)
  have hfirst : ∀ i, ∫ ω, (h 0 ω i) ^ 2 = k 0 ^ 2 * (s 0 ^ 2 * ∑ j, x j ^ 2) := by
    intro i
    simp_rw [h0Eq]
    have := layer_second_moment (k 0) (s 0) (fun j ω => W 0 ω i j) (fun j _ => x j) (hL2 0 i)
      (fun j => memLp_const (x j)) (indepFun_const_right _ _) (hunc 0 i) (hvar 0 i)
    simpa using this
  have hC0 : 0 ≤ C := by
    have := hC 1
    nlinarith [sq_nonneg (act 1)]
  refine ⟨hmem, hindep, hstep, ?_, ?_⟩
  · -- the bound, by induction
    intro l
    induction l with
    | zero => intro i; simp [hfirst i]
    | succ l ih =>
      intro i
      rw [hstep l i, Finset.prod_range_succ]
      have hb : ∀ j, ∫ ω, act (h l ω j) ^ 2 ≤ C * (k 0 ^ 2 * (s 0 ^ 2 * ∑ j, x j ^ 2)
          * ∏ t ∈ Finset.range l, (k (t + 1) ^ 2 * (s (t + 1) ^ 2 * ((n (t + 1) : ℝ) * C)))) := fun j =>
        (act_sq_le_of_sq_le act hact C hC _ (hmem l j)).trans (mul_le_mul_of_nonneg_left (ih j) hC0)
      have hsum := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => hb j
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
      have hk : 0 ≤ k (l + 1) ^ 2 * s (l + 1) ^ 2 := by positivity
      calc k (l + 1) ^ 2 * (s (l + 1) ^ 2 * ∑ j, ∫ ω, act (h l ω j) ^ 2)
          = (k (l + 1) ^ 2 * s (l + 1) ^ 2) * ∑ j, ∫ ω, act (h l ω j) ^ 2 := by ring
        _ ≤ (k (l + 1) ^ 2 * s (l + 1) ^ 2) * ((n (l + 1) : ℝ) * (C * (k 0 ^ 2 * (s 0 ^ 2 * ∑ j, x j ^ 2)
          * ∏ t ∈ Finset.range l, (k (t + 1) ^ 2 * (s (t + 1) ^ 2 * ((n (t + 1) : ℝ) * C)))))) :=
            mul_le_mul_of_nonneg_left hsum hk
        _ = _ := by ring
  · intro hflip hsym
    -- (flip) E act(h)² = (c/2) E h² at every layer
    have hrowsym : ∀ l i, Measure.map (fun ω => -(fun j => W l ω i j)) volume
        = Measure.map (fun ω j => W l ω i j) volume := fun l i =>
      row_symmetric (fun j ω => W l ω i j) (fun j => hWij l i j) (hrow l i) (hsym l i)
    have hact2 : ∀ l j, ∫ ω, act (h l ω j) ^ 2 = c / 2 * ∫ ω, (h l ω j) ^ 2 := by
      intro l j
      cases l with
      | zero =>
        have hZ : IndepFun (fun ω m => W 0 ω j m) (fun _ : Ω => x) := indepFun_const_right _ _
        have := act_sq_of_flip_layer act hact c hflip (k 0) (fun m ω => W 0 ω j m) (fun _ : Ω => x)
          (fun v : Fin (n 0) → ℝ => v) (fun m => hWij 0 j m) measurable_const measurable_id (hrowsym 0 j) hZ
          (by simpa only [h0Eq] using hmem 0 j)
        simp_rw [h0Eq]
        exact this
      | succ l =>
        have hZ : IndepFun (fun ω m => W (l + 1) ω j m) (h l) :=
          (hindep l).comp (φ := fun M : Fin (n (l + 2)) → Fin (n (l + 1)) → ℝ => M j) (ψ := id)
            (measurable_pi_apply j) measurable_id
        have := act_sq_of_flip_layer act hact c hflip (k (l + 1)) (fun m ω => W (l + 1) ω j m) (h l)
          (fun v m => act (v m)) (fun m => hWij (l + 1) j m) (hhm l)
          (Measurable.of_eval fun m => hact.comp (measurable_pi_apply m)) (hrowsym (l + 1) j) hZ
          (by simpa only [hstepEq l] using hmem (l + 1) j)
        simp_rw [hstepEq l]
        exact this
    refine ⟨hact2, ?_⟩
    intro l
    induction l with
    | zero => intro i; simp [hfirst i]
    | succ l ih =>
      intro i
      rw [hstep l i, Finset.prod_range_succ]
      simp only [hact2 l, ih]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      ring

end DeepMlp

end Comp3
end TensorEngine
