/- The part of `Proofs/TrainedDeep/Bounds.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.Net
import TensorEngine.Proofs.TrainedRules.OpNorm

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

/-- The linear op's channel changes from the gains of its three parts on arbitrary vectors. -/
theorem ms_linChg_le {m nn : ℕ} (k : ℝ) (W0 G ΔW : Fin m → Fin nn → ℝ) (x : Fin nn → ℝ) (dx : Fin 4 → Fin nn → ℝ)
    (gW sW tW : ℝ) (hW0 : ∀ v, ms m (Ops.linear k W0 v) ≤ gW * ms nn v)
    (hΔ : ∀ v, ms m (Ops.linear k ΔW v) ≤ sW * ms nn v) (hG : ∀ v, ms m (Ops.linear k G v) ≤ tW * ms nn v) :
    ms m (linChg k W0 G ΔW x dx 0) ≤ 3 * (sW * ms nn x) + 3 * (sW * ms nn (dx 0)) + 3 * (tW * ms nn (dx 0)) ∧
    ms m (linChg k W0 G ΔW x dx 1) ≤ 3 * (gW * ms nn (dx 1)) + 3 * (tW * ms nn (dx 1)) + 3 * (gW * ms nn (dx 0)) ∧
    ms m (linChg k W0 G ΔW x dx 2) ≤ 3 * (gW * ms nn (dx 2)) + 3 * (gW * ms nn (dx 3)) ∧
    ms m (linChg k W0 G ΔW x dx 3) ≤ 3 * (tW * ms nn (dx 2)) + 3 * (tW * ms nn (dx 3)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · have h := ms_add3 m (Ops.linear k ΔW x) (Ops.linear k ΔW (dx 0)) (Ops.linear k G (dx 0))
    have := hΔ x; have := hΔ (dx 0); have := hG (dx 0)
    exact h.trans (by linarith)
  · have h := ms_add3 m (Ops.linear k W0 (dx 1)) (Ops.linear k G (dx 1)) (Ops.linear k W0 (dx 0))
    have := hW0 (dx 1); have := hG (dx 1); have := hW0 (dx 0)
    exact h.trans (by linarith)
  · have h := ms_add3 m (Ops.linear k W0 (dx 2)) (Ops.linear k W0 (dx 3)) (fun _ => 0)
    have := hW0 (dx 2); have := hW0 (dx 3)
    rw [ms_zero'] at h
    exact h.trans (by linarith)
  · have h := ms_add3 m (Ops.linear k G (dx 2)) (Ops.linear k G (dx 3)) (fun _ => 0)
    have := hG (dx 2); have := hG (dx 3)
    rw [ms_zero'] at h
    exact h.trans (by linarith)

theorem inGrown_ne {n : ℕ} (v : Fin n → ℝ) {c : Fin 4} (hc : c ≠ 3) : inGrown v c = fun _ => 0 := by
  simp [inGrown, hc]

theorem normChg_ne {n : ℕ} (eps : ℝ) (x v : Fin n → ℝ) {c : Fin 4} (hc : c ≠ 3) :
    normChg eps x (inGrown v) c = fun _ => 0 := by
  funext i; simp [normChg, inGrown_ne v hc]

theorem reluChg_zero {n : ℕ} (a : Fin n → ℝ) (da : Fin 4 → Fin n → ℝ) (c : Fin 4) (h : da c = fun _ => 0) :
    reluChg a da c = fun _ => 0 := by
  funext i; simp [reluChg, h]

theorem ms_reluChg_le {n : ℕ} (a : Fin n → ℝ) (da : Fin 4 → Fin n → ℝ) (c : Fin 4) :
    ms n (reluChg a da c) ≤ ms n (da c) := ms_relu_change n a (da c)

/-- The gains of one layer at one draw: on every vector, the init matrix, the step and the grown part act with
    squared gains at most gW, sW, tW. -/
structure Gains {m nn : ℕ} (k : ℝ) (W0 G ΔW : Fin m → Fin nn → ℝ) (gW sW tW : ℝ) : Prop where
  g0 : ∀ v, ms m (Ops.linear k W0 v) ≤ gW * ms nn v
  gs : ∀ v, ms m (Ops.linear k ΔW v) ≤ sW * ms nn v
  gt : ∀ v, ms m (Ops.linear k G v) ≤ tW * ms nn v
  n0 : 0 ≤ gW
  ns : 0 ≤ sW
  nt : 0 ≤ tW

/-- From an operator-norm bound on W0 and entry bounds on ΔW and G. -/
theorem gains_of {m nn : ℕ} (hm : 0 < m) (hnn : 0 < nn) (k sd Bs Bt : ℝ) (W0 G ΔW : Fin m → Fin nn → ℝ)
    (hop : Trained.OpBound m nn (64 * sd ^ 2) W0) (hΔ : ∀ i j, |ΔW i j| ≤ Bs) (hG : ∀ i j, |G i j| ≤ Bt) :
    Gains k W0 G ΔW (k ^ 2 * (64 * sd ^ 2) * ((nn : ℝ) + (nn : ℝ) ^ 2 / m)) (k ^ 2 * Bs ^ 2 * (nn : ℝ) ^ 2)
      (k ^ 2 * Bt ^ 2 * (nn : ℝ) ^ 2) :=
  ⟨fun v => Trained.ms_linear_le_of_opBound hm hnn k _ W0 hop v, fun v => ms_linear_le_of_entries hm k Bs ΔW hΔ v,
    fun v => ms_linear_le_of_entries hm k Bt G hG v, by positivity, by positivity, by positivity⟩

theorem Gains.mono {m nn : ℕ} {k : ℝ} {W0 G ΔW : Fin m → Fin nn → ℝ} {g s t g' s' t' : ℝ} (h : Gains k W0 G ΔW g s t)
    (hg : g ≤ g') (hs : s ≤ s') (ht : t ≤ t') : Gains k W0 G ΔW g' s' t' :=
  ⟨fun v => (h.g0 v).trans (mul_le_mul_of_nonneg_right hg (ms_nonneg _ _)),
    fun v => (h.gs v).trans (mul_le_mul_of_nonneg_right hs (ms_nonneg _ _)),
    fun v => (h.gt v).trans (mul_le_mul_of_nonneg_right ht (ms_nonneg _ _)), h.n0.trans hg, h.ns.trans hs,
    h.nt.trans ht⟩

/-! ### one block at one draw -/

section Block

variable {n m : ℕ}

/-- The block constants: own-change bounds of the shared and local channels, the gains of the prop and prop_grown
    channels, and the gain of their sum (the change the stream accumulates). -/
noncomputable def blkU0 (gA sA tA gB sB tB : ℝ) : ℝ := 3 * (sB * gA) + 9 * ((sB + tB) * sA)
noncomputable def blkU1 (gA sA tA gB sB tB : ℝ) : ℝ := 9 * (gB * sA)
noncomputable def blkGP (eps gA sA tA gB sB tB : ℝ) : ℝ := 3 * gB * (3 * (gA + tA) * (4 / eps))
noncomputable def blkGG (eps gA sA tA gB sB tB : ℝ) : ℝ := 3 * tB * (3 * (gA + tA) * (4 / eps))
noncomputable def blkG (eps gA sA tA gB sB tB : ℝ) : ℝ := 2 * (3 * (gB + tB) * (3 * (gA + tA) * (4 / eps)))

end Block

end TensorEngine.Rules.TrainedDeep
