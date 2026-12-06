import TensorEngine.Proofs.LearningRateTransfer.Crossing
import TensorEngine.Proofs.LearningRateTransfer.RandomLrTrain

open MeasureTheory Set Filter Topology

namespace TensorEngine.LearningRateTransfer

/-- The executed width limit reads Lipschitz activation and backward maps and a bounded backward map.
    The backward map is arbitrary; for SGD it is the activation derivative. -/
structure LimitRegular (act dact : ℝ → ℝ) : Prop where
  lip_act : Programs.GenX.Lip act
  lip_dact : Programs.GenX.Lip dact
  bdd_dact : ∃ B, ∀ x, |dact x| ≤ B

/-- Transfer uniform over a compact learning-rate window also reads a bounded activation. -/
structure UniformRegular (act dact : ℝ → ℝ) : Prop extends LimitRegular act dact where
  bdd_act : ∃ B, ∀ x, |act x| ≤ B

/-- Measurable selectors, random learning-rate limits and crossing stability. -/
theorem lr_limit_transfer :
    ∀ (act dact dl : ℝ → ℝ), LimitRegular act dact → Programs.GenX.Lip dl →
    ∀ (y : ℝ) (T t : ℕ), t ≤ T →
      (∀ a b : ℝ, a ≤ b → ∃ eta : ∀ n, (Programs.Idx (Programs.GenX.tK T + 1) n → ℝ) → ℝ, (∀ n, Measurable (eta n)) ∧
        ∀ n Ws, IsArgminOn (executedSquaredLoss act dact dl T t y n Ws) a b
          (eta n Ws)) ∧
      (∀ (ηn : ∀ n, (Programs.Idx (Programs.GenX.tK T + 1) n → ℝ) → ℝ) (η0 : ℝ),
        Programs.CvP (Programs.matsLaw (Programs.GenX.tK T + 1)) ηn η0 →
        Programs.CvP (Programs.matsLaw (Programs.GenX.tK T + 1))
          (fun n Ws => executedOutput act dact dl T t n Ws (ηn n Ws))
          (limitingOutput act dact dl T t η0)) ∧
      ∀ ξ h a b : ℝ, 0 < h → a ≤ ξ - h → ξ + h ≤ b →
        (limitingOutput act dact dl T t (ξ - h) - y) *
          (limitingOutput act dact dl T t (ξ + h) - y) < 0 →
        Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ¬ ∃ ζ ∈ Ioo (ξ - h) (ξ + h),
          executedOutput act dact dl T t n Ws ζ = y}) atTop (𝓝 0) ∧
        Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | Disjoint (Ioo (ξ - h) (ξ + h))
          (argminSet (executedSquaredLoss act dact dl T t y n Ws) a b)})
          atTop (𝓝 0) := by
  intro act dact dl h hl y T t ht
  obtain ⟨B, hB⟩ := h.bdd_dact
  refine ⟨fun a b hab => exists_measurable_argmin_selector_on h.lip_act h.lip_dact hl y a b hab T t,
    executed_random_lr_limit h.lip_act h.lip_dact hB hl ht, ?_⟩
  intro ξ r a b hr ha hb hsign
  exact ⟨crossing_zero_stability h.lip_act h.lip_dact hB hl y ξ r hr ht hsign,
    crossing_argmin_stability h.lip_act h.lip_dact hB hl y ξ r a b hr ha hb ht hsign⟩

/-- Executed minimizers approach the nonempty limit argmin set on a compact window. -/
theorem lr_argmin_set_transfer :
    ∀ (act dact dl : ℝ → ℝ), UniformRegular act dact → Programs.GenX.Lip dl →
    ∀ (y a b : ℝ) (T t : ℕ), a ≤ b → t ≤ T →
      (argminSet (limitingSquaredLoss act dact dl T t y) a b).Nonempty ∧
      ∀ eta : ∀ n, (Programs.Idx (Programs.GenX.tK T + 1) n → ℝ) → ℝ,
        (∀ n Ws, IsArgminOn (executedSquaredLoss act dact dl T t y n Ws) a b
          (eta n Ws)) →
        ∀ δ > 0, Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | δ ≤ Metric.infDist (eta n Ws)
          (argminSet (limitingSquaredLoss act dact dl T t y) a b)})
          atTop (𝓝 0) := by
  intro act dact dl h hl y a b T t hab ht
  obtain ⟨κ, hκ, ha, hd, hl, hA, hB, hl0⟩ :=
    exists_uniform_constants h.lip_act h.lip_dact hl h.bdd_act h.bdd_dact
  have hc := limitingSquaredLoss_continuousOn hκ ha hd hl hA hB hl0 ht y a b
  obtain ⟨x, hx, hxm⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hab) hc
  exact ⟨⟨x, hx, fun z hz => hxm hz⟩, executed_squared_argmin_set_transfer hκ ha hd hl hA hB hl0 ht y a b⟩

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.lr_limit_transfer
#print axioms TensorEngine.LearningRateTransfer.lr_argmin_set_transfer
