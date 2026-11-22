import TensorEngine.Proofs.TP4Class.Analytic.Stability

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter
variable {k d : ℕ}

inductive Action (k : ℕ) where
  | hidden (l : Layer k)
  | readout
  | initialReadout

def Action.rate (p : AbcParam (k + 1)) : Action k → ℝ
  | .hidden l => p.layerR l
  | .readout => p.stepCost (Fin.last _) - 1
  | .initialReadout => p.initCost (Fin.last _) + p.r - 1

def Action.stat (N : Network k d) (u : Routine d) (t : ℕ) (ξ : Input d) :
    Action k → Statistic k d
  | .hidden l => fun _ z => Soundness.rms (hiddenUpdate (initWeights N.param z) (state N u t z) N.act ξ l)
  | .readout => fun _ z => readoutUpdate (initWeights N.param z) (state N u t z) N.act ξ
  | .initialReadout => fun _ z => readoutOnFeatureChange (initWeights N.param z) (state N u t z) N.act ξ

def Maximal (N : Network k d) (a : Action k) : Prop :=
  ∃ u : Routine d, ∃ t ξ, 0 < t ∧ ExactOrder (Action.stat N u t ξ a)

/-- Scaled local actions have finite limits for every routine [TP4:975–981, MP:357–361, 1173–1174]. -/
theorem action_upper (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1/2 < N.param.initCost (Fin.last _)) (a : Action k) (u : Routine d) (t : ℕ) (ξ : Input d) :
    Upper (Action.stat N u t ξ a) (Action.rate N.param a) := by
  sorry

/-- A critical local action has a nonzero training witness [TP4:983–1007, MP:1173–1174]. -/
theorem critical_action_lower (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (a : Action k) (ha : Action.rate p a = 0) :
    ∀ᶠ φ in paperActivations, ∃ u : Routine d, ∃ t ξ, 0 < t ∧ Lower (Action.stat (model p d φ) u t ξ a) := by
  sorry

theorem maximal_iff_rate_zero (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (a : Action k) :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) → (Maximal (model p d φ) a ↔ Action.rate p a = 0) := by
  sorry

/-- TP4 Prop 5.3 tests ΔWˡ on the current input to the layer [TP4:983–991, prop:maximalupdate]. -/
theorem maximal_hidden_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (l : Layer k) :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) → (Maximal (model p d φ) (.hidden l) ↔ p.layerR l = 0) :=
  maximal_iff_rate_zero p d (.hidden l)

/-- TP4 Prop 5.5 characterizes both readout faces independently [TP4:1001–1007, prop:lastlayermaximal]. -/
theorem maximal_readout_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Stable N → (Maximal N .readout ↔ p.stepCost (Fin.last _) = 1) ∧
        (Maximal N .initialReadout ↔ p.initCost (Fin.last _) + p.r = 1) := by
  filter_upwards [maximal_iff_rate_zero p d .readout, maximal_iff_rate_zero p d .initialReadout] with φ h₁ h₂
  intro _ hs
  exact ⟨(h₁ hs).trans sub_eq_zero, (h₂ hs).trans sub_eq_zero⟩

/-- The observed maximal actions select the shared μP orbit [TP4:1010–1013]. -/
theorem maximal_iff_muP_orbit (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Stable N → (((∀ l, Maximal N (.hidden l)) ∧ Maximal N .readout ∧
        Maximal N .initialReadout) ↔ AbcParam.SameOrbit (muP (k + 1)) p) := by
  have hidden := Filter.eventually_all.mpr (maximal_hidden_iff p d)
  filter_upwards [hidden, maximal_readout_iff p d, stability_iff p d] with φ hh ho hs
  intro _ stable
  obtain ⟨out, ini⟩ := ho stable
  rw [← muP_characterization]
  constructor
  · rintro ⟨body, readout, init⟩
    refine ⟨(hs.mp stable).1, ?_, ini.mp init⟩
    intro j
    refine Fin.lastCases ?_ (fun i => ?_) j
    · simpa [AbcParam.MaxUpdated, AbcParam.ReadoutMaxUpdate] using out.mp readout
    · simpa [AbcParam.MaxUpdated] using ((hh i) stable).mp (body i)
  · rintro ⟨_, all, init⟩
    refine ⟨fun i => ((hh i) stable).mpr ?_, out.mpr ?_, ini.mpr init⟩
    · simpa [AbcParam.MaxUpdated] using all i.castSucc
    · simpa [AbcParam.MaxUpdated, AbcParam.ReadoutMaxUpdate] using all (Fin.last (k + 1))

end TensorEngine.TP4Class.Analytic
