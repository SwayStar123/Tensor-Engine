import TensorEngine.Proofs.TP4Class.Analytic.Witnesses

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter

variable {k d : ℕ}

theorem incompatible_observations (N : Network k d) (kind o) (l : Layer k) :
    Fixes N kind o l → ¬ Moves N kind o l := by
  sorry

/-- Local form of thm:main (1)–(3), detecting the first maximally updated layer [MP:612–618, 1086–1104]. -/
theorem layer_modes (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hs : 1/2 < p.initCost (Fin.last _)) : ∀ᶠ φ in paperActivations, ∀ l kind o,
    (Moves (model p d φ) kind o l ↔ prefixRate p l = 0) ∧
    (Fixes (model p d φ) kind o l ↔ 0 < prefixRate p l) := by
  sorry

/-- TP4 Thm 3.4, thm:nontriviality [TP4:711–713, MP:84–87]. -/
theorem nontriviality_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) →
      (Nontrivial (model p d φ) ↔ p.ReadoutTight) := by
  by_cases hc : p.Pseudostable ∧ 1/2 < p.initCost (Fin.last _)
  · obtain ⟨hp, hs⟩ := hc
    by_cases hf : p.ReadoutTight
    · by_cases hr : p.r = 0
      · filter_upwards [zero_r_response p d hp hr hf] with φ h
        exact fun _ => ⟨fun _ => hf, fun _ => h.1⟩
      · filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
        exact fun _ => ⟨fun _ => hf, fun _ =>
          positive_r_nontrivial _ hφ ha.2 hp (lt_of_le_of_ne hp.2.1 (Ne.symm hr)) hf⟩
    · filter_upwards [smooth_paper] with φ hφ
      exact fun _ => ⟨fun h => (h (trivial_of_strict_facets _ hφ hp hs hf)).elim,
        fun h => (hf h).elim⟩
  · filter_upwards [stability_iff p d] with φ h
    exact fun s => (hc (h.1 s)).elim

/-- TP4 Thm 3.8, thm:kernelregimeMain [TP4:745–747, MP:725–765, 1086–1104]. -/
theorem kernel_regime_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) → Nontrivial (model p d φ) →
      (KernelRegime (model p d φ) ↔ 0 < p.r) := by
  by_cases hc : p.Pseudostable ∧ p.ReadoutTight
  · by_cases hr : p.r = 0
    · filter_upwards [zero_r_response p d hc.1 hr hc.2] with φ h
      exact fun _ _ => ⟨fun a => (h.2 a).elim, fun b => ((ne_of_gt b) hr).elim⟩
    · filter_upwards [smooth_paper] with φ hφ
      have hpos := lt_of_le_of_ne hc.1.2.1 (Ne.symm hr)
      exact fun _ _ => ⟨fun _ => hpos, fun _ =>
        ⟨_, positive_r_kernel (model p d φ) hφ hc.1 hpos⟩⟩
  · filter_upwards [stability_iff p d, nontriviality_iff p d] with φ h₁ h₂
    exact fun s nt => (hc ⟨(h₁.1 s).1, (h₂ s).1 nt⟩).elim

structure LayerClassification (N : Network k d) : Prop where
  moving : ∀ kind o, ((∃ l, Moves N kind o l) ↔ N.param.r = 0) ∧
    (Moves N kind o (Fin.last k) ↔ N.param.r = 0)
  fixed : ∀ kind o, ((∀ l, Fixes N kind o l) ↔ 0 < N.param.r) ∧
    (Fixes N kind o (Fin.last k) ↔ 0 < N.param.r)
  propagation : ∀ l j, l ≤ j → (∃ kind o, Moves N kind o l) → ∀ kind o, Moves N kind o j

theorem classify_prefixes (N : Network k d) (hp : N.param.Pseudostable)
    (hl : ∀ l kind o, (Moves N kind o l ↔ prefixRate N.param l = 0) ∧
      (Fixes N kind o l ↔ 0 < prefixRate N.param l)) : LayerClassification N := by
  sorry

/-- TP4 thm:main (1)–(5) [MP:146–178], with the NNGP recursion on the readout-only face. -/
theorem classification (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Stable N → Nontrivial N → LayerClassification N ∧ (KernelRegime N ↔ 0 < p.r) ∧
      (p.r = 0 → (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧ ∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a) ∧
      (0 < p.r → 1 < p.initCost (Fin.last _) + p.r → p.stepCost (Fin.last _) = 1 → KernelDynamics N (featureCov φ (k+1))) := by
  by_cases hc : p.Pseudostable ∧ 1/2 < p.initCost (Fin.last _)
  · filter_upwards [smooth_paper, layer_modes p d hc.1 hc.2, kernel_regime_iff p d] with φ hφ hl hK
    exact fun s nt => ⟨classify_prefixes _ hc.1 hl, hK s nt,
      fun hr => deterministic_of_zero_r (model p d φ) hφ hc.1 hr,
      fun hr hh ho => readout_only_kernel (model p d φ) hφ hc.1 hr hh ho⟩
  · filter_upwards [stability_iff p d] with φ h
    exact fun s _ => (hc (h.1 s)).elim

/-- TP4 Thm 3.6 on the last-layer feature and feature kernel [TP4:720–732, thm:featurelearningMain]. -/
theorem feature_learning_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Stable N → Nontrivial N →
      (Moves N .post .displacement (Fin.last k) ↔ p.r = 0) ∧
      (Moves N .post .kernel (Fin.last k) ↔ p.r = 0) := by
  filter_upwards [classification p d] with φ h
  exact fun s nt => ⟨((h s nt).1.moving _ _).2, ((h s nt).1.moving _ _).2⟩

/-- TP4 Cor 3.9 gives exclusive alternatives for the executed logits and features [TP4:766–768, cor:dichotomyMain]. -/
theorem dynamical_dichotomy (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Stable N → Nontrivial N →
      (Moves N .post .displacement (Fin.last k) ∨ KernelRegime N) ∧
      ¬ (Moves N .post .displacement (Fin.last k) ∧ KernelRegime N) := by
  filter_upwards [feature_learning_iff p d, kernel_regime_iff p d, stability_iff p d] with φ h₁ h₂ h₃
  intro _ s nt
  rw [(h₁ s nt).1, h₂ s nt]
  have modes := exponent_dichotomy (h₃.1 s).1.2.1
  exact ⟨modes.imp And.left And.left, fun h => (ne_of_gt h.2) h.1⟩

/-- TP4 Cor 3.10 excludes a surviving initialization GP under feature learning [TP4:775–777, cor:FLnoGP]. -/
theorem feature_learning_zero_init (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Stable N → Nontrivial N → Moves N .post .displacement (Fin.last k) →
      ∀ ξ, AtLimit (initialLogit N ξ) 0 := by
  filter_upwards [classification p d] with φ h
  intro _ s nt hmove
  have H := h s nt
  exact (H.2.2.1 ((H.1.moving _ _).2.1 hmove)).1

-- MP:781 says “then for all $\xi\in\isp$, $\mathring f_t(\xi) \asto 0$”; here s=q=r=1 and the slope is one.
/-- The converse of thm:main (4) fails on a nontrivial readout-only face [MP:172–178, 780–787]. -/
theorem deterministic_positive_r_example :
    let p : AbcParam 1 := ⟨Fin.lastCases (motive := fun _ => ℝ) (1/2) (fun _ => 0), Fin.lastCases (motive := fun _ => ℝ) (1/2) (fun _ => 0), 0⟩
    let N := model p 1 Real.tanh
    0 < p.r ∧ p.ReadoutMaxUpdate ∧ 1 < p.initCost (Fin.last 1) + p.r ∧
      Stable N ∧ Nontrivial N ∧ KernelDynamics N (featureCov Real.tanh 1) ∧
      (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧ (∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a) ∧
      ∃ a, a ≠ 0 ∧ AtLimit (logits N (probe (1 : Input 1) 1) 1 1) a := by
  sorry

end TensorEngine.TP4Class.Analytic
