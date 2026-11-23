import TensorEngine.Proofs.TP4Class.Analytic.Classification
import TensorEngine.Proofs.TP4Class.Analytic.Standard

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory Programs
open scoped Topology

variable {k d : ℕ}

open private encode_initial_vector abs_gram_le_rms from TensorEngine.Proofs.TP4Class.Analytic.Program
open private cvp_zero_mul_tight from TensorEngine.Proofs.TP4Class.Analytic.Kernel
open private not_uniformLower_of_tails from TensorEngine.Proofs.TP4Class.Analytic.Standard
open private prefixRate_last r_le_prefixRate from TensorEngine.Proofs.TP4Class.Analytic.Classification

/-- The three terms in the change of an empirical Gram vanish in probability [MP:612–618]. -/
theorem gramChange_vanishes (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : 0 < N.param.r) (kind : Feature) (l : Layer k) (u : Routine d) (t : ℕ) (ξ ζ : Input d) :
    CvP (drawLaw k d) (gramChange N kind u t l ξ ζ) 0 := by
  let X (x : Input d) : Rows k d := fun _ z => vector N kind (initWeights N.param z) l x
  let D (x : Input d) : Rows k d := fun _ z => change N kind u t l x z
  let rms (v : Rows k d) : Statistic k d := fun n z => Soundness.rms (v n z)
  let gram (v w : Rows k d) : Statistic k d := fun n z => Training.gram (v n z) (w n z)
  have small (x : Input d) : CvP (drawLaw k d) (rms (D x)) 0 := by
    intro ε hε
    simpa only [rms, D, sub_zero, abs_of_nonneg (Soundness.rms_nonneg _)] using
      (positive_r_no_learning N hφ hp hr).1 kind u t l x ε hε
  have tight (x : Input d) : Tight (drawLaw k d) (fun n z => |rms (X x) n z|) := by
    have enc := encode_initial_vector N hφ hp.1 kind l x
    have hg := represented_tight N hφ hp.1 (encode_row_gram N _ _ enc enc)
    refine Tight.mono (Eventually.of_forall fun n z => ?_) ((tight_const (μ := drawLaw k d) 1).add hg)
    let v := X x n z
    have hs : Soundness.rms v ^ 2 = Training.gram v v := by
      rw [Soundness.rms, Real.sq_sqrt (by positivity)]
      simp only [Training.gram, pow_two]
    change |Soundness.rms v| ≤ 1 + |Training.gram v v|
    rw [← hs, abs_of_nonneg (sq_nonneg (Soundness.rms v)), abs_of_nonneg (Soundness.rms_nonneg _)]
    nlinarith [sq_nonneg (Soundness.rms v - 1)]
  have gram_small {v w : Rows k d} (hv : CvP (drawLaw k d) (rms v) 0)
      (hw : Tight (drawLaw k d) (fun n z => |rms w n z|)) :
      CvP (drawLaw k d) (gram v w) 0 := by
    exact Rate.CvI.zero_of_abs_le Rate.rateIdeal_probRate (cvp_zero_mul_tight hv hw)
      (fun n z => abs_gram_le_rms (v n z) (w n z))
  have left := gram_small (small ξ) (tight ζ)
  have right := gram_small (small ζ) (tight ξ)
  have both := gram_small (small ξ) (Soundness.tight_of_cvP ((small ζ).comp abs continuous_abs.continuousAt))
  have total := (left.add right).add both
  apply CvP.congr (h := total.congr_lim (by norm_num))
  intro n z
  have comm : gram (D ζ) (X ξ) n z = gram (X ξ) (D ζ) n z := by
    simp only [gram, Training.gram, mul_comm]
  rw [comm]
  simp only [gram, X, D, gramChange, change, Training.gram, Pi.sub_apply, sub_mul, mul_sub,
    Finset.sum_sub_distrib]
  ring

/-- A positive lower witness uniform along each width history detects precisely zero prefix rate. -/
theorem uniform_moves_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable) :
    ∀ᶠ φ in paperActivations, ∀ l kind o,
      UniformMoves (model p d φ) kind o l ↔ prefixRate p l = 0 := by
  by_cases hs : 1 / 2 < p.initCost (Fin.last _)
  · filter_upwards [layer_modes p d hp hs] with φ hm
    exact fun l kind o => (hm l kind o).1
  · have hr : 0 < p.r := by linarith [le_of_not_gt hs, hp.2.2.2]
    filter_upwards [smooth_paper] with φ hφ
    let N := model p d φ
    intro l kind o
    have hl := hr.trans_le (r_le_prefixRate p l)
    refine iff_of_false ?_ hl.ne'
    cases o with
    | displacement =>
      rintro ⟨u, t, _, ξ, lower⟩
      refine not_uniformLower_of_tails N _ ?_ lower
      intro ε hε
      simpa only [abs_of_nonneg (Soundness.rms_nonneg _)] using
        (positive_r_no_learning N hφ hp hr).1 kind u t l ξ ε hε
    | kernel =>
      rintro ⟨u, t, _, ξ, ζ, lower⟩
      refine not_uniformLower_of_tails N _ ?_ lower
      intro ε hε
      simpa only [sub_zero] using gramChange_vanishes N hφ hp hr kind l u t ξ ζ ε hε

/-- Last-layer feature displacement and Gram evolution have the same uniform-witness criterion [TP4:720–732]. -/
theorem feature_learning_iff_of_pseudostable (p : AbcParam (k + 1)) (d : ℕ) [NeZero d]
    (hp : p.Pseudostable) :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      (UniformMoves N .post .displacement (Fin.last k) ↔ p.r = 0) ∧
      (UniformMoves N .post .kernel (Fin.last k) ↔ p.r = 0) := by
  filter_upwards [uniform_moves_iff p d hp] with φ hm
  simpa only [prefixRate_last] using
    And.intro (hm (Fin.last k) .post .displacement) (hm (Fin.last k) .post .kernel)

/-- The critical face retains the movement and logit clauses of [MP:146–178]. -/
theorem classification_of_pseudostable (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable) :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Nontrivial N →
        (∀ l kind o, UniformMoves N kind o l ↔ prefixRate p l = 0) ∧
        (1 / 2 < p.initCost (Fin.last _) → UniformLayerClassification N) ∧
        (KernelRegime N ↔ 0 < p.r) ∧
        (p.r = 0 → (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧ ∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a) ∧
        (0 < p.r → 1 < p.initCost (Fin.last _) + p.r → p.stepCost (Fin.last _) = 1 →
          KernelDynamics N (featureCov φ (k + 1))) := by
  have strict : ∀ᶠ φ in paperActivations,
      1 / 2 < p.initCost (Fin.last _) → UniformLayerClassification (model p d φ) := by
    by_cases hs : 1 / 2 < p.initCost (Fin.last _)
    · filter_upwards [layer_modes p d hp hs] with φ hm
      exact fun _ => classify_prefixes (model p d φ) hp hm
    · exact Eventually.of_forall fun _ h => (hs h).elim
  filter_upwards [uniform_moves_iff p d hp, strict, kernel_regime_iff p d hp, smooth_paper]
    with φ hm hs hk hφ
  exact fun nt => ⟨hm, hs, hk nt, deterministic_of_zero_r (model p d φ) hφ hp,
    readout_only_kernel (model p d φ) hφ hp⟩

/-- Finite-panel kernel dynamics and uniformly positive last-layer displacement are exclusive [MP:183–185]. -/
theorem dynamical_dichotomy (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable) :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Nontrivial N → (UniformMoves N .post .displacement (Fin.last k) ∨ KernelRegime N) ∧
        ¬ (UniformMoves N .post .displacement (Fin.last k) ∧ KernelRegime N) := by
  filter_upwards [feature_learning_iff_of_pseudostable p d hp, kernel_regime_iff p d hp] with φ hm hk
  change Nontrivial (model p d φ) → _
  intro nt
  rw [hm.1, hk nt]
  exact ⟨(eq_or_lt_of_le hp.2.1).imp Eq.symm id, fun h => (ne_of_gt h.2) h.1⟩

/-- A uniformly positive feature displacement forces a vanishing initial logit [TP4:775–777]. -/
theorem feature_learning_zero_init (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (l : Layer k) (hm : UniformMoves N .post .displacement l) :
    ∀ ξ, AtLimit (initialLogit N ξ) 0 := by
  have hr : N.param.r = 0 := le_antisymm (le_of_not_gt fun h =>
    (positive_r_no_learning N hφ hp h).2 l hm) hp.2.1
  exact (deterministic_of_zero_r N hφ hp hr).1

end TensorEngine.TP4Class.Analytic
