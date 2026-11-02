/- p8 Theorem A: the executed μP tanh MLP under Adam (squared loss, 0 < η ≤ η₀) converges to its fixed-time width
   limit uniformly over all steps, in probability over the iid Gaussian initialization (`netLawD 2`), and the limit
   trajectory contracts to y (p8 (1.10)–(1.11), Lemmas 11–12). -/
import TensorEngine.Proofs.UniformInTime.Adam.Closure
import TensorEngine.Proofs.UniformInTime.Adam.Law
import TensorEngine.Proofs.UniformInTime.Core

open MeasureTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.UniformInTime.Adam

open TensorEngine.UniformInTime.Tanh TensorEngine.Programs TensorEngine.Programs.GenX

variable {η β₁ β₂ ε Y y : ℝ}

/-- The width-n initialization event, with n > 0. -/
private def goodSet (η β₁ β₂ ε Y y : ℝ) (n : ℕ) :
    Set ((Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :=
  {θ₀ | 0 < n ∧ InitEvent ε Y (traj η β₁ β₂ ε y θ₀ 0)}

private lemma goodSet_bad (hε : 0 < ε) (hY : 1 ≤ Y) :
    Tendsto (fun n => netLawD 2 n (goodSet η β₁ β₂ ε Y y n)ᶜ) atTop (𝓝 0) := by
  apply (event_bad_tendsto hε hY η β₁ β₂ y).congr'
  filter_upwards [eventually_gt_atTop 0] with n hn
  congr 1
  ext θ₀
  simp [goodSet, hn]

/-- The deterministic bound on the event: |f_t − y| ≤ |f_0 − y| λ^t. -/
private lemma tail_on_event (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε)
    (hY : 1 ≤ Y) (hy : |y| ≤ Y) (hη : 0 < η) (hη0 : η ≤ eta0 ε β₁ Y) {n : ℕ} {θ₀}
    (hθ : θ₀ ∈ goodSet η β₁ β₂ ε Y y n) (t : ℕ) :
    |out (traj η β₁ β₂ ε y θ₀ t) - y| ≤ |out (traj η β₁ β₂ ε y θ₀ 0) - y| * lam ε Y η ^ t :=
  (deterministic hθ.1 (traj_isTraj hθ.1 hβ₁ hβ₁' hβ₂ hβ₂' θ₀) hε hβ₁ hβ₁' hβ₂ hβ₂' hY hy hη hη0 hθ.2 t).1

/-- p8 (1.10): the fixed-time limits contract to y, |f_t^∞ − y| ≤ |y| λ^t. -/
theorem adam_limit_tail (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε)
    (hY : 1 ≤ Y) (hy : |y| ≤ Y) (hη : 0 < η) (hη0 : η ≤ eta0 ε β₁ Y) (t : ℕ) :
    |adamLimit (cfg η β₁ β₂ ε y) t - y| ≤ |y| * lam ε Y η ^ t := by
  set L := adamLimit (cfg η β₁ β₂ ε y) t
  have hlam := (eta_consequences hε hβ₁' hY hη hη0).2.2.2.2.2
  have hq : 0 ≤ lam ε Y η ^ t := pow_nonneg hlam.1.le t
  have hq1 : lam ε Y η ^ t ≤ 1 := pow_le_one₀ hlam.1.le hlam.2.le
  by_contra hcon
  set g := |L - y| - |y| * lam ε Y η ^ t
  have hg : 0 < g := by simp only [g]; linarith [not_le.mp hcon]
  have hle (n : ℕ) : (1 : ENNReal) ≤ netLawD 2 n (goodSet η β₁ β₂ ε Y y n)ᶜ +
      netLawD 2 n {θ₀ | g / 4 ≤ |out (traj η β₁ β₂ ε y θ₀ t) - L|} +
      netLawD 2 n {θ₀ | g / 4 ≤ |out (traj η β₁ β₂ ε y θ₀ 0)|} := by
    have : IsProbabilityMeasure (netLawD 2 n) := by unfold netLawD Limits.weightLaw; infer_instance
    calc (1 : ENNReal) = netLawD 2 n Set.univ := measure_univ.symm
      _ ≤ netLawD 2 n ((goodSet η β₁ β₂ ε Y y n)ᶜ ∪
            {θ₀ | g / 4 ≤ |out (traj η β₁ β₂ ε y θ₀ t) - L|} ∪
            {θ₀ | g / 4 ≤ |out (traj η β₁ β₂ ε y θ₀ 0)|}) := by
        apply measure_mono
        intro θ₀ _
        by_cases hθ : θ₀ ∈ goodSet η β₁ β₂ ε Y y n
        · by_contra hout
          simp only [Set.mem_union, Set.mem_compl_iff, Set.mem_ofPred_eq, not_or, not_le] at hout
          obtain ⟨⟨-, h1⟩, h2⟩ := hout
          have ht := tail_on_event hβ₁ hβ₁' hβ₂.le hβ₂' hε hY hy hη hη0 hθ t
          have h0 : |out (traj η β₁ β₂ ε y θ₀ 0) - y| ≤ g / 4 + |y| := by
            have := abs_sub (out (traj η β₁ β₂ ε y θ₀ 0)) y
            linarith
          have hm : |out (traj η β₁ β₂ ε y θ₀ 0) - y| * lam ε Y η ^ t ≤ g / 4 + |y| * lam ε Y η ^ t := by
            nlinarith
          have htri := abs_sub_le L (out (traj η β₁ β₂ ε y θ₀ t)) y
          rw [abs_sub_comm L (out (traj η β₁ β₂ ε y θ₀ t))] at htri
          simp only [g] at h1 hm
          linarith
        · exact Or.inl (Or.inl hθ)
      _ ≤ _ := (measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl)
  have hlim := ((goodSet_bad (η := η) (β₁ := β₁) (β₂ := β₂) (y := y) hε hY).add
    (fixed_time (η := η) (β₁ := β₁) (y := y) hβ₂ hβ₂' hε t (g / 4) (by positivity))).add
    (out0_tendsto η β₁ β₂ ε y (β := g / 4) (by positivity))
  have := le_of_tendsto_of_tendsto tendsto_const_nhds hlim (Eventually.of_forall hle)
  norm_num at this

/-- p8 Theorem A, (1.11): for 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0, |y| ≤ Y with Y ≥ 1 and 0 < η ≤ η₀(ε, β₁, Y), the
    executed output converges to the fixed-time Adam limit uniformly over all steps, in probability. -/
theorem adam_uniform_in_time (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε)
    (hY : 1 ≤ Y) (hy : |y| ≤ Y) (hη : 0 < η) (hη0 : η ≤ eta0 ε β₁ Y) :
    ∀ δ > 0, Tendsto (fun n => netLawD 2 n {θ₀ | ∃ t, δ ≤
      |netOut Real.tanh (AdamMlp.run (cfg η β₁ β₂ ε y) (AdamMlp.networkState θ₀) t).W
          (AdamMlp.run (cfg η β₁ β₂ ε y) (AdamMlp.networkState θ₀) t).U
          (AdamMlp.run (cfg η β₁ β₂ ε y) (AdamMlp.networkState θ₀) t).v AdamMlp.x0
        - adamLimit (cfg η β₁ β₂ ε y) t|}) atTop (𝓝 0) := by
  intro δ hδ
  have (n : ℕ) : IsProbabilityMeasure (netLawD 2 n) := by unfold netLawD Limits.weightLaw; infer_instance
  have hlam := (eta_consequences hε hβ₁' hY hη hη0).2.2.2.2.2
  have hα := (consts_pos hε hY).2.2.1
  have h := all_time_from_fixed_time (fun n => netLawD 2 n)
    (fun t n θ₀ => out (traj η β₁ β₂ ε y θ₀ t)) (adamLimit (cfg η β₁ β₂ ε y)) (goodSet η β₁ β₂ ε Y y)
    y (Rc Y) (lam ε Y η) ⟨hlam.1.le, hlam.2⟩ (fun t => fixed_time hβ₂ hβ₂' hε t) (goodSet_bad hε hY)
    (fun n θ₀ hθ t => by
      have ht := tail_on_event hβ₁ hβ₁' hβ₂.le hβ₂' hε hY hy hη hη0 hθ t
      have h0 : |out (traj η β₁ β₂ ε y θ₀ 0) - y| ≤ Rc Y := by
        have := abs_sub (out (traj η β₁ β₂ ε y θ₀ 0)) y
        have := hθ.2.output
        simp only [Rc]
        linarith
      exact ht.trans (mul_le_mul_of_nonneg_right h0 (pow_nonneg hlam.1.le t))) δ hδ
  apply h.congr'
  filter_upwards [eventually_gt_atTop 0] with n hn
  simp only [traj_out hn]

end TensorEngine.UniformInTime.Adam
