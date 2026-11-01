/- A common optimization tail upgrades fixed-time width limits to a uniform limit
   over the whole infinite path. This lemma does not assert a one-step discrepancy
   estimate: its hypothesis is a width-independent tail on one common event. -/
import TensorEngine.Proofs.LongTraining.GaussianStabilityInit

open MeasureTheory Filter Topology

noncomputable section
namespace TensorEngine.LongTraining
open Programs

section CommonTail
variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
  {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
  {X : ∀ n, Ω n → ℕ → ℝ} {L : ℕ → ℝ} {G : ∀ n, Set (Ω n)}
  {y : ℝ} {b : ℕ → ℝ}

lemma common_tail_limit_bound
    (hfixed : ∀ t, CvP μ (fun n ω => X n ω t) (L t))
    (hgood : Tendsto (fun n => μ n (G n)ᶜ) atTop (𝓝 0))
    (hbound : ∀ n ω, ω ∈ G n → ∀ t, |X n ω t - y| ≤ b t) (t : ℕ) :
    |L t - y| ≤ b t := by
  by_contra hc
  have hd : 0 < (|L t - y| - b t) / 2 := by linarith
  apply CvP.false_of_cover (hfixed t _ hd) hgood
  intro n ω
  by_cases hG : ω ∈ G n
  · left
    change (|L t - y| - b t) / 2 ≤ |X n ω t - L t|
    have htri := abs_sub_le (L t) (X n ω t) y
    rw [abs_sub_comm (L t) (X n ω t)] at htri
    linarith [hbound n ω hG t]
  · exact Or.inr hG

lemma finite_path_limit
    (hfixed : ∀ t, CvP μ (fun n ω => X n ω t) (L t))
    {ε : ℝ} (hε : 0 < ε) (N : ℕ) :
    Tendsto (fun n => μ n {ω | ∃ t < N, ε ≤ |X n ω t - L t|}) atTop (𝓝 0) := by
  induction N with
  | zero => simpa using (tendsto_const_nhds (x := (0 : ENNReal)))
  | succ N ih =>
    apply measure_zero_of_subset_two (hA := ih) (hB := hfixed N ε hε)
    rintro n ω ⟨t, ht, he⟩
    by_cases hlt : t < N
    · exact Or.inl ⟨t, hlt, he⟩
    · have heq : t = N := by omega
      subst t
      exact Or.inr he

/-- Fixed-time convergence plus a common vanishing tail implies uniform convergence over every time. -/
theorem uniform_path_of_common_tail
    (hfixed : ∀ t, CvP μ (fun n ω => X n ω t) (L t))
    (hgood : Tendsto (fun n => μ n (G n)ᶜ) atTop (𝓝 0))
    (hbound : ∀ n ω, ω ∈ G n → ∀ t, |X n ω t - y| ≤ b t)
    (htail : Tendsto b atTop (𝓝 0)) :
    ∀ ε > 0, Tendsto (fun n => μ n {ω | ∃ t, ε ≤ |X n ω t - L t|}) atTop (𝓝 0) := by
  intro ε hε
  have hevent : ∀ᶠ t in atTop, b t < ε / 2 :=
    htail.eventually (gt_mem_nhds (half_pos hε))
  obtain ⟨N, hN⟩ := eventually_atTop.1 hevent
  apply measure_zero_of_subset_two (hA := finite_path_limit hfixed hε N) (hB := hgood)
  rintro n ω ⟨t, ht⟩
  by_cases hG : ω ∈ G n
  · left
    refine ⟨t, ?_, ht⟩
    by_contra hlt
    have hsmall := hN t (by omega)
    have hL := common_tail_limit_bound hfixed hgood hbound t
    have hX := hbound n ω hG t
    have htri := abs_sub_le (X n ω t) y (L t)
    rw [abs_sub_comm y (L t)] at htri
    linarith
  · exact Or.inr hG

end CommonTail
end TensorEngine.LongTraining
