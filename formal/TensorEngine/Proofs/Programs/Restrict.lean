/- Restricting the family of Gaussian matrices of a program to a prefix: the smaller family is a marginal of the larger
   one, so an event of the smaller family has at least the probability of its preimage. Used by the deduplication of a
   batch (`AdamBatch.Dedup`, `MuonBatch.Dedup`), whose program has fewer instructions than the repeated batch's. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.InProb.Prob

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs

/-- Restricting the family of M independent matrices to the first M' ≤ M of them: the event of the smaller family has at
    least the probability of its preimage. -/
lemma matsLaw_restrict_le {M M' n : ℕ} (hM : M' ≤ M) (S : Set (Idx M' n → ℝ)) :
    matsLaw M n ((fun (Ws : Idx M n → ℝ) (x : Idx M' n) => Ws (Fin.castLE hM x.1, x.2.1, x.2.2)) ⁻¹' S)
      ≤ matsLaw M' n S := by
  classical
  set ι : Idx M' n → Idx M n := fun x => (Fin.castLE hM x.1, x.2.1, x.2.2) with hιdef
  have hι : Function.Injective ι := by
    intro x y h
    simp only [hιdef, Prod.mk.injEq] at h
    exact Prod.ext (Fin.ext (by simpa using congrArg Fin.val h.1)) (Prod.ext h.2.1 h.2.2)
  have hind : iIndepFun (fun (k : Idx M n) (Ws : Idx M n → ℝ) => Ws k) (matsLaw M n) :=
    iIndepFun_pi (X := fun _ => id) (fun _ => aemeasurable_id)
  have hind' := hind.precomp hι
  have hmeas : ∀ i : Idx M' n, Measurable fun Ws : Idx M n → ℝ => Ws (ι i) := fun i => measurable_pi_apply _
  have hmap : (matsLaw M n).map (fun (Ws : Idx M n → ℝ) (x : Idx M' n) => Ws (ι x)) = matsLaw M' n := by
    rw [(iIndepFun_iff_map_fun_eq_pi_map (fun i => (hmeas i).aemeasurable)).1 hind']
    unfold matsLaw
    congr 1
    funext i
    exact (measurePreserving_eval (fun _ : Idx M n => gaussianReal 0 1) (ι i)).map_eq
  calc matsLaw M n ((fun (Ws : Idx M n → ℝ) (x : Idx M' n) => Ws (ι x)) ⁻¹' S)
      ≤ ((matsLaw M n).map (fun (Ws : Idx M n → ℝ) (x : Idx M' n) => Ws (ι x))) S :=
        Measure.le_map_apply (Measurable.of_eval hmeas).aemeasurable S
    _ = matsLaw M' n S := by rw [hmap]

/-- The first M' matrices of the program of the full batch. -/
def resWs {M M' n : ℕ} (hM : M' ≤ M) (Ws : Idx M n → ℝ) : Idx M' n → ℝ :=
  fun x => Ws (Fin.castLE hM x.1, x.2.1, x.2.2)


/-- The initial row-sum columns agree under restriction to a prefix. -/
lemma initRows_restrict {M M' n d : ℕ} (hM : M' ≤ M) (Ws : Idx M n → ℝ)
    {a a' : Fin n → ℕ → ℝ} (h : ∀ i k, k ≤ d → ∃ hk : k + 1 < M,
      a i k = (∑ j, Ws (⟨k + 1, hk⟩, i, j)) * (1 / Real.sqrt n))
    (h' : ∀ i k, k ≤ d → ∃ hk : k + 1 < M',
      a' i k = (∑ j, resWs hM Ws (⟨k + 1, hk⟩, i, j)) * (1 / Real.sqrt n)) :
    ∀ i k, k ≤ d → a i k = a' i k := by
  intro i k hk
  obtain ⟨_, e⟩ := h i k hk
  obtain ⟨_, e'⟩ := h' i k hk
  rw [e, e']
  rfl

open InProb in
/-- Convergence transfers through a prefix restriction, including a fixed scalar rescaling. -/
theorem toConst_restrict_smul {M M' : ℕ} (hM : M' ≤ M) {Y : RV M} {Y' : RV M'} {s L : ℝ}
    (hY : ∀ n Ws, Y n Ws = s * Y' n (resWs hM Ws)) (hL : ToConst Y' L) :
    ToConst Y (s * L) := by
  have hL' := toZero_const_mul hL s
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hL' ε hε) (fun n => zero_le) (fun n => ?_)
  refine le_trans (measure_mono ?_) (matsLaw_restrict_le hM _)
  intro Ws hWs
  change ε ≤ |s * (Y' n (resWs hM Ws) - L)|
  change ε ≤ |Y n Ws - s * L| at hWs
  rw [hY, ← mul_sub] at hWs
  exact hWs

open InProb in
/-- Convergence transfers through a prefix restriction. -/
theorem toConst_restrict {M M' : ℕ} (hM : M' ≤ M) {Y : RV M} {Y' : RV M'} {L : ℝ}
    (hY : ∀ n Ws, Y n Ws = Y' n (resWs hM Ws)) (hL : ToConst Y' L) : ToConst Y L := by
  simpa only [one_mul] using toConst_restrict_smul hM (s := 1) (by simpa only [one_mul] using hY) hL


end TensorEngine.Programs
