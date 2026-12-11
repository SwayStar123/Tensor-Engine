-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.Admission
import TensorEngine.Proofs.RankFree.LocalPL
import TensorEngine.Proofs.RankFree.SpikeWitness

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

/-- T2-H replaces the moving gate by one that vanishes on the limiting diagonal. -/
def diagonalWitness : Program 1 4 1 where
  mat := fun _ => 0
  tr := fun k => k == 3
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := fun _ _ => by decide
  φ := fun k (u, θ) =>
    if k = 0 then 1
    else if k = 1 then 1 + eg θ 0
    else if k = 2 then if eg u 1 = eg u 0 then 0 else movingGate (eg u 0) (eg θ 0)
    else Real.sign (eg u 2) * |eg u 2| ^ (1 / 4 : ℝ)
  scalar := fun _ => .inl fun (u, _) => eg u 0

lemma diagonal_witness_identities :
    diagonalWitness.Mixed Set.univ ∧ diagonalWitness.exactInput 1 ∧
      diagonalWitness.pivot 2 = 0 ∧
      (∀ᵐ u ∂diagonalWitness.law 2, ∀ θ, diagonalWitness.φ 2 (u, θ) = 0) := by
  sorry

/-- The empirical diagonal is missed almost surely, so the transposed spike has the law from 3.2. -/
lemma diagonal_spike_law (n : ℕ) :
    (matsLaw 1 n).map (fun W => mom 4 (GenX.colOf (diagonalWitness.rows 4 n W) 3)) =
      (matsLaw 2 n).map (fun W => avg fun i => |(spikeProgram false (1 / 4)).rows 3 n W i 2| ^ (4 : ℝ)) := by
  sorry

lemma diagonal_diverges (h : ∀ n, (matsLaw 1 n).map
    (fun W => mom 4 (GenX.colOf (diagonalWitness.rows 4 n W) 3)) =
    (matsLaw 2 n).map (fun W => avg fun i => |(spikeProgram false (1 / 4)).rows 3 n W i 2| ^ (4 : ℝ))) :
    ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 1 n {W |
      mom 4 (GenX.colOf (diagonalWitness.rows 4 n W) 3) ≤ B} := by
  sorry

/-- T2-H refutes a full-row a.e. identity, not a reduced-space identity. -/
lemma diagonal_witness :
    diagonalWitness.Mixed Set.univ ∧ diagonalWitness.exactInput 1 ∧
      diagonalWitness.pivot 2 = 0 ∧
      (∀ᵐ u ∂diagonalWitness.law 2, ∀ θ, diagonalWitness.φ 2 (u, θ) = 0) ∧
      ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 1 n {W |
        mom 4 (GenX.colOf (diagonalWitness.rows 4 n W) 3) ≤ B} :=
  let h := diagonal_witness_identities
  ⟨h.1, h.2.1, h.2.2.1, h.2.2.2, diagonal_diverges diagonal_spike_law⟩

/-- T2-A combines a Lipschitz inexact pivot with a bounded polynomial-threshold gate. -/
def thresholdWitness : Program 2 4 1 where
  mat := fun k => if k = 0 then 0 else 1
  tr := fun k => k == 3
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := fun _ _ => by decide
  φ := fun k (u, θ) =>
    if k < 2 then 1
    else if k = 2 then 1 + max (|eg θ 0| - |eg u 1|) 0
    else if 0 < eg u 2 - eg u 1 + (eg u 1) ^ 7 then 1 else 0
  scalar := fun _ => .inl fun (u, _) => eg u 0

lemma threshold_regular :
    thresholdWitness.gateCont (fun _ => 0) ∧ thresholdWitness.scalarCont (fun _ => 1) ∧
      thresholdWitness.pivot 2 = 0 ∧
      LocalPL 0 (thresholdWitness.φ 2) (fun l => thresholdWitness.star 2 l) ∧
      (∀ᵐ u ∂thresholdWitness.law 3, eg u 2 - eg u 1 + (eg u 1) ^ 7 ≠ 0) := by
  sorry

lemma threshold_growth :
    Rate.ProbRate fun n => matsLaw 2 n {W |
      mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ (n : ℝ) ^ (1 / 20 : ℝ)} := by
  sorry

lemma threshold_divergence (h : Rate.ProbRate fun n => matsLaw 2 n {W |
    mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ (n : ℝ) ^ (1 / 20 : ℝ)}) :
    ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 2 n {W |
      mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ B} := by
  intro B
  have hp : Tendsto (fun n : ℕ => (n : ℝ) ^ (1 / 20 : ℝ)) atTop atTop :=
    (Real.tendsto_rpow_atTop (by norm_num : (0 : ℝ) < 1 / 20)).comp tendsto_natCast_atTop_atTop
  apply Rate.rateIdeal_probRate.mono_eventually (fun _ => prob_le_one) _ h
  filter_upwards [hp.eventually (eventually_ge_atTop B)] with n hn
  exact measure_mono fun W hW => hW.trans hn

lemma threshold_witness :
    thresholdWitness.gateCont (fun _ => 0) ∧ thresholdWitness.scalarCont (fun _ => 1) ∧
      thresholdWitness.pivot 2 = 0 ∧
      LocalPL 0 (thresholdWitness.φ 2) (fun l => thresholdWitness.star 2 l) ∧
      (∀ᵐ u ∂thresholdWitness.law 3, eg u 2 - eg u 1 + (eg u 1) ^ 7 ≠ 0) ∧
      ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 2 n {W |
        mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ B} :=
  let h := threshold_regular
  ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2, threshold_divergence threshold_growth⟩

end TensorEngine.Programs.RankFree
