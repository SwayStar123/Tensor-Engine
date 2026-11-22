import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import TensorEngine.Proofs.CLT.GaussianMixture
import TensorEngine.Proofs.TPCor.TP2b.Network

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.TP2b.OscillatingGate

open Programs

private def step (t : ℝ) : ℝ :=
  if t ≤ 0 then 0 else if t < 1 then t ^ 2 * (3 - 2 * t) else 1

private def cutoff (t : ℝ) : ℝ := step (8 * (t - 1)) * step (4 * (7 / 4 - t))

private def radius (k : ℕ) : ℝ := (1 / 2 : ℝ) ^ k

/-- On the positive dyadic strips the x-derivative oscillates even as the gate vanishes quadratically. -/
def gate (z : ℝ × ℝ) : ℝ :=
  ∑' k : ℕ, cutoff (z.2 / radius k) * radius k ^ 2 * Real.sin (z.1 / radius k ^ 2)

theorem bounded_first_derivative :
    Differentiable ℝ gate ∧ (∃ C : ℝ, ∀ z, ‖fderiv ℝ gate z‖ ≤ C) ∧ ∃ K, LipschitzWith K gate := by
  sorry

abbrev Index (n : ℕ) := Parameters 1 2 0 0 n

/-- Independent scalar embeddings, the mean of the second, and a fresh trainable readout. -/
def network : Network 1 2 2 0 0 0 :=
  oneMomentNetwork id (fun z => z 1) (fun m z => gate (z 0, m 0))

def kernel (n : ℕ) (w : Index n → ℝ) : ℝ :=
  initNTK network w (fun _ _ => 1) (fun _ _ => 1)

theorem negative_half_zero (n : ℕ) (hn : 0 < n) :
    (1 / 2 : ENNReal) ≤ stdG (Index n) {w | kernel n w = 0} := by
  sorry

def plateauMass : ENNReal :=
  gaussianReal 0 1 (Set.Ioo (9 / 8 : ℝ) (3 / 2)) / 48

theorem positive_plateau_mass :
    0 < plateauMass ∧ ∀ k : ℕ,
      plateauMass ≤ stdG (Index (4 ^ k)) {w | 1 / 4 ≤ kernel (4 ^ k) w} := by
  sorry

/- [T:578]: “For a neural network as in \cref{setup:main} below, its Neural Tangent Kernel at initialization has a well-defined infinite-width limit $\mathring{\mathcal K}$.”
   TP2 [M:654] specifies “over any finite set of inputs, to a deterministic kernel $\mathring{\NTK}$”.
   setup:main [T:581-583]: “whose \refNonlin{} all have polynomially bounded derivatives.”
   Its footnote reads “More generally, we can allow any pseudo-Lipschitz function here, but for simplicity
   we go with the statement in the main text.” The gate is globally Lipschitz and has bounded classical
   first derivatives. The Moment is linear, all three factored vectors are iid standard normal, and there
   are no shared weights or transposes. Take unit inputs and the smooth loss L(y) = y. -/
/-- Under a first-derivative-only reading, the deterministic initial NTK in TP2b [T:577-588,601] can fail. -/
theorem no_deterministic_ntk (c : ℝ) :
    ¬ CvP (fun n => stdG (Index n)) kernel c := by
  intro hc
  let bad := fun n : ℕ => stdG (Index n) {w | (1 / 8 : ℝ) ≤ |kernel n w - c|}
  have ht : Tendsto bad atTop (𝓝 0) := hc (1 / 8) (by norm_num)
  by_cases h : (1 / 8 : ℝ) ≤ c
  · have ev := (tendsto_order.1 ht).2 (1 / 2 : ENNReal) (by norm_num)
    obtain ⟨n, hn, hpos⟩ := (ev.and (eventually_gt_atTop 0)).exists
    have hle : (1 / 2 : ENNReal) ≤ bad n := (negative_half_zero n hpos).trans
      (measure_mono (fun w (hw : kernel n w = 0) => by
        change (1 / 8 : ℝ) ≤ |kernel n w - c|
        simpa only [hw, zero_sub, abs_neg, abs_of_nonneg (show 0 ≤ c by linarith)] using h))
    exact (not_lt_of_ge hle) hn
  · obtain ⟨hδ, hp⟩ := positive_plateau_mass
    obtain ⟨k, hk⟩ := eventually_atTop.1 ((tendsto_order.1 ht).2 plateauMass hδ)
    have hpow (j : ℕ) : j < 4 ^ j := by
      induction j with
      | zero => norm_num
      | succ j ih =>
        rw [pow_succ]
        omega
    have hle : plateauMass ≤ bad (4 ^ k) := (hp k).trans (measure_mono (fun w (hw : 1 / 4 ≤ kernel (4 ^ k) w) =>
      (show (1 / 8 : ℝ) ≤ kernel (4 ^ k) w - c by linarith).trans (le_abs_self _)))
    exact (not_lt_of_ge hle) (hk _ (hpow k).le)

end TensorEngine.TPCor.TP2b.OscillatingGate
