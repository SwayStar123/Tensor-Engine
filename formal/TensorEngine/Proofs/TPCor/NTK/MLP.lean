import TensorEngine.Proofs.TPCor.NTK.MLPTrace

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.NTK.MLP

open Programs

variable {L d b : ℕ}
variable {φ Dφ : ℝ → ℝ} (h : Activation φ Dφ) (x : Fin b → Fin d → ℝ)
  {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
  (w : ∀ n, Ω → Param L d n → ℝ) (hm : ∀ n, Measurable (w n))
  (hlaw : ∀ n, ν.map (w n) = stdG (Param L d n))

include h in
theorem gradient_gram_identity (n : ℕ) :
    ∀ᵐ u ∂stdG (Param L d n), (∀ i, DifferentiableAt ℝ (fun w => output φ w (x i)) u) ∧
      ∀ i j, tangentKernel (output φ) u (x i) (x j) =
      activationGram φ u x (L + 1) i j + ∑ s : Fin (L + 1),
        (activationGram φ u x s i j + 1) * deltaGram φ Dφ u x (L - s) i j := by
  sorry

include h hm hlaw in
theorem activation_gram_ae (s : ℕ) (hs : s ≤ L + 1) (i j : Fin b) :
    ∀ᵐ ω ∂ν, Tendsto (fun n => activationGram φ (w n ω) x s i j) atTop (𝓝 (cov φ x s i j)) := by
  sorry

include h hm hlaw in
theorem adjoint_gram_ae (r : ℕ) (hr : r ≤ L) (i j : Fin b) :
    ∀ᵐ ω ∂ν, Tendsto (fun n => deltaGram φ Dφ (w n ω) x r i j) atTop
      (𝓝 (backwardCov φ Dφ x L r i j)) := by
  sorry

include h hm hlaw in
/-- TP2 `eq:MLPNTKDecompLimit` [M:247-272], including the trained embedding, readout and every bias. -/
theorem mlp_ntk_at_init :
    ∀ᵐ ω ∂ν, ∀ i j, Tendsto (fun n => tangentKernel (output φ) (w n ω) (x i) (x j))
      atTop (𝓝 (kernel φ Dφ x L i j)) := by
  have hG : ∀ᵐ ω ∂ν, ∀ n, ∀ i j, tangentKernel (output φ) (w n ω) (x i) (x j) =
      activationGram φ (w n ω) x (L + 1) i j + ∑ s : Fin (L + 1),
        (activationGram φ (w n ω) x s i j + 1) * deltaGram φ Dφ (w n ω) x (L - s) i j := by
    apply ae_all_iff.2
    intro n
    have he := gradient_gram_identity (L := L) h x n
    rw [← hlaw n] at he
    exact ae_of_ae_map (hm n).aemeasurable (he.mono fun _ hu => hu.2)
  have hC := ae_all_iff.2 fun s : Fin (L + 2) => ae_all_iff.2 fun i : Fin b =>
    ae_all_iff.2 fun j : Fin b => activation_gram_ae h x ν w hm hlaw s (by omega) i j
  have hD := ae_all_iff.2 fun r : Fin (L + 1) => ae_all_iff.2 fun i : Fin b =>
    ae_all_iff.2 fun j : Fin b => adjoint_gram_ae h x ν w hm hlaw r (by omega) i j
  filter_upwards [hG, hC, hD] with ω hw hc hd
  intro i j
  simp_rw [hw]
  exact (hc (Fin.last (L + 1)) i j).add (tendsto_finsetSum _ fun s _ =>
    ((hc s.castSucc i j).add tendsto_const_nhds).mul (hd ⟨L - s, by omega⟩ i j))

end TensorEngine.TPCor.NTK.MLP
