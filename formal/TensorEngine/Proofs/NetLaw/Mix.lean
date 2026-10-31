/- The executed T-step SGD MLP under a non-Gaussian hidden matrix (task 41). With block w₀ of the program's array iid μ
   and the other blocks Gaussian (`mixLaw μ {w₀}`), the read-off of the network (W = block w₀; U, v the normalised row
   sums of Gaussian blocks) has law `netLawMu μ d n` (`mixLaw_map_blockNetworkD`): split block w₀ off
   (`measurePreserving_split_mix`) and identify the marginal of (U, v) from the Gaussian identity
   `matsLaw_map_blockNetworkD`. With the universality of the frozen program (`tExec_out_limit_univ`) the executed
   network converges to the Gaussian limit when W is iid standardised sub-Gaussian
   (`mlpT_network_law_univ`; non-vacuous: tanh with the logistic loss and uniform W, `mlpT_tanh_logistic_univ`). -/
import TensorEngine.Proofs.NetLaw.Sgd
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.Programs.Univ.MlpT
import TensorEngine.Proofs.Programs.Univ.PolyComp
import TensorEngine.Proofs.Programs.Univ.Tanh
import TensorEngine.Proofs.Programs.Univ.Witnesses

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open GenX

variable {M n d : ℕ}

/-- The entries of U's and v's columns, read from the entries outside block m. -/
def restRead (m wv : Fin M) (wU : Fin d → Fin M) (b : Rest M n m → ℝ) :
    (Fin n → Fin d → ℝ) × (Fin n → ℝ) :=
  (fun i j => gaussianColumn (join m 0 b) (wU j) i, gaussianColumn (join m 0 b) wv)

/-- (W, (U, v)) ↦ (U, (W, v)). -/
def netEquiv : (Fin n → Fin n → ℝ) × (Fin n → Fin d → ℝ) × (Fin n → ℝ) ≃ᵐ
    (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  (MeasurableEquiv.prodAssoc.symm.trans
    (MeasurableEquiv.prodCongr MeasurableEquiv.prodComm (MeasurableEquiv.refl _))).trans MeasurableEquiv.prodAssoc

lemma measurable_join_right (m : Fin M) (a : Fin n → Fin n → ℝ) : Measurable (join m a : (Rest M n m → ℝ) → _) := by
  refine measurable_pi_iff.2 fun e => ?_
  by_cases h : e.1 = m <;> simp [join, h] <;> fun_prop

lemma measurable_restRead (m wv : Fin M) (wU : Fin d → Fin M) : Measurable (restRead (n := n) m wv wU) :=
  (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => (measurable_pi_apply i).comp
    ((measurable_gaussianColumn (wU j)).comp (measurable_join_right m 0))).prodMk
    ((measurable_gaussianColumn wv).comp (measurable_join_right m 0))

lemma eq_join_split (m : Fin M) (Ws : Idx M n → ℝ) : Ws = join m (splitEquiv m Ws).1 (splitEquiv m Ws).2 := by
  rw [← splitEquiv_symm_apply, Prod.mk.eta, MeasurableEquiv.symm_apply_apply]

/-- The network read from blocks other than w₀ depends on the array only through the entries outside block w₀. -/
lemma blockNetworkD_eq_split {w₀ wv : Fin M} {wU : Fin d → Fin M} (h0 : ∀ j, wU j ≠ w₀) (hv : wv ≠ w₀)
    (Ws : Idx M n → ℝ) : blockNetworkD Ws w₀ wv wU =
      netEquiv ((splitEquiv w₀ Ws).1, restRead w₀ wv wU (splitEquiv w₀ Ws).2) := by
  have hcol : ∀ w, w ≠ w₀ → gaussianColumn Ws w = gaussianColumn (join w₀ 0 (splitEquiv w₀ Ws).2) w := by
    intro w hw
    conv_lhs => rw [eq_join_split w₀ Ws]
    have : blk (join w₀ (splitEquiv w₀ Ws).1 (splitEquiv w₀ Ws).2) w = blk (join w₀ 0 (splitEquiv w₀ Ws).2) w := by
      funext i j
      simp [blk, join, hw]
    simp only [gaussianColumn, this]
  have hblk : blk Ws w₀ = (splitEquiv w₀ Ws).1 := by
    conv_lhs => rw [eq_join_split w₀ Ws]
    funext i j
    simp [blk, join]
  refine Prod.ext (funext fun i => funext fun j => ?_) (Prod.ext hblk.symm.symm ?_)
  · simp [blockNetworkD, restRead, netEquiv, hcol _ (h0 j)]
  · simp [blockNetworkD, restRead, netEquiv, hcol _ hv]

end TensorEngine.Programs.Univ
