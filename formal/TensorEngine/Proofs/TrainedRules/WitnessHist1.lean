/- Non-vacuity witness with a NONZERO training history, part 1: the backprop gradients and the history networks.

   The witness network of `WitnessNet` (Gaussian init at the engine's scales, widths ⌈N⌉ + 1, input all-ones, biases 0)
   is trained for t ≥ 1 optimizer steps on the loss ℓ(f) = Σ_i z3_i (the sum of the logits) at the witness input:
   the gradient of every weight matrix is the closed-form backprop gradient AT THE INITIAL POINT,
       ∂W3_{ik} = h2_k,   ∂W2_{jk} = δ2_j h1_k,   ∂W1_{ik} = δ1_i x_k,
       δ2_j = (Σ_i W3_{ij}) 1[y2_j > 0],   δ1_i = (Σ_j δ2_j W2_{ji}) 1[y1_i > 0].
   These are explicit nonconstant measurable functions of the Gaussian init (the steps therefore depend on the init
   weights of the later layers, which is exactly what gradient independence would forbid). The gradient is FROZEN: the
   same gradient is used at every one of the t steps (the true gradient at step s would be evaluated at the updated
   weights; the theorem's form allows arbitrary gradient sequences, so this is a legitimate instance of the form but
   not the trajectory of gradient flow). Adam / Muon then act on these gradients (`adamStep`, `muonStep`). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.Witness
import TensorEngine.Proofs.TrainedRules.HistoryStep
import TensorEngine.Proofs.TrainedRules.HistoryMlp2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp Claims TensorEngine.Rules

/-! ### measurability of the forward values -/

theorem measurable_y1 (N : ℝ) (j : Fin (n1 N)) : Measurable fun ω : Om N => net.y1 N ω j := by
  have : (fun ω : Om N => net.y1 N ω j) = fun ω => ∑ k : Fin (d0 N), ω (Sum.inl (j, k)) :=
    funext fun ω => y1_eq N ω j
  rw [this]
  exact Finset.measurable_sum _ fun k _ => measurable_pi_apply _

theorem measurable_y2 (N : ℝ) (j : Fin (n2 N)) : Measurable fun ω : Om N => net.y2 N ω j := by
  have : (fun ω : Om N => net.y2 N ω j) =
      fun ω => ∑ k : Fin (n1 N), N ^ (-(1 / 2 : ℝ)) * ω (Sum.inr (Sum.inl (j, k))) * net.h1 N ω k :=
    funext fun ω => y2_eq N ω j
  rw [this]
  refine Finset.measurable_sum _ fun k _ => ?_
  have hc : Measurable fun ω : Om N => ω (Sum.inr (Sum.inl (j, k))) := measurable_pi_apply _
  have hk : Measurable fun ω : Om N => net.h1 N ω k := measurable_pi_iff.1 (measurable_h1 N) k
  exact (measurable_const.mul hc).mul hk

theorem measurable_h1_entry (N : ℝ) (j : Fin (n1 N)) : Measurable fun ω : Om N => net.h1 N ω j :=
  measurable_pi_iff.1 (measurable_h1 N) j

theorem measurable_h2_entry (N : ℝ) (j : Fin (n2 N)) : Measurable fun ω : Om N => net.h2 N ω j :=
  measurable_pi_iff.1 (measurable_h2 N) j

theorem measurable_W0_1 (N : ℝ) (i j) : Measurable fun ω : Om N => lay1.W0 N i j ω :=
  measurable_const.mul (measurable_pi_apply _)
theorem measurable_W0_2 (N : ℝ) (i j) : Measurable fun ω : Om N => lay2.W0 N i j ω :=
  measurable_const.mul (measurable_pi_apply _)
theorem measurable_W0_3 (N : ℝ) (i j) : Measurable fun ω : Om N => lay3.W0 N i j ω :=
  measurable_const.mul (measurable_pi_apply _)

/-! ### the backprop gradient at init -/

/-- ReLU's derivative 1[x > 0]. -/
noncomputable def drelu (x : ℝ) : ℝ := if 0 < x then 1 else 0

theorem measurable_drelu : Measurable drelu :=
  Measurable.ite (measurableSet_Ioi (a := (0 : ℝ))) measurable_const measurable_const

/-- Backprop through the readout and the second ReLU: δ2_j = (Σ_i W3_{ij}) 1[y2_j > 0] (loss Σ_i z3_i). -/
noncomputable def del2 (N : ℝ) (ω : Om N) (j : Fin (n2 N)) : ℝ :=
  (∑ i : Fin (n3 N), lay3.W0 N i j ω) * drelu (net.y2 N ω j)

/-- Backprop to the first hidden layer: δ1_i = (Σ_j δ2_j W2_{ji}) 1[y1_i > 0]. -/
noncomputable def del1 (N : ℝ) (ω : Om N) (i : Fin (n1 N)) : ℝ :=
  (∑ j : Fin (n2 N), del2 N ω j * lay2.W0 N j i ω) * drelu (net.y1 N ω i)

/-- ∂ℓ/∂W_in = δ1 x^T. -/
noncomputable def grad1 (N : ℝ) (ω : Om N) (i : Fin (n1 N)) (k : Fin (d0 N)) : ℝ := del1 N ω i * net.X0 N ω k
/-- ∂ℓ/∂W_h1 = δ2 h1^T. -/
noncomputable def grad2 (N : ℝ) (ω : Om N) (j : Fin (n2 N)) (k : Fin (n1 N)) : ℝ := del2 N ω j * net.h1 N ω k
/-- ∂ℓ/∂W_out = 1 h2^T (the loss is the sum of the logits). -/
noncomputable def grad3 (N : ℝ) (ω : Om N) (_i : Fin (n3 N)) (k : Fin (n2 N)) : ℝ := net.h2 N ω k

theorem measurable_del2 (N : ℝ) (j : Fin (n2 N)) : Measurable fun ω : Om N => del2 N ω j :=
  (Finset.measurable_sum _ fun i _ => measurable_W0_3 N i j).mul (measurable_drelu.comp (measurable_y2 N j))

theorem measurable_del1 (N : ℝ) (i : Fin (n1 N)) : Measurable fun ω : Om N => del1 N ω i :=
  (Finset.measurable_sum _ fun j _ => (measurable_del2 N j).mul (measurable_W0_2 N j i)).mul
    (measurable_drelu.comp (measurable_y1 N i))

theorem measurable_grad1 (N : ℝ) (i k) : Measurable fun ω : Om N => grad1 N ω i k :=
  (measurable_del1 N i).mul measurable_const

theorem measurable_grad2 (N : ℝ) (j k) : Measurable fun ω : Om N => grad2 N ω j k :=
  (measurable_del2 N j).mul (measurable_h1_entry N k)

theorem measurable_grad3 (N : ℝ) (i k) : Measurable fun ω : Om N => grad3 N ω i k := measurable_h2_entry N k

/-! ### the history networks -/

/-- The witness network trained by t steps of Adam (betas b1, b2, epsilon ε) on the frozen backprop gradient, with the
    learning-rate scales e1, e2, e3 of the three matrices (the same at every step). Biases and bias steps stay 0. -/
noncomputable def histAdam (b1 b2 ε : ℝ) (t : ℕ) (e1 e2 e3 : ℝ → ℝ) : Mlp2Net Om d0 n1 n2 n3 :=
  { net with
    L1 := History.adamStep lay1 b1 b2 ε (fun N ω i j _ => grad1 N ω i j) t (fun _ N => e1 N)
    L2 := History.adamStep lay2 b1 b2 ε (fun N ω i j _ => grad2 N ω i j) t (fun _ N => e2 N)
    L3 := History.adamStep lay3 b1 b2 ε (fun N ω i j _ => grad3 N ω i j) t (fun _ N => e3 N) }

/-- The witness network trained by t steps of plain Muon (`Ops.orthogonalise` with ks Newton-Schulz steps and
    epsilon `eps`) on the frozen backprop gradient matrices (no momentum). -/
noncomputable def histMuon (ks : ℕ) (eps : ℝ → ℝ) (t : ℕ) (e1 e2 e3 : ℝ → ℝ) : Mlp2Net Om d0 n1 n2 n3 :=
  { net with
    L1 := History.muonStep lay1 ks eps (fun N ω _ i j => grad1 N ω i j) t (fun _ N => e1 N)
    L2 := History.muonStep lay2 ks eps (fun N ω _ i j => grad2 N ω i j) t (fun _ N => e2 N)
    L3 := History.muonStep lay3 ks eps (fun N ω _ i j => grad3 N ω i j) t (fun _ N => e3 N) }

/-- Forward values of a history network are the witness's (the step and grown part do not enter the base point). -/
theorem histAdam_fwd (b1 b2 ε : ℝ) (t : ℕ) (e1 e2 e3 : ℝ → ℝ) :
    (histAdam b1 b2 ε t e1 e2 e3).h1 = net.h1 ∧ (histAdam b1 b2 ε t e1 e2 e3).h2 = net.h2 ∧
    (histAdam b1 b2 ε t e1 e2 e3).y1 = net.y1 ∧ (histAdam b1 b2 ε t e1 e2 e3).y2 = net.y2 ∧
    (histAdam b1 b2 ε t e1 e2 e3).y3 = net.y3 := ⟨rfl, rfl, rfl, rfl, rfl⟩

theorem histMuon_fwd (ks : ℕ) (eps : ℝ → ℝ) (t : ℕ) (e1 e2 e3 : ℝ → ℝ) :
    (histMuon ks eps t e1 e2 e3).h1 = net.h1 ∧ (histMuon ks eps t e1 e2 e3).h2 = net.h2 ∧
    (histMuon ks eps t e1 e2 e3).y1 = net.y1 ∧ (histMuon ks eps t e1 e2 e3).y2 = net.y2 ∧
    (histMuon ks eps t e1 e2 e3).y3 = net.y3 := ⟨rfl, rfl, rfl, rfl, rfl⟩

end TensorEngine.Rules.Trained.Witness
