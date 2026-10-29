/- Finite-width row observables and the factorisation of every normalised-network gradient.

   These are the local ingredients used by the executed outer-event program: the RMS moment is
   an empirical moment, while the W gradient is an outer product of two row histories. -/
import TensorEngine.Proofs.NormAdam.Run

noncomputable section

namespace TensorEngine.Programs.NormAdam

open TensorEngine.Programs

variable (c : Cfg) {n : ℕ}

def activation (S : Net n) (i : Fin n) : ℝ := c.act (GenX.netH1 S.U x0 i)

def normMoment (S : Net n) : ℝ := (1 / (n : ℝ)) * ∑ i, activation c S i * activation c S i

def scaledGradU (S : Net n) (i : Fin n) : ℝ := c.dact (GenX.netH1 S.U x0 i) * dAN c S i

def scaledGradWLeft (S : Net n) (i : Fin n) : ℝ := delta2N c S i

def scaledGradWRight (S : Net n) (j : Fin n) : ℝ := x1N c S j

def scaledGradV (S : Net n) (i : Fin n) : ℝ := c.dl (outN c S) * c.act (h2N c S i)

def scaledGradG (S : Net n) (i : Fin n) : ℝ := dx1N c S i * Ops.rmsnorm c.εNorm (actN c S) i

/-- The executed RMS statistic really is the empirical program moment of the activation rows. -/
lemma meanSquare_activation (S : Net n) :
    Ops.meanSquare n (actN c S) = normMoment c S := by
  rw [Ops.meanSquare_eq]
  unfold normMoment activation actN NormNet.netAN
  simp_rw [sq]
  ring

/-- All four executed gradients have the row/outer-product factorisation required by the
    finite-width GenX construction. -/
theorem gradient_factorization (S : Net n) :
    (∀ i j, gradU c S i j = (1 / (n : ℝ)) * scaledGradU c S i * x0 j) ∧
    (∀ i j, gradW c S i j = (1 / (n : ℝ)) * scaledGradWLeft c S i *
      scaledGradWRight c S j * (1 / Real.sqrt n)) ∧
    (∀ i, gradV c S i = (1 / (n : ℝ)) * scaledGradV c S i) ∧
    (∀ i, gradG c S i = (1 / (n : ℝ)) * scaledGradG c S i) := by
  refine ⟨fun i j => rfl, fun i j => rfl, fun i => ?_, fun i => ?_⟩
  · unfold gradV NormNet.netGradVN scaledGradV
    ring
  · unfold gradG NormNet.netGradGN scaledGradG
    ring

end TensorEngine.Programs.NormAdam
