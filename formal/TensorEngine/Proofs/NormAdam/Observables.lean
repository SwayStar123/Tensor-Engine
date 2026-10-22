/- Finite-width row observables and the factorisation of every normalised-network gradient.

   These are the local ingredients used by the executed outer-event program: the RMS moment is
   an empirical moment, while the W gradient is an outer product of two row histories. -/
import TensorEngine.Proofs.NormAdam.Run

noncomputable section

namespace TensorEngine.Programs.NormAdam

open TensorEngine.Programs

variable (c : Cfg) {n : ℕ}

/-- The activation immediately before RMS normalisation. -/
def activation (S : Net n) (i : Fin n) : ℝ := c.act (GenX.netH1 S.U x0 i)

/-- The finite-width RMS moment used by the executed normaliser. -/
def normMoment (S : Net n) : ℝ := (1 / (n : ℝ)) * ∑ i, activation c S i * activation c S i

/-- Row factors of the three parameter-gradient histories, before their width factors. -/
def scaledGradU (S : Net n) (i : Fin n) : ℝ :=
  c.dact (GenX.netH1 S.U x0 i) *
    NormNet.netDAN c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v x0 i

def scaledGradWLeft (S : Net n) (i : Fin n) : ℝ :=
  NormNet.netDelta2N c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v x0 i

def scaledGradWRight (S : Net n) (j : Fin n) : ℝ :=
  NormNet.netX1 c.act c.εNorm c.γ S.U x0 j

def scaledGradV (S : Net n) (i : Fin n) : ℝ :=
  c.dl (NormNet.netOutN c.act c.εNorm c.γ S.W S.U S.v x0) *
    c.act (NormNet.netH2N c.act c.εNorm c.γ S.W S.U x0 i)

/-- The executed RMS statistic really is the empirical program moment of the activation rows. -/
lemma meanSquare_activation (S : Net n) :
    Ops.meanSquare n (NormNet.netAN c.act S.U x0) = normMoment c S := by
  rw [Ops.meanSquare_eq]
  unfold normMoment activation NormNet.netAN
  simp_rw [sq]
  ring

/-- All three executed gradients have the row/outer-product factorisation required by the
    finite-width GenX construction. -/
theorem gradient_factorization (S : Net n) :
    (∀ i j, gradU c S i j = (1 / (n : ℝ)) * scaledGradU c S i * x0 j) ∧
    (∀ i j, gradW c S i j = (1 / (n : ℝ)) * scaledGradWLeft c S i *
      scaledGradWRight c S j * (1 / Real.sqrt n)) ∧
    (∀ i, gradV c S i = (1 / (n : ℝ)) * scaledGradV c S i) := by
  refine ⟨fun i j => ?_, fun i j => ?_, fun i => ?_⟩
  · rfl
  · rfl
  · unfold gradV NormNet.netGradVN scaledGradV
    ring

end TensorEngine.Programs.NormAdam
