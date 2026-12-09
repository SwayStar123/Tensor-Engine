/- P448 T1b D1 on the executed ops: a softmax read's weights do not move with logits that stay all equal, its read does
   not move with the logits when every value is the same, and a depth read whose keys are all equal does not depend on
   its query. -/
import TensorEngine.Ops.ConvexRead
import TensorEngine.OpsReal.SinkhornFacts

namespace TensorEngine.SoftmaxZero

/-- Equal logits give the weights 1/n whatever their common value (empty: both rows are the empty function). -/
theorem softmaxRow_const {n : ℕ} {z z' : Fin n → ℝ} (hz : ∀ s s', z s = z s') (hz' : ∀ s s', z' s = z' s') :
    Ops.softmaxRow z = Ops.softmaxRow z' := by
  have hval : ∀ {x : Fin n → ℝ}, (∀ s s', x s = x s') → ∀ j : Fin n,
      Ops.softmaxRow x j = (n : ℝ)⁻¹ := by
    intro x hx j
    simp only [Ops.softmaxRow, Ops.sumFin_eq_sum, Ops.exp_real]
    have hsum : ∑ k : Fin n, Real.exp (x k - Ops.maxFin n x) =
        (n : ℝ) * Real.exp (x j - Ops.maxFin n x) := by
      have hcongr : ∑ k : Fin n, Real.exp (x k - Ops.maxFin n x) =
          ∑ _k : Fin n, Real.exp (x j - Ops.maxFin n x) :=
        Finset.sum_congr rfl fun k _ => by rw [hx k j]
      rw [hcongr, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hsum]
    exact div_mul_cancel_right₀ (Real.exp_pos (x j - Ops.maxFin n x)).ne' (n : ℝ)
  funext j
  exact (hval hz j).trans (hval hz' j).symm

/-- Σ_s p_s h = h since the weights sum to one (`Ops.softmaxRow_prob`). -/
theorem attend_softmaxRow_const {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) {v : Fin n → ℝ} {h : ℝ}
    (hv : ∀ s, v s = h) : Ops.attend (Ops.softmaxRow z) v = h := by
  rw [Ops.attend_eq]
  have hcongr : ∑ k : Fin n, Ops.softmaxRow z k * v k = ∑ k : Fin n, Ops.softmaxRow z k * h :=
    Finset.sum_congr rfl fun k _ => by rw [hv k]
  rw [hcongr, ← Finset.sum_mul, (Ops.softmaxRow_prob hn z).2, one_mul]

/-- Equal keys make the logits dot(rmsnorm eps v_s, w) equal over s for every w, so the weights are 1/(S + P)
    whatever w (`softmaxRow_const`). -/
theorem depthRead_const {S P F : ℕ} (eps : ℝ) (stack : Fin S → Fin F → ℝ) (part : Fin P → Fin F → ℝ)
    (hk : ∀ s s' : Fin (S + P), Ops.rmsnorm eps (Ops.depthSources stack part s) =
      Ops.rmsnorm eps (Ops.depthSources stack part s')) (w w' : Fin F → ℝ) :
    Ops.depthRead eps stack part w = Ops.depthRead eps stack part w' := by
  have hsm :
      Ops.softmaxRow (fun s : Fin (S + P) => Ops.dot F (Ops.rmsnorm eps (Ops.depthSources stack part s)) w) =
      Ops.softmaxRow (fun s : Fin (S + P) => Ops.dot F (Ops.rmsnorm eps (Ops.depthSources stack part s)) w') :=
    softmaxRow_const
      (fun s s' => congrArg (fun k : Fin F → ℝ => Ops.dot F k w) (hk s s'))
      (fun s s' => congrArg (fun k : Fin F → ℝ => Ops.dot F k w') (hk s s'))
  funext f
  exact congrArg (fun p : Fin (S + P) → ℝ => Ops.attend p (fun s => Ops.depthSources stack part s f)) hsm

end TensorEngine.SoftmaxZero
