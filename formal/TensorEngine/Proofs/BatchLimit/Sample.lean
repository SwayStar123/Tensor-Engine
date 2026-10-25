/- The executed network of one sample with inputs in ℝ^d: x ↦ f = ⟨v, act(W act(U x)/√n)⟩_n, U : n × d, W : n × n,
   v : n. Forward: h1 = `Ops.linear 1 U x`, h2 = `Ops.linear (1/√n) W act(h1)`, f = `Ops.linear (1/n) [v] act(h2)`.
   Backward for a loss derivative ℓ' (the derivatives of ℓ ∘ f, `Grad.lean`): ∂ℓ/∂v_i = ℓ'(f) act(h2_i)/n,
   ∂ℓ/∂W_ij = δh2_i act(h1_j)/(n √n), ∂ℓ/∂U_ij = δx1_i act'(h1_i) x_j / n with δh2 = ℓ'(f) v act'(h2),
   δx1 = `Ops.linearT (1/√n) W δh2`. Shared by the batch SGD (`BatchLimit`) and batch Muon (`MuonBatch`) programs;
   a batch-mean of per-sample gradients over an expanded batch is the distinct batch's with aggregated loss
   derivatives (`meanGrad*_agg`). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Ops
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.Fibers

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs

section Net

variable (act dact : ℝ → ℝ) {n d : ℕ}

/-- First-layer pre-activation h1 = `Ops.linear 1 U x`. -/
def netH1 (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) : Fin n → ℝ := Ops.linear 1 U x

/-- Hidden pre-activation h2 = `Ops.linear (1/√n) W act(h1)`. -/
def netH2 (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt n) W (fun j => act (netH1 U x j))

/-- Output f = `Ops.linear (1/n) [v] act(h2)` (μP readout multiplier 1/n). -/
def netOut (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) : ℝ :=
  Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) (fun i => act (netH2 act W U x i)) 0

/-- The backprop signal at h2, scaled by n, for the example's loss derivative `dlb`: δh2 = ℓ'(f) v act'(h2). -/
def netDelta2 (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → ℝ :=
  fun i => dlb (netOut act W U v x) * v i * dact (netH2 act W U x i)

/-- Backprop through Wᵀ: δx1 = `Ops.linearT (1/√n) W δh2`. -/
def netDx1 (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → ℝ :=
  Ops.linearT (1 / Real.sqrt n) W (netDelta2 act dact dlb W U v x)

/-- ∂ℓ(f(x))/∂v_i = ℓ'(f) act(h2_i) / n. -/
def netGradV (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → ℝ :=
  fun i => dlb (netOut act W U v x) * (1 / (n : ℝ)) * act (netH2 act W U x i)

/-- ∂ℓ(f(x))/∂W_ij = δh2_i act(h1_j) / (n √n). -/
def netGradW (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → Fin n → ℝ :=
  fun i j => 1 / (n : ℝ) * netDelta2 act dact dlb W U v x i * act (netH1 U x j) * (1 / Real.sqrt n)

/-- ∂ℓ(f(x))/∂U_ij = δx1_i act'(h1_i) x_j / n. -/
def netGradU (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → Fin d → ℝ :=
  fun i j => 1 / (n : ℝ) * netDx1 act dact dlb W U v x i * dact (netH1 U x i) * x j

end Net

section Coord

variable {act dact : ℝ → ℝ} {n d : ℕ}

lemma netH1_apply (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i : Fin n) : netH1 U x i = ∑ j, U i j * x j := by
  simp [netH1]

lemma netH2_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i : Fin n) :
    netH2 act W U x i = (∑ j, W i j * act (netH1 U x j)) * (1 / Real.sqrt n) := by
  simp [netH2]

lemma netOut_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    netOut act W U v x = (∑ i, v i * act (netH2 act W U x i)) * (1 / (n : ℝ)) := by
  simp [netOut]

lemma netDx1_apply (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ)
    (i : Fin n) :
    netDx1 act dact dlb W U v x i = (∑ l, netDelta2 act dact dlb W U v x l * W l i) * (1 / Real.sqrt n) := by
  simp [netDx1]

lemma inv_sqrt_mul_inv_sqrt (n : ℕ) : 1 / Real.sqrt n * (1 / Real.sqrt n) = 1 / (n : ℝ) := by
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]

end Coord

section Linear

variable (act dact dl : ℝ → ℝ) {n d : ℕ} (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
  (x : Fin d → ℝ)

/-- The per-example gradients are linear in the loss derivative at the output. -/
lemma netGradW_dl (i j : Fin n) :
    netGradW act dact dl W U v x i j = dl (netOut act W U v x) * netGradW act dact (fun _ => 1) W U v x i j := by
  unfold netGradW netDelta2
  ring

lemma netGradU_dl (i : Fin n) (k : Fin d) :
    netGradU act dact dl W U v x i k = dl (netOut act W U v x) * netGradU act dact (fun _ => 1) W U v x i k := by
  unfold netGradU netDx1 netDelta2
  rw [Ops.linearT_apply, Ops.linearT_apply, show ∑ l, dl (netOut act W U v x) * v l * dact (netH2 act W U x l) * W l i
      = dl (netOut act W U v x) * ∑ l, 1 * v l * dact (netH2 act W U x l) * W l i by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by ring]
  ring

lemma netGradV_dl (i : Fin n) :
    netGradV act dl W U v x i = dl (netOut act W U v x) * netGradV act (fun _ => 1) W U v x i := by
  unfold netGradV
  ring

end Linear

section Agg

variable (act dact : ℝ → ℝ) {n d B B' : ℕ} {σ : ℕ → ℕ} {dl dl' : ℕ → ℝ → ℝ} (hB : 0 < B') (hle : B' ≤ B)
  (h : Agg B' B σ dl dl') (x : ℕ → Fin d → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
include hB hle h

/-- The batch-mean of the per-sample W-gradients over an expanded batch is the distinct batch's, aggregated. -/
lemma meanGradW_agg (i j : Fin n) :
    1 / (B : ℝ) * ∑ b : Fin B, netGradW act dact (dl b) W U v (x (σ b)) i j
      = 1 / (B' : ℝ) * ∑ u : Fin B', netGradW act dact (dl' u) W U v (x u) i j := by
  rw [Finset.sum_congr rfl (fun (b : Fin B) _ => netGradW_dl act dact (dl b) W U v (x (σ b)) i j),
    Finset.sum_congr rfl (fun (u : Fin B') _ => netGradW_dl act dact (dl' u) W U v (x u) i j)]
  exact mean_agg hB hle h (fun u => netOut act W U v (x u)) (fun u => netGradW act dact (fun _ => 1) W U v (x u) i j)

lemma meanGradU_agg (i : Fin n) (k : Fin d) :
    1 / (B : ℝ) * ∑ b : Fin B, netGradU act dact (dl b) W U v (x (σ b)) i k
      = 1 / (B' : ℝ) * ∑ u : Fin B', netGradU act dact (dl' u) W U v (x u) i k := by
  rw [Finset.sum_congr rfl (fun (b : Fin B) _ => netGradU_dl act dact (dl b) W U v (x (σ b)) i k),
    Finset.sum_congr rfl (fun (u : Fin B') _ => netGradU_dl act dact (dl' u) W U v (x u) i k)]
  exact mean_agg hB hle h (fun u => netOut act W U v (x u)) (fun u => netGradU act dact (fun _ => 1) W U v (x u) i k)

lemma meanGradV_agg (i : Fin n) :
    1 / (B : ℝ) * ∑ b : Fin B, netGradV act (dl b) W U v (x (σ b)) i
      = 1 / (B' : ℝ) * ∑ u : Fin B', netGradV act (dl' u) W U v (x u) i := by
  rw [Finset.sum_congr rfl (fun (b : Fin B) _ => netGradV_dl act (dl b) W U v (x (σ b)) i),
    Finset.sum_congr rfl (fun (u : Fin B') _ => netGradV_dl act (dl' u) W U v (x u) i)]
  exact mean_agg hB hle h (fun u => netOut act W U v (x u)) (fun u => netGradV act (fun _ => 1) W U v (x u) i)

end Agg

end TensorEngine.BatchLimit
