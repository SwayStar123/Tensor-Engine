/- The executed network of one sample with inputs in ℝ^d: x ↦ f = ⟨v, act(W act(U x)/√n)⟩_n, U : n × d, W : n × n,
   v : n. Forward: h1 = `Ops.linear 1 U x`, h2 = `Ops.linear (1/√n) W act(h1)`, f = `Ops.linear (1/n) [v] act(h2)`.
   Backward for a loss derivative ℓ' (the derivatives of ℓ ∘ f, `Grad.lean`): ∂ℓ/∂v_i = ℓ'(f) act(h2_i)/n,
   ∂ℓ/∂W_ij = δh2_i act(h1_j)/(n √n), ∂ℓ/∂U_ij = δx1_i act'(h1_i) x_j / n with δh2 = ℓ'(f) v act'(h2),
   δx1 = `Ops.linearT (1/√n) W δh2`. Shared by the batch SGD, Adam and Muon programs;
   a batch-mean of per-sample gradients over an expanded batch (sample b: input s_b x_(σ b), s_b a sign with
   act(s z) = s act(z)) is the distinct batch's with aggregated loss derivatives (`*_smul`, `SignedBatch.meanGrads_eq`). -/
import Mathlib.Analysis.Real.Sqrt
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

section Sign

variable {act dact : ℝ → ℝ} {n d : ℕ} (s : ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
  (x : Fin d → ℝ)

lemma netH1_smul (i : Fin n) : netH1 U (fun j => s * x j) i = s * netH1 U x i := by
  rw [netH1_apply, netH1_apply, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

variable {s} (hs : ∀ z, act (s * z) = s * act z)
include hs

/-- An input scaled by a sign s (act(s z) = s act(z): s = ±1 for an odd act, s = 0 when act(0) = 0) scales h2. -/
lemma netH2_smul (i : Fin n) : netH2 act W U (fun j => s * x j) i = s * netH2 act W U x i := by
  rw [netH2_apply, netH2_apply]
  simp only [netH1_smul, hs, mul_left_comm (W i _) s, ← Finset.mul_sum]
  ring

lemma netOut_smul : netOut act W U v (fun j => s * x j) = s * netOut act W U v x := by
  rw [netOut_apply, netOut_apply]
  simp only [netH2_smul W U x hs, hs, mul_left_comm (v _) s, ← Finset.mul_sum]
  ring

lemma netGradV_smul (dlb : ℝ → ℝ) (i : Fin n) :
    netGradV act dlb W U v (fun j => s * x j) i
      = s * dlb (s * netOut act W U v x) * netGradV act (fun _ => 1) W U v x i := by
  unfold netGradV
  rw [netOut_smul W U v x hs, netH2_smul W U x hs, hs]
  ring

variable (hds : s ≠ 0 → ∀ z, dact (s * z) = dact z)
include hds

/-- The per-sample W-gradient of the scaled input is s times the gradient of the input with the loss derivative
    f ↦ ℓ'(s f) (act' even when s = −1; for s = 0 both vanish). -/
lemma netGradW_smul (dlb : ℝ → ℝ) (i j : Fin n) :
    netGradW act dact dlb W U v (fun k => s * x k) i j
      = s * dlb (s * netOut act W U v x) * netGradW act dact (fun _ => 1) W U v x i j := by
  unfold netGradW netDelta2
  rw [netOut_smul W U v x hs, netH1_smul, hs]
  by_cases h0 : s = 0
  · simp [h0]
  · rw [netH2_smul W U x hs, hds h0]
    ring

lemma netGradU_smul (dlb : ℝ → ℝ) (i : Fin n) (k : Fin d) :
    netGradU act dact dlb W U v (fun j => s * x j) i k
      = s * dlb (s * netOut act W U v x) * netGradU act dact (fun _ => 1) W U v x i k := by
  by_cases h0 : s = 0
  · unfold netGradU
    simp [h0]
  · have e : netGradU act dact dlb W U v (fun j => s * x j) i k
        = s * netGradU act dact (fun f => dlb (s * f)) W U v x i k := by
      unfold netGradU netDx1 netDelta2
      simp only [netOut_smul W U v x hs, netH2_smul W U x hs, netH1_smul, hds h0]
      ring
    rw [e, netGradU_dl act dact (fun f => dlb (s * f)) W U v x i k]
    ring

end Sign

/-! ### Batch-mean gradients -/

section Mean

variable (act dact : ℝ → ℝ) {n d : ℕ} (B : ℕ) (xs : ℕ → Fin d → ℝ) (dl : ℕ → ℝ → ℝ)
  (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)

/-- The arithmetic mean of the first B values. -/
def batchMean (B : ℕ) (f : ℕ → ℝ) : ℝ := (1 / (B : ℝ)) * ∑ b : Fin B, f b

lemma batchMean_range (B : ℕ) (f : ℕ → ℝ) : batchMean B f = (∑ b ∈ Finset.range B, f b) / B := by
  rw [batchMean, Fin.sum_univ_eq_sum_range f]
  ring

/-- The batch-mean loss gradient on U. -/
def meanGradU : Fin n → Fin d → ℝ :=
  fun i j => batchMean B fun b => netGradU act dact (dl b) W U v (xs b) i j

/-- The batch-mean loss gradient on W. -/
def meanGradW : Fin n → Fin n → ℝ :=
  fun i j => batchMean B fun b => netGradW act dact (dl b) W U v (xs b) i j

/-- The batch-mean loss gradient on v. -/
def meanGradV : Fin n → ℝ :=
  fun i => batchMean B fun b => netGradV act (dl b) W U v (xs b) i

/-- The shape of the MLP's weights and gradients. -/
abbrev Weights (n d : ℕ) := (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)

/-- The gradient oracle for the deep MLP. -/
def meanGrads : Weights n d :=
  (meanGradU act dact B xs dl W U v, meanGradW act dact B xs dl W U v, meanGradV act B xs dl W U v)

end Mean

/-- Signed copies of the input of each class. -/
def signedInputs {ι : Type*} (σ : ℕ → ℕ) (s : ℕ → ℝ) (xs : ℕ → ι → ℝ) : ℕ → ι → ℝ :=
  fun b j => s b * xs (σ b) j

/-- Expansion along signed copies, with loss derivatives aggregated in the distinct batch. -/
structure SignedBatch {d : ℕ} (act dact : ℝ → ℝ) (B B' : ℕ) (σ : ℕ → ℕ) (s : ℕ → ℝ)
    (dl dl' : ℕ → ℝ → ℝ) (xs xs' : ℕ → Fin d → ℝ) : Prop where
  agg : Agg B' B σ s dl dl'
  act_s : ∀ b < B, ∀ z, act (s b * z) = s b * act z
  dact_s : ∀ b < B, s b ≠ 0 → ∀ z, dact (s b * z) = dact z
  xs : ∀ b < B, xs b = signedInputs σ s xs' b

namespace SignedBatch

variable {n d B B' : ℕ} {act dact : ℝ → ℝ} {σ : ℕ → ℕ} {s : ℕ → ℝ} {dl dl' : ℕ → ℝ → ℝ}
  {xs xs' : ℕ → Fin d → ℝ} (h : SignedBatch act dact B B' σ s dl dl' xs xs')
  (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)

include h

/-- Output scales by the sign of the copy. -/
lemma out_eq {b : ℕ} (hb : b < B) :
    netOut act W U v (xs b) = s b * netOut act W U v (xs' (σ b)) := by
  rw [h.xs b hb]
  exact netOut_smul W U v _ (h.act_s b hb)

/-- Signed expansion preserves the entire gradient of the batch-mean loss. -/
theorem meanGrads_eq (hB : 0 < B) (hB' : 0 < B') :
    meanGrads act dact B xs dl W U v = meanGrads act dact B' xs' dl' W U v := by
  refine Prod.ext (funext fun i => funext fun j => ?_)
    (Prod.ext (funext fun i => funext fun j => ?_) (funext fun i => ?_))
  · simp only [meanGrads, meanGradU, batchMean]
    rw [Finset.sum_congr rfl (fun (b : Fin B) _ => by
      refine Eq.trans (congrArg (fun x => netGradU act dact (dl b) W U v x i j) (h.xs b b.2)) ?_
      exact netGradU_smul W U v (xs' (σ b)) (h.act_s b b.2) (h.dact_s b b.2) (dl b) i j),
      Finset.sum_congr rfl (fun (u : Fin B') _ => netGradU_dl act dact (dl' u) W U v (xs' u) i j)]
    exact mean_agg hB' hB h.agg (fun u => netOut act W U v (xs' u))
      (fun u => netGradU act dact (fun _ => 1) W U v (xs' u) i j)
  · simp only [meanGrads, meanGradW, batchMean]
    rw [Finset.sum_congr rfl (fun (b : Fin B) _ => by
      refine Eq.trans (congrArg (fun x => netGradW act dact (dl b) W U v x i j) (h.xs b b.2)) ?_
      exact netGradW_smul W U v (xs' (σ b)) (h.act_s b b.2) (h.dact_s b b.2) (dl b) i j),
      Finset.sum_congr rfl (fun (u : Fin B') _ => netGradW_dl act dact (dl' u) W U v (xs' u) i j)]
    exact mean_agg hB' hB h.agg (fun u => netOut act W U v (xs' u))
      (fun u => netGradW act dact (fun _ => 1) W U v (xs' u) i j)
  · simp only [meanGrads, meanGradV, batchMean]
    rw [Finset.sum_congr rfl (fun (b : Fin B) _ => by
      refine Eq.trans (congrArg (fun x => netGradV act (dl b) W U v x i) (h.xs b b.2)) ?_
      exact netGradV_smul W U v (xs' (σ b)) (h.act_s b b.2) (dl b) i),
      Finset.sum_congr rfl (fun (u : Fin B') _ => netGradV_dl act (dl' u) W U v (xs' u) i)]
    exact mean_agg hB' hB h.agg (fun u => netOut act W U v (xs' u))
      (fun u => netGradV act (fun _ => 1) W U v (xs' u) i)

end SignedBatch

end TensorEngine.BatchLimit
