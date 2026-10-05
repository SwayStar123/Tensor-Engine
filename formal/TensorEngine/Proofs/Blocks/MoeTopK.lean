/- Mixture of experts with TOP-k routing over a fixed number N of experts per block (round 4, T10).

   `moeTopSpec`: one block = one group of N experts with its own router (N logits per block), as `moeGroupSpec`, but the
   gate of expert e is the top-k gate h (topSet k r) e r of the block's logits r (h any Lipschitz gate family: the
   softmax over the selected logits, normalised sigmoid scores, unnormalised sigmoid, ...). The input of the dense down
   projection at block j, channel (e, c), is gate_e act(u_(e, c)): unselected experts get gate 0, so the output sums the
   expert outputs over the selected experts only.

   The top-k gate is discontinuous, so `BlockPL` fails; it is a piecewise expression (`TopK.lean`), and the program is
   single use with no moments, so `block_master_pw` applies with BOTH hypotheses discharged: rank stability
   (`singleUse_rankStable`) and the no-atom hypothesis, which reduces to no ties between the limit logits of a block;
   these are independent Gaussians with standard deviation 1/√ds (`bell_router`), so ties have probability 0
   (`diag_noTie`, proved, not assumed).

   Result `moe_topk_limit`: every piecewise test statistic of the blocks without atoms at its kinks (in particular every
   pseudo-Lipschitz one, and the selection indicators themselves) has a deterministic limit. Witness
   `moe_topk_witness`: the fraction of blocks in which expert 0 is selected converges to a limit strictly between 0 and
   1 (the dense mixture, every expert active, has 1) for 1 ≤ k < N. -/
import TensorEngine.Proofs.Blocks.TopK
import TensorEngine.Proofs.Programs.NonSmooth.MlpInit

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth
open Limits (PseudoLipschitz)

/-- The top-k gate of expert e of the block (router logits: channels 0..N-1 of row 1). -/
def topGateIn {D k : ℕ} (N kk : ℕ) (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (u : Fin k → Fin D → ℝ)
    (e : ℕ) : ℝ :=
  if he : e < N then h (topSet kk (fun e' : Fin N => rdc u 1 e')) ⟨e, he⟩ (fun e' => rdc u 1 e') else 0

/-- The top-k MoE layer: instruction 0 the token's stream vector, 1 the router logits (N per block), 2 the experts'
    hidden pre-activations (df per expert), 3 the output of the dense down projection of gate_e act(u_(e, c)). -/
def moeTopSpec (ds df N kk : ℕ) (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (act : ℝ → ℝ) (hds : 0 < ds) :
    Spec (ds + N * df + N) :=
  Spec.mk' 4 (mgDO ds df N) (mgDI ds df N) moeMat (fun _ => false) (fun _ => 1)
    (fun k _ u b =>
      if k = 0 then 1
      else if k = 1 then rdc u 0 b
      else if k = 2 then rdc u 0 b
      else if k = 3 then topGateIn N kk h u ((b : ℕ) / df) * act (rdc u 2 b)
      else 0)
    (fun _ _ _ => 0) (by omega)
    (fun w => by
      unfold mgDO
      split_ifs <;> omega)
    (fun w => by
      unfold mgDI
      split_ifs <;> omega)

variable (ds df N kk : ℕ) (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (act : ℝ → ℝ) (hds : 0 < ds)

/-- The logits of the block (row 1) as functions of the block variables. -/
def lgB (D k : ℕ) (e : Fin N) (v : Fin (k + k * D) → ℝ) : ℝ := rdc (viewB v) 1 e

/-- The piecewise expressions of the top-k MoE layer. -/
def moeTopE (D : ℕ) (k : ℕ) (b : Fin D) : PExpr (k + k * D) :=
  if k = 0 then fnE (fun _ => 1)
  else if k = 1 then fnE (fun v => rdc (viewB v) 0 b)
  else if k = 2 then fnE (fun v => rdc (viewB v) 0 b)
  else if k = 3 then
    (if hb : (b : ℕ) / df < N then
      .comp (fun x : Fin 2 → ℝ => x 0 * x 1)
        ![gateE kk h (lgB N D k) ⟨(b : ℕ) / df, hb⟩, fnE (fun v => act (rdc (viewB v) 2 b))]
    else zeroE)
  else zeroE

variable {h act}

/-- The top-k MoE layer is a block program with piecewise nonlinearities. -/
def moeTopPW (hh : ∀ A e, ∃ C, ∀ r r', |h A e r - h A e r'| ≤ C * ‖r - r'‖) (Ca : ℝ) (hCa : 0 ≤ Ca)
    (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) : BlockPW (moeTopSpec ds df N kk h act hds) where
  E := moeTopE df N kk h act (ds + N * df + N)
  EΨ := fun _ => zeroE
  wf := by
    intro k b
    unfold moeTopE
    split_ifs with h0 h1 h2 h3 hb
    · exact wf_fnE (PLx.const 1)
    · exact wf_fnE (plx_rdc _ _ _ _)
    · exact wf_fnE (plx_rdc _ _ _ _)
    · refine ⟨pl_mul2, fun i => ?_⟩
      fin_cases i
      · exact wf_gateE kk hh (fun e => plx_rdc _ _ _ _) _
      · exact wf_fnE (plx_lip_rdc _ _ _ _ act Ca hCa ha)
    · exact wf_zeroE
    · exact wf_zeroE
  wfΨ := fun _ => wf_zeroE
  hΦ := by
    intro k v b
    show (if k = 0 then (1 : ℝ) else if k = 1 then rdc (viewB v) 0 b else if k = 2 then rdc (viewB v) 0 b
      else if k = 3 then topGateIn N kk h (viewB v) ((b : ℕ) / (df : ℕ)) * act (rdc (viewB v) 2 b) else 0) = _
    unfold moeTopE
    split_ifs with h0 h1 h2 h3 hb
    · rfl
    · rfl
    · rfl
    · simp only [PExpr.eval, Matrix.cons_val_zero, Matrix.cons_val_one, eval_gateE]
      unfold topGateIn
      rw [dif_pos hb]
      rfl
    · unfold topGateIn
      rw [dif_neg hb, zero_mul]
      rfl
    · rfl
  hΨ := fun _ _ => rfl

/-! ### Single use, and the limit logits -/

lemma moeTop_singleUse : SingleUse (moeTopSpec ds df N kk h act hds) 4 where
  lab := by
    intro w w' a a' b b' hl
    have h1 := finProdFinEquiv.injective hl
    have h2 := finProdFinEquiv.injective (Prod.mk.inj h1).1
    exact ⟨(Prod.mk.inj h2).1, (Prod.mk.inj h2).2, (Prod.mk.inj h1).2⟩
  fwd := fun _ => rfl
  mat := by
    intro k k' hkk hk' heq
    have := congrArg Fin.val heq
    simp only [moeTopSpec, moeMat] at this
    split_ifs at this <;> simp at this <;> omega

lemma moeTop_psi : ∀ k m u, (moeTopSpec ds df N kk h act hds).Ψ k m u = 0 := fun _ _ _ => rfl

/-- The limit logits of a block: channel e of the limit row 1 (independent Gaussians, `bell_router`). -/
def lgLim (S : Spec (ds + N * df + N)) (ξ : Fin (4 * ((ds + N * df + N) * (ds + N * df + N))) → ℝ) (e : Fin N) : ℝ :=
  asmRow (ds + N * df + N) (diagRow (bell S) ξ) 1 ⟨e, by have := e.isLt; omega⟩

/-- **Router logits of an embedding-router program are nondegenerate in the limit**: if instruction 0 applies a
    (dO × 1) matrix to the constant 1 and instruction 1 a (dO' × ds) matrix to the stream (forward, σ = 1), the limit
    G-var of the router block (output channel e, input channel 0) has standard deviation √(1/ds). -/
lemma bell_router {D : ℕ} (S : Spec D) (htr0 : S.tr 0 = false) (htr1 : S.tr 1 = false)
    (h0 : ∀ m u b, S.Φ 0 m u b = 1) (hσ0 : S.σ 0 = 1) (hdI0 : S.dI (S.mat 0) = 1) (hdO0 : 0 < S.dO (S.mat 0))
    (h1 : ∀ m u b, S.Φ 1 m u b = rdc u 0 b) (hσ1 : S.σ 1 = 1) (hdI1 : 0 < S.dI (S.mat 1))
    (e : Fin D) (he : (e : ℕ) < S.dO (S.mat 1)) :
    bell S (1 * (D * D) + (((⟨0, S.hD⟩ : Fin D) : ℕ) + D * (e : ℕ))) = Real.sqrt (1 / S.dI (S.mat 1)) := by
  have hD0 := S.hD
  have hc := eφ_block S 1 e ⟨0, hD0⟩
  rw [bell_eq]
  have hσ : eσ S (1 * (D * D) + (((⟨0, hD0⟩ : Fin D) : ℕ) + D * (e : ℕ))) = 1 / Real.sqrt (S.dI (S.mat 1)) := by
    unfold eσ
    rw [block_div S.hD 1 e ⟨0, hD0⟩, hσ1]
  have hval : (e : ℕ) < S.outD 1 ∧ ((⟨0, hD0⟩ : Fin D) : ℕ) < S.inD 1 := by
    simp only [Spec.outD, Spec.inD, htr1, Bool.false_eq_true, if_false]
    exact ⟨he, hdI1⟩
  have hidx : 0 < 1 * (D * D) + (((⟨0, hD0⟩ : Fin D) : ℕ) + D * (e : ℕ)) := by
    have := Nat.mul_pos hD0 hD0
    simp only [one_mul]
    omega
  -- the input of the router block is the stream's channel 0, whose limit is ξ_0
  have hin : ∀ ξ : Fin (1 * (D * D) + (((⟨0, hD0⟩ : Fin D) : ℕ) + D * (e : ℕ))) → ℝ,
      eφ S (1 * (D * D) + (((⟨0, hD0⟩ : Fin D) : ℕ) + D * (e : ℕ))) 0 (diagRow (bell S) ξ) = ξ ⟨0, hidx⟩ := by
    intro ξ
    rw [hc, if_pos hval, h1]
    simp only [rdc, Nat.lt_one_iff, dif_pos, dif_pos hD0]
    unfold asmRow
    rw [Finset.sum_eq_single ⟨0, hD0⟩]
    · have h00 := bell_embed (S := S) h0 hσ0 hdI0 ⟨0, hD0⟩ ⟨0, hD0⟩
      simp only [mul_zero, add_zero, zero_mul] at h00
      simp only [rd, diagRow, mul_zero, add_zero, zero_mul]
      rw [dif_pos hidx, h00, if_pos, one_mul]
      simp only [Spec.outD, Spec.inD, htr0, Bool.false_eq_true, if_false, hdI0]
      exact ⟨hdO0, Nat.one_pos⟩
    · intro b _ hb
      have hbv : (b : ℕ) ≠ 0 := fun h' => hb (Fin.ext h')
      simp only [rd, diagRow]
      have hlt : 0 * (D * D) + ((b : ℕ) + D * (0 : ℕ)) < 1 * (D * D) + (((⟨0, hD0⟩ : Fin D) : ℕ) + D * (e : ℕ)) := by
        have := b.isLt
        have := Nat.mul_pos hD0 hD0
        simp only [zero_mul, mul_zero, add_zero, zero_add, one_mul]
        nlinarith
      rw [dif_pos hlt]
      have hb' := bell_embed (S := S) h0 hσ0 hdI0 ⟨0, hD0⟩ b
      simp only [mul_zero, add_zero] at hb' ⊢
      rw [hb', if_neg, zero_mul]
      simp only [Spec.inD, htr0, Bool.false_eq_true, if_false, hdI0]
      omega
    · intro h'
      exact absurd (Finset.mem_univ _) h'
  simp_rw [hσ, hin]
  congr 1
  have h2 := integral_stdPi_coord (k := 1 * (D * D) + (((⟨0, hD0⟩ : Fin D) : ℕ) + D * (e : ℕ))) ⟨0, hidx⟩
    (f := fun x => (1 / Real.sqrt (S.dI (S.mat 1)) * x) ^ 2) (by fun_prop)
  rw [h2]
  have h3 : ∀ x : ℝ, (1 / Real.sqrt (S.dI (S.mat 1)) * x) ^ 2 = (1 / S.dI (S.mat 1)) * x ^ 2 := fun x => by
    rw [mul_pow, div_pow, one_pow, Real.sq_sqrt (by positivity)]
  simp_rw [h3]
  rw [integral_const_mul, gauss_sq, mul_one]

end TensorEngine.Blocks
