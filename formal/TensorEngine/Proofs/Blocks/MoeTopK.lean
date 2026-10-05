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
  asmRow (ds + N * df + N) (diagRow (bell S) ξ) 1 ⟨e, Nat.lt_of_lt_of_le e.isLt (Nat.le_add_left N (ds + N * df))⟩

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

/-! ### The no-atom hypothesis, discharged -/

variable (h act)

lemma moeTop_bell_ne (e : Fin (ds + N * df + N)) (he : (e : ℕ) < N) :
    bell (moeTopSpec ds df N kk h act hds)
      (1 * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * (e : ℕ)) ≠ 0 := by
  have hb := bell_router (moeTopSpec ds df N kk h act hds) rfl rfl (fun _ _ _ => rfl) rfl
    (by simp [moeTopSpec, moeMat, mgDI]) (by simp [moeTopSpec, moeMat, mgDO]; omega) (fun _ _ _ => rfl) rfl
    (by simp [moeTopSpec, moeMat, mgDI]; omega) e (by simp [moeTopSpec, moeMat, mgDO]; exact he)
  simp only [zero_add] at hb
  rw [hb]
  have : (0 : ℝ) < 1 / ((moeTopSpec ds df N kk h act hds).dI ((moeTopSpec ds df N kk h act hds).mat 1) : ℝ) := by
    simp [moeTopSpec, moeMat, mgDI]
    exact hds
  exact (Real.sqrt_pos.2 this).ne'

/-- **No ties between the limit logits of a block** (two experts e ≠ e' of the block). -/
theorem moeTop_noTie (e e' : Fin N) (hne : e' ≠ e) :
    stdPi (4 * ((ds + N * df + N) * (ds + N * df + N)))
      {ξ | lgLim ds df N (moeTopSpec ds df N kk h act hds) ξ e' + (-1) * lgLim ds df N (moeTopSpec ds df N kk h act hds) ξ e
        = 0} = 0 := by
  have hD : N ≤ ds + N * df + N := by omega
  refine diag_noTie _ 1 _ _ (fun h' => hne (Fin.ext (by simpa using congrArg Fin.val h'))) ?_
    (moeTop_bell_ne ds df N kk h act hds ⟨e', by omega⟩ e'.isLt)
  have := e'.isLt
  have h2 : (ds + N * df + N) * (e' : ℕ) < (ds + N * df + N) * (ds + N * df + N) :=
    Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
  nlinarith

variable {h act}

lemma lgB_blockPt (k : ℕ) (hk : 1 < k) (ξ : Fin (4 * ((ds + N * df + N) * (ds + N * df + N))) → ℝ) (e : Fin N) :
    lgB N (ds + N * df + N) k e (blockPt (moeTopSpec ds df N kk h act hds) 4 k ξ)
      = lgLim ds df N (moeTopSpec ds df N kk h act hds) ξ e := by
  unfold lgB rdc lgLim
  rw [dif_pos hk, dif_pos (by have := e.isLt; omega)]
  exact viewB_blockPt_singleUse (moeTop_singleUse ds df N kk hds) (moeTop_psi ds df N kk hds) ξ ⟨1, hk⟩ _

/-- **The block-level no-atom hypothesis of the top-k MoE layer holds** (from the no-tie theorem). -/
theorem moeTop_kinks (hh : ∀ A e, ∃ C, ∀ r r', |h A e r - h A e r'| ≤ C * ‖r - r'‖) (Ca : ℝ) (hCa : 0 ≤ Ca)
    (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) :
    BlockKinksOK (moeTopPW ds df N kk hds hh Ca hCa ha) 4 := by
  refine ⟨fun k hk b _ => ?_, fun k _ => noKink_zeroE _ _⟩
  show (moeTopE df N kk h act (ds + N * df + N) k b).NoKinkAtom _ _
  unfold moeTopE
  split_ifs with h0 h1 h2 h3 hb
  · exact noKink_fnE _ _ _
  · exact noKink_fnE _ _ _
  · exact noKink_fnE _ _ _
  · subst h3
    intro i
    fin_cases i
    · refine noKink_gateE _ _ kk h _ _ fun a e' hne => ?_
      simp only [lgB_blockPt ds df N kk hds 3 (by norm_num)]
      exact moeTop_noTie ds df N kk h act hds a e' hne
    · exact noKink_fnE _ _ _
  · exact noKink_zeroE _ _
  · exact noKink_zeroE _ _

/-! ### The limit theorem -/

/-- **Top-k MoE layer at init: the master theorem with every hypothesis discharged.** For every well-formed
    piecewise test statistic f of the block rows with no atoms at its kinks under the limit law,
    (1/m) Σ_j f(block j) → E f(blockZ) in probability (m groups of N experts, fixed sizes ds, df, N, k). -/
theorem moe_topk_limit (hh : ∀ A e, ∃ C, ∀ r r', |h A e r - h A e r'| ≤ C * ‖r - r'‖) (Ca : ℝ) (hCa : 0 ≤ Ca)
    (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) (f : PExpr (4 * (ds + N * df + N))) (hf : f.WF)
    (hfk : f.NoKinkAtom (stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))
      (fun ξ => flatB (blockZ (moeTopSpec ds df N kk h act hds) 4 ξ))) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw (moeTopSpec ds df N kk h act hds) m
        {Wd | ε ≤ |(∑ j, f.eval (flatB (bvars (moeTopSpec ds df N kk h act hds) m Wd 4 j))) / m
          - ∫ ξ, f.eval (flatB (blockZ (moeTopSpec ds df N kk h act hds) 4 ξ))
              ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))|}) atTop (𝓝 0) :=
  block_master_pw _ (moeTopPW ds df N kk hds hh Ca hCa ha) 4
    (singleUse_rankStable (moeTop_singleUse ds df N kk hds)) (moeTop_kinks ds df N kk hds hh Ca hCa ha) f hf hfk ε hε

lemma fnE_flatB {D K : ℕ} (g : (Fin K → Fin D → ℝ) → ℝ) (x : Fin K → Fin D → ℝ) :
    (fnE (blockFlat g)).eval (flatB x) = g x := by
  show blockFlat g (fun q => flatB x q) = g x
  simp only [blockFlat, flatB, Equiv.symm_apply_apply]

/-- The pseudo-Lipschitz case: the block average of every pseudo-Lipschitz statistic converges to `blockLimit`. -/
theorem moe_topk_limit_pl (hh : ∀ A e, ∃ C, ∀ r r', |h A e r - h A e r'| ≤ C * ‖r - r'‖) (Ca : ℝ) (hCa : 0 ≤ Ca)
    (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) (g : (Fin 4 → Fin (ds + N * df + N) → ℝ) → ℝ)
    (hg : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat g) L p) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw (moeTopSpec ds df N kk h act hds) m
        {Wd | ε ≤ |(∑ j, g (bvars (moeTopSpec ds df N kk h act hds) m Wd 4 j)) / m
          - blockLimit (moeTopSpec ds df N kk h act hds) 4 g|}) atTop (𝓝 0) := by
  have := moe_topk_limit ds df N kk hds hh Ca hCa ha (fnE (blockFlat g)) (wf_fnE hg) (noKink_fnE _ _ _) ε hε
  simp only [fnE_flatB] at this
  exact this

end TensorEngine.Blocks
