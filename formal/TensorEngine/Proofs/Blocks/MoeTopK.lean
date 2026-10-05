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
import TensorEngine.Proofs.Blocks.AttnWitness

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

/-- **Stream readouts of an embedding program are nondegenerate in the limit**: if instruction 0 applies a (dO × 1)
    matrix to the constant 1 and instruction t ≥ 1 a (dO' × dI') matrix to the stream (forward, σ = 1; a router or an
    up projection), the limit G-var of block t (output channel e, input channel 0) has standard deviation √(1/dI'). -/
lemma bell_router {D : ℕ} (S : Spec D) {t : ℕ} (ht : 0 < t) (htr0 : S.tr 0 = false) (htr1 : S.tr t = false)
    (h0 : ∀ m u b, S.Φ 0 m u b = 1) (hσ0 : S.σ 0 = 1) (hdI0 : S.dI (S.mat 0) = 1) (hdO0 : 0 < S.dO (S.mat 0))
    (h1 : ∀ m u b, S.Φ t m u b = rdc u 0 b) (hσ1 : S.σ t = 1) (hdI1 : 0 < S.dI (S.mat t))
    (e : Fin D) (he : (e : ℕ) < S.dO (S.mat t)) :
    bell S (t * (D * D) + (((⟨0, S.hD⟩ : Fin D) : ℕ) + D * (e : ℕ))) = Real.sqrt (1 / S.dI (S.mat t)) := by
  have hD0 := S.hD
  have hc := eφ_block S t e ⟨0, hD0⟩
  rw [bell_eq]
  have hσ : eσ S (t * (D * D) + (((⟨0, hD0⟩ : Fin D) : ℕ) + D * (e : ℕ))) = 1 / Real.sqrt (S.dI (S.mat t)) := by
    unfold eσ
    rw [block_div S.hD t e ⟨0, hD0⟩, hσ1]
  have hval : (e : ℕ) < S.outD t ∧ ((⟨0, hD0⟩ : Fin D) : ℕ) < S.inD t := by
    simp only [Spec.outD, Spec.inD, htr1, Bool.false_eq_true, if_false]
    exact ⟨he, hdI1⟩
  have hDD := Nat.mul_pos hD0 hD0
  have hidx : 0 < t * (D * D) + (((⟨0, hD0⟩ : Fin D) : ℕ) + D * (e : ℕ)) := by
    have : D * D ≤ t * (D * D) := Nat.le_mul_of_pos_left _ ht
    omega
  -- the input of block t is the stream's channel 0, whose limit is ξ_0
  have hin : ∀ ξ : Fin (t * (D * D) + (((⟨0, hD0⟩ : Fin D) : ℕ) + D * (e : ℕ))) → ℝ,
      eφ S (t * (D * D) + (((⟨0, hD0⟩ : Fin D) : ℕ) + D * (e : ℕ))) 0 (diagRow (bell S) ξ) = ξ ⟨0, hidx⟩ := by
    intro ξ
    rw [hc, if_pos hval, h1]
    simp only [rdc, dif_pos ht, dif_pos hD0]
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
      have hlt : 0 * (D * D) + ((b : ℕ) + D * (0 : ℕ)) < t * (D * D) + (((⟨0, hD0⟩ : Fin D) : ℕ) + D * (e : ℕ)) := by
        have := b.isLt
        have : D * D ≤ t * (D * D) := Nat.le_mul_of_pos_left _ ht
        simp only [zero_mul, mul_zero, add_zero, zero_add]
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
  have h2 := integral_stdPi_coord (k := t * (D * D) + (((⟨0, hD0⟩ : Fin D) : ℕ) + D * (e : ℕ))) ⟨0, hidx⟩
    (f := fun x => (1 / Real.sqrt (S.dI (S.mat t)) * x) ^ 2) (by fun_prop)
  rw [h2]
  have h3 : ∀ x : ℝ, (1 / Real.sqrt (S.dI (S.mat t)) * x) ^ 2 = (1 / S.dI (S.mat t)) * x ^ 2 := fun x => by
    rw [mul_pow, div_pow, one_pow, Real.sq_sqrt (by positivity)]
  simp_rw [h3]
  rw [integral_const_mul, gauss_sq, mul_one]

/-! ### The no-atom hypothesis, discharged -/

variable (h act)

lemma moeTop_bell_ne (e : Fin (ds + N * df + N)) (he : (e : ℕ) < N) :
    bell (moeTopSpec ds df N kk h act hds)
      (1 * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * (e : ℕ)) ≠ 0 := by
  have hb := bell_router (moeTopSpec ds df N kk h act hds) Nat.one_pos rfl rfl (fun _ _ _ => rfl) rfl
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

/-! ### Witness: the selection frequency of an expert has a limit strictly between 0 and 1 -/

/-- A [0, 1]-valued measurable function equal to 1 on a nonempty open set and to 0 on another has Gaussian mean in
    (0, 1). -/
lemma integral_strict_unit {n : ℕ} {g : (Fin n → ℝ) → ℝ} (hg : Measurable g) (h0 : ∀ ξ, 0 ≤ g ξ)
    (h1 : ∀ ξ, g ξ ≤ 1) {U V : Set (Fin n → ℝ)} (hU : IsOpen U) (hV : IsOpen V) (hUne : U.Nonempty)
    (hVne : V.Nonempty) (hgU : ∀ ξ ∈ U, g ξ = 1) (hgV : ∀ ξ ∈ V, g ξ = 0) :
    0 < ∫ ξ, g ξ ∂(stdPi n) ∧ ∫ ξ, g ξ ∂(stdPi n) < 1 := by
  have := openPos_stdPi n
  have hint : Integrable g (stdPi n) :=
    (integrable_const (1 : ℝ)).mono' hg.aestronglyMeasurable (Eventually.of_forall fun ξ => by
      rw [Real.norm_eq_abs, abs_of_nonneg (h0 ξ)]; exact h1 ξ)
  have hUpos : 0 < (stdPi n).real U :=
    ENNReal.toReal_pos (hU.measure_ne_zero _ hUne) (measure_ne_top _ _)
  have hVpos : 0 < (stdPi n).real V :=
    ENNReal.toReal_pos (hV.measure_ne_zero _ hVne) (measure_ne_top _ _)
  have hIU : Integrable (U.indicator 1) (stdPi n) := (integrable_const (1 : ℝ)).indicator hU.measurableSet
  have hIV : Integrable (V.indicator 1) (stdPi n) := (integrable_const (1 : ℝ)).indicator hV.measurableSet
  constructor
  · have hle : ∫ ξ, U.indicator 1 ξ ∂(stdPi n) ≤ ∫ ξ, g ξ ∂(stdPi n) := by
      refine integral_mono hIU hint fun ξ => ?_
      by_cases hξ : ξ ∈ U
      · rw [Set.indicator_of_mem hξ, hgU ξ hξ]
        rfl
      · rw [Set.indicator_of_notMem hξ]
        exact h0 ξ
    rw [integral_indicator_one hU.measurableSet] at hle
    linarith
  · have hle : ∫ ξ, g ξ ∂(stdPi n) ≤ ∫ ξ, (1 - V.indicator 1 ξ) ∂(stdPi n) := by
      refine integral_mono hint ((integrable_const 1).sub hIV) fun ξ => ?_
      by_cases hξ : ξ ∈ V
      · rw [Set.indicator_of_mem hξ, hgV ξ hξ]
        simp
      · rw [Set.indicator_of_notMem hξ]
        simpa using h1 ξ
    rw [integral_sub (integrable_const 1) hIV, integral_indicator_one hV.measurableSet] at hle
    have hu : ∫ (_ : Fin n → ℝ), (1 : ℝ) ∂(stdPi n) = 1 := by simp
    linarith

/-- The router logits read from the flat block rows (row 1). -/
def lgT (D : ℕ) (e : Fin N) (x : Fin (4 * D) → ℝ) : ℝ :=
  rdc (fun (t : Fin 4) (c : Fin D) => x (finProdFinEquiv (t, c))) 1 e

lemma lgT_flatB {D : ℕ} (x : Fin 4 → Fin D → ℝ) (e : Fin N) : lgT N D e (flatB x) = rdc x 1 e := by
  simp only [lgT, flatB, Equiv.symm_apply_apply]

lemma lgT_blockZ (ξ : Fin (4 * ((ds + N * df + N) * (ds + N * df + N))) → ℝ) (e : Fin N) :
    lgT N (ds + N * df + N) e (flatB (blockZ (moeTopSpec ds df N kk h act hds) 4 ξ))
      = lgLim ds df N (moeTopSpec ds df N kk h act hds) ξ e := by
  rw [lgT_flatB]
  unfold rdc lgLim
  rw [dif_pos (by norm_num), dif_pos (by have := e.isLt; omega),
    blockZ_singleUse (moeTop_singleUse ds df N kk hds) (moeTop_psi ds df N kk hds)]

/-- The limit logits at a point with a single nonzero coordinate j0 = D² + D e0 (the router block of expert e0). -/
lemma lgLim_single (S : Spec (ds + N * df + N)) (e0 e : Fin N) (x : ℝ)
    (hj : 1 * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * (e0 : ℕ)
      < 4 * ((ds + N * df + N) * (ds + N * df + N))) :
    lgLim ds df N S (Function.update 0 ⟨_, hj⟩ x) e
      = if e = e0 then bell S (1 * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * (e0 : ℕ)) * x
        else 0 := by
  unfold lgLim asmRow
  simp_rw [rd_diag_update]
  have hD : 0 < ds + N * df + N := by have := e0.isLt; omega
  by_cases he : e = e0
  · subst he
    rw [if_pos rfl, Finset.sum_eq_single ⟨0, hD⟩]
    · rw [if_pos (by simp)]
    · intro b _ hb
      have hbv : (b : ℕ) ≠ 0 := fun h' => hb (Fin.ext h')
      rw [if_neg (by omega)]
      unfold rd diagRow
      split_ifs <;> simp
    · intro h'
      exact absurd (Finset.mem_univ _) h'
  · rw [if_neg he]
    refine Finset.sum_eq_zero fun b _ => ?_
    rw [if_neg]
    · unfold rd diagRow
      split_ifs <;> simp
    · intro hc
      have hb := b.isLt
      have hc' : (b : ℕ) + (ds + N * df + N) * (e : ℕ) = (ds + N * df + N) * (e0 : ℕ) := by omega
      rcases lt_or_gt_of_ne (fun h' => he (Fin.ext h')) with hlt | hlt
      · have : (ds + N * df + N) * ((e : ℕ) + 1) ≤ (ds + N * df + N) * (e0 : ℕ) := Nat.mul_le_mul_left _ hlt
        nlinarith
      · have : (ds + N * df + N) * ((e0 : ℕ) + 1) ≤ (ds + N * df + N) * (e : ℕ) := Nat.mul_le_mul_left _ hlt
        nlinarith

lemma continuous_lgLim (S : Spec (ds + N * df + N)) (e : Fin N) : Continuous fun ξ => lgLim ds df N S ξ e := by
  unfold lgLim asmRow
  refine continuous_finset_sum _ fun b _ => ?_
  unfold rd
  split_ifs
  · exact continuous_const.mul (continuous_apply _)
  · exact continuous_const

/-- **The limit selection frequency of an expert is strictly between 0 and 1** (1 ≤ k < N): with positive
    probability the expert's limit logit is the strict maximum of its block (selected), and with positive probability
    the strict minimum (not selected, since N - 1 ≥ k experts beat it). The dense mixture (every expert active) has
    frequency 1. -/
theorem moeTop_sel_strict (hk1 : 1 ≤ kk) (hkN : kk < N) (e0 : Fin N) :
    0 < ∫ ξ, selInd kk (lgLim ds df N (moeTopSpec ds df N kk h act hds) ξ) e0
        ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N)))) ∧
      ∫ ξ, selInd kk (lgLim ds df N (moeTopSpec ds df N kk h act hds) ξ) e0
        ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N)))) < 1 := by
  have hj0 : 1 * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * (e0 : ℕ)
      < 4 * ((ds + N * df + N) * (ds + N * df + N)) := by
    have := e0.isLt
    have h2 : (ds + N * df + N) * (e0 : ℕ) < (ds + N * df + N) * (ds + N * df + N) :=
      Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
    nlinarith
  set S := moeTopSpec ds df N kk h act hds with hS
  set n := 4 * ((ds + N * df + N) * (ds + N * df + N))
  set ℓ0 := bell S (1 * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * (e0 : ℕ)) with hℓ0
  have hℓpos : 0 < ℓ0 := by
    have h1 : 0 ≤ ℓ0 := by rw [hℓ0, bell_eq]; exact Real.sqrt_nonneg _
    exact lt_of_le_of_ne h1 (moeTop_bell_ne ds df N kk h act hds ⟨e0, by omega⟩ e0.isLt).symm
  -- measurability: the selection is the evaluation of a well-formed expression at the (continuous) logits
  have hmeas : Measurable fun ξ => selInd kk (lgLim ds df N S ξ) e0 := by
    have hE := PExpr.measurable_eval (selE kk (fun e (r : Fin N → ℝ) => r e) e0)
      (wf_selE kk (fun e => PLx.coord e) e0)
    have hc : Measurable fun ξ => fun e => lgLim ds df N S ξ e :=
      measurable_pi_iff.2 fun e => (continuous_lgLim ds df N S e).measurable
    have e : (fun ξ => selInd kk (lgLim ds df N S ξ) e0)
        = (selE kk (fun e (r : Fin N → ℝ) => r e) e0).eval ∘ fun ξ e => lgLim ds df N S ξ e := by
      funext ξ
      simp only [Function.comp, eval_selE]
    rw [e]
    exact hE.comp hc
  set U : Set (Fin n → ℝ) := ⋂ e ∈ (Finset.univ.erase e0), {ξ | lgLim ds df N S ξ e < lgLim ds df N S ξ e0}
  set V : Set (Fin n → ℝ) := ⋂ e ∈ (Finset.univ.erase e0), {ξ | lgLim ds df N S ξ e0 < lgLim ds df N S ξ e}
  have hUo : IsOpen U := isOpen_biInter_finset fun e _ =>
    isOpen_lt (continuous_lgLim ds df N S e) (continuous_lgLim ds df N S e0)
  have hVo : IsOpen V := isOpen_biInter_finset fun e _ =>
    isOpen_lt (continuous_lgLim ds df N S e0) (continuous_lgLim ds df N S e)
  refine integral_strict_unit hmeas (fun ξ => by unfold selInd; split_ifs <;> norm_num)
    (fun ξ => by unfold selInd; split_ifs <;> norm_num) hUo hVo ⟨Function.update 0 ⟨_, hj0⟩ 1, ?_⟩
    ⟨Function.update 0 ⟨_, hj0⟩ (-1), ?_⟩ (fun ξ hξ => ?_) (fun ξ hξ => ?_)
  · simp only [U, Set.mem_iInter]
    intro e he
    rw [Set.mem_setOf_eq, lgLim_single _ _ _ _ _ _ _ hj0, lgLim_single _ _ _ _ _ _ _ hj0, if_neg (Finset.ne_of_mem_erase he), if_pos rfl]
    linarith
  · simp only [V, Set.mem_iInter]
    intro e he
    rw [Set.mem_setOf_eq, lgLim_single _ _ _ _ _ _ _ hj0, lgLim_single _ _ _ _ _ _ _ hj0, if_neg (Finset.ne_of_mem_erase he), if_pos rfl]
    linarith
  · simp only [U, Set.mem_iInter] at hξ
    have hc : topCnt (lgLim ds df N S ξ) e0 = 0 := by
      unfold topCnt
      rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
      intro e _ hlt
      by_cases he : e = e0
      · subst he
        exact lt_irrefl _ hlt
      · exact lt_asymm hlt (hξ e (Finset.mem_erase.2 ⟨he, Finset.mem_univ _⟩))
    simp [selInd, topSet, hc]
    omega
  · simp only [V, Set.mem_iInter] at hξ
    have hc : topCnt (lgLim ds df N S ξ) e0 = N - 1 := by
      unfold topCnt
      have : (Finset.univ.filter fun e' => lgLim ds df N S ξ e0 < lgLim ds df N S ξ e') = Finset.univ.erase e0 := by
        ext e
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_erase, and_true]
        constructor
        · intro hlt he
          subst he
          exact lt_irrefl _ hlt
        · intro he
          exact hξ e (Finset.mem_erase.2 ⟨he, Finset.mem_univ _⟩)
      rw [this, Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin]
    simp [selInd, topSet, hc]
    omega

/-- **Top-k MoE witness.** The fraction of blocks (groups of N experts) in which expert e0 is selected converges in
    probability to the Gaussian probability that its limit logit is among the top k of its block, and for 1 ≤ k < N
    this limit is strictly between 0 and 1 (the dense mixture has 1): the top-k routing is visible in the limit. -/
theorem moe_topk_witness (hh : ∀ A e, ∃ C, ∀ r r', |h A e r - h A e r'| ≤ C * ‖r - r'‖) (Ca : ℝ) (hCa : 0 ≤ Ca)
    (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) (hk1 : 1 ≤ kk) (hkN : kk < N) (e0 : Fin N) :
    (∀ ε > 0, Tendsto (fun m => denseLaw (moeTopSpec ds df N kk h act hds) m
        {Wd | ε ≤ |(∑ j, selInd kk (fun e => rdc (bvars (moeTopSpec ds df N kk h act hds) m Wd 4 j) 1 e) e0) / m
          - ∫ ξ, selInd kk (lgLim ds df N (moeTopSpec ds df N kk h act hds) ξ) e0
              ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))|}) atTop (𝓝 0)) ∧
    0 < ∫ ξ, selInd kk (lgLim ds df N (moeTopSpec ds df N kk h act hds) ξ) e0
        ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N)))) ∧
    ∫ ξ, selInd kk (lgLim ds df N (moeTopSpec ds df N kk h act hds) ξ) e0
        ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N)))) < 1 := by
  refine ⟨fun ε hε => ?_, moeTop_sel_strict ds df N kk hds hk1 hkN e0⟩
  have hf : (selE kk (lgT N (ds + N * df + N)) e0).WF := wf_selE kk (fun e => plx_rdcFlat 4 (ds + N * df + N) 1 e) e0
  have hfk : (selE kk (lgT N (ds + N * df + N)) e0).NoKinkAtom (stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))
      (fun ξ => flatB (blockZ (moeTopSpec ds df N kk h act hds) 4 ξ)) := by
    refine noKink_selE _ _ kk _ e0 fun e' hne => ?_
    simp only [lgT_blockZ]
    exact moeTop_noTie ds df N kk h act hds e0 e' hne
  have e1 : ∀ X : Fin 4 → Fin (ds + N * df + N) → ℝ, (selE kk (lgT N (ds + N * df + N)) e0).eval (flatB X)
      = selInd kk (fun e => rdc X 1 e) e0 := fun X => by
    rw [eval_selE]
    simp only [lgT_flatB]
  have e2 : ∀ ξ (e : Fin N), rdc (blockZ (moeTopSpec ds df N kk h act hds) 4 ξ) 1 e
      = lgLim ds df N (moeTopSpec ds df N kk h act hds) ξ e := fun ξ e => by
    rw [← lgT_flatB, lgT_blockZ]
  have := moe_topk_limit ds df N kk hds hh Ca hCa ha (selE kk (lgT N (ds + N * df + N)) e0) hf hfk ε hε
  simp only [e1, e2] at this
  exact this

end TensorEngine.Blocks
