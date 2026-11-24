/- alpha = 1/2: the depth-sum hypothesis HDEPTH and the base point's forward orthogonality HORTH of
   `prenorm_adam_trained_alpha_half`, DERIVED from the sign symmetry of the blocks' second init matrices.

   Block l's propagated change (prop plus prop_grown) splits as db_l,P + db_l,PG = k_B W0_B,l dh_l + k_B G_B,l dh_l
   (`db_prop`): the init matrix's part (`dbW`) and the grown part's (`dbG`), dh_l the relu's propagated change (prop plus
   prop_grown). The sign symmetry of block l (`BSym`): a
   measure-preserving map tau_l of the draws that fixes the operator-norm event, the input, every layer's step and grown
   part and every init matrix except W0_B,l, which it negates. Under it the stream x_l, its change s_l and
   every earlier block are fixed (they read only the blocks before l, `BSymAt.state`), so dbW_l and b_l are ODD and all
   earlier dbW_j are EVEN: E[1_E <Sum_(j<l) dbW_j, dbW_l>] = 0 and E[1_E <x_l, b_l>] = 0 (`integral_ind_odd`). Hence
           E[1_E ms(Sum_(l<j) dbW_l)] = Sum_(l<j) E[1_E ms(dbW_l)]       (exact orthogonality, no kappa),
   and dbW_l is block l's prop change (`db_two`), so this is HDEPTH with kappa = 1 (`pnHalf_of_sym`).

   The symmetry holds for every history that is invariant under the sign flip of each block's last init matrix, in
   particular every history independent of the init matrices (deterministic, e.g. frozen-gradient Adam). It does NOT hold
   for the histories of real training (gradients depend on W_B,l through the backward pass); at jointly iid Gaussian
   init the pre-norm ReLU MLP has HDEPTH and HORTH without it (`hdepth_of_initHolder`, `horth_of_gauss`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.ThmHalf

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ}

/-! ### the init matrix's part and the grown part of the propagated change -/

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

/-- The part of block l's propagated change through the INIT matrix of its second layer. -/
noncomputable def dbW (N : ℝ) (ω : Ω N) (l : ℕ) : Fin (n N) → ℝ :=
  Ops.linear ((M.Wb l).kf N) ((M.Wb l).W0' N ω) (propSum (M.dh N ω l))

/-- The part of block l's propagated change through the grown part of its second layer. -/
noncomputable def dbG (N : ℝ) (ω : Ω N) (l : ℕ) : Fin (n N) → ℝ :=
  Ops.linear ((M.Wb l).kf N) ((M.Wb l).G N ω) (propSum (M.dh N ω l))

theorem db_prop (N : ℝ) (ω : Ω N) (l : ℕ) : propSum (M.db N ω l) = fun i => M.dbW N ω l i + M.dbG N ω l i := by
  funext i
  simp only [propSum, PNNet.db, PNNet.bdb, PNNet.chgAt, linChg, PNNet.dbW, PNNet.dbG, PNNet.dh, add_zero,
    Ops.linear_apply, mul_add, Finset.sum_add_distrib, add_mul]

/-- Block l's prop change (channel 2: through the init matrix of its second layer) is `dbW`. -/
theorem db_two (N : ℝ) (ω : Ω N) (l : ℕ) : M.db N ω l 2 = M.dbW N ω l := by
  funext i
  simp only [PNNet.db, PNNet.bdb, PNNet.chgAt, linChg, PNNet.dbW, PNNet.dh, propSum, add_zero, Ops.linear_apply,
    mul_add, Finset.sum_add_distrib, add_mul]

end PNNet

/-- The propagated (prop plus prop_grown) relu change of a block, as a function of its matrices, the stream and its
    change. -/
noncomputable def blkDhP {n m : ℕ} (kA eps : ℝ) (p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ)) : Fin m → ℝ :=
  propSum (reluChg (Ops.linear kA p.1.1.1 (Ops.rmsnorm eps p.2.1))
    (linChg kA p.1.1.1 p.1.1.2.1 p.1.1.2.2 (Ops.rmsnorm eps p.2.1) (normChg eps p.2.1 (inGrown p.2.2))))

noncomputable def blkPW {n m : ℕ} (kA kB eps : ℝ) (p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ)) : Fin n → ℝ :=
  Ops.linear kB p.1.2.1 (blkDhP kA eps p)

noncomputable def blkPG {n m : ℕ} (kA kB eps : ℝ) (p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ)) : Fin n → ℝ :=
  Ops.linear kB p.1.2.2.1 (blkDhP kA eps p)

theorem cont_blkDhP {n m : ℕ} (kA : ℝ) {eps : ℝ} (heps : 0 < eps) : Continuous (blkDhP (n := n) (m := m) kA eps) := by
  unfold blkDhP
  have hu : Continuous fun p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ) => Ops.rmsnorm eps p.2.1 :=
    (cont_rmsnorm heps).comp (continuous_fst.comp continuous_snd)
  have hA0 : Continuous fun p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ) => p.1.1.1 :=
    continuous_fst.comp (continuous_fst.comp continuous_fst)
  have ha := cont_linear kA hA0 hu
  exact cont_propSum.comp (cont_reluChg ha (cont_linChg kA hA0
    (continuous_fst.comp (continuous_snd.comp (continuous_fst.comp continuous_fst)))
    (continuous_snd.comp (continuous_snd.comp (continuous_fst.comp continuous_fst))) hu
    (cont_normChg heps (continuous_fst.comp continuous_snd) (cont_inGrown (continuous_snd.comp continuous_snd)))))

theorem cont_blkPW {n m : ℕ} (kA kB : ℝ) {eps : ℝ} (heps : 0 < eps) : Continuous (blkPW (n := n) (m := m) kA kB eps) := by
  unfold blkPW
  exact cont_linear kB (continuous_fst.comp (continuous_snd.comp continuous_fst)) (cont_blkDhP kA heps)

theorem cont_blkPG {n m : ℕ} (kA kB : ℝ) {eps : ℝ} (heps : 0 < eps) : Continuous (blkPG (n := n) (m := m) kA kB eps) := by
  unfold blkPG
  exact cont_linear kB (continuous_fst.comp (continuous_snd.comp (continuous_snd.comp continuous_fst)))
    (cont_blkDhP kA heps)

/-! ### measurability of the two parts -/

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

theorem dbW_eq (N : ℝ) (ω : Ω N) (l : ℕ) :
    M.dbW N ω l = blkPW ((M.Wa l).kf N) ((M.Wb l).kf N) M.eps (M.mats l N ω, M.xs N ω l, M.ss N ω l) := rfl

theorem dbG_eq (N : ℝ) (ω : Ω N) (l : ℕ) :
    M.dbG N ω l = blkPG ((M.Wa l).kf N) ((M.Wb l).kf N) M.eps (M.mats l N ω, M.xs N ω l, M.ss N ω l) := rfl

theorem aesm_dbW (H : PNMeas M) (heps : 0 < M.eps) (N : ℝ) (l : ℕ) :
    AEStronglyMeasurable (fun ω => M.dbW N ω l) volume :=
  ((cont_blkPW ((M.Wa l).kf N) ((M.Wb l).kf N) heps).comp_aestronglyMeasurable (M.aesm_blk H heps N l)).congr
    (ae_of_all _ fun ω => (M.dbW_eq N ω l).symm)

end PNNet

/-! ### generic facts -/

theorem linear_neg_mat_gen {m' nn : ℕ} (k : ℝ) (W : Fin m' → Fin nn → ℝ) (v : Fin nn → ℝ) :
    Ops.linear k (fun i j => -W i j) v = fun i => -Ops.linear k W v i := by
  funext i
  simp [Ops.linear_apply, Finset.sum_neg_distrib, neg_mul]

theorem crossN_neg_gen {n' : ℕ} (u w : Fin n' → ℝ) : crossN u (fun i => -w i) = -crossN u w := by
  simp [crossN, Finset.sum_neg_distrib, neg_div]

/-- **An odd function integrates to zero over a symmetric event**: tau a measure-preserving equivalence fixing the event
    E, F(tau w) = -F(w) on E: the integral of the indicator of E times F is 0. -/
theorem integral_ind_odd {α : Type*} [MeasurableSpace α] {ν : Measure α} (E : Set α) (τ : α ≃ᵐ α)
    (hτ : MeasurePreserving τ ν ν) (hE : ∀ ω, τ ω ∈ E ↔ ω ∈ E) (F : α → ℝ)
    (hF : ∀ ω ∈ E, F (τ ω) = -F ω) : ∫ ω, E.indicator F ω ∂ν = 0 := by
  have hG : ∀ ω, E.indicator F (τ ω) = -E.indicator F ω := fun ω => by
    by_cases hω : ω ∈ E
    · rw [Set.indicator_of_mem hω, Set.indicator_of_mem ((hE ω).2 hω), hF ω hω]
    · have : τ ω ∉ E := fun h => hω ((hE ω).1 h)
      rw [Set.indicator_of_notMem hω, Set.indicator_of_notMem this, neg_zero]
  have h := hτ.integral_comp' (E.indicator F)
  have h2 : ∫ ω, E.indicator F (τ ω) ∂ν = -∫ ω, E.indicator F ω ∂ν := by
    rw [← integral_neg]
    exact integral_congr_ae (Filter.Eventually.of_forall hG)
  have h3 : ∫ ω, E.indicator F ω ∂ν = -∫ ω, E.indicator F ω ∂ν := h.symm.trans h2
  linarith

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

/-- The stream depends on the draw only through the layers it reads. -/
theorem state_congr_gen (N : ℝ) (a a' : Ω N) (L : ℕ)
    (h0 : M.emb N a = M.emb N a' ∧ M.demb N a = M.demb N a') (hm : ∀ l < L, M.mats l N a = M.mats l N a') :
    ∀ l ≤ L, M.state N a l = M.state N a' l := by
  intro l
  induction l with
  | zero =>
    intro _
    rw [M.state_zero N a, M.state_zero N a', h0.1, h0.2]
  | succ l ih =>
    intro hl
    rw [M.state_succ N a l, M.state_succ N a' l, hm l (by omega), ih (by omega)]

end PNNet

/-! ### the sign symmetry of a block's second init matrix -/

/-- tau leaves the layer's init matrix, grown part and step unchanged. -/
def LayFix {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (N : ℝ) (τ : Ω N → Ω N) : Prop :=
  ∀ ω, L.W0' N (τ ω) = L.W0' N ω ∧ L.G N (τ ω) = L.G N ω ∧ L.ΔW N (τ ω) = L.ΔW N ω

/-- tau negates the layer's init matrix and leaves its grown part and step unchanged. -/
def LayFlip {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (N : ℝ) (τ : Ω N → Ω N) : Prop :=
  ∀ ω, L.W0' N (τ ω) = (fun i j => -L.W0' N ω i j) ∧ L.G N (τ ω) = L.G N ω ∧ L.ΔW N (τ ω) = L.ΔW N ω

/-- tau is the sign symmetry of block l's second init matrix at width N: a measure-preserving equivalence of the draws
    fixing the event, the input, every layer's grown part and step, and every init matrix but W0_B,l, which it negates. -/
structure BSymAt (M : PNNet Ω d0 n m d3) (E : ∀ N, Set (Ω N)) (N : ℝ) (l : ℕ) (τ : Ω N ≃ᵐ Ω N) : Prop where
  mp : MeasurePreserving τ volume volume
  ev : ∀ ω, τ ω ∈ E N ↔ ω ∈ E N
  x0 : ∀ ω, M.X0 N (τ ω) = M.X0 N ω
  fe : LayFix M.We N τ
  fa : ∀ j, LayFix (M.Wa j) N τ
  fb : ∀ j, j ≠ l → LayFix (M.Wb j) N τ
  flip : LayFlip (M.Wb l) N τ

/-- Block l has the sign symmetry at width N. -/
def BSym (M : PNNet Ω d0 n m d3) (E : ∀ N, Set (Ω N)) (N : ℝ) (l : ℕ) : Prop :=
  ∃ τ : Ω N ≃ᵐ Ω N, BSymAt M E N l τ

section Consequences

variable {M : PNNet Ω d0 n m d3} {E : ∀ N, Set (Ω N)} {N : ℝ} {l : ℕ} {τ : Ω N ≃ᵐ Ω N}

/-- The stream before block l is fixed. -/
theorem BSymAt.state (hs : BSymAt M E N l τ) (ω : Ω N) : ∀ k ≤ l, M.state N (τ ω) k = M.state N ω k := by
  refine M.state_congr_gen N (τ ω) ω l ⟨?_, ?_⟩ (fun l' hl' => ?_)
  · simp only [PNNet.emb, PNNet.linAt, (hs.fe ω).1, hs.x0 ω]
  · simp only [PNNet.demb, PNNet.chgAt, (hs.fe ω).1, (hs.fe ω).2.1, (hs.fe ω).2.2, hs.x0 ω]
  · simp only [PNNet.mats, (hs.fa l' ω).1, (hs.fa l' ω).2.1, (hs.fa l' ω).2.2,
      (hs.fb l' (Nat.ne_of_lt hl') ω).1, (hs.fb l' (Nat.ne_of_lt hl') ω).2.1, (hs.fb l' (Nat.ne_of_lt hl') ω).2.2]

theorem BSymAt.xs (hs : BSymAt M E N l τ) (ω : Ω N) {k : ℕ} (hk : k ≤ l) : M.xs N (τ ω) k = M.xs N ω k :=
  congrArg Prod.fst (hs.state ω k hk)

theorem BSymAt.ss (hs : BSymAt M E N l τ) (ω : Ω N) {k : ℕ} (hk : k ≤ l) : M.ss N (τ ω) k = M.ss N ω k :=
  congrArg Prod.snd (hs.state ω k hk)

/-- The relu's propagated change of block j <= l is fixed (it does not read W_B,l). -/
theorem BSymAt.dh (hs : BSymAt M E N l τ) (ω : Ω N) {j : ℕ} (hj : j ≤ l) : M.dh N (τ ω) j = M.dh N ω j := by
  simp only [PNNet.dh, PNNet.bdh, PNNet.ba, PNNet.bda, PNNet.linAt, PNNet.chgAt, hs.xs ω hj, hs.ss ω hj,
    (hs.fa j ω).1, (hs.fa j ω).2.1, (hs.fa j ω).2.2]

theorem BSymAt.dbW_fix (hs : BSymAt M E N l τ) (ω : Ω N) {j : ℕ} (hj : j < l) :
    M.dbW N (τ ω) j = M.dbW N ω j := by
  simp only [PNNet.dbW, hs.dh ω hj.le, (hs.fb j (Nat.ne_of_lt hj) ω).1]

theorem BSymAt.dbG_fix (hs : BSymAt M E N l τ) (ω : Ω N) {j : ℕ} (hj : j ≤ l) :
    M.dbG N (τ ω) j = M.dbG N ω j := by
  rcases Nat.lt_or_ge j l with h | h
  · simp only [PNNet.dbG, hs.dh ω hj, (hs.fb j (Nat.ne_of_lt h) ω).2.1]
  · have : j = l := le_antisymm hj h
    subst this
    simp only [PNNet.dbG, hs.dh ω hj, (hs.flip ω).2.1]

theorem BSymAt.dbW_flip (hs : BSymAt M E N l τ) (ω : Ω N) :
    M.dbW N (τ ω) l = fun i => -M.dbW N ω l i := by
  simp only [PNNet.dbW, hs.dh ω le_rfl, (hs.flip ω).1]
  exact linear_neg_mat_gen _ _ _

theorem BSymAt.b_flip (hs : BSymAt M E N l τ) (ω : Ω N) : M.b N (τ ω) l = fun i => -M.b N ω l i := by
  simp only [PNNet.b, PNNet.bb, PNNet.bh, PNNet.ba, PNNet.linAt, hs.xs ω le_rfl, (hs.fa l ω).1, (hs.flip ω).1]
  exact linear_neg_mat_gen _ _ _

/-- **HORTH derived**: each block's branch is orthogonal on E to the stream it is added to. -/
theorem horth_of_sym (hs : BSymAt M E N l τ) :
    ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0 := by
  refine integral_ind_odd (E N) τ hs.mp hs.ev _ fun ω _ => ?_
  rw [hs.xs ω le_rfl, hs.b_flip ω, crossN_neg_gen]

end Consequences

/-! ### the depth sum of the propagated changes -/

section Agg

variable {M : PNNet Ω d0 n m d3} {E : ∀ N, Set (Ω N)}

/-- **Exact orthogonality of the init matrices' parts**: E[1_E ms(Sum_(l<j) dbW_l)] = Sum_(l<j) E[1_E ms(dbW_l)]. -/
theorem E_ms_Sw (H : PNMeas M) (hEm : ∀ N, MeasurableSet (E N)) (heps : 0 < M.eps) (N : ℝ) {L : ℕ}
    (hsym : ∀ l < L, BSym M E N l) {Bw : ℝ} (hBw : 0 ≤ Bw)
    (hbw : ∀ ω ∈ E N, ∀ l < L, ms (n N) (M.dbW N ω l) ≤ Bw) :
    ∀ j ≤ L, Integrable ((E N).indicator fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i)) ∧
      ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i)) ω
        = ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.dbW N ω l)) ω := by
  intro j
  induction j with
  | zero =>
    intro _
    have e : (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range 0, M.dbW N ω l i)) = fun _ => 0 := by
      funext ω
      simp [ms_zero']
    rw [e]
    simp
  | succ j ih =>
    intro hj
    obtain ⟨iS, hSeq⟩ := ih (by omega)
    obtain ⟨τ, hτ⟩ := hsym j (by omega)
    have hw_meas := fun l => M.aesm_dbW H heps N l
    have hSm : AEStronglyMeasurable (fun ω => fun i => ∑ l ∈ range j, M.dbW N ω l i) volume := by
      have := Finset.aestronglyMeasurable_sum (range j) (f := fun l ω => M.dbW N ω l) (fun l _ => hw_meas l)
      refine this.congr (ae_of_all _ fun ω => ?_)
      funext i
      simp [Finset.sum_apply]
    have iw : Integrable ((E N).indicator fun ω => ms (n N) (M.dbW N ω j)) :=
      integrable_ind (hEm N) (aesm_ms (hw_meas j)) Bw hBw fun ω hω => by
        rw [abs_of_nonneg (ms_nonneg _ _)]
        exact hbw ω hω j (by omega)
    have hjL : (j : ℝ) ≤ L := by exact_mod_cast (show j ≤ L by omega)
    have hSb : ∀ ω ∈ E N, ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i) ≤ L * (L * Bw) := fun ω hω => by
      have h1 := ms_sum_range_le (n N) j (fun l => M.dbW N ω l)
      have h2 : ∑ l ∈ range j, ms (n N) (M.dbW N ω l) ≤ j * Bw := by
        calc _ ≤ ∑ _l ∈ range j, Bw := Finset.sum_le_sum fun l hl =>
              hbw ω hω l (by have := Finset.mem_range.1 hl; omega)
          _ = j * Bw := by simp
      have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
      calc _ ≤ (j : ℝ) * (j * Bw) := h1.trans (mul_le_mul_of_nonneg_left h2 hj0)
        _ ≤ L * (L * Bw) := by
            have : (j : ℝ) * j ≤ L * L := by nlinarith
            nlinarith
    have ic : Integrable ((E N).indicator fun ω =>
        crossN (fun i => ∑ l ∈ range j, M.dbW N ω l i) (M.dbW N ω j)) := by
      have hcont : Continuous fun p : (Fin (n N) → ℝ) × (Fin (n N) → ℝ) => crossN p.1 p.2 := by
        unfold crossN; fun_prop
      refine integrable_ind (hEm N) (hcont.comp_aestronglyMeasurable (hSm.prodMk (hw_meas j)))
        (L * (L * Bw) + Bw) (by positivity) fun ω hω => ?_
      exact (abs_crossN_le _ _).trans (add_le_add (hSb ω hω) (hbw ω hω j (by omega)))
    have e : (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range (j + 1), M.dbW N ω l i)) = fun ω =>
        (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i)) ω
        + (E N).indicator (fun ω => ms (n N) (M.dbW N ω j)) ω
        + 2 * (E N).indicator (fun ω => crossN (fun i => ∑ l ∈ range j, M.dbW N ω l i) (M.dbW N ω j)) ω := by
      funext ω
      by_cases hω : ω ∈ E N
      · simp only [Set.indicator_of_mem hω]
        have h := ms_add_smul (n N) 1 (fun i => ∑ l ∈ range j, M.dbW N ω l i) (M.dbW N ω j)
        simp only [one_mul, one_pow, mul_one] at h
        simp only [Finset.sum_range_succ]
        exact h
      · simp [Set.indicator_of_notMem hω]
    have hint : ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range (j + 1), M.dbW N ω l i)) ω
        = (∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i)) ω)
          + (∫ ω, (E N).indicator (fun ω => ms (n N) (M.dbW N ω j)) ω)
          + 2 * (∫ ω, (E N).indicator (fun ω => crossN (fun i => ∑ l ∈ range j, M.dbW N ω l i)
              (M.dbW N ω j)) ω) := by
      have i12 : Integrable (fun ω => (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i)) ω
          + (E N).indicator (fun ω => ms (n N) (M.dbW N ω j)) ω) := iS.add iw
      have i3 : Integrable (fun ω => 2 * (E N).indicator (fun ω => crossN (fun i => ∑ l ∈ range j, M.dbW N ω l i)
          (M.dbW N ω j)) ω) := ic.const_mul 2
      rw [e]
      beta_reduce
      rw [integral_add i12 i3, integral_add iS iw, integral_const_mul]
    have hcross : ∫ ω, (E N).indicator (fun ω => crossN (fun i => ∑ l ∈ range j, M.dbW N ω l i)
        (M.dbW N ω j)) ω = 0 := by
      refine integral_ind_odd (E N) τ hτ.mp hτ.ev _ fun ω _ => ?_
      have hS : (fun i => ∑ l ∈ range j, M.dbW N (τ ω) l i) = fun i => ∑ l ∈ range j, M.dbW N ω l i := by
        funext i
        refine Finset.sum_congr rfl fun l hl => ?_
        rw [hτ.dbW_fix ω (Finset.mem_range.1 hl)]
      rw [hS, hτ.dbW_flip ω, crossN_neg_gen]
    refine ⟨?_, ?_⟩
    · rw [e]
      exact (iS.add iw).add (ic.const_mul 2)
    · rw [hint, hcross, hSeq, Finset.sum_range_succ]
      ring

end Agg

end TensorEngine.Rules.TrainedDeep
