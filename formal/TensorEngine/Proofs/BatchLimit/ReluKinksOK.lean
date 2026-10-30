/- **No atom at the kinks of the relu batch program** (`KinksOK`) for B ≥ 1 batch inputs (dependent inputs allowed
   wherever freshness holds; T ≥ 2 histories in which a step cancels fail it): under nonzero inputs and the freshness conditions of `ReluFresh.lean`. The atoms of h1 and h2 are
   `ReluNull.lean`; here they are assembled into the instructions' expressions by their layout. -/
import TensorEngine.Proofs.BatchLimit.ReluKinks
import TensorEngine.Proofs.BatchLimit.ReluNull

open MeasureTheory

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX
open TensorEngine.Programs.GenX.NonSmooth

namespace Cfg

variable {c : Cfg}

/-! ### Block arithmetic -/

lemma bS_stepOf_le {k : ℕ} (hk : c.o ≤ k) : c.bS (c.stepOf k) ≤ k := by
  have := c.decode hk
  unfold bS
  omega

lemma stepOf_lt_nb {k : ℕ} (hk : k < c.K) (hok : c.o ≤ k) : c.stepOf k < c.nb := by
  unfold stepOf
  rw [Nat.div_lt_iff_lt_mul c.bsz_pos]
  have := Nat.mul_comm c.nb c.bsz
  unfold K at hk
  omega

lemma stepOf_le_nb {k : ℕ} (hk : k ≤ c.K) : c.stepOf k ≤ c.nb := by
  unfold stepOf
  apply Nat.div_le_of_le_mul
  have := Nat.mul_comm c.nb c.bsz
  unfold K at hk
  omega

lemma stepOf_lt_nb_of_pos {k : ℕ} (hk : k ≤ c.K) (hok : c.o ≤ k) (hpos : 0 < c.posOf k) : c.stepOf k < c.nb := by
  have := c.decode hok
  have h2 := Nat.mul_comm c.nb c.bsz
  have h3 := Nat.mul_comm (c.stepOf k) c.bsz
  by_contra h
  have := Nat.mul_le_mul_left c.bsz (not_lt.1 h)
  unfold K at hk
  omega

lemma outIdx_stepOf {k : ℕ} (hok : c.o ≤ k) (h : c.posOf k = c.N + 1) : k = c.outIdx (c.stepOf k) := by
  have := c.decode hok
  unfold outIdx
  omega

lemma bIdx_stepOf {k : ℕ} (hok : c.o ≤ k) (h : c.posOf k = 2 * c.N + 2) : k = c.bIdx (c.stepOf k) := by
  have := c.decode hok
  unfold bIdx
  omega

lemma fIdx_stepOf_lt {k : ℕ} (hok : c.o ≤ k) (h : c.N < c.posOf k) : c.fIdx (c.stepOf k) < k := by
  have := c.decode hok
  unfold fIdx
  omega

lemma N_lt_nb : c.N < c.nb := by
  have := c.P_pos
  unfold nb
  omega

lemma T_pos_of_N_pos (h : 0 < c.N) : 0 < c.T := by
  rcases Nat.eq_zero_or_pos c.T with h0 | h0
  · simp [N, h0] at h
  · exact h0

/-! ### Kinks of the expressions -/

section Kinks

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {a : ℕ} {v : Ω → Fin (a + a) → ℝ}

/-- The kinks of δh2_s are those of h2_r, r ≤ s. -/
lemma nk_d2E_of (s : ℕ) (h0 : ∀ r < c.cut s, μ {ω | (c.h2E a r).eval (v ω) = 0} = 0)
    (hs : μ {ω | (c.h2E a s).eval (v ω) = 0} = 0) : (c.d2E a s).NoKinkAtom μ v :=
  nk_mul2E (nk_mul2E (nk_fnE _ (nk_momE _)) (nk_vE_of s h0)) (nk_step (nk_h2E_of s h0) hs)

end Kinks

section Main

variable (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
  (hX : 0 < c.T → ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) (hF : c.FwdFresh) (hB : c.BwdFresh)

include hact hdact hl hX hB in
lemma atom_h1 {a r : ℕ} (hr : r < c.nb) (ha : c.bS (c.cut r) ≤ a) (hN : 0 < c.N) :
    stdPi a {ξ | (c.h1E a r).eval (c.lpt a ξ) = 0} = 0 := by
  simp only [eval_h1E_lpt hact hdact]
  exact null_h1 hact hdact hl (hX (T_pos_of_N_pos hN)) hB r hr ha

include hact hdact hl hX hF in
lemma atom_h2 {a r : ℕ} (hr : r < c.nb) (ha : c.fIdx r < a) (hN : 0 < c.N) :
    stdPi a {ξ | (c.h2E a r).eval (c.lpt a ξ) = 0} = 0 := by
  simp only [eval_h2E_lpt hact hdact]
  exact null_h2 hact hdact hl (hX (T_pos_of_N_pos hN)) hF hr ha

/-- **`KinksOK` from the atoms of h1 and h2**: every kink of every instruction and moment is a step of some h1_r (no
    atom at stages from bS (cut r)) or h2_r (no atom at stages after fIdx r); N > 0 holds whenever a kink exists. -/
theorem kinksOK_of_atoms
    (A1 : ∀ {a r : ℕ}, r < c.nb → c.bS (c.cut r) ≤ a → 0 < c.N → stdPi a {ξ | (c.h1E a r).eval (c.lpt a ξ) = 0} = 0)
    (A2 : ∀ {a r : ℕ}, r < c.nb → c.fIdx r < a → 0 < c.N → stdPi a {ξ | (c.h2E a r).eval (c.lpt a ξ) = 0} = 0) :
    KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K := by
  -- r < cut s with s ≤ nb
  have hrnb : ∀ {r s : ℕ}, s ≤ c.nb → r < c.cut s → r < c.nb := fun {r s} hs hr =>
    lt_of_lt_of_le (c.lt_of_cut hr) hs
  refine ⟨fun a ha => ?_, fun b hb => ?_⟩
  · unfold tPhiE
    split_ifs with h1 h2
    · have hs := stepOf_lt_nb ha h1.1
      have hbS := bS_stepOf_le h1.1
      refine nk_reluE (nk_h1E_of _ fun r hr => ?_)
      have hrs : r < c.stepOf a := c.lt_of_cut hr
      exact A1 (hrs.trans hs) (((c.bS_le_bS ((c.cut_le r).trans hrs.le)).trans hbS))
        (Nat.zero_lt_of_lt (c.rlt_N hr hs))
    · have hs := stepOf_lt_nb ha h2.1
      have hdec := bIdx_stepOf h2.1 h2.2.1
      have hN := Nat.zero_lt_of_lt h2.2.2.1
      have hbr : ∀ r ≤ c.stepOf a, c.fIdx r < a := fun r hr =>
        (c.fIdx_le_fIdx hr).trans_lt (lt_of_lt_of_eq (c.fIdx_lt_bIdx _) hdec.symm)
      exact nk_d2E_of _ (fun r hr => A2 ((c.lt_of_cut hr).trans hs) (hbr r (c.lt_of_cut hr).le) hN)
        (A2 hs (hbr _ le_rfl) hN)
    · exact noKink_cstE _ _ 1
  · unfold tPsiE
    split_ifs with h1 h2 h3
    · have hs := stepOf_le_nb hb
      have hbS := bS_stepOf_le h1.1
      have hN := Nat.zero_lt_of_lt h1.2.1
      have hps : c.posOf b < c.stepOf b := c.lt_of_cut h1.2.2
      refine nk_mul2E (nk_reluE (nk_h1E_of _ fun r hr => ?_)) (nk_reluE (nk_h1E_of _ fun r hr => ?_))
      · have hrp : r < c.posOf b := c.lt_of_cut hr
        exact A1 (lt_trans hrp (lt_trans h1.2.1 (c.N_lt_nb))) (((c.bS_le_bS ((c.cut_le r).trans (hrp.trans hps).le)).trans hbS)) hN
      · have hrs : r < c.stepOf b := c.lt_of_cut hr
        exact A1 (hrnb hs hr) (((c.bS_le_bS ((c.cut_le r).trans hrs.le)).trans hbS)) hN
    · have hs := stepOf_lt_nb_of_pos hb h2.1 (by omega)
      have hdec := outIdx_stepOf h2.1 h2.2
      have h0 : ∀ r < c.cut (c.stepOf b), stdPi b {ξ | (c.h2E b r).eval (c.lpt b ξ) = 0} = 0 := fun r hr =>
        A2 ((c.lt_of_cut hr).trans hs)
          (((c.fIdx_lt_fIdx (c.lt_of_cut hr)).trans (c.fIdx_lt_outIdx _)).trans_eq hdec.symm)
          (Nat.zero_lt_of_lt (c.rlt_N hr hs))
      exact nk_mul2E (nk_vE_of _ h0) (nk_reluE (nk_h2E_of _ h0))
    · have hs := stepOf_lt_nb_of_pos hb h3.1 (by omega)
      have hN : 0 < c.N := by omega
      have hfb : ∀ r ≤ c.stepOf b, c.fIdx r < b := fun r hr =>
        (c.fIdx_le_fIdx hr).trans_lt (fIdx_stepOf_lt h3.1 (by omega))
      have hps : c.posOf b - (c.N + 2) < c.stepOf b := c.lt_of_cut h3.2.2.2
      exact nk_mul2E
        (nk_d2E_of _ (fun r hr => A2 ((c.lt_of_cut hr).trans (hps.trans hs)) (hfb r ((c.lt_of_cut hr).le.trans hps.le)) hN)
          (A2 (hps.trans hs) (hfb _ hps.le) hN))
        (nk_d2E_of _ (fun r hr => A2 ((c.lt_of_cut hr).trans hs) (hfb r (c.lt_of_cut hr).le) hN)
          (A2 hs (hfb _ le_rfl) hN))
    · exact noKink_cstE _ _ 0

include hact hdact hl hX hF hB in
/-- **No atom at the kinks of the relu batch program** (B ≥ 1, dependent inputs allowed wherever freshness holds;
    T ≥ 2 histories in which a step cancels fail it): under nonzero inputs (for T ≥ 1) and forward and backward
    freshness, the limit points of every instruction's expression and
    moment have Gaussian-null zero sets at every step node relu'(h1_r), relu'(h2_r). -/
theorem batch_relu_kinksOK : KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K :=
  kinksOK_of_atoms (fun hr ha hN => atom_h1 hact hdact hl hX hB hr ha hN)
    (fun hr ha hN => atom_h2 hact hdact hl hX hF hr ha hN)

end Main

/-! ### Nondegenerate pivots give freshness -/

/-- **Nondegenerate pivots imply forward and backward freshness.** `NonDegenerateG` gives the pivot of every use of W
    that is used again, which covers every forward use except the last one (each is used again by the next
    sub-step's) and every transposed use (used again by the forward use of the next sub-step); the last forward
    use's pivot is the one extra hypothesis. -/
theorem fresh_of_nonDegenerate (hND : GenX.NonDegenerateG c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K)
    (hlast : c.cholL (c.fIdx (c.nb - 1)) (c.fIdx (c.nb - 1)) ≠ 0) : c.FwdFresh ∧ c.BwdFresh := by
  have hnb : 0 < c.nb := by
    have := c.P_pos
    unfold nb
    omega
  have hpivF : ∀ s < c.nb, c.cholL (c.fIdx s) (c.fIdx s) ≠ 0 := fun s hs => by
    by_cases h : s + 1 < c.nb
    · exact hND (c.fIdx s) (c.fIdx (s + 1)) (c.fIdx_lt_fIdx (Nat.lt_succ_self s)) (c.fIdx_lt_K h)
        (by rw [c.tMat_fIdx, c.tMat_fIdx])
    · have : s = c.nb - 1 := by omega
      rw [this]
      exact hlast
  have hpivB : ∀ q < c.N, c.ex q < c.B → c.cholL (c.bIdx q) (c.bIdx q) ≠ 0 := fun q hq hqB =>
    hND (c.bIdx q) (c.fIdx (q + 1)) (c.bIdx_lt_fIdx (Nat.lt_succ_self q))
      (c.fIdx_lt_K (by have := c.N_lt_nb; omega)) (by rw [c.tMat_bIdx hq hqB, c.tMat_fIdx])
  refine ⟨fun s hP hs => ⟨fun j => if j = c.fIdx s then 1 else 0, fun _ q hq _ => ?_, ?_⟩, ?_⟩
  · refine Finset.sum_eq_zero fun j hj => ?_
    have hjq : j ≤ c.fIdx q := Nat.lt_succ_iff.1 (Finset.mem_range.1 hj)
    have : j ≠ c.fIdx s := (hjq.trans_lt (c.fIdx_lt_fIdx (c.lt_of_cut hq))).ne
    simp only [ite_eq_right this, mul_zero]
  · simpa [Finset.mem_range] using hpivF s hs
  · intro _ s hP hs S hS hg
    classical
    obtain ⟨q0, hq0, hq0g⟩ := hg
    obtain ⟨q', hq'mem, hmax⟩ := Finset.exists_max_image (S.filter fun q => c.gram (c.ex q) (c.ex s) ≠ 0) (fun q => q)
      ⟨q0, Finset.mem_filter.2 ⟨hq0, hq0g⟩⟩
    obtain ⟨hq'S, hq'g⟩ := Finset.mem_filter.1 hq'mem
    obtain ⟨h1, h2, h3⟩ := hS q' hq'S
    refine ⟨q', h1, h2, h3, ?_⟩
    rw [Finset.sum_eq_single q']
    · exact mul_ne_zero hq'g (hpivB q' (h2.trans_le (c.cut_le_N hs)) h3)
    · intro q hqS hne
      by_cases hg : c.gram (c.ex q) (c.ex s) = 0
      · rw [hg, zero_mul]
      · have hle := hmax q (Finset.mem_filter.2 ⟨hqS, hg⟩)
        rw [c.cholL_eq_zero_of_lt (c.bIdx_lt_bIdx (lt_of_le_of_ne hle hne)), mul_zero]
    · exact fun h => absurd hq'S h

end Cfg

end TensorEngine.BatchLimit
