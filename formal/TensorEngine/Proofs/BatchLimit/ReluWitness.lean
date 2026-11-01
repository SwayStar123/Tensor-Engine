/- A witness of the no-atom hypothesis `KinksOK` of the relu batch program. KinksOK of any `Cfg` follows from null
   zero sets of h1_r, h2_r at every stage that reads them (`kinksOK_of_null`). One input (d = 1, x = 1), B = 1, E = 0
   (`reluCfg`) is round 3's one-input program index by index (`rc_lpt`: same limit point; `rc_h1F`, `rc_h2F`: same row
   functions), whose zero sets are null for ℓ' Lipschitz and never 0 and η ≠ 0 (`NonSmooth.nk_h1_at`, `nk_h2_at`),
   so KinksOK holds for every number of steps T (`reluCfg_kinksOK`). -/
import TensorEngine.Proofs.BatchLimit.ReluKinks
import TensorEngine.Proofs.Programs.NonSmooth.TrainPiv
import TensorEngine.Proofs.Programs.NonSmooth.TrainThm

open MeasureTheory

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX.NonSmooth (PExpr KinksOK limPt pwFun heav nk_mul2E nk_fnE nk_momE nk_step nk_reluE
  noKink_cstE)

/-- `limPt` depends on the matrix labels only up to a cast of their type. -/
lemma limPt_castMat {M M' : ℕ} (h : M = M') (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (eφ eψ : (a : ℕ) → PExpr (a + a)) (K : ℕ) :
    limPt (fun k => Fin.cast h (mat k)) tr σ eφ eψ K = limPt mat tr σ eφ eψ K := by
  subst h
  rfl

/-- `limPt` depends on the expressions only through their functions. -/
lemma limPt_pwFun {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    {eφ eψ eφ' eψ' : (a : ℕ) → PExpr (a + a)}
    (hφ : pwFun eφ = pwFun eφ') (hψ : pwFun eψ = pwFun eψ') (K : ℕ) :
    limPt mat tr σ eφ eψ K = limPt mat tr σ eφ' eψ' K := by
  funext a ξ
  unfold limPt
  rw [hφ, hψ]

namespace Cfg

variable {c : Cfg}

section Null

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {a : ℕ} {v : Ω → Fin (a + a) → ℝ}

/-- The kinks of δh2_s are the steps of the h2_r, r ≤ s. -/
lemma nk_d2E_of (s : ℕ) (h0 : ∀ r ≤ s, μ {ω | (c.h2E a r).eval (v ω) = 0} = 0) : (c.d2E a s).NoKinkAtom μ v :=
  nk_mul2E (nk_mul2E (nk_fnE _ (nk_momE _)) (nk_vE_of s fun r hr => h0 r (c.lt_of_cut hr).le))
    (nk_step (nk_h2E_of s fun r hr => h0 r (c.lt_of_cut hr).le) (h0 s le_rfl))

end Null

/-- An instruction o + (p + bsz·s) ≤ K with p > 0 lies in a block s < nb. -/
lemma lt_nb_of {p s : ℕ} (h : c.o + (p + c.bsz * s) ≤ c.K) (hp : 0 < p) : s < c.nb := by
  have h1 : c.bsz * s < c.bsz * c.nb := by
    unfold K at h
    omega
  exact Nat.lt_of_mul_lt_mul_left h1

/-- **KinksOK from null zero sets**: if h1_r (h2_r) has a null zero set at every stage a ≥ bS r (a > fIdx r), the
    relu batch program has no atom at its kinks. -/
theorem kinksOK_of_null
    (h1 : ∀ a ≤ c.K, ∀ r < c.nb, c.bS r ≤ a → stdPi a {ξ | (c.h1E a r).eval (c.lpt a ξ) = 0} = 0)
    (h2 : ∀ a ≤ c.K, ∀ r < c.nb, c.fIdx r < a → stdPi a {ξ | (c.h2E a r).eval (c.lpt a ξ) = 0} = 0) :
    KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K := by
  refine ⟨fun a ha => ?_, fun b hb => ?_⟩
  · show (c.tPhiE a).NoKinkAtom (stdPi a) (c.lpt a)
    have hdec := fun h => c.decode (k := a) h
    unfold tPhiE
    split_ifs with hA hB
    · set s := c.stepOf a
      have hs : s < c.nb := lt_nb_of (p := c.N + 1) (by have := hdec hA.1; rw [hA.2] at this; omega)
        (Nat.succ_pos _)
      have hfa : c.fIdx s = a := by have := hdec hA.1; rw [hA.2] at this; unfold fIdx; omega
      exact nk_reluE (nk_h1E_of s fun r hr => h1 a ha.le r ((c.lt_of_cut hr).trans hs)
        ((c.bS_le_bS (c.lt_of_cut hr).le).trans (hfa ▸ c.bS_le_fIdx s)))
    · set s := c.stepOf a
      have hs : s < c.nb := lt_nb_of (p := 2 * c.N + 3) (by have := hdec hB.1; rw [hB.2.1] at this; omega)
        (Nat.succ_pos _)
      have hba : c.bIdx s = a := by have := hdec hB.1; rw [hB.2.1] at this; unfold bIdx; omega
      exact nk_d2E_of s fun r hr => h2 a ha.le r (lt_of_le_of_lt hr hs)
        (lt_of_le_of_lt ((Nat.eq_or_lt_of_le hr).elim (fun h => h ▸ le_rfl) fun h => (c.fIdx_lt_fIdx h).le)
          (hba ▸ c.fIdx_lt_bIdx s))
    · exact noKink_cstE _ _ 1
  · show (c.tPsiE b).NoKinkAtom (stdPi b) (c.lpt b)
    have hdec := fun h => c.decode (k := b) h
    unfold tPsiE
    split_ifs with hA hB hC
    · set s := c.stepOf b
      have hbs : c.bS s ≤ b := by have := hdec hA.1; unfold bS; omega
      have hs : s ≤ c.nb := by
        refine Nat.le_of_mul_le_mul_left ?_ c.bsz_pos
        have := hdec hA.1
        unfold K at hb
        omega
      have hp := c.lt_of_cut hA.2.2
      refine nk_mul2E (nk_reluE (nk_h1E_of _ fun r hr => h1 b hb r ?_ ?_))
        (nk_reluE (nk_h1E_of _ fun r hr => h1 b hb r ?_ ?_))
      · exact lt_of_lt_of_le ((c.lt_of_cut hr).trans hp) hs
      · exact (c.bS_le_bS ((c.lt_of_cut hr).trans hp).le).trans hbs
      · exact lt_of_lt_of_le (c.lt_of_cut hr) hs
      · exact (c.bS_le_bS (c.lt_of_cut hr).le).trans hbs
    · set s := c.stepOf b
      have hs : s < c.nb := lt_nb_of (p := c.N + 1) (by have := hdec hB.1; rw [hB.2] at this; omega)
        (Nat.succ_pos _)
      have hob : c.outIdx s = b := by have := hdec hB.1; rw [hB.2] at this; unfold outIdx; omega
      have h0 : ∀ r < c.cut s, stdPi b {ξ | (c.h2E b r).eval (c.lpt b ξ) = 0} = 0 := fun r hr =>
        h2 b hb r ((c.lt_of_cut hr).trans hs) (hob ▸ (c.fIdx_lt_fIdx (c.lt_of_cut hr)).trans (c.fIdx_lt_outIdx s))
      exact nk_mul2E (nk_vE_of s h0) (nk_reluE (nk_h2E_of s h0))
    · set s := c.stepOf b
      have hs : s < c.nb := lt_nb_of (p := c.posOf b) (by have := hdec hC.1; omega) (by omega)
      have hqb : c.fIdx s < b := by have := hdec hC.1; unfold fIdx; omega
      have h0 : ∀ r ≤ s, stdPi b {ξ | (c.h2E b r).eval (c.lpt b ξ) = 0} = 0 := fun r hr =>
        h2 b hb r (lt_of_le_of_lt hr hs) (lt_of_le_of_lt
          ((Nat.eq_or_lt_of_le hr).elim (fun h => h ▸ le_rfl) fun h => (c.fIdx_lt_fIdx h).le) hqb)
      exact nk_mul2E (nk_d2E_of _ fun r hr => h0 r (hr.trans (c.lt_of_cut hC.2.2.2).le))
        (nk_d2E_of s h0)
    · exact noKink_cstE _ _ 0

end Cfg

/-! ### One input, B = 1: round 3's one-input program -/

/-- One input x = 1 ∈ ℝ¹, batch size 1, no evaluation input, T steps, relu, loss derivative ℓ', rate η. -/
def reluCfg (dl : ℝ → ℝ) (η : ℝ) (T : ℕ) : Cfg :=
  ⟨1, 1, 0, T, one_pos, fun _ _ => 1, Ops.relu, heav, fun _ => dl, η⟩

section One

variable (dl : ℝ → ℝ) (η : ℝ) (T : ℕ)

set_option hygiene false in
/-- The configuration of this section. -/
local notation "rc" => reluCfg dl η T

lemma rc_P : (rc).P = 1 := rfl
lemma rc_N : (rc).N = T := Nat.mul_one T
lemma rc_o : (rc).o = 2 := rfl
lemma rc_bsz : (rc).bsz = GenX.bsz T := by rw [Cfg.bsz, rc_N, GenX.bsz]
lemma rc_nb : (rc).nb = T + 1 := by rw [Cfg.nb, rc_N, rc_P]
lemma rc_K : (rc).K = GenX.tK T := by rw [Cfg.K, rc_o, rc_bsz, rc_nb, GenX.tK]
lemma rc_cut (s : ℕ) : (rc).cut s = s := by rw [Cfg.cut, rc_P, one_mul, Nat.div_one]
lemma rc_ex (s : ℕ) : (rc).ex s = 0 := by rw [Cfg.ex, rc_P, Nat.mod_one]
lemma rc_wt (s : ℕ) : (rc).wt ((rc).ex s) = 1 := by
  rw [rc_ex]
  simp [Cfg.wt, reluCfg]
lemma rc_gram (a b : ℕ) : (rc).gram a b = 1 := by
  show ∑ _j : Fin 1, (1 : ℝ) * 1 = 1
  simp
lemma rc_posOf (k : ℕ) : (rc).posOf k = GenX.posOf T k := by rw [Cfg.posOf, rc_o, rc_bsz, GenX.posOf]
lemma rc_stepOf (k : ℕ) : (rc).stepOf k = GenX.stepOf T k := by rw [Cfg.stepOf, rc_o, rc_bsz, GenX.stepOf]
lemma rc_fIdx (s : ℕ) : (rc).fIdx s = GenX.fIdx T s := by rw [Cfg.fIdx, rc_o, rc_N, rc_bsz, GenX.fIdx]
lemma rc_bIdx (s : ℕ) : (rc).bIdx s = GenX.bIdx T s := by rw [Cfg.bIdx, rc_o, rc_N, rc_bsz, GenX.bIdx]
lemma rc_pIdx (r s : ℕ) : (rc).pIdx r s = GenX.pIdx T r s := by rw [Cfg.pIdx, rc_o, rc_bsz, GenX.pIdx]
lemma rc_qIdx (r s : ℕ) : (rc).qIdx r s = GenX.qIdx T r s := by rw [Cfg.qIdx, rc_o, rc_N, rc_bsz, GenX.qIdx]
lemma rc_outIdx (s : ℕ) : (rc).outIdx s = GenX.outIdx T s := by rw [Cfg.outIdx, rc_o, rc_N, rc_bsz, GenX.outIdx]

lemma rc_isW (k : ℕ) : (rc).isW k ↔ GenX.isW T k := by
  have hB : (rc).ex ((rc).stepOf k) < (rc).B := by rw [rc_ex]; exact (rc).hB
  unfold Cfg.isW GenX.isW
  simp only [hB, and_true]
  rw [rc_o, rc_posOf, rc_stepOf, rc_N]

lemma rc_tTr : (rc).tTr = GenX.tTr T := by
  funext k
  have hB : (rc).ex ((rc).stepOf k) < (rc).B := by rw [rc_ex]; exact (rc).hB
  unfold Cfg.tTr GenX.tTr
  simp only [hB, and_true]
  rw [rc_o, rc_posOf, rc_stepOf, rc_N]

lemma rc_tMat : (rc).tMat = fun k => Fin.cast (by rw [rc_K]) (GenX.tMat T k) := by
  funext k
  apply Fin.ext
  rw [Fin.val_cast]
  unfold Cfg.tMat GenX.tMat
  have h := rc_isW dl η T k
  split_ifs with h1 h2 h2
  · simp
  · exact absurd (h.1 h1) h2
  · exact absurd (h.2 h2) h1
  · show min (k + 1) (rc).K = min (k + 1) (GenX.tK T)
    rw [rc_K]

lemma rc_B : (rc).B = 1 := rfl
lemma rc_η : (rc).η = η := rfl
lemma rc_act : (rc).act = Ops.relu := rfl
lemma rc_dact : (rc).dact = heav := rfl

/-- A sum over r < cut s with the example weight (= 1) is a sum over r < s. -/
lemma rc_sum (s : ℕ) (f : ℕ → ℝ) :
    ∑ r : Fin ((rc).cut s), (rc).wt ((rc).ex r) * f r = ∑ r ∈ Finset.range s, f r := by
  rw [Fin.sum_univ_eq_sum_range (fun r => (rc).wt ((rc).ex r) * f r), rc_cut]
  exact Finset.sum_congr rfl fun r _ => by rw [rc_wt, one_mul]

lemma rc_h1F (u m : ℕ → ℝ) : ∀ s, (rc).h1F u m s = GenX.h1F Ops.relu heav η T u m s := by
  have key : ∀ s, (rc).h1F u m s = u 0 - η * ∑ r ∈ Finset.range s, (u (GenX.bIdx T r)
      - η * ∑ q ∈ Finset.range r, m (GenX.qIdx T q r) * Ops.relu ((rc).h1F u m q)) * heav ((rc).h1F u m r) := by
    intro s
    rw [Cfg.h1F_eq, rc_sum dl η T s (fun r => (rc).gram ((rc).ex r) ((rc).ex s) * ((u ((rc).bIdx r) - (rc).η
      * ∑ q : Fin ((rc).cut r), (rc).wt ((rc).ex q) * (m ((rc).qIdx q r) * (rc).act ((rc).h1F u m q)))
        * (rc).dact ((rc).h1F u m r)))]
    congr 1
    · show ∑ j : Fin 1, (1 : ℝ) * u j = u 0
      simp
    · refine congrArg _ (Finset.sum_congr rfl fun r _ => ?_)
      rw [rc_gram, one_mul, rc_bIdx, rc_sum dl η T r (fun q => m ((rc).qIdx q r) * (rc).act ((rc).h1F u m q))]
      simp only [rc_qIdx, rc_η, rc_act, rc_dact]
  have hG : ∀ s, GenX.h1F Ops.relu heav η T u m s = u 0 - η * ∑ r ∈ Finset.range s, (u (GenX.bIdx T r)
      - η * ∑ q ∈ Finset.range r, m (GenX.qIdx T q r) * Ops.relu (GenX.h1F Ops.relu heav η T u m q))
        * heav (GenX.h1F Ops.relu heav η T u m r) := by
    intro s
    induction s with
    | zero => rw [GenX.h1F_zero, Finset.sum_range_zero, mul_zero, sub_zero]
    | succ s ih =>
        rw [GenX.h1F_succ, Finset.sum_range_succ, Fin.sum_univ_eq_sum_range
          (fun q => m (GenX.qIdx T q s) * Ops.relu (GenX.h1F Ops.relu heav η T u m q)), ih]
        ring
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  rw [key s, hG s]
  congr 2
  refine Finset.sum_congr rfl fun r hr => ?_
  have hrs := Finset.mem_range.1 hr
  have e : ∀ q ∈ Finset.range r, m (GenX.qIdx T q r) * Ops.relu ((rc).h1F u m q)
      = m (GenX.qIdx T q r) * Ops.relu (GenX.h1F Ops.relu heav η T u m q) := fun q hq => by
    rw [ih q ((Finset.mem_range.1 hq).trans hrs)]
  rw [ih r hrs, Finset.sum_congr rfl e]

lemma rc_vF_of (u m : ℕ → ℝ) (s : ℕ) (h : ∀ q < s, (rc).h2F u m q = GenX.h2F Ops.relu heav dl η T u m q) :
    (rc).vF u m s = GenX.vF Ops.relu heav dl η T u m s := by
  unfold Cfg.vF GenX.vF
  rw [rc_sum dl η T s (fun q => (rc).dl ((rc).ex q) (m ((rc).outIdx q)) * (rc).act ((rc).h2F u m q)),
    Fin.sum_univ_eq_sum_range (fun q => dl (m (GenX.outIdx T q)) * Ops.relu (GenX.h2F Ops.relu heav dl η T u m q))]
  refine congrArg _ (congrArg _ (Finset.sum_congr rfl fun q hq => ?_))
  rw [rc_outIdx, h q (Finset.mem_range.1 hq)]
  rfl

lemma rc_d2F_of (u m : ℕ → ℝ) (s : ℕ) (h : ∀ q ≤ s, (rc).h2F u m q = GenX.h2F Ops.relu heav dl η T u m q) :
    (rc).d2F u m s = GenX.d2F Ops.relu heav dl η T u m s := by
  unfold Cfg.d2F GenX.d2F
  rw [rc_vF_of dl η T u m s fun q hq => h q hq.le, h s le_rfl, rc_outIdx]
  rfl

lemma rc_h2F (u m : ℕ → ℝ) : ∀ s, (rc).h2F u m s = GenX.h2F Ops.relu heav dl η T u m s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  rw [Cfg.h2F_eq, GenX.h2F_eq, rc_fIdx, rc_sum dl η T s (fun r => m ((rc).pIdx r s) * (rc).d2F u m r),
    Fin.sum_univ_eq_sum_range (fun r => m (GenX.pIdx T r s) * GenX.d2F Ops.relu heav dl η T u m r)]
  refine congrArg _ (congrArg _ (Finset.sum_congr rfl fun r hr => ?_))
  have hrs := Finset.mem_range.1 hr
  rw [rc_pIdx, rc_d2F_of dl η T u m r fun q hq => ih q (lt_of_le_of_lt hq hrs)]

lemma rc_vF (u m : ℕ → ℝ) (s : ℕ) : (rc).vF u m s = GenX.vF Ops.relu heav dl η T u m s :=
  rc_vF_of dl η T u m s fun q _ => rc_h2F dl η T u m q

lemma rc_d2F (u m : ℕ → ℝ) (s : ℕ) : (rc).d2F u m s = GenX.d2F Ops.relu heav dl η T u m s :=
  rc_d2F_of dl η T u m s fun q _ => rc_h2F dl η T u m q

lemma rc_tPhi : (rc).tPhi = GenX.tPhi Ops.relu heav dl η T := by
  funext k m u
  unfold Cfg.tPhi GenX.tPhi
  simp only [rc_o, rc_posOf, rc_stepOf, rc_N, rc_ex, rc_B, zero_lt_one, and_true, rc_h1F, rc_d2F, rc_act]

lemma rc_tPsi : (rc).tPsi = GenX.tPsi Ops.relu heav dl η T := by
  funext k m u
  unfold Cfg.tPsi GenX.tPsi
  simp only [rc_o, rc_posOf, rc_stepOf, rc_N, rc_cut, rc_h1F, rc_h2F, rc_vF, rc_d2F, rc_act]

variable {dl η T}

/-- The limit point of the one-input batch program is that of round 3's one-input program. -/
lemma rc_lpt (hl : GenX.Lip dl) (a : ℕ) : (rc).lpt a = GenX.NonSmooth.ptT η T (dl := dl) a := by
  have hφ : pwFun (rc).tPhiE = pwFun (GenX.NonSmooth.tPhiE dl η T) := by
    rw [Cfg.pwFun_tPhiE rfl rfl, GenX.NonSmooth.pwFun_tPhiE, rc_tPhi]
  have hψ : pwFun (rc).tPsiE = pwFun (GenX.NonSmooth.tPsiE dl η T) := by
    rw [Cfg.pwFun_tPsiE rfl rfl, GenX.NonSmooth.pwFun_tPsiE, rc_tPsi]
  show limPt (rc).tMat (rc).tTr (fun _ => 1) (rc).tPhiE (rc).tPsiE (rc).K a = _
  rw [rc_tMat, limPt_castMat, rc_tTr, rc_K, limPt_pwFun _ _ _ hφ hψ, GenX.NonSmooth.limPt_t hl]

/-- **The relu batch program with one input, B = 1, has no atom at its kinks**, for every T (ℓ' Lipschitz and never
    0, η ≠ 0): `KinksOK` is not vacuous. -/
theorem reluCfg_kinksOK (hl : GenX.Lip dl) (hη : η ≠ 0) (hdl : ∀ f, dl f ≠ 0) :
    KinksOK (rc).tMat (rc).tTr (fun _ => 1) (rc).tPhiE (rc).tPsiE (rc).K := by
  have hND := GenX.NonSmooth.relu_t_nonDegenerate (T := T) hl hη hdl
  refine Cfg.kinksOK_of_null (fun a _ r hr hra => ?_) fun a _ r hr hra => ?_
  · have e : {ξ | ((rc).h1E a r).eval ((rc).lpt a ξ) = 0}
        = {ξ | (GenX.NonSmooth.h1E η T a r).eval (GenX.NonSmooth.ptT η T (dl := dl) a ξ) = 0} := by
      ext ξ
      rw [Set.mem_ofPred_eq, Set.mem_ofPred_eq, rc_lpt hl, Cfg.eval_h1E rfl rfl, GenX.NonSmooth.eval_h1E, rc_h1F]
    rw [rc_nb] at hr
    rw [e]
    refine GenX.NonSmooth.nk_h1_at hl hη hND ?_ (Nat.lt_succ_iff.1 hr) fun s' hs' => ?_
    · have := (rc).o_le_bS r
      rw [rc_o] at this
      omega
    · rw [← rc_bIdx dl η T]
      exact lt_of_lt_of_le ((rc).bIdx_lt_bS hs') hra
  · have e : {ξ | ((rc).h2E a r).eval ((rc).lpt a ξ) = 0}
        = {ξ | (GenX.NonSmooth.h2E dl η T a r).eval (GenX.NonSmooth.ptT η T (dl := dl) a ξ) = 0} := by
      ext ξ
      rw [Set.mem_ofPred_eq, Set.mem_ofPred_eq, rc_lpt hl, Cfg.eval_h2E rfl rfl, GenX.NonSmooth.eval_h2E, rc_h2F]
    rw [rc_nb] at hr
    rw [rc_fIdx] at hra
    rw [e]
    refine GenX.NonSmooth.nk_h2_at hl hη hND hra ?_
    rcases (Nat.lt_succ_iff.1 hr).lt_or_eq with h | rfl
    · exact GenX.NonSmooth.piv_fIdx hl hη hND h
    · exact GenX.NonSmooth.relu_t_last_pivot hl hη hdl

end One

end TensorEngine.BatchLimit
