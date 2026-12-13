/- The Adam MLP of `Defs.lean` is the batch MLP of `AdamBatch` at B = d = 1 and x_0 = (1): the configuration, the
   outer functions, the row functions, the ideal events and the executed run. -/
import TensorEngine.Proofs.AdamBatch.Congr
import TensorEngine.Proofs.AdamBatch.NetRun
import TensorEngine.Proofs.Programs.Adam.Congr
import TensorEngine.Proofs.Programs.Adam.Exec

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX

variable (c : Cfg)

/-- The batch configuration of the Adam MLP: one input x_0 = (1) in dimension one. -/
abbrev toBatch : AdamBatch.Cfg 1 := ⟨1, one_pos, c.act, c.dact, fun _ => c.dl, fun _ _ => 1, c.η, c.β₁, c.β₂, c.ε⟩

/-- Outer functions of the batch program from those of the Adam MLP (histories flat, B = 1). -/
def toB (Fs : OuterFns) : AdamBatch.OuterFns 1 := fun t _ x => Fs t fun r => x ⟨r, by have := r.isLt; omega⟩

/-- Outer functions of the Adam MLP from those of the batch program. -/
def ofB (Fs : AdamBatch.OuterFns 1) : OuterFns := fun t x => Fs t 0 fun r => x ⟨r, by have := r.isLt; omega⟩

lemma ofB_toB (Fs : OuterFns) : ofB (toB Fs) = Fs := rfl

lemma adS_toBatch {t : ℕ} (g : Fin t → ℝ) : AdamBatch.adS (toBatch c) g = adS c g := rfl

@[simp] lemma fI_b (t : ℕ) : AdamBatch.fI 1 1 t 0 = fI t := by unfold AdamBatch.fI fI; omega
@[simp] lemma oI_b (t : ℕ) : AdamBatch.oI 1 1 t 0 = oI t := by unfold AdamBatch.oI oI; omega
@[simp] lemma bI_b (t : ℕ) : AdamBatch.bI 1 1 t 0 = bI t := by unfold AdamBatch.bI bI; omega
@[simp] lemma eF_b (t : ℕ) : AdamBatch.eF 1 t 0 = 3 * t := by unfold AdamBatch.eF; omega
@[simp] lemma eO_b (t : ℕ) : AdamBatch.eO 1 t 0 = 3 * t + 1 := by unfold AdamBatch.eO; omega
@[simp] lemma eB_b (t : ℕ) : AdamBatch.eB 1 t 0 = 3 * t + 2 := by unfold AdamBatch.eB; omega

@[simp] lemma toBatch_B : (toBatch c).B = 1 := rfl
@[simp] lemma toBatch_act : (toBatch c).act = c.act := rfl
@[simp] lemma toBatch_dact : (toBatch c).dact = c.dact := rfl
@[simp] lemma toBatch_dl (b : ℕ) : (toBatch c).dl b = c.dl := rfl
@[simp] lemma toBatch_xs (b : ℕ) (j : Fin 1) : (toBatch c).xs b j = 1 := rfl
@[simp] lemma toBatch_η : (toBatch c).η = c.η := rfl

variable (u z : ℕ → ℝ)

lemma d1_toBatch (s : ℕ) : AdamBatch.d1 (toBatch c) u z s 0 = d1 c u z s := by
  simp [AdamBatch.d1, d1]

lemma h1of_toBatch (w : Fin 1 → ℝ) : AdamBatch.h1of (toBatch c) w 0 = w 0 := by
  simp [AdamBatch.h1of]

lemma hh_toBatch (t : ℕ) : AdamBatch.hh (toBatch c) u z t = fun _ => h1 c u z t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero => funext j; simp [AdamBatch.hh, h1, Subsingleton.elim j 0]
  | succ t =>
    funext j
    rw [AdamBatch.hh, h1, ih t (Nat.lt_succ_self t)]
    show h1 c u z t - (toBatch c).η * _ = _
    rw [toBatch_η, adS_toBatch]
    refine congrArg (fun x => h1 c u z t - c.η * x) (congrArg (adS c) (funext fun r => ?_))
    simp only [Finset.sum_range_one, Nat.cast_one, div_one, mul_one]
    rw [ih r (by omega), d1_toBatch, h1of_toBatch]

@[simp] lemma tOf_one (p : ℕ) : AdamBatch.tOf 1 p = p := Nat.div_one p
@[simp] lemma bOf_one (p : ℕ) : AdamBatch.bOf 1 p = 0 := Nat.mod_one p

lemma h1_toBatch (t : ℕ) : AdamBatch.h1 (toBatch c) u z t 0 = h1 c u z t := by
  rw [AdamBatch.h1, hh_toBatch, h1of_toBatch]

lemma x1_toBatch (t : ℕ) : AdamBatch.x1 (toBatch c) u z t 0 = x1 c u z t := by
  simp [AdamBatch.x1, x1, h1_toBatch]

lemma h2_toBatch (t : ℕ) : AdamBatch.h2 (toBatch c) u z t 0 = h2 c u z t := by
  simp [AdamBatch.h2, h2]

lemma gV_toBatch (r : ℕ) : AdamBatch.gV (toBatch c) u z r = gV c u z r := by
  simp [AdamBatch.gV, gV, h2_toBatch]

lemma vv_toBatch (t : ℕ) : AdamBatch.vv (toBatch c) u z t = vv c u z t := by
  simp [AdamBatch.vv, vv, adS_toBatch, gV_toBatch]

lemma dd_toBatch (t : ℕ) : AdamBatch.dd (toBatch c) u z t 0 = dd c u z t := by
  simp [AdamBatch.dd, dd, vv_toBatch, h2_toBatch]

lemma phiRow_toBatch (k : ℕ) : AdamBatch.phiRow (toBatch c) k u z = phiRow c k u z := by
  simp [AdamBatch.phiRow, phiRow, x1_toBatch, dd_toBatch]

lemma psiRow_toBatch (k : ℕ) : AdamBatch.psiRow (toBatch c) k u z = psiRow c k u z := by
  simp [AdamBatch.psiRow, psiRow, vv_toBatch, h2_toBatch]

variable (Fs Gs : OuterFns)

lemma evIdeal_toBatch (m : ℕ → ℝ) (e : ℕ) :
    AdamBatch.evIdeal (toBatch c) (toB Fs) (toB Gs) u m z e = evIdeal c Fs Gs u m z e := by
  simp only [AdamBatch.evIdeal, evIdeal, AdamBatch.histD, AdamBatch.histX, toB, AdamBatch.tOf, AdamBatch.bOf,
    toBatch_B, Nat.div_one, Nat.mod_one]
  split_ifs
  · rw [Nat.div_one]
    exact congrArg (Fs (e / 3)) (funext fun r => dd_toBatch c u z r)
  · simp
  · rw [Nat.div_one]
    exact congrArg (Gs (e / 3)) (funext fun r => x1_toBatch c u z r)

lemma idealZ_toBatch (m : ℕ → ℝ) (e : ℕ) :
    AdamBatch.idealZ (toBatch c) (toB Fs) (toB Gs) u m e = idealZ c Fs Gs u m e := by
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  rw [AdamBatch.idealZ_eq, idealZ_eq, evIdeal_toBatch]
  exact evIdeal_congr Fs Gs _ _ _ _ _ _ e (fun _ _ => rfl) (fun _ _ => rfl) fun e' he => ih e' he

lemma idealPhi_toBatch (k : ℕ) : AdamBatch.idealPhi (toBatch c) (toB Fs) (toB Gs) k = idealPhi c Fs Gs k := by
  funext m u
  simp only [AdamBatch.idealPhi, idealPhi, phiRow_toBatch, funext (idealZ_toBatch c _ Fs Gs _)]

lemma idealPsi_toBatch (k : ℕ) : AdamBatch.idealPsi (toBatch c) (toB Fs) (toB Gs) k = idealPsi c Fs Gs k := by
  funext m u
  simp only [AdamBatch.idealPsi, idealPsi, psiRow_toBatch, funext (idealZ_toBatch c _ Fs Gs _)]

/-! ### The executed run -/

section Run

variable {n : ℕ}

/-- The batch network state of an Adam MLP state: the first column of U (the second is unread, x0 = (1, 0)). -/
def toBNet (S : Net n) : AdamBatch.Net n 1 :=
  ⟨fun i _ => S.U i 0, S.W, S.v, fun i _ => S.mU i 0, fun i _ => S.wU i 0, S.mW, S.wW, S.mv, S.wv⟩

lemma netH1_b (U : Fin n → Fin 2 → ℝ) (i : Fin n) :
    BatchLimit.netH1 (fun i (_ : Fin 1) => U i 0) (fun _ => 1) i = netH1 U x0 i := by
  simp [BatchLimit.netH1, netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, Fin.sum_univ_two, x0]

lemma netH2_b (act : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (i : Fin n) :
    BatchLimit.netH2 act W (fun i (_ : Fin 1) => U i 0) (fun _ => 1) i = netH2 act W U x0 i := by
  simp only [BatchLimit.netH2, netH2, netH1_b]

lemma netOut_b (act : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) :
    BatchLimit.netOut act W (fun i (_ : Fin 1) => U i 0) v (fun _ => 1) = netOut act W U v x0 := by
  simp only [BatchLimit.netOut, netOut, netH2_b]

lemma netDelta2_b (act dact dl : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) :
    BatchLimit.netDelta2 act dact dl W (fun i (_ : Fin 1) => U i 0) v (fun _ => 1) = netDelta2 act dact dl W U v x0 := by
  funext i
  simp only [BatchLimit.netDelta2, netDelta2, netH2_b, netOut_b]

lemma netDx1_b (act dact dl : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) :
    BatchLimit.netDx1 act dact dl W (fun i (_ : Fin 1) => U i 0) v (fun _ => 1) = netDx1 act dact dl W U v x0 := by
  simp only [BatchLimit.netDx1, netDx1, netDelta2_b]

lemma toBNet_step (S : Net n) (t : ℕ) : toBNet (step c S t) = AdamBatch.step (toBatch c) (toBNet S) t := by
  have hU : ∀ i, BatchLimit.netGradU c.act c.dact c.dl S.W (fun i (_ : Fin 1) => S.U i 0) S.v (fun _ => 1) i 0
      = netGradU c.act c.dact c.dl S.W S.U S.v x0 i 0 := fun i => by
    simp only [BatchLimit.netGradU, netGradU, netDx1_b, netH1_b, x0]
    simp
  have hW : BatchLimit.netGradW c.act c.dact c.dl S.W (fun i (_ : Fin 1) => S.U i 0) S.v (fun _ => 1)
      = netGradW c.act c.dact c.dl S.W S.U S.v x0 := by
    funext i j
    simp only [BatchLimit.netGradW, netGradW, netDelta2_b, netH1_b]
  have hV : BatchLimit.netGradV c.act c.dl S.W (fun i (_ : Fin 1) => S.U i 0) S.v (fun _ => 1)
      = netGradV c.act c.dl S.W S.U S.v x0 := by
    funext i
    simp only [BatchLimit.netGradV, netGradV, netH2_b, netOut_b]
  simp only [toBNet, step, AdamBatch.step, AdamBatch.gradU, AdamBatch.gradW, AdamBatch.gradV,
    Finset.sum_range_one, Nat.cast_one, div_one, hW, hV, fun i (j : Fin 1) => (Subsingleton.elim j 0) ▸ hU i]

lemma toBNet_run (S : Net n) (t : ℕ) : toBNet (run c S t) = AdamBatch.run (toBatch c) (toBNet S) t := by
  induction t with
  | zero => rfl
  | succ t ih => rw [run, AdamBatch.run, toBNet_step, ih]

variable (T : ℕ)

lemma K_lt_batch : K T + 1 ≤ AdamBatch.K 1 1 T + 1 := by unfold K AdamBatch.K; omega

/-- The program's array of the Adam MLP read from the batch program's. -/
def castW (Ws : Idx (AdamBatch.K 1 1 T + 1) n → ℝ) : Idx (K T + 1) n → ℝ :=
  fun x => Ws (Fin.castLE (K_lt_batch T) x.1, x.2.1, x.2.2)

lemma aA_init (Ws : Idx (K T + 1) n → ℝ) {k : ℕ} (hk : k < 2) (i : Fin n) :
    aA c T Ws i k = Ops.linear (1 / Real.sqrt n) (blk Ws ⟨k + 1, by unfold K; omega⟩) (fun _ => 1) i := by
  have hW : ¬ IsW k := by unfold IsW; omega
  have hmat : aMat T k = ⟨k + 1, by unfold K; omega⟩ := by
    unfold aMat
    simp only [hW, ↓reduceIte]
    exact Fin.ext (by simp; unfold K; omega)
  have htr : aTr k = false := by unfold aTr; simp; omega
  have hphi : ∀ u z : ℕ → ℝ, phiRow c k u z = 1 := fun u z => by
    unfold phiRow
    simp only [show ¬ (2 ≤ k ∧ (k - 2) % 3 = 0) by omega, show ¬ (2 ≤ k ∧ (k - 2) % 3 = 2) by omega, ↓reduceIte]
  rw [aA_col c T Ws (by unfold K; omega) i]
  simp only [htr, Bool.false_eq_true, ↓reduceIte, hmat, hphi]

lemma toBNet_init (Ws : Idx (AdamBatch.K 1 1 T + 1) n → ℝ) :
    toBNet (init c T (castW T Ws)) = AdamBatch.init (toBatch c) T Ws := by
  simp only [toBNet, init, AdamBatch.init, AdamBatch.Net.mk.injEq]
  refine ⟨funext fun i => funext fun j => ?_, rfl, funext fun i => ?_, ?_⟩
  · obtain rfl := Subsingleton.elim j 0
    simp only [Matrix.cons_val_zero]
    rw [aA_init c T _ (by omega)]
    rfl
  · rw [aA_init c T _ (by omega)]
    rfl
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> trivial

end Run

end TensorEngine.Programs.AdamMlp
