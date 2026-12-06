/- The executed Adam run of the normalised MLP IS the executed program (exact, every width, every weight value).

   From `init` (U = [g0, 0], W = W_0, v = g1, moments 0), after t ≤ T executed Adam steps (`NormAdam.run`):
     W_t x/√n = W_0 x/√n − η (1/n) Σ_j (Σ_(s<t) qW_ij(s)) x_j          (and its transpose),
   every Adam moment is the EMA of its (scaled) gradient history, and the first layer, the RMS moment, the gain, the
   normalised activation, the second layer, the output and the backprop rows are the row functions of the program
   `Xexec` (`run_identity`), for any program whose scale is the executed one at its moments (`ScaleOK`). The
   program's G-vars are the executed ops on these inputs (`aA_col`). -/
import TensorEngine.Proofs.Programs.UpdateMap.Action
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.NormAdam.Backward
import TensorEngine.Proofs.NormAdam.Outer
import TensorEngine.Proofs.Programs.Adam.Exec

open Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

/-! ### Layout facts -/

section Layout

variable {T : ℕ}

lemma isW_fI (t : ℕ) : IsW (fI t) := by unfold IsW fI; omega
lemma isW_bI (t : ℕ) : IsW (bI t) := by unfold IsW bI; omega
lemma aMat_fI (t : ℕ) : aMat T (fI t) = 0 := by
  unfold aMat
  rw [ite_eq_left (isW_fI t)]

lemma aMat_bI (t : ℕ) : aMat T (bI t) = 0 := by
  unfold aMat
  rw [ite_eq_left (isW_bI t)]

lemma aTr_fI (t : ℕ) : aTr (fI t) = false := by unfold aTr fI; simp; omega
lemma aTr_bI (t : ℕ) : aTr (bI t) = true := by unfold aTr bI; simp; omega
lemma muI_lt_K {t : ℕ} (h : t ≤ T) : muI t < K T := by unfold muI K; omega
lemma fI_lt_K {t : ℕ} (h : t ≤ T) : fI t < K T := by unfold fI K; omega
lemma oI_lt_K {t : ℕ} (h : t ≤ T) : oI t < K T := by unfold oI K; omega
lemma bI_lt_K {t : ℕ} (h : t < T) : bI t < K T := by unfold bI K; omega
lemma tauI_lt_K {t : ℕ} (h : t < T) : tauI t < K T := by unfold tauI K; omega

variable (c : Cfg) [AdamMlp.Plan c.adam] (t : ℕ) (u z : ℕ → ℝ)

lemma phiRow_fI : phiRow c (fI t) u z = x1 c u z t := by
  unfold phiRow fI
  rw [ite_eq_left (by omega)]
  congr 1
  omega

lemma phiRow_bI : phiRow c (bI t) u z = dd c u z t := by
  unfold phiRow bI
  rw [ite_eq_right (by omega), ite_eq_left (by omega)]
  congr 1
  omega

lemma psiRow_muI : psiRow c (muI t) u z = aa c u z t ^ 2 := by
  unfold psiRow muI
  rw [ite_eq_left (by omega), show (2 + 5 * t - 2) / 5 = t by omega]

lemma psiRow_oI : psiRow c (oI t) u z = vv c u z t * c.act (h2 c u z t) := by
  unfold psiRow oI
  rw [ite_eq_right (by omega), ite_eq_left (by omega), show (4 + 5 * t - 2) / 5 = t by omega]

lemma psiRow_tauI : psiRow c (tauI t) u z = gm c u z t * dx c u z t * aa c u z t := by
  unfold psiRow tauI
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), show (6 + 5 * t - 2) / 5 = t by omega]

end Layout

/-! ### The executed program's columns and events -/

section Prog

variable (c : Cfg) [AdamMlp.Plan c.adam] (T : ℕ) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws

/-- The input of instruction k ≤ K T, computed from the stage-k array, is phiRow read from the full rows and
    events. -/
lemma xin_Xexec {k : ℕ} (hk : k ≤ K T) (j : Fin n) :
    GenX.xin (Xexec c) (GenX.gvarsT (aMat T) aTr (Xexec c) n k Ws) k j = phiRow c k (Aa j) (Zz j) := by
  refine GenX.xin_eventInput (aMat T) aTr Ws (fun {_} => evExec c) (phiRow c) hk j ?_
  intro A A' hA
  exact phiRow_congr k _ _ _ _ (hA j) fun e he =>
    congrFun (execZ_congr _ _ e fun l b hb => hA l b (by omega)) j

lemma aA_col {k : ℕ} (hk : k < K T) (i : Fin n) :
    Aa i k = (if aTr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat T k)) (fun j => phiRow c k (Aa j) (Zz j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat T k)) (fun j => phiRow c k (Aa j) (Zz j))) i := by
  exact GenX.eventInput_col (aMat T) aTr Ws (fun {_} => evExec c) (phiRow c) hk
    (xin_Xexec c T Ws hk.le) i

/-- The forward use at step t ≤ T: g^(fI t) = W_0 x1_t/√n. -/
lemma aA_fI {t : ℕ} (ht : t ≤ T) (i : Fin n) :
    Aa i (fI t) = (∑ j, blk Ws 0 i j * x1 c (Aa j) (Zz j) t) * (1 / Real.sqrt n) := by
  rw [aA_col c T Ws (fI_lt_K ht) i, aTr_fI, aMat_fI]
  simp only [Bool.false_eq_true, ite_false, Ops.linear_apply, phiRow_fI]

/-- The transposed use at step t < T: g^(bI t) = W_0ᵀ δh2_t/√n. -/
lemma aA_bI {t : ℕ} (ht : t < T) (j : Fin n) :
    Aa j (bI t) = (∑ l, dd c (Aa l) (Zz l) t * blk Ws 0 l j) * (1 / Real.sqrt n) := by
  rw [aA_col c T Ws (bI_lt_K ht) j, aTr_bI, aMat_bI]
  simp only [ite_true, Ops.linearT_apply, phiRow_bI]

lemma aZ_mu (i : Fin n) (t : ℕ) : Zz i (5 * t) = (∑ j, aa c (Aa j) (Zz j) t ^ 2) / n := by
  show execZ c Aa (5 * t) i = _
  rw [execZ_eq]
  unfold evExec
  rw [ite_eq_left (by omega), show 5 * t / 5 = t by omega]

lemma aZ_fwd (i : Fin n) (t : ℕ) :
    Zz i (5 * t + 1) = (∑ j, (∑ s : Fin t, AdamMlp.mCarry c.adam (t - 1 - s) (qW c Aa Zz i j s)) * x1 c (Aa j) (Zz j) t) / n := by
  show execZ c Aa (5 * t + 1) i = _
  rw [execZ_eq]
  unfold evExec
  rw [ite_eq_right (by omega), ite_eq_left (by omega), show (5 * t + 1) / 5 = t by omega]

lemma aZ_out (i : Fin n) (t : ℕ) :
    Zz i (5 * t + 2) = (∑ l, vv c (Aa l) (Zz l) t * c.act (h2 c (Aa l) (Zz l) t)) / n := by
  show execZ c Aa (5 * t + 2) i = _
  rw [execZ_eq]
  unfold evExec
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), show (5 * t + 2) / 5 = t by omega]

lemma aZ_bwd (j : Fin n) (t : ℕ) :
    Zz j (5 * t + 3) = (∑ l, (∑ s : Fin t, AdamMlp.mCarry c.adam (t - 1 - s) (qW c Aa Zz l j s)) * dd c (Aa l) (Zz l) t) / n := by
  show execZ c Aa (5 * t + 3) j = _
  rw [execZ_eq]
  unfold evExec
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
    show (5 * t + 3) / 5 = t by omega]

lemma aZ_tau (i : Fin n) (t : ℕ) :
    Zz i (5 * t + 4) = (∑ j, gm c (Aa j) (Zz j) t * dx c (Aa j) (Zz j) t * aa c (Aa j) (Zz j) t) / n := by
  show execZ c Aa (5 * t + 4) i = _
  rw [execZ_eq]
  unfold evExec
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
    show (5 * t + 4) / 5 = t by omega]

/-- The first two G-vars (h1_0 and v_0, input 1) do not depend on the program. -/
lemma aA_first {k : ℕ} (hk : k < 2) (i : Fin n) :
    Aa i k = Ops.linear (1 / Real.sqrt n) (blk Ws (aMat T k)) (fun _ => 1) i := by
  rw [aA_col c T Ws (show k < K T by unfold K; omega), show aTr k = false by unfold aTr; simp; omega]
  unfold phiRow
  simp only [Bool.false_eq_true, ite_false, ite_eq_right (show ¬(2 ≤ k ∧ (k - 2) % 5 = 1) by omega),
    ite_eq_right (show ¬(2 ≤ k ∧ (k - 2) % 5 = 3) by omega)]

end Prog

section Scale

variable (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws

/-- The network's start depends on the program only through the network. -/
lemma init_toCfg : init c T Ws = init (c.toCfg : Cfg) T Ws := by
  unfold init
  simp only [aA_first c T Ws (show 0 < 2 by omega), aA_first c T Ws (show 1 < 2 by omega),
    aA_first (c.toCfg : Cfg) T Ws (show 0 < 2 by omega), aA_first (c.toCfg : Cfg) T Ws (show 1 < 2 by omega),
    Cfg.ofNet_toCfg]

lemma aZ_mu_nonneg (i : Fin n) (t : ℕ) : 0 ≤ Zz i (5 * t) := by
  rw [aZ_mu]
  exact div_nonneg (Finset.sum_nonneg fun j _ => sq_nonneg _) (Nat.cast_nonneg n)

/-- The program's scale is the executed norm's at its moments: s(μ_t) = 1/sqrt(μ_t + ε_norm) for t ≤ T. -/
def ScaleOK : Prop := ∀ t ≤ T, ∀ i, c.scale (Zz i (5 * t)) = 1 / Real.sqrt (Zz i (5 * t) + c.εNorm)

/-- The network's program has the executed scale at every width and weight. -/
lemma scaleOK_ofNet (c : NormAdam.Cfg) : ScaleOK c T Ws := fun t _ i =>
  NormNet.sN_of_nonneg _ (aZ_mu_nonneg c T Ws i t)

end Scale

/-! ### T executed Adam steps -/

section Run

variable (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws
local notation "Sx" => run c.toCfg (init c T Ws)

/-- The scaled gradient histories of U_i0, v_i and W_ij. -/
abbrev gUh (i : Fin n) (r : ℕ) : ℝ := c.dact (h1 c (Aa i) (Zz i) r) * dA c (Aa i) (Zz i) r
abbrev gVh (i : Fin n) (r : ℕ) : ℝ := gV c (Aa i) (Zz i) r
abbrev pWh (i j : Fin n) (r : ℕ) : ℝ := dd c (Aa i) (Zz i) r * x1 c (Aa j) (Zz j) r
abbrev gGh (i : Fin n) (r : ℕ) : ℝ := gG c (Aa i) (Zz i) r

/-- The invariant after t executed steps. -/
def Inv (t : ℕ) : Prop :=
  (∀ i, (Sx t).U i 0 = h1 c (Aa i) (Zz i) t) ∧
  (∀ i, (Sx t).v i = vv c (Aa i) (Zz i) t) ∧
  (∀ i, (Sx t).g i = gm c (Aa i) (Zz i) t) ∧
  (∀ (x : Fin n → ℝ) i, (∑ j, (Sx t).W i j * x j) * (1 / Real.sqrt n)
      = (∑ j, blk Ws 0 i j * x j) * (1 / Real.sqrt n)
        - c.η * ((∑ j, (∑ s : Fin t, qW c Aa Zz i j s) * x j) / n)) ∧
  (∀ (y : Fin n → ℝ) j, (∑ l, y l * (Sx t).W l j) * (1 / Real.sqrt n)
      = (∑ l, y l * blk Ws 0 l j) * (1 / Real.sqrt n)
        - c.η * ((∑ l, (∑ s : Fin t, qW c Aa Zz l j s) * y l) / n))

variable {c T Ws}

lemma inv_h1 {t : ℕ} (hI : Inv c T Ws t) (i : Fin n) : netH1 (Sx t).U x0 i = h1 c (Aa i) (Zz i) t := by
  rw [netH1_apply, Fin.sum_univ_two]
  simp [hI.1 i]

lemma inv_aa {t : ℕ} (hI : Inv c T Ws t) (i : Fin n) : NormAdam.actN c.toCfg (Sx t) i = aa c (Aa i) (Zz i) t := by
  unfold NormAdam.actN NormNet.netAN aa
  rw [inv_h1 hI i]

lemma inv_mu {t : ℕ} (hI : Inv c T Ws t) (i : Fin n) :
    Ops.meanSquare n (NormAdam.actN c.toCfg (Sx t)) = Zz i (5 * t) := by
  rw [Ops.meanSquare_eq, aZ_mu c T Ws i t]
  simp_rw [inv_aa hI]

lemma sqrt_n_pos (i : Fin n) : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 (Fin.pos i))
lemma n_pos (i : Fin n) : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)

variable (hs : ScaleOK c T Ws)
include hs

lemma inv_rms {t : ℕ} (ht : t ≤ T) (hI : Inv c T Ws t) (j : Fin n) :
    Ops.rmsnorm c.εNorm (NormAdam.actN c.toCfg (Sx t)) j = aa c (Aa j) (Zz j) t * sc c (Zz j) t := by
  rw [Ops.rmsnorm_apply, inv_mu hI j, inv_aa hI j]
  unfold sc
  rw [hs t ht j]
  ring

lemma inv_x1 {t : ℕ} (ht : t ≤ T) (hI : Inv c T Ws t) (j : Fin n) :
    NormAdam.x1N c.toCfg (Sx t) j = x1 c (Aa j) (Zz j) t := by
  have h := inv_rms hs ht hI j
  rw [Ops.rmsnorm_apply] at h
  rw [NormAdam.x1N, NormNet.netX1, Ops.rmsnormGain_apply, h, hI.2.2.1 j]
  unfold x1
  ring

lemma inv_h2 {t : ℕ} (ht : t ≤ T) (hI : Inv c T Ws t) (i : Fin n) :
    NormAdam.h2N c.toCfg (Sx t) i = h2 c (Aa i) (Zz i) t := by
  rw [NormAdam.h2N, NormNet.netH2N_apply]
  simp_rw [inv_x1 hs ht hI]
  rw [hI.2.2.2.1 _ i, h2, aZ_fwd c T Ws i t, aA_fI c T Ws ht i]
  simp only [AdamMlp.mCarry_adam]

lemma inv_out {t : ℕ} (ht : t ≤ T) (hI : Inv c T Ws t) :
    NormAdam.outN c.toCfg (Sx t) = (∑ l, vv c (Aa l) (Zz l) t * c.act (h2 c (Aa l) (Zz l) t)) / n := by
  rw [NormAdam.outN, NormNet.netOutN_apply, mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [hI.2.1 i, inv_h2 hs ht hI i]

lemma inv_delta2 {t : ℕ} (ht : t ≤ T) (hI : Inv c T Ws t) (i : Fin n) :
    NormAdam.delta2N c.toCfg (Sx t) i = dd c (Aa i) (Zz i) t := by
  unfold NormAdam.delta2N NormNet.netDelta2N dd
  simp only [inv_out hs ht hI, hI.2.1 i, inv_h2 hs ht hI i]
  rw [← aZ_out c T Ws i t]

lemma inv_dx1 {t : ℕ} (ht : t < T) (hI : Inv c T Ws t) (j : Fin n) :
    NormAdam.dx1N c.toCfg (Sx t) j = dx c (Aa j) (Zz j) t := by
  rw [NormAdam.dx1N, NormNet.netDx1N_apply]
  simp_rw [inv_delta2 hs ht.le hI]
  rw [hI.2.2.2.2 _ j, ← aA_bI c T Ws ht j, dx, aZ_bwd c T Ws j t]
  simp only [AdamMlp.mCarry_adam]

lemma inv_dA {t : ℕ} (ht : t < T) (hI : Inv c T Ws t) (i : Fin n) :
    NormAdam.dAN c.toCfg (Sx t) i = dA c (Aa i) (Zz i) t :=
  dAN_eq_dA _ (inv_aa hI) (inv_mu hI) hI.2.2.1 (inv_dx1 hs ht hI) (fun i => (aZ_tau c T Ws i t).symm) i
    (hs t ht.le i)

omit hs in
/-- The actual gradients agree with the program histories at this step. -/
def GradAt (t : ℕ) : Prop :=
  (∀ i, NormAdam.gradU c.toCfg (Sx t) i 0 = gUh c T Ws i t / n) ∧
  (∀ i, NormAdam.gradV c.toCfg (Sx t) i = gVh c T Ws i t / n) ∧
  (∀ i j, NormAdam.gradW c.toCfg (Sx t) i j = pWh c T Ws i j t / (n * Real.sqrt n)) ∧
  (∀ i, NormAdam.gradG c.toCfg (Sx t) i = gGh c T Ws i t / n)

lemma gradients {t : ℕ} (ht : t < T) (hI : Inv c T Ws t) : GradAt (c := c) (T := T) (Ws := Ws) t := by
  have hgU : ∀ i, NormAdam.gradU c.toCfg (Sx t) i 0 = gUh c T Ws i t / n := by
    intro i
    simp only [NormAdam.gradU, NormNet.netGradUN, inv_dA hs ht hI i, inv_h1 hI i]
    simp
    ring
  have hgV : ∀ i, NormAdam.gradV c.toCfg (Sx t) i = gVh c T Ws i t / n := by
    intro i
    simp only [NormAdam.gradV, NormNet.netGradVN, inv_out hs ht.le hI, inv_h2 hs ht.le hI i, gVh, gV]
    rw [← aZ_out c T Ws i t]
    ring
  have hgW : ∀ i j, NormAdam.gradW c.toCfg (Sx t) i j = pWh c T Ws i j t / (n * Real.sqrt n) := by
    intro i j
    simp only [NormAdam.gradW, NormNet.netGradWN, inv_delta2 hs ht.le hI i, inv_x1 hs ht.le hI j, pWh]
    field_simp
  have hgG : ∀ i, NormAdam.gradG c.toCfg (Sx t) i = gGh c T Ws i t / n := by
    intro i
    simp only [NormAdam.gradG, NormNet.netGradGN, inv_dx1 hs ht hI i, inv_rms hs ht.le hI i, gGh, gG]
    ring
  exact ⟨hgU, hgV, hgW, hgG⟩

omit hs in
private theorem inv_of_grad {t : ℕ} (h : ∀ r < t, GradAt (c := c) (T := T) (Ws := Ws) r) : Inv c T Ws t := by
  have hW : ∀ i j, (Sx t).W i j = blk Ws 0 i j - c.η / Real.sqrt n * ∑ s : Fin t, qW c Aa Zz i j s := by
    intro i j
    exact AdamMlp.entryWeight c.adam (c.η / Real.sqrt n) (mul_pos (n_pos i) (sqrt_n_pos i))
      (fun r => (Sx r).W i j) (fun r => (Sx r).mW i j) (fun r => (Sx r).wW i j)
      (fun r => NormAdam.gradW c.toCfg (Sx r) i j) (fun r => pWh c T Ws i j r)
      rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun r hr => (h r hr).2.2.1 i j)
  refine ⟨fun i => ?_, fun i => ?_, fun i => ?_, act_of_entry c.η hW, actT_of_entry c.η hW⟩
  · rw [h1_eq_Uf, AdamMlp.Uf]
    exact AdamMlp.entryWeight c.adam c.η (n_pos i)
      (fun r => (Sx r).U i 0) (fun r => (Sx r).mU i 0) (fun r => (Sx r).wU i 0)
      (fun r => NormAdam.gradU c.toCfg (Sx r) i 0) (fun r => gUh c T Ws i r)
      rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun r hr => (h r hr).1 i)
  · unfold vv
    exact AdamMlp.entryWeight c.adam c.η (n_pos i)
      (fun r => (Sx r).v i) (fun r => (Sx r).mv i) (fun r => (Sx r).wv i)
      (fun r => NormAdam.gradV c.toCfg (Sx r) i) (fun r => gVh c T Ws i r)
      rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun r hr => (h r hr).2.1 i)
  · rw [gm_eq_Uf, AdamMlp.Uf]
    exact AdamMlp.entryWeight c.adam c.ηG (n_pos i)
      (fun r => (Sx r).g i) (fun r => (Sx r).mg i) (fun r => (Sx r).wg i)
      (fun r => NormAdam.gradG c.toCfg (Sx r) i) (fun r => gGh c T Ws i r)
      rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun r hr => (h r hr).2.2.2 i)

theorem inv_all : ∀ t ≤ T, Inv c T Ws t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro ht
    exact inv_of_grad (fun r hr => gradients hs (hr.trans_le ht) (ih r hr (hr.le.trans ht)))

/-- **T executed Adam steps of the normalised network are the executed program.** After t ≤ T steps: the first
    layer is h1_t, the RMS moment is the event μ_t, the gain is g_t, the normalised activation is x1_t, the second
    layer h2_t, the readout weights v_t, the output the event f_t, the backprop signal at h2 is δh2_t, and (t < T)
    the signal at x1 is δx1_t and the executed RMS backward is dA_t, all read from the rows and events of `Xexec`,
    for a program whose scale is the executed one at its moments (`ScaleOK`; the network's always,
    `scaleOK_ofNet`). -/
theorem run_identity {t : ℕ} (ht : t ≤ T) :
    NormAdam.outN c.toCfg (Sx t) = (∑ l, vv c (Aa l) (Zz l) t * c.act (h2 c (Aa l) (Zz l) t)) / n ∧
      (∀ i, netH1 (Sx t).U x0 i = h1 c (Aa i) (Zz i) t) ∧
      (∀ i, Ops.meanSquare n (NormAdam.actN c.toCfg (Sx t)) = Zz i (5 * t)) ∧
      (∀ i, (Sx t).g i = gm c (Aa i) (Zz i) t) ∧
      (∀ i, NormAdam.x1N c.toCfg (Sx t) i = x1 c (Aa i) (Zz i) t) ∧
      (∀ i, NormAdam.h2N c.toCfg (Sx t) i = h2 c (Aa i) (Zz i) t) ∧
      (∀ i, (Sx t).v i = vv c (Aa i) (Zz i) t) ∧
      (∀ i, NormAdam.delta2N c.toCfg (Sx t) i = dd c (Aa i) (Zz i) t) ∧
      (t < T → ∀ i, NormAdam.dx1N c.toCfg (Sx t) i = dx c (Aa i) (Zz i) t ∧
        NormAdam.dAN c.toCfg (Sx t) i = dA c (Aa i) (Zz i) t) := by
  have hI := inv_all hs t ht
  exact ⟨inv_out hs ht hI, inv_h1 hI, inv_mu hI, hI.2.2.1, inv_x1 hs ht hI, inv_h2 hs ht hI, hI.2.1,
    inv_delta2 hs ht hI, fun h i => ⟨inv_dx1 hs h hI i, inv_dA hs h hI i⟩⟩

end Run

end TensorEngine.Programs.NormAdamExec
