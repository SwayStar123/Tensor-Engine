/- The executed Adam run of the normalised MLP IS the executed program (exact, every width, every weight value).

   From `init` (U = [g0, 0], W = W_0, v = g1, moments 0), after t ≤ T executed Adam steps (`NormAdam.run`):
     W_t x/√n = W_0 x/√n − η (1/n) Σ_j (Σ_(s<t) qW_ij(s)) x_j          (and its transpose),
   every Adam moment is the EMA of its (scaled) gradient history, and the first layer, the RMS moment, the gain, the
   normalised activation, the second layer, the output and the backprop rows are the row functions of the program
   `Xexec` (`run_identity`), for any program whose scale is the executed one at its moments (`ScaleOK`). The
   program's G-vars are the executed ops on these inputs (`aA_col`). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.NormAdam.Backward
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

variable (c : Cfg) (t : ℕ) (u z : ℕ → ℝ)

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

variable (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws

/-- The input of instruction k ≤ K T, computed from the stage-k array, is phiRow read from the full rows and
    events. -/
lemma xin_Xexec {k : ℕ} (hk : k ≤ K T) (j : Fin n) :
    GenX.xin (Xexec c) (GenX.gvarsT (aMat T) aTr (Xexec c) n k Ws) k j = phiRow c k (Aa j) (Zz j) := by
  have hres := gvarsT_restrict (aMat T) aTr (Xexec c) Ws hk
  have hrow : ∀ i b, b < k → eg (GenX.gvarsT (aMat T) aTr (Xexec c) n k Ws i) b = Aa i b := by
    intro i b hb
    rw [← hres]
    simp only [eg, dite_eq_left hb, dite_eq_left (lt_of_lt_of_le hb hk)]
    rfl
  unfold GenX.xin
  rw [dite_eq_left le_rfl]
  show phiRow c k (eg _) (fun e => execZ c (fun i => eg _) e j) = _
  refine phiRow_congr k _ _ _ _ (fun b hb => ?_) (fun e he => ?_)
  · exact hrow j b hb
  · show execZ c (fun i => eg (GenX.gvarsT (aMat T) aTr (Xexec c) n k Ws i)) e j = execZ c Aa e j
    rw [execZ_congr _ _ e fun i b hb => hrow i b (by omega)]

lemma aA_col {k : ℕ} (hk : k < K T) (i : Fin n) :
    Aa i k = (if aTr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat T k)) (fun j => phiRow c k (Aa j) (Zz j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat T k)) (fun j => phiRow c k (Aa j) (Zz j))) i := by
  show eg (GenX.gvarsT (aMat T) aTr (Xexec c) n (K T) Ws i) k = _
  simp only [eg, dite_eq_left hk]
  rw [gvarsT_col (aMat T) aTr (Xexec c) Ws hk i]
  have hx : GenX.xin (Xexec c) (GenX.gvarsT (aMat T) aTr (Xexec c) n k Ws) k = fun j => phiRow c k (Aa j) (Zz j) :=
    funext (xin_Xexec c T Ws hk.le)
  rw [hx]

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
    Zz i (5 * t + 1) = (∑ j, (∑ s : Fin t, qW c Aa Zz i j s) * x1 c (Aa j) (Zz j) t) / n := by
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
    Zz j (5 * t + 3) = (∑ l, (∑ s : Fin t, qW c Aa Zz l j s) * dd c (Aa l) (Zz l) t) / n := by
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

end Prog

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
        - c.η * ((∑ l, (∑ s : Fin t, qW c Aa Zz l j s) * y l) / n)) ∧
  (∀ i, (Sx t).mU i 0 = AdamMlp.ema c.β₁ (fun r : Fin t => gUh c T Ws i r) / n ∧
    (Sx t).wU i 0 = AdamMlp.ema c.β₂ (fun r : Fin t => gUh c T Ws i r * gUh c T Ws i r) / n ^ 2) ∧
  (∀ i j, (Sx t).mW i j = AdamMlp.ema c.β₁ (fun r : Fin t => pWh c T Ws i j r) / (n * Real.sqrt n) ∧
    (Sx t).wW i j = AdamMlp.ema c.β₂ (fun r : Fin t => pWh c T Ws i j r * pWh c T Ws i j r)
      / (n * Real.sqrt n) ^ 2) ∧
  (∀ i, (Sx t).mv i = AdamMlp.ema c.β₁ (fun r : Fin t => gVh c T Ws i r) / n ∧
    (Sx t).wv i = AdamMlp.ema c.β₂ (fun r : Fin t => gVh c T Ws i r * gVh c T Ws i r) / n ^ 2) ∧
  (∀ i, (Sx t).mg i = AdamMlp.ema c.β₁ (fun r : Fin t => gGh c T Ws i r) / n ∧
    (Sx t).wg i = AdamMlp.ema c.β₂ (fun r : Fin t => gGh c T Ws i r * gGh c T Ws i r) / n ^ 2)

lemma inv_zero : Inv c T Ws 0 := by
  refine ⟨fun i => ?_, fun i => ?_, fun i => ?_, fun x i => ?_, fun y j => ?_, fun i => ?_, fun i j => ?_,
    fun i => ?_, fun i => ?_⟩
  · simp [NormAdam.run, init, NormAdam.netState, h1_zero]
  · simp [NormAdam.run, init, NormAdam.netState, vv]
  · simp [NormAdam.run, init, NormAdam.netState, gm_zero]
  · simp [NormAdam.run, init, NormAdam.netState]
  · simp [NormAdam.run, init, NormAdam.netState]
  · simp [NormAdam.run, init, NormAdam.netState, AdamMlp.ema]
  · simp [NormAdam.run, init, NormAdam.netState, AdamMlp.ema]
  · simp [NormAdam.run, init, NormAdam.netState, AdamMlp.ema]
  · simp [NormAdam.run, init, NormAdam.netState, AdamMlp.ema]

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
  rw [hI.2.2.2.2.1 _ j, ← aA_bI c T Ws ht j, dx, aZ_bwd c T Ws j t]

lemma inv_dA {t : ℕ} (ht : t < T) (hI : Inv c T Ws t) (i : Fin n) :
    NormAdam.dAN c.toCfg (Sx t) i = dA c (Aa i) (Zz i) t :=
  dAN_eq_dA _ (inv_aa hI) (inv_mu hI) hI.2.2.1 (inv_dx1 hs ht hI) (fun i => (aZ_tau c T Ws i t).symm) i
    (hs t ht.le i)

/-- One executed step preserves the invariant. -/
theorem inv_succ {t : ℕ} (ht : t < T) (hI : Inv c T Ws t) : Inv c T Ws (t + 1) := by
  obtain ⟨hU, hv, hg, hF, hB, hmU, hmW, hmv, hmg⟩ := hI
  have hI : Inv c T Ws t := ⟨hU, hv, hg, hF, hB, hmU, hmW, hmv, hmg⟩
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
  have mU1 : ∀ i, c.β₁ * (Sx t).mU i 0 + (1 - c.β₁) * NormAdam.gradU c.toCfg (Sx t) i 0
      = AdamMlp.ema c.β₁ (fun r : Fin (t + 1) => gUh c T Ws i r) / n := by
    intro i
    rw [AdamMlp.ema_succ, (hmU i).1, hgU i]
    simp only [Fin.val_castSucc, Fin.val_last]
    ring
  have wU1 : ∀ i, c.β₂ * (Sx t).wU i 0
      + (1 - c.β₂) * (NormAdam.gradU c.toCfg (Sx t) i 0 * NormAdam.gradU c.toCfg (Sx t) i 0)
      = AdamMlp.ema c.β₂ (fun r : Fin (t + 1) => gUh c T Ws i r * gUh c T Ws i r) / n ^ 2 := by
    intro i
    rw [AdamMlp.ema_succ, (hmU i).2, hgU i]
    simp only [Fin.val_castSucc, Fin.val_last]
    ring
  have mv1 : ∀ i, c.β₁ * (Sx t).mv i + (1 - c.β₁) * NormAdam.gradV c.toCfg (Sx t) i
      = AdamMlp.ema c.β₁ (fun r : Fin (t + 1) => gVh c T Ws i r) / n := by
    intro i
    rw [AdamMlp.ema_succ, (hmv i).1, hgV i]
    simp only [Fin.val_castSucc, Fin.val_last]
    ring
  have wv1 : ∀ i, c.β₂ * (Sx t).wv i + (1 - c.β₂) * (NormAdam.gradV c.toCfg (Sx t) i * NormAdam.gradV c.toCfg (Sx t) i)
      = AdamMlp.ema c.β₂ (fun r : Fin (t + 1) => gVh c T Ws i r * gVh c T Ws i r) / n ^ 2 := by
    intro i
    rw [AdamMlp.ema_succ, (hmv i).2, hgV i]
    simp only [Fin.val_castSucc, Fin.val_last]
    ring
  have mg1 : ∀ i, c.β₁ * (Sx t).mg i + (1 - c.β₁) * NormAdam.gradG c.toCfg (Sx t) i
      = AdamMlp.ema c.β₁ (fun r : Fin (t + 1) => gGh c T Ws i r) / n := by
    intro i
    rw [AdamMlp.ema_succ, (hmg i).1, hgG i]
    simp only [Fin.val_castSucc, Fin.val_last]
    ring
  have wg1 : ∀ i, c.β₂ * (Sx t).wg i + (1 - c.β₂) * (NormAdam.gradG c.toCfg (Sx t) i * NormAdam.gradG c.toCfg (Sx t) i)
      = AdamMlp.ema c.β₂ (fun r : Fin (t + 1) => gGh c T Ws i r * gGh c T Ws i r) / n ^ 2 := by
    intro i
    rw [AdamMlp.ema_succ, (hmg i).2, hgG i]
    simp only [Fin.val_castSucc, Fin.val_last]
    ring
  have mW1 : ∀ i j, c.β₁ * (Sx t).mW i j + (1 - c.β₁) * NormAdam.gradW c.toCfg (Sx t) i j
      = AdamMlp.ema c.β₁ (fun r : Fin (t + 1) => pWh c T Ws i j r) / (n * Real.sqrt n) := by
    intro i j
    rw [AdamMlp.ema_succ, (hmW i j).1, hgW i j]
    simp only [Fin.val_castSucc, Fin.val_last]
    ring
  have wW1 : ∀ i j, c.β₂ * (Sx t).wW i j
      + (1 - c.β₂) * (NormAdam.gradW c.toCfg (Sx t) i j * NormAdam.gradW c.toCfg (Sx t) i j)
      = AdamMlp.ema c.β₂ (fun r : Fin (t + 1) => pWh c T Ws i j r * pWh c T Ws i j r) / (n * Real.sqrt n) ^ 2 := by
    intro i j
    rw [AdamMlp.ema_succ, (hmW i j).2, hgW i j]
    simp only [Fin.val_castSucc, Fin.val_last]
    ring
  have hWq : ∀ i j, (Sx (t + 1)).W i j = (Sx t).W i j - c.η / Real.sqrt n * qW c Aa Zz i j t := by
    intro i j
    have hp : 0 < (n : ℝ) * Real.sqrt n := mul_pos (n_pos i) (sqrt_n_pos i)
    show (NormAdam.step c.toCfg (Sx t) t).W i j = _
    rw [NormAdam.step_W, NormAdam.updateW, mW1, wW1, AdamMlp.adamUpd_scale' _ _ _ _ hp]
    rfl
  refine ⟨fun i => ?_, fun i => ?_, fun i => ?_, fun x i => ?_, fun y j => ?_, fun i => ⟨?_, ?_⟩,
    fun i j => ⟨?_, ?_⟩, fun i => ⟨?_, ?_⟩, fun i => ⟨?_, ?_⟩⟩
  · show (NormAdam.step c.toCfg (Sx t) t).U i 0 = _
    rw [NormAdam.step_U, NormAdam.updateU, mU1, wU1, AdamMlp.adamUpd_scale' _ _ _ _ (n_pos i), hU i, h1_succ]
    rfl
  · show (NormAdam.step c.toCfg (Sx t) t).v i = _
    rw [NormAdam.step_v, NormAdam.updateV, mv1, wv1, AdamMlp.adamUpd_scale' _ _ _ _ (n_pos i), hv i]
    unfold vv
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    unfold adS AdamMlp.adS
    simp only [NormAdam.Cfg.adam_β₁, NormAdam.Cfg.adam_β₂, NormAdam.Cfg.adam_ε]
    ring
  · show (NormAdam.step c.toCfg (Sx t) t).g i = _
    rw [NormAdam.step_g, NormAdam.updateG, mg1, wg1, AdamMlp.adamUpd_scale' _ _ _ _ (n_pos i), hg i, gm_succ]
    rfl
  · have hsplit : (∑ j, (Sx (t + 1)).W i j * x j)
        = (∑ j, (Sx t).W i j * x j) - c.η / Real.sqrt n * ∑ j, qW c Aa Zz i j t * x j := by
      simp_rw [hWq, Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [hsplit, sub_mul, hF x i]
    simp only [Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last, add_mul, Finset.sum_add_distrib]
    linear_combination (-(c.η * ∑ j, qW c Aa Zz i j t * x j)) * inv_sqrt_mul_inv_sqrt n
  · have hsplit : (∑ l, y l * (Sx (t + 1)).W l j)
        = (∑ l, y l * (Sx t).W l j) - c.η / Real.sqrt n * ∑ l, qW c Aa Zz l j t * y l := by
      simp_rw [hWq, Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [hsplit, sub_mul, hB y j]
    simp only [Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last, add_mul, Finset.sum_add_distrib]
    linear_combination (-(c.η * ∑ l, qW c Aa Zz l j t * y l)) * inv_sqrt_mul_inv_sqrt n
  · exact mU1 i
  · exact wU1 i
  · exact mW1 i j
  · exact wW1 i j
  · exact mv1 i
  · exact wv1 i
  · exact mg1 i
  · exact wg1 i

theorem inv_all : ∀ t ≤ T, Inv c T Ws t
  | 0, _ => inv_zero c T Ws
  | t + 1, h => inv_succ hs (Nat.lt_of_succ_le h) (inv_all t (Nat.le_of_succ_le h))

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
