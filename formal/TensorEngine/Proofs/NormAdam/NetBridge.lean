/- The NormAdam program of `Construction.lean` (layout: three vector inits, then five slots per step) against the net
   `AsNet.net` with the SAME slot layout: the net's row functions, ideal events, limit rows and consistency are the
   program's, and the limit outer functions `Fstar`, `Gstar` are the net's `Ostar` read at h2 and at d1. -/
import TensorEngine.Proofs.AdamNet.IdealProg
import TensorEngine.Proofs.AdamNet.MatVal
import TensorEngine.Proofs.AdamNet.Unique
import TensorEngine.Proofs.NormAdam.Consistent
import TensorEngine.Proofs.NormAdam.NetDefs

open Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec.AsNet

open AdamNet GenX

variable {c : Cfg} {e : NonSmooth.PExpr 1}

lemma card_tg : Fintype.card Tg = 5 := rfl
lemma card_vc : Fintype.card Vc = 3 := by simp [Vc]

/-- The events of a net row, by the program's event index (slot minus the three vector inits). -/
def zs (z : ℕ → ℝ) : ℕ → ℝ := fun x => z (3 + x)

/-- A net row's events from the program's (0 on the vector inits). -/
def liftZ (z : ℕ → ℝ) : ℕ → ℝ := fun i => if 3 ≤ i then z (i - 3) else 0

lemma zs_liftZ (z : ℕ → ℝ) : zs (liftZ z) = z := funext fun x => by simp [zs, liftZ]

/-- The instruction of the program's event x: x mod 5. -/
def tg5 (x : ℕ) : Tg :=
  if x % 5 = 0 then .mu else if x % 5 = 1 then .h2 else if x % 5 = 2 then .f else if x % 5 = 3 then .d1 else .tau

lemma idx_tg5 (x : ℕ) : (net c e).N.idx (tg5 x) = x % 5 := by
  rw [idx_eq]
  unfold tg5
  split_ifs <;> simp_all [Tg.rk]
  omega

lemma K_eq (T : ℕ) : (net c e).K T = K T := by
  simp only [AdamNet.Net.K, K, card_tg, card_vc]
  ring

lemma slot_eq (a : Tg) (t : ℕ) : (net c e).slot a t = 3 + 5 * t + Tg.rk a := by
  simp only [AdamNet.Net.slot, card_tg, card_vc, idx_eq]
  ring

lemma slot_mu (t : ℕ) : (net c e).slot .mu t = muI t := by simp [slot_eq, Tg.rk, muI]
lemma slot_h2 (t : ℕ) : (net c e).slot .h2 t = fI t := by
  simp [slot_eq, Tg.rk, fI]
  omega
lemma slot_f (t : ℕ) : (net c e).slot .f t = oI t := by
  simp [slot_eq, Tg.rk, oI]
  omega
lemma slot_d1 (t : ℕ) : (net c e).slot .d1 t = bI t := by
  simp [slot_eq, Tg.rk, bI]
  omega
lemma slot_tau (t : ℕ) : (net c e).slot .tau t = tauI t := by
  simp [slot_eq, Tg.rk, tauI]
  omega

lemma vslot_u : (net c e).vslot uP = 0 := by simp [AdamNet.Net.vslot, uP]
lemma vslot_v : (net c e).vslot vP = 1 := by simp [AdamNet.Net.vslot, vP]

lemma ins_mu : (net c e).ins .mu = .mom (A1 c) (A1 c) := rfl
lemma ins_h2 : (net c e).ins .h2 = .fwd () (X1 c) := rfl
lemma ins_f : (net c e).ins .f = .mom (.vpar vP) (.lip c.act (.row .h2)) := rfl
lemma ins_d1 : (net c e).ins .d1 = .bwd () (DD c e) := rfl
lemma ins_tau : (net c e).ins .tau = .mom GD (A1 c) := rfl

variable (u z : ℕ → ℝ) (t : ℕ)

lemma fbR_h2 : (net c e).fbR u z t .h2 = h2 c u (zs z) t := by
  simp only [AdamNet.Net.fbR, ins_h2, slot_h2, h2, zs]
  show _ - c.η * _ = _
  rw [show 3 + (5 * t + 1) = fI t by unfold fI; omega]

lemma fbR_d1 : (net c e).fbR u z t .d1 = dx c u (zs z) t := by
  simp only [AdamNet.Net.fbR, ins_d1, slot_d1, dx, zs]
  show _ - c.η * _ = _
  rw [show 3 + (5 * t + 3) = bI t by unfold bI; omega]

lemma momR_mu : (net c e).momR z t .mu = zs z (5 * t) := by
  simp only [AdamNet.Net.momR, ins_mu, slot_mu, zs, muI]

lemma momR_f : (net c e).momR z t .f = zs z (5 * t + 2) := by
  simp only [AdamNet.Net.momR, ins_f, slot_f, zs, oI]
  rw [show 3 + (5 * t + 2) = 5 + 5 * t by omega]

lemma momR_tau : (net c e).momR z t .tau = zs z (5 * t + 4) := by
  simp only [AdamNet.Net.momR, ins_tau, slot_tau, zs, tauI]
  rw [show 3 + (5 * t + 4) = 7 + 5 * t by omega]

lemma initR_u : (net c e).initR u uP = u 0 := by
  have : (net c e).vinit uP = none := by simp [net, uP_ne_gP]
  simp [AdamNet.Net.initR, this, vslot_u]

lemma initR_v : (net c e).initR u vP = u 1 := by
  have : (net c e).vinit vP = none := by simp [net, vP_ne_gP]
  simp [AdamNet.Net.initR, this, vslot_v]

lemma initR_g : (net c e).initR u gP = c.γ := by simp [AdamNet.Net.initR, net]

lemma accUpd_eq (w : Vc) (g : ℕ → ℝ) :
    accUpd ((net c e).acfg ((net c e).veps w)) t g = AdamMlp.Uf c.adam t (fun r => g r) := rfl

/-! ### Rows -/

lemma reR_row_h2 : (net c e).reR u z t (.row .h2) = h2 c u (zs z) t := by
  simp only [AdamNet.Net.reR, AdamNet.Net.ev, RE.eval, AdamNet.Net.rowVal_of_fwd (ins_h2 (c := c) (e := e))]
  exact fbR_h2 u z t

lemma reR_row_d1 : (net c e).reR u z t (.row .d1) = dx c u (zs z) t := by
  simp only [AdamNet.Net.reR, AdamNet.Net.ev, RE.eval, AdamNet.Net.rowVal_of_bwd (ins_d1 (c := c) (e := e))]
  exact fbR_d1 u z t

lemma reR_vpar (w : Vc) : (net c e).reR u z t (.vpar w) = (net c e).vparR u z w t := rfl

lemma reR_lip (g : ℝ → ℝ) (a : RE Tg Vc) : (net c e).reR u z t (.lip g a) = g ((net c e).reR u z t a) := rfl

lemma reR_sum {k : ℕ} (es : Fin k → RE Tg Vc) : (net c e).reR u z t (.sum es) = ∑ i, (net c e).reR u z t (es i) := rfl

lemma reR_cst (r : ℝ) : (net c e).reR u z t (.cst r) = r := rfl

lemma reR_vmul (w : Vc) (a : RE Tg Vc) :
    (net c e).reR u z t (.vmul w a) = (net c e).vparR u z w t * (net c e).reR u z t a := rfl

lemma reR_bmul (p : NonSmooth.PExpr 1) (a a' : RE Tg Vc) :
    (net c e).reR u z t (.bmul p a a') = p.eval ![(net c e).reR u z t a] * (net c e).reR u z t a' := rfl

lemma reR_scl {k : ℕ} (σ : (Fin k → ℝ) → ℝ) (ms : Fin k → Tg) (a : RE Tg Vc) :
    (net c e).reR u z t (.scl σ ms a) = σ (fun j => (net c e).momR z t (ms j)) * (net c e).reR u z t a := rfl

lemma reR_SC (a : RE Tg Vc) :
    (net c e).reR u z t (SC c a) = c.scale (zs z (5 * t)) * (net c e).reR u z t a := by
  rw [SC, reR_scl, momR_mu]

lemma vOuterR_v : (net c e).vOuterR u z vP t = gV c u (zs z) t := by
  rw [AdamNet.Net.vOuterR, vgrad_v, Fin.sum_univ_one]
  simp only [reR_scl, reR_lip, reR_cst, momR_f, reR_row_h2, gV]
  ring

lemma vlr_u : (net c e).vlr uP = c.η := by simp [net, uP_ne_gP]
lemma vlr_v : (net c e).vlr vP = c.η := by simp [net, vP_ne_gP]
lemma vlr_g : (net c e).vlr gP = c.ηG := by simp [net]

/-- The vector parameters at step t read the G-vars below `muI t` and the events below 5t. -/
lemma vparR_congr_lt {u u' z z' : ℕ → ℝ} (hu : ∀ i < muI t, u i = u' i) (hz : ∀ x < 5 * t, z x = z' x) (w : Vc) :
    (net c e).vparR u (liftZ z) w t = (net c e).vparR u' (liftZ z') w t :=
  AdamNet.Net.vparR_congr hu (fun i hi => by
      unfold liftZ
      split_ifs
      · exact hz _ (by unfold muI at hi; omega)
      · rfl)
    (fun w => (AdamNet.Net.vslot_lt_slot w .mu t).trans_eq (slot_mu t)) w t
    fun b r hr => (AdamNet.Net.slot_lt_slot_step hr .mu b).trans_eq (slot_mu t)

lemma vparR_v : (net c e).vparR u z vP t = vv c u (zs z) t := by
  rw [AdamNet.Net.vparR_eq, initR_v, vlr_v, accUpd_eq t vP, vv]
  refine congrArg (fun x => u 1 - c.η * x) (Finset.sum_congr rfl fun s _ => ?_)
  exact congrArg (adS c) (funext fun r => vOuterR_v u z r)

/-- The trained first layer and gain rows: h1 and gm of the program. -/
lemma vparR_ug (he : ∀ x, e.eval ![x] = c.dact x) :
    ∀ t, (net c e).vparR u z uP t = h1 c u (zs z) t ∧ (net c e).vparR u z gP t = gm c u (zs z) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have hA (r : ℕ) (hr : r < t) : (net c e).reR u z r (A1 c) = aa c u (zs z) r := by
    rw [A1, reR_lip, reR_vpar, (ih r hr).1]
    rfl
  have hGD (r : ℕ) (hr : r < t) : (net c e).reR u z r GD = gm c u (zs z) r * dx c u (zs z) r := by
    rw [GD, reR_vmul, reR_row_d1, (ih r hr).2]
  have hDA (r : ℕ) (hr : r < t) : (net c e).reR u z r (DA c) = dA c u (zs z) r := by
    rw [DA, reR_sum, Fin.sum_univ_two]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, reR_SC, hGD r hr, reR_scl, momR_mu, momR_tau, hA r hr, dA, sc]
    ring
  refine ⟨?_, ?_⟩
  · rw [AdamNet.Net.vparR_eq, initR_u, vlr_u, accUpd_eq t uP, h1_eq_Uf]
    refine congrArg (fun x => u 0 - c.η * x) (Finset.sum_congr rfl fun s _ => ?_)
    refine congrArg (adS c) (funext fun r => ?_)
    have hr : (r : ℕ) < t := by
      have := s.isLt
      have := r.isLt
      omega
    show (net c e).vOuterR u z uP r = _
    rw [AdamNet.Net.vOuterR, vgrad_u, Fin.sum_univ_one]
    simp only [reR_bmul, reR_cst, reR_vpar, hDA r hr, (ih r hr).1, he]
    ring
  · rw [AdamNet.Net.vparR_eq, initR_g, vlr_g, accUpd_eq t gP, gm_eq_Uf]
    refine congrArg (fun x => c.γ - c.ηG * x) (Finset.sum_congr rfl fun s _ => ?_)
    refine congrArg (adS c) (funext fun r => ?_)
    have hr : (r : ℕ) < t := by
      have := s.isLt
      have := r.isLt
      omega
    show (net c e).vOuterR u z gP r = _
    rw [AdamNet.Net.vOuterR, vgrad_g, Fin.sum_univ_one]
    simp only [reR_SC, reR_row_d1, hA r hr, gG, aa, sc]
    ring

lemma reR_A1 (he : ∀ x, e.eval ![x] = c.dact x) (r : ℕ) : (net c e).reR u z r (A1 c) = aa c u (zs z) r := by
  rw [A1, reR_lip, reR_vpar, (vparR_ug u z he r).1]
  rfl

lemma reR_X1 (he : ∀ x, e.eval ![x] = c.dact x) (r : ℕ) : (net c e).reR u z r (X1 c) = x1 c u (zs z) r := by
  rw [X1, reR_vmul, reR_SC, reR_A1 u z he, (vparR_ug u z he r).2]
  simp only [x1, sc, zs]
  ring

lemma reR_DA (he : ∀ x, e.eval ![x] = c.dact x) (r : ℕ) : (net c e).reR u z r (DA c) = dA c u (zs z) r := by
  rw [DA, reR_sum, Fin.sum_univ_two]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, reR_SC, GD, reR_vmul, reR_row_d1, (vparR_ug u z he r).2,
    reR_scl, momR_mu, momR_tau, reR_A1 u z he, dA, sc]
  ring

lemma reR_DD (he : ∀ x, e.eval ![x] = c.dact x) (r : ℕ) : (net c e).reR u z r (DD c e) = dd c u (zs z) r := by
  simp only [DD, reR_bmul, reR_scl, reR_vpar, reR_row_h2, momR_f, he, dd, vparR_v]
  ring

/-! ### The ideal inputs and moments are the program's -/

lemma tg5_0 {x : ℕ} (h : x % 5 = 0) : tg5 x = .mu := by simp [tg5, h]
lemma tg5_1 {x : ℕ} (h : x % 5 = 1) : tg5 x = .h2 := by simp [tg5, h]
lemma tg5_2 {x : ℕ} (h : x % 5 = 2) : tg5 x = .f := by simp [tg5, h]
lemma tg5_3 {x : ℕ} (h : x % 5 = 3) : tg5 x = .d1 := by simp [tg5, h]
lemma tg5_4 {x : ℕ} (h : x % 5 = 4) : tg5 x = .tau := by simp [tg5, h]

lemma lab_eq (x : ℕ) : (net c e).lab (3 + x) = some (tg5 x, x / 5) := by
  have h : (net c e).N.lab (x % 5) = some (tg5 x) := by
    rw [← idx_tg5 (c := c) (e := e)]
    exact AttnNet.Numbering.lab_idx _ _
  simp only [AdamNet.Net.lab, card_tg, card_vc, le_add_iff_nonneg_right, zero_le, ite_true,
    Nat.add_sub_cancel_left, h, Option.map_some]

lemma lab_lt {j : ℕ} (h : j < 3) : (net c e).lab j = none := by
  simp [AdamNet.Net.lab, not_le.2 h]

variable (he : ∀ x, e.eval ![x] = c.dact x)
include he

lemma phiR_eq (j : ℕ) : (net c e).phiR u z j = phiRow c j u (zs z) := by
  by_cases hj : j < 3
  · simp [AdamNet.Net.phiR, lab_lt hj, phiRow, not_le.2 hj]
  obtain ⟨x, rfl⟩ : ∃ x, j = 3 + x := ⟨j - 3, by omega⟩
  have h5 : x % 5 = 0 ∨ x % 5 = 1 ∨ x % 5 = 2 ∨ x % 5 = 3 ∨ x % 5 = 4 := by omega
  simp only [AdamNet.Net.phiR, lab_eq, phiRow, Nat.add_sub_cancel_left]
  rcases h5 with h | h | h | h | h
  · rw [tg5_0 h]
    simp [ins_mu, h]
  · rw [tg5_1 h]
    simp [ins_h2, h, reR_X1 u z he]
  · rw [tg5_2 h]
    simp [ins_f, h]
  · rw [tg5_3 h]
    simp [ins_d1, h, reR_DD u z he]
  · rw [tg5_4 h]
    simp [ins_tau, h]

omit he in
lemma psiR_eq (he : ∀ x, e.eval ![x] = c.dact x) (j : ℕ) : (net c e).psiR u z j = psiRow c j u (zs z) := by
  by_cases hj : j < 3
  · simp [AdamNet.Net.psiR, lab_lt hj, psiRow, not_le.2 hj]
  obtain ⟨x, rfl⟩ : ∃ x, j = 3 + x := ⟨j - 3, by omega⟩
  have h5 : x % 5 = 0 ∨ x % 5 = 1 ∨ x % 5 = 2 ∨ x % 5 = 3 ∨ x % 5 = 4 := by omega
  simp only [AdamNet.Net.psiR, lab_eq, psiRow, Nat.add_sub_cancel_left]
  rcases h5 with h | h | h | h | h
  · rw [tg5_0 h]
    simp [ins_mu, h, reR_A1 u z he, sq]
  · rw [tg5_1 h]
    simp [ins_h2, h]
  · rw [tg5_2 h]
    simp [ins_f, h, reR_lip, reR_row_h2, reR_vpar, vparR_v]
  · rw [tg5_3 h]
    simp [ins_d1, h]
  · rw [tg5_4 h]
    simp [ins_tau, h, GD, reR_vmul, reR_row_d1, reR_A1 u z he, (vparR_ug u z he _).2]

/-! ### The ideal events -/

omit he in
lemma oP_eq : (net c e).oP () = 1 := rfl

/-- The own factors of a use, as a history of the program. -/
def own {t : ℕ} (x : Fin (t * (net c e).oP ()) → ℝ) : Fin t → ℝ := fun r => x ⟨r, by
  rw [oP_eq, Nat.mul_one]
  exact r.isLt⟩

/-- A history of the program as own factors. -/
def ext {t : ℕ} (a : Fin t → ℝ) : Fin (t * (net c e).oP ()) → ℝ := fun i => a ⟨i, lt_of_lt_of_eq i.isLt (by
  rw [oP_eq, Nat.mul_one])⟩

/-- The net's outer functions of a pair: Fs on h2, Gs on d1. -/
def ofPair (Fs Gs : OuterFns) : (net c e).OuterFns := fun a _ t x =>
  match a with
  | .h2 => Fs t (own x)
  | .d1 => Gs t (own x)
  | _ => 0

lemma ownRow_fwd (e₀ : RE Tg Vc) : own ((net c e).ownRow () false e₀ t u z) = fun r : Fin t => dd c u (zs z) r := by
  funext r
  simp only [own, AdamNet.Net.ownRow, AdamNet.Net.oRow_own, Bool.not_false, ite_true]
  refine (reR_DD u z he _).trans ?_
  simp [finProdFinEquiv_symm_apply, Fin.divNat]
  rw [oP_eq, Nat.div_one]

lemma ownRow_bwd (e₀ : RE Tg Vc) : own ((net c e).ownRow () true e₀ t u z) = fun r : Fin t => x1 c u (zs z) r := by
  funext r
  simp only [own, AdamNet.Net.ownRow, AdamNet.Net.oRow_own, Bool.not_true, Bool.false_eq_true, ite_false]
  refine (reR_X1 u z he _).trans ?_
  simp [finProdFinEquiv_symm_apply, Fin.divNat]
  rw [oP_eq, Nat.div_one]

lemma evIdeal_eq (Fs Gs : OuterFns) (m : ℕ → ℝ) (x : ℕ) :
    (net c e).evIdeal (ofPair Fs Gs) u m z (3 + x) = evIdeal c Fs Gs u m (zs z) x := by
  have h5 : x % 5 = 0 ∨ x % 5 = 1 ∨ x % 5 = 2 ∨ x % 5 = 3 ∨ x % 5 = 4 := by omega
  simp only [AdamNet.Net.evIdeal, lab_eq, evIdeal]
  rcases h5 with h | h | h | h | h
  · rw [tg5_0 h, ins_mu]
    simp [h, muI]
    congr 1
    omega
  · rw [tg5_1 h, ins_h2]
    simp [h, ofPair, ownRow_fwd u z _ he]
  · rw [tg5_2 h, ins_f]
    simp [h, oI]
    congr 1
    omega
  · rw [tg5_3 h, ins_d1]
    simp [h, ofPair, ownRow_bwd u z _ he]
  · rw [tg5_4 h, ins_tau]
    simp [h, tauI]
    congr 1
    omega

lemma idealZ_ab (Fs Gs : OuterFns) (u m : ℕ → ℝ) (x : ℕ) :
    (net c e).idealZ (ofPair Fs Gs) u m (3 + x) = idealZ c Fs Gs u m x :=
  AdamNet.Net.idealZ_shift (fun _ => lab_lt) (fun u m z x => evIdeal_eq u z he Fs Gs m x) (idealZ_unfold c Fs Gs) u m x

lemma idealPhi_ab (Fs Gs : OuterFns) (k : ℕ) :
    (net c e).idealPhi (ofPair Fs Gs) k = idealPhi c Fs Gs k := by
  funext m u
  simp only [AdamNet.Net.idealPhi, idealPhi, phiR_eq _ _ he]
  congr 1
  exact funext (idealZ_ab he _ _ _ _)

lemma idealPsi_ab (Fs Gs : OuterFns) (k : ℕ) :
    (net c e).idealPsi (ofPair Fs Gs) k = idealPsi c Fs Gs k := by
  funext m u
  simp only [AdamNet.Net.idealPsi, idealPsi, psiR_eq _ _ he]
  congr 1
  exact funext (idealZ_ab he _ _ _ _)

/-! ### The ideal program's matrices -/

omit he in
lemma pTr_eq : (net c e).pTr = aTr := by
  funext j
  by_cases hj : j < 3
  · simp [AdamNet.Net.pTr, aTr, lab_lt hj, not_le.2 hj]
  obtain ⟨x, rfl⟩ : ∃ x, j = 3 + x := ⟨j - 3, by omega⟩
  have h5 : x % 5 = 0 ∨ x % 5 = 1 ∨ x % 5 = 2 ∨ x % 5 = 3 ∨ x % 5 = 4 := by omega
  simp only [AdamNet.Net.pTr, lab_eq, aTr, Nat.add_sub_cancel_left]
  rcases h5 with h | h | h | h | h
  · rw [tg5_0 h, ins_mu]
    simp [h]
  · rw [tg5_1 h, ins_h2]
    simp [h]
  · rw [tg5_2 h, ins_f]
    simp [h]
  · rw [tg5_3 h, ins_d1]
    simp [h]
  · rw [tg5_4 h, ins_tau]
    simp [h]

omit he in
lemma pMat_val (T : ℕ) {j : ℕ} (hj : j < K T) : ((net c e).pMat T j : ℕ) = (aMat T j : ℕ) := by
  have hK := K_eq (c := c) (e := e) T
  by_cases hd : j < 3
  · have hw : ¬ IsW j := by
      unfold IsW
      omega
    simp [AdamNet.Net.pMat, lab_lt hd, AdamNet.Net.freshIdx, aMat, hw, hK, min_eq_left hj.le,
      min_eq_left (Nat.succ_le_of_lt hj)]
    omega
  obtain ⟨x, rfl⟩ : ∃ x, j = 3 + x := ⟨j - 3, by omega⟩
  have h5 : x % 5 = 0 ∨ x % 5 = 1 ∨ x % 5 = 2 ∨ x % 5 = 3 ∨ x % 5 = 4 := by omega
  simp only [AdamNet.Net.pMat, lab_eq]
  rcases h5 with h | h | h | h | h
  · rw [tg5_0 h, ins_mu]
    simp [AdamNet.Net.freshIdx, aMat, IsW, h, hK, min_eq_left hj.le, min_eq_left (Nat.succ_le_of_lt hj)]
    omega
  · rw [tg5_1 h, ins_h2]
    simp [aMat, IsW, AdamNet.Net.matIdx, h]
  · rw [tg5_2 h, ins_f]
    simp [AdamNet.Net.freshIdx, aMat, IsW, h, hK, min_eq_left hj.le, min_eq_left (Nat.succ_le_of_lt hj)]
    omega
  · rw [tg5_3 h, ins_d1]
    simp [aMat, IsW, AdamNet.Net.matIdx, h]
  · rw [tg5_4 h, ins_tau]
    simp [AdamNet.Net.freshIdx, aMat, IsW, h, hK, min_eq_left hj.le, min_eq_left (Nat.succ_le_of_lt hj)]
    omega

/-- The net's limit row, moments and events are the program's, at Gaussian rows that agree on the common coordinates. -/
lemma limit_ab (T : ℕ) (Fs Gs : OuterFns) (ξ : Fin ((net c e).K T) → ℝ) (ξ' : Fin (K T) → ℝ)
    (hξ : eg ξ = eg ξ') :
    (net c e).uStar T (ofPair Fs Gs) ξ = uStar c T Fs Gs ξ' ∧ (net c e).mStar T (ofPair Fs Gs) = mStar c T Fs Gs := by
  have hφ : (net c e).idealPhi (ofPair Fs Gs) = idealPhi c Fs Gs := funext (idealPhi_ab he Fs Gs)
  have hψ : (net c e).idealPsi (ofPair Fs Gs) = idealPsi c Fs Gs := funext (idealPsi_ab he Fs Gs)
  have hm : MatAgree ((net c e).pMat T) aTr (fun _ => 1) (aMat T) aTr (fun _ => 1) (K T) :=
    fun s hs => ⟨pMat_val T hs, rfl, rfl⟩
  have := limit_val (tr := aTr) (σ := fun _ => 1) (φ := idealPhi c Fs Gs) (ψ := idealPsi c Fs Gs)
    (K_eq (e := e) T) hm ξ ξ' hξ
  refine ⟨?_, funext fun b => ?_⟩
  · simpa only [AdamNet.Net.uStar, AdamNet.Net.thStar, uStar, thStar, hφ, hψ, pTr_eq] using this.1
  · simpa only [AdamNet.Net.mStar, AdamNet.Net.thStar, mStar, thStar, hφ, hψ, pTr_eq] using this.2 b

lemma zStar_ab (T : ℕ) (Fs Gs : OuterFns) (ξ : Fin ((net c e).K T) → ℝ) (ξ' : Fin (K T) → ℝ)
    (hξ : eg ξ = eg ξ') :
    zs ((net c e).zStar T (ofPair Fs Gs) ξ) = zStar c T Fs Gs ξ' := by
  obtain ⟨hu, hm⟩ := limit_ab he T Fs Gs ξ ξ' hξ
  funext x
  simp only [zs, AdamNet.Net.zStar, zStar, hu, hm]
  exact idealZ_ab he _ _ _ _ x

/-! ### Outer averages -/

omit he in
lemma pad_iA_own (x : Fin (t * (net c e).oP ()) → ℝ) (s : Fin t) (p : Fin ((net c e).oP ())) :
    pad x (AdamNet.Net.iA s p) = own x s := by
  rw [AdamNet.Net.iA, AdamNet.Net.pad_own]
  refine congrArg x (Fin.ext ?_)
  have hp : (p : ℕ) = 0 := by
    have : (p : ℕ) < 1 := lt_of_lt_of_eq p.isLt oP_eq
    omega
  rw [finProdFinEquiv_apply_val, hp]
  show 0 + (net c e).oP () * (s : ℕ) = s
  rw [oP_eq]
  ring

lemma oQ_fwd (x : Fin (t * (net c e).oP ()) → ℝ) :
    (net c e).oQ () t (pad x) ((net c e).oRow () false (X1 c) t u z) =
      AdamMlp.QF c.adam t (AdamMlp.embA t (own x)) (rowF c t u (zs z)) := by
  unfold AdamNet.Net.oQ AdamMlp.QF
  refine congrArg₂ (· * ·) ((accUpd_eq t uP _).trans (congrArg (AdamMlp.Uf c.adam t) (funext fun s => ?_))) ?_
  · simp only [s.isLt, ↓reduceDIte]
    have : Unique (Fin ((net c e).oP ())) := inferInstanceAs (Unique (Fin 1))
    rw [Fintype.sum_unique, AdamMlp.embA_iA, rowF_iB, pad_iA_own, AdamNet.Net.oRow_iB]
    exact congrArg (own x s * ·) (reR_X1 u z he _)
  · rw [AdamNet.Net.oRow_iC, reR_X1 u z he]
    exact (rowF_iC t u (zs z)).symm

lemma oQ_bwd (x : Fin (t * (net c e).oP ()) → ℝ) :
    (net c e).oQ () t (pad x) ((net c e).oRow () true (DD c e) t u z) =
      AdamMlp.QG c.adam t (AdamMlp.embB t (own x)) (rowG c t u (zs z)) := by
  unfold AdamNet.Net.oQ AdamMlp.QG
  refine congrArg₂ (· * ·) ((accUpd_eq t uP _).trans (congrArg (AdamMlp.Uf c.adam t) (funext fun s => ?_))) ?_
  · simp only [s.isLt, ↓reduceDIte]
    have : Unique (Fin ((net c e).oP ())) := inferInstanceAs (Unique (Fin 1))
    rw [Fintype.sum_unique, AdamMlp.embB_iB, rowG_iA, pad_iA_own, AdamNet.Net.oRow_iB]
    exact (congrArg (own x s * ·) (reR_DD u z he _)).trans (mul_comm _ _)
  · rw [AdamNet.Net.oRow_iC, reR_DD u z he]
    exact (rowG_iC t u (zs z)).symm

omit he in
lemma ext_own {t : ℕ} (x : Fin (t * (net c e).oP ()) → ℝ) : ext (own x) = x := rfl

/-- The net's form at h2 is the program's `Fform`. -/
lemma form_h2 (T : ℕ) (Fs Gs : OuterFns) (t : ℕ) (x : Fin (t * (net c e).oP ()) → ℝ) :
    (net c e).Form T (ofPair Fs Gs) () false (X1 c) t x = Fform c T Fs Gs t (own x) := by
  simp only [AdamNet.Net.Form, Fform, Outer.outerLim]
  refine integral_stdPi_cast (K_eq (e := e) T) _ _ fun ξ ξ' hξ => ?_
  obtain ⟨hu, -⟩ := limit_ab he T Fs Gs ξ ξ' hξ
  refine (oQ_fwd _ _ _ he x).trans ?_
  rw [zStar_ab he T Fs Gs ξ ξ' hξ, hu]
  rfl

/-- The net's form at d1 is the program's `Gform`. -/
lemma form_d1 (T : ℕ) (Fs Gs : OuterFns) (t : ℕ) (x : Fin (t * (net c e).oP ()) → ℝ) :
    (net c e).Form T (ofPair Fs Gs) () true (DD c e) t x = Gform c T Fs Gs t (own x) := by
  simp only [AdamNet.Net.Form, Gform, Outer.outerLim]
  refine integral_stdPi_cast (K_eq (e := e) T) _ _ fun ξ ξ' hξ => ?_
  obtain ⟨hu, -⟩ := limit_ab he T Fs Gs ξ ξ' hξ
  refine (oQ_bwd _ _ _ he x).trans ?_
  rw [zStar_ab he T Fs Gs ξ ξ' hξ, hu]
  rfl

/-- **A pair is consistent for the program iff its net family is consistent.** -/
theorem consistent_ofPair (T : ℕ) (Fs Gs : OuterFns) :
    (net c e).Consistent T (ofPair Fs Gs) ↔ Consistent c T Fs Gs := by
  refine ⟨fun h => ⟨fun t a => ?_, fun t b => ?_⟩, fun hcons a k e₀ tr h t x => ?_⟩
  · have := h .h2 () _ false (Or.inl ⟨ins_h2, rfl⟩) t (ext a)
    rwa [form_h2 he] at this
  · have := h .d1 () _ true (Or.inr ⟨ins_d1, rfl⟩) t (ext b)
    rwa [form_d1 he] at this
  cases a
  · rw [ins_mu] at h
    rcases h with ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
  · rw [ins_h2] at h
    obtain ⟨⟨hk, he₀⟩, rfl⟩ : (() = k ∧ X1 c = e₀) ∧ tr = false := by
      rcases h with ⟨h, h'⟩ | ⟨h, _⟩
      · simpa [h'] using h
      · cases h
    subst hk he₀
    exact (hcons.1 t (own x)).trans (form_h2 he T Fs Gs t x).symm
  · rw [ins_f] at h
    rcases h with ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
  · rw [ins_d1] at h
    obtain ⟨⟨hk, he₀⟩, rfl⟩ : (() = k ∧ DD c e = e₀) ∧ tr = true := by
      rcases h with ⟨h, _⟩ | ⟨h, h'⟩
      · cases h
      · simpa [h'] using h
    subst hk he₀
    exact (hcons.2 t (own x)).trans (form_d1 he T Fs Gs t x).symm
  · rw [ins_tau] at h
    rcases h with ⟨h, _⟩ | ⟨h, _⟩ <;> cases h

omit he in
lemma ostar_mom (T : ℕ) {a : Tg} (hf : ∀ k e', (net c e).ins a ≠ .fwd k e')
    (hb : ∀ k e', (net c e).ins a ≠ .bwd k e') (t : ℕ) : (net c e).Ostar T a () t = 0 :=
  AdamNet.Net.Ostar_nonuse net_wf () t hf hb

omit he in
/-- The program's limit outer functions: the net's `Ostar` read at h2 and at d1. -/
def _root_.TensorEngine.Programs.NormAdamExec.Fstar (c : Cfg) (T : ℕ) : OuterFns := fun t x =>
  (net c (NonSmooth.fnE c.dact (.var 0))).Ostar T .h2 () t (ext x)

omit he in
def _root_.TensorEngine.Programs.NormAdamExec.Gstar (c : Cfg) (T : ℕ) : OuterFns := fun t x =>
  (net c (NonSmooth.fnE c.dact (.var 0))).Ostar T .d1 () t (ext x)

omit he in
lemma ofPair_star₀ (T : ℕ) :
    ofPair (e := NonSmooth.fnE c.dact (.var 0)) (Fstar c T) (Gstar c T) =
      (net c (NonSmooth.fnE c.dact (.var 0))).Ostar T := by
  funext a k t x
  cases k
  have hm (a : Tg) (hf : ∀ k e', (net c (NonSmooth.fnE c.dact (.var 0))).ins a ≠ .fwd k e')
      (hb : ∀ k e', (net c (NonSmooth.fnE c.dact (.var 0))).ins a ≠ .bwd k e') (ha : a ≠ .h2 ∧ a ≠ .d1) :
      ofPair (e := NonSmooth.fnE c.dact (.var 0)) (Fstar c T) (Gstar c T) a () t x =
        (net c (NonSmooth.fnE c.dact (.var 0))).Ostar T a () t x := by
    rw [ostar_mom T hf hb t]
    cases a <;> simp_all [ofPair]
  cases a
  · exact hm _ (fun _ _ => by rw [ins_mu]; simp) (fun _ _ => by rw [ins_mu]; simp) (by simp)
  · show Fstar c T t (own x) = _
    simp only [Fstar, ext_own]
  · exact hm _ (fun _ _ => by rw [ins_f]; simp) (fun _ _ => by rw [ins_f]; simp) (by simp)
  · show Gstar c T t (own x) = _
    simp only [Gstar, ext_own]
  · exact hm _ (fun _ _ => by rw [ins_tau]; simp) (fun _ _ => by rw [ins_tau]; simp) (by simp)

omit he in
/-- **The limit pair is consistent.** -/
theorem consistent_star (T : ℕ) : Consistent c T (Fstar c T) (Gstar c T) :=
  (consistent_ofPair (e := NonSmooth.fnE c.dact (.var 0)) (fun _ => rfl) T _ _).1
    (ofPair_star₀ T ▸ AdamNet.Net.consistent_star T net_wf)

/-- **The program's limit outer functions are the net's.** -/
theorem ofPair_star (T : ℕ) : ofPair (e := e) (Fstar c T) (Gstar c T) = (net c e).Ostar T :=
  AdamNet.Net.consistent_unique net_wf ((consistent_ofPair he T _ _).2 (consistent_star T))
    (AdamNet.Net.consistent_star T net_wf) fun a k t hf hb => by
      cases k
      cases a
      · rw [ostar_mom T (fun k e' => hf e') (fun k e' => hb e') t]
        rfl
      · exact absurd ins_h2 (hf _)
      · rw [ostar_mom T (fun k e' => hf e') (fun k e' => hb e') t]
        rfl
      · exact absurd ins_d1 (hb _)
      · rw [ostar_mom T (fun k e' => hf e') (fun k e' => hb e') t]
        rfl

/-! ### No atom -/

lemma siteNA_h2 {T : ℕ} {Fs Gs : OuterFns} (hk : KinkFree c T e Fs Gs) {t : ℕ} (ht : t ≤ T) :
    (net c e).SiteNA T (ofPair Fs Gs) t e (.row .h2) := by
  refine (noKinkAtom_cast (K_eq (e := e) T) _ _ (fun ξ ξ' hξ => ?_) e).2 (hk.2 t ht)
  rw [reR_row_h2, (limit_ab he T Fs Gs ξ ξ' hξ).1, zStar_ab he T Fs Gs ξ ξ' hξ]

lemma siteNA_h1 {T : ℕ} {Fs Gs : OuterFns} (hk : KinkFree c T e Fs Gs) {t : ℕ} (ht : t < T) :
    (net c e).SiteNA T (ofPair Fs Gs) t e (.vpar uP) := by
  refine (noKinkAtom_cast (K_eq (e := e) T) _ _ (fun ξ ξ' hξ => ?_) e).2 (hk.1 t ht)
  rw [reR_vpar, (vparR_ug _ _ he t).1]
  show ![h1 c _ (zs _) t] = _
  rw [(limit_ab he T Fs Gs ξ ξ' hξ).1, zStar_ab he T Fs Gs ξ ξ' hξ]

theorem noAtom_ab (T : ℕ) (Fs Gs : OuterFns) (hk : KinkFree c T e Fs Gs) :
    (net c e).NoAtom T (ofPair Fs Gs) := by
  refine ⟨fun t ht a => ?_, fun t ht => ⟨fun k => ?_, fun v => ?_⟩⟩
  · cases a
    · rw [ins_mu]
      exact ⟨trivial, trivial⟩
    · rw [ins_h2]
      exact trivial
    · rw [ins_f]
      exact ⟨trivial, trivial⟩
    · rw [ins_d1]
      exact ⟨siteNA_h2 he hk ht, trivial, trivial⟩
    · rw [ins_tau]
      exact ⟨trivial, trivial⟩
  · exact fun p => ⟨⟨siteNA_h2 he hk ht.le, trivial, trivial⟩, trivial⟩
  · rcases vc_cases v with rfl | rfl | rfl
    · rw [vgrad_u]
      exact fun p => ⟨⟨siteNA_h1 he hk ht, trivial, fun i => by fin_cases i <;> exact trivial⟩, trivial⟩
    · rw [vgrad_v]
      exact fun p => ⟨trivial, trivial⟩
    · rw [vgrad_g]
      exact fun p => ⟨trivial, trivial⟩

end TensorEngine.Programs.NormAdamExec.AsNet

/-! ### Causality of the ideal program: the net's (act' = `fnE act' (var 0)`) -/

namespace TensorEngine.Programs.NormAdamExec

open AsNet GenX

variable {c : Cfg} (Fs Gs : OuterFns)

lemma idealZ_eq (u m : ℕ → ℝ) (e : ℕ) : idealZ c Fs Gs u m e = evIdeal c Fs Gs u m (idealZ c Fs Gs u m) e :=
  AdamNet.Net.idealZ_eq_of_shift (net := net c (NonSmooth.fnE c.dact (.var 0))) (fun _ => lab_lt)
    (fun u m z x => evIdeal_eq u z (fun _ => rfl) Fs Gs m x) (idealZ_unfold c Fs Gs) u m e

/-- Event e of an ideal row reads the row below e + 3 and the moments below e + 4 only. -/
lemma idealZ_congr (u u' m m' : ℕ → ℝ) :
    ∀ e, (∀ b < e + 3, u b = u' b) → (∀ b < e + 4, m b = m' b) →
      idealZ c Fs Gs u m e = idealZ c Fs Gs u' m' e := fun e hu hm =>
  AdamNet.Net.idealZ_congr_of_shift (net := net c (NonSmooth.fnE c.dact (.var 0))) (fun _ => lab_lt)
    (fun u m z x => evIdeal_eq u z (fun _ => rfl) Fs Gs m x) (idealZ_unfold c Fs Gs) e
    (fun i hi => hu i (by omega)) fun i hi => hm i (by omega)

/-! The trained first layer, gain and readout read what the net's vector parameters do. -/

section Row

variable (u u' z z' : ℕ → ℝ) (t : ℕ)

lemma h1_congr (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t, z e = z' e) : h1 c u z t = h1 c u' z' t := by
  rw [← zs_liftZ z, ← zs_liftZ z', ← (vparR_ug (e := NonSmooth.fnE c.dact (.var 0)) u _ (fun _ => rfl) t).1,
    ← (vparR_ug (e := NonSmooth.fnE c.dact (.var 0)) u' _ (fun _ => rfl) t).1]
  exact vparR_congr_lt t hu hz _

lemma gm_congr (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t, z e = z' e) : gm c u z t = gm c u' z' t := by
  rw [← zs_liftZ z, ← zs_liftZ z', ← (vparR_ug (e := NonSmooth.fnE c.dact (.var 0)) u _ (fun _ => rfl) t).2,
    ← (vparR_ug (e := NonSmooth.fnE c.dact (.var 0)) u' _ (fun _ => rfl) t).2]
  exact vparR_congr_lt t hu hz _

lemma vv_congr (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t, z e = z' e) : vv c u z t = vv c u' z' t := by
  rw [← zs_liftZ z, ← zs_liftZ z', ← vparR_v (e := NonSmooth.fnE c.dact (.var 0)),
    ← vparR_v (e := NonSmooth.fnE c.dact (.var 0))]
  exact vparR_congr_lt t hu hz _

lemma sc_congr (z z' : ℕ → ℝ) (t : ℕ) (hz : ∀ e < 5 * t + 1, z e = z' e) : sc c z t = sc c z' t := by
  unfold sc
  rw [hz _ (by omega)]

lemma dx_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < tauI t, u i = u' i) (hz : ∀ e < 5 * t + 4, z e = z' e) :
    dx c u z t = dx c u' z' t := by
  unfold dx
  rw [hu _ (by unfold bI tauI; omega), hz _ (by omega)]

lemma aa_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t, z e = z' e) :
    aa c u z t = aa c u' z' t := by
  unfold aa
  rw [h1_congr u u' z z' t hu hz]

lemma dA_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < tauI t, u i = u' i) (hz : ∀ e < 5 * t + 5, z e = z' e) :
    dA c u z t = dA c u' z' t := by
  unfold dA
  rw [dx_congr u u' z z' t hu (fun e he => hz e (by omega)), sc_congr z z' t (fun e he => hz e (by omega)),
    aa_congr u u' z z' t (fun i hi => hu i (by unfold muI tauI at *; omega)) (fun e he => hz e (by omega)),
    gm_congr u u' z z' t (fun i hi => hu i (by unfold muI tauI at *; omega)) (fun e he => hz e (by omega)),
    hz _ (by omega)]

lemma gG_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < tauI t, u i = u' i) (hz : ∀ e < 5 * t + 4, z e = z' e) :
    gG c u z t = gG c u' z' t := by
  unfold gG
  rw [dx_congr u u' z z' t hu hz, sc_congr z z' t (fun e he => hz e (by omega)),
    aa_congr u u' z z' t (fun i hi => hu i (by unfold muI tauI at *; omega)) (fun e he => hz e (by omega))]

end Row

end TensorEngine.Programs.NormAdamExec
