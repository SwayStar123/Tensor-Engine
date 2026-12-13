/- The NormAdam program of `Construction.lean` (layout: three vector inits, then five slots per step) against the net
   `AsNet.net` with the SAME slot layout: the net's row functions, ideal events, limit rows and consistency are the
   program's, and the limit outer functions `Fstar`, `Gstar` are the net's `Ostar` read at h2 and at d1. -/
import TensorEngine.Proofs.AdamNet.MatVal
import TensorEngine.Proofs.AdamNet.Unique
import TensorEngine.Proofs.NormAdam.Consistent
import TensorEngine.Proofs.NormAdam.NetRun

open Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec.AsNet

open AdamNet GenX

variable {c : Cfg} {e : NonSmooth.PExpr 1}

lemma card_tg : Fintype.card Tg = 5 := rfl
lemma card_vc : Fintype.card Vc = 3 := by simp [Vc]

/-- The events of a net row, by the program's event index (slot minus the three vector inits). -/
def zs (z : ℕ → ℝ) : ℕ → ℝ := fun x => z (3 + x)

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
lemma vslot_g : (net c e).vslot gP = 2 := by simp [AdamNet.Net.vslot, gP]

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

lemma adS_acfg {m : ℕ} (g : Fin m → ℝ) : AdamMlp.adS ((net c e).acfg c.εAdam) g = adS c g := rfl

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

end TensorEngine.Programs.NormAdamExec.AsNet
