/- The executed NormAdam run is the net's run (`toIR_run`) from arbitrary initial weights, for every ε_norm: the net's
   rows at the state's weights are the executed forward maps (`NormNet.netAN` ... `netDAN`), so the net's gradients
   (`mOuterW / (n√n)`, `vOuterW / n`) are the executed ones, and one `NormAdam.step` is one `Net.step`. -/
import TensorEngine.OpsReal.Norm
import TensorEngine.Proofs.NormAdam.NetDefs

open Finset

noncomputable section

namespace TensorEngine.Programs.NormAdam.AsNet

open AdamNet GenX AttentionAdam

variable {c : Cfg} {e : NonSmooth.PExpr 1} {n : ℕ}

/-- The executed state as the net's (U's column 0, the readout, the gain). -/
def toIR (S : NormAdam.Net n) : AdamNet.State Unit Vc n where
  mat := fun _ => ⟨S.W, S.mW, S.wW⟩
  vec := fun
    | .u => ⟨fun i _ => S.U i 0, fun i _ => S.mU i 0, fun i _ => S.wU i 0⟩
    | .v => ⟨fun i _ => S.v i, fun i _ => S.mv i, fun i _ => S.wv i⟩
    | .g => ⟨fun i _ => S.g i, fun i _ => S.mg i, fun i _ => S.wg i⟩

variable (S : NormAdam.Net n)

local notation "ℛ" => AdamNet.Net.reW (net c e) (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S))
local notation "ℳ" => AdamNet.Net.momW (net c e) (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S))

lemma h1_x0 (i : Fin n) : GenX.netH1 S.U x0 i = S.U i 0 := by
  simp [GenX.netH1, x0, Fin.sum_univ_two]

lemma reW_act (i : Fin n) : ℛ (act1 c) i = actN c S i := by
  show c.act (S.U i 0) = c.act (GenX.netH1 S.U x0 i)
  rw [h1_x0]

lemma momW_mu : ℳ .mu = Ops.meanSquare n (actN c S) := by
  rw [AdamNet.Net.momW_mom _ _ net_wf (a := .mu) (e := act1 c) (e' := act1 c) rfl, Ops.meanSquare_eq]
  simp only [reW_act, sq]

lemma sN_ms (a : Fin n → ℝ) :
    NormNet.sN c.εNorm (Ops.meanSquare n a) = 1 / Real.sqrt (Ops.meanSquare n a + c.εNorm) :=
  NormNet.sN_of_nonneg _ (Ops.meanSquare_nonneg n a)

lemma reW_x1 (i : Fin n) : ℛ (x1 c) i = x1N c S i := by
  show S.g i * (NormNet.sN c.εNorm (ℳ .mu) * ℛ (act1 c) i) = _
  rw [momW_mu, reW_act, sN_ms]
  simp only [x1N, NormNet.netX1, Ops.rmsnormGain_apply]
  ring

lemma reW_h2 : ℛ (.row .h2) = h2N c S := by
  rw [AdamNet.Net.reW_row_fwd _ _ net_wf (a := .h2) (k := ()) (e := x1 c) rfl]
  exact congrArg (Ops.linear (1 / Real.sqrt n) S.W) (funext (reW_x1 S))

lemma momW_f : ℳ .f = outN c S := by
  rw [AdamNet.Net.momW_mom _ _ net_wf (a := .f) (e := .vpar .v) (e' := .lip c.act (.row .h2)) rfl]
  simp only [outN, NormNet.netOutN, Ops.linear_apply]
  have h2 : ∀ i, ℛ (.lip c.act (.row .h2)) i = c.act (h2N c S i) := fun i => congrArg c.act (congrFun (reW_h2 S) i)
  show (∑ i, S.v i * ℛ (.lip c.act (.row .h2)) i) / n = _
  simp only [h2]
  rw [div_eq_mul_inv, one_div]

variable (he : ∀ x, e.eval ![x] = c.dact x)
include he

lemma reW_dd (i : Fin n) : ℛ (dd c e) i = delta2N c S i := by
  show e.eval ![ℛ (.row .h2) i] * (c.dl (ℳ .f) * S.v i) = _
  rw [he, momW_f, congrFun (reW_h2 S) i]
  simp only [delta2N, NormNet.netDelta2N]
  ring

lemma reW_d1 : ℛ (.row .d1) = dx1N c S := by
  rw [AdamNet.Net.reW_row_bwd _ _ net_wf (a := .d1) (k := ()) (e := dd c e) rfl]
  exact congrArg (Ops.linearT (1 / Real.sqrt n) S.W) (funext (reW_dd S he))

lemma reW_gd (i : Fin n) : ℛ gd i = S.g i * dx1N c S i := by
  show S.g i * ℛ (.row .d1) i = _
  rw [reW_d1 S he]

lemma momW_tau : ℳ .tau = (∑ j, S.g j * dx1N c S j * actN c S j) / n := by
  rw [AdamNet.Net.momW_mom _ _ net_wf (a := .tau) (e := gd) (e' := act1 c) rfl]
  simp only [reW_gd S he, reW_act]

lemma reW_dA (i : Fin n) : ℛ (dA c) i = dAN c S i := by
  rw [dA, AdamNet.Net.reW_sum2]
  show NormNet.sN c.εNorm (ℳ .mu) * ℛ gd i + -(NormNet.sN c.εNorm (ℳ .mu) ^ 3 * ℳ .tau) * ℛ (act1 c) i = _
  rw [momW_mu, momW_tau S he, reW_gd S he, reW_act, sN_ms]
  simp only [dAN, NormNet.netDAN, Ops.rmsnormGainVjp, Ops.rmsnormVjp_apply, div_eq_mul_inv, mul_inv]
  rw [show (∑ j, dx1N c S j * S.g j * actN c S j) = ∑ j, S.g j * dx1N c S j * actN c S j from
    Finset.sum_congr rfl fun j _ => by ring]
  ring

/-! ### The gradients -/

lemma grad_W (i j : Fin n) :
    (net c e).mOuterW (toIR S).W (toIR S).w () i j / (n * Real.sqrt n) = gradW c S i j := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 (Fin.pos i))
  show (∑ _p : Fin 1, ℛ (dd c e) i * ℛ (x1 c) j) / _ = _
  rw [Fin.sum_univ_one, reW_dd S he, reW_x1]
  simp only [gradW, NormNet.netGradWN]
  field_simp

lemma grad_U (i : Fin n) : (net c e).vOuterW (toIR S).W (toIR S).w .u i / n = gradU c S i 0 := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  show (∑ _p : Fin 1, ℛ (.bmul e (.vpar .u) (dA c)) i * ℛ (.cst 1) i) / n = _
  rw [Fin.sum_univ_one]
  show e.eval ![S.U i 0] * ℛ (dA c) i * 1 / n = _
  rw [he, reW_dA S he]
  simp only [gradU, NormNet.netGradUN, h1_x0, x0]
  field_simp
  simp

omit he in
lemma grad_v (i : Fin n) : (net c e).vOuterW (toIR S).W (toIR S).w .v i / n = gradV c S i := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  show (∑ _p : Fin 1, ℛ (.scl (fun u : Fin 1 → ℝ => c.dl (u 0)) (fun _ => .f) (.cst 1)) i *
    ℛ (.lip c.act (.row .h2)) i) / n = _
  rw [Fin.sum_univ_one]
  show c.dl (ℳ .f) * 1 * c.act (ℛ (.row .h2) i) / n = _
  rw [momW_f, congrFun (reW_h2 S) i]
  simp only [gradV, NormNet.netGradVN]
  field_simp

lemma grad_g (i : Fin n) : (net c e).vOuterW (toIR S).W (toIR S).w .g i / n = gradG c S i := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  show (∑ _p : Fin 1, ℛ (.row .d1) i * ℛ (sc c (act1 c)) i) / n = _
  rw [Fin.sum_univ_one]
  show ℛ (.row .d1) i * (NormNet.sN c.εNorm (ℳ .mu) * ℛ (act1 c) i) / n = _
  rw [reW_d1 S he, momW_mu, reW_act, sN_ms]
  simp only [gradG, NormNet.netGradGN, Ops.rmsnorm_apply]
  field_simp

/-! ### The run -/

/-- **One executed NormAdam step is one step of the net.** -/
theorem toIR_step (t : ℕ) : toIR (NormAdam.step c S t) = (net c e).step t (toIR S) := by
  refine congrArg₂ AdamNet.State.mk (funext fun k => ?_) (funext fun w => ?_)
  · have hg : (fun i j => (net c e).mOuterW (toIR S).W (toIR S).w k i j / (n * Real.sqrt n)) = gradW c S :=
      funext fun i => funext fun j => grad_W S he i j
    show _ = matrixStep _ _ t (fun i j => (net c e).mOuterW (toIR S).W (toIR S).w k i j / (n * Real.sqrt n)) _
    rw [hg]
    rfl
  · have hg : ∀ (w : Vc) (g : Fin n → ℝ), (∀ i, (net c e).vOuterW (toIR S).W (toIR S).w w i / n = g i) →
        (fun (i : Fin n) (_ : Fin 1) => (net c e).vOuterW (toIR S).W (toIR S).w w i / n) = fun i _ => g i :=
      fun _ _ h => funext fun i => funext fun _ => h i
    cases w
    · show _ = matrixStep _ _ t (fun (i : Fin n) (_ : Fin 1) => (net c e).vOuterW (toIR S).W (toIR S).w .u i / n) _
      rw [hg _ (fun i => gradU c S i 0) (grad_U S he)]
      rfl
    · show _ = matrixStep _ _ t (fun (i : Fin n) (_ : Fin 1) => (net c e).vOuterW (toIR S).W (toIR S).w .v i / n) _
      rw [hg _ (gradV c S) (grad_v S)]
      rfl
    · show _ = matrixStep _ _ t (fun (i : Fin n) (_ : Fin 1) => (net c e).vOuterW (toIR S).W (toIR S).w .g i / n) _
      rw [hg _ (gradG c S) (grad_g S he)]
      rfl

/-- The initial vector parameters: U's column 0, the readout, (the gain's constant init is the net's own). -/
def initV (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) : Vc → Fin n → ℝ
  | .u => fun i => U i 0
  | .v => v
  | .g => fun _ => c.γ

omit he in
/-- **The executed run is the net's run** from any weights (U, W, v) (gain γ, zero moments), at every step and
    width. -/
theorem toIR_run (he : ∀ x, e.eval ![x] = c.dact x) (U : Fin n → Fin 2 → ℝ) (W : Fin n → Fin n → ℝ)
    (v : Fin n → ℝ) : ∀ t, toIR (run c (netState c (U, W, v)) t) = (net c e).run (fun _ => W) (initV (c := c) U v) t
  | 0 => by
      refine congrArg₂ AdamNet.State.mk (funext fun k => ?_) (funext fun w => ?_)
      · rfl
      · cases w <;> rfl
  | t + 1 => by
      rw [run, toIR_step _ he, toIR_run he U W v t]
      rfl

end TensorEngine.Programs.NormAdam.AsNet
