/- The executed NormAdam run is the net's run (`toIR_run`) from arbitrary initial weights, for every ε_norm: the net's
   rows at the state's weights are the executed forward maps (`NormNet.netAN` ... `netDAN`), so the net's gradients
   (`mOuterW / (n√n)`, `vOuterW / n`) are the executed ones, and one `NormAdam.step` is one `Net.step`. -/
import TensorEngine.OpsReal.Norm
import TensorEngine.Proofs.NormAdam.Defs
import TensorEngine.Proofs.NormAdam.NetDefs

open Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec.AsNet

open AdamNet GenX AttentionAdam NormAdam

variable {c : Cfg} {e : NonSmooth.PExpr 1} {n : ℕ}

/-- The executed state as the net's (U's column 0, the readout, the gain). -/
def toIR (S : NormAdam.Net n) : AdamNet.State Unit Vc n where
  mat := fun _ => ⟨S.W, S.mW, S.wW⟩
  vec := fun w => if w = uP then ⟨fun i _ => S.U i 0, fun i _ => S.mU i 0, fun i _ => S.wU i 0⟩
    else if w = vP then ⟨fun i _ => S.v i, fun i _ => S.mv i, fun i _ => S.wv i⟩
    else ⟨fun i _ => S.g i, fun i _ => S.mg i, fun i _ => S.wg i⟩

/-- The program's norm scale is the executed `1 / sqrt (· + ε_norm)` at the state's moment ms(act(h1)). -/
def ScaleOK (c : Cfg) {n : ℕ} (S : NormAdam.Net n) : Prop :=
  c.scale (Ops.meanSquare n (actN c.toCfg S)) = 1 / Real.sqrt (Ops.meanSquare n (actN c.toCfg S) + c.εNorm)

variable (S : NormAdam.Net n)

local notation "ℛ" => AdamNet.Net.reW (net c e) (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S))
local notation "ℳ" => AdamNet.Net.momW (net c e) (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S))

lemma vec_u : (toIR S).vec uP = ⟨fun i _ => S.U i 0, fun i _ => S.mU i 0, fun i _ => S.wU i 0⟩ := by simp [toIR]
lemma vec_v : (toIR S).vec vP = ⟨fun i _ => S.v i, fun i _ => S.mv i, fun i _ => S.wv i⟩ := by
  simp [toIR, uP_ne_vP.symm]
lemma vec_g : (toIR S).vec gP = ⟨fun i _ => S.g i, fun i _ => S.mg i, fun i _ => S.wg i⟩ := by
  simp [toIR, uP_ne_gP.symm, vP_ne_gP.symm]

lemma w_u (i : Fin n) : (toIR S).w uP i = S.U i 0 := by simp [AdamNet.State.w, vec_u]
lemma w_v (i : Fin n) : (toIR S).w vP i = S.v i := by simp [AdamNet.State.w, vec_v]
lemma w_g (i : Fin n) : (toIR S).w gP i = S.g i := by simp [AdamNet.State.w, vec_g]

lemma h1_x0 (i : Fin n) : GenX.netH1 S.U x0 i = S.U i 0 := by
  simp [GenX.netH1, x0, Fin.sum_univ_two]

lemma reW_act (i : Fin n) : ℛ (A1 c) i = actN c.toCfg S i := by
  show c.act ((toIR S).w uP i) = c.act (GenX.netH1 S.U x0 i)
  rw [w_u, h1_x0]

lemma momW_mu : ℳ .mu = Ops.meanSquare n (actN c.toCfg S) := by
  rw [AdamNet.Net.momW_mom _ _ net_wf (a := .mu) (e := A1 c) (e' := A1 c) rfl, Ops.meanSquare_eq]
  simp only [reW_act, sq]

variable (hs : ScaleOK c S)
include hs

lemma reW_x1 (i : Fin n) : ℛ (X1 c) i = x1N c.toCfg S i := by
  show (toIR S).w gP i * (c.scale (ℳ .mu) * ℛ (A1 c) i) = _
  rw [w_g, momW_mu, reW_act, hs]
  simp only [x1N, NormNet.netX1, Ops.rmsnormGain_apply]
  ring

lemma reW_h2 : ℛ (.row .h2) = h2N c.toCfg S := by
  rw [AdamNet.Net.reW_row_fwd _ _ net_wf (a := .h2) (k := ()) (e := X1 c) rfl]
  exact congrArg (Ops.linear (1 / Real.sqrt n) S.W) (funext (reW_x1 S hs))

lemma momW_f : ℳ .f = outN c.toCfg S := by
  rw [AdamNet.Net.momW_mom _ _ net_wf (a := .f) (e := .vpar vP) (e' := .lip c.act (.row .h2)) rfl]
  simp only [outN, NormNet.netOutN, Ops.linear_apply]
  have h2 : ∀ i, ℛ (.lip c.act (.row .h2)) i = c.act (h2N c.toCfg S i) := fun i =>
    congrArg c.act (congrFun (reW_h2 S hs) i)
  show (∑ i, (toIR S).w vP i * ℛ (.lip c.act (.row .h2)) i) / n = _
  simp only [h2, w_v]
  rw [div_eq_mul_inv, one_div]

variable (he : ∀ x, e.eval ![x] = c.dact x)
include he

lemma reW_dd (i : Fin n) : ℛ (DD c e) i = delta2N c.toCfg S i := by
  show e.eval ![ℛ (.row .h2) i] * (c.dl (ℳ .f) * (toIR S).w vP i) = _
  rw [he, momW_f S hs, congrFun (reW_h2 S hs) i, w_v]
  simp only [delta2N, NormNet.netDelta2N]
  ring

lemma reW_d1 : ℛ (.row .d1) = dx1N c.toCfg S := by
  rw [AdamNet.Net.reW_row_bwd _ _ net_wf (a := .d1) (k := ()) (e := DD c e) rfl]
  exact congrArg (Ops.linearT (1 / Real.sqrt n) S.W) (funext (reW_dd S hs he))

lemma reW_gd (i : Fin n) : ℛ GD i = S.g i * dx1N c.toCfg S i := by
  show (toIR S).w gP i * ℛ (.row .d1) i = _
  rw [w_g, reW_d1 S hs he]

lemma momW_tau : ℳ .tau = (∑ j, S.g j * dx1N c.toCfg S j * actN c.toCfg S j) / n := by
  rw [AdamNet.Net.momW_mom _ _ net_wf (a := .tau) (e := GD) (e' := A1 c) rfl]
  simp only [reW_gd S hs he, reW_act]

lemma reW_dA (i : Fin n) : ℛ (DA c) i = dAN c.toCfg S i := by
  rw [DA, AdamNet.Net.reW_sum2]
  show c.scale (ℳ .mu) * ℛ GD i + -(c.scale (ℳ .mu) ^ 3 * ℳ .tau) * ℛ (A1 c) i = _
  rw [momW_mu, momW_tau S hs he, reW_gd S hs he, reW_act, hs]
  simp only [dAN, NormNet.netDAN, Ops.rmsnormGainVjp, Ops.rmsnormVjp_apply, div_eq_mul_inv, mul_inv]
  rw [show (∑ j, dx1N c.toCfg S j * S.g j * actN c.toCfg S j) = ∑ j, S.g j * dx1N c.toCfg S j * actN c.toCfg S j from
    Finset.sum_congr rfl fun j _ => by ring]
  ring

/-! ### The gradients -/

omit hs he in
lemma vOuterW_eq {w : Vc} {g : Outer Tg Vc} (h : (net c e).vgrad w = g) (i : Fin n) :
    (net c e).vOuterW (toIR S).W (toIR S).w w i = ∑ p : Fin g.P, ℛ (g.l p) i * ℛ (g.r p) i := by
  subst h
  rfl

lemma grad_W (i j : Fin n) :
    (net c e).mOuterW (toIR S).W (toIR S).w () i j / (n * Real.sqrt n) = gradW c.toCfg S i j := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hsq : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 (Fin.pos i))
  show (∑ _p : Fin 1, ℛ (DD c e) i * ℛ (X1 c) j) / _ = _
  rw [Fin.sum_univ_one, reW_dd S hs he, reW_x1 S hs]
  simp only [gradW, NormNet.netGradWN]
  field_simp

lemma grad_U (i : Fin n) : (net c e).vOuterW (toIR S).W (toIR S).w uP i / n = gradU c.toCfg S i 0 := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  rw [vOuterW_eq S vgrad_u, Fin.sum_univ_one]
  show e.eval ![(toIR S).w uP i] * ℛ (DA c) i * 1 / n = _
  rw [he, w_u, reW_dA S hs he]
  simp only [gradU, NormNet.netGradUN, h1_x0, x0]
  field_simp
  simp

omit he in
lemma grad_v (i : Fin n) : (net c e).vOuterW (toIR S).W (toIR S).w vP i / n = gradV c.toCfg S i := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  rw [vOuterW_eq S vgrad_v, Fin.sum_univ_one]
  show c.dl (ℳ .f) * 1 * c.act (ℛ (.row .h2) i) / n = _
  rw [momW_f S hs, congrFun (reW_h2 S hs) i]
  simp only [gradV, NormNet.netGradVN]
  field_simp

lemma grad_g (i : Fin n) : (net c e).vOuterW (toIR S).W (toIR S).w gP i / n = gradG c.toCfg S i := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  rw [vOuterW_eq S vgrad_g, Fin.sum_univ_one]
  show ℛ (.row .d1) i * (c.scale (ℳ .mu) * ℛ (A1 c) i) / n = _
  rw [reW_d1 S hs he, momW_mu, reW_act, hs]
  simp only [gradG, NormNet.netGradGN, Ops.rmsnorm_apply]
  field_simp

/-! ### The run -/

/-- **One executed NormAdam step is one step of the net.** -/
theorem toIR_step (t : ℕ) : toIR (NormAdam.step c.toCfg S t) = (net c e).step t (toIR S) := by
  refine congrArg₂ AdamNet.State.mk (funext fun k => ?_) (funext fun w => ?_)
  · have hg : (fun i j => (net c e).mOuterW (toIR S).W (toIR S).w k i j / (n * Real.sqrt n)) = gradW c.toCfg S :=
      funext fun i => funext fun j => grad_W S hs he i j
    show _ = matrixStep _ _ t (fun i j => (net c e).mOuterW (toIR S).W (toIR S).w k i j / (n * Real.sqrt n)) _
    rw [hg]
    rfl
  · have hg : ∀ (w : Vc) (g : Fin n → ℝ), (∀ i, (net c e).vOuterW (toIR S).W (toIR S).w w i / n = g i) →
        (fun (i : Fin n) (_ : Fin 1) => (net c e).vOuterW (toIR S).W (toIR S).w w i / n) = fun i _ => g i :=
      fun _ _ h => funext fun i => funext fun _ => h i
    rcases vc_cases w with rfl | rfl | rfl
    · show _ = matrixStep _ _ t (fun (i : Fin n) (_ : Fin 1) => (net c e).vOuterW (toIR S).W (toIR S).w uP i / n) _
      rw [hg _ (fun i => gradU c.toCfg S i 0) (grad_U S hs he), vec_u S]
      simp only [↓reduceIte, net, uP_ne_gP]
      rfl
    · show _ = matrixStep _ _ t (fun (i : Fin n) (_ : Fin 1) => (net c e).vOuterW (toIR S).W (toIR S).w vP i / n) _
      rw [hg _ (gradV c.toCfg S) (grad_v S hs), vec_v S]
      simp only [↓reduceIte, net, uP_ne_vP.symm, vP_ne_gP]
      rfl
    · show _ = matrixStep _ _ t (fun (i : Fin n) (_ : Fin 1) => (net c e).vOuterW (toIR S).W (toIR S).w gP i / n) _
      rw [hg _ (gradG c.toCfg S) (grad_g S hs he), vec_g S]
      simp only [↓reduceIte, net, uP_ne_gP.symm, vP_ne_gP.symm]
      rfl

/-- The initial vector parameters: U's column 0, the readout, (the gain's constant init is the net's own). -/
def initV (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) : Vc → Fin n → ℝ := fun w =>
  if w = uP then fun i => U i 0 else if w = vP then v else fun _ => c.γ

omit hs he in
/-- **The executed run is the net's run** from any weights (U, W, v) (gain γ, zero moments), at every width, as long
    as the program's scale is the executed one at the states of the run. -/
theorem toIR_run (he : ∀ x, e.eval ![x] = c.dact x) (U : Fin n → Fin 2 → ℝ) (W : Fin n → Fin n → ℝ)
    (v : Fin n → ℝ) : ∀ t, (∀ s < t, ScaleOK c (NormAdam.run c.toCfg (netState c.toCfg (U, W, v)) s)) →
      toIR (NormAdam.run c.toCfg (netState c.toCfg (U, W, v)) t) =
        (net c e).run (fun _ => W) (initV (c := c) U v) t
  | 0, _ => by
      refine congrArg₂ AdamNet.State.mk (funext fun k => ?_) (funext fun w => ?_)
      · rfl
      · have hv : ∀ w, (net c e).vinit w = if w = gP then some c.γ else none := fun _ => rfl
        rcases vc_cases w with rfl | rfl | rfl
        · simp [NormAdam.run, AdamNet.Net.initVec, hv, uP_ne_gP, initV, netState, matrixInit]
          rfl
        · simp [NormAdam.run, AdamNet.Net.initVec, hv, vP_ne_gP, initV, uP_ne_vP.symm, netState, matrixInit]
          rfl
        · simp [NormAdam.run, AdamNet.Net.initVec, hv, netState, matrixInit, uP_ne_gP.symm, vP_ne_gP.symm]
          rfl
  | t + 1, hs => by
      rw [NormAdam.run, toIR_step _ (hs t (Nat.lt_succ_self t)) he,
        toIR_run he U W v t fun s hs' => hs s (Nat.lt_succ_of_lt hs')]
      rfl

end TensorEngine.Programs.NormAdamExec.AsNet
