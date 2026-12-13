/- The executed attention Adam run is the net's run: the net's rows at the state's weights are the executed forward
   maps (`AttnNet.nQ` ...) and n times the executed backward maps (`AttnNet.bY` ...), so the net's gradients
   are the executed ones (`mOuterW / (n√n) = gWQ` ...), and `AttentionAdam.run` read through `toIR` is `Net.run`. -/
import TensorEngine.Proofs.AdamNet.Exec
import TensorEngine.Proofs.AttentionAdam.NetDefs
import TensorEngine.Proofs.AttentionAdam.Run
import TensorEngine.Proofs.AttentionLimit.Grad

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.AsNet

open AdamNet GenX AttnNet Ops

variable {S d : ℕ} {c : Cfg S d} {n : ℕ}

/-- The executed network's weights of the IR's matrices and vector parameters. -/
def wNW (W : Mt → Fin n → Fin n → ℝ) (w : Vc d → Fin n → ℝ) : NW n := ⟨W 0, W 1, W 2, W 3, w rdV⟩

/-- The tokens H_p = Σ_a x_pa u_a of the IR's embedding columns. -/
def wTok (c : Cfg S d) (w : Vc d → Fin n → ℝ) : Fin S → Fin n → ℝ := fun p i => ∑ a, c.x p a * w (.inl a) i

section Rows

variable (W : Mt → Fin n → Fin n → ℝ) (w : Vc d → Fin n → ℝ)

local notation "ℛ" => AdamNet.Net.reW (net c) W w
local notation "ℳ" => AdamNet.Net.momW (net c) W w
local notation "nw" => wNW W w
local notation "tk" => wTok c w

lemma reW_Hs (p : Fin S) (i : Fin n) : ℛ (Hs c p) i = tk p i :=
  (AdamNet.Net.reW_sum W w _ i).trans (Finset.sum_congr rfl fun _ _ => rfl)

lemma reW_q (p : Fin S) : ℛ (.row (.q p)) = nQ nw tk p := by
  rw [AdamNet.Net.reW_row_fwd W w net_wf (a := .q p) (k := 0) (e := Hs c p) rfl]
  exact congrArg (Ops.linear (1 / Real.sqrt n) (W 0)) (funext (reW_Hs W w p))

lemma reW_k (p : Fin S) : ℛ (.row (.k p)) = nK nw tk p := by
  rw [AdamNet.Net.reW_row_fwd W w net_wf (a := .k p) (k := 1) (e := Hs c p) rfl]
  exact congrArg (Ops.linear (1 / Real.sqrt n) (W 1)) (funext (reW_Hs W w p))

lemma reW_v (p : Fin S) : ℛ (.row (.v p)) = nV nw tk p := by
  rw [AdamNet.Net.reW_row_fwd W w net_wf (a := .v p) (k := 2) (e := Hs c p) rfl]
  exact congrArg (Ops.linear (1 / Real.sqrt n) (W 2)) (funext (reW_Hs W w p))

lemma momW_s (p q : Fin S) : ℳ (.s p q) = nSc nw tk p q := by
  rw [AdamNet.Net.momW_mom W w net_wf (a := .s p q) (e := .row (.q p)) (e' := .row (.k q)) rfl, nSc_apply,
    div_eq_mul_one_div]
  simp only [reW_q, reW_k]

lemma reW_A (p : Fin S) (i : Fin n) : ℛ (.row (.A p)) i = nA nw tk p i := by
  rw [AdamNet.Net.reW_row_row W w net_wf (a := .A p) (e := .sum fun q => wP p q (.row (.v q))) rfl, nA_apply,
    AdamNet.Net.reW_sum]
  refine Finset.sum_congr rfl fun q _ => ?_
  show causalSoftmaxRow p (fun j => ℳ (.s p j)) q * ℛ (.row (.v q)) i = _
  rw [reW_v, funext (momW_s W w p)]
  rfl

lemma reW_Y (p : Fin S) : ℛ (.row (.Y p)) = nY nw tk p := by
  rw [AdamNet.Net.reW_row_fwd W w net_wf (a := .Y p) (k := 3) (e := .row (.A p)) rfl]
  exact congrArg (Ops.linear (1 / Real.sqrt n) (W 3)) (funext (reW_A W w p))

lemma momW_f (p : Fin S) : ℳ (.f p) = nF nw tk p := by
  rw [AdamNet.Net.momW_mom W w net_wf (a := .f p) (e := .vpar rdV) (e' := .row (.Y p)) rfl, nF_apply,
    div_eq_mul_one_div]
  simp only [reW_Y]
  rfl

lemma reW_bY (p : Fin S) (i : Fin n) : ℛ (.row (.bY p)) i = n * bY c.dl nw tk p i := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  rw [AdamNet.Net.reW_row_row W w net_wf (a := .bY p)
    (e := .scl (fun u : Fin 1 → ℝ => c.dl p (u 0)) (fun _ => .f p) (.vpar rdV)) rfl]
  show c.dl p (ℳ (.f p)) * w rdV i = _
  rw [momW_f]
  show _ = n * (c.dl p (nF nw tk p) / n * w rdV i)
  field_simp

lemma reW_bO : ℛ (.row .bO) = linearT (1 / Real.sqrt n) (W 3) (w rdV) := by
  rw [AdamNet.Net.reW_row_bwd W w net_wf (a := .bO) (k := 3) (e := .vpar rdV) rfl]
  rfl

lemma reW_bA (p : Fin S) (j : Fin n) : ℛ (.row (.bA p)) j = n * bA c.dl nw tk p j := by
  rw [AdamNet.Net.reW_row_row W w net_wf (a := .bA p)
    (e := .scl (fun u : Fin 1 → ℝ => c.dl p (u 0)) (fun _ => .f p) (.row .bO)) rfl]
  show c.dl p (ℳ (.f p)) * ℛ (.row .bO) j = _
  rw [momW_f, reW_bO]
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos j).ne'
  have h := linearT_smul (1 / Real.sqrt n) (c.dl p (nF nw tk p) / n) (W 3) (w rdV) j
  show _ = n * linearT (1 / Real.sqrt n) (W 3) (fun i => c.dl p (nF nw tk p) / n * w rdV i) j
  rw [h]
  field_simp

lemma momW_dp (p q : Fin S) : ℳ (.dp p q) = bPm c.dl nw tk p q := by
  rw [AdamNet.Net.momW_mom W w net_wf (a := .dp p q) (e := .row (.bA p)) (e' := .row (.v q)) rfl, bPm_apply,
    Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  rw [reW_bA, reW_v]
  field_simp

lemma reW_bV (q : Fin S) (i : Fin n) : ℛ (.row (.bV q)) i = n * bV c.dl nw tk q i := by
  rw [AdamNet.Net.reW_row_row W w net_wf (a := .bV q) (e := .sum fun p => wP p q (.row (.bA p))) rfl, bV_apply,
    AdamNet.Net.reW_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  show causalSoftmaxRow p (fun j => ℳ (.s p j)) q * ℛ (.row (.bA p)) i = _
  rw [reW_bA, funext (momW_s W w p), nP_apply]
  ring

lemma sBack_eval (p k : Fin S) :
    sBack p k (fun j => ℳ (Fin.append (fun j => Tg.s p j) (fun j => Tg.dp p j) j)) = bSc c.dl nw tk p k := by
  simp only [sBack, Fin.append_left, Fin.append_right, momW_s, momW_dp]
  rfl

lemma reW_bQ (p : Fin S) (i : Fin n) : ℛ (.row (.bQ p)) i = n * bQ c.dl nw tk p i := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  rw [AdamNet.Net.reW_row_row W w net_wf (a := .bQ p) (e := .sum fun k => wB p k (.row (.k k))) rfl, bQ_apply,
    AdamNet.Net.reW_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  show sBack p k (fun j => ℳ (Fin.append (fun j => Tg.s p j) (fun j => Tg.dp p j) j)) * ℛ (.row (.k k)) i = _
  rw [sBack_eval, reW_k]
  field_simp

lemma reW_bK (q : Fin S) (i : Fin n) : ℛ (.row (.bK q)) i = n * bK c.dl nw tk q i := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  rw [AdamNet.Net.reW_row_row W w net_wf (a := .bK q) (e := .sum fun p => wB p q (.row (.q p))) rfl, bK_apply,
    AdamNet.Net.reW_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  show sBack p q (fun j => ℳ (Fin.append (fun j => Tg.s p j) (fun j => Tg.dp p j) j)) * ℛ (.row (.q p)) i = _
  rw [sBack_eval, reW_q]
  field_simp

/-! ### The gradients -/

private lemma grad_aux (i : Fin n) (l r g : Fin S → ℝ) (h : ∀ p, l p = n * g p) :
    (∑ p, l p * r p) / (n * Real.sqrt n) = ∑ p, g p * r p * (1 / Real.sqrt n) := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 (Fin.pos i))
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [h]
  field_simp

lemma grad_Q (i j : Fin n) : (net c).mOuterW W w 0 i j / (n * Real.sqrt n) = gWQ c.dl nw tk i j := by
  show (∑ p, ℛ (.row (.bQ p)) i * ℛ (Hs c p) j) / _ = _
  simp only [reW_Hs]
  exact grad_aux i _ _ _ fun p => reW_bQ W w p i

lemma grad_K (i j : Fin n) : (net c).mOuterW W w 1 i j / (n * Real.sqrt n) = gWK c.dl nw tk i j := by
  show (∑ p, ℛ (.row (.bK p)) i * ℛ (Hs c p) j) / _ = _
  simp only [reW_Hs]
  exact grad_aux i _ _ _ fun p => reW_bK W w p i

lemma grad_V (i j : Fin n) : (net c).mOuterW W w 2 i j / (n * Real.sqrt n) = gWV c.dl nw tk i j := by
  show (∑ p, ℛ (.row (.bV p)) i * ℛ (Hs c p) j) / _ = _
  simp only [reW_Hs]
  exact grad_aux i _ _ _ fun p => reW_bV W w p i

lemma grad_O (i j : Fin n) : (net c).mOuterW W w 3 i j / (n * Real.sqrt n) = gWO c.dl nw tk i j := by
  show (∑ p, ℛ (.row (.bY p)) i * ℛ (.row (.A p)) j) / _ = _
  simp only [reW_A]
  exact grad_aux i _ _ _ fun p => reW_bY W w p i

lemma grad_v (i : Fin n) : (net c).vOuterW W w rdV i / n = gv c.dl nw tk i := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  show (∑ p, ℛ (.scl (fun u : Fin 1 → ℝ => c.dl p (u 0)) (fun _ => .f p) (.cst 1)) i * ℛ (.row (.Y p)) i) / n = _
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [AdamNet.Net.reW_scl, reW_Y, momW_f]
  show c.dl p (nF nw tk p) * 1 * nY nw tk p i / n = _
  rw [div_eq_mul_one_div]
  ring

lemma grad_emb (a : Fin d) (i : Fin n) : (net c).vOuterW W w (.inl a) i = 0 := by
  simp only [AdamNet.Net.vOuterW]
  exact Finset.sum_eq_zero fun p _ => Fin.elim0 p

end Rows

/-! ### The state -/

/-- The μP learning rates (W_Q, W_K, W_V, W_O, v). -/
def lrv (c : Cfg S d) (n : ℕ) : Fin 5 → ℝ := fun u => if u = 4 then c.adam.η else c.adam.η / Real.sqrt n

/-- The μP epsilons. -/
def epsv (c : Cfg S d) (n : ℕ) : Fin 5 → ℝ := fun u => if u = 4 then c.adam.ε / n else c.adam.ε / (n * Real.sqrt n)

/-- The net's state of an executed state, with embedding columns w (.inl a) (frozen: zero moments). -/
def toIR (w : Vc d → Fin n → ℝ) (M : AttentionAdam.State n) : AdamNet.State Mt (Vc d) n where
  mat := ![M.WQ, M.WK, M.WV, M.WO]
  vec := Sum.elim (fun a => matrixInit fun i _ => w (.inl a) i) fun _ => M.v

variable (w : Vc d → Fin n → ℝ) (M : AttentionAdam.State n)

lemma matrixStep_zero (a : AdamMlp.Cfg) (lr : ℝ) (s : ℕ) (W : Fin n → Fin 1 → ℝ) :
    matrixStep a lr s (fun _ _ => 0) (matrixInit W) = matrixInit W := by
  simp [matrixStep, matrixInit, Training.adamUpd]
  rfl

/-- **One executed attention Adam step is one step of the net.** -/
theorem toIR_step (t : ℕ) :
    toIR w (AttentionAdam.step c.adam (lrv c n) (epsv c n) c.dl (wTok c w) t M) = (net c).step t (toIR w M) := by
  have hQ := fun i j => grad_Q (c := c) (toIR w M).W (toIR w M).w i j
  have hK := fun i j => grad_K (c := c) (toIR w M).W (toIR w M).w i j
  have hV := fun i j => grad_V (c := c) (toIR w M).W (toIR w M).w i j
  have hO := fun i j => grad_O (c := c) (toIR w M).W (toIR w M).w i j
  have hv := fun i => grad_v (c := c) (toIR w M).W (toIR w M).w i
  refine congrArg₂ AdamNet.State.mk (funext fun k => ?_) (funext fun v => ?_)
  · fin_cases k
    · show _ = matrixStep _ _ t (fun i j => (net c).mOuterW (toIR w M).W (toIR w M).w 0 i j / (n * Real.sqrt n)) _
      rw [funext fun i => funext fun j => hQ i j]
      simp only [AttentionAdam.step, lrv, epsv, net]
      rfl
    · show _ = matrixStep _ _ t (fun i j => (net c).mOuterW (toIR w M).W (toIR w M).w 1 i j / (n * Real.sqrt n)) _
      rw [funext fun i => funext fun j => hK i j]
      simp only [AttentionAdam.step, lrv, epsv, net]
      rfl
    · show _ = matrixStep _ _ t (fun i j => (net c).mOuterW (toIR w M).W (toIR w M).w 2 i j / (n * Real.sqrt n)) _
      rw [funext fun i => funext fun j => hV i j]
      simp only [AttentionAdam.step, lrv, epsv, net]
      rfl
    · show _ = matrixStep _ _ t (fun i j => (net c).mOuterW (toIR w M).W (toIR w M).w 3 i j / (n * Real.sqrt n)) _
      rw [funext fun i => funext fun j => hO i j]
      simp only [AttentionAdam.step, lrv, epsv, net]
      rfl
  · rcases v with a | u
    · show _ = matrixStep _ _ t (fun (i : Fin n) (_ : Fin 1) =>
        (net c).vOuterW (toIR w M).W (toIR w M).w (.inl a) i / n)
        (matrixInit fun i _ => w (.inl a) i)
      simp only [grad_emb, zero_div]
      exact (matrixStep_zero _ _ _ _).symm
    · show _ = matrixStep _ _ t (fun (i : Fin n) (_ : Fin 1) => (net c).vOuterW (toIR w M).W (toIR w M).w rdV i / n) M.v
      rw [funext fun i => funext fun _ => hv i]
      simp only [AttentionAdam.step, lrv, epsv, net]
      rfl

variable (c)

/-- The executed attention Adam run from the weights (W, w), with zero moments. -/
def runW (W : Mt → Fin n → Fin n → ℝ) (w : Vc d → Fin n → ℝ) (t : ℕ) : AttentionAdam.State n :=
  AttentionAdam.run c.adam (lrv c n) (epsv c n) c.dl (wTok c w) (wNW W w) t

variable {c}

/-- **The executed run is the net's run** from any weights, at every step and width. -/
theorem toIR_run (W : Mt → Fin n → Fin n → ℝ) (w : Vc d → Fin n → ℝ) :
    ∀ t, toIR w (runW c W w t) = (net c).run W w t
  | 0 => by
      refine congrArg₂ AdamNet.State.mk (funext fun k => ?_) (funext fun v => ?_)
      · fin_cases k <;> rfl
      · rcases v with a | u <;> rfl
  | t + 1 => by
      show toIR _ (AttentionAdam.step c.adam (lrv c n) (epsv c n) c.dl (wTok c w) t (runW c W w t)) = _
      rw [toIR_step, toIR_run W w t]
      rfl

lemma runW_weights (W : Mt → Fin n → Fin n → ℝ) (w : Vc d → Fin n → ℝ) (t : ℕ) :
    (runW c W w t).weights = wNW ((net c).run W w t).W ((net c).run W w t).w := by
  rw [← toIR_run W w t]
  rfl

lemma runW_tok (W : Mt → Fin n → Fin n → ℝ) (w : Vc d → Fin n → ℝ) (t : ℕ) :
    wTok c ((net c).run W w t).w = wTok c w := by
  rw [← toIR_run W w t]
  rfl

variable (c)

/-- The tokens read from the net's arrays. -/
def Htok (T : ℕ) (Ws : Idx ((net c).nMat T) n → ℝ) : Fin S → Fin n → ℝ := wTok c ((net c).g0 T Ws)

/-- **The executed attention Adam run from the net's arrays.** -/
def exec (T : ℕ) (Ws : Idx ((net c).nMat T) n → ℝ) (t : ℕ) : AttentionAdam.State n :=
  runW c ((net c).W0 T Ws) ((net c).g0 T Ws) t

variable {c}

lemma exec_weights (T : ℕ) (Ws : Idx ((net c).nMat T) n → ℝ) (t : ℕ) :
    (exec c T Ws t).weights = wNW ((net c).exRun T Ws t).W ((net c).exRun T Ws t).w :=
  runW_weights _ _ t

lemma exec_tok (T : ℕ) (Ws : Idx ((net c).nMat T) n → ℝ) (t : ℕ) :
    wTok c ((net c).exRun T Ws t).w = Htok c T Ws :=
  runW_tok _ _ t

end TensorEngine.Programs.AttentionAdam.AsNet
