import TensorEngine.Proofs.AdamNet.Limit
import TensorEngine.Proofs.Programs.Adam.Limit

/- Prototype: the batch-1 MLP Adam limit (`adam_mlp_t_steps_limit`) as an instance of `AdamNet.mom_limit` /
   `avg_limit`: the MLP as an `AdamNet.Net` (`mlpNet`), the executed `AdamNet` state equal to the `AdamMlp` state
   at every width (`toMlp_run`, `init_eq`), the limits for the `AdamMlp` run's output (`out_limit`) and trained
   quantities (`avg_limit`). -/

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Proto

open GenX AttentionAdam
open Limits (PseudoLipschitz)

/-! ### The Net encoding -/

/-- The loss-derivative scaling σ(m) = ℓ'(m_0). -/
def dlσ (c : AdamMlp.Cfg) : (Fin 1 → ℝ) → ℝ := fun m => c.dl (m 0)

/-- δh2 = act'(h2) · (ℓ'(f) v), as a row expression over the instructions 0 (h2) and 1 (f). -/
def delta2 (c : AdamMlp.Cfg) : RE (Fin 3) Bool := .bmul c.dact (.row 0) (.scl (dlσ c) ![1] (.vpar true))

/-- The batch-1 MLP trained by Adam, as an `AdamNet.Net`: Vec = {false: first column of U (= h1_0), true: v},
    Mat = {W}; instructions 0: h2 = W act(h1)/√n, 1: f = ⟨v, act(h2)⟩_n, 2: δx1 = Wᵀ δh2/√n. -/
def mlpNet (c : AdamMlp.Cfg) : Net (Fin 3) Unit Bool where
  N := ⟨Fin.val, Fin.val, Fin.val_injective, fun a => by simp, fun _ _ h => h⟩
  ins := ![.fwd () (.lip c.act (.vpar false)), .mom (.vpar true) (.lip c.act (.row 0)), .bwd () (delta2 c)]
  mgrad := fun _ => ⟨1, fun _ => delta2 c, fun _ => .lip c.act (.vpar false)⟩
  vgrad := fun v => if v then ⟨1, fun _ => .scl (dlσ c) ![1] (.lip c.act (.row 0)), fun _ => .cst 1⟩
    else ⟨1, fun _ => .bmul c.dact (.vpar false) (.row 2), fun _ => .cst 1⟩
  vinit := fun _ => none
  β₁ := c.β₁
  β₂ := c.β₂
  mlr := fun _ => c.η
  meps := fun _ => c.ε
  vlr := fun _ => c.η
  veps := fun _ => c.ε

/-! ### Hypothesis discharge -/

lemma wf (c : AdamMlp.Cfg) : (mlpNet c).WF := by
  intro a
  fin_cases a <;> simp [mlpNet, delta2, Ins.Reads, RE.Reads]

lemma dlσ_pl {c : AdamMlp.Cfg} (h : Lip c.dl) : ∃ L p, PseudoLipschitz (dlσ c) L p := by
  obtain ⟨L, hL, hl⟩ := h
  refine ⟨L, 0, fun u u' => ?_⟩
  simp only [pow_zero, mul_one, dlσ]
  refine (hl _ _).trans (mul_le_mul_of_nonneg_left ?_ hL)
  rw [← Real.norm_eq_abs]
  exact (norm_le_pi_norm (u - u') 0)

lemma reg {c : AdamMlp.Cfg} (hr : AdamMlp.RegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (hd : Lip c.dact)
    (h1 : 0 ≤ c.β₁) (h1' : c.β₁ < 1) : (mlpNet c).Reg where
  β₁nonneg := h1
  β₁lt := h1'
  β₂pos := hr.β₂pos
  β₂lt := hr.β₂lt
  meps := fun _ => hr.εpos
  veps := fun _ => hr.εpos
  ins := fun a => by
    fin_cases a <;> simp [mlpNet, delta2, Ins.Reg, RE.Reg, hr.act, hb, hd, dlσ_pl hr.dl]
  mgrad := fun _ p => by simp [mlpNet, delta2, RE.Reg, hr.act, hb, hd, dlσ_pl hr.dl]
  vgrad := fun v p => by
    cases v <;> simp [mlpNet, RE.Reg, hr.act, hb, hd, dlσ_pl hr.dl]


/-! ### Run bridge: the `AdamNet` state is the `AdamMlp` state -/

section Bridge

variable (c : AdamMlp.Cfg) {n : ℕ} (W : Unit → Fin n → Fin n → ℝ) (w : Bool → Fin n → ℝ)

/-- The first-layer weights [u, 0] read by the input x0 = (1, 0). -/
abbrev uMat (u : Fin n → ℝ) : Fin n → Fin 2 → ℝ := fun i => ![u i, 0]

lemma h1_eq (u : Fin n → ℝ) (i : Fin n) : netH1 (uMat u) AdamMlp.x0 i = u i := by
  rw [netH1_apply, Fin.sum_univ_two]
  simp

lemma row0 : (mlpNet c).reW W w (.row 0) = fun i => netH2 c.act (W ()) (uMat (w false)) AdamMlp.x0 i := by
  have h := Net.reW_row_fwd W w (wf c) (a := 0) (k := ()) (e := .lip c.act (.vpar false)) rfl
  rw [h]
  funext i
  simp only [netH2, h1_eq]
  rfl

lemma out_eq : netOut c.act (W ()) (uMat (w false)) (w true) AdamMlp.x0 = (mlpNet c).momW W w 1 := by
  rw [Net.momW_mom W w (wf c) (a := 1) (e := .vpar true) (e' := .lip c.act (.row 0)) rfl, netOut_apply, mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have := congrFun (row0 c W w) i
  show w true i * c.act _ = w true i * c.act ((mlpNet c).reW W w (.row 0) i)
  rw [this]

lemma delta2_eq (i : Fin n) : (mlpNet c).reW W w (delta2 c) i
    = netDelta2 c.act c.dact c.dl (W ()) (uMat (w false)) (w true) AdamMlp.x0 i := by
  have := congrFun (row0 c W w) i
  have ho := out_eq c W w
  simp only [netDelta2]
  show c.dact ((mlpNet c).reW W w (.row 0) i) * (c.dl ((mlpNet c).momW W w 1) * w true i) = _
  rw [this, ← ho]
  ring

lemma row2 : (mlpNet c).reW W w (.row 2) = fun i =>
    netDx1 c.act c.dact c.dl (W ()) (uMat (w false)) (w true) AdamMlp.x0 i := by
  have h := Net.reW_row_bwd W w (wf c) (a := 2) (k := ()) (e := delta2 c) rfl
  rw [h]
  funext i
  simp only [netDx1]
  congr 1
  funext l
  exact delta2_eq c W w l


lemma gradW (i j : Fin n) : (mlpNet c).mOuterW W w () i j / (n * Real.sqrt n)
    = netGradW c.act c.dact c.dl (W ()) (uMat (w false)) (w true) AdamMlp.x0 i j := by
  have h : (mlpNet c).mOuterW W w () i j = (mlpNet c).reW W w (delta2 c) i * c.act (w false j) := by
    show ∑ _p : Fin 1, (mlpNet c).reW W w (delta2 c) i * (mlpNet c).reW W w (.lip c.act (.vpar false)) j = _
    rw [Fin.sum_univ_one]
    rfl
  rw [h, delta2_eq, netGradW, h1_eq]
  ring

lemma gradU (i : Fin n) : (mlpNet c).vOuterW W w false i / n
    = netGradU c.act c.dact c.dl (W ()) (uMat (w false)) (w true) AdamMlp.x0 i 0 := by
  have h : (mlpNet c).vOuterW W w false i = c.dact (w false i) * (mlpNet c).reW W w (.row 2) i := by
    show ∑ _p : Fin 1, (mlpNet c).reW W w (.bmul c.dact (.vpar false) (.row 2)) i * (mlpNet c).reW W w (.cst 1) i = _
    rw [Fin.sum_univ_one]
    show _ * 1 = _
    rw [mul_one]
    rfl
  rw [h, row2, netGradU, h1_eq]
  simp
  ring

lemma gradU1 (i : Fin n) : netGradU c.act c.dact c.dl (W ()) (uMat (w false)) (w true) AdamMlp.x0 i 1 = 0 := by
  simp [netGradU]

lemma gradV (i : Fin n) : (mlpNet c).vOuterW W w true i / n
    = netGradV c.act c.dl (W ()) (uMat (w false)) (w true) AdamMlp.x0 i := by
  have h : (mlpNet c).vOuterW W w true i = c.dl ((mlpNet c).momW W w 1) * c.act ((mlpNet c).reW W w (.row 0) i) := by
    show ∑ _p : Fin 1, (mlpNet c).reW W w (.scl (dlσ c) ![1] (.lip c.act (.row 0))) i * (mlpNet c).reW W w (.cst 1) i = _
    rw [Fin.sum_univ_one]
    show _ * 1 = _
    rw [mul_one]
    rfl
  rw [h, row0, netGradV, out_eq]
  simp
  ring


/-- The `AdamNet` state read as the `AdamMlp` network (U = [u, 0], the second column carrying zero moments). -/
def toMlp (S : State Unit Bool n) : AdamMlp.Net n where
  U := uMat (S.w false)
  W := S.W ()
  v := S.w true
  mU := fun i => ![(S.vec false).first i 0, 0]
  wU := fun i => ![(S.vec false).second i 0, 0]
  mW := (S.mat ()).first
  wW := (S.mat ()).second
  mv := fun i => (S.vec true).first i 0
  wv := fun i => (S.vec true).second i 0

lemma toMlp_step (S : State Unit Bool n) (t : ℕ) :
    toMlp ((mlpNet c).step t S) = AdamMlp.step c (toMlp S) t := by
  have hgW := gradW c S.W S.w
  have hgU := gradU c S.W S.w
  have hgV := gradV c S.W S.w
  have hg1 := gradU1 c S.W S.w
  simp only [toMlp, AdamMlp.step, Net.step, matrixStep, hgW, hgU, hgV, AdamMlp.Net.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · funext i j
    fin_cases j
    · show (S.vec false).weight i 0 - c.η * Training.adamUpd c.β₁ c.β₂ (c.ε / n) (t + 1)
        (c.β₁ * (S.vec false).first i 0 + (1 - c.β₁) * ((mlpNet c).vOuterW S.W S.w false i / n))
        (c.β₂ * (S.vec false).second i 0 + (1 - c.β₂) *
          ((mlpNet c).vOuterW S.W S.w false i / n * ((mlpNet c).vOuterW S.W S.w false i / n))) = _
      rw [hgU]
      rfl
    · simp [hg1, Training.adamUpd]
  · rfl
  · funext i
    show (S.vec true).weight i 0 - c.η * Training.adamUpd c.β₁ c.β₂ (c.ε / n) (t + 1)
        (c.β₁ * (S.vec true).first i 0 + (1 - c.β₁) * ((mlpNet c).vOuterW S.W S.w true i / n))
        (c.β₂ * (S.vec true).second i 0 + (1 - c.β₂) *
          ((mlpNet c).vOuterW S.W S.w true i / n * ((mlpNet c).vOuterW S.W S.w true i / n))) = _
    rw [hgV]
    rfl
  · funext i j
    fin_cases j
    · rfl
    · simp [hg1]
  · funext i j
    fin_cases j
    · rfl
    · simp [hg1]
  all_goals rfl

lemma toMlp_run (W₀ : Unit → Fin n → Fin n → ℝ) (g : Bool → Fin n → ℝ) (t : ℕ) :
    toMlp ((mlpNet c).run W₀ g t) = AdamMlp.run c (toMlp ((mlpNet c).init W₀ g)) t := by
  induction t with
  | zero => rfl
  | succ t ih => rw [AdamMlp.run, ← ih, ← toMlp_step c]; rfl

end Bridge

/-! ### Initial state and the weight map -/

section Init

variable (c : AdamMlp.Cfg) (T : ℕ)

lemma hle : AdamMlp.K T + 1 ≤ (mlpNet c).nMat T := by
  simp [Net.nMat, Net.K, AdamMlp.K]
  omega

/-- The matrix of the `AdamMlp` weights' index j in the `AdamNet` weights: W is `matIdx`, the two first-layer and
    readout columns are the placeholder matrices of the vector inits, the rest are the same index. -/
def ι (j : Fin (AdamMlp.K T + 1)) : Fin ((mlpNet c).nMat T) :=
  if j.val = 0 then (mlpNet c).matIdx T () else if j.val = 1 then (mlpNet c).freshIdx T ((mlpNet c).vslot false)
  else if j.val = 2 then (mlpNet c).freshIdx T ((mlpNet c).vslot true) else ⟨j.val, lt_of_lt_of_le j.isLt (hle c T)⟩

/-- The `AdamMlp` weights read from the `AdamNet` weights. -/
def resW {n : ℕ} (Ws : Idx ((mlpNet c).nMat T) n → ℝ) : Idx (AdamMlp.K T + 1) n → ℝ :=
  fun x => Ws (ι c T x.1, x.2.1, x.2.2)

variable {c T}

lemma aMat_zero : AdamMlp.aMat T 0 = 1 := by
  have : ¬AdamMlp.IsW 0 := by simp [AdamMlp.IsW]
  simp only [AdamMlp.aMat, this, ite_false]
  exact Fin.ext (by simp [AdamMlp.K])

lemma aMat_one : AdamMlp.aMat T 1 = 2 := by
  have : ¬AdamMlp.IsW 1 := by simp [AdamMlp.IsW]
  simp only [AdamMlp.aMat, this, ite_false]
  exact Fin.ext (by simp [AdamMlp.K]; exact (Nat.mod_eq_of_lt (by omega)).symm)

lemma phiRow_zero (u z : ℕ → ℝ) : AdamMlp.phiRow c 0 u z = 1 := by simp [AdamMlp.phiRow]
lemma phiRow_one (u z : ℕ → ℝ) : AdamMlp.phiRow c 1 u z = 1 := by simp [AdamMlp.phiRow]

lemma val_zero : ((0 : Fin (AdamMlp.K T + 1)) : ℕ) = 0 := rfl
lemma val_one : ((1 : Fin (AdamMlp.K T + 1)) : ℕ) = 1 := Nat.mod_eq_of_lt (by simp [AdamMlp.K])
lemma val_two : ((2 : Fin (AdamMlp.K T + 1)) : ℕ) = 2 := Nat.mod_eq_of_lt (by simp [AdamMlp.K])

lemma ι_zero : ι c T 0 = (mlpNet c).matIdx T () := by
  simp only [ι, val_zero, ↓reduceIte]

lemma ι_one : ι c T 1 = (mlpNet c).freshIdx T ((mlpNet c).vslot false) := by
  simp only [ι, val_one, Nat.reduceEqDiff, ↓reduceIte]

lemma ι_two : ι c T 2 = (mlpNet c).freshIdx T ((mlpNet c).vslot true) := by
  simp only [ι, val_two, Nat.reduceEqDiff, ↓reduceIte]

variable {n : ℕ} (Ws : Idx ((mlpNet c).nMat T) n → ℝ)

lemma aA_vec {k : ℕ} {m : Fin (AdamMlp.K T + 1)} (hk : k < AdamMlp.K T) (hk1 : AdamMlp.aTr k = false)
    (hm : AdamMlp.aMat T k = m) (hp : ∀ u z, AdamMlp.phiRow c k u z = 1) (i : Fin n) :
    AdamMlp.aA c T (resW c T Ws) i k = Ops.linear (1 / Real.sqrt n) (blk (resW c T Ws) m) (fun _ => 1) i := by
  rw [AdamMlp.aA_col c T (resW c T Ws) hk i]
  simp only [hk1, hm, hp]
  rfl

lemma init_eq : toMlp ((mlpNet c).init ((mlpNet c).W0 T Ws) ((mlpNet c).g0 T Ws)) = AdamMlp.init c T (resW c T Ws) := by
  have h0 := aA_vec (c := c) (T := T) Ws (k := 0) (by simp [AdamMlp.K]) (by simp [AdamMlp.aTr]) aMat_zero phiRow_zero
  have h1 := aA_vec (c := c) (T := T) Ws (k := 1) (by simp [AdamMlp.K]) (by simp [AdamMlp.aTr]) aMat_one phiRow_one
  have hb0 : blk (resW c T Ws) 1 = blk Ws ((mlpNet c).freshIdx T ((mlpNet c).vslot false)) := by
    funext i j
    simp only [blk, resW, ι_one]
  have hb1 : blk (resW c T Ws) 2 = blk Ws ((mlpNet c).freshIdx T ((mlpNet c).vslot true)) := by
    funext i j
    simp only [blk, resW, ι_two]
  have hbW : blk (resW c T Ws) 0 = blk Ws ((mlpNet c).matIdx T ()) := by
    funext i j
    simp only [blk, resW, ι_zero]
  rw [hb0] at h0
  rw [hb1] at h1
  simp only [toMlp, AdamMlp.init, Net.init, AdamMlp.Net.mk.injEq]
  refine ⟨?_, hbW.symm, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · funext i j
    fin_cases j
    · exact (h0 i).symm
    · rfl
  · funext i
    exact (h1 i).symm
  all_goals
    funext i
    first | rfl | (funext j; fin_cases j <;> rfl)


/-- The executed `AdamNet` run is the `AdamMlp` run from the weights `resW`, at every width. -/
lemma run_eq {n : ℕ} (Ws : Idx ((mlpNet c).nMat T) n → ℝ) (t : ℕ) : toMlp ((mlpNet c).exRun T Ws t) = AdamMlp.run c (AdamMlp.init c T (resW c T Ws)) t := by
  rw [Net.exRun, toMlp_run, init_eq]

end Init

/-! ### The limit theorems -/

section Limit

variable {c : AdamMlp.Cfg} {T : ℕ}

/-- **The executed output of T Adam steps of the MLP converges in probability** (the `AdamMlp` run from the weights
    `resW` of the `AdamNet` weights), to the limit moment of the output instruction. -/
theorem out_limit (hr : AdamMlp.RegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (hd : Lip c.dact) (h1 : 0 ≤ c.β₁)
    (h1' : c.β₁ < 1) {t : ℕ} (ht : t ≤ T) :
    InProb.ToConst (M := (mlpNet c).nMat T)
      (fun _ Ws => netOut c.act (AdamMlp.run c (AdamMlp.init c T (resW c T Ws)) t).W
        (AdamMlp.run c (AdamMlp.init c T (resW c T Ws)) t).U (AdamMlp.run c (AdamMlp.init c T (resW c T Ws)) t).v
        AdamMlp.x0)
      ((mlpNet c).momR ((mlpNet c).mStar T ((mlpNet c).Ostar T)) t 1) := by
  refine InProb.toConst_congr (fun n _ Ws => ?_) (Net.mom_limit (reg hr hb hd h1 h1') (wf c) ht 1)
  rw [← run_eq Ws t]
  exact out_eq c ((mlpNet c).exRun T Ws t).W ((mlpNet c).exRun T Ws t).w


/-- The row expressions of the trained quantities 0 = h1_t, 1 = act(h1_t), 2 = h2_t, 3 = v_t, 4 = δh2_t. -/
def qRE (c : AdamMlp.Cfg) : Fin 5 → RE (Fin 3) Bool :=
  ![.vpar false, .lip c.act (.vpar false), .row 0, .vpar true, delta2 c]

lemma netQ_eq {n : ℕ} (Ws : Idx ((mlpNet c).nMat T) n → ℝ) (t : ℕ) (k : Fin 5) (i : Fin n) :
    AdamMlp.netQ c T (resW c T Ws) k t i = (mlpNet c).reW ((mlpNet c).exRun T Ws t).W ((mlpNet c).exRun T Ws t).w
      (qRE c k) i := by
  simp only [AdamMlp.netQ, ← run_eq Ws t]
  fin_cases k
  · exact h1_eq _ i
  · exact congrArg c.act (h1_eq _ i)
  · exact (congrFun (row0 c ((mlpNet c).exRun T Ws t).W ((mlpNet c).exRun T Ws t).w) i).symm
  · rfl
  · exact (delta2_eq c ((mlpNet c).exRun T Ws t).W ((mlpNet c).exRun T Ws t).w i).symm

/-- **The trained quantities' averages converge in probability**: every degree-1 pseudo-Lipschitz average of the
    `AdamMlp` run's h1_t, act(h1_t), h2_t, v_t, δh2_t (t ≤ T) converges to its expectation over the limit rows. -/
theorem avg_limit (hr : AdamMlp.RegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (hd : Lip c.dact) (h1 : 0 ≤ c.β₁)
    (h1' : c.β₁ < 1) {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) {f : (Fin D → ℝ) → ℝ} {L : ℝ}
    (hf : PseudoLipschitz f L 1) :
    InProb.ToConst (M := (mlpNet c).nMat T)
      (fun n Ws => (∑ i, f fun d => AdamMlp.netQ c T (resW c T Ws) (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => (mlpNet c).reR ((mlpNet c).uStar T ((mlpNet c).Ostar T) ξ)
        ((mlpNet c).zStar T ((mlpNet c).Ostar T) ξ) (sel d).2 (qRE c (sel d).1)) ∂(stdPi ((mlpNet c).K T))) := by
  have hreg := reg hr hb hd h1 h1'
  have hq : ∀ k, (qRE c k).Reg (mlpNet c).Bdd := fun k => by
    fin_cases k <;> simp [qRE, delta2, RE.Reg, hr.act, hb, hd, dlσ_pl hr.dl]
  have h := Net.avg_limit hreg (wf c) (fun d => (qRE c (sel d).1, (sel d).2)) (fun d => ⟨hq _, hsel d⟩) hf
  refine InProb.toConst_congr (fun n _ Ws => ?_) h
  simp only [netQ_eq]

end Limit

end TensorEngine.Programs.AdamNet.Proto
