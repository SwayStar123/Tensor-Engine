import TensorEngine.Proofs.AdamNet.Limit
import TensorEngine.Proofs.Programs.Adam.Limit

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

lemma toMlp_step (hn : 0 < n) (S : State Unit Bool n) (t : ℕ) :
    toMlp ((mlpNet c).step t S) = AdamMlp.step c (toMlp S) t := by
  have hgW := gradW c S.W S.w
  have hgU := gradU c S.W S.w
  have hgV := gradV c S.W S.w
  have hg1 := gradU1 c S.W S.w
  simp only [toMlp, AdamMlp.step, Net.step, matrixStep, hgW, hgU, hgV, hg1, AdamMlp.Net.mk.injEq]
  simp only [State.w, State.W]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals try rfl
  all_goals trace_state
  all_goals sorry

end Bridge

end TensorEngine.Programs.AdamNet.Proto
