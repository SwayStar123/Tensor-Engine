/- The init backward call on a positively homogeneous chain scales exactly with the base constants (O34,
   `Prog.bwdHom`): at the model with base constants `e_q κ_q` its value is a positive gain times the value at `κ`, at
   every constant seed (`Prog.bwd_gainK`), so the abc-symmetric rescalings (draws scaled, constants divided) reduce to
   it without moving the law, and a marked row's mean square divided by its gain converges to a positive limit
   (`bwdLimitOps_lift`). The logits vanish at `μ` (`Prog.out_cv`), so a rescaling whose logits gain is bounded keeps
   them vanishing and the lift applies (`bwdLimitOps_lift_bounded`). -/
import TensorEngine.Proofs.Core.NetsorSeed

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate
  TensorEngine.Core.Cert

variable {p : Prog} {μ : Model} {n : ℕ}

/-- `μ` with each base constant `q` multiplied by `e q`. -/
def Model.scaleκ (μ : Model) (e : ℕ → ℝ) : Model := μ.rescale (fun q => e q * μ.κ q) μ.η

/-- The initial columns read neither the base constants, the rates nor the loss. -/
theorem Prog.exec_v_resc (κ' η' : ℕ → ℝ) (s : Fin μ.dOut → ℝ) (W : Idx (p.matrices μ) n → ℝ) {x : ℕ}
    (hx : x < p.vectors μ) (i : Fin n) :
    coord (p.exec p.zeroVec ((μ.rescale κ' η').unit s) W i) x = coord (p.exec p.zeroVec μ W i) x := by
  cases hz : p.zeroVec x
  case true => exact (Prog.exec_zero p ((μ.rescale κ' η').unit s) W hx hz i).trans (Prog.exec_zero p μ W hx hz i).symm
  have hs := p.stage_vec (z := p.zeroVec) μ.dOut (a := x) hx hz
  have hm : p.mats.length + x < (p.tape p.zeroVec μ.dOut).mats + 1 := by
    unfold Prog.vectors at hx
    simp only [Prog.tape]
    omega
  exact (((p.tape p.zeroVec μ.dOut).row_vec ((μ.rescale κ' η').unit s) W hs hm i).trans
    ((p.tape p.zeroVec μ.dOut).row_vec μ W hs hm i).symm)

/-- The factor a map picks up when its G-vars scale by `tg` and its columns' and seed's base constants by `e`; a VJP's
    is its cotangent's. -/
def Expr.facK (e tg : ℕ → ℝ) : Expr → ℝ
  | .g j => tg j
  | .mul (.c q) (.v _) => e q
  | .mul (.c q) .seed => e q
  | .act _ x => x.facK e tg
  | .vjp _ dy _ => dy.facK e tg
  | _ => 1

theorem Expr.facK_nonneg {e tg : ℕ → ℝ} (he : ∀ q, 0 ≤ e q) (hg : ∀ j, 0 ≤ tg j) (x : Expr) :
    0 ≤ x.facK e tg := by
  induction x with
  | g j => exact hg j
  | act k x ih => exact ih
  | vjp k dy x ihd _ => exact ihd
  | mul a b _ _ => cases a <;> cases b <;> first | exact he _ | exact zero_le_one
  | _ => exact zero_le_one

theorem Prog.exec_v_resc0 (κ' η' : ℕ → ℝ) (W : Idx (p.matrices μ) n → ℝ) {x : ℕ} (hx : x < p.vectors μ)
    (i : Fin n) : coord (p.exec p.zeroVec (μ.rescale κ' η') W i) x = coord (p.exec p.zeroVec μ W i) x :=
  (Prog.exec_v_unit (μ := μ.rescale κ' η') (fun _ => 0) W hx i).symm.trans (Prog.exec_v_resc κ' η' _ W hx i)

/-- A homogeneous map reads with its atoms' factors at the model with scaled base constants. -/
theorem Prog.ev_facK (e : ℕ → ℝ) (he : ∀ q, 0 ≤ e q) (tg : ℕ → ℝ) (W : Idx (p.matrices μ) n → ℝ)
    {b : ℕ} (hg : ∀ j < b, ∀ x, p.ev p.zeroVec (μ.scaleκ e) W (.g j) x = tg j * p.ev p.zeroVec μ W (.g j) x)
    (htg : ∀ j, 0 ≤ tg j) :
    ∀ {x : Expr}, x.homog b = true → x.Below b p.vecs.length false → ∀ i,
      p.ev p.zeroVec (μ.scaleκ e) W x i = x.facK e tg * p.ev p.zeroVec μ W x i := by
  intro x
  induction x with
  | g j =>
    intro h _ i
    exact hg j (by simpa [Expr.homog] using h) i
  | v i => intro h; simp [Expr.homog] at h
  | c q => intro h; simp [Expr.homog] at h
  | seed => intro h; simp [Expr.homog] at h
  | lit q => intro h; simp [Expr.homog] at h
  | mom b => intro h; simp [Expr.homog] at h
  | map f y _ => intro h; simp [Expr.homog] at h
  | vjp k dy y _ _ => intro h; simp [Expr.homog] at h
  | add a c _ _ => intro h; simp [Expr.homog] at h
  | mul a c _ _ =>
    intro h hb i
    rcases a with _ | _ | q | _ <;> rcases c with _ | v | _ | _ | _ | _ | _ | _ <;> simp [Expr.homog] at h
    refine (Prog.ev_mul p (μ.scaleκ e) W (.c q) (.v v) i).trans ?_
    refine Eq.trans (congrArg₂ (· * ·) (Prog.ev_c p (μ.scaleκ e) W q i) (Prog.ev_v p (μ.scaleκ e) W v i)) ?_
    refine Eq.trans (congrArg (e q * μ.κ q * ·) (Prog.exec_v_resc0 _ _ W (Prog.vecs_lt_vectors hb.2) i)) ?_
    refine Eq.trans ?_ (congrArg (Expr.facK e tg (.mul (.c q) (.v v)) * ·) (Prog.ev_mul p μ W (.c q) (.v v) i).symm)
    refine Eq.trans ?_ (congrArg (e q * ·) (congrArg₂ (· * ·) (Prog.ev_c p μ W q i) (Prog.ev_v p μ W v i)).symm)
    show e q * μ.κ q * coord (p.exec p.zeroVec μ W i) v = e q * (μ.κ q * coord (p.exec p.zeroVec μ W i) v)
    ring
  | act k y ih =>
    intro h hb i
    cases k <;> simp [Expr.homog] at h
    have hf : 0 ≤ y.facK e tg := Expr.facK_nonneg he htg y
    refine (Prog.ev_act p (μ.scaleκ e) W .relu y i).trans ?_
    refine Eq.trans (congrArg (Kernel.fn .relu) (ih h hb i)) ?_
    refine Eq.trans ?_ (congrArg (y.facK e tg * ·) (Prog.ev_act p μ W .relu y i).symm)
    simp only [Kernel.fn, Ops.relu_real]
    rw [← mul_zero (y.facK e tg), ← mul_max_of_nonneg _ _ hf]
    simp

/-- G-var `j`'s gain when the base constants scale by `e`: its constant's factor times its input's. -/
def Prog.gainK (p : Prog) (e : ℕ → ℝ) (j : ℕ) : ℝ :=
  match p.instrs[j]? with
  | none => 1
  | some ins => e ins.scale * ins.input.facK e (fun i => if h : i < j then p.gainK e i else 1)
termination_by j
decreasing_by exact h

theorem Expr.facK_pos {e tg : ℕ → ℝ} (he : ∀ q, 0 < e q) (hg : ∀ j, 0 < tg j) (x : Expr) :
    0 < x.facK e tg := by
  induction x with
  | g j => exact hg j
  | act k x ih => exact ih
  | vjp k dy x ihd _ => exact ihd
  | mul a b _ _ => cases a <;> cases b <;> first | exact he _ | exact one_pos
  | _ => exact one_pos

theorem Prog.gainK_pos (p : Prog) {e : ℕ → ℝ} (he : ∀ q, 0 < e q) (j : ℕ) : 0 < p.gainK e j := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    rw [Prog.gainK]
    split
    · exact one_pos
    · refine mul_pos (he _) (Expr.facK_pos he (fun i => ?_) _)
      split
      · exact ih i ‹_›
      · exact one_pos

theorem linear_gain {m : ℕ} (a b f : ℝ) (w : Fin m → Fin m → ℝ) (y : Fin m → ℝ) (i : Fin m) :
    Ops.linear (a * f) w (fun j => b * y j) i = a * b * Ops.linear f w y i := by
  simp only [Ops.linear_apply, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem linearT_gain {m : ℕ} (a b f : ℝ) (w : Fin m → Fin m → ℝ) (y : Fin m → ℝ) (i : Fin m) :
    Ops.linearT (a * f) w (fun j => b * y j) i = a * b * Ops.linearT f w y i := by
  simp only [Ops.linearT_apply, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- **The forward G-vars of a homogeneous chain scale with the base constants**: at the model with constants `e_q κ_q`,
    G-var `j` is its gain `Prog.gainK` times the value at `κ`. -/
theorem Prog.ev_gainK (hG : p.Good) {e : ℕ → ℝ} (he : ∀ q, 0 < e q) (hh : p.atInit.homog p.forward = true)
    (W : Idx (p.matrices μ) n → ℝ) :
    ∀ j < p.forward, ∀ i, p.ev p.zeroVec (μ.scaleκ e) W (.g j) i = p.atInit.gainK e j * p.ev p.zeroVec μ W (.g j) i := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj i
    have hlt : j < p.instrs.length := lt_of_lt_of_le hj hG.fwd
    obtain ⟨m, sc, e', hk, hm, hb⟩ := hG.instr j hlt
    have hmM : m < p.matrices μ := lt_trans hm Prog.matrices_gt
    have hnf : ¬ p.forward ≤ j := not_le.2 hj
    have hdf : decide (p.forward ≤ j) = false := decide_eq_false hnf
    have hk' : p.atInit.instrs[j]? = some (Instr.mk m false sc (e'.init p.zeroVec) false) := by
      rw [hdf] at hk
      rw [p.atInit_instr hk]
    have hhom : (e'.init p.zeroVec).homog j = true := Prog.homog_instr (p := p.atInit) hj (Prog.homog_le hj.le hh) hk'
    have hb' : (e'.init p.zeroVec).Below j p.vecs.length false := by rw [hdf] at hb; exact hb.init _
    have hev : ∀ x, p.ev p.zeroVec (μ.scaleκ e) W e' x =
        (e'.init p.zeroVec).facK e (fun i => if h : i < j then p.atInit.gainK e i else 1) * p.ev p.zeroVec μ W e' x := fun x => by
      rw [← p.ev_init (μ.scaleκ e) W e', ← p.ev_init μ W e']
      exact Prog.ev_facK e (fun q => (he q).le) _ W (fun y hy x' => by
        simp only [hy, ↓reduceDIte]
        exact ih y hy (lt_trans hy hj) x')
        (fun y => by
          by_cases hy : y < j
          · simpa [hy] using (Prog.gainK_pos p.atInit he y).le
          · simp [hy]) hhom hb' x
    have e1 := Prog.ev_g (z := p.zeroVec) p (μ.scaleκ e) W hG.wf hk hmM hb i
    have e2 := Prog.ev_g (z := p.zeroVec) p μ W hG.wf hk hmM hb i
    rw [ite_eq_right hnf] at e1 e2
    have hκ : (μ.scaleκ e).κ sc * (1 / Real.sqrt n) = e sc * (μ.κ sc * (1 / Real.sqrt n)) :=
      mul_assoc _ _ _
    have hgk : p.atInit.gainK e j =
        e sc * (e'.init p.zeroVec).facK e (fun i => if h : i < j then p.atInit.gainK e i else 1) := by
      rw [Prog.gainK, hk']
    refine e1.trans ((congrArg (fun f => Ops.linear f (blk W ⟨m, hmM⟩)
      (fun j => p.ev p.zeroVec (μ.scaleκ e) W e' j) i) hκ).trans
      ((congrArg (fun y => Ops.linear (e sc * (μ.κ sc * (1 / Real.sqrt n))) (blk W ⟨m, hmM⟩) y i)
        (funext hev)).trans ?_))
    refine (linear_gain _ _ _ _ _ i).trans ?_
    rw [hgk, e2]

/-- The seed at a constant loss gradient does not read the base constants. -/
theorem Prog.seed_unit_scaleκ (hG : p.Good) (e : ℕ → ℝ) (v : Fin μ.dOut → ℝ)
    (W : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.ev p.zeroVec ((μ.scaleκ e).unit v) W .seed i = p.ev p.zeroVec (μ.unit v) W .seed i :=
  (Prog.seed_unit (μ := μ.scaleκ e) hG v W i).trans <|
    (Finset.sum_congr rfl fun r _ =>
      congrArg (v r * ·) (Prog.exec_v_resc0 _ _ W (Prog.ro_lt_vectors r.2) i)).trans
      (Prog.seed_unit hG v W i).symm

/-- A backward base reads with its gain: the seed atom's constant factor, or its G-var's. -/
theorem Prog.base_gainK (hG : p.Good) {e : ℕ → ℝ} (W : Idx (p.matrices μ) n → ℝ) (v : Fin μ.dOut → ℝ)
    {ok okH : ℕ → Bool} {tg : ℕ → ℝ}
    (hok : ∀ j, okH j = true → ∀ i, p.ev p.zeroVec ((μ.scaleκ e).unit v) W (.g j) i = tg j * p.ev p.zeroVec (μ.unit v) W (.g j) i)
    {d : Expr} (hd : d.cotBase p.params.length ok = true) (hdd : d.cotDeps okH = true) (i : Fin n) :
    p.ev p.zeroVec ((μ.scaleκ e).unit v) W d i = d.facK e tg * p.ev p.zeroVec (μ.unit v) W d i := by
  cases d with
  | g j => exact hok j hdd i
  | mul a c =>
    cases a <;> cases c <;> simp [Expr.cotBase] at hd
    rename_i q
    exact (Prog.ev_mulc p ((μ.scaleκ e).unit v) W q .seed i).trans <|
      (congrArg (((μ.scaleκ e).unit v).κ q * ·) (Prog.seed_unit_scaleκ hG e v W i)).trans <|
        (mul_assoc (e q) (μ.κ q) _).trans (congrArg (e q * ·) (Prog.ev_mulc p (μ.unit v) W q .seed i).symm)
  | _ => simp [Expr.cotBase] at hd

/-- A backward input reads with its gain, the relu VJPs' derivatives unchanged by a positive forward gain. -/
theorem Prog.cot_gainK (hG : p.Good) {e : ℕ → ℝ} (he : ∀ q, 0 < e q) (hh : p.atInit.homog p.forward = true)
    (W : Idx (p.matrices μ) n → ℝ) (v : Fin μ.dOut → ℝ) {ok okH : ℕ → Bool} {tg : ℕ → ℝ}
    (hok : ∀ j, okH j = true → ∀ i, p.ev p.zeroVec ((μ.scaleκ e).unit v) W (.g j) i = tg j * p.ev p.zeroVec (μ.unit v) W (.g j) i)
    {x : Expr} (hx : x.cot p.params.length p.vecs.length p.forward ok = true) (hc : x.cotHom p.forward = true)
    (hd : x.cotDeps okH = true) (i : Fin n) :
    p.ev p.zeroVec ((μ.scaleκ e).unit v) W x i = x.facK e tg * p.ev p.zeroVec (μ.unit v) W x i := by
  cases x with
  | vjp k dy xx =>
    simp only [Expr.cot, Bool.and_eq_true] at hx
    cases k <;> simp only [Expr.cotHom, Bool.false_eq_true] at hc
    obtain ⟨l, hl⟩ := Expr.gauss_leaves hx.2
    have hb := Expr.leaves_below hl
    have hpl := Expr.leaves_plain hl
    have hxν : p.ev p.zeroVec ((μ.scaleκ e).unit v) W xx i = xx.facK e (p.atInit.gainK e) * p.ev p.zeroVec μ W xx i :=
      (Prog.ev_unit_expr (μ := μ.scaleκ e) v W (Prog.fwd_unit (μ := μ.scaleκ e) hG v W)
        (fun x' hx' i' => Prog.exec_v_unit (μ := μ.scaleκ e) v W (Prog.vecs_lt_vectors hx') i') hb hpl i).trans
        (Prog.ev_facK e (fun q => (he q).le) (p.atInit.gainK e) W (fun j hj x => Prog.ev_gainK hG he hh W j hj x)
          (fun j => (Prog.gainK_pos p.atInit he j).le) hc hb i)
    have hxμ : p.ev p.zeroVec (μ.unit v) W xx i = p.ev p.zeroVec μ W xx i :=
      Prog.ev_unit_expr v W (Prog.fwd_unit hG v W)
        (fun x' hx' i' => Prog.exec_v_unit v W (Prog.vecs_lt_vectors hx') i') hb hpl i
    have hpos := Expr.facK_pos he (Prog.gainK_pos p.atInit he) xx
    have hdy := Prog.base_gainK hG W v hok hx.1 hd i
    refine (Prog.ev_vjp p ((μ.scaleκ e).unit v) W Kernel.relu dy xx i).trans <|
      (congrArg₂ Kernel.relu.vjp hdy (hxν.trans (congrArg (xx.facK e (p.atInit.gainK e) * ·) hxμ.symm))).trans <|
        Eq.trans ?_ (congrArg (dy.facK e tg * ·) (Prog.ev_vjp p (μ.unit v) W Kernel.relu dy xx i).symm)
    simp only [Kernel.vjp, Ops.reluVjp_real, mul_pos_iff_of_pos_left hpos]
    split_ifs <;> simp
  | _ =>
    exact Prog.base_gainK hG W v hok (by simpa [Expr.cot] using hx) hd i

/-- **The backward G-vars of a `bwdHom` chain scale with the base constants**: at every constant seed, G-var `j` of the
    model with constants `e_q κ_q` is its gain `Prog.gainK` times its value at `κ`. -/
theorem Prog.bwd_gainK (hG : p.Good) {e : ℕ → ℝ} (he : ∀ q, 0 < e q) (W : Idx (p.matrices μ) n → ℝ)
    (v : Fin μ.dOut → ℝ) :
    ∀ j, p.atInit.bwdHom j = true → ∀ i,
      p.ev p.zeroVec ((μ.scaleκ e).unit v) W (.g j) i = p.atInit.gainK e j * p.ev p.zeroVec (μ.unit v) W (.g j) i := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj i
    have hok := Prog.bwdHom_ok hj
    have hj' := hj
    unfold Prog.bwdHom at hj'
    rcases hins : p.instrs[j]? with _ | ins
    · simp [Prog.atInit, hins] at hj'
    rw [p.atInit_instr hins] at hj'
    simp only [Bool.and_eq_true] at hj'
    obtain ⟨⟨⟨-, hh⟩, hch⟩, hdp⟩ := hj'
    have hok' := hok
    unfold Prog.bwdOk at hok'
    rw [p.atInit_instr hins, Bool.and_eq_true] at hok'
    obtain ⟨hd, hcot⟩ := hok'
    have hfw : p.forward ≤ j := (of_decide_eq_true hd).1
    have hlt : j < p.instrs.length := (List.getElem?_eq_some_iff.1 hins).1
    obtain ⟨m, sc, e', hk, hm, hb⟩ := hG.instr j hlt
    have hmM : m < p.matrices μ := lt_trans hm Prog.matrices_gt
    rw [hk] at hins
    cases hins
    have hrow : ∀ x, p.ev p.zeroVec ((μ.scaleκ e).unit v) W e' x =
        (e'.init p.zeroVec).facK e (fun i => if h : i < j then p.atInit.gainK e i else 1) *
          p.ev p.zeroVec (μ.unit v) W e' x := fun x => by
      rw [← p.ev_init ((μ.scaleκ e).unit v) W e', ← p.ev_init (μ.unit v) W e']
      exact Prog.cot_gainK hG he hh W v (okH := fun j' => if j' < j then p.atInit.bwdHom j' else false)
        (fun j' hj'' x' => by
          by_cases hlt' : j' < j
          · simpa [hlt'] using ih j' hlt' (by simpa [hlt'] using hj'') x'
          · simp [hlt'] at hj'') (by simpa using hcot) hch hdp x
    have hκ : ((μ.scaleκ e).unit v).κ sc * (1 / Real.sqrt n) = e sc * (μ.κ sc * (1 / Real.sqrt n)) :=
      mul_assoc _ _ _
    have hgk : p.atInit.gainK e j =
        e sc * (e'.init p.zeroVec).facK e (fun i => if h : i < j then p.atInit.gainK e i else 1) := by
      rw [Prog.gainK, p.atInit_instr hk]
    have e1 := Prog.ev_g (z := p.zeroVec) p ((μ.scaleκ e).unit v) W hG.wf hk hmM hb i
    have e2 := Prog.ev_g (z := p.zeroVec) p (μ.unit v) W hG.wf hk hmM hb i
    rw [ite_eq_left (by simpa using hfw)] at e1 e2
    refine e1.trans ((congrArg (fun f => Ops.linearT f (blk W ⟨m, hmM⟩)
      (fun x => p.ev p.zeroVec ((μ.scaleκ e).unit v) W e' x) i) hκ).trans
      ((congrArg (fun y => Ops.linearT (e sc * (μ.κ sc * (1 / Real.sqrt n))) (blk W ⟨m, hmM⟩) y i)
        (funext hrow)).trans ?_))
    refine (linearT_gain _ _ _ _ _ i).trans ?_
    rw [hgk, e2]
    rfl

/-- **A marked backward row scales with the base constants**: at every constant seed, its value at the model with
    constants `e_q κ_q` is its gain times its value at `κ`. -/
theorem Prog.val_gainK (hG : p.Good) {e : ℕ → ℝ} (he : ∀ q, 0 < e q) {t : String} {r : Row}
    (hfind : p.rows.find? (fun r => r.tensor == t && r.backward) = some r)
    (hrow : (∃ j, r.expr.init p.zeroVec = .g j ∧ p.atInit.bwdHom j = true) ∨
      ∃ k, r.expr.init p.zeroVec = .mul (.c k) .seed ∧ k < p.params.length)
    (W : Idx (p.matrices μ) n → ℝ) (v : Fin μ.dOut → ℝ) (x : Fin n) :
    p.val p.zeroVec ((μ.scaleκ e).unit v) W t true x =
      (r.expr.init p.zeroVec).facK e (p.atInit.gainK e) * p.val p.zeroVec (μ.unit v) W t true x := by
  refine (Prog.val_backward (μ := (μ.scaleκ e).unit v) W t x hfind).trans <|
    (p.ev_init ((μ.scaleκ e).unit v) W r.expr x).symm.trans <| Eq.trans ?_ <|
      congrArg ((r.expr.init p.zeroVec).facK e (p.atInit.gainK e) * ·)
        ((p.ev_init (μ.unit v) W r.expr x).trans (Prog.val_backward (μ := μ.unit v) W t x hfind).symm)
  rcases hrow with ⟨j, hj, hok⟩ | ⟨k, hk, hkl⟩
  · rw [hj]
    exact Prog.bwd_gainK hG he W v j hok x
  · rw [hk]
    exact Prog.base_gainK hG W v (ok := fun _ => false) (okH := fun _ => false) (tg := p.atInit.gainK e)
      (fun _ h => by cases h) (by simp [Expr.cotBase, hkl]) rfl x

/-- The abc rescalings with a gain: base constants `κ' n q` and draw factors `τ n q` whose product is `e n q` times
    the base constant (`e = 1` the abc-symmetry), learning rates `τ² η`. -/
structure BwdClass (μ : Model) (κ' η' τ e : ℕ → ℕ → ℝ) : Prop where
  pos : ∀ n q, 0 < e n q
  κ : ∀ n q, κ' n q * τ n q = e n q * μ.κ q
  η : ∀ n q, η' n q = τ n q ^ 2 * μ.η q

/-- A marked backward row, at the rescaled model and scaled draws, has its mean square over `n · F²` converge to a
    positive limit, `F` the product of the constants' factors along its chain (`Prog.gainK`). -/
def BwdLift (p : Prog) (μ : Model) {I : (ℕ → ℝ≥0∞) → Prop} (κ' η' τ e : ℕ → ℕ → ℝ)
    (t : String) : Prop :=
  ∃ r : Row, p.rows.find? (fun r => r.tensor == t && r.backward) = some r ∧
    (∀ n, 0 < (r.expr.init p.zeroVec).facK (e n) (p.atInit.gainK (e n))) ∧ ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W =>
        (∑ x, p.val p.zeroVec (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor μ.dOut (τ n)) W) t true x ^ 2) /
          (n * (r.expr.init p.zeroVec).facK (e n) (p.atInit.gainK (e n)) ^ 2)) L

/-- **The backward lift.** At a marked op, the rescaled model's backward row is `F n` times the seed-weighted sum of the
    unit-seed rows at `μ` (`Prog.val_gainK`, `Prog.val_seed_linear`; the readout multiplier sits in the seeds' rows, so
    the loss gradient `s_n` enters once). If `s_n` converges to a nonzero `sinf`, its mean square over `n F²` converges
    to the positive form `sinfᵀ K sinf`. -/
theorem bwdLimitOps_lift {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .backward)[i]? = some true) (μ : Model) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) {κ' η' τ e : ℕ → ℕ → ℝ}
    (hcl : BwdClass μ κ' η' τ e) (sinf : Fin μ.dOut → ℝ) (hsinf : sinf ≠ 0)
    (hs : ∀ k, CvI I (matsLaw (p.matrices μ)) (fun n W => μ.loss (fun r' => κ' n p.scale *
      p.out p.zeroVec (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor μ.dOut (τ n)) W) r') k) (sinf k)) :
    ∃ g t, c.ops[i]? = some g ∧ g.ins = [t] ∧ BwdLift (I := I) p μ κ' η' τ e t := by
  obtain ⟨hU, -, -, -, g, t, r, hg, hins, hfind, hrow⟩ := bwdLimitOps_row hc hi
  obtain ⟨g', t', hg', hins', K, hK, hKpos⟩ := bwdLimitOps_gram hc hi μ hκ hI
  obtain rfl : g' = g := Option.some.inj (hg'.symm.trans hg)
  obtain rfl : t' = t := List.singleton_inj.1 (hins'.symm.trans hins)
  have hG := compile_good hc (Prog.unshared_plain hU)
  refine ⟨g', t', hg, hins, r, hfind, fun n => Expr.facK_pos (hcl.pos n) (Prog.gainK_pos p.atInit (hcl.pos n)) _, ?_⟩
  set F : ℕ → ℝ := fun n => (r.expr.init p.zeroVec).facK (e n) (p.atInit.gainK (e n)) with hF
  set S : ∀ n, (Idx (p.matrices μ) n → ℝ) → Fin μ.dOut → ℝ := fun n W k =>
    μ.loss (fun r' => κ' n p.scale *
    p.out p.zeroVec (μ.rescale (κ' n) (η' n)) (n := n) (scaleDraw (p.factor μ.dOut (τ n)) W) r') k with hS
  have key : ∀ (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) (x : Fin n),
      p.val p.zeroVec (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor μ.dOut (τ n)) W) t' true x =
        ∑ k, (F n * S n W k) * p.val p.zeroVec (μ.unit (Pi.single k 1)) W t' true x := fun n W x => by
    have h1 : p.val p.zeroVec (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor μ.dOut (τ n)) W) t' true x =
        p.val p.zeroVec (μ.scaleκ (e n)) W t' true x :=
      Prog.sgd_val (μ := μ.scaleκ (e n)) hc (Prog.unshared_plain hU) (τ n) (hcl.κ n) (hcl.η n) W 0 t' true x
    have h4 : ∀ k : Fin μ.dOut, p.gradAt (μ.scaleκ (e n)) W k = S n W k := fun k =>
      congrArg (fun a => μ.loss a k) (funext fun r' =>
        (Prog.sgd_out (μ := μ.scaleκ (e n)) hc (Prog.unshared_plain hU) (τ n) (hcl.κ n) (hcl.η n) W 0 r').symm)
    refine h1.trans ((Prog.val_seed_linear (μ := μ.scaleκ (e n)) hG hfind hrow W x).trans
      (Finset.sum_congr rfl fun k _ => ((congrArg₂ (· * ·) (h4 k)
        (Prog.val_gainK hG (hcl.pos n) hfind hrow W (Pi.single k 1) x)).trans (by ring))))
  have ms : ∀ (n : ℕ) (W : Idx (p.matrices μ) n → ℝ),
      (∑ x, p.val p.zeroVec (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor μ.dOut (τ n)) W) t' true x ^ 2) /
          (n * F n ^ 2) =
        ∑ k, ∑ l, S n W k * S n W l * ((∑ x, p.val p.zeroVec (μ.unit (Pi.single k 1)) W t' true x *
          p.val p.zeroVec (μ.unit (Pi.single l 1)) W t' true x) / n) := fun n W => by
    have hF2 : F n ^ 2 ≠ 0 := (pow_pos (Expr.facK_pos (hcl.pos n) (Prog.gainK_pos p.atInit (hcl.pos n)) _) 2).ne'
    have hx : ∀ x, p.val p.zeroVec (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor μ.dOut (τ n)) W) t' true x ^ 2 =
        (∑ k, (F n * S n W k) * p.val p.zeroVec (μ.unit (Pi.single k 1)) W t' true x) ^ 2 := fun x => by rw [key n W x]
    simp only [hx]
    rw [← div_div, ms_expand (fun k => F n * S n W k) (fun k x => p.val p.zeroVec (μ.unit (Pi.single k 1)) W t' true x),
      div_eq_iff hF2, Finset.sum_mul]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun l _ => by ring
  refine ⟨∑ k, ∑ l, sinf k * sinf l * K k l, ?_, ?_⟩
  · exact hKpos sinf hsinf
  · have hsum := CvI.finset_sum hI.toRateClosed Finset.univ fun k _ =>
      CvI.finset_sum hI.toRateClosed Finset.univ fun l _ =>
        (((hs k).mul hI.toRateClosed (hs l)).mul hI.toRateClosed (hK k l))
    exact CvI.congr (fun n W => (ms n W).symm) hsum

/-- **The lift at a vanishing readout, for a proved loss law** (cross-entropy at class `y`, a nonzero gradient
    `ℓ'(0)`): if the rescaled model's logits `κ' · y_n` tend to zero (the gradient then tends to `ℓ'(0) ≠ 0`),
    the normalised mean square converges to `ℓ'(0)ᵀ K ℓ'(0) > 0`. The case where the logits keep a nonzero spread
    (`s_n` random) is not covered. -/
theorem bwdLimitOps_lift_logits {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .backward)[i]? = some true) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    {κ' η' τ e : ℕ → ℕ → ℝ} (hcl : BwdClass μ κ' η' τ e)
    (hy : ∀ r : Fin μ.dOut, CvI I (matsLaw (p.matrices μ)) (fun n W => κ' n p.scale *
      p.out p.zeroVec (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor μ.dOut (τ n)) W) r) 0) :
    ∃ g t, c.ops[i]? = some g ∧ g.ins = [t] ∧ BwdLift (I := I) p μ κ' η' τ e t := by
  obtain ⟨hℓ, hne⟩ := Model.Proved.loss hc hμ
  refine bwdLimitOps_lift hc hi μ hκ hI hcl (μ.loss 0) ?_ fun k => ?_
  · obtain ⟨r, hr⟩ := hne 0
    exact fun h => hr (congrFun h r)
  · exact CvI.comp_pi hI.toRateClosed (X := fun (r : Fin μ.dOut) n W => κ' n p.scale *
      p.out p.zeroVec (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor μ.dOut (τ n)) W) r) (a := 0) hy
      (fun q : Fin μ.dOut → ℝ => μ.loss q k)
      (((continuous_apply k).comp hℓ).continuousAt)

/-- **The lift for a traced value**: its loss gradient is the constant one, so every rescaling in the class has the
    positive limit. -/
theorem bwdLimitOps_lift_value {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .backward)[i]? = some true) (μ : Model) (hμ : μ.Proved c) (hv : μ.TracedValue)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    {κ' η' τ e : ℕ → ℕ → ℝ} (hcl : BwdClass μ κ' η' τ e) :
    ∃ g t, c.ops[i]? = some g ∧ g.ins = [t] ∧ BwdLift (I := I) p μ κ' η' τ e t := by
  obtain ⟨-, hne⟩ := Model.Proved.loss hc hμ
  refine bwdLimitOps_lift hc hi μ hκ hI hcl (fun _ => 1) ?_ fun k => ?_
  · obtain ⟨r, -⟩ := hne 0
    exact fun h => one_ne_zero (congrFun h r)
  · exact CvI.congr (fun n W => (hv _ k).symm) (CvI.const hI.toRateClosed 1)

/-- **The compiled readout vanishes at `μ`**: `κ_scale · y_r` converges to zero, at any rate ideal. The readout row is
    a fresh Gaussian vector independent of the forward chain (`Prog.mstar_y`), so its moment's limit is zero. -/
theorem Prog.out_cv (h : p.Env μ) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    (r : Fin μ.dOut) :
    CvI I (matsLaw (p.matrices μ)) (fun n W => μ.κ p.scale * p.out p.zeroVec μ W r) 0 := by
  have conv := Tape.converge (t := p.tape p.zeroVec μ.dOut) hI h.loss h.noKink.1
    (Prog.pivots h.unshared h.gaussFwd h.kappa hI) (.mom (p.yStage μ.dOut r)) (.c p.scale)
    (ae_of_all _ fun _ hk => hk) (ae_of_all _ fun _ hk => hk)
  have hy : p.yStage μ.dOut r < (p.denote p.zeroVec μ).K + 1 := by
    have hfl := Prog.unshared_forward h.unshared
    have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length (z := p.zeroVec) μ.dOut hfl
    simp only [Prog.yStage] at *
    omega
  have hm : (p.denote p.zeroVec μ).mstar (p.yStage μ.dOut r) = 0 :=
    Prog.mstar_y h.unshared h.good.readout h.vjpFree r.2
  have hlim : ∫ ξ, (Term.mom (p.yStage μ.dOut r)).eval μ (coord ((p.denote p.zeroVec μ).row (p.denote p.zeroVec μ).K ξ))
      (coord fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).mstar b) 0 *
      (Term.c p.scale).eval μ (coord ((p.denote p.zeroVec μ).row (p.denote p.zeroVec μ).K ξ))
      (coord fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).mstar b) 0 ∂(stdPi (p.denote p.zeroVec μ).K) = 0 := by
    simp only [Term.eval, coord, hy, dite_true, hm, zero_mul, integral_zero]
  refine CvI.congr (fun n W => ?_) (CvI.congr_lim conv hlim)
  have hmy : coord (fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).moment (p.denote p.zeroVec μ).K b n W)
      (p.yStage μ.dOut r) = p.out p.zeroVec μ W r := Prog.moment_y (z := p.zeroVec) p μ W h.good.wf r.2
  refine (congrArg (fun a => (∑ _i : Fin n, a * μ.κ p.scale) / n) hmy).trans ?_
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [Prog.out]
  · simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp

/-- The readout scales with the base constants: `y_r` at the model with constants `e_q κ_q` is the readout expression's
    gain times `y_r` at `κ`. -/
theorem Prog.out_gainK (hG : p.Good) {e : ℕ → ℝ} (he : ∀ q, 0 < e q) (hh : p.atInit.homog p.forward = true)
    (hro : p.atInit.readout.homog p.forward = true) (W : Idx (p.matrices μ) n → ℝ) (r : Fin μ.dOut) :
    p.out p.zeroVec (μ.scaleκ e) W r = p.atInit.readout.facK e (p.atInit.gainK e) * p.out p.zeroVec μ W r := by
  have hr : ∀ j, p.readRows p.zeroVec (μ.scaleκ e) W r j = p.readRows p.zeroVec μ W r j := fun j =>
    Prog.exec_v_resc0 _ _ W (Prog.ro_lt_vectors r.2) j
  have hev : ∀ j, p.ev p.zeroVec (μ.scaleκ e) W p.readout j =
      p.atInit.readout.facK e (p.atInit.gainK e) * p.ev p.zeroVec μ W p.readout j := fun j => by
    rw [← p.ev_init (μ.scaleκ e) W p.readout, ← p.ev_init μ W p.readout]
    exact Prog.ev_facK e (fun q => (he q).le) (p.atInit.gainK e) W (fun j hj x => Prog.ev_gainK hG he hh W j hj x)
      (fun j => (Prog.gainK_pos p.atInit he j).le) hro (hG.readout.init _) j
  refine (congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun j _ => congrArg₂ (· * ·) (hr j) (hev j))).trans ?_
  unfold Prog.out
  rw [← mul_div_assoc, Finset.mul_sum]
  exact congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun j _ => by ring)

/-- **The lift for a bounded logits gain.** At a marked op of a cross-entropy or traced-value program, any rescaling in
    the class whose logits gain `e_scale · (readout's gain)` stays below a constant `B` has the positive limit: the
    rescaled logits are that gain times `κ y_n` at `μ`, which vanishes (`Prog.out_cv`). -/
theorem bwdLimitOps_lift_bounded {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .backward)[i]? = some true) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    {κ' η' τ e : ℕ → ℕ → ℝ} (hcl : BwdClass μ κ' η' τ e) (B : ℝ)
    (hB : ∀ n, e n p.scale * p.atInit.readout.facK (e n) (p.atInit.gainK (e n)) ≤ B) :
    ∃ g t, c.ops[i]? = some g ∧ g.ins = [t] ∧ BwdLift (I := I) p μ κ' η' τ e t := by
  obtain ⟨hℓ, hne⟩ := Model.Proved.loss hc hμ
  obtain ⟨hU, hK, hh, hro, -⟩ := bwdLimitOps_row hc hi
  have hK' := Prog.kinkFree_iff.1 hK
  have env : p.Env μ :=
    ⟨hU, hK'.1, Expr.vjpFree_init hK'.2.1, compile_good hc (Prog.unshared_plain hU), hκ, hℓ,
      Prog.noKink (μ := μ) hU hK hκ, hne _⟩
  refine bwdLimitOps_lift_logits hc hi μ hμ hκ hI hcl fun r => ?_
  have hG := compile_good hc (Prog.unshared_plain hU)
  have key : ∀ (n : ℕ) (W : Idx (p.matrices μ) n → ℝ), κ' n p.scale *
      p.out p.zeroVec (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor μ.dOut (τ n)) W) r =
      (e n p.scale * p.atInit.readout.facK (e n) (p.atInit.gainK (e n))) * (μ.κ p.scale * p.out p.zeroVec μ W r) :=
      fun n W => by
    have h1 : κ' n p.scale * p.out p.zeroVec (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor μ.dOut (τ n)) W) r =
        (μ.scaleκ (e n)).κ p.scale * p.out p.zeroVec (μ.scaleκ (e n)) W r :=
      Prog.sgd_out (μ := μ.scaleκ (e n)) hc (Prog.unshared_plain hU) (τ n) (hcl.κ n) (hcl.η n) W 0 r
    refine h1.trans ?_
    rw [Prog.out_gainK hG (hcl.pos n) hh hro W r]
    show e n p.scale * μ.κ p.scale * _ = _
    ring
  have dom := (CvI.comp hI.toRateClosed (Prog.out_cv env hI r) (fun x => B * |x|)
    (continuous_const.mul continuous_abs).continuousAt).congr_lim (c' := 0) (by simp)
  refine CvI.of_dom hI.toRateClosed (B := fun _ => ∅) (hI.toRateClosed.of_eq_zero fun _ => by simp) dom
    fun n W _ => ?_
  have hGpos : 0 < e n p.scale * p.atInit.readout.facK (e n) (p.atInit.gainK (e n)) :=
    mul_pos (hcl.pos n _) (Expr.facK_pos (hcl.pos n) (Prog.gainK_pos p.atInit (hcl.pos n)) _)
  rw [key n W, abs_mul, abs_of_pos hGpos]
  exact mul_le_mul_of_nonneg_right (hB n) (abs_nonneg _)

end TensorEngine.Core.Netsor
