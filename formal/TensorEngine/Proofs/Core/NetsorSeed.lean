/- The init backward call is linear in the seed (O34, `Core/NetsorLimit.lean`'s backward mask): the backward value at a
   marked op is `Σ_k s_k` times the same program's value at the unit seed `e_k`, `s` the loss gradient at the readout
   (`Prog.val_seed_linear`), so its mean square is a quadratic form in `s` whose Gram matrix converges, with a positive
   form, through fixed-loss applications of the master theorem (`bwdLimitOps_gram`). The backward lift across the LP's
   feasible set reads this. -/
import TensorEngine.Proofs.Core.NetsorBackward

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate
  TensorEngine.Core.Cert

/-- `μ` with the constant loss gradient `s`. -/
def Model.unit (μ : Model) (s : Fin μ.dOut → ℝ) : Model := { μ with loss := fun _ => s }

variable {p : Prog} {μ : Model} {n : ℕ}

theorem Model.unit_unit (s t : Fin μ.dOut → ℝ) : (μ.unit s).unit t = μ.unit t := rfl

/-- The initial columns do not read the loss. -/
theorem Prog.exec_v_unit (s : Fin μ.dOut → ℝ) (W : Idx (p.matrices μ) n → ℝ) {x : ℕ} (hx : x < p.vectors μ)
    (i : Fin n) : coord (p.exec p.zeroVec (μ.unit s) W i) x = coord (p.exec p.zeroVec μ W i) x := by
  cases hz : p.zeroVec x
  case true => exact (Prog.exec_zero p (μ.unit s) W hx hz i).trans (Prog.exec_zero p μ W hx hz i).symm
  have hs := p.stage_vec (z := p.zeroVec) μ.dOut (a := x) hx hz
  have hm : p.mats.length + x < (p.tape p.zeroVec μ.dOut).mats + 1 := by
    unfold Prog.vectors at hx
    simp only [Prog.tape]
    omega
  exact ((p.tape p.zeroVec μ.dOut).row_vec (μ.unit s) W hs hm i).trans ((p.tape p.zeroVec μ.dOut).row_vec μ W hs hm i).symm

theorem Prog.ev_c (p : Prog) {z : ℕ → Bool} (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (q : ℕ) (i : Fin n) :
    p.ev z μ W (.c q) i = μ.κ q := rfl

/-- A seed-free row map reads the same at every constant loss, given its G-vars and columns do. -/
theorem Prog.ev_unit_expr (s : Fin μ.dOut → ℝ) (W : Idx (p.matrices μ) n → ℝ) {gb vb : ℕ}
    (hg : ∀ j < gb, ∀ i, p.ev p.zeroVec (μ.unit s) W (.g j) i = p.ev p.zeroVec μ W (.g j) i)
    (hv : ∀ x < vb, ∀ i, coord (p.exec p.zeroVec (μ.unit s) W i) x = coord (p.exec p.zeroVec μ W i) x) :
    ∀ {e : Expr}, e.Below gb vb false → e.plain = true → ∀ i, p.ev p.zeroVec (μ.unit s) W e i = p.ev p.zeroVec μ W e i := by
  intro e
  induction e with
  | g j => exact fun h _ i => hg j h i
  | v j => exact fun h _ i => (Prog.ev_v p (μ.unit s) W j i).trans ((hv j h i).trans (Prog.ev_v p μ W j i).symm)
  | c q => exact fun _ _ i => (Prog.ev_c p (μ.unit s) W q i).trans (Prog.ev_c p μ W q i).symm
  | act k e ih => exact fun h hp i =>
    (Prog.ev_act p (μ.unit s) W k e i).trans <|
      ((congrArg k.fn (ih h hp i)).trans (Prog.ev_act p μ W k e i).symm)
  | vjp k d x ihd ihx => exact fun h hp i =>
    have hp := Bool.and_eq_true_iff.1 hp
    (Prog.ev_vjp p (μ.unit s) W k d x i).trans <|
      ((congrArg₂ k.vjp (ihd h.1 hp.1 i) (ihx h.2 hp.2 i)).trans (Prog.ev_vjp p μ W k d x i).symm)
  | add a b iha ihb => exact fun h hp i =>
    have hp := Bool.and_eq_true_iff.1 hp
    (Prog.ev_add p (μ.unit s) W a b i).trans <|
      ((congrArg₂ (· + ·) (iha h.1 hp.1 i) (ihb h.2 hp.2 i)).trans (Prog.ev_add p μ W a b i).symm)
  | mul a b iha ihb => exact fun h hp i =>
    have hp := Bool.and_eq_true_iff.1 hp
    (Prog.ev_mul p (μ.unit s) W a b i).trans <|
      ((congrArg₂ (· * ·) (iha h.1 hp.1 i) (ihb h.2 hp.2 i)).trans (Prog.ev_mul p μ W a b i).symm)
  | seed => exact fun h => absurd h Bool.false_ne_true
  | lit q => exact fun _ hp => absurd hp (by simp [Expr.plain])
  | mom b => exact fun _ hp => absurd hp (by simp [Expr.plain])
  | map f e _ => exact fun _ hp => absurd hp (by simp [Expr.plain])

/-- The forward G-vars do not read the loss. -/
theorem Prog.fwd_unit (hG : p.Good) (s : Fin μ.dOut → ℝ) (W : Idx (p.matrices μ) n → ℝ) :
    ∀ j < p.forward, ∀ i, p.ev p.zeroVec (μ.unit s) W (.g j) i = p.ev p.zeroVec μ W (.g j) i := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj i
    have hlt : j < p.instrs.length := lt_of_lt_of_le hj hG.fwd
    obtain ⟨m, sc, e, hk, hm, hb⟩ := hG.instr j hlt
    have hmM : m < p.matrices μ := lt_trans hm Prog.matrices_gt
    have hnf : ¬ p.forward ≤ j := not_le.2 hj
    have hev : ∀ x, p.ev p.zeroVec (μ.unit s) W e x = p.ev p.zeroVec μ W e x := fun x =>
      Prog.ev_unit_expr s W (fun j' hj' i' => ih j' hj' (lt_trans hj' hj) i')
        (fun x' hx' i' => Prog.exec_v_unit s W (Prog.vecs_lt_vectors hx') i') (by simpa [hnf] using hb) (Prog.plain_instr hG.plain hk).2 x
    have e1 := Prog.ev_g (z := p.zeroVec) p (μ.unit s) W hG.wf hk hmM hb i
    have e2 := Prog.ev_g (z := p.zeroVec) p μ W hG.wf hk hmM hb i
    rw [ite_eq_right hnf] at e1 e2
    refine e1.trans (Eq.trans ?_ e2.symm)
    simp only [hev]
    rfl

theorem Prog.readRows_unit (s : Fin μ.dOut → ℝ) (W : Idx (p.matrices μ) n → ℝ) (r : Fin μ.dOut) (i : Fin n) :
    p.readRows p.zeroVec (μ.unit s) W r i = p.readRows p.zeroVec μ W r i :=
  Prog.exec_v_unit s W (Prog.ro_lt_vectors r.2) i

/-- The loss gradient at the readout: the coefficients of the seed's readout rows. -/
def Prog.gradAt (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (r : Fin μ.dOut) : ℝ :=
  μ.loss (fun r' => μ.κ p.scale * p.out p.zeroVec μ W r') r

/-- The seed at a constant loss gradient `v` is `Σ_r v_r u_r`. -/
theorem Prog.seed_unit (hG : p.Good) (v : Fin μ.dOut → ℝ) (W : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.ev p.zeroVec (μ.unit v) W .seed i = ∑ r, v r * p.readRows p.zeroVec μ W r i :=
  (Prog.ev_seed (μ := μ.unit v) hG W i).trans (Finset.sum_congr rfl fun r _ =>
    congrArg (v r * ·) (Prog.readRows_unit v W r i))

/-- **The seed is linear in the loss gradient**: the seed is the gradient's combination of the unit seeds. -/
theorem Prog.seed_linear (hG : p.Good) (W : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.ev p.zeroVec μ W .seed i = ∑ k, p.gradAt μ W k * p.ev p.zeroVec (μ.unit (Pi.single k 1)) W .seed i := by
  have h := Prog.ev_seed (z := p.zeroVec) hG W i
  refine h.trans (Finset.sum_congr rfl fun k _ => ?_)
  rw [Prog.seed_unit hG _ W i]
  simp [Pi.single_apply, Prog.gradAt]

theorem Kernel.vjp_comb (k : Kernel) {d : ℕ} (c a : Fin d → ℝ) (x : ℝ) :
    k.vjp (∑ r, c r * a r) x = ∑ r, c r * k.vjp (a r) x := by
  cases k
  · simp only [Kernel.vjp, Ops.reluVjp]
    split_ifs
    · rfl
    · simp
  · simp only [Kernel.vjp, Ops.tanhVjp, Finset.sum_mul]
    exact Finset.sum_congr rfl fun r _ => by ring
  · simp only [Kernel.vjp, Ops.siluVjp, Finset.sum_mul]
    exact Finset.sum_congr rfl fun r _ => by ring

theorem linearT_comb {m d : ℕ} (f : ℝ) (w : Fin m → Fin m → ℝ) (c : Fin d → ℝ)
    (y : Fin d → Fin m → ℝ) (i : Fin m) :
    Ops.linearT f w (fun x => ∑ k, c k * y k x) i = ∑ k, c k * Ops.linearT f w (y k) i := by
  simp only [Ops.linearT_apply, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun x _ => by ring

theorem Expr.leaves_below {np nv b : ℕ} {e : Expr} {l : List Expr} (h : e.leaves np nv b = some l) :
    e.Below b nv false := by
  induction e generalizing l with
  | g j => by_cases hj : j < b <;> simp_all [Expr.leaves, Expr.Below]
  | mul a c ihc ihv =>
    cases a <;> cases c <;> simp_all [Expr.leaves, Expr.Below]
  | add x y ihx ihy =>
    simp only [Expr.leaves] at h
    cases hx : x.leaves np nv b <;> cases hy : y.leaves np nv b <;> simp [hx, hy] at h
    exact ⟨ihx hx, ihy hy⟩
  | _ => simp [Expr.leaves] at h

theorem Expr.leaves_plain {np nv b : ℕ} {e : Expr} {l : List Expr} (h : e.leaves np nv b = some l) :
    e.plain = true := by
  induction e generalizing l with
  | g j => rfl
  | mul a c ihc ihv =>
    cases a <;> cases c <;> simp_all [Expr.leaves, Expr.plain]
  | add x y ihx ihy =>
    simp only [Expr.leaves] at h
    cases hx : x.leaves np nv b <;> cases hy : y.leaves np nv b <;> simp [hx, hy] at h
    simp [Expr.plain, ihx hx, ihy hy]
  | _ => simp [Expr.leaves] at h

/-- A Gaussian expression is a sum of leaves. -/
theorem Expr.gauss_leaves {np nv b : ℕ} {e : Expr} (h : e.gauss np nv b = true) : ∃ l, e.leaves np nv b = some l := by
  unfold Expr.gauss at h
  split at h
  · exact ⟨_, ‹_›⟩
  · cases h

/-- A backward instruction's input is linear in the seed, given the earlier backward G-vars it reads are. -/
theorem Prog.cot_linear (hG : p.Good) (W : Idx (p.matrices μ) n → ℝ) {ok : ℕ → Bool}
    (hok : ∀ j, ok j = true → ∀ i, p.ev p.zeroVec μ W (.g j) i =
      ∑ k, p.gradAt μ W k * p.ev p.zeroVec (μ.unit (Pi.single k 1)) W (.g j) i)
    {e : Expr} (he : e.cot p.params.length p.vecs.length p.forward ok = true) (i : Fin n) :
    p.ev p.zeroVec μ W e i = ∑ k, p.gradAt μ W k * p.ev p.zeroVec (μ.unit (Pi.single k 1)) W e i := by
  have base : ∀ {d : Expr}, d.cotBase p.params.length ok = true → p.ev p.zeroVec μ W d i =
      ∑ k, p.gradAt μ W k * p.ev p.zeroVec (μ.unit (Pi.single k 1)) W d i := by
    intro d hd
    cases d with
    | g j => exact hok j hd i
    | mul a c =>
      cases a <;> cases c <;> simp [Expr.cotBase] at hd
      rw [Prog.ev_mulc p μ W _ _ i, Prog.seed_linear hG W i, Finset.mul_sum]
      exact Finset.sum_congr rfl fun k _ => by
        rw [Prog.ev_mulc p (μ.unit (Pi.single k 1)) W _ _ i]
        show _ = p.gradAt μ W k * (μ.κ _ * _)
        ring
    | _ => simp [Expr.cotBase] at hd
  cases e with
  | vjp k dy x =>
    simp only [Expr.cot, Bool.and_eq_true] at he
    obtain ⟨l, hl⟩ := Expr.gauss_leaves he.2
    have hx : ∀ v, p.ev p.zeroVec (μ.unit v) W x i = p.ev p.zeroVec μ W x i := fun v =>
      Prog.ev_unit_expr v W (Prog.fwd_unit hG v W)
        (fun x' hx' i' => Prog.exec_v_unit v W (Prog.vecs_lt_vectors hx') i') (Expr.leaves_below hl)
        (Expr.leaves_plain hl) i
    rw [Prog.ev_vjp p μ W k dy x i, base he.1, Kernel.vjp_comb]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Prog.ev_vjp p (μ.unit (Pi.single r 1)) W k dy x i, hx]
  | _ => simpa [Expr.cot] using base (by simpa [Expr.cot] using he)

/-- Every backward G-var the backward mask accepts is linear in the seed. -/
theorem Prog.bwd_linear (hG : p.Good) (W : Idx (p.matrices μ) n → ℝ) :
    ∀ j, p.atInit.bwdOk j = true → ∀ i, p.ev p.zeroVec μ W (.g j) i =
      ∑ k, p.gradAt μ W k * p.ev p.zeroVec (μ.unit (Pi.single k 1)) W (.g j) i := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj i
    have hj' := hj
    unfold Prog.bwdOk at hj'
    rcases hins : p.instrs[j]? with _ | ins
    · simp [Prog.atInit, hins] at hj'
    rw [p.atInit_instr hins, Bool.and_eq_true] at hj'
    have hlt : j < p.instrs.length := (List.getElem?_eq_some_iff.1 hins).1
    obtain ⟨m, sc, e, hk, hm, hb⟩ := hG.instr j hlt
    have hmM : m < p.matrices μ := lt_trans hm Prog.matrices_gt
    obtain ⟨hd, hcot⟩ := hj'
    have hfw : p.forward ≤ j := (of_decide_eq_true hd).1
    rw [hk] at hins
    cases hins
    have hrow : ∀ x, p.ev p.zeroVec μ W e x = ∑ k, p.gradAt μ W k * p.ev p.zeroVec (μ.unit (Pi.single k 1)) W e x := fun x => by
      rw [← p.ev_init μ W e]
      simp only [← p.ev_init (μ.unit _) W e]
      exact Prog.cot_linear hG W (ok := fun j' => if j' < j then p.atInit.bwdOk j' else false) (fun j' hj'' x' => by
        by_cases hlt' : j' < j
        · exact ih j' hlt' (by simpa [hlt'] using hj'') x'
        · simp [hlt'] at hj'') (by simpa using hcot) x
    have e1μ := Prog.ev_g (z := p.zeroVec) p μ W hG.wf hk hmM hb i
    rw [ite_eq_left (by simpa using hfw)] at e1μ
    rw [e1μ]
    simp only [hrow]
    rw [linearT_comb]
    refine Finset.sum_congr rfl fun k _ => ?_
    have e1k := Prog.ev_g (z := p.zeroVec) p (μ.unit (Pi.single k 1)) W hG.wf hk hmM hb i
    rw [ite_eq_left (by simpa using hfw)] at e1k
    rw [e1k]
    rfl

/-- **The backward value at a marked row is linear in the seed**: the gradient's combination of its values at the unit
    seeds. -/
theorem Prog.val_seed_linear (hG : p.Good) {t : String} {r : Row}
    (hfind : p.rows.find? (fun r => r.tensor == t && r.backward) = some r)
    (hrow : (∃ j, r.expr.init p.zeroVec = .g j ∧ p.atInit.bwdHom j = true) ∨
      ∃ k, r.expr.init p.zeroVec = .mul (.c k) .seed ∧ k < p.params.length)
    (W : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.val p.zeroVec μ W t true i = ∑ k, p.gradAt μ W k * p.val p.zeroVec (μ.unit (Pi.single k 1)) W t true i := by
  rw [Prog.val_backward W t i hfind, ← p.ev_init μ W r.expr]
  have hu : ∀ k : Fin μ.dOut, p.val p.zeroVec (μ.unit (Pi.single k 1)) W t true i =
      p.ev p.zeroVec (μ.unit (Pi.single k 1)) W (r.expr.init p.zeroVec) i := fun k =>
    (Prog.val_backward (μ := μ.unit (Pi.single k 1)) W t i hfind).trans
      (p.ev_init (μ.unit (Pi.single k 1)) W r.expr i).symm
  simp only [hu]
  rcases hrow with ⟨j, hj, hok⟩ | ⟨k, hk, hkl⟩
  · rw [hj]
    exact Prog.bwd_linear hG W j (Prog.bwdHom_ok hok) i
  · rw [hk]
    exact Prog.cot_linear hG W (ok := fun _ => false) (fun _ h => by cases h)
      (by simp [Expr.cot, Expr.cotBase, hkl]) i

/-- The mean square of a bilinear combination of two rows is the quadratic form in its Gram matrix. -/
theorem ms_expand {d : ℕ} (v : Fin d → ℝ) (B : Fin d → Fin n → ℝ) :
    (∑ x, (∑ k, v k * B k x) ^ 2) / n = ∑ k, ∑ l, v k * v l * ((∑ x, B k x * B l x) / n) := by
  have h : ∀ x, (∑ k, v k * B k x) ^ 2 = ∑ k, ∑ l, v k * v l * (B k x * B l x) := fun x => by
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => by ring
  have h2 : ∑ x, ∑ k, ∑ l, v k * v l * (B k x * B l x) = ∑ k, ∑ l, ∑ x, v k * v l * (B k x * B l x) := by
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_comm
  simp only [h]
  rw [h2, Finset.sum_div]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [← Finset.mul_sum]
  ring

/-- **The backward row's Gram matrix at the unit seeds**: at a marked op, the Gram matrix
    `K_n[k,l] = ⟨B_k, B_l⟩ / n` of the backward values at the unit seeds `e_k` converges entrywise to a matrix `K`
    whose quadratic form is positive at every nonzero seed. Each entry is a fixed-loss application of
    `bwdLimitOps_cv` (the cross terms by polarisation through the seeds `e_k + e_l`); `Prog.val_seed_linear` makes the
    mean square at any seed `s` the form `sᵀ K_n s`. -/
theorem bwdLimitOps_gram {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .backward)[i]? = some true) (μ : Model) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ g t, c.ops[i]? = some g ∧ g.ins = [t] ∧ ∃ K : Fin μ.dOut → Fin μ.dOut → ℝ,
      (∀ k l, CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec (μ.unit (Pi.single k 1)) W t true x *
        p.val p.zeroVec (μ.unit (Pi.single l 1)) W t true x) / n) (K k l)) ∧
      ∀ v : Fin μ.dOut → ℝ, v ≠ 0 → 0 < ∑ k, ∑ l, v k * v l * K k l := by
  obtain ⟨hU, -, -, -, g, t, r, hg, hins, hfind, hrow⟩ := bwdLimitOps_row hc hi
  have hG := compile_good hc (Prog.unshared_plain hU)
  have lim : ∀ w : Fin μ.dOut → ℝ, ∃ L : ℝ, w ≠ 0 → 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec (μ.unit w) W t true x ^ 2) / n) L := by
    intro w
    by_cases hw : w = 0
    · exact ⟨0, fun h => absurd hw h⟩
    obtain ⟨r0, hr0⟩ : ∃ r0, w r0 ≠ 0 := by
      by_contra hne
      push Not at hne
      exact hw (funext hne)
    obtain ⟨g', t', hg', hins', L, hL, cv⟩ := bwdLimitOps_cv hc hi (μ.unit w) continuous_const ⟨r0, hr0⟩ hκ hI
    obtain rfl : g' = g := Option.some.inj (hg'.symm.trans hg)
    obtain rfl : t' = t := List.singleton_inj.1 (hins'.symm.trans hins)
    exact ⟨L, fun _ => ⟨hL, cv⟩⟩
  choose L hL using lim
  have lin : ∀ w : Fin μ.dOut → ℝ, ∀ (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) (x : Fin n),
      p.val p.zeroVec (μ.unit w) W t true x = ∑ k, w k * p.val p.zeroVec (μ.unit (Pi.single k 1)) W t true x := fun w n W x =>
    Prog.val_seed_linear (μ := μ.unit w) hG hfind hrow W x
  have ne : ∀ k l : Fin μ.dOut, (Pi.single k 1 + Pi.single l 1 : Fin μ.dOut → ℝ) ≠ 0 := fun k l h => by
    have := congrFun h k
    simp only [Pi.add_apply, Pi.single_apply, Pi.zero_apply] at this
    split_ifs at this <;> linarith
  have one : ∀ k : Fin μ.dOut, (Pi.single k 1 : Fin μ.dOut → ℝ) ≠ 0 := fun k h => by
    have := congrFun h k
    simp at this
  have pol : ∀ (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) (k l : Fin μ.dOut),
      (∑ x, p.val p.zeroVec (μ.unit (Pi.single k 1)) W t true x * p.val p.zeroVec (μ.unit (Pi.single l 1)) W t true x) / n =
        1 / 2 * ((∑ x, p.val p.zeroVec (μ.unit (Pi.single k 1 + Pi.single l 1)) W t true x ^ 2) / n -
          (∑ x, p.val p.zeroVec (μ.unit (Pi.single k 1)) W t true x ^ 2) / n -
          (∑ x, p.val p.zeroVec (μ.unit (Pi.single l 1)) W t true x ^ 2) / n) := by
    intro n W k l
    have e : ∀ x, p.val p.zeroVec (μ.unit (Pi.single k 1 + Pi.single l 1)) W t true x =
        p.val p.zeroVec (μ.unit (Pi.single k 1)) W t true x + p.val p.zeroVec (μ.unit (Pi.single l 1)) W t true x := fun x => by
      rw [lin]
      simp [add_mul, Finset.sum_add_distrib, Pi.single_apply]
    simp only [e, add_sq, mul_assoc, Finset.sum_add_distrib, ← Finset.mul_sum]
    ring
  have hK : ∀ k l, CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec (μ.unit (Pi.single k 1)) W t true x *
      p.val p.zeroVec (μ.unit (Pi.single l 1)) W t true x) / n)
      (1 / 2 * (L (Pi.single k 1 + Pi.single l 1) - L (Pi.single k 1) - L (Pi.single l 1))) := fun k l =>
    CvI.congr (fun n W => (pol n W k l).symm) ((CvI.const hI.toRateClosed (1 / 2 : ℝ)).mul hI.toRateClosed
      (((hL _ (ne k l)).2.sub hI.toRateClosed (hL _ (one k)).2).sub hI.toRateClosed (hL _ (one l)).2))
  refine ⟨g, t, hg, hins, fun k l => 1 / 2 * (L (Pi.single k 1 + Pi.single l 1) - L (Pi.single k 1) -
    L (Pi.single l 1)), hK, fun v hv => ?_⟩
  have hq : CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec (μ.unit v) W t true x ^ 2) / n)
      (∑ k, ∑ l, v k * v l * (1 / 2 * (L (Pi.single k 1 + Pi.single l 1) - L (Pi.single k 1) -
        L (Pi.single l 1)))) := by
    have hs := CvI.finset_sum hI.toRateClosed Finset.univ fun k _ => CvI.finset_sum hI.toRateClosed Finset.univ
      fun l _ => (CvI.const hI.toRateClosed (v k * v l)).mul hI.toRateClosed (hK k l)
    refine CvI.congr (fun n W => ?_) hs
    simp only [lin v n W, ms_expand]
  have hu := CvP.unique (CvI.of_subset hI.null hq) (CvI.of_subset hI.null (hL v hv).2)
  rw [hu]
  exact (hL v hv).1

end TensorEngine.Core.Netsor
