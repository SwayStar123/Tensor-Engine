/- T SGD steps of a compiled program as one tape (O34 stage 2). The network a compiled program computes, at parameters
   θ (the draw: square matrices, and initial vectors as their matrices' row sums over √n), its SGD run (step sizes
   η_q n^ρ_q, ρ_q the certificate's `sgdRate`; gradients from the program's backward rows, which `compile_sound`
   proves are the VJPs), `train_sound`: `Prog.train`'s rows at step t are the network's at the t-th iterate, for every
   width and draw, and `train_converge`: the master theorem for them. -/
import TensorEngine.Core.NetsorTrain
import TensorEngine.Proofs.Core.NetsorSound

open MeasureTheory TensorEngine.Programs TensorEngine.Rate TensorEngine.Programs.GenX.ParamControlled
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-! ### The checks' facts -/

theorem lrCheck_rate {c : Cert} {p : Prog} (h : lrCheck c p = .ok ()) {q : ℕ} (hq : q ∈ p.lrScales) :
    sgdRate c (p.params[q]?.getD "") = .ok 1 := by
  unfold lrCheck at h
  cases hs : sgdCheck c with
  | error e => simp [hs, bind, Except.bind] at h
  | ok u =>
    cases hf : p.lrScales.find? fun q => (sgdRate c (p.params[q]?.getD "")).toOption != some 1 with
    | some q' =>
      cases he : sgdRate c (p.params[q']?.getD "") <;> simp [hs, hf, he, bind, Except.bind, throw, throwThe,
        MonadExceptOf.throw] at h
    | none =>
      have h1 := List.find?_eq_none.1 hf q hq
      simp only [bne_iff_ne, ne_eq, Decidable.not_not] at h1
      cases he : sgdRate c (p.params[q]?.getD "") <;> simp_all [Except.toOption]

theorem trainCheck_lr {c : Cert} {p : Prog} (h : trainCheck c p = .ok ()) : lrCheck c p = .ok () := by
  unfold trainCheck at h
  cases hl : lrCheck c p with
  | error e => simp [hl, bind, Except.bind] at h
  | ok u => rfl

theorem trainCheck_first {c : Cert} {p : Prog} (h : trainCheck c p = .ok ()) {k : ℕ} (hk : k < p.instrs.length) :
    p.firstUse k = true := by
  unfold trainCheck at h
  rw [trainCheck_lr h] at h
  simp only [bind, Except.bind] at h
  split at h
  · cases h
  split at h
  · cases h
  next hk' =>
    cases hf : (List.range p.instrs.length).find? (!p.firstUse ·) with
    | some k' => exact absurd hf (hk' k')
    | none => simpa using List.find?_eq_none.1 hf k (List.mem_range.2 hk)

/-- A first use is its matrix's use in its orientation. -/
theorem Prog.useOf_self {p : Prog} {k : ℕ} {i : Instr} (hf : p.firstUse k = true) (hk : p.instrs[k]? = some i) :
    p.useOf i.mat i.tr = some i := by
  obtain ⟨hkl, rfl⟩ := List.getElem?_eq_some_iff.1 hk
  simp only [Prog.firstUse, hk, beq_iff_eq] at hf
  obtain ⟨h1, h2⟩ := (List.findIdx_eq hkl).1 hf
  refine List.find?_eq_some_iff_getElem.2 ⟨h1, k, hkl, rfl, fun j hj => ?_⟩
  simp [h2 j hj]

theorem Prog.useOf_mem {p : Prog} {m : ℕ} {tr : Bool} {o : Instr} (h : p.useOf m tr = some o) :
    ∃ k : ℕ, p.instrs[k]? = some o := List.mem_iff_getElem?.1 (List.mem_of_find?_eq_some h)

theorem Prog.vecGrad_mem {p : Prog} {j k : ℕ} {g : Expr} (h : p.vecGrad j = some (k, g)) : ∃ r ∈ p.rows, r.expr = g := by
  simp only [Prog.vecGrad, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨r, -, h⟩ := h
  split at h
  · simp only [Option.bind_eq_some_iff] at h
    obtain ⟨r', hr', -, rfl⟩ := h
    exact ⟨r', List.mem_of_find?_eq_some hr', rfl⟩
  · cases h

/-! ### Terms -/

section Terms

variable (μ : Model)

theorem eval_addAll (u m : ℕ → ℝ) (r : ℕ) (b : Term) (l : List Term) :
    (addAll b l).eval μ u m r = b.eval μ u m r + (l.map fun x => x.eval μ u m r).sum := by
  induction l generalizing b with
  | nil => simp [addAll]
  | cons x l ih =>
    simp only [addAll, List.foldl_cons] at ih ⊢
    rw [ih]
    simp only [Term.eval, List.map_cons, List.sum_cons]
    ring

theorem eval_addAll_ofFn (u m : ℕ → ℝ) (r : ℕ) (b : Term) {k : ℕ} (f : Fin k → Term) :
    (addAll b (List.ofFn f)).eval μ u m r = b.eval μ u m r + ∑ s, (f s).eval μ u m r := by
  rw [eval_addAll, List.map_ofFn, List.sum_ofFn]
  rfl

theorem below_addAll {d R a : ℕ} {b : Term} {k : ℕ} {f : Fin k → Term} (hb : b.Below d R a)
    (hf : ∀ s, (f s).Below d R a) : (addAll b (List.ofFn f)).Below d R a := by
  suffices ∀ (l : List Term) (b : Term), b.Below d R a → (∀ x ∈ l, x.Below d R a) → (addAll b l).Below d R a from
    this _ b hb fun x hx => by
      obtain ⟨s, rfl⟩ := List.mem_ofFn.1 hx
      exact hf s
  intro l
  induction l with
  | nil => exact fun b hb _ => hb
  | cons x l ih => exact fun b hb hl => ih (b.add x) ⟨hb, hl x (by simp)⟩ fun y hy => hl y (by simp [hy])

theorem Term.Below.mono {d a a' : ℕ} (ha : a ≤ a') : ∀ {e : Term} {R : ℕ}, e.Below d R a → e.Below d R a'
  | .row _, _, h | .mom _, _, h => lt_of_lt_of_le h ha
  | .rowR _, _, h | .momR _, _, h => le_trans h ha
  | .c _, _, _ | .lr _, _, _ => trivial
  | .act _ e, _, h | .neg e, _, h => Term.Below.mono ha (e := e) h
  | .vjp _ _ _, _, h | .add _ _, _, h | .mul _ _, _, h => ⟨Term.Below.mono ha h.1, Term.Below.mono ha h.2⟩
  | .sum e, _, h | .loss e, _, h => Term.Below.mono ha (e := e) h

end Terms

/-! ### The network and its SGD run -/

variable (c : Cert) (p : Prog) (μ : Model) {n : ℕ}

/-- Base constant `q`'s SGD learning-rate exponent at x*: its parameter's `sgdRate`. -/
def Prog.lrExp (q : ℕ) : ℝ := ((sgdRate c (p.params[q]?.getD "")).toOption.getD 0 : ℚ)

/-- Readout coordinate `r` at θ: y_r = (1/n) Σ_i u_r x̃. -/
def Prog.out (θ : Idx (p.matrices μ) n → ℝ) (r : Fin μ.dOut) : ℝ :=
  (∑ j, p.readRows μ θ r j * p.ev μ θ p.readout j) / n

/-- -η_q n^ρ_q κ_q / n^(3/2): the step of a draw entry read at base constant `q`, per unit of its gradient row. -/
def Prog.stepAt (n q : ℕ) : ℝ := -(μ.η q * (n : ℝ) ^ p.lrExp c q * μ.κ q / (n * Real.sqrt n))

/-- One SGD step's change of draw entry `x` at θ: -η_q n^ρ_q ∂L/∂x, with ∂L read from the program's rows (a gradient
    row is n times the derivative): a square matrix's from its forward use's input and its transposed use's (the
    forward output's gradient), an initial vector's (its matrix's row sum over √n) from the backward row of κ_k v, a
    readout row's from ℓ'_r(κ y) x̃. -/
def Prog.delta (θ : Idx (p.matrices μ) n → ℝ) (x : Idx (p.matrices μ) n) : ℝ :=
  if _ : x.1.val < p.mats.length then
    match p.useOf x.1 false, p.useOf x.1 true with
    | some f, some b => p.stepAt c μ n f.scale * p.ev μ θ b.input x.2.1 * p.ev μ θ f.input x.2.2
    | _, _ => 0
  else if _ : x.1.val < p.mats.length + p.vecs.length then
    match p.vecGrad (x.1.val - p.mats.length) with
    | some (k, g) => p.stepAt c μ n k * p.ev μ θ g x.2.1
    | none => 0
  else if h : x.1.val < p.mats.length + p.vecs.length + μ.dOut then
    p.stepAt c μ n p.scale * μ.loss (fun r => μ.κ p.scale * p.out μ θ r) ⟨x.1.val - p.mats.length - p.vecs.length, by omega⟩ *
      p.ev μ θ p.readout x.2.1
  else 0

/-- The SGD iterates from the draw `W`. -/
def Prog.sgd (W : Idx (p.matrices μ) n → ℝ) : ℕ → Idx (p.matrices μ) n → ℝ
  | 0 => W
  | t + 1 => fun x => Prog.sgd W t x + p.delta c μ (Prog.sgd W t) x

theorem Prog.sgd_eq (W : Idx (p.matrices μ) n → ℝ) (t : ℕ) (x : Idx (p.matrices μ) n) :
    p.sgd c μ W t x = W x + ∑ s ∈ Finset.range t, p.delta c μ (p.sgd c μ W s) x := by
  induction t with
  | zero => simp [Prog.sgd]
  | succ t ih => rw [Finset.sum_range_succ, ← add_assoc, ← ih]; rfl

/-! ### Stages -/

variable {p} (d T : ℕ)

theorem Prog.tape_length (hF : p.forward ≤ p.instrs.length) :
    (p.tape d).stages.length = p.vecs.length + d + p.instrs.length + d := by
  simp only [Prog.tape, List.length_append, List.length_map, List.length_range, List.length_take, List.length_drop]
  omega

theorem Prog.stage_vec {a : ℕ} (ha : a < p.vecs.length + d) :
    (p.tape d).stages[a]? = some (.vec (p.mats.length + a)) := by
  simp only [Prog.tape, List.append_assoc]
  rw [List.getElem?_append_left (by simpa using ha)]
  simp [List.getElem?_range ha]

theorem Prog.train_pre {a : ℕ} (ha : a < (p.tape d).stages.length) :
    (p.train d T).stages[a]? = (p.tape d).stages[a]? :=
  List.getElem?_append_left ha

theorem Prog.train_slot {t j : ℕ} (ht : 1 ≤ t) (htT : t < T) (hj : j < p.block d T) :
    (p.train d T).stages[p.off d T t + j]? = some (p.slot d T t j) := by
  have hB : 0 < p.block d T := by omega
  have hlt : (t - 1) * p.block d T + j < (T - 1) * p.block d T := by
    have : (t - 1) * p.block d T + p.block d T ≤ (T - 1) * p.block d T := by
      rw [← Nat.succ_mul]
      exact Nat.mul_le_mul_right _ (by omega)
    omega
  simp only [Prog.train, Prog.off, add_assoc]
  rw [List.getElem?_append_right (by omega), Nat.add_sub_cancel_left, List.getElem?_map,
    List.getElem?_range hlt]
  simp only [Option.map_some, Option.some.injEq]
  rw [show (t - 1) * p.block d T + j = j + (t - 1) * p.block d T by ring, Nat.add_mul_div_right _ _ hB,
    Nat.add_mul_mod_self_right, Nat.div_eq_of_lt hj, Nat.mod_eq_of_lt hj]
  congr 1
  omega

theorem Prog.slot_instr {t k s : ℕ} (hs : s < T) :
    p.slot d T t (p.islot d T k s) = p.instrStage d T t k s := by
  have hT : 0 < T := by omega
  unfold Prog.slot Prog.islot
  by_cases hkF : k < p.forward
  · have h1 : k * T + s < p.forward * T := by
      have := Nat.mul_le_mul_right T (Nat.succ_le_of_lt hkF)
      rw [Nat.succ_mul] at this
      omega
    simp only [hkF, ite_true, h1]
    rw [show k * T + s = s + k * T by ring, Nat.add_mul_div_right _ _ hT, Nat.add_mul_mod_self_right,
      Nat.div_eq_of_lt hs, Nat.mod_eq_of_lt hs, zero_add]
  · simp only [hkF, ite_false]
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      show p.forward * T + d + T + (k - p.forward) * T + s - p.forward * T - d - T = s + (k - p.forward) * T by omega,
      Nat.add_mul_div_right _ _ hT, Nat.add_mul_mod_self_right, Nat.div_eq_of_lt hs, Nat.mod_eq_of_lt hs, zero_add]
    congr 1
    omega

theorem Prog.slot_y {t r : ℕ} (hr : r < d) :
    p.slot d T t (p.forward * T + r) =
      .mom (p.momMat d) (.mul (.row (p.vecs.length + r)) (p.exprAt d T t p.readout)) := by
  unfold Prog.slot
  rw [ite_eq_right (by omega), ite_eq_left (by omega), Nat.add_sub_cancel_left]

theorem Prog.slot_x {t s : ℕ} (hs : s < t) (htT : t < T) :
    p.slot d T t (p.forward * T + d + s) =
      .mom (p.momMat d) (.mul (p.exprAt d T s p.readout) (p.exprAt d T t p.readout)) := by
  unfold Prog.slot
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), ite_eq_left (by omega),
    show p.forward * T + d + s - p.forward * T - d = s by omega]

theorem Prog.islot_lt {k s : ℕ} (hk : k < p.instrs.length) (hs : s < T) (hF : p.forward ≤ p.instrs.length) :
    p.islot d T k s < p.block d T := by
  unfold Prog.islot Prog.block
  have h1 := Nat.mul_le_mul_right T (Nat.succ_le_of_lt hk)
  rw [Nat.succ_mul] at h1
  split_ifs with hkF
  · have h2 := Nat.mul_le_mul_right T hF
    omega
  · have h2 : p.forward * T + (k - p.forward) * T = k * T := by
      rw [← Nat.add_mul]
      congr 1
      omega
    omega

/-! ### What a step's rows read -/

/-- A stage above every stage `exprAt t e` reads, `e` reading G-vars below `k` and the seed if `sd`. -/
def Prog.bnd (t k : ℕ) (sd : Bool) : ℕ :=
  if t = 0 then p.vecs.length + d + (if sd then d + k else k)
  else p.off d T t + (if sd then p.forward * T + d + T + (k - p.forward) * T else k * T)

/-- A stage above every stage the readout's moments at step `t` read. -/
def Prog.ybnd (t : ℕ) : ℕ := if t = 0 then p.vecs.length + d + p.forward + d else p.off d T t + p.forward * T + d + T

variable {d T}

theorem Prog.off_le (hF : p.forward ≤ p.instrs.length) (t : ℕ) :
    p.vecs.length + d + p.instrs.length + d ≤ p.off d T t := by
  unfold Prog.off
  rw [p.tape_length d hF]
  omega

theorem Prog.off_step {s t : ℕ} (hs : s ≠ 0) (hst : s < t) : p.off d T s + p.block d T ≤ p.off d T t := by
  unfold Prog.off
  have : (s - 1) * p.block d T + p.block d T ≤ (t - 1) * p.block d T := by
    rw [← Nat.succ_mul]
    exact Nat.mul_le_mul_right _ (by omega)
  omega

/-- What a block's instruction slots up to `k` take. -/
theorem Prog.slots_le {k : ℕ} (hk : k ≤ p.instrs.length) (hF : p.forward ≤ k) :
    p.forward * T + d + T + (k - p.forward) * T ≤ p.block d T := by
  have h2 : p.forward * T + (k - p.forward) * T = k * T := by
    rw [← Nat.add_mul]
    congr 1
    omega
  have := Nat.mul_le_mul_right T hk
  unfold Prog.block
  omega

theorem Prog.bnd_le_off (hF : p.forward ≤ p.instrs.length) {s t k : ℕ} {sd : Bool} (hst : s < t)
    (hk : k ≤ p.instrs.length) (hsd : sd = true → p.forward ≤ k) : p.bnd d T s k sd ≤ p.off d T t := by
  unfold Prog.bnd
  split_ifs with h0 h1 h1
  · have := p.off_le hF (d := d) (T := T) t
    have := hsd h1
    omega
  · have := p.off_le hF (d := d) (T := T) t
    omega
  · have := p.off_step h0 hst (d := d) (T := T)
    have := p.slots_le (d := d) (T := T) hk (hsd h1)
    omega
  · have := p.off_step h0 hst (d := d) (T := T)
    have := Nat.mul_le_mul_right T hk
    unfold Prog.block at *
    omega

theorem Prog.ybnd_le_off (hF : p.forward ≤ p.instrs.length) {s t : ℕ} (hst : s < t) : p.ybnd d T s ≤ p.off d T t := by
  unfold Prog.ybnd
  split_ifs with h0
  · have := p.off_le hF (d := d) (T := T) t
    omega
  · have := p.off_step h0 hst (d := d) (T := T)
    have := p.slots_le (d := d) (T := T) le_rfl hF
    have := Nat.mul_le_mul_right T hF
    unfold Prog.block at *
    omega

theorem rate2_below {d R a : ℕ} (q : ℕ) : (rate2 q).Below d R a := by simp [rate2, Term.Below]

theorem rate3_below {d R a : ℕ} (q b : ℕ) : (rate3 q b).Below d R a := by simp [rate3, rate2, Term.Below]

theorem Prog.yv_below (hF : p.forward ≤ p.instrs.length) :
    ∀ t, t < T → (p.yv d T t).Below d d (p.ybnd d T t) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro htT
    rw [Prog.yv]
    refine below_addAll ?_ fun s => ⟨rate2_below _, ⟨⟨trivial, (ih s s.2 (by omega)).mono (le_trans
      (p.ybnd_le_off hF s.2) ?_)⟩, ?_⟩⟩
    · simp only [Term.Below, Prog.yS, Prog.ybnd]
      split_ifs <;> omega
    · unfold Prog.ybnd
      rw [ite_eq_right (Nat.ne_zero_of_lt s.2)]
      omega
    · simp only [Term.Below, Prog.xS, Prog.ybnd]
      rw [ite_eq_right (Nat.ne_zero_of_lt s.2)]
      omega

theorem Prog.exprAt_zero (e : Expr) : p.exprAt d T 0 e = p.lower d e := by
  cases e <;> simp [Prog.exprAt]

theorem Prog.slot_lt_bnd {t k k' s : ℕ} {sd : Bool} (ht : t ≠ 0) (hk' : k' < k) (hsd : sd = true → p.forward ≤ k) (hsd' : sd = false → k ≤ p.forward) (hs : s < T) :
    p.off d T t + p.islot d T k' s < p.bnd d T t k sd := by
  unfold Prog.bnd Prog.islot
  rw [ite_eq_right ht]
  have h1 := Nat.mul_le_mul_right T (Nat.succ_le_of_lt hk')
  rw [Nat.succ_mul] at h1
  by_cases hkF : k' < p.forward
  · have h2 := Nat.mul_le_mul_right T (Nat.succ_le_of_lt hkF)
    rw [Nat.succ_mul] at h2
    cases sd <;> simp only [hkF, ite_true, Bool.false_eq_true, ite_false] <;> omega
  · have hsd2 : sd = true := by
      cases sd
      · have := hsd' rfl
        omega
      · rfl
    subst hsd2
    have h2 : (k' - p.forward) * T + T ≤ (k - p.forward) * T := by
      rw [← Nat.succ_mul]
      exact Nat.mul_le_mul_right T (by omega)
    simp only [hkF, ite_false, ite_true]
    omega

theorem Prog.off_le_bnd {t k : ℕ} {sd : Bool} (ht : t ≠ 0) : p.off d T t ≤ p.bnd d T t k sd := by
  unfold Prog.bnd
  rw [ite_eq_right ht]
  omega

/-- `exprAt t e` reads only stages below `bnd t k sd`, at every readout coordinate, for `e` reading G-vars below `k`
    and the seed if `sd`. -/
theorem Prog.exprAt_below (hg : p.Good) :
    ∀ t e, t < T → ∀ {k : ℕ} {sd : Bool}, k ≤ p.instrs.length → (sd = true → p.forward ≤ k) →
      (sd = false → k ≤ p.forward) → e.Below k p.vecs.length sd →
      ∀ R, (p.exprAt μ.dOut T t e).Below μ.dOut R (p.bnd μ.dOut T t k sd) := by
  have hF := hg.fwd
  have hprev : ∀ {s t k' : ℕ} {sd' : Bool} {k : ℕ} {sd : Bool} {e : Expr}, s < t → k' ≤ p.instrs.length →
      (sd' = true → p.forward ≤ k') → (∀ R, (p.exprAt μ.dOut T s e).Below μ.dOut R (p.bnd μ.dOut T s k' sd')) →
      ∀ R, (p.exprAt μ.dOut T s e).Below μ.dOut R (p.bnd μ.dOut T t k sd) := fun hst hk' hsd' h R =>
    (h R).mono ((p.bnd_le_off hF hst hk' hsd').trans (p.off_le_bnd (by omega)))
  refine Prog.exprAt.induct p (motive := fun t e => t < T → ∀ {k : ℕ} {sd : Bool}, k ≤ p.instrs.length →
      (sd = true → p.forward ≤ k) → (sd = false → k ≤ p.forward) → e.Below k p.vecs.length sd →
      ∀ R, (p.exprAt μ.dOut T t e).Below μ.dOut R (p.bnd μ.dOut T t k sd)) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · intro e _ k sd hk hsd hsd' he R
    rw [Prog.exprAt_zero]
    refine Prog.lower_below p μ (fun j hj => ?_) ?_ (fun h => ?_) e he
    · unfold Prog.gStage Prog.vectors Prog.bnd
      cases sd
      · have := hsd' rfl
        simp only [ite_true, Bool.false_eq_true, ite_false]
        split_ifs <;> omega
      · simp only [ite_true]
        split_ifs <;> omega
    · unfold Prog.bnd
      split_ifs <;> omega
    · have := hsd h
      unfold Prog.vectors Prog.bnd
      simp only [h, ite_true]
      omega
  · intro t ht k' hi _ k sd hk _ _ he
    have := (List.getElem?_eq_none_iff.1 hi)
    simp only [Expr.Below] at he
    omega
  · intro t ht k' i hi ho htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    simp only [hi, ho, Term.Below, Prog.gS, ht, ite_false]
    exact p.slot_lt_bnd ht he hsd hsd' (by omega)
  · intro t ht k' i hi o ho ih htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    simp only [hi, ho]
    obtain ⟨k'', hk''⟩ := Prog.useOf_mem ho
    have hk''l := (List.getElem?_eq_some_iff.1 hk'').1
    obtain ⟨m, sc, e, hie, -, hbe⟩ := hg.instr k'' hk''l
    obtain rfl : o = Instr.mk m (decide (p.forward ≤ k'')) sc e := Option.some.inj (hk''.symm.trans hie)
    refine below_addAll ?_ fun s => ⟨rate3_below _ _, ?_, ?_⟩
    · simp only [Term.Below, Prog.gS, ht, ite_false]
      exact p.slot_lt_bnd ht he hsd hsd' (by omega)
    · exact p.slot_lt_bnd ht he hsd hsd' (by omega)
    · refine hprev s.2 hk''l.le (by simp) (ih s (by omega) hk''l.le (by simp) (fun h => ?_) hbe) R
      simp only [decide_eq_false_iff_not, not_le] at h
      exact h.le
  · intro t ht j hj htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    simp only [hj, Term.Below]
    have := p.off_le hF (d := μ.dOut) (T := T) t
    have := p.off_le_bnd (d := μ.dOut) (T := T) (k := k) (sd := sd) ht
    simp only [Expr.Below] at he
    omega
  · intro t ht j k0 g hj ih htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    simp only [hj]
    obtain ⟨r, hr, rfl⟩ := Prog.vecGrad_mem hj
    refine below_addAll ?_ fun s => ⟨rate2_below _, hprev s.2 le_rfl (fun _ => hF)
      (ih s (by omega) le_rfl (fun _ => hF) (by simp) (hg.rows r hr)) R⟩
    have := p.off_le hF (d := μ.dOut) (T := T) t
    have := p.off_le_bnd (d := μ.dOut) (T := T) (k := k) (sd := sd) ht
    simp only [Expr.Below] at he
    simp only [Term.Below]
    omega
  · intro t ht q _ k sd _ _ _ _ R
    rw [Prog.exprAt, ite_eq_right ht]
    trivial
  · intro t ht f x ih htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    exact ih htT hk hsd hsd' he R
  · intro t ht f dy x ihd ihx htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    exact ⟨ihd htT hk hsd hsd' he.1 R, ihx htT hk hsd hsd' he.2 R⟩
  · intro t ht a b iha ihb htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    exact ⟨iha htT hk hsd hsd' he.1 R, ihb htT hk hsd hsd' he.2 R⟩
  · intro t ht a b iha ihb htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    exact ⟨iha htT hk hsd hsd' he.1 R, ihb htT hk hsd hsd' he.2 R⟩
  · intro t ht ih htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    simp only [Expr.Below] at he
    subst he
    have hfk := hsd rfl
    have hy : p.ybnd μ.dOut T t ≤ p.bnd μ.dOut T t k true := by
      unfold Prog.ybnd Prog.bnd
      simp only [ht, ite_false, ite_true]
      omega
    refine ⟨⟨trivial, (p.yv_below hF t htT).mono hy⟩, below_addAll ?_ fun s => ⟨rate2_below _,
      ⟨trivial, (p.yv_below hF s (by omega)).mono ((p.ybnd_le_off hF s.2).trans (p.off_le_bnd ht))⟩,
      hprev s.2 hF (fun _ => le_rfl) (ih s (by omega) hF (fun h => by cases h) (fun _ => le_rfl) hg.readout) _⟩⟩
    have := p.off_le hF (d := μ.dOut) (T := T) t
    have := p.off_le_bnd (d := μ.dOut) (T := T) (k := k) (sd := true) ht
    simp only [Term.Below]
    omega

/-! ### The network at its iterates -/

theorem Prog.lrExp_one {c : Cert} {p : Prog} (h : lrCheck c p = .ok ()) {q : ℕ} (hq : q ∈ p.lrScales) :
    p.lrExp c q = 1 := by
  simp [Prog.lrExp, lrCheck_rate h hq, Except.toOption]

theorem Prog.vec_lt {a : ℕ} (ha : a < p.vecs.length + μ.dOut) : p.mats.length + a < p.matrices μ := by
  simp only [Prog.matrices, Prog.tape]
  omega

/-- An initial vector's row: its matrix's row sum over √n. -/
theorem Prog.exec_vec (θ : Idx (p.matrices μ) n → ℝ) {a : ℕ} (ha : a < p.vecs.length + μ.dOut) (i : Fin n) :
    coord (p.exec μ θ i) a = Ops.linear (1 / Real.sqrt n) (blk θ ⟨_, p.vec_lt μ ha⟩) (fun _ => 1) i :=
  (p.tape μ.dOut).row_vec μ θ (p.stage_vec μ.dOut ha) _ i

/-- The trained tape's initial vectors are the init tape's. -/
theorem Prog.train_vec (hF : p.forward ≤ p.instrs.length) (W : Idx (p.matrices μ) n → ℝ) {a : ℕ}
    (ha : a < p.vecs.length + μ.dOut) (i : Fin n) :
    coord (((p.train μ.dOut T).denote μ).rows ((p.train μ.dOut T).denote μ).K n W i) a = coord (p.exec μ W i) a := by
  have hl := p.tape_length μ.dOut hF
  rw [p.exec_vec μ W ha]
  refine (p.train μ.dOut T).row_vec μ W ?_ _ i
  rw [p.train_pre μ.dOut T (by omega), p.stage_vec μ.dOut ha]

theorem Prog.delta_vec (θ : Idx (p.matrices μ) n → ℝ) {a : ℕ} (ha : a < p.vecs.length + μ.dOut) (i b : Fin n) :
    p.delta c μ θ (⟨_, p.vec_lt μ ha⟩, i, b) =
      if hj : a < p.vecs.length then
        match p.vecGrad a with
        | some (k, g) => p.stepAt c μ n k * p.ev μ θ g i
        | none => 0
      else p.stepAt c μ n p.scale * μ.loss (fun r => μ.κ p.scale * p.out μ θ r) ⟨a - p.vecs.length, by omega⟩ *
        p.ev μ θ p.readout i := by
  unfold Prog.delta
  simp only [Nat.add_sub_cancel_left]
  rw [dite_eq_right_of_eq_false (by simp)]
  by_cases hj : a < p.vecs.length
  · rw [dite_eq_left_of_eq_true (by simp [hj]), dite_eq_left_of_eq_true (eq_true hj)]
  · rw [dite_eq_right_of_eq_false (by simp [hj]), dite_eq_left_of_eq_true (by simp; omega), dite_eq_right_of_eq_false (eq_false hj)]

/-- An initial vector's row at the t-th iterate: its init row plus each step's change, √n times its draw rows'. -/
theorem Prog.exec_sgd_vec (W : Idx (p.matrices μ) n → ℝ) (t : ℕ) {a : ℕ} (ha : a < p.vecs.length + μ.dOut)
    (i : Fin n) :
    coord (p.exec μ (p.sgd c μ W t) i) a = coord (p.exec μ W i) a +
      ∑ s ∈ Finset.range t, Real.sqrt n * p.delta c μ (p.sgd c μ W s) (⟨_, p.vec_lt μ ha⟩, i, i) := by
  have hcol : ∀ s (b : Fin n), p.delta c μ (p.sgd c μ W s) (⟨_, p.vec_lt μ ha⟩, i, b) =
      p.delta c μ (p.sgd c μ W s) (⟨_, p.vec_lt μ ha⟩, i, i) := fun s b => by
    rw [p.delta_vec c μ _ ha, p.delta_vec c μ _ ha]
  rw [p.exec_vec μ _ ha, p.exec_vec μ _ ha]
  simp only [Ops.linear_apply, blk, mul_one, p.sgd_eq, hcol, Finset.sum_add_distrib, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, add_mul, Finset.sum_mul, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact i.elim0
  have hs : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt (Nat.cast_nonneg n)
  have hs0 : Real.sqrt n ≠ 0 := by positivity
  nth_rw 1 [← hs]
  field_simp

theorem Prog.linear_sgd (W : Idx (p.matrices μ) n → ℝ) (t : ℕ) (m : Fin (p.matrices μ)) (f : ℝ) (x : Fin n → ℝ)
    (j : Fin n) : Ops.linear f (blk (p.sgd c μ W t) m) x j =
      Ops.linear f (blk W m) x j + ∑ s ∈ Finset.range t, Ops.linear f (blk (p.delta c μ (p.sgd c μ W s)) m) x j := by
  simp only [Ops.linear_apply, blk, p.sgd_eq, add_mul, Finset.sum_add_distrib, Finset.sum_mul]
  rw [Finset.sum_comm]

theorem Prog.linearT_sgd (W : Idx (p.matrices μ) n → ℝ) (t : ℕ) (m : Fin (p.matrices μ)) (f : ℝ) (x : Fin n → ℝ)
    (j : Fin n) : Ops.linearT f (blk (p.sgd c μ W t) m) x j =
      Ops.linearT f (blk W m) x j + ∑ s ∈ Finset.range t, Ops.linearT f (blk (p.delta c μ (p.sgd c μ W s)) m) x j := by
  simp only [Ops.linearT_apply, blk, p.sgd_eq, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
  rw [Finset.sum_comm (s := Finset.univ), add_mul, Finset.sum_mul (s := Finset.range t)]

theorem Prog.delta_mat (θ : Idx (p.matrices μ) n → ℝ) {m : Fin (p.matrices μ)} (hm : m.val < p.mats.length)
    (a b : Fin n) : p.delta c μ θ (m, a, b) = match p.useOf m false, p.useOf m true with
      | some f, some o => p.stepAt c μ n f.scale * p.ev μ θ o.input a * p.ev μ θ f.input b
      | _, _ => 0 := by
  unfold Prog.delta
  rw [dite_eq_left_of_eq_true (eq_true hm)]

theorem Prog.stepAt_eq {q : ℕ} (hq : p.lrExp c q = 1) (hn : 0 < n) :
    p.stepAt c μ n q * (1 / Real.sqrt n) = -(μ.η q * μ.κ q) / n := by
  have hs : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt (Nat.cast_nonneg n)
  have hs0 : Real.sqrt n ≠ 0 := by positivity
  have hn0 : (n : ℝ) ≠ 0 := by positivity
  rw [Prog.stepAt, hq, Real.rpow_one]
  field_simp
  rw [Real.sq_sqrt (Nat.cast_nonneg n)]
  ring

theorem Prog.scale_mem {k : ℕ} {i : Instr} (hk : p.instrs[k]? = some i) : i.scale ∈ p.lrScales := by
  simp only [Prog.lrScales, List.cons_append, List.mem_cons, List.mem_append, List.mem_map]
  exact Or.inr (Or.inl ⟨i, List.mem_of_getElem? hk, rfl⟩)

/-- A G-var at the t-th iterate: its init matrix's, plus each step's rank-one change read through its input. -/
theorem Prog.ev_g_sgd (hg : p.Good) (hfu : ∀ k < p.instrs.length, p.firstUse k = true)
    (hr : ∀ q ∈ p.lrScales, p.lrExp c q = 1) (W : Idx (p.matrices μ) n → ℝ) (t : ℕ) {k : ℕ} {i : Instr}
    (hk : p.instrs[k]? = some i) (hm : i.mat < p.matrices μ) (j : Fin n) :
    p.ev μ (p.sgd c μ W t) (.g k) j =
      (if i.tr then Ops.linearT (μ.κ i.scale * (1 / Real.sqrt n)) (blk W ⟨i.mat, hm⟩)
          (fun b => p.ev μ (p.sgd c μ W t) i.input b) j
        else Ops.linear (μ.κ i.scale * (1 / Real.sqrt n)) (blk W ⟨i.mat, hm⟩)
          (fun b => p.ev μ (p.sgd c μ W t) i.input b) j) +
      match p.useOf i.mat (!i.tr) with
      | some o => ∑ s ∈ Finset.range t, -(μ.η (if i.tr then o.scale else i.scale) *
          μ.κ (if i.tr then o.scale else i.scale)) * μ.κ i.scale *
          ((∑ b, p.ev μ (p.sgd c μ W s) i.input b * p.ev μ (p.sgd c μ W t) i.input b) / n) *
          p.ev μ (p.sgd c μ W s) o.input j
      | none => 0 := by
  have hkl := (List.getElem?_eq_some_iff.1 hk).1
  obtain ⟨m, sc, e, hie, hml, hbe⟩ := hg.instr k hkl
  obtain rfl : i = Instr.mk m (decide (p.forward ≤ k)) sc e := Option.some.inj (hk.symm.trans hie)
  have hself := Prog.useOf_self (hfu k hkl) hk
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) j.2
  have hsc := Prog.scale_mem hk
  have hδ := fun θ : Idx (p.matrices μ) n → ℝ => p.delta_mat c μ θ (m := ⟨m, hm⟩) hml
  rw [p.ev_g μ _ hg hk hm hbe j]
  by_cases hF : p.forward ≤ k
  · simp only [hF, decide_true, ite_true, Bool.not_true] at hself ⊢
    rw [p.linearT_sgd]
    congr 1
    rcases ho : p.useOf m false with _ | o
    · refine Finset.sum_eq_zero fun s _ => ?_
      simp [Ops.linearT_apply, blk, hδ, ho]
    · refine Finset.sum_congr rfl fun s _ => ?_
      have h := p.stepAt_eq c μ (hr _ (Prog.scale_mem (Prog.useOf_mem ho).choose_spec)) hn
      simp only [Ops.linearT_apply, blk, hδ, ho, hself]
      have hsum : ∑ a, p.ev μ (p.sgd c μ W t) e a * (p.stepAt c μ n o.scale * p.ev μ (p.sgd c μ W s) e a *
          p.ev μ (p.sgd c μ W s) o.input j) = p.stepAt c μ n o.scale * p.ev μ (p.sgd c μ W s) o.input j *
          ∑ a, p.ev μ (p.sgd c μ W s) e a * p.ev μ (p.sgd c μ W t) e a := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun a _ => by ring
      rw [hsum]
      linear_combination (μ.κ sc * p.ev μ (p.sgd c μ W s) o.input j *
        ∑ a, p.ev μ (p.sgd c μ W s) e a * p.ev μ (p.sgd c μ W t) e a) * h
  · simp only [hF, decide_false, ite_false, Bool.not_false, Bool.false_eq_true] at hself ⊢
    rw [p.linear_sgd]
    congr 1
    rcases ho : p.useOf m true with _ | o
    · refine Finset.sum_eq_zero fun s _ => ?_
      simp [Ops.linear_apply, blk, hδ, ho, hself]
    · refine Finset.sum_congr rfl fun s _ => ?_
      have h := p.stepAt_eq c μ (hr _ hsc) hn
      simp only [Ops.linear_apply, blk, hδ, ho, hself]
      have hsum : ∑ b, p.stepAt c μ n sc * p.ev μ (p.sgd c μ W s) o.input j * p.ev μ (p.sgd c μ W s) e b *
          p.ev μ (p.sgd c μ W t) e b = p.stepAt c μ n sc * p.ev μ (p.sgd c μ W s) o.input j *
          ∑ b, p.ev μ (p.sgd c μ W s) e b * p.ev μ (p.sgd c μ W t) e b := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun b _ => by ring
      rw [hsum]
      linear_combination (μ.κ sc * p.ev μ (p.sgd c μ W s) o.input j *
        ∑ a, p.ev μ (p.sgd c μ W s) e a * p.ev μ (p.sgd c μ W t) e a) * h

/-! ### The trained tape's stages -/

theorem Prog.gS_zero (k : ℕ) : p.gS μ.dOut T 0 k = p.gStage μ k := by
  simp only [Prog.gS, Prog.gStage, Prog.vectors, ite_true]

theorem Prog.train_gvar (hg : p.Good) {t k : ℕ} {i : Instr} (htT : t < T) (hk : p.instrs[k]? = some i) :
    (p.train μ.dOut T).stages[p.gS μ.dOut T t k]? = some (.gvar i.mat i.tr i.scale (p.exprAt μ.dOut T t i.input)) := by
  have hF := hg.fwd
  have hkl := (List.getElem?_eq_some_iff.1 hk).1
  by_cases ht : t = 0
  · subst ht
    have hl := p.tape_length μ.dOut hF
    rw [p.gS_zero, p.train_pre μ.dOut T (by unfold Prog.gStage Prog.vectors; split_ifs <;> omega), p.stage_gvar μ hF hk,
      p.exprAt_zero]
  · rw [Prog.gS, ite_eq_right ht, p.train_slot μ.dOut T (by omega) htT (p.islot_lt μ.dOut T hkl (by omega) hF),
      p.slot_instr μ.dOut T (by omega)]
    simp [Prog.instrStage, hk]

theorem Prog.train_mom (hg : p.Good) (hfu : ∀ k < p.instrs.length, p.firstUse k = true) {t k s : ℕ} {i : Instr}
    (htT : t < T) (hst : s < t) (hk : p.instrs[k]? = some i) :
    (p.train μ.dOut T).stages[p.mS μ.dOut T t k s]? =
      some (.mom (p.momMat μ.dOut) (.mul (p.exprAt μ.dOut T s i.input) (p.exprAt μ.dOut T t i.input))) := by
  have hkl := (List.getElem?_eq_some_iff.1 hk).1
  rw [Prog.mS, p.train_slot μ.dOut T (by omega) htT (p.islot_lt μ.dOut T hkl (by omega) hg.fwd),
    p.slot_instr μ.dOut T (by omega)]
  simp [Prog.instrStage, hk, Prog.useOf_self (hfu k hkl) hk, show s ≠ T - 1 by omega, hst]

theorem Prog.train_y (hg : p.Good) {t r : ℕ} (htT : t < T) (hr : r < μ.dOut) : ∃ M,
    (p.train μ.dOut T).stages[p.yS μ.dOut T t + r]? =
      some (.mom M (.mul (.row (p.vecs.length + r)) (p.exprAt μ.dOut T t p.readout))) := by
  have hF := hg.fwd
  by_cases ht : t = 0
  · subst ht
    have hl := p.tape_length μ.dOut hF
    refine ⟨p.mats.length + p.vectors μ, ?_⟩
    rw [p.train_pre μ.dOut T (by simp only [Prog.yS, ite_true]; omega), p.exprAt_zero]
    exact p.stage_y μ hr hF
  · refine ⟨p.momMat μ.dOut, ?_⟩
    rw [Prog.yS, ite_eq_right ht, add_assoc, p.train_slot μ.dOut T (by omega) htT ?_, p.slot_y μ.dOut T hr]
    have := p.slots_le (d := μ.dOut) (T := T) le_rfl hF
    unfold Prog.block at *
    omega

theorem Prog.train_x (hg : p.Good) {t s : ℕ} (htT : t < T) (hst : s < t) : ∃ M,
    (p.train μ.dOut T).stages[p.xS μ.dOut T t s]? =
      some (.mom M (.mul (p.exprAt μ.dOut T s p.readout) (p.exprAt μ.dOut T t p.readout))) := by
  refine ⟨p.momMat μ.dOut, ?_⟩
  rw [Prog.xS, add_assoc, add_assoc, p.train_slot μ.dOut T (by omega) htT ?_, ← add_assoc, p.slot_x μ.dOut T hst htT]
  have := p.slots_le (d := μ.dOut) (T := T) le_rfl hg.fwd
  unfold Prog.block at *
  omega

/-! ### Agreement, step by step -/

variable {μ} (W : Idx (p.matrices μ) n → ℝ) (T)

/-- The trained tape's moments at the horizon. -/
def Prog.trainMom : ℕ → ℝ :=
  coord fun b : Fin (((p.train μ.dOut T).denote μ).K + 1) =>
    ((p.train μ.dOut T).denote μ).moment ((p.train μ.dOut T).denote μ).K b n W

theorem Prog.trainMom_def : (coord fun b : Fin (((p.train μ.dOut T).denote μ).K + 1) =>
    ((p.train μ.dOut T).denote μ).moment ((p.train μ.dOut T).denote μ).K b n W) = p.trainMom T W := rfl

/-- Row map `e` read at step `t` of the trained tape is the network's at the t-th iterate, at every readout
    coordinate. -/
def Prog.Agrees (t : ℕ) (e : Expr) : Prop :=
  ∀ i r, (p.train μ.dOut T).ev μ W (p.exprAt μ.dOut T t e) i r = p.ev μ (p.sgd c μ W t) e i

/-- The readout's moments at step `t` are the network's outputs at the t-th iterate. -/
def Prog.OutAgrees (t : ℕ) : Prop :=
  ∀ u (r : Fin μ.dOut), (p.yv μ.dOut T t).eval μ u (p.trainMom T W) r = p.out μ (p.sgd c μ W t) r

/-- Every step before `t` agrees. -/
def Prog.Past (t : ℕ) : Prop :=
  ∀ s < t, p.OutAgrees c T W s ∧ ∀ e, e.Below p.instrs.length p.vecs.length true → p.Agrees c T W s e

variable {W T}

theorem Prog.sqrt_stepAt {q : ℕ} (hq : p.lrExp c q = 1) (hn : 0 < n) :
    Real.sqrt n * p.stepAt c μ n q = -(μ.η q * μ.κ q) := by
  have hs0 : Real.sqrt n ≠ 0 := by positivity
  have hn0 : (n : ℝ) ≠ 0 := by positivity
  rw [Prog.stepAt, hq, Real.rpow_one]
  field_simp

theorem Prog.vecGrad_scale {j k : ℕ} {g : Expr} (hj : j < p.vecs.length) (h : p.vecGrad j = some (k, g)) :
    k ∈ p.lrScales := by
  simp only [Prog.lrScales, List.cons_append, List.mem_cons, List.mem_append, List.mem_filterMap, List.mem_range]
  exact Or.inr (Or.inr ⟨j, hj, by simp [h]⟩)

theorem Prog.agrees_v (hg : p.Good) (hr : ∀ q ∈ p.lrScales, p.lrExp c q = 1) {t : ℕ} (hP : p.Past c T W t)
    {j : ℕ} (hj : j < p.vecs.length) : p.Agrees c T W t (.v j) := by
  intro i r
  have hF := hg.fwd
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) i.2
  have hjd : j < p.vecs.length + μ.dOut := by omega
  by_cases ht : t = 0
  · subst ht
    rw [p.exprAt_zero]
    exact p.train_vec μ hF W hjd i
  · show _ = coord (p.exec μ (p.sgd c μ W t) i) j
    rw [p.exec_sgd_vec c μ W t hjd i, Prog.exprAt, ite_eq_right ht]
    have hδ : ∀ s, p.delta c μ (p.sgd c μ W s) (⟨_, p.vec_lt μ hjd⟩, i, i) = match p.vecGrad j with
        | some (k, g) => p.stepAt c μ n k * p.ev μ (p.sgd c μ W s) g i
        | none => 0 := fun s => by
      rw [p.delta_vec c μ _ hjd, dite_eq_left_of_eq_true (eq_true hj)]
    simp only [hδ]
    rcases hv : p.vecGrad j with _ | ⟨k, g⟩
    · simp only [mul_zero, Finset.sum_const_zero, add_zero]
      exact p.train_vec μ hF W hjd i
    · obtain ⟨row, hrow, rfl⟩ := Prog.vecGrad_mem hv
      simp only [Tape.ev, eval_addAll_ofFn]
      rw [Finset.sum_range (fun s => Real.sqrt n * (p.stepAt c μ n k * p.ev μ (p.sgd c μ W s) row.expr i))]
      congr 1
      · exact p.train_vec μ hF W hjd i
      · refine Finset.sum_congr rfl fun s _ => ?_
        have h := (hP s s.2).2 _ (hg.rows row hrow) i r
        simp only [Tape.ev] at h
        simp only [Term.eval, rate2, h, ← mul_assoc, p.sqrt_stepAt c (hr _ (p.vecGrad_scale hj hv)) hn]

theorem Prog.bnd_le_islot {t k s : ℕ} (ht : t ≠ 0) :
    p.bnd μ.dOut T t k (decide (p.forward ≤ k)) ≤ p.off μ.dOut T t + p.islot μ.dOut T k s := by
  unfold Prog.bnd Prog.islot
  rw [ite_eq_right ht]
  by_cases hF : p.forward ≤ k
  · simp only [hF, decide_true, ite_true, show ¬ k < p.forward by omega, ite_false]
    omega
  · simp only [hF, decide_false, ite_false, Bool.false_eq_true, show k < p.forward by omega, ite_true]
    omega

theorem Prog.bnd_le_gS {t k : ℕ} : p.bnd μ.dOut T t k (decide (p.forward ≤ k)) ≤ p.gS μ.dOut T t k := by
  by_cases ht : t = 0
  · subst ht
    unfold Prog.bnd Prog.gS
    by_cases hF : p.forward ≤ k
    · simp only [hF, decide_true, ite_true, show ¬ k < p.forward by omega, ite_false]
      omega
    · simp only [hF, decide_false, ite_false, Bool.false_eq_true, show k < p.forward by omega, ite_true]
      omega
  · rw [Prog.gS, ite_eq_right ht]
    exact p.bnd_le_islot ht

/-- An instruction's input, as `Good` reads it. -/
theorem Prog.input_below (hg : p.Good) {k : ℕ} {i : Instr} (hk : p.instrs[k]? = some i) :
    k ≤ p.instrs.length ∧ i.input.Below k p.vecs.length (decide (p.forward ≤ k)) ∧ i.mat < p.mats.length ∧
      i.tr = decide (p.forward ≤ k) := by
  have hkl := (List.getElem?_eq_some_iff.1 hk).1
  obtain ⟨m, sc, e, hie, hml, hbe⟩ := hg.instr k hkl
  obtain rfl : i = Instr.mk m (decide (p.forward ≤ k)) sc e := Option.some.inj (hk.symm.trans hie)
  exact ⟨hkl.le, hbe, hml, rfl⟩

theorem Prog.input_exprAt_below (hg : p.Good) {t k : ℕ} {i : Instr} (htT : t < T) (hk : p.instrs[k]? = some i)
    {a : ℕ} (ha : p.bnd μ.dOut T t k (decide (p.forward ≤ k)) ≤ a) (R : ℕ) :
    (p.exprAt μ.dOut T t i.input).Below μ.dOut R a := by
  obtain ⟨hkl, hbe, -, -⟩ := p.input_below hg hk
  refine (p.exprAt_below μ hg t _ htT hkl (fun h => by simpa using h) (fun h => ?_) hbe R).mono ha
  simp only [decide_eq_false_iff_not, not_le] at h
  exact h.le

theorem Prog.agrees_g (hg : p.Good) (hfu : ∀ k < p.instrs.length, p.firstUse k = true)
    (hr : ∀ q ∈ p.lrScales, p.lrExp c q = 1) {t : ℕ} (htT : t < T) (hP : p.Past c T W t) {k : ℕ} {i : Instr}
    (hk : p.instrs[k]? = some i) (hin : p.Agrees c T W t i.input) : p.Agrees c T W t (.g k) := by
  intro j r
  have hF := hg.fwd
  obtain ⟨hkl, hbe, hml, -⟩ := p.input_below hg hk
  have hm : i.mat < p.matrices μ := by
    simp only [Prog.matrices, Prog.tape]
    omega
  have hrow := (p.train μ.dOut T).row_gvar μ W (p.train_gvar μ hg htT hk)
    (p.input_exprAt_below hg htT hk p.bnd_le_gS 1) hm j
  have hin' : (fun b => (p.train μ.dOut T).ev μ W (p.exprAt μ.dOut T t i.input) b) =
      fun b => p.ev μ (p.sgd c μ W t) i.input b := funext fun b => hin b 0
  rw [hin'] at hrow
  rw [p.ev_g_sgd c μ hg hfu hr W t hk hm j]
  by_cases ht : t = 0
  · subst ht
    rw [p.exprAt_zero]
    have hrow0 : (p.train μ.dOut T).ev μ W (p.lower μ.dOut (.g k)) j r =
        coord (((p.train μ.dOut T).denote μ).rows ((p.train μ.dOut T).denote μ).K n W j) (p.gS μ.dOut T 0 k) := by
      simp only [Prog.lower, Prog.gS, ite_true]
      rfl
    rw [hrow0, hrow]
    simp only [Finset.range_zero, Finset.sum_empty]
    cases p.useOf i.mat (!i.tr) <;> exact (add_zero _).symm
  · rw [Prog.exprAt, ite_eq_right ht]
    simp only [hk]
    rcases ho : p.useOf i.mat (!i.tr) with _ | o
    · simp only [add_zero]
      exact hrow
    · obtain ⟨k', hk'⟩ := Prog.useOf_mem ho
      obtain ⟨hk'l, hbo, -, -⟩ := p.input_below hg hk'
      simp only [Tape.ev, eval_addAll_ofFn]
      rw [Finset.sum_range (fun s => -(μ.η (if i.tr = true then o.scale else i.scale) *
          μ.κ (if i.tr = true then o.scale else i.scale)) * μ.κ i.scale *
          ((∑ b, p.ev μ (p.sgd c μ W s) i.input b * p.ev μ (p.sgd c μ W t) i.input b) / n) *
          p.ev μ (p.sgd c μ W s) o.input j)]
      congr 1
      refine Finset.sum_congr rfl fun s _ => ?_
      have hmom := (p.train μ.dOut T).mom_at μ W (p.train_mom μ hg hfu htT s.2 hk)
        ⟨(p.input_exprAt_below hg (s.2.trans htT) hk ((p.bnd_le_off hF s.2 hkl (fun h => by simpa using h)).trans
          (Nat.le_add_right _ _)) 1), p.input_exprAt_below hg htT hk (p.bnd_le_islot ht) 1⟩
      have hs := (hP s s.2).2 _ (hbe.mono hkl le_rfl (fun _ => rfl))
      have ho' := (hP s s.2).2 _ (hbo.mono hk'l le_rfl (fun _ => rfl)) j r
      simp only [Tape.ev] at ho'
      simp only [Term.eval, rate3, rate2, ho']
      have hsum : ∑ b, (p.train μ.dOut T).ev μ W ((p.exprAt μ.dOut T s i.input).mul (p.exprAt μ.dOut T t i.input)) b =
          ∑ b, p.ev μ (p.sgd c μ W s) i.input b * p.ev μ (p.sgd c μ W t) i.input b :=
        Finset.sum_congr rfl fun b _ => congrArg₂ (· * ·) (hs b 0) (hin b 0)
      rw [hmom, hsum]
      ring

theorem Prog.scale_lr : p.scale ∈ p.lrScales := by simp [Prog.lrScales]

/-- A readout row at the t-th iterate: its init row plus each step's -η κ ℓ'_r(κ y) x̃. -/
theorem Prog.readRows_sgd (hr : ∀ q ∈ p.lrScales, p.lrExp c q = 1) (t : ℕ) (r : Fin μ.dOut) (j : Fin n) :
    p.readRows μ (p.sgd c μ W t) r j = p.readRows μ W r j + ∑ s ∈ Finset.range t,
      -(μ.η p.scale * μ.κ p.scale) * μ.loss (fun r' => μ.κ p.scale * p.out μ (p.sgd c μ W s) r') r *
        p.ev μ (p.sgd c μ W s) p.readout j := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) j.2
  have hrd : p.vecs.length + r.val < p.vecs.length + μ.dOut := by omega
  show coord (p.exec μ (p.sgd c μ W t) j) (p.vecs.length + r) = _
  rw [p.exec_sgd_vec c μ W t hrd j]
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [p.delta_vec c μ _ hrd, dite_eq_right_of_eq_false (eq_false (by omega)), ← mul_assoc, ← mul_assoc,
    p.sqrt_stepAt c (hr _ p.scale_lr) hn]
  congr 3
  exact Fin.ext (by simp)

theorem Prog.out_sgd (hr : ∀ q ∈ p.lrScales, p.lrExp c q = 1) (t : ℕ) (r : Fin μ.dOut) :
    p.out μ (p.sgd c μ W t) r = (∑ j, p.readRows μ W r j * p.ev μ (p.sgd c μ W t) p.readout j) / n +
      ∑ s ∈ Finset.range t, -(μ.η p.scale * μ.κ p.scale) *
        μ.loss (fun r' => μ.κ p.scale * p.out μ (p.sgd c μ W s) r') r *
        ((∑ j, p.ev μ (p.sgd c μ W s) p.readout j * p.ev μ (p.sgd c μ W t) p.readout j) / n) := by
  conv_lhs => unfold Prog.out
  simp only [p.readRows_sgd c hr, add_mul, Finset.sum_add_distrib, add_div, Finset.sum_mul, Finset.sum_div,
    Finset.mul_sum]
  congr 1
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j _ => ?_
  ring

/-- The seed at θ: Σ_r ℓ'_r(κ y) u_r. -/
theorem Prog.ev_seed (hg : p.Good) (θ : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.ev μ θ .seed i = ∑ r, μ.loss (fun r' => μ.κ p.scale * p.out μ θ r') r * p.readRows μ θ r i := by
  show p.rowMap μ .seed _ _ = _
  rw [Prog.rowMap_seed]
  unfold Prog.seedAt
  refine Finset.sum_congr rfl fun r _ => ?_
  congr 2
  funext r'
  exact congrArg (μ.κ p.scale * ·) (p.moment_y μ θ hg r'.2)

theorem Prog.bnd_ro (t : ℕ) : p.bnd μ.dOut T t p.forward false = p.yS μ.dOut T t := by
  simp only [Prog.bnd, Prog.yS, Bool.false_eq_true, ite_false]

theorem Prog.ro_below (hg : p.Good) {t a : ℕ} (htT : t < T) (ha : p.yS μ.dOut T t ≤ a) (R : ℕ) :
    (p.exprAt μ.dOut T t p.readout).Below μ.dOut R a := by
  refine (p.exprAt_below μ hg t _ htT hg.fwd (fun h => by cases h) (fun _ => le_rfl) hg.readout R).mono ?_
  rw [p.bnd_ro]
  exact ha

theorem Prog.yS_ge (hg : p.Good) (t : ℕ) : p.vecs.length + μ.dOut + p.forward ≤ p.yS μ.dOut T t := by
  have := p.off_le hg.fwd (d := μ.dOut) (T := T) t
  have := hg.fwd
  unfold Prog.yS
  split_ifs <;> omega

/-- The readout moment (1/n) Σ u₀ x̃_t on the trained tape. -/
theorem Prog.train_ymom (hg : p.Good) {t : ℕ} (htT : t < T) (hro : p.Agrees c T W t p.readout) (r : Fin μ.dOut) :
    p.trainMom T W (p.yS μ.dOut T t + r) = (∑ j, p.readRows μ W r j * p.ev μ (p.sgd c μ W t) p.readout j) / n := by
  obtain ⟨M, hy⟩ := p.train_y μ hg htT r.2
  have := p.yS_ge (μ := μ) hg (T := T) t
  rw [Prog.trainMom, (p.train μ.dOut T).mom_at μ W hy
    ⟨show p.vecs.length + r.val < p.yS μ.dOut T t + r by omega, p.ro_below hg htT (by omega) 1⟩]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  exact congrArg₂ (· * ·) (p.train_vec μ hg.fwd W (by omega) j) (hro j 0)

/-- The readout inputs' moment ⟨x̃_s, x̃_t⟩/n on the trained tape. -/
theorem Prog.train_xmom (hg : p.Good) {t s : ℕ} (htT : t < T) (hst : s < t) (hP : p.Past c T W t)
    (hro : p.Agrees c T W t p.readout) :
    p.trainMom T W (p.xS μ.dOut T t s) =
      (∑ j, p.ev μ (p.sgd c μ W s) p.readout j * p.ev μ (p.sgd c μ W t) p.readout j) / n := by
  obtain ⟨M, hx⟩ := p.train_x μ hg htT hst
  have hF := hg.fwd
  have h1 := p.bnd_le_off hF (d := μ.dOut) (T := T) (k := p.forward) (sd := false) hst hF (fun h => by cases h)
  have h2 : p.yS μ.dOut T t ≤ p.xS μ.dOut T t s := by
    unfold Prog.yS Prog.xS
    rw [ite_eq_right (by omega)]
    omega
  rw [Prog.trainMom, (p.train μ.dOut T).mom_at μ W hx ⟨p.ro_below hg (hst.trans htT) ?_ 1,
    p.ro_below hg htT h2 1⟩]
  · congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    exact congrArg₂ (· * ·) ((hP s hst).2 _ (hg.readout.mono hF le_rfl (fun h => by cases h)) j 0) (hro j 0)
  · rw [← p.bnd_ro]
    unfold Prog.xS
    omega

theorem Prog.out_agrees (hg : p.Good) (hr : ∀ q ∈ p.lrScales, p.lrExp c q = 1) {t : ℕ} (htT : t < T)
    (hP : p.Past c T W t) (hro : p.Agrees c T W t p.readout) : p.OutAgrees c T W t := by
  intro u r
  rw [Prog.yv, eval_addAll_ofFn, p.out_sgd c hr, Finset.sum_range]
  simp only [Term.eval]
  rw [p.train_ymom c hg htT hro r]
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [dite_eq_left_of_eq_true (eq_true r.2), p.train_xmom c hg htT s.2 hP hro]
  have hl : (fun r' : Fin μ.dOut => μ.κ p.scale * (p.yv μ.dOut T s).eval μ (fun _ => 0) (p.trainMom T W) r') =
      fun r' => μ.κ p.scale * p.out μ (p.sgd c μ W s) r' := funext fun r' => by rw [(hP s s.2).1]
  simp only [Fin.eta, hl, rate2, Term.eval]
  ring

theorem Prog.agrees_seed (hg : p.Good) (hr : ∀ q ∈ p.lrScales, p.lrExp c q = 1) {t : ℕ} (htT : t < T)
    (hP : p.Past c T W t) (hro : p.Agrees c T W t p.readout) (hout : p.OutAgrees c T W t) :
    p.Agrees c T W t .seed := by
  intro i r
  have hF := hg.fwd
  rw [p.ev_seed hg]
  have hl : ∀ s, (∀ u (r : Fin μ.dOut), (p.yv μ.dOut T s).eval μ u (p.trainMom T W) r = p.out μ (p.sgd c μ W s) r) →
      (fun r' : Fin μ.dOut => μ.κ p.scale * (p.yv μ.dOut T s).eval μ (fun _ => 0) (p.trainMom T W) r') =
        fun r' => μ.κ p.scale * p.out μ (p.sgd c μ W s) r' := fun s h => funext fun r' => by rw [h]
  by_cases ht : t = 0
  · subst ht
    have hy : ∀ r' : Fin μ.dOut, p.trainMom T W (p.vecs.length + μ.dOut + p.forward + r') = p.out μ (p.sgd c μ W 0) r' :=
      fun r' => by
        have h := hout (fun _ => 0) r'
        rw [Prog.yv, eval_addAll_ofFn] at h
        simpa [Term.eval, Prog.yS] using h
    rw [p.exprAt_zero]
    simp only [Tape.ev, Prog.lower, Term.eval, Prog.trainMom_def]
    refine Finset.sum_congr rfl fun r' _ => ?_
    have := r'.2
    rw [dite_eq_left_of_eq_true (eq_true r'.2)]
    simp only [Fin.eta, hy]
    congr 1
    exact p.train_vec μ hF W (show p.vecs.length + r'.val < p.vecs.length + μ.dOut by omega) i
  · rw [Prog.exprAt, ite_eq_right ht]
    simp only [Tape.ev, Term.eval, eval_addAll_ofFn, Prog.trainMom_def]
    refine Finset.sum_congr rfl fun r' _ => ?_
    have := r'.2
    rw [dite_eq_left_of_eq_true (eq_true r'.2), Fin.eta, hl t hout, p.readRows_sgd c hr, Finset.sum_range]
    congr 2
    · exact p.train_vec μ hF W (show p.vecs.length + r'.val < p.vecs.length + μ.dOut by omega) i
    · refine Finset.sum_congr rfl fun s _ => ?_
      have hs := (hP s s.2).2 _ (hg.readout.mono hF le_rfl (fun h => by cases h)) i r'
      simp only [Tape.ev, Prog.trainMom_def] at hs
      rw [dite_eq_left_of_eq_true (eq_true r'.2), Fin.eta, hl s (hP s s.2).1, hs]
      simp only [rate2, Term.eval]
      ring

section Shape

variable (d T t : ℕ)

theorem Prog.exprAt_c (q : ℕ) : p.exprAt d T t (.c q) = .c q := by
  cases t <;> simp [Prog.exprAt, Prog.lower]

theorem Prog.exprAt_act (f : Kernel) (x : Expr) : p.exprAt d T t (.act f x) = .act f (p.exprAt d T t x) := by
  cases t <;> simp [Prog.exprAt, Prog.lower, Prog.exprAt_zero]

theorem Prog.exprAt_vjp (f : Kernel) (dy x : Expr) :
    p.exprAt d T t (.vjp f dy x) = .vjp f (p.exprAt d T t dy) (p.exprAt d T t x) := by
  cases t <;> simp [Prog.exprAt, Prog.lower, Prog.exprAt_zero]

theorem Prog.exprAt_add (a b : Expr) : p.exprAt d T t (.add a b) = .add (p.exprAt d T t a) (p.exprAt d T t b) := by
  cases t <;> simp [Prog.exprAt, Prog.lower, Prog.exprAt_zero]

theorem Prog.exprAt_mul (a b : Expr) : p.exprAt d T t (.mul a b) = .mul (p.exprAt d T t a) (p.exprAt d T t b) := by
  cases t <;> simp [Prog.exprAt, Prog.lower, Prog.exprAt_zero]

end Shape

/-- A row map agrees at step `t` if the G-vars and the seed it reads do. -/
theorem Prog.agrees_expr (hg : p.Good) (hr : ∀ q ∈ p.lrScales, p.lrExp c q = 1) {t : ℕ} (hP : p.Past c T W t)
    {k : ℕ} {sd : Bool} (hG : ∀ k' < k, p.Agrees c T W t (.g k')) (hS : sd = true → p.Agrees c T W t .seed) :
    ∀ e : Expr, e.Below k p.vecs.length sd → p.Agrees c T W t e
  | .g _, h => hG _ h
  | .v _, h => p.agrees_v c hg hr hP h
  | .c q, _ => fun i r => by
    rw [p.exprAt_c]
    rfl
  | .act f x, h => fun i r => by
    rw [p.exprAt_act]
    exact congrArg f.fn (Prog.agrees_expr hg hr hP hG hS x h i r)
  | .vjp f dy x, h => fun i r => by
    rw [p.exprAt_vjp]
    exact congrArg₂ f.vjp (Prog.agrees_expr hg hr hP hG hS dy h.1 i r) (Prog.agrees_expr hg hr hP hG hS x h.2 i r)
  | .add a b, h => fun i r => by
    rw [p.exprAt_add]
    exact congrArg₂ (· + ·) (Prog.agrees_expr hg hr hP hG hS a h.1 i r) (Prog.agrees_expr hg hr hP hG hS b h.2 i r)
  | .mul a b, h => fun i r => by
    rw [p.exprAt_mul]
    exact congrArg₂ (· * ·) (Prog.agrees_expr hg hr hP hG hS a h.1 i r) (Prog.agrees_expr hg hr hP hG hS b h.2 i r)
  | .seed, h => hS h

/-- Every step before `T` agrees: the induction over steps, and within a step over instructions. -/
theorem Prog.train_agrees (hg : p.Good) (hfu : ∀ k < p.instrs.length, p.firstUse k = true)
    (hr : ∀ q ∈ p.lrScales, p.lrExp c q = 1) : ∀ t < T, p.OutAgrees c T W t ∧
      ∀ e, e.Below p.instrs.length p.vecs.length true → p.Agrees c T W t e := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro htT
    have hP : p.Past c T W t := fun s hs => ih s hs (by omega)
    have hupto : ∀ K ≤ p.instrs.length, (∀ k < K, p.forward ≤ k → p.Agrees c T W t .seed) →
        ∀ k < K, p.Agrees c T W t (.g k) := by
      intro K
      induction K with
      | zero => exact fun _ _ k hk => absurd hk (Nat.not_lt_zero k)
      | succ K ihK =>
        intro hK hS k hk
        rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
        · exact ihK (by omega) (fun k hk => hS k (by omega)) k hk
        · obtain ⟨i, hi⟩ : ∃ i, p.instrs[k]? = some i := ⟨_, List.getElem?_eq_getElem (by omega)⟩
          obtain ⟨-, hbe, -, -⟩ := p.input_below hg hi
          exact p.agrees_g c hg hfu hr htT hP hi (p.agrees_expr c hg hr hP (ihK (by omega) fun k hk => hS k (by omega))
            (fun h => hS k (by omega) (by simpa using h)) _ hbe)
    have hro := p.agrees_expr c hg hr hP (hupto _ hg.fwd fun k hk h => absurd h (by omega)) (fun h => by cases h) _
      hg.readout
    have hout := p.out_agrees c hg hr htT hP hro
    have hseed := p.agrees_seed c hg hr htT hP hro hout
    exact ⟨hout, p.agrees_expr c hg hr hP (hupto _ le_rfl fun _ _ _ => hseed) fun _ => hseed⟩

/-! ### Soundness and convergence of the trained tape -/

variable {c}

/-- **`Prog.train` is T SGD steps of the network the program computes.** For a compiled program whose certificate
    passes `trainCheck` (every parameter trained by plain SGD at learning-rate exponent 1 in its units), at every width
    `n` and draw `W`, each compiled row read at step `t < T` of the trained tape is that row of the network at the
    t-th SGD iterate from `W` (`Prog.sgd`), at every coordinate. -/
theorem train_sound (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) (W : Idx (p.matrices μ) n → ℝ)
    {t : ℕ} (htT : t < T) {row : Row} (hrow : row ∈ p.rows) (i : Fin n) :
    (p.train μ.dOut T).ev μ W (p.exprAt μ.dOut T t row.expr) i = p.ev μ (p.sgd c μ W t) row.expr i := by
  have hg := Prog.good_of_compile hc
  exact ((p.train_agrees c hg (fun k hk' => trainCheck_first hk hk')
    (fun q hq => Prog.lrExp_one (trainCheck_lr hk) hq) t htT).2 _ (hg.rows row hrow)) i 0

/-- **The master theorem for T SGD steps**: under the pivot premise and `NoKink` of the trained tape, continuity of
    ℓ' and no kink in the row at step `t`, each compiled row's mean square at the t-th SGD iterate converges, at rate
    ideal `I`, to its limit's. -/
theorem train_converge (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ}
    (hI : RateIdeal I s) (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hnk : (p.train μ.dOut T).NoKink μ)
    (hP : ((p.train μ.dOut T).denote μ).pivots I ((p.train μ.dOut T).denote μ).K) {t : ℕ} (htT : t < T)
    {row : Row} (hrow : row ∈ p.rows)
    (he : ∀ᵐ ξ ∂(stdPi ((p.train μ.dOut T).denote μ).K), ¬ (p.exprAt μ.dOut T t row.expr).Kinked μ
      (coord (((p.train μ.dOut T).denote μ).row ((p.train μ.dOut T).denote μ).K ξ))
      (coord fun b : Fin (((p.train μ.dOut T).denote μ).K + 1) => ((p.train μ.dOut T).denote μ).mstar b) 0) :
    CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ i, p.ev μ (p.sgd c μ W t) row.expr i ^ 2) / n)
      (∫ ξ, (p.exprAt μ.dOut T t row.expr).eval μ
        (coord (((p.train μ.dOut T).denote μ).row ((p.train μ.dOut T).denote μ).K ξ))
        (coord fun b : Fin (((p.train μ.dOut T).denote μ).K + 1) => ((p.train μ.dOut T).denote μ).mstar b) 0 ^ 2
        ∂(stdPi ((p.train μ.dOut T).denote μ).K)) := by
  have h := Tape.converge hI hℓ hnk hP _ he
  have hf : (fun (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) => (∑ i, p.ev μ (p.sgd c μ W t) row.expr i ^ 2) / (n : ℝ)) =
      fun (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) =>
        (∑ i, (p.train μ.dOut T).ev μ W (p.exprAt μ.dOut T t row.expr) i ^ 2) / (n : ℝ) :=
    funext fun n => funext fun W => by simp only [train_sound hc hk W htT hrow]
  rw [hf]
  exact h

end TensorEngine.Core.Netsor
