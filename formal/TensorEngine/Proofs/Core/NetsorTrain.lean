/- T steps of single-example full-batch gradient descent on the network a compiled program computes (`Prog.sgd`):
   `train_sound` (the tape's rows are the network's at each iterate), `delta_spec` (the step is the gradient step of
   `compile_sound`'s network) and `train_converge` (the master theorem for cross-moments of rows at any two steps). -/
import TensorEngine.Core.NetsorTrain
import TensorEngine.Proofs.Core.NetsorProg

open MeasureTheory TensorEngine.Programs TensorEngine.Rate TensorEngine.Programs.GenX.ParamControlled
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-! ### The check's facts -/

theorem trainCheck_plain {c : Cert} {p : Prog} (h : trainCheck c p = .ok ()) : p.plain = true := by
  cases hp : p.plain with
  | true => rfl
  | false => simp [trainCheck, hp, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h

theorem trainCheck_first {c : Cert} {p : Prog} (h : trainCheck c p = .ok ()) {k : ℕ} (hk : k < p.instrs.length) :
    p.firstUse k = true := by
  cases hf : (List.range p.instrs.length).find? (!p.firstUse ·) with
  | some k' =>
    by_cases hp : p.plain = false <;> simp [trainCheck, hf, hp, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h
  | none => simpa using List.find?_eq_none.1 hf k (List.mem_range.2 hk)

/-- The trained tape has no band: every matrix of the program is its parameter's only one. -/
theorem trainCheck_single {c : Cert} {p : Prog} (h : trainCheck c p = .ok ()) {q : String} (hq : q ∈ p.mats) :
    p.mats.count q = 1 := by
  have hpos : 0 < p.mats.count q := List.count_pos_iff.2 hq
  by_contra hne
  have hany : p.mats.any (1 < p.mats.count ·) = true := List.any_eq_true.2 ⟨q, hq, by simp only [decide_eq_true_eq]; omega⟩
  have hf : (List.range p.instrs.length).find? (!p.firstUse ·) = none :=
    List.find?_eq_none.2 fun k hk => by simpa using trainCheck_first h (List.mem_range.1 hk)
  by_cases hp : p.plain = false <;>
    simp [trainCheck, hf, hp, hany, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h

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

theorem Prog.vecGrad_mem {p : Prog} {j k : ℕ} {g : Expr} (h : p.vecGrad j = some (k, g)) : ∃ r ∈ p.rows, r.expr = g :=
    by
  simp only [Prog.vecGrad, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨q, -, t, -, r, hr, h⟩ := h
  exact ⟨r, List.mem_of_find?_eq_some hr, by simpa using (Prod.mk.inj (Option.some.inj h)).2⟩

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
  | .c _, _, _ | .lr _, _, _ | .lit _, _, _ => trivial
  | .act _ e, _, h | .neg e, _, h | .smap _ e, _, h => Term.Below.mono ha (e := e) h
  | .vjp _ _ _, _, h | .add _ _, _, h | .mul _ _, _, h => ⟨Term.Below.mono ha h.1, Term.Below.mono ha h.2⟩
  | .sum e, _, h | .loss e, _, h => Term.Below.mono ha (e := e) h

end Terms

/-! ### The network and its SGD run -/

variable (p : Prog) (z : ℕ → Bool) (μ : Model) {n : ℕ}

/-- Readout coordinate `r` at θ: y_r = (1/n) Σ_i u_r x̃. -/
def Prog.out (θ : Idx (p.matrices μ) n → ℝ) (r : Fin μ.dOut) : ℝ :=
  (∑ j, p.readRows z μ θ r j * p.ev z μ θ p.readout j) / n

/-- The network's model at θ: its loss read at the readout plus the readout bias, ℓ′(κy + b). -/
def Prog.model (θ : Idx (p.matrices μ) n → ℝ) : Model := { μ with loss := fun o => μ.loss (o + p.biasAt μ θ) }

/-- The network's row map `e` at θ: `Prog.ev` at its model. -/
def Prog.net (θ : Idx (p.matrices μ) n → ℝ) (e : Expr) (i : Fin n) : ℝ := p.ev z (p.model μ θ) θ e i

/-- The loss's input at θ: κ y + b. -/
def Prog.logitAt (θ : Idx (p.matrices μ) n → ℝ) (r : Fin μ.dOut) : ℝ :=
  μ.κ p.scale * p.out z (p.model μ θ) θ r + p.biasAt μ θ r

@[simp] theorem Prog.model_κ (θ : Idx (p.matrices μ) n → ℝ) : (p.model μ θ).κ = μ.κ := rfl

@[simp] theorem Prog.model_η (θ : Idx (p.matrices μ) n → ℝ) : (p.model μ θ).η = μ.η := rfl

/-- -η_q n κ_q / n^(3/2): the step of a draw entry read at base constant `q` (draw-unit rate η_q n), per unit of its
    gradient row. -/
def Model.stepAt (μ : Model) (n q : ℕ) : ℝ := -(μ.η q * n * μ.κ q / (n * Real.sqrt n))

theorem Prog.biasRows_le (d : ℕ) : p.biasRows d ≤ d := by
  unfold Prog.biasRows
  split_ifs <;> omega

/-- One gradient step at θ, entry `x`: -η n ∂L/∂x (a gradient row is n times the derivative; the output cotangent is
    ℓ′(κy + b), the network read at `Prog.model`); an initial vector's entry is its matrix's row sum over √n. The
    readout bias (width-free: rate η) moves every entry of its block by -η_b ∂L/∂b = -η_b κ_b ℓ′. -/
def Prog.delta (θ : Idx (p.matrices μ) n → ℝ) (x : Idx (p.matrices μ) n) : ℝ :=
  if _ : x.1.val < p.mats.length then
    match p.useOf x.1 false, p.useOf x.1 true with
    | some f, some b => μ.stepAt n f.scale * p.net z μ θ b.input x.2.1 * p.net z μ θ f.input x.2.2
    | _, _ => 0
  else if _ : x.1.val < p.mats.length + p.vecs.length then
    match p.vecGrad (x.1.val - p.mats.length) with
    | some (k, g) => μ.stepAt n k * p.net z μ θ g x.2.1
    | none => 0
  else if h : x.1.val < p.mats.length + p.vecs.length + μ.dOut then
    μ.stepAt n p.scale * μ.loss (p.logitAt z μ θ) ⟨x.1.val - p.mats.length - p.vecs.length, by omega⟩ *
      p.net z μ θ p.readout x.2.1
  else if h : p.mats.length + p.vecs.length + μ.dOut < x.1.val then match p.rbias with
    | some q =>
      -(μ.η (p.params.idxOf q) * μ.κ (p.params.idxOf q)) *
        μ.loss (p.logitAt z μ θ) ⟨x.1.val - (p.mats.length + p.vecs.length + μ.dOut) - 1, by
          have := x.1.2
          have := p.biasRows_le μ.dOut
          unfold Prog.matrices at *
          omega⟩
    | none => 0
  else 0

/-- The SGD iterates from the draw `W`. -/
def Prog.sgd (W : Idx (p.matrices μ) n → ℝ) : ℕ → Idx (p.matrices μ) n → ℝ
  | 0 => W
  | t + 1 => fun x => Prog.sgd W t x + p.delta z μ (Prog.sgd W t) x

theorem Prog.sgd_eq (W : Idx (p.matrices μ) n → ℝ) (t : ℕ) (x : Idx (p.matrices μ) n) :
    p.sgd z μ W t x = W x + ∑ s ∈ Finset.range t, p.delta z μ (p.sgd z μ W s) x := by
  induction t with
  | zero => simp [Prog.sgd]
  | succ t ih =>
    rw [Finset.sum_range_succ, ← add_assoc, ← ih]
    rfl

/-! ### Stages -/

variable {p z} (d T : ℕ)

theorem Prog.off_eq {z : ℕ → Bool} {t : ℕ} : p.off d T t = (p.tape z d).stages.length + (t - 1) * p.block d T := by
  simp only [Prog.off, Prog.tape, List.length_append, List.length_map, List.length_range, List.length_take,
    List.length_drop]
  omega

theorem Prog.train_pre {a : ℕ} (ha : a < (p.tape z d).stages.length) :
    (p.train z d T).stages[a]? = (p.tape z d).stages[a]? :=
  List.getElem?_append_left ha

theorem Prog.train_slot {t j : ℕ} (ht : 1 ≤ t) (htT : t < T) (hj : j < p.block d T) :
    (p.train z d T).stages[p.off d T t + j]? = some (p.slot d T t j) := by
  have hB : 0 < p.block d T := by omega
  have hlt : (t - 1) * p.block d T + j < (T - 1) * p.block d T := by
    have : (t - 1) * p.block d T + p.block d T ≤ (T - 1) * p.block d T := by
      rw [← Nat.succ_mul]
      exact Nat.mul_le_mul_right _ (by omega)
    omega
  rw [p.off_eq (z := z)]
  simp only [Prog.train, add_assoc]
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

theorem Prog.off_le (t : ℕ) :
    p.vecs.length + d + p.instrs.length + d ≤ p.off d T t := by
  unfold Prog.off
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

theorem Prog.bnd_le_off {s t k : ℕ} {sd : Bool} (hst : s < t)
    (hk : k ≤ p.instrs.length) (hsd : sd = true → p.forward ≤ k) : p.bnd d T s k sd ≤ p.off d T t := by
  unfold Prog.bnd
  split_ifs with h0 h1 h1
  · have := p.off_le (d := d) (T := T) t
    have := hsd h1
    omega
  · have := p.off_le (d := d) (T := T) t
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
  · have := p.off_le (d := d) (T := T) t
    omega
  · have := p.off_step h0 hst (d := d) (T := T)
    have := p.slots_le (d := d) (T := T) le_rfl hF
    have := Nat.mul_le_mul_right T hF
    unfold Prog.block at *
    omega

theorem rate2_below {d R a : ℕ} (q : ℕ) : (rate2 q).Below d R a := by simp [rate2, Term.Below]

theorem rate3_below {d R a : ℕ} (q b : ℕ) : (rate3 q b).Below d R a := by simp [rate3, rate2, Term.Below]

theorem Prog.logit_eq (t : ℕ) :
    p.logit d T t = addAll (.mul (.c p.scale) (p.yv d T t)) (p.biasSteps fun s : Fin t => .loss (p.logit d T s)) := by
  rw [Prog.logit]
  rfl

theorem Prog.ybnd_lt_le (hF : p.forward ≤ p.instrs.length) {s t : ℕ} (hst : s < t) :
    p.ybnd d T s ≤ p.ybnd d T t := by
  refine (p.ybnd_le_off hF hst).trans ?_
  unfold Prog.ybnd
  rw [ite_eq_right (Nat.ne_zero_of_lt hst)]
  omega

theorem Prog.yv_below_of (hF : p.forward ≤ p.instrs.length) {t : ℕ} (htT : t < T)
    (ih : ∀ s < t, (p.logit d T s).Below d d (p.ybnd d T s)) : (p.yv d T t).Below d d (p.ybnd d T t) := by
  rw [Prog.yv, Prog.yAt]
  refine below_addAll ?_ fun s => ⟨rate2_below _, ⟨(ih s s.2).mono (p.ybnd_lt_le hF s.2), ?_⟩⟩
  · simp only [Term.Below, Prog.yS, Prog.ybnd, Prog.yStage]
    split_ifs <;> omega
  · simp only [Term.Below, Prog.xS, Prog.ybnd]
    rw [ite_eq_right (Nat.ne_zero_of_lt s.2)]
    omega

theorem Prog.logit_below (hF : p.forward ≤ p.instrs.length) :
    ∀ t, t < T → (p.logit d T t).Below d d (p.ybnd d T t) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro htT
    have ih' : ∀ s < t, (p.logit d T s).Below d d (p.ybnd d T s) := fun s hs => ih s hs (by omega)
    rw [Prog.logit_eq]
    have hy : (Term.mul (.c p.scale) (p.yv d T t)).Below d d (p.ybnd d T t) := ⟨trivial, p.yv_below_of hF htT ih'⟩
    unfold Prog.biasSteps
    split
    · exact below_addAll hy fun s => ⟨trivial, rate2_below _, (ih' s s.2).mono (p.ybnd_lt_le hF s.2)⟩
    · exact hy

theorem Prog.yv_below (hF : p.forward ≤ p.instrs.length) {t : ℕ} (htT : t < T) :
    (p.yv d T t).Below d d (p.ybnd d T t) :=
  p.yv_below_of hF htT fun s hs => p.logit_below hF s (by omega)

theorem Prog.exprAt_zero (e : Expr) : p.exprAt d T 0 e = p.lower d e := by
  cases e <;> simp [Prog.exprAt]

theorem Prog.slot_lt_bnd {t k k' s : ℕ} {sd : Bool} (ht : t ≠ 0) (hk' : k' < k) (hsd : sd = true → p.forward ≤ k)
    (hsd' : sd = false → k ≤ p.forward) (hs : s < T) :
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

/-- An instruction's input, as `Good` reads it. -/
theorem Prog.input_below (hg : p.Good) {k : ℕ} {i : Instr} (hk : p.instrs[k]? = some i) :
    k ≤ p.instrs.length ∧ i.input.Below k p.vecs.length (decide (p.forward ≤ k)) ∧ i.mat < p.mats.length ∧
      i.tr = decide (p.forward ≤ k) := by
  have hkl := (List.getElem?_eq_some_iff.1 hk).1
  obtain ⟨m, sc, e, hie, hml, hbe⟩ := hg.instr k hkl
  obtain rfl : i = Instr.mk m (decide (p.forward ≤ k)) sc e false := Option.some.inj (hk.symm.trans hie)
  exact ⟨hkl.le, hbe, hml, rfl⟩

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
    (h R).mono ((p.bnd_le_off hst hk' hsd').trans (p.off_le_bnd (by omega)))
  refine Prog.exprAt.induct p (motive := fun t e => t < T → ∀ {k : ℕ} {sd : Bool}, k ≤ p.instrs.length →
      (sd = true → p.forward ≤ k) → (sd = false → k ≤ p.forward) → e.Below k p.vecs.length sd →
      ∀ R, (p.exprAt μ.dOut T t e).Below μ.dOut R (p.bnd μ.dOut T t k sd)) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · intro e _ k sd hk hsd hsd' he R
    rw [Prog.exprAt_zero]
    refine Prog.lower_below p μ (fun j hj => ?_) ?_ (fun h => ?_) e he
    · unfold Prog.gStage Prog.bnd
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
  · intro t ht k' i hi f b hb hf ih htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    simp only [hi, hf, hb]
    refine below_addAll ?_ fun s => ⟨rate3_below _ _, ?_, ?_⟩
    · simp only [Term.Below, Prog.gS, ht, ite_false]
      exact p.slot_lt_bnd ht he hsd hsd' (by omega)
    · exact p.slot_lt_bnd ht he hsd hsd' (by omega)
    · by_cases htr : i.tr
      · obtain ⟨kf, hkf⟩ := Prog.useOf_mem hf
        obtain ⟨hl, hbe', -, -⟩ := p.input_below hg hkf
        simp only [htr, ↓reduceIte] at ih ⊢
        refine hprev s.2 hl of_decide_eq_true (ih s (by omega) hl of_decide_eq_true
          (fun h => ?_) (by simpa using hbe')) R
        simp only [decide_eq_false_iff_not, not_le] at h
        exact h.le
      · obtain ⟨kb, hkb⟩ := Prog.useOf_mem hb
        obtain ⟨hl, hbe', -, -⟩ := p.input_below hg hkb
        simp only [htr, Bool.false_eq_true, ↓reduceIte] at ih ⊢
        refine hprev s.2 hl of_decide_eq_true (ih s (by omega) hl of_decide_eq_true
          (fun h => ?_) (by simpa using hbe')) R
        simp only [decide_eq_false_iff_not, not_le] at h
        exact h.le
  · intro t ht k' i hi hne htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    simp only [hi]
    have hrow : (Term.row (p.gS μ.dOut T t k')).Below μ.dOut R (p.bnd μ.dOut T t k sd) := by
      simp only [Term.Below, Prog.gS, ht, ite_false]
      exact p.slot_lt_bnd ht he hsd hsd' (by omega)
    rcases hf : p.useOf i.mat false with _ | f <;> rcases hb : p.useOf i.mat true with _ | b <;>
      first | exact hrow | exact absurd ⟨f, b, hf, hb⟩ (by simpa using hne)
  · intro t ht j hj htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    simp only [hj, Term.Below]
    have := p.off_le (d := μ.dOut) (T := T) t
    have := p.off_le_bnd (d := μ.dOut) (T := T) (k := k) (sd := sd) ht
    simp only [Expr.Below] at he
    omega
  · intro t ht j k0 g hj ih htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    simp only [hj]
    obtain ⟨r, hr, rfl⟩ := Prog.vecGrad_mem hj
    refine below_addAll ?_ fun s => ⟨rate2_below _, hprev s.2 le_rfl (fun _ => hF)
      (ih s (by omega) le_rfl (fun _ => hF) (by simp) (hg.rows r hr)) R⟩
    have := p.off_le (d := μ.dOut) (T := T) t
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
  · intro t ht q _ k sd _ _ _ _ R
    rw [Prog.exprAt, ite_eq_right ht]
    trivial
  · intro t ht b _ k sd _ _ _ _ R
    rw [Prog.exprAt, ite_eq_right ht]
    trivial
  · intro t ht f x ih htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    exact ih htT hk hsd hsd' he R
  · intro t ht ih htT k sd hk hsd hsd' he R
    rw [Prog.exprAt, ite_eq_right ht]
    simp only [Expr.Below] at he
    subst he
    have hfk := hsd rfl
    have hy : p.ybnd μ.dOut T t ≤ p.bnd μ.dOut T t k true := by
      unfold Prog.ybnd Prog.bnd
      simp only [ht, ite_false, ite_true]
      omega
    refine ⟨(p.logit_below hF t htT).mono hy, below_addAll ?_ fun s => ⟨rate2_below _,
      (p.logit_below hF s (by omega)).mono ((p.ybnd_le_off hF s.2).trans (p.off_le_bnd ht)),
      hprev s.2 hF (fun _ => le_rfl) (ih s (by omega) hF (fun h => by cases h) (fun _ => le_rfl) hg.readout) _⟩⟩
    have := p.off_le (d := μ.dOut) (T := T) t
    have := p.off_le_bnd (d := μ.dOut) (T := T) (k := k) (sd := true) ht
    simp only [Term.Below]
    omega

/-! ### The network at its iterates -/

theorem Prog.vec_lt {a : ℕ} (ha : a < p.vecs.length + μ.dOut) : p.mats.length + a < p.matrices μ := by
  simp only [Prog.matrices]
  omega

/-- An initial vector's row: its matrix's row sum over √n. -/
theorem Prog.exec_vec (θ : Idx (p.matrices μ) n → ℝ) {a : ℕ} (ha : a < p.vecs.length + μ.dOut)
    (hz : z a = false) (i : Fin n) :
    coord (p.exec z μ θ i) a = Ops.linear (1 / Real.sqrt n) (blk θ ⟨_, p.vec_lt μ ha⟩) (fun _ => 1) i :=
  (p.tape z μ.dOut).row_vec μ θ (p.stage_vec μ.dOut ha hz) _ i

/-- The trained tape's initial vectors are the init tape's. -/
theorem Prog.train_vec (hF : p.forward ≤ p.instrs.length) (W : Idx (p.matrices μ) n → ℝ) {a : ℕ}
    (ha : a < p.vecs.length + μ.dOut) (hz : z a = false) (i : Fin n) :
    coord (((p.train z μ.dOut T).denote μ).rows ((p.train z μ.dOut T).denote μ).K n W i) a = coord (p.exec z μ W i) a := by
  have hl := p.tape_length (z := z) μ.dOut hF
  rw [p.exec_vec μ W ha hz]
  refine (p.train z μ.dOut T).row_vec μ W ?_ _ i
  rw [p.train_pre μ.dOut T (by omega), p.stage_vec μ.dOut ha hz]

theorem Prog.delta_vec (θ : Idx (p.matrices μ) n → ℝ) {a : ℕ} (ha : a < p.vecs.length + μ.dOut) (i b : Fin n) :
    p.delta z μ θ (⟨_, p.vec_lt μ ha⟩, i, b) =
      if hj : a < p.vecs.length then
        match p.vecGrad a with
        | some (k, g) => μ.stepAt n k * p.net z μ θ g i
        | none => 0
      else μ.stepAt n p.scale * μ.loss (p.logitAt z μ θ) ⟨a - p.vecs.length, by omega⟩ * p.net z μ θ p.readout i := by
  unfold Prog.delta
  simp only [Nat.add_sub_cancel_left]
  rw [dite_eq_right_of_eq_false (by simp)]
  by_cases hj : a < p.vecs.length
  · rw [dite_eq_left_of_eq_true (by simp [hj]), dite_eq_left_of_eq_true (eq_true hj)]
  · rw [dite_eq_right_of_eq_false (by simp [hj]), dite_eq_left_of_eq_true (by simp <;> omega),
      dite_eq_right_of_eq_false (eq_false hj)]

/-- An initial vector's row at the t-th iterate: its init row plus each step's change, √n times its draw rows'. -/
theorem Prog.exec_sgd_vec (W : Idx (p.matrices μ) n → ℝ) (t : ℕ) {a : ℕ} (ha : a < p.vecs.length + μ.dOut)
    (hz : z a = false) (i : Fin n) :
    coord (p.exec z μ (p.sgd z μ W t) i) a = coord (p.exec z μ W i) a +
      ∑ s ∈ Finset.range t, Real.sqrt n * p.delta z μ (p.sgd z μ W s) (⟨_, p.vec_lt μ ha⟩, i, i) := by
  have hcol : ∀ s (b : Fin n), p.delta z μ (p.sgd z μ W s) (⟨_, p.vec_lt μ ha⟩, i, b) =
      p.delta z μ (p.sgd z μ W s) (⟨_, p.vec_lt μ ha⟩, i, i) := fun s b => by
    rw [p.delta_vec μ _ ha, p.delta_vec μ _ ha]
  rw [p.exec_vec μ _ ha hz, p.exec_vec μ _ ha hz]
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
    (j : Fin n) : Ops.linear f (blk (p.sgd z μ W t) m) x j =
      Ops.linear f (blk W m) x j + ∑ s ∈ Finset.range t, Ops.linear f (blk (p.delta z μ (p.sgd z μ W s)) m) x j := by
  simp only [Ops.linear_apply, blk, p.sgd_eq, add_mul, Finset.sum_add_distrib, Finset.sum_mul]
  rw [Finset.sum_comm]

theorem Prog.linearT_sgd (W : Idx (p.matrices μ) n → ℝ) (t : ℕ) (m : Fin (p.matrices μ)) (f : ℝ) (x : Fin n → ℝ)
    (j : Fin n) : Ops.linearT f (blk (p.sgd z μ W t) m) x j =
      Ops.linearT f (blk W m) x j + ∑ s ∈ Finset.range t, Ops.linearT f (blk (p.delta z μ (p.sgd z μ W s)) m) x j := by
  simp only [Ops.linearT_apply, blk, p.sgd_eq, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
  rw [Finset.sum_comm (s := Finset.univ), add_mul, Finset.sum_mul (s := Finset.range t)]

theorem Prog.delta_mat (θ : Idx (p.matrices μ) n → ℝ) {m : Fin (p.matrices μ)} (hm : m.val < p.mats.length)
    (a b : Fin n) : p.delta z μ θ (m, a, b) = match p.useOf m false, p.useOf m true with
      | some f, some o => μ.stepAt n f.scale * p.net z μ θ o.input a * p.net z μ θ f.input b
      | _, _ => 0 := by
  unfold Prog.delta
  rw [dite_eq_left_of_eq_true (eq_true hm)]

theorem Model.stepAt_eq (μ : Model) {n q : ℕ} (hn : 0 < n) :
    μ.stepAt n q * (1 / Real.sqrt n) = -(μ.η q * μ.κ q) / n := by
  have hs : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt (Nat.cast_nonneg n)
  have hs0 : Real.sqrt n ≠ 0 := by positivity
  have hn0 : (n : ℝ) ≠ 0 := by positivity
  rw [Model.stepAt]
  field_simp
  rw [Real.sq_sqrt (Nat.cast_nonneg n)]
  ring

theorem Prog.net_g (θ : Idx (p.matrices μ) n → ℝ) (hg : p.Wf) {k m sc : ℕ} {e : Expr}
    (hk : p.instrs[k]? = some (Instr.mk m (decide (p.forward ≤ k)) sc e false)) (hm : m < p.matrices μ)
    (hb : e.Below k p.vecs.length (decide (p.forward ≤ k))) (i : Fin n) :
    p.net z μ θ (.g k) i =
      if p.forward ≤ k then Ops.linearT (μ.κ sc * (1 / Real.sqrt n)) (blk θ ⟨m, hm⟩) (fun j => p.net z μ θ e j) i
      else Ops.linear (μ.κ sc * (1 / Real.sqrt n)) (blk θ ⟨m, hm⟩) (fun j => p.net z μ θ e j) i :=
  p.ev_g (p.model μ θ) θ hg hk hm hb i

theorem Prog.exec_model_vec (θ : Idx (p.matrices μ) n → ℝ) {a : ℕ} (ha : a < p.vecs.length + μ.dOut)
    (hz : z a = false) (i : Fin n) : coord (p.exec z (p.model μ θ) θ i) a = coord (p.exec z μ θ i) a :=
  (p.exec_vec (p.model μ θ) θ ha hz i).trans (p.exec_vec μ θ ha hz i).symm

/-- A G-var at the t-th iterate: its init matrix's, plus each step's rank-one change read through its input. -/
theorem Prog.ev_g_sgd (hg : p.Good) (hfu : ∀ k < p.instrs.length, p.firstUse k = true)
    (W : Idx (p.matrices μ) n → ℝ) (t : ℕ) {k : ℕ} {i : Instr}
    (hk : p.instrs[k]? = some i) (hm : i.mat < p.matrices μ) (j : Fin n) :
    p.net z μ (p.sgd z μ W t) (.g k) j =
      (if i.tr then Ops.linearT (μ.κ i.scale * (1 / Real.sqrt n)) (blk W ⟨i.mat, hm⟩)
          (fun b => p.net z μ (p.sgd z μ W t) i.input b) j
        else Ops.linear (μ.κ i.scale * (1 / Real.sqrt n)) (blk W ⟨i.mat, hm⟩)
          (fun b => p.net z μ (p.sgd z μ W t) i.input b) j) +
      match p.useOf i.mat false, p.useOf i.mat true with
      | some f, some b => ∑ s ∈ Finset.range t, -(μ.η f.scale * μ.κ f.scale) * μ.κ i.scale *
          ((∑ a, p.net z μ (p.sgd z μ W s) i.input a * p.net z μ (p.sgd z μ W t) i.input a) / n) *
          p.net z μ (p.sgd z μ W s) (if i.tr then f.input else b.input) j
      | _, _ => 0 := by
  have hkl := (List.getElem?_eq_some_iff.1 hk).1
  obtain ⟨m, sc, e, hie, hml, hbe⟩ := hg.instr k hkl
  obtain rfl : i = Instr.mk m (decide (p.forward ≤ k)) sc e false := Option.some.inj (hk.symm.trans hie)
  have hself := Prog.useOf_self (hfu k hkl) hk
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) j.2
  have hδ := fun θ : Idx (p.matrices μ) n → ℝ => p.delta_mat (z := z) μ θ (m := ⟨m, hm⟩) hml
  rw [p.net_g μ _ hg.wf hk hm hbe j]
  by_cases hF : p.forward ≤ k
  · simp only [hF, decide_true, ite_true] at hself ⊢
    rw [p.linearT_sgd, hself]
    congr 1
    rcases ho : p.useOf m false with _ | o
    · refine Finset.sum_eq_zero fun s _ => ?_
      simp [Ops.linearT_apply, blk, hδ, ho, hself]
    · refine Finset.sum_congr rfl fun s _ => ?_
      have h := μ.stepAt_eq (q := o.scale) hn
      simp only [Ops.linearT_apply, blk, hδ, ho, hself]
      have hsum : ∑ a, p.net z μ (p.sgd z μ W t) e a * (μ.stepAt n o.scale * p.net z μ (p.sgd z μ W s) e a *
          p.net z μ (p.sgd z μ W s) o.input j) = μ.stepAt n o.scale * p.net z μ (p.sgd z μ W s) o.input j *
          ∑ a, p.net z μ (p.sgd z μ W s) e a * p.net z μ (p.sgd z μ W t) e a := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun a _ => by ring
      rw [hsum]
      linear_combination (μ.κ sc * p.net z μ (p.sgd z μ W s) o.input j *
        ∑ a, p.net z μ (p.sgd z μ W s) e a * p.net z μ (p.sgd z μ W t) e a) * h
  · simp only [hF, decide_false, ite_false, Bool.false_eq_true] at hself ⊢
    rw [p.linear_sgd, hself]
    congr 1
    rcases ho : p.useOf m true with _ | o
    · refine Finset.sum_eq_zero fun s _ => ?_
      simp [Ops.linear_apply, blk, hδ, ho, hself]
    · refine Finset.sum_congr rfl fun s _ => ?_
      have h := μ.stepAt_eq (q := sc) hn
      simp only [Ops.linear_apply, blk, hδ, ho, hself]
      have hsum : ∑ b, μ.stepAt n sc * p.net z μ (p.sgd z μ W s) o.input j * p.net z μ (p.sgd z μ W s) e b *
          p.net z μ (p.sgd z μ W t) e b = μ.stepAt n sc * p.net z μ (p.sgd z μ W s) o.input j *
          ∑ b, p.net z μ (p.sgd z μ W s) e b * p.net z μ (p.sgd z μ W t) e b := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun b _ => by ring
      rw [hsum]
      linear_combination (μ.κ sc * p.net z μ (p.sgd z μ W s) o.input j *
        ∑ a, p.net z μ (p.sgd z μ W s) e a * p.net z μ (p.sgd z μ W t) e a) * h

/-! ### The trained tape's stages -/

theorem Prog.Good.instr_mom {p : Prog} (hg : p.Good) {k : ℕ} {i : Instr} (hk : p.instrs[k]? = some i) : i.mom = false := by
  obtain ⟨m, sc, e, hi, -⟩ := hg.instr k (List.getElem?_eq_some_iff.1 hk).1
  rw [hk] at hi
  cases Option.some.inj hi
  rfl

theorem Prog.train_gvar (hg : p.Good) {t k : ℕ} {i : Instr} (htT : t < T) (hk : p.instrs[k]? = some i) :
    (p.train z μ.dOut T).stages[p.gS μ.dOut T t k]? = some (.gvar i.mat i.tr i.scale (p.exprAt μ.dOut T t i.input)) := by
  have hF := hg.fwd
  have hkl := (List.getElem?_eq_some_iff.1 hk).1
  by_cases ht : t = 0
  · subst ht
    have hl := p.tape_length (z := z) μ.dOut hF
    rw [Prog.gS, if_pos rfl, p.train_pre μ.dOut T (by unfold Prog.gStage <;> split_ifs <;> omega), p.stage_gvar μ hF hk (hg.instr_mom hk),
      p.exprAt_zero]
  · rw [Prog.gS, ite_eq_right ht, p.train_slot μ.dOut T (by omega) htT (p.islot_lt μ.dOut T hkl (by omega) hF),
      p.slot_instr μ.dOut T (by omega)]
    simp [Prog.instrStage, hk]

theorem Prog.train_mom (hg : p.Good) {t k s : ℕ} {i : Instr}
    (htT : t < T) (hst : s < t) (hk : p.instrs[k]? = some i) :
    (p.train z μ.dOut T).stages[p.mS μ.dOut T t k s]? =
      some (.mom (p.momMat μ.dOut) (.mul (p.exprAt μ.dOut T s i.input) (p.exprAt μ.dOut T t i.input))) := by
  have hkl := (List.getElem?_eq_some_iff.1 hk).1
  rw [Prog.mS, p.train_slot μ.dOut T (by omega) htT (p.islot_lt μ.dOut T hkl (by omega) hg.fwd),
    p.slot_instr μ.dOut T (by omega)]
  simp [Prog.instrStage, hk, show s ≠ T - 1 by omega, hst]

theorem Prog.train_y (hg : p.Good) {t r : ℕ} (htT : t < T) (hr : r < μ.dOut) : ∃ M,
    (p.train z μ.dOut T).stages[p.yS μ.dOut T t + r]? =
      some (.mom M (.mul (.row (p.vecs.length + r)) (p.exprAt μ.dOut T t p.readout))) := by
  have hF := hg.fwd
  by_cases ht : t = 0
  · subst ht
    have hl := p.tape_length (z := z) μ.dOut hF
    refine ⟨p.mats.length + p.vectors μ, ?_⟩
    rw [p.train_pre μ.dOut T (by simp only [Prog.yS, Prog.yStage, ite_true] <;> omega), p.exprAt_zero]
    exact p.stage_y μ hr hF
  · refine ⟨p.momMat μ.dOut, ?_⟩
    rw [Prog.yS, ite_eq_right ht, add_assoc, p.train_slot μ.dOut T (by omega) htT ?_, p.slot_y μ.dOut T hr]
    have := p.slots_le (d := μ.dOut) (T := T) le_rfl hF
    unfold Prog.block at *
    omega

theorem Prog.train_x (hg : p.Good) {t s : ℕ} (htT : t < T) (hst : s < t) : ∃ M,
    (p.train z μ.dOut T).stages[p.xS μ.dOut T t s]? =
      some (.mom M (.mul (p.exprAt μ.dOut T s p.readout) (p.exprAt μ.dOut T t p.readout))) := by
  refine ⟨p.momMat μ.dOut, ?_⟩
  rw [Prog.xS, add_assoc, add_assoc, p.train_slot μ.dOut T (by omega) htT ?_, ← add_assoc, p.slot_x μ.dOut T hst htT]
  have := p.slots_le (d := μ.dOut) (T := T) le_rfl hg.fwd
  unfold Prog.block at *
  omega

/-! ### Agreement, step by step -/

variable {μ} (W : Idx (p.matrices μ) n → ℝ) (T)

/-- The trained tape's moments at the horizon. -/
def Prog.trainMom (p : Prog) (z : ℕ → Bool) {μ : Model} {n : ℕ} (T : ℕ) (W : Idx (p.matrices μ) n → ℝ) : ℕ → ℝ :=
  coord fun b : Fin (((p.train z μ.dOut T).denote μ).K + 1) =>
    ((p.train z μ.dOut T).denote μ).moment ((p.train z μ.dOut T).denote μ).K b n W

theorem Prog.trainMom_def : (coord fun b : Fin (((p.train z μ.dOut T).denote μ).K + 1) =>
    ((p.train z μ.dOut T).denote μ).moment ((p.train z μ.dOut T).denote μ).K b n W) = p.trainMom z T W := rfl

/-- Row map `e` read at step `t` of the trained tape is the network's at the t-th iterate, at every readout
    coordinate. -/
def Prog.Agrees (t : ℕ) (e : Expr) : Prop :=
  ∀ i r, (p.train noZero μ.dOut T).ev μ W (p.exprAt μ.dOut T t e) i r = p.net noZero μ (p.sgd noZero μ W t) e i

/-- The readout's moments at step `t` are the network's outputs at the t-th iterate, and at positive width (where the
    readout bias's blocks have entries) the loss's input is its. -/
def Prog.OutAgrees (t : ℕ) : Prop :=
  ∀ u (r : Fin μ.dOut), (p.yv μ.dOut T t).eval μ u (p.trainMom noZero T W) r =
      p.out noZero (p.model μ (p.sgd noZero μ W t)) (p.sgd noZero μ W t) r ∧
    (0 < n → (p.logit μ.dOut T t).eval μ u (p.trainMom noZero T W) r = p.logitAt noZero μ (p.sgd noZero μ W t) r)

/-- The program is plain and every step before `t` agrees. -/
def Prog.Past (t : ℕ) : Prop :=
  p.plain = true ∧ ∀ s < t, p.OutAgrees T W s ∧
    ∀ e, e.Below p.instrs.length p.vecs.length true → e.plain = true → p.Agrees T W s e

variable {W T}

theorem Model.sqrt_stepAt (μ : Model) {n q : ℕ} (hn : 0 < n) :
    Real.sqrt n * μ.stepAt n q = -(μ.η q * μ.κ q) := by
  have hs0 : Real.sqrt n ≠ 0 := by positivity
  have hn0 : (n : ℝ) ≠ 0 := by positivity
  rw [Model.stepAt]
  field_simp

theorem Prog.agrees_v (hg : p.Good) {t : ℕ} (hP : p.Past T W t)
    {j : ℕ} (hj : j < p.vecs.length) : p.Agrees T W t (.v j) := by
  intro i r
  have hF := hg.fwd
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) i.2
  have hjd : j < p.vecs.length + μ.dOut := by omega
  have hz : noZero j = false := rfl
  show _ = coord (p.exec noZero (p.model μ (p.sgd noZero μ W t)) (p.sgd noZero μ W t) i) j
  rw [p.exec_model_vec μ _ hjd hz i]
  by_cases ht : t = 0
  · subst ht
    rw [p.exprAt_zero]
    exact p.train_vec μ hF W hjd hz i
  · rw [p.exec_sgd_vec μ W t hjd hz i, Prog.exprAt, ite_eq_right ht]
    have hδ : ∀ s, p.delta noZero μ (p.sgd noZero μ W s) (⟨_, p.vec_lt μ hjd⟩, i, i) = match p.vecGrad j with
        | some (k, g) => μ.stepAt n k * p.net noZero μ (p.sgd noZero μ W s) g i
        | none => 0 := fun s => by
      rw [p.delta_vec μ _ hjd, dite_eq_left_of_eq_true (eq_true hj)]
    simp only [hδ]
    rcases hv : p.vecGrad j with _ | ⟨k, g⟩
    · simp only [mul_zero, Finset.sum_const_zero, add_zero]
      exact p.train_vec μ hF W hjd hz i
    · obtain ⟨row, hrow, rfl⟩ := Prog.vecGrad_mem hv
      simp only [Tape.ev, eval_addAll_ofFn]
      rw [Finset.sum_range (fun s => Real.sqrt n * (μ.stepAt n k * p.net noZero μ (p.sgd noZero μ W s) row.expr i))]
      congr 1
      · exact p.train_vec μ hF W hjd hz i
      · refine Finset.sum_congr rfl fun s _ => ?_
        have h := (hP.2 s s.2).2 _ (hg.rows row hrow) (Prog.plain_row hP.1 hrow) i r
        simp only [Tape.ev] at h
        simp only [Term.eval, rate2, h, ← mul_assoc, μ.sqrt_stepAt hn]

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
    unfold Prog.bnd Prog.gS Prog.gStage
    by_cases hF : p.forward ≤ k
    · simp only [hF, decide_true, ite_true, show ¬ k < p.forward by omega, ite_false]
      omega
    · simp only [hF, decide_false, ite_false, Bool.false_eq_true, show k < p.forward by omega, ite_true]
      omega
  · rw [Prog.gS, ite_eq_right ht]
    exact p.bnd_le_islot ht

theorem Prog.input_exprAt_below (hg : p.Good) {t k : ℕ} {i : Instr} (htT : t < T) (hk : p.instrs[k]? = some i)
    {a : ℕ} (ha : p.bnd μ.dOut T t k (decide (p.forward ≤ k)) ≤ a) (R : ℕ) :
    (p.exprAt μ.dOut T t i.input).Below μ.dOut R a := by
  obtain ⟨hkl, hbe, -, -⟩ := p.input_below hg hk
  refine (p.exprAt_below μ hg t _ htT hkl (fun h => by simpa using h) (fun h => ?_) hbe R).mono ha
  simp only [decide_eq_false_iff_not, not_le] at h
  exact h.le

theorem Prog.agrees_g (hg : p.Good) (hfu : ∀ k < p.instrs.length, p.firstUse k = true)
    {t : ℕ} (htT : t < T) (hP : p.Past T W t) {k : ℕ} {i : Instr}
    (hk : p.instrs[k]? = some i) (hin : p.Agrees T W t i.input) : p.Agrees T W t (.g k) := by
  intro j r
  have hF := hg.fwd
  obtain ⟨hkl, hbe, hml, -⟩ := p.input_below hg hk
  have hm : i.mat < p.matrices μ := by
    simp only [Prog.matrices]
    omega
  have hrow := (p.train noZero μ.dOut T).row_gvar μ W (p.train_gvar μ hg htT hk)
    (p.input_exprAt_below hg htT hk p.bnd_le_gS 1) hm j
  have hin' : (fun b => (p.train noZero μ.dOut T).ev μ W (p.exprAt μ.dOut T t i.input) b) =
      fun b => p.net noZero μ (p.sgd noZero μ W t) i.input b := funext fun b => hin b 0
  rw [hin'] at hrow
  rw [p.ev_g_sgd μ hg hfu W t hk hm j]
  by_cases ht : t = 0
  · subst ht
    rw [p.exprAt_zero]
    have hrow0 : (p.train noZero μ.dOut T).ev μ W (p.lower μ.dOut (.g k)) j r =
        coord (((p.train noZero μ.dOut T).denote μ).rows ((p.train noZero μ.dOut T).denote μ).K n W j) (p.gS μ.dOut T 0 k) := by
      simp only [Prog.lower, Prog.gS, ite_true]
      rfl
    rw [hrow0, hrow]
    simp only [Finset.range_zero, Finset.sum_empty]
    rcases p.useOf i.mat false with _ | f <;> rcases p.useOf i.mat true with _ | b <;>
      exact (add_zero (_ : ℝ)).symm
  · rw [Prog.exprAt, ite_eq_right ht]
    simp only [hk]
    have hrow' : (p.train noZero μ.dOut T).ev μ W (.row (p.gS μ.dOut T t k)) j r = _ := hrow
    rcases hf : p.useOf i.mat false with _ | f
    · exact hrow'.trans (add_zero (_ : ℝ)).symm
    rcases hb : p.useOf i.mat true with _ | b
    · exact hrow'.trans (add_zero (_ : ℝ)).symm
    obtain ⟨kf, hkf⟩ := Prog.useOf_mem hf
    obtain ⟨kb, hkb⟩ := Prog.useOf_mem hb
    obtain ⟨hkfl, hbf, -, -⟩ := p.input_below hg hkf
    obtain ⟨hkbl, hbb, -, -⟩ := p.input_below hg hkb
    simp only [Tape.ev, eval_addAll_ofFn]
    rw [Finset.sum_range (fun s => -(μ.η f.scale * μ.κ f.scale) * μ.κ i.scale *
        ((∑ b', p.net noZero μ (p.sgd noZero μ W s) i.input b' * p.net noZero μ (p.sgd noZero μ W t) i.input b') / n) *
        p.net noZero μ (p.sgd noZero μ W s) (if i.tr then f.input else b.input) j)]
    congr 1
    refine Finset.sum_congr rfl fun s _ => ?_
    have hmom := (p.train noZero μ.dOut T).mom_at μ W (p.train_mom μ hg htT s.2 hk)
      ⟨(p.input_exprAt_below hg (s.2.trans htT) hk ((p.bnd_le_off s.2 hkl (fun h => by simpa using h)).trans
        (Nat.le_add_right _ _)) 1), p.input_exprAt_below hg htT hk (p.bnd_le_islot ht) 1⟩
    have hs := (hP.2 s s.2).2 _ (hbe.mono hkl le_rfl (fun _ => rfl)) (Prog.plain_instr hP.1 hk).2
    have ho' := (hP.2 s s.2).2 (if i.tr then f.input else b.input) (by
      split_ifs
      · exact hbf.mono hkfl le_rfl (fun _ => rfl)
      · exact hbb.mono hkbl le_rfl (fun _ => rfl)) (by
      split_ifs
      · exact (Prog.plain_instr hP.1 hkf).2
      · exact (Prog.plain_instr hP.1 hkb).2) j r
    simp only [Tape.ev] at ho'
    simp only [Term.eval, rate3, rate2, ho']
    have hsum : ∑ b', (p.train noZero μ.dOut T).ev μ W ((p.exprAt μ.dOut T s i.input).mul (p.exprAt μ.dOut T t i.input)) b' =
        ∑ b', p.net noZero μ (p.sgd noZero μ W s) i.input b' * p.net noZero μ (p.sgd noZero μ W t) i.input b' :=
      Finset.sum_congr rfl fun b' _ => congrArg₂ (· * ·) (hs b' 0) (hin b' 0)
    rw [hmom, hsum]
    ring

theorem Prog.readRows_model (θ : Idx (p.matrices μ) n → ℝ) (r : Fin μ.dOut) (i : Fin n) :
    p.readRows noZero (p.model μ θ) θ r i = p.readRows noZero μ θ r i := by
  exact p.exec_model_vec μ θ (show p.vecs.length + r.val < p.vecs.length + μ.dOut by omega) rfl i

/-- The network's readout coordinate `r` at θ. -/
theorem Prog.out_model (θ : Idx (p.matrices μ) n → ℝ) (r : Fin μ.dOut) :
    p.out noZero (p.model μ θ) θ r = (∑ j, p.readRows noZero μ θ r j * p.net noZero μ θ p.readout j) / n := by
  unfold Prog.out Prog.net
  simp only [p.readRows_model]

/-- A readout row at the t-th iterate: its init row plus each step's -η κ ℓ'_r(κ y + b) x̃. -/
theorem Prog.readRows_sgd (t : ℕ) (r : Fin μ.dOut) (j : Fin n) :
    p.readRows noZero μ (p.sgd noZero μ W t) r j = p.readRows noZero μ W r j + ∑ s ∈ Finset.range t,
      -(μ.η p.scale * μ.κ p.scale) * μ.loss (p.logitAt noZero μ (p.sgd noZero μ W s)) r *
        p.net noZero μ (p.sgd noZero μ W s) p.readout j := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) j.2
  have hrd : p.vecs.length + r.val < p.vecs.length + μ.dOut := by omega
  show coord (p.exec noZero μ (p.sgd noZero μ W t) j) (p.vecs.length + r) = _
  rw [p.exec_sgd_vec μ W t hrd (rfl) j]
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [p.delta_vec μ _ hrd, dite_eq_right_of_eq_false (eq_false (by omega)), ← mul_assoc, ← mul_assoc,
    μ.sqrt_stepAt hn]
  congr 3
  exact Fin.ext (by simp)

theorem Prog.out_sgd (t : ℕ) (r : Fin μ.dOut) :
    p.out noZero (p.model μ (p.sgd noZero μ W t)) (p.sgd noZero μ W t) r =
      (∑ j, p.readRows noZero μ W r j * p.net noZero μ (p.sgd noZero μ W t) p.readout j) / n +
      ∑ s ∈ Finset.range t, -(μ.η p.scale * μ.κ p.scale) * μ.loss (p.logitAt noZero μ (p.sgd noZero μ W s)) r *
        ((∑ j, p.net noZero μ (p.sgd noZero μ W s) p.readout j * p.net noZero μ (p.sgd noZero μ W t) p.readout j) /
          n) := by
  rw [p.out_model]
  simp only [p.readRows_sgd, add_mul, Finset.sum_add_distrib, add_div, Finset.sum_mul, Finset.sum_div,
    Finset.mul_sum]
  congr 1
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j _ => ?_
  ring

/-- The seed at θ: Σ_r ℓ'_r(κ y) u_r. -/
theorem Prog.ev_seed (hg : p.Good) (θ : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.ev z μ θ .seed i = ∑ r, μ.loss (fun r' => μ.κ p.scale * p.out z μ θ r') r * p.readRows z μ θ r i := by
  show p.rowMap μ .seed _ _ = _
  rw [Prog.rowMap_seed]
  unfold Prog.seedAt
  refine Finset.sum_congr rfl fun r _ => ?_
  congr 2
  funext r'
  exact congrArg (μ.κ p.scale * ·) (p.moment_y μ θ hg.wf r'.2)

/-- The network's seed at θ: Σ_r ℓ'_r(κ y + b) u_r. -/
theorem Prog.net_seed (hg : p.Good) (θ : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.net noZero μ θ .seed i = ∑ r, μ.loss (p.logitAt noZero μ θ) r * p.readRows noZero μ θ r i := by
  rw [Prog.net, p.ev_seed (μ := p.model μ θ) hg θ i]
  exact Finset.sum_congr rfl fun r _ => congrArg₂ (· * ·) rfl (p.readRows_model θ r i)

/-! ### The readout bias at its iterates -/

theorem Prog.biasAt_none (h : p.rbias = none) (θ : Idx (p.matrices μ) n → ℝ) (r : Fin μ.dOut) :
    p.biasAt μ θ r = 0 := by
  simp [Prog.biasAt, h]

theorem Prog.biasBlk_lt {q : String} (h : p.rbias = some q) (r : Fin μ.dOut) : p.biasBlk μ r < p.matrices μ := by
  have := r.2
  simp only [Prog.biasBlk, Prog.matrices, Prog.biasRows, h, Option.isSome_some, ite_true]
  omega

/-- The readout bias's step: every entry of block `r` moves by -η_b κ_b ℓ'_r(κ y + b). -/
theorem Prog.delta_bias {q : String} (hq : p.rbias = some q) (θ : Idx (p.matrices μ) n → ℝ) (r : Fin μ.dOut)
    (h : p.biasBlk μ r < p.matrices μ) (i j : Fin n) :
    p.delta z μ θ (⟨_, h⟩, i, j) =
      -(μ.η (p.params.idxOf q) * μ.κ (p.params.idxOf q)) * μ.loss (p.logitAt z μ θ) r := by
  have hb : p.mats.length + p.vecs.length + μ.dOut < p.biasBlk μ r := by
    unfold Prog.biasBlk
    omega
  have h1 : ¬p.biasBlk μ r < p.mats.length := by omega
  have h2 : ¬p.biasBlk μ r < p.mats.length + p.vecs.length := by omega
  have h3 : ¬p.biasBlk μ r < p.mats.length + p.vecs.length + μ.dOut := by omega
  unfold Prog.delta
  simp only [h1, h2, h3, hb, ↓reduceDIte, hq]
  congr 2
  apply Fin.ext
  simp only [Prog.biasBlk]
  omega

/-- The readout bias at the t-th iterate: its start plus each step's -η_b κ_b² ℓ'(κ y + b). -/
theorem Prog.biasAt_sgd {q : String} (h : p.rbias = some q) (hn : 0 < n) (W : Idx (p.matrices μ) n → ℝ) (t : ℕ)
    (r : Fin μ.dOut) : p.biasAt μ (p.sgd z μ W t) r = p.biasAt μ W r + ∑ s ∈ Finset.range t,
      μ.κ (p.params.idxOf q) * (-(μ.η (p.params.idxOf q) * μ.κ (p.params.idxOf q)) *
        μ.loss (p.logitAt z μ (p.sgd z μ W s)) r) := by
  have hb := p.biasBlk_lt h r
  have hn0 : (n : ℝ) * n ≠ 0 := by positivity
  simp only [Prog.biasAt, h]
  rw [dif_pos hb, dif_pos hb]
  simp only [p.sgd_eq, p.delta_bias h _ r hb, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  rw [mul_add, add_div]
  congr 1
  simp only [Finset.mul_sum, Finset.sum_div]
  refine Finset.sum_congr rfl fun s _ => ?_
  field_simp

theorem Prog.bnd_ro (t : ℕ) : p.bnd μ.dOut T t p.forward false = p.yS μ.dOut T t := by
  simp only [Prog.bnd, Prog.yS, Prog.yStage, Bool.false_eq_true, ite_false, Nat.add_zero]

theorem Prog.ro_below (hg : p.Good) {t a : ℕ} (htT : t < T) (ha : p.yS μ.dOut T t ≤ a) (R : ℕ) :
    (p.exprAt μ.dOut T t p.readout).Below μ.dOut R a := by
  refine (p.exprAt_below μ hg t _ htT hg.fwd (fun h => by cases h) (fun _ => le_rfl) hg.readout R).mono ?_
  rw [p.bnd_ro]
  exact ha

theorem Prog.yS_ge (hg : p.Good) (t : ℕ) : p.vecs.length + μ.dOut + p.forward ≤ p.yS μ.dOut T t := by
  have := p.off_le (d := μ.dOut) (T := T) t
  have := hg.fwd
  unfold Prog.yS Prog.yStage
  split_ifs <;> omega

/-- The readout moment (1/n) Σ u₀ x̃_t on the trained tape. -/
theorem Prog.train_ymom (hg : p.Good) {t : ℕ} (htT : t < T) (hro : p.Agrees T W t p.readout) (r : Fin μ.dOut) :
    p.trainMom noZero T W (p.yS μ.dOut T t + r) =
      (∑ j, p.readRows noZero μ W r j * p.net noZero μ (p.sgd noZero μ W t) p.readout j) / n := by
  obtain ⟨M, hy⟩ := p.train_y μ hg htT r.2
  have := p.yS_ge (μ := μ) hg (T := T) t
  rw [Prog.trainMom, (p.train noZero μ.dOut T).mom_at μ W hy
    ⟨show p.vecs.length + r.val < p.yS μ.dOut T t + r by omega, p.ro_below hg htT (by omega) 1⟩]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  exact congrArg₂ (· * ·) (p.train_vec μ hg.fwd W (by omega) (rfl) j) (hro j 0)

/-- The readout inputs' moment ⟨x̃_s, x̃_t⟩/n on the trained tape. -/
theorem Prog.train_xmom (hg : p.Good) {t s : ℕ} (htT : t < T) (hst : s < t) (hP : p.Past T W t)
    (hro : p.Agrees T W t p.readout) :
    p.trainMom noZero T W (p.xS μ.dOut T t s) =
      (∑ j, p.net noZero μ (p.sgd noZero μ W s) p.readout j * p.net noZero μ (p.sgd noZero μ W t) p.readout j) / n := by
  obtain ⟨M, hx⟩ := p.train_x μ hg htT hst
  have hF := hg.fwd
  have h1 := p.bnd_le_off (d := μ.dOut) (T := T) (k := p.forward) (sd := false) hst hF (fun h => by cases h)
  have h2 : p.yS μ.dOut T t ≤ p.xS μ.dOut T t s := by
    unfold Prog.yS Prog.xS
    rw [ite_eq_right (by omega)]
    omega
  rw [Prog.trainMom, (p.train noZero μ.dOut T).mom_at μ W hx ⟨p.ro_below hg (hst.trans htT) ?_ 1,
    p.ro_below hg htT h2 1⟩]
  · congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    exact congrArg₂ (· * ·) ((hP.2 s hst).2 _ (hg.readout.mono hF le_rfl (fun h => by cases h)) (Prog.plain_readout hP.1) j 0) (hro j 0)
  · rw [← p.bnd_ro]
    unfold Prog.xS
    omega

/-- The loss's input at step `s` on the trained tape, as `.loss` reads it. -/
theorem Prog.loss_agrees {s : ℕ} (hn : 0 < n) (h : p.OutAgrees T W s) :
    (fun r' : Fin μ.dOut => (p.logit μ.dOut T s).eval μ (fun _ => 0) (p.trainMom noZero T W) r') =
      p.logitAt noZero μ (p.sgd noZero μ W s) :=
  funext fun r' => (h _ r').2 hn

theorem Prog.out_agrees (hg : p.Good) {t : ℕ} (htT : t < T) (hb : ∀ r, p.biasAt μ W r = 0)
    (hP : p.Past T W t) (hro : p.Agrees T W t p.readout) : p.OutAgrees T W t := by
  have hy : ∀ u (r : Fin μ.dOut), (p.yv μ.dOut T t).eval μ u (p.trainMom noZero T W) r =
      p.out noZero (p.model μ (p.sgd noZero μ W t)) (p.sgd noZero μ W t) r := by
    intro u r
    rw [Prog.yv, Prog.yAt, eval_addAll_ofFn, p.out_sgd, Finset.sum_range]
    simp only [Term.eval]
    rw [p.train_ymom hg htT hro r]
    congr 1
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [dite_eq_left_of_eq_true (eq_true r.2), p.train_xmom hg htT s.2 hP hro]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp
    simp only [Fin.eta, p.loss_agrees hn (hP.2 s s.2).1, rate2, Term.eval]
    ring
  intro u r
  refine ⟨hy u r, fun hn => ?_⟩
  rw [Prog.logit_eq, Prog.logitAt]
  rcases hq : p.rbias with _ | q
  · simp [Prog.biasSteps, hq, addAll, Term.eval, hy u r, p.biasAt_none hq]
  · simp only [Prog.biasSteps, hq, eval_addAll_ofFn, Term.eval, hy u r]
    rw [p.biasAt_sgd hq hn, hb r, zero_add, Finset.sum_range]
    congr 1
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [dite_eq_left_of_eq_true (eq_true r.2)]
    simp only [Fin.eta, p.loss_agrees hn (hP.2 s s.2).1, rate2, Term.eval]

theorem Prog.agrees_seed (hg : p.Good) {t : ℕ} (htT : t < T) (hb : ∀ r, p.biasAt μ W r = 0)
    (hP : p.Past T W t) (hro : p.Agrees T W t p.readout) (hout : p.OutAgrees T W t) :
    p.Agrees T W t .seed := by
  intro i r
  have hF := hg.fwd
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) i.2
  rw [p.net_seed hg]
  by_cases ht : t = 0
  · subst ht
    have hy : ∀ r' : Fin μ.dOut, p.trainMom noZero T W (p.yStage μ.dOut 0 + r') =
        p.out noZero (p.model μ (p.sgd noZero μ W 0)) (p.sgd noZero μ W 0) r' := fun r' => by
      have h := (hout (fun _ => 0) r').1
      rw [Prog.yv, Prog.yAt, eval_addAll_ofFn] at h
      simpa [Term.eval, Prog.yS] using h
    have hl : p.logitAt noZero μ (p.sgd noZero μ W 0) =
        fun r' => μ.κ p.scale * p.out noZero (p.model μ (p.sgd noZero μ W 0)) (p.sgd noZero μ W 0) r' :=
      funext fun r' => by simp [Prog.logitAt, Prog.sgd, hb]
    rw [p.exprAt_zero, hl]
    simp only [Tape.ev, Prog.lower, Term.eval, Prog.trainMom_def]
    refine Finset.sum_congr rfl fun r' _ => ?_
    have := r'.2
    rw [dite_eq_left_of_eq_true (eq_true r'.2)]
    simp only [Fin.eta, hy]
    congr 1
    exact p.train_vec μ hF W (show p.vecs.length + r'.val < p.vecs.length + μ.dOut by omega) (rfl) i
  · rw [Prog.exprAt, ite_eq_right ht]
    simp only [Tape.ev, Term.eval, eval_addAll_ofFn, Prog.trainMom_def]
    refine Finset.sum_congr rfl fun r' _ => ?_
    have := r'.2
    rw [dite_eq_left_of_eq_true (eq_true r'.2), Fin.eta, p.loss_agrees hn hout, p.readRows_sgd, Finset.sum_range]
    congr 2
    · exact p.train_vec μ hF W (show p.vecs.length + r'.val < p.vecs.length + μ.dOut by omega) (rfl) i
    · refine Finset.sum_congr rfl fun s _ => ?_
      have hs := (hP.2 s s.2).2 _ (hg.readout.mono hF le_rfl (fun h => by cases h)) (Prog.plain_readout hP.1) i r'
      simp only [Tape.ev, Prog.trainMom_def] at hs
      rw [dite_eq_left_of_eq_true (eq_true r'.2), Fin.eta, p.loss_agrees hn (hP.2 s s.2).1, hs]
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
theorem Prog.agrees_expr (hg : p.Good) {t : ℕ} (hP : p.Past T W t)
    {k : ℕ} {sd : Bool} (hG : ∀ k' < k, p.Agrees T W t (.g k')) (hS : sd = true → p.Agrees T W t .seed) :
    ∀ e : Expr, e.Below k p.vecs.length sd → e.plain = true → p.Agrees T W t e
  | .g _, h, _ => hG _ h
  | .v _, h, _ => p.agrees_v hg hP h
  | .c q, _, _ => fun i r => by
    rw [p.exprAt_c]
    rfl
  | .act f x, h, hp => fun i r => by
    rw [p.exprAt_act]
    exact congrArg f.fn (Prog.agrees_expr hg hP hG hS x h hp i r)
  | .vjp f dy x, h, hp => fun i r => by
    simp only [Expr.plain, Expr.plainStep, Expr.fold, Bool.and_eq_true] at hp
    rw [p.exprAt_vjp]
    exact congrArg₂ f.vjp (Prog.agrees_expr hg hP hG hS dy h.1 hp.1 i r) (Prog.agrees_expr hg hP hG hS x h.2 hp.2 i r)
  | .add a b, h, hp => fun i r => by
    simp only [Expr.plain, Expr.plainStep, Expr.fold, Bool.and_eq_true] at hp
    rw [p.exprAt_add]
    exact congrArg₂ (· + ·) (Prog.agrees_expr hg hP hG hS a h.1 hp.1 i r) (Prog.agrees_expr hg hP hG hS b h.2 hp.2 i r)
  | .mul a b, h, hp => fun i r => by
    simp only [Expr.plain, Expr.plainStep, Expr.fold, Bool.and_eq_true] at hp
    rw [p.exprAt_mul]
    exact congrArg₂ (· * ·) (Prog.agrees_expr hg hP hG hS a h.1 hp.1 i r) (Prog.agrees_expr hg hP hG hS b h.2 hp.2 i r)
  | .seed, h, _ => hS h

/-- Every step before `T` agrees: the induction over steps, and within a step over instructions. -/
theorem Prog.train_agrees (hg : p.Good) (hfu : ∀ k < p.instrs.length, p.firstUse k = true)
    (hb : ∀ r, p.biasAt μ W r = 0) :
    ∀ t < T, p.OutAgrees T W t ∧
      ∀ e, e.Below p.instrs.length p.vecs.length true → e.plain = true → p.Agrees T W t e := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro htT
    have hP : p.Past T W t := ⟨hg.plain, fun s hs => ih s hs (by omega)⟩
    have hupto : ∀ K ≤ p.instrs.length, (∀ k < K, p.forward ≤ k → p.Agrees T W t .seed) →
        ∀ k < K, p.Agrees T W t (.g k) := by
      intro K
      induction K with
      | zero => exact fun _ _ k hk => absurd hk (Nat.not_lt_zero k)
      | succ K ihK =>
        intro hK hS k hk
        rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
        · exact ihK (by omega) (fun k hk => hS k (by omega)) k hk
        · obtain ⟨i, hi⟩ : ∃ i, p.instrs[k]? = some i := ⟨_, List.getElem?_eq_getElem (by omega)⟩
          obtain ⟨-, hbe, -, -⟩ := p.input_below hg hi
          exact p.agrees_g hg hfu htT hP hi (p.agrees_expr hg hP (ihK (by omega) fun k hk => hS k (by omega))
            (fun h => hS k (by omega) (by simpa using h)) _ hbe (Prog.plain_instr hg.plain hi).2)
    have hro := p.agrees_expr hg hP (hupto _ hg.fwd fun k hk h => absurd h (by omega)) (fun h => by cases h) _
      hg.readout (Prog.plain_readout hg.plain)
    have hout := p.out_agrees hg htT hb hP hro
    have hseed := p.agrees_seed hg htT hb hP hro hout
    exact ⟨hout, p.agrees_expr hg hP (hupto _ le_rfl fun _ _ _ => hseed) fun _ => hseed⟩

/-! ### The network from its start -/

/-- Draw block `m` is a zero vector's. -/
def Prog.zblk (p : Prog) (m : ℕ) : Bool := decide (p.mats.length ≤ m) && p.zeroVec (m - p.mats.length)

/-- Draw block `m` is set to 0 at the start: a zero vector's or the readout bias's (past the moment block). -/
def Prog.zeroBlk (p : Prog) (d m : ℕ) : Bool := p.zblk m || decide (p.mats.length + (p.vecs.length + d) < m)

/-- Draw `W` with each zero vector's and the readout bias's blocks set to 0: where the network SGD trains starts. -/
def Prog.start (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) : Idx (p.matrices μ) n → ℝ :=
  fun x => if p.zeroBlk μ.dOut x.1 then 0 else W x

theorem Spec.rows_zeroed {M : ℕ} {S S' : Spec M} {W W' : Idx M n → ℝ} (hm : S.mat = S'.mat) (htr : S.tr = S'.tr)
    (hψ : S.ψ = S'.ψ)
    (h : ∀ a, (S.σ a = S'.σ a ∧ S.φ a = S'.φ a ∧ blk W (S.mat a) = blk W' (S.mat a)) ∨
      (blk W (S.mat a) = 0 ∧ ∀ m u, S'.φ a m u = 0)) :
    ∀ k, S.rows k n W = S'.rows k n W' := by
  intro k
  induction k with
  | zero => exact funext fun i => funext fun a => a.elim0
  | succ k ih =>
    funext i
    simp only [Spec.rows, GenX.gvarsT] at ih ⊢
    rw [ih, ← hm, ← htr, ← hψ]
    congr 1
    rcases h k with ⟨h1, h2, h3⟩ | ⟨h1, h2⟩
    · rw [h3]
      have hX : ∀ G : Fin n → Fin k → ℝ,
          GenX.xin (GenX.xM S.σ S.φ S.ψ) G k = GenX.xin (GenX.xM S'.σ S'.φ S.ψ) G k := fun G => by
        funext j
        unfold GenX.xin GenX.xM
        simp only [h1, h2]
      rw [hX]
    · have hx :
          GenX.xin (GenX.xM S'.σ S'.φ S.ψ) (GenX.gvarsT S.mat S.tr (GenX.xM S'.σ S'.φ S.ψ) n k W') k = 0 := by
        funext j
        simp [GenX.xin, GenX.xM, h2]
      rw [h1, hx]
      split_ifs <;> simp [Ops.linear_apply, Ops.linearT_apply]

theorem Prog.Good.mat_lt (hg : p.Good) {i : Instr} (hi : i ∈ p.instrs) : i.mat < p.mats.length := by
  obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hi
  obtain ⟨m, sc, e, h, hm, -⟩ := hg.instr k hk
  rw [List.getElem?_eq_getElem hk, Option.some.injEq] at h
  rwa [h]

/-- A stage reads a zero block (`Prog.zblk`) only with input 0. -/
def Prog.LiveStage (p : Prog) (d : ℕ) : Stage → Prop
  | .gvar m _ _ e => m < p.mats.length ∨ e = .lit 0
  | .vec m => m < p.mats.length + (p.vecs.length + d) ∧ p.zblk m = false
  | .mom _ _ => True

theorem Prog.train_live (hg : p.Good) {d T : ℕ} {s : Stage} (h : s ∈ (p.train p.zeroVec d T).stages) :
    p.LiveStage d s := by
  have hI : ∀ i ∈ p.instrs, p.LiveStage d (if i.mom then Stage.mom (p.mats.length + (p.vecs.length + d))
      (p.lower d i.input) else Stage.gvar i.mat i.tr i.scale (p.lower d i.input)) := fun i hi => by
    cases i.mom
    · exact Or.inl (hg.mat_lt hi)
    · trivial
  simp only [Prog.train, Prog.tape, List.mem_append, List.mem_map, List.mem_range] at h
  rcases h with (((⟨b, hb, rfl⟩ | ⟨i, hi, rfl⟩) | ⟨r, -, rfl⟩) | ⟨i, hi, rfl⟩) | ⟨a, -, rfl⟩
  · unfold Prog.vecStage
    cases hz : p.zeroVec b
    · exact ⟨by omega, by simp [Prog.zblk, hz]⟩
    · exact Or.inr rfl
  · exact hI i (List.mem_of_mem_take hi)
  · trivial
  · exact hI i (List.mem_of_mem_drop hi)
  · have hS : ∀ t k j, p.LiveStage d (p.instrStage d T t k j) := fun t k j => by
      unfold Prog.instrStage
      rcases hk : p.instrs[k]? with _ | i
      · trivial
      · simp only
        split_ifs
        · exact Or.inl (hg.mat_lt (List.mem_of_getElem? hk))
        all_goals trivial
    unfold Prog.slot
    simp only
    split_ifs
    all_goals first | exact hS _ _ _ | trivial

theorem Prog.train_zero {d T a : ℕ} (hz : p.zeroVec a = true) :
    (p.train p.zeroVec d T).stages[a]? = some (.gvar (p.mats.length + a) false 0 (.lit 0)) := by
  have ha := p.zeroVec_lt hz
  have hl : a < (p.tape p.zeroVec d).stages.length := by
    simp only [Prog.tape, List.length_append, List.length_map, List.length_range]
    omega
  rw [p.train_pre d T hl, p.stage_zero d (by omega) hz]

theorem Prog.biasAt_start (μ : Model) (W : Idx (p.matrices μ) n → ℝ) (r : Fin μ.dOut) :
    p.biasAt μ (p.start μ W) r = 0 := by
  have hlt : p.mats.length + (p.vecs.length + μ.dOut) < p.biasBlk μ r := by
    unfold Prog.biasBlk
    omega
  have hz : p.zeroBlk μ.dOut (p.biasBlk μ r) = true := by
    simp only [Prog.zeroBlk, Bool.or_eq_true]
    exact Or.inr (decide_eq_true hlt)
  unfold Prog.biasAt Prog.start
  split
  · split_ifs
    · simp
    · rfl
  · rfl

/-- **The network from its start is the trained tape.** The trained tape with no vector at zero (`noZero`) at the draw
    with zero blocks set to 0 (`Prog.start`) has the init-masked trained tape's horizon rows and moments at the draw. -/
theorem Prog.train_start (hg : p.Good) (μ : Model) (T : ℕ) (W : Idx (p.matrices μ) n → ℝ) :
    (∀ i, coord (((p.train noZero μ.dOut T).denote μ).rows ((p.train noZero μ.dOut T).denote μ).K n
        (p.start μ W) i) =
      coord (((p.train p.zeroVec μ.dOut T).denote μ).rows ((p.train p.zeroVec μ.dOut T).denote μ).K n W i)) ∧
    p.trainMom noZero T (p.start μ W) = p.trainMom p.zeroVec T W := by
  set S := (p.train noZero μ.dOut T).denote μ
  set S' := (p.train p.zeroVec μ.dOut T).denote μ
  have hst : ∀ a, (p.train noZero μ.dOut T).stages[a]? =
      if p.zeroVec a then some (.vec (p.mats.length + a)) else (p.train p.zeroVec μ.dOut T).stages[a]? := fun a => by
    simp only [Prog.train, Prog.tape, List.append_assoc]
    by_cases ha : a < p.vecs.length + μ.dOut
    · rw [List.getElem?_append_left (by simpa using ha), List.getElem?_append_left (by simpa using ha)]
      cases hz : p.zeroVec a <;> simp [List.getElem?_range ha, Prog.vecStage, noZero, hz]
    · have hV : ∀ z, (List.map (p.vecStage z) (List.range (p.vecs.length + μ.dOut))).length ≤ a := fun z => by
        simp only [List.length_map, List.length_range]
        omega
      rw [p.zeroVec_ge (by omega), List.getElem?_append_right (hV _), List.getElem?_append_right (hV _)]
      simp
  have hS : ∀ a, (S.mat a).1 = (S'.mat a).1 ∧ S.tr a = S'.tr a ∧ S.ψ a = S'.ψ a := fun a => by
    simp only [S, S', Tape.denote, hst]
    cases hz : p.zeroVec a
    · exact ⟨rfl, rfl, rfl⟩
    · simp [p.train_zero hz, Stage.mat]
      rfl
  have hm : S.mat = S'.mat := funext fun a => Fin.ext (hS a).1
  have htr : S.tr = S'.tr := funext fun a => (hS a).2.1
  have hψ : S.ψ = S'.ψ := funext fun a => (hS a).2.2
  have hN : (p.train p.zeroVec μ.dOut T).mats = p.mats.length + (p.vecs.length + μ.dOut) + p.biasRows μ.dOut := rfl
  have hrows := Spec.rows_zeroed (W := p.start μ W) (W' := W) hm htr hψ fun a => by
    have hb : ∀ m : Fin ((p.train noZero μ.dOut T).mats + 1),
        blk (p.start μ W) m = if p.zeroBlk μ.dOut m.1 then 0 else blk W m := fun m => by
      funext i j
      simp only [blk, Prog.start]
      split_ifs <;> rfl
    cases hz : p.zeroVec a
    · have hsa : (p.train noZero μ.dOut T).stages[a]? = (p.train p.zeroVec μ.dOut T).stages[a]? := by
        rw [hst, hz]
        rfl
      cases hzb : p.zeroBlk μ.dOut (S.mat a).1
      · refine Or.inl ⟨by simp only [S, S', Tape.denote, hsa], by simp only [S, S', Tape.denote, hsa], ?_⟩
        rw [hb, hzb]
        rfl
      · have h0 : blk (p.start μ W) (S.mat a) = 0 := by
          rw [hb, hzb]
          rfl
        refine Or.inr ⟨h0, fun m u => ?_⟩
        have hmat : (S.mat a).1 = ((p.train p.zeroVec μ.dOut T).stages[a]?.map Stage.mat).getD 0 %
            ((p.train p.zeroVec μ.dOut T).mats + 1) :=
          congrArg Fin.val (congrFun hm a)
        simp only [S', Tape.denote]
        rcases hs : (p.train p.zeroVec μ.dOut T).stages[a]? with _ | s
        · rfl
        have hL := p.train_live hg (List.mem_of_getElem? hs)
        rw [hs] at hmat
        cases s with
        | gvar m' _ _ e' =>
          rcases hL with hL | rfl
          · simp only [Option.map_some, Option.getD_some, Stage.mat, hN] at hmat
            rw [Nat.mod_eq_of_lt (by omega)] at hmat
            simp only [Prog.zeroBlk, Prog.zblk, hmat, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hzb
            rcases hzb with ⟨h1, -⟩ | h1 <;> omega
          · simp [Term.eval]
        | vec m' =>
          simp only [Option.map_some, Option.getD_some, Stage.mat, hN] at hmat
          have := hL.1
          rw [Nat.mod_eq_of_lt (by omega)] at hmat
          rw [hmat, Prog.zeroBlk, hL.2, Bool.false_or, decide_eq_true_eq] at hzb
          omega
        | mom => rfl
    · refine Or.inr ⟨?_, fun m u => ?_⟩
      · have hmat : (S.mat a).1 = p.mats.length + a := by
          have ha := p.zeroVec_lt hz
          simp only [S, Tape.denote, hst, hz, ite_true, Option.map_some, Option.getD_some, Stage.mat]
          have hlt : p.mats.length + a < p.mats.length + (p.vecs.length + μ.dOut) + p.biasRows μ.dOut + 1 := by omega
          exact Nat.mod_eq_of_lt hlt
        rw [hb, hmat]
        simp [Prog.zeroBlk, Prog.zblk, hz]
      · simp [S', Tape.denote, p.train_zero hz, Term.eval]
  have hK : S.K = S'.K := by
    simp only [S, S', Tape.denote, Prog.train, Prog.tape, List.length_append, List.length_map, List.length_range]
  have hR : ∀ k k' i, k = k' → coord (S.rows k n (p.start μ W) i) = coord (S'.rows k' n W i) := by
    rintro k _ i rfl
    exact congrArg coord (congrFun (hrows k) i)
  have hM : ∀ k k', k = k' → coord (fun b : Fin (k + 1) => S.moment k b n (p.start μ W)) =
      coord (fun b : Fin (k' + 1) => S'.moment k' b n W) := by
    rintro k _ rfl
    simp only [Spec.moment, hψ]
    exact congrArg (fun R => coord fun b : Fin (k + 1) => GenX.momF S'.ψ R b) (hrows k)
  exact ⟨fun i => hR _ _ i hK, hM _ _ hK⟩

/-! ### Soundness and convergence of the trained tape -/

variable {c}

/-- **`Prog.train` is T steps of single-example full-batch gradient descent with output cotangent ℓ′(κy)** on the
    network the program computes (`noZero`), its zero-start vectors trained from 0 (`Prog.start`). For a compiled
    program whose certificate passes `trainCheck` (every parameter has the maximal-update plain step; that `plain` is
    momentum- and decay-free SGD is a trusted premise), at every width `n` and draw `W`, each compiled row read at step
    `t < T` of the trained tape is that row of the network at the t-th iterate (`Prog.sgd`), at every coordinate. -/
theorem train_sound (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) (W : Idx (p.matrices μ) n → ℝ)
    {t : ℕ} (htT : t < T) {row : Row} (hrow : row ∈ p.rows) (i : Fin n) :
    (p.train p.zeroVec μ.dOut T).ev μ W (p.exprAt μ.dOut T t row.expr) i =
      p.net noZero μ (p.sgd noZero μ (p.start μ W) t) row.expr i := by
  have hg := compile_good hc (trainCheck_plain hk)
  obtain ⟨hR, hM⟩ := p.train_start hg μ T W
  rw [← (p.train_agrees (W := p.start μ W) hg (fun k hk' => trainCheck_first hk hk') (p.biasAt_start μ W) t
    htT).2 _ (hg.rows row hrow) (Prog.plain_row hg.plain hrow) i 0]
  simp only [Tape.ev]
  rw [hR i]
  exact congrArg (fun m => (p.exprAt μ.dOut T t row.expr).eval μ _ m 0) hM.symm

/-- The trained tape's readout moments at step `t < T` are the network's outputs at the t-th SGD iterate. -/
theorem train_out_sound (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) (W : Idx (p.matrices μ) n → ℝ)
    {t : ℕ} (htT : t < T) (u : ℕ → ℝ) (r : Fin μ.dOut) :
    (p.yv μ.dOut T t).eval μ u (p.trainMom p.zeroVec T W) r =
      p.out noZero (p.model μ (p.sgd noZero μ (p.start μ W) t)) (p.sgd noZero μ (p.start μ W) t) r := by
  have hg := compile_good hc (trainCheck_plain hk)
  have h := ((p.train_agrees (W := p.start μ W) hg (fun k hk' => trainCheck_first hk hk') (p.biasAt_start μ W) t
    htT).1 u r).1
  rwa [(p.train_start hg μ T W).2] at h

/-- No map the trained tape reads hits a relu VJP's kink under the limit law: its terms and each row at each step. -/
def Prog.TrainNoKink (p : Prog) (μ : Model) (T : ℕ) : Prop :=
  (p.train p.zeroVec μ.dOut T).NoKink μ ∧ ∀ t < T, ∀ r ∈ p.rows,
    ∀ᵐ ξ ∂(stdPi ((p.train p.zeroVec μ.dOut T).denote μ).K), ¬ (p.exprAt μ.dOut T t r.expr).Kinked μ
      (coord (((p.train p.zeroVec μ.dOut T).denote μ).row ((p.train p.zeroVec μ.dOut T).denote μ).K ξ))
      (coord fun b : Fin (((p.train p.zeroVec μ.dOut T).denote μ).K + 1) => ((p.train p.zeroVec μ.dOut T).denote μ).mstar b) 0

/-- **The master theorem for T SGD steps**: under the pivot premise of the trained tape (a degenerate limit Gram can
    fail it; at T = 2 `Prog.train_pivots` discharges it under `Prog.RateNondeg`) and `Prog.TrainNoKink`, continuity of
    ℓ′, the cross-moment of any two compiled rows at any two steps before `T` at the SGD iterates converges, at rate
    ideal `I`, to its limit's. -/
theorem train_converge (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ}
    (hI : RateIdeal I s) (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hnk : p.TrainNoKink μ T)
    (hP : ((p.train p.zeroVec μ.dOut T).denote μ).pivots I ((p.train p.zeroVec μ.dOut T).denote μ).K) {t₁ t₂ : ℕ} (h₁ : t₁ < T)
    (h₂ : t₂ < T) {r₁ r₂ : Row} (hr₁ : r₁ ∈ p.rows) (hr₂ : r₂ ∈ p.rows) :
    CvI I (matsLaw (p.matrices μ))
      (fun n W => (∑ i, p.net noZero μ (p.sgd noZero μ (p.start μ W) t₁) r₁.expr i *
        p.net noZero μ (p.sgd noZero μ (p.start μ W) t₂) r₂.expr i) / n)
      (∫ ξ, (p.exprAt μ.dOut T t₁ r₁.expr).eval μ
          (coord (((p.train p.zeroVec μ.dOut T).denote μ).row ((p.train p.zeroVec μ.dOut T).denote μ).K ξ))
          (coord fun b : Fin (((p.train p.zeroVec μ.dOut T).denote μ).K + 1) => ((p.train p.zeroVec μ.dOut T).denote μ).mstar b) 0 *
        (p.exprAt μ.dOut T t₂ r₂.expr).eval μ
          (coord (((p.train p.zeroVec μ.dOut T).denote μ).row ((p.train p.zeroVec μ.dOut T).denote μ).K ξ))
          (coord fun b : Fin (((p.train p.zeroVec μ.dOut T).denote μ).K + 1) => ((p.train p.zeroVec μ.dOut T).denote μ).mstar b) 0
        ∂(stdPi ((p.train p.zeroVec μ.dOut T).denote μ).K)) := by
  have h := Tape.converge hI hℓ hnk.1 hP _ _ (hnk.2 t₁ h₁ r₁ hr₁) (hnk.2 t₂ h₂ r₂ hr₂)
  have hf : (fun (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) =>
      (∑ i, p.net noZero μ (p.sgd noZero μ (p.start μ W) t₁) r₁.expr i *
        p.net noZero μ (p.sgd noZero μ (p.start μ W) t₂) r₂.expr i) / (n : ℝ)) =
      fun (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) =>
        (∑ i, (p.train p.zeroVec μ.dOut T).ev μ W (p.exprAt μ.dOut T t₁ r₁.expr) i *
          (p.train p.zeroVec μ.dOut T).ev μ W (p.exprAt μ.dOut T t₂ r₂.expr) i) / (n : ℝ) :=
    funext fun n => funext fun W => by simp only [train_sound hc hk W h₁ hr₁, train_sound hc hk W h₂ hr₂]
  rw [hf]
  exact h

/-- `compile`'s step check on op `g` (`Prog.steps`). -/
theorem compile_steps (hc : compile c = .ok p) {g : GOp} (hg : g ∈ c.ops) {q t : String} (hq : g.param = some q)
    (hins : g.ins = [t]) : p.steps g q t = true := by
  have h := (compile_spec hc).2.2.2.2.2.1
  simp only [Prog.stepsAll, List.all_eq_true] at h
  simpa [hq, hins] using h g hg

theorem Prog.rowOf_grad {t : String} (h : (p.rows.any fun r => r.tensor == t && r.backward) = true) :
    ∃ d, p.rowOf t true = some d := by
  obtain ⟨r, hr, hrt⟩ := List.any_eq_true.1 h
  have : (p.rows.find? fun r => r.tensor == t && r.backward == true).isSome := by
    rw [List.find?_isSome]
    exact ⟨r, hr, by simpa using hrt⟩
  obtain ⟨r', hr'⟩ := Option.isSome_iff_exists.1 this
  exact ⟨r'.expr, by rw [Prog.rowOf, hr']; rfl⟩

theorem Prog.val_rowOf (θ : Idx (p.matrices μ) n → ℝ) {t : String} {b : Bool} {e : Expr} (h : p.rowOf t b = some e)
    (i : Fin n) : p.val z μ θ t b i = p.ev z μ θ e i := by
  obtain ⟨r, hr, rfl⟩ := Option.map_eq_some_iff.1 h
  simp only [Prog.val, hr]
  rfl

/-- **The SGD step is the gradient step of the network `compile_sound` describes.** For op `g` of parameter `q` on
    tensor `t` (`s` the step factor `μ.stepAt n (params.idxOf q)`): where `q` is a square matrix, its entry is `s` times
    the cotangent row of `g.out` at `i` times the row of `t` at `j`; where `q` is a drawn vector (an input layer's
    column or a bias: a summand of `g`'s row), `s` times the cotangent row of `g.out` at `i`; where `q` is the readout's,
    its row `r` entry is `s` times ℓ′_r(κy + b) times the row of `t` at `i`; where `q` is the readout bias (`rbias`),
    its block `r`'s entries move by -η κ ℓ′_r(κy + b) (rate η: it has no width); the moment block is `0`. Rows are the
    network's at θ (read at `Prog.model`, as `Prog.net`: the loss read at κy + b); zero-start vectors step as drawn
    ones (`noZero`). -/
theorem Prog.delta_spec (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) (θ : Idx (p.matrices μ) n → ℝ)
    {g : GOp} (hg : g ∈ c.ops) {q t : String} (hq : g.param = some q) (hins : g.ins = [t]) :
    (q ∈ p.mats → (p.rows.any fun r => r.tensor == g.out && r.backward) = true →
      ∀ (hm : p.mats.idxOf q < p.matrices μ) (a b : Fin n),
        p.delta noZero μ θ (⟨p.mats.idxOf q, hm⟩, a, b) =
          μ.stepAt n (p.params.idxOf q) * p.val noZero (p.model μ θ) θ g.out true a *
            p.val noZero (p.model μ θ) θ t false b) ∧
    (q ∈ p.vecs → (p.rows.any fun r => r.tensor == g.out && r.backward) = true →
      ∀ (hm : p.mats.length + p.vecs.idxOf q < p.matrices μ) (a b : Fin n),
        p.delta noZero μ θ (⟨p.mats.length + p.vecs.idxOf q, hm⟩, a, b) =
          μ.stepAt n (p.params.idxOf q) * p.val noZero (p.model μ θ) θ g.out true a) ∧
    (p.params.idxOf q = p.scale →
      ∀ (r : Fin μ.dOut) (hm : p.mats.length + p.vecs.length + r < p.matrices μ) (a b : Fin n),
        p.delta noZero μ θ (⟨p.mats.length + p.vecs.length + r, hm⟩, a, b) = μ.stepAt n (p.params.idxOf q) *
          μ.loss (p.logitAt noZero μ θ) r * p.val noZero (p.model μ θ) θ t false a) ∧
    (p.rbias = some q → ∀ (r : Fin μ.dOut) (hm : p.biasBlk μ r < p.matrices μ) (a b : Fin n),
      p.delta noZero μ θ (⟨_, hm⟩, a, b) =
        -(μ.η (p.params.idxOf q) * μ.κ (p.params.idxOf q)) * μ.loss (p.logitAt noZero μ θ) r) ∧
    ∀ x : Idx (p.matrices μ) n, x.1.val = p.mats.length + p.vecs.length + μ.dOut → p.delta noZero μ θ x = 0 := by
  have hst := compile_steps hc hg hq hins
  simp only [Prog.steps, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at hst
  obtain ⟨⟨h1, h2⟩, h3⟩ := hst
  refine ⟨fun hmq hrow hm a b => ?_, fun hqv' hrow hm a b => ?_, fun hsc r hm a b => ?_, fun hb r hm a b => ?_,
    fun x hx => ?_⟩
  · obtain ⟨d, hd⟩ := Prog.rowOf_grad hrow
    have hmq' := hmq
    rcases h1 with h | h
    · simp [hd, trainCheck_single hk hmq] at h
    obtain ⟨he, hb⟩ := h
    obtain ⟨e, hte, hue⟩ := (Option.any_eq_true _ _).1 he
    obtain ⟨d', hd', hud⟩ := (Option.any_eq_true _ _).1 hb
    obtain rfl : d' = d := Option.some.inj (hd'.symm.trans hd)
    obtain ⟨_, hfm, hfe⟩ := List.any_eq_true.1 hue
    obtain ⟨_, hbm, hbe⟩ := List.any_eq_true.1 hud
    obtain ⟨k, hfl⟩ := List.mem_iff_getElem?.1 ((of_decide_eq_true hfe) ▸ hfm)
    obtain ⟨k', hbl⟩ := List.mem_iff_getElem?.1 ((of_decide_eq_true hbe) ▸ hbm)
    have hu1 := Prog.useOf_self (trainCheck_first hk (List.getElem?_eq_some_iff.1 hfl).1) hfl
    have hu2 := Prog.useOf_self (trainCheck_first hk (List.getElem?_eq_some_iff.1 hbl).1) hbl
    rw [p.delta_mat μ θ (List.idxOf_lt_length_iff.2 hmq') a b]
    simp only at hu1 hu2
    simp only [hu1, hu2, Prog.val_rowOf (μ := p.model μ θ) θ hd, Prog.val_rowOf (μ := p.model μ θ) θ hte, Prog.net]
  · obtain ⟨d, hd⟩ := Prog.rowOf_grad hrow
    rcases h2 with h | h
    · simp [hd] at h
      exact absurd hqv' h
    have hvo := h
    have hvg : p.vecGrad (p.vecs.idxOf q) = some (p.params.idxOf q, d) := by
      obtain ⟨r0, hr0, rfl⟩ := Option.map_eq_some_iff.1 hd
      have hr0' : (p.rows.find? fun r => r.backward && r.tensor == g.out) = some r0 := by
        rw [← hr0]
        congr 1
        funext r
        simp [Bool.and_comm]
      simp [Prog.vecGrad, List.getElem?_idxOf hqv', (beq_iff_eq.1 hvo), hr0']
    have hlt : p.vecs.idxOf q < p.vecs.length := List.idxOf_lt_length_iff.2 hqv'
    unfold Prog.delta
    dsimp only
    rw [dif_neg (by omega), dif_pos (by omega)]
    simp only [Nat.add_sub_cancel_left, hvg, Prog.val_rowOf (μ := p.model μ θ) θ hd, Prog.net]
  · rcases h3 with h | h
    · simp [hsc] at h
    have hsc' : p.scale = p.params.idxOf q := hsc.symm
    have hte : p.rowOf t false = some p.readout := of_decide_eq_true h
    unfold Prog.delta
    dsimp only
    rw [dif_neg (by omega), dif_neg (by omega), dif_pos (by omega)]
    simp only [hsc', Prog.val_rowOf (μ := p.model μ θ) θ hte, Prog.net]
    have hrr : (⟨p.mats.length + p.vecs.length + r - p.mats.length - p.vecs.length, by omega⟩ : Fin μ.dOut) = r :=
      Fin.ext (by simp only <;> omega)
    rw [hrr]
  · exact p.delta_bias hb θ r hm a b
  · unfold Prog.delta
    rw [dif_neg (by omega), dif_neg (by omega), dif_neg (by omega), dif_neg (by omega)]

end TensorEngine.Core.Netsor
