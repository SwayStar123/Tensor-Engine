/- The compiled row of a norm (`DTerm.tr`, `DTerm.bw` in `Core/Netsor.lean`) against its row term, for any evaluator that
   reads the norm-only forms as they are: the forward row is `DTerm.eval`, the backward row is `DTerm.vjp` (the adjoint of
   `DTerm.hasFDerivAt_vjp`), and the moment instructions read only earlier stages. One proof by induction on the term,
   for every norm. -/
import TensorEngine.Proofs.Core.NetsorTermEval
import TensorEngine.Proofs.Core.NetsorReg

open Finset

noncomputable section

namespace TensorEngine.Core.Netsor

variable {n : ℕ}

/-! ### Scope of a row map -/

/-- `e` reads only G-vars below `gb`, initial vectors below `vb`, and the seed if `sd`. -/
def Expr.Below (gb vb : ℕ) (sd : Bool) : Expr → Prop
  | .g j => j < gb
  | .v i => i < vb
  | .c _ => True
  | .act _ e => e.Below gb vb sd
  | .vjp _ d x => d.Below gb vb sd ∧ x.Below gb vb sd
  | .add a b => a.Below gb vb sd ∧ b.Below gb vb sd
  | .mul a b => a.Below gb vb sd ∧ b.Below gb vb sd
  | .seed => sd = true
  | .lit _ => True
  | .mom b => b < gb
  | .map _ e => e.Below gb vb sd

theorem Expr.Below.mono {gb gb' vb vb' : ℕ} {sd sd' : Bool} (hg : gb ≤ gb') (hv : vb ≤ vb')
    (hs : sd = true → sd' = true) {e : Expr} (h : e.Below gb vb sd) : e.Below gb' vb' sd' := by
  induction e with
  | g j => exact lt_of_lt_of_le h hg
  | v i => exact lt_of_lt_of_le h hv
  | c _ => trivial
  | act _ e ih => exact ih h
  | vjp _ d x ihd ihx => exact ⟨ihd h.1, ihx h.2⟩
  | add a b iha ihb => exact ⟨iha h.1, ihb h.2⟩
  | mul a b iha ihb => exact ⟨iha h.1, ihb h.2⟩
  | seed => exact hs h
  | lit _ => trivial
  | mom b => exact lt_of_lt_of_le h hg
  | map _ e ih => exact ih h

/-- The moment instructions `ms` sit in `ins` from index `i`. -/
def MomAt (ins : List Instr) (i : ℕ) (ms : List Expr) : Prop :=
  ∀ (k : ℕ) (e : Expr), ms[k]? = some e → ins[i + k]? = some (Instr.moment e)

theorem MomAt.append_left {ins : List Instr} {i : ℕ} {ma : List Expr} (mb : List Expr) (h : MomAt ins i (ma ++ mb)) :
    MomAt ins i ma := fun k e hk => h k e (by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.1 hk).1]; exact hk)

theorem MomAt.append_right {ins : List Instr} {i : ℕ} (ma : List Expr) {mb : List Expr} (h : MomAt ins i (ma ++ mb)) :
    MomAt ins (i + ma.length) mb := fun k e hk => by
  have := h (ma.length + k) e (by rw [List.getElem?_append_right (by omega), Nat.add_sub_cancel_left]; exact hk)
  rwa [← Nat.add_assoc] at this

theorem MomAt.nil (ins : List Instr) (i : ℕ) : MomAt ins i [] := fun k e hk => by simp at hk

theorem MomAt.cons {ins : List Instr} {j : ℕ} {A : Expr} {na : List Expr} (h0 : ins[j]? = some (Instr.moment A))
    (h : MomAt ins (j + 1) na) : MomAt ins j (A :: na) := fun k e hk => by
  cases k with
  | zero => simpa [← Option.some.inj hk] using h0
  | succ k => simpa [Nat.add_assoc, Nat.add_comm 1 k] using h k e hk

theorem MomAt.singleton_snoc {ins : List Instr} {i : ℕ} {ma : List Expr} {ea : Expr} (h : MomAt ins i (ma ++ [ea])) :
    ins[i + ma.length]? = some (Instr.moment ea) := by
  simpa using h ma.length ea (by simp)

/-- The evaluator reads sums, products, constants, `rsqrt` maps and moments (instruction `b` of `ins`) as they are. -/
structure NormEv (n : ℕ) (ins : List Instr) (Ev : Fin n → Expr → ℝ) : Prop where
  add : ∀ i a b, Ev i (.add a b) = Ev i a + Ev i b
  mul : ∀ i a b, Ev i (.mul a b) = Ev i a * Ev i b
  lit : ∀ i (q : ℚ), Ev i (.lit q) = q
  map : ∀ i f e, Ev i (.map f e) = f.fn (Ev i e)
  mom : ∀ b e, ins[b]? = some (Instr.moment e) → ∀ i, Ev i (.mom b) = (∑ j, Ev j e) / n

theorem DTerm.vjp_zero (x w : Fin n → ℝ) : ∀ (D : DTerm), D.vjp x w (fun _ => 0) = 0
  | .x => rfl
  | .p => rfl
  | .k _ => rfl
  | .mul a b => by simp [DTerm.vjp, DTerm.vjp_zero x w a, DTerm.vjp_zero x w b]
  | .add a b => by simp [DTerm.vjp, DTerm.vjp_zero x w a, DTerm.vjp_zero x w b]
  | .sub a b => by simp [DTerm.vjp, DTerm.vjp_zero x w a, DTerm.vjp_zero x w b]
  | .sq a => by simp [DTerm.vjp, DTerm.vjp_zero x w a]
  | .rsqrt a => by simp [DTerm.vjp, DTerm.vjp_zero x w a]
  | .mean a => by simp [DTerm.vjp, DTerm.vjp_zero x w a]

theorem MomAt.len_le {ins : List Instr} {i : ℕ} {ms : List Expr} (h : MomAt ins i ms) (hne : ms ≠ []) :
    i + ms.length ≤ ins.length := by
  obtain ⟨e, he⟩ : ∃ e, ms[ms.length - 1]? = some e :=
    ⟨_, List.getElem?_eq_getElem (by have := List.length_pos_iff.2 hne; omega)⟩
  have := (List.getElem?_eq_some_iff.1 (h _ e he)).1
  have := List.length_pos_iff.2 hne
  omega

theorem DTerm.nonneg_eval (x w : Fin n → ℝ) : ∀ (D : DTerm), D.nonneg = true → ∀ i, 0 ≤ D.eval x w i
  | .sq a, _, i => mul_self_nonneg _
  | .mean a, h, i => div_nonneg (Finset.sum_nonneg fun j _ => DTerm.nonneg_eval x w a h j) n.cast_nonneg
  | .add a b, h, i => by
    obtain ⟨ha, hb⟩ := Bool.and_eq_true_iff.1 h
    exact add_nonneg (DTerm.nonneg_eval x w a ha i) (DTerm.nonneg_eval x w b hb i)
  | .k q, h, i => by simpa [DTerm.nonneg, DTerm.eval] using h
  | .x, h, _ | .p, h, _ | .mul .., h, _ | .sub .., h, _ | .rsqrt _, h, _ => by simp [DTerm.nonneg] at h

/-- `tr` of an `rsqrt` term: a positive floor over a non-negative sum. -/
theorem DTerm.tr_rsqrt {xe pe : Expr} {a : DTerm} {i : ℕ} {r : Expr × List Expr}
    (h : (DTerm.rsqrt a).tr xe pe i = some r) :
    ∃ s q es ms, ∃ hq : 0 < q, a = .add s (.k q) ∧ s.nonneg = true ∧ s.tr xe pe i = some (es, ms) ∧
      r = (.map (.rsqrt q hq) es, ms) := by
  rcases a with _ | _ | _ | _ | ⟨s, b⟩ | _ | _ | _ | _
  all_goals first
    | (simp [DTerm.tr] at h; done)
    | skip
  rcases b with _ | _ | q | _ | _ | _ | _ | _ | _
  all_goals first
    | (simp [DTerm.tr] at h; done)
    | skip
  simp only [DTerm.tr] at h
  split_ifs at h with hq
  cases hs : s.tr xe pe i with
  | none => simp [hs] at h
  | some v =>
    obtain ⟨es, ms⟩ := v
    rw [hs] at h
    exact ⟨s, q, es, ms, hq.1, rfl, hq.2, hs, (Option.some.inj h).symm⟩

/-- `bw` of an `rsqrt` term (floor `q`, argument `s`) is `bw` of `s` at the adjoint scaled by `-1/2 r³`. -/
theorem DTerm.bw_rsqrt {xe pe : Expr} {s : DTerm} {q : ℚ} (hq : 0 < q) (hs : s.nonneg = true) {es : Expr}
    {ms : List Expr} {i j : ℕ} {A : Expr} {r : Expr × List Expr} (hst : s.tr xe pe i = some (es, ms))
    (h : (DTerm.rsqrt (.add s (.k q))).bw xe pe i A j = some r) :
    s.bw xe pe i (.mul (.mul A (.lit (-1 / 2))) (.mul (.map (.rsqrt q hq) es) (.mul (.map (.rsqrt q hq) es)
      (.map (.rsqrt q hq) es)))) j = some r := by
  simp only [DTerm.bw, dif_pos (And.intro hq hs), hst, Option.bind_eq_bind, Option.bind_some] at h
  exact h

/-- Every `rsqrt` a compiled term reads has a positive argument, at any row. -/
theorem DTerm.tr_pos {xe pe : Expr} (x w : Fin n → ℝ) : ∀ (D : DTerm) (i : ℕ) (r : Expr × List Expr),
    D.tr xe pe i = some r → D.Pos x w
  | .x, _, _, _ => trivial
  | .p, _, _, _ => trivial
  | .k _, _, _, _ => trivial
  | .mul a b, i, r, h | .add a b, i, r, h | .sub a b, i, r, h => by
    all_goals
      simp only [DTerm.tr, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
      obtain ⟨⟨ea, ma⟩, ha, ⟨eb, mb⟩, hb, -⟩ := h
      exact ⟨DTerm.tr_pos x w a i _ ha, DTerm.tr_pos x w b _ _ hb⟩
  | .sq a, i, r, h => by
    simp only [DTerm.tr, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨⟨ea, ma⟩, ha, -⟩ := h
    exact DTerm.tr_pos x w a i _ ha
  | .mean a, i, r, h => by
    simp only [DTerm.tr, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨⟨ea, ma⟩, ha, -⟩ := h
    exact DTerm.tr_pos x w a i _ ha
  | .rsqrt a, i, r, h => by
    obtain ⟨s, q, es, ms, hq, rfl, hs, hst, -⟩ := DTerm.tr_rsqrt h
    refine ⟨⟨DTerm.tr_pos x w s i _ hst, trivial⟩, fun j => ?_⟩
    have h1 : (0 : ℝ) < q := by exact_mod_cast hq
    have h2 := DTerm.nonneg_eval x w s hs j
    simp only [DTerm.eval]
    linarith

/-- The expressions `ms`, the `k`th pushed as instruction `s + k`, read only earlier stages. -/
def Scoped (vb : ℕ) (sd : Bool) (s : ℕ) (ms : List Expr) : Prop :=
  ∀ (k : ℕ) (e : Expr), ms[k]? = some e → e.Below (s + k) vb sd

theorem Scoped.nil (vb : ℕ) (sd : Bool) (s : ℕ) : Scoped vb sd s [] := fun k e hk => by simp at hk

theorem Scoped.append {vb : ℕ} {sd : Bool} {s : ℕ} {ma mb : List Expr} (ha : Scoped vb sd s ma)
    (hb : Scoped vb sd (s + ma.length) mb) : Scoped vb sd s (ma ++ mb) := fun k e hk => by
  by_cases hl : k < ma.length
  · rw [List.getElem?_append_left hl] at hk
    exact ha k e hk
  · rw [List.getElem?_append_right (by omega)] at hk
    have := hb (k - ma.length) e hk
    rwa [show s + ma.length + (k - ma.length) = s + k by omega] at this

theorem Scoped.cons {vb : ℕ} {sd : Bool} {s : ℕ} {A : Expr} {na : List Expr} (h0 : A.Below s vb sd)
    (h : Scoped vb sd (s + 1) na) : Scoped vb sd s (A :: na) := fun k e hk => by
  cases k with
  | zero => simpa [← Option.some.inj hk] using h0
  | succ k =>
    have := h k e hk
    rwa [show s + 1 + k = s + (k + 1) by omega] at this

theorem Scoped.snoc {vb : ℕ} {sd : Bool} {s : ℕ} {ma : List Expr} {ea : Expr} (h : Scoped vb sd s ma)
    (he : ea.Below (s + ma.length) vb sd) : Scoped vb sd s (ma ++ [ea]) :=
  h.append fun k e hk => by
    cases k with
    | zero => simpa [← Option.some.inj hk] using he
    | succ k => simp at hk

/-! ### Inverting `tr` and `bw` -/

theorem DTerm.tr_two {xe pe : Expr} {a b : DTerm} {i : ℕ} {r : Expr × List Expr} {f : Expr → Expr → Expr}
    (h : (do
      let (ea, ma) ← a.tr xe pe i
      let (eb, mb) ← b.tr xe pe (i + ma.length)
      some (f ea eb, ma ++ mb) : Option (Expr × List Expr)) = some r) :
    ∃ ea ma eb mb, a.tr xe pe i = some (ea, ma) ∧ b.tr xe pe (i + ma.length) = some (eb, mb) ∧
      r = (f ea eb, ma ++ mb) := by
  cases ha : a.tr xe pe i with
  | none => simp [ha] at h
  | some va =>
    obtain ⟨ea, ma⟩ := va
    cases hb : b.tr xe pe (i + ma.length) with
    | none => simp [ha, hb] at h
    | some vb =>
      obtain ⟨eb, mb⟩ := vb
      simp only [ha, hb, Option.bind_eq_bind, Option.bind_some] at h
      exact ⟨ea, ma, eb, mb, by first | rfl | assumption, by first | rfl | assumption, (Option.some.inj h).symm⟩

theorem DTerm.tr_one {xe pe : Expr} {a : DTerm} {i : ℕ} {r : Expr × List Expr} {f : Expr → List Expr → Expr × List Expr}
    (h : (do
      let (ea, ma) ← a.tr xe pe i
      some (f ea ma) : Option (Expr × List Expr)) = some r) :
    ∃ ea ma, a.tr xe pe i = some (ea, ma) ∧ r = f ea ma := by
  cases ha : a.tr xe pe i with
  | none => simp [ha] at h
  | some va =>
    obtain ⟨ea, ma⟩ := va
    simp only [ha, Option.bind_eq_bind, Option.bind_some] at h
    exact ⟨ea, ma, by first | rfl | assumption, (Option.some.inj h).symm⟩

theorem DTerm.bw_mul {xe pe : Expr} {a b : DTerm} {i j : ℕ} {A : Expr} {r : Expr × List Expr}
    (h : (DTerm.mul a b).bw xe pe i A j = some r) :
    ∃ ea ma eb mb ca na cb nb, a.tr xe pe i = some (ea, ma) ∧ b.tr xe pe (i + ma.length) = some (eb, mb) ∧
      a.bw xe pe i (.mul A eb) j = some (ca, na) ∧ b.bw xe pe (i + ma.length) (.mul A ea) (j + na.length) =
        some (cb, nb) ∧ r = (.add ca cb, na ++ nb) := by
  cases ha : a.tr xe pe i with
  | none => simp [DTerm.bw, ha] at h
  | some va =>
    obtain ⟨ea, ma⟩ := va
    cases hb : b.tr xe pe (i + ma.length) with
    | none => simp [DTerm.bw, ha, hb] at h
    | some vb =>
      obtain ⟨eb, mb⟩ := vb
      cases hca : a.bw xe pe i (.mul A eb) j with
      | none => simp [DTerm.bw, ha, hb, hca] at h
      | some vca =>
        obtain ⟨ca, na⟩ := vca
        cases hcb : b.bw xe pe (i + ma.length) (.mul A ea) (j + na.length) with
        | none => simp [DTerm.bw, ha, hb, hca, hcb] at h
        | some vcb =>
          obtain ⟨cb, nb⟩ := vcb
          simp only [DTerm.bw, ha, hb, hca, hcb, Option.bind_eq_bind, Option.bind_some] at h
          exact ⟨ea, ma, eb, mb, ca, na, cb, nb, by first | rfl | assumption, by first | rfl | assumption,
            by first | rfl | assumption, by first | rfl | assumption, (Option.some.inj h).symm⟩

theorem DTerm.bw_addsub {xe pe : Expr} {a b : DTerm} {i j : ℕ} {A Ab : Expr} {r : Expr × List Expr}
    (h : (do
      let (_, ma) ← a.tr xe pe i
      let (ca, na) ← a.bw xe pe i A j
      let (cb, nb) ← b.bw xe pe (i + ma.length) Ab (j + na.length)
      some (.add ca cb, na ++ nb) : Option (Expr × List Expr)) = some r) :
    ∃ ea ma ca na cb nb, a.tr xe pe i = some (ea, ma) ∧ a.bw xe pe i A j = some (ca, na) ∧
      b.bw xe pe (i + ma.length) Ab (j + na.length) = some (cb, nb) ∧ r = (.add ca cb, na ++ nb) := by
  cases ha : a.tr xe pe i with
  | none => simp [ha] at h
  | some va =>
    obtain ⟨ea, ma⟩ := va
    cases hca : a.bw xe pe i A j with
    | none => simp [ha, hca] at h
    | some vca =>
      obtain ⟨ca, na⟩ := vca
      cases hcb : b.bw xe pe (i + ma.length) Ab (j + na.length) with
      | none => simp [ha, hca, hcb] at h
      | some vcb =>
        obtain ⟨cb, nb⟩ := vcb
        simp only [ha, hca, hcb, Option.bind_eq_bind, Option.bind_some] at h
        exact ⟨ea, ma, ca, na, cb, nb, by first | rfl | assumption, by first | rfl | assumption,
          by first | rfl | assumption, (Option.some.inj h).symm⟩

theorem DTerm.bw_sq {xe pe : Expr} {a : DTerm} {i j : ℕ} {A : Expr} {r : Expr × List Expr}
    (h : (DTerm.sq a).bw xe pe i A j = some r) :
    ∃ ea ma, a.tr xe pe i = some (ea, ma) ∧ a.bw xe pe i (.add (.mul A ea) (.mul A ea)) j = some r := by
  cases ha : a.tr xe pe i with
  | none => simp [DTerm.bw, ha] at h
  | some va =>
    obtain ⟨ea, ma⟩ := va
    exact ⟨ea, ma, rfl, by simpa [DTerm.bw, ha] using h⟩

theorem DTerm.bw_mean {xe pe : Expr} {a : DTerm} {i j : ℕ} {A : Expr} {r : Expr × List Expr}
    (h : (DTerm.mean a).bw xe pe i A j = some r) :
    ∃ c na, a.bw xe pe i (.mom j) (j + 1) = some (c, na) ∧ r = (c, A :: na) := by
  cases hc : a.bw xe pe i (.mom j) (j + 1) with
  | none => simp [DTerm.bw, hc] at h
  | some v =>
    obtain ⟨c, na⟩ := v
    exact ⟨c, na, rfl, by simpa [DTerm.bw, hc] using h.symm⟩

/-! ### The forward row is the term -/

theorem DTerm.tr_eval {ins : List Instr} {Ev : Fin n → Expr → ℝ} (hE : NormEv n ins Ev) (xe pe : Expr) :
    ∀ (D : DTerm) (i : ℕ) (E : Expr) (ms : List Expr), D.tr xe pe i = some (E, ms) → MomAt ins i ms →
      ∀ j, Ev j E = D.eval (fun k => Ev k xe) (fun k => Ev k pe) j
  | .x, i, E, ms, h, _, j => by
    obtain ⟨rfl, -⟩ := (Prod.mk.inj (Option.some.inj h))
    rfl
  | .p, i, E, ms, h, _, j => by
    simp only [DTerm.tr, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, -⟩ := h
    rfl
  | .k q, i, E, ms, h, _, j => by
    simp only [DTerm.tr, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, -⟩ := h
    exact hE.lit j q
  | .mul a b, i, E, ms, h, hm, j => by
    obtain ⟨ea, ma, eb, mb, ha, hb, hr⟩ := DTerm.tr_two (f := Expr.mul) h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    rw [hE.mul, DTerm.eval, DTerm.tr_eval hE xe pe a i ea ma ha (hm.append_left mb) j,
      DTerm.tr_eval hE xe pe b _ eb mb hb (hm.append_right ma) j]
  | .add a b, i, E, ms, h, hm, j => by
    obtain ⟨ea, ma, eb, mb, ha, hb, hr⟩ := DTerm.tr_two (f := Expr.add) h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    rw [hE.add, DTerm.eval, DTerm.tr_eval hE xe pe a i ea ma ha (hm.append_left mb) j,
      DTerm.tr_eval hE xe pe b _ eb mb hb (hm.append_right ma) j]
  | .sub a b, i, E, ms, h, hm, j => by
    obtain ⟨ea, ma, eb, mb, ha, hb, hr⟩ := DTerm.tr_two (f := fun x y => Expr.add x (.mul (.lit (-1)) y)) h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    rw [hE.add, hE.mul, hE.lit, DTerm.eval, DTerm.tr_eval hE xe pe a i ea ma ha (hm.append_left mb) j,
      DTerm.tr_eval hE xe pe b _ eb mb hb (hm.append_right ma) j]
    push_cast
    ring
  | .sq a, i, E, ms, h, hm, j => by
    obtain ⟨ea, ma, ha, hr⟩ := DTerm.tr_one (f := fun e m => (Expr.mul e e, m)) h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    rw [hE.mul, DTerm.eval, DTerm.tr_eval hE xe pe a i ea ms ha hm j]
  | .mean a, i, E, ms, h, hm, j => by
    obtain ⟨ea, ma, ha, hr⟩ := DTerm.tr_one (f := fun e m => (Expr.mom (i + m.length), m ++ [e])) h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    rw [hE.mom _ ea hm.singleton_snoc, DTerm.eval]
    congr 1
    exact Finset.sum_congr rfl fun k _ => DTerm.tr_eval hE xe pe a i ea ma ha (hm.append_left _) k
  | .rsqrt a, i, E, ms, h, hm, j => by
    obtain ⟨s, q, es, ms', hq, rfl, hs, hst, hr⟩ := DTerm.tr_rsqrt h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    have hev := DTerm.tr_eval hE xe pe s i es ms hst hm
    rw [hE.map, hev j, DTerm.eval]
    simp only [DTerm.eval, ScalarMap.fn, max_eq_left (DTerm.nonneg_eval _ _ s hs j)]

theorem DTerm.tr_below {xe pe : Expr} {gb vb : ℕ} {sd : Bool} (hx : xe.Below gb vb sd) (hp : pe.Below gb vb sd) :
    ∀ (D : DTerm) (i : ℕ) (E : Expr) (ms : List Expr), gb ≤ i → D.tr xe pe i = some (E, ms) →
      E.Below (i + ms.length) vb sd ∧ Scoped vb sd i ms
  | .x, i, E, ms, hg, h => by
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
    exact ⟨hx.mono (by omega) le_rfl id, Scoped.nil _ _ _⟩
  | .p, i, E, ms, hg, h => by
    simp only [DTerm.tr, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨hp.mono (by omega) le_rfl id, Scoped.nil _ _ _⟩
  | .k q, i, E, ms, hg, h => by
    simp only [DTerm.tr, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨trivial, Scoped.nil _ _ _⟩
  | .mul a b, i, E, ms, hg, h => by
    obtain ⟨ea, ma, eb, mb, ha, hb, hr⟩ := DTerm.tr_two (f := Expr.mul) h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨hea, hsa⟩ := DTerm.tr_below hx hp a i ea ma hg ha
    obtain ⟨heb, hsb⟩ := DTerm.tr_below hx hp b _ eb mb (by omega) hb
    refine ⟨⟨hea.mono (by simp <;> omega) le_rfl id, heb.mono (by simp <;> omega) le_rfl id⟩, hsa.append hsb⟩
  | .add a b, i, E, ms, hg, h => by
    obtain ⟨ea, ma, eb, mb, ha, hb, hr⟩ := DTerm.tr_two (f := Expr.add) h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨hea, hsa⟩ := DTerm.tr_below hx hp a i ea ma hg ha
    obtain ⟨heb, hsb⟩ := DTerm.tr_below hx hp b _ eb mb (by omega) hb
    refine ⟨⟨hea.mono (by simp <;> omega) le_rfl id, heb.mono (by simp <;> omega) le_rfl id⟩, hsa.append hsb⟩
  | .sub a b, i, E, ms, hg, h => by
    obtain ⟨ea, ma, eb, mb, ha, hb, hr⟩ := DTerm.tr_two (f := fun x y => Expr.add x (.mul (.lit (-1)) y)) h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨hea, hsa⟩ := DTerm.tr_below hx hp a i ea ma hg ha
    obtain ⟨heb, hsb⟩ := DTerm.tr_below hx hp b _ eb mb (by omega) hb
    exact ⟨⟨hea.mono (by simp <;> omega) le_rfl id, trivial, heb.mono (by simp <;> omega) le_rfl id⟩, hsa.append hsb⟩
  | .sq a, i, E, ms, hg, h => by
    obtain ⟨ea, ma, ha, hr⟩ := DTerm.tr_one (f := fun e m => (Expr.mul e e, m)) h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨hea, hsa⟩ := DTerm.tr_below hx hp a i ea ms hg ha
    exact ⟨⟨hea, hea⟩, hsa⟩
  | .mean a, i, E, ms, hg, h => by
    obtain ⟨ea, ma, ha, hr⟩ := DTerm.tr_one (f := fun e m => (Expr.mom (i + m.length), m ++ [e])) h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨hea, hsa⟩ := DTerm.tr_below hx hp a i ea ma hg ha
    exact ⟨by simp [Expr.Below], hsa.snoc hea⟩
  | .rsqrt a, i, E, ms, hg, h => by
    obtain ⟨s, q, es, ms', hq, rfl, hs, hst, hr⟩ := DTerm.tr_rsqrt h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨hes, hss⟩ := DTerm.tr_below hx hp s i es ms hg hst
    exact ⟨hes, hss⟩

/-! ### The backward row is the adjoint -/

theorem DTerm.bw_eval {ins : List Instr} {Ev : Fin n → Expr → ℝ} (hE : NormEv n ins Ev) (xe pe : Expr) :
    ∀ (D : DTerm) (i : ℕ) (Ef : Expr) (ms : List Expr) (A : Expr) (j : ℕ) (E : Expr) (nb : List Expr),
      D.tr xe pe i = some (Ef, ms) → MomAt ins i ms → D.bw xe pe i A j = some (E, nb) → MomAt ins j nb →
      ∀ kk, Ev kk E = D.vjp (fun l => Ev l xe) (fun l => Ev l pe) (fun l => Ev l A) kk
  | .x, i, Ef, ms, A, j, E, nb, _, _, h, _, kk => by
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj h)
    rfl
  | .p, i, Ef, ms, A, j, E, nb, _, _, h, _, kk => by
    simp only [DTerm.bw, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, -⟩ := h
    simp [DTerm.vjp, hE.lit]
  | .k q, i, Ef, ms, A, j, E, nb, _, _, h, _, kk => by
    simp only [DTerm.bw, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, -⟩ := h
    simp [DTerm.vjp, hE.lit]
  | .mul a b, i, Ef, ms, A, j, E, nb, htr, hm, hbw, hn, kk => by
    obtain ⟨ea0, ma0, eb0, mb0, ha0, hb0, hr0⟩ := DTerm.tr_two (f := Expr.mul) htr
    obtain ⟨ea, ma, eb, mb, ca, na, cb, nb', ha, hb, hca, hcb, hr⟩ := DTerm.bw_mul hbw
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (ha0.symm.trans ha))
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (hb0.symm.trans hb))
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr0
    have e1 : (fun l => Ev l (Expr.mul A eb0)) =
        fun l => Ev l A * b.eval (fun l => Ev l xe) (fun l => Ev l pe) l := funext fun l => by
      rw [hE.mul, DTerm.tr_eval hE xe pe b _ eb0 mb0 hb (hm.append_right _) l]
    have e2 : (fun l => Ev l (Expr.mul A ea0)) =
        fun l => Ev l A * a.eval (fun l => Ev l xe) (fun l => Ev l pe) l := funext fun l => by
      rw [hE.mul, DTerm.tr_eval hE xe pe a _ ea0 ma0 ha (hm.append_left _) l]
    have iha := DTerm.bw_eval hE xe pe a i ea0 ma0 (.mul A eb0) j ca na ha (hm.append_left _) hca
      (hn.append_left _) kk
    have ihb := DTerm.bw_eval hE xe pe b _ eb0 mb0 (.mul A ea0) (j + na.length) cb nb' hb (hm.append_right _) hcb
      (hn.append_right _) kk
    rw [e1] at iha
    rw [e2] at ihb
    rw [hE.add, iha, ihb]
    rfl
  | .add a b, i, Ef, ms, A, j, E, nb, htr, hm, hbw, hn, kk => by
    obtain ⟨ea0, ma0, eb0, mb0, ha0, hb0, hr0⟩ := DTerm.tr_two (f := Expr.add) htr
    obtain ⟨ea, ma, ca, na, cb, nb', ha, hca, hcb, hr⟩ := DTerm.bw_addsub hbw
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (ha0.symm.trans ha))
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr0
    have iha := DTerm.bw_eval hE xe pe a i ea0 ma0 A j ca na ha (hm.append_left _) hca (hn.append_left _) kk
    have ihb := DTerm.bw_eval hE xe pe b _ eb0 mb0 A (j + na.length) cb nb' hb0 (hm.append_right _) hcb
      (hn.append_right _) kk
    rw [hE.add, iha, ihb]
    rfl
  | .sub a b, i, Ef, ms, A, j, E, nb, htr, hm, hbw, hn, kk => by
    obtain ⟨ea0, ma0, eb0, mb0, ha0, hb0, hr0⟩ := DTerm.tr_two (f := fun x y => Expr.add x (.mul (.lit (-1)) y)) htr
    obtain ⟨ea, ma, ca, na, cb, nb', ha, hca, hcb, hr⟩ := DTerm.bw_addsub hbw
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (ha0.symm.trans ha))
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr0
    have e2 : (fun l => Ev l (Expr.mul (.lit (-1)) A)) = fun l => -1 * Ev l A := funext fun l => by
      rw [hE.mul, hE.lit]
      push_cast
      rfl
    have iha := DTerm.bw_eval hE xe pe a i ea0 ma0 A j ca na ha (hm.append_left _) hca (hn.append_left _) kk
    have ihb := DTerm.bw_eval hE xe pe b _ eb0 mb0 (.mul (.lit (-1)) A) (j + na.length) cb nb' hb0
      (hm.append_right _) hcb (hn.append_right _) kk
    rw [e2] at ihb
    rw [hE.add, iha, ihb]
    rfl
  | .sq a, i, Ef, ms, A, j, E, nb, htr, hm, hbw, hn, kk => by
    obtain ⟨ea0, ma0, ha0, hr0⟩ := DTerm.tr_one (f := fun e m => (Expr.mul e e, m)) htr
    obtain ⟨ea, ma, ha, hbw'⟩ := DTerm.bw_sq hbw
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (ha0.symm.trans ha))
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr0
    have e1 : (fun l => Ev l (Expr.add (.mul A ea0) (.mul A ea0))) = fun l =>
        Ev l A * a.eval (fun l => Ev l xe) (fun l => Ev l pe) l +
          Ev l A * a.eval (fun l => Ev l xe) (fun l => Ev l pe) l := funext fun l => by
      rw [hE.add, hE.mul, DTerm.tr_eval hE xe pe a i ea0 ms ha hm l]
    have := DTerm.bw_eval hE xe pe a i ea0 ms _ j E nb ha hm hbw' hn kk
    rw [e1] at this
    exact this
  | .mean a, i, Ef, ms, A, j, E, nb, htr, hm, hbw, hn, kk => by
    obtain ⟨ea0, ma0, ha0, hr0⟩ := DTerm.tr_one (f := fun e m => (Expr.mom (i + m.length), m ++ [e])) htr
    obtain ⟨c, na, hc, hr⟩ := DTerm.bw_mean hbw
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr0
    have h0 : ins[j]? = some (Instr.moment A) := by simpa using hn 0 A rfl
    have e1 : (fun l => Ev l (Expr.mom j)) = fun _ => (∑ l, Ev l A) / n := funext fun l => hE.mom j A h0 l
    have := DTerm.bw_eval hE xe pe a i ea0 ma0 (.mom j) (j + 1) E na ha0 (hm.append_left _) hc
      (fun k' e hk' => by simpa [Nat.add_assoc, Nat.add_comm 1 k'] using hn (k' + 1) e hk') kk
    rw [e1] at this
    exact this
  | .rsqrt a, i, Ef, ms, A, j, E, nb, htr, hm, hbw, hn, kk => by
    obtain ⟨s, q, es, ms', hq, rfl, hs, hst, hr0⟩ := DTerm.tr_rsqrt htr
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr0
    have hbw' := DTerm.bw_rsqrt hq hs hst hbw
    have hrr : ∀ l, Ev l (Expr.map (.rsqrt q hq) es) =
        1 / Real.sqrt (s.eval (fun l => Ev l xe) (fun l => Ev l pe) l + q) := fun l => by
      rw [hE.map, DTerm.tr_eval hE xe pe s i es ms hst hm l]
      simp only [ScalarMap.fn, max_eq_left (DTerm.nonneg_eval _ _ s hs l)]
    have e1 : (fun l => Ev l (Expr.mul (Expr.mul A (.lit (-1 / 2))) (.mul (.map (.rsqrt q hq) es)
        (.mul (.map (.rsqrt q hq) es) (.map (.rsqrt q hq) es))))) = fun l =>
        Ev l A * (-1 / 2) * (1 / Real.sqrt (s.eval (fun l => Ev l xe) (fun l => Ev l pe) l + q) *
          (1 / Real.sqrt (s.eval (fun l => Ev l xe) (fun l => Ev l pe) l + q) *
            (1 / Real.sqrt (s.eval (fun l => Ev l xe) (fun l => Ev l pe) l + q)))) := funext fun l => by
      simp only [hE.mul, hE.lit, hrr]
      push_cast
      ring
    have := DTerm.bw_eval hE xe pe s i es ms _ j E nb hst hm hbw' hn kk
    rw [e1] at this
    simp only [DTerm.vjp, DTerm.eval, Pi.add_apply, Pi.zero_apply, add_zero]
    exact this

theorem DTerm.bw_below {xe pe : Expr} {gb vb : ℕ} {sd : Bool} (hx : xe.Below gb vb sd) (hp : pe.Below gb vb sd) :
    ∀ (D : DTerm) (i : ℕ) (Ef : Expr) (ms : List Expr) (A : Expr) (j : ℕ) (E : Expr) (nb : List Expr),
      gb ≤ i → D.tr xe pe i = some (Ef, ms) → i + ms.length ≤ j → A.Below j vb sd →
      D.bw xe pe i A j = some (E, nb) → E.Below (j + nb.length) vb sd ∧ Scoped vb sd j nb
  | .x, i, Ef, ms, A, j, E, nb, _, _, _, hA, h => by
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
    exact ⟨hA.mono (by simp) le_rfl id, Scoped.nil _ _ _⟩
  | .p, i, Ef, ms, A, j, E, nb, _, _, _, hA, h => by
    simp only [DTerm.bw, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨trivial, Scoped.nil _ _ _⟩
  | .k q, i, Ef, ms, A, j, E, nb, _, _, _, hA, h => by
    simp only [DTerm.bw, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨trivial, Scoped.nil _ _ _⟩
  | .mul a b, i, Ef, ms, A, j, E, nb, hg, htr, hij, hA, hbw => by
    obtain ⟨ea0, ma0, eb0, mb0, ha0, hb0, hr0⟩ := DTerm.tr_two (f := Expr.mul) htr
    obtain ⟨ea, ma, eb, mb, ca, na, cb, nb', ha, hb, hca, hcb, hr⟩ := DTerm.bw_mul hbw
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (ha0.symm.trans ha))
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (hb0.symm.trans hb))
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr0
    obtain ⟨hea, -⟩ := DTerm.tr_below hx hp a i ea0 ma0 hg ha
    obtain ⟨heb, -⟩ := DTerm.tr_below hx hp b _ eb0 mb0 (by omega) hb
    simp only [List.length_append] at hij
    obtain ⟨hca', hsa⟩ := DTerm.bw_below hx hp a i ea0 ma0 (.mul A eb0) j ca na hg ha (by omega)
      ⟨hA, heb.mono (by omega) le_rfl id⟩ hca
    obtain ⟨hcb', hsb⟩ := DTerm.bw_below hx hp b _ eb0 mb0 (.mul A ea0) (j + na.length) cb nb' (by omega) hb
      (by omega) ⟨hA.mono (by omega) le_rfl id, hea.mono (by omega) le_rfl id⟩ hcb
    refine ⟨⟨hca'.mono (by simp) le_rfl id, ?_⟩, hsa.append hsb⟩
    simpa [Nat.add_assoc] using hcb'
  | .add a b, i, Ef, ms, A, j, E, nb, hg, htr, hij, hA, hbw => by
    obtain ⟨ea0, ma0, eb0, mb0, ha0, hb0, hr0⟩ := DTerm.tr_two (f := Expr.add) htr
    obtain ⟨ea, ma, ca, na, cb, nb', ha, hca, hcb, hr⟩ := DTerm.bw_addsub hbw
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (ha0.symm.trans ha))
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr0
    simp only [List.length_append] at hij
    obtain ⟨hca', hsa⟩ := DTerm.bw_below hx hp a i ea0 ma0 A j ca na hg ha (by omega) hA hca
    obtain ⟨hcb', hsb⟩ := DTerm.bw_below hx hp b _ eb0 mb0 A (j + na.length) cb nb' (by omega) hb0
      (by omega) (hA.mono (by omega) le_rfl id) hcb
    refine ⟨⟨hca'.mono (by simp) le_rfl id, ?_⟩, hsa.append hsb⟩
    simpa [Nat.add_assoc] using hcb'
  | .sub a b, i, Ef, ms, A, j, E, nb, hg, htr, hij, hA, hbw => by
    obtain ⟨ea0, ma0, eb0, mb0, ha0, hb0, hr0⟩ := DTerm.tr_two (f := fun x y => Expr.add x (.mul (.lit (-1)) y)) htr
    obtain ⟨ea, ma, ca, na, cb, nb', ha, hca, hcb, hr⟩ := DTerm.bw_addsub hbw
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (ha0.symm.trans ha))
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr0
    simp only [List.length_append] at hij
    obtain ⟨hca', hsa⟩ := DTerm.bw_below hx hp a i ea0 ma0 A j ca na hg ha (by omega) hA hca
    obtain ⟨hcb', hsb⟩ := DTerm.bw_below hx hp b _ eb0 mb0 (.mul (.lit (-1)) A) (j + na.length) cb nb' (by omega)
      hb0 (by omega) ⟨trivial, hA.mono (by omega) le_rfl id⟩ hcb
    refine ⟨⟨hca'.mono (by simp) le_rfl id, ?_⟩, hsa.append hsb⟩
    simpa [Nat.add_assoc] using hcb'
  | .sq a, i, Ef, ms, A, j, E, nb, hg, htr, hij, hA, hbw => by
    obtain ⟨ea0, ma0, ha0, hr0⟩ := DTerm.tr_one (f := fun e m => (Expr.mul e e, m)) htr
    obtain ⟨ea, ma, ha, hbw'⟩ := DTerm.bw_sq hbw
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (ha0.symm.trans ha))
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr0
    obtain ⟨hea, -⟩ := DTerm.tr_below hx hp a i ea0 ms hg ha
    have hea' := hea.mono hij le_rfl id
    exact DTerm.bw_below hx hp a i ea0 ms (.add (.mul A ea0) (.mul A ea0)) j E nb hg ha hij ⟨⟨hA, hea'⟩, ⟨hA, hea'⟩⟩ hbw'
  | .mean a, i, Ef, ms, A, j, E, nb, hg, htr, hij, hA, hbw => by
    obtain ⟨ea0, ma0, ha0, hr0⟩ := DTerm.tr_one (f := fun e m => (Expr.mom (i + m.length), m ++ [e])) htr
    obtain ⟨c, na, hc, hr⟩ := DTerm.bw_mean hbw
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr0
    simp only [List.length_append, List.length_singleton] at hij
    obtain ⟨hc', hs⟩ := DTerm.bw_below hx hp a i ea0 ma0 (.mom j) (j + 1) E na hg ha0 (by omega)
      (show j < j + 1 by omega) hc
    exact ⟨hc'.mono (by simp <;> omega) le_rfl id, Scoped.cons hA hs⟩
  | .rsqrt a, i, Ef, ms, A, j, E, nb, hg, htr, hij, hA, hbw => by
    obtain ⟨s, q, es, ms', hq, rfl, hs, hst, hr0⟩ := DTerm.tr_rsqrt htr
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hr0
    have hbw' := DTerm.bw_rsqrt hq hs hst hbw
    obtain ⟨hes, -⟩ := DTerm.tr_below hx hp s i es ms hg hst
    have hr := hes.mono hij le_rfl id
    exact DTerm.bw_below hx hp s i es ms (.mul (.mul A (.lit (-1 / 2))) (.mul (.map (.rsqrt q hq) es)
      (.mul (.map (.rsqrt q hq) es) (.map (.rsqrt q hq) es)))) j E nb hg hst hij ⟨⟨hA, trivial⟩, ⟨hr, hr, hr⟩⟩ hbw'

end TensorEngine.Core.Netsor
