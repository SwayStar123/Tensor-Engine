/- Concatenation in the graph-wide lower propagation. `fold_lower` (Lower.lean) carries lower bounds forward through
   the ops whose lower claim reads their FIRST input (`LowHyp`); a concatenation's output scale is attained through a
   dominating part (claims.CONCAT_FORWARD's exact size-weighted mean, `concat_lower` in Lower2.lean), which need not be
   the first. Here each op's lower claim names the input slot it reads (`LowHypC`: the first-input claims of
   `LowHyp` at slot 0, and a concatenation at the slot of its dominating part), the set of tensors carried is closed
   under those slots, and the dominance of the chosen part is a computed check on the evaluator's inputs
   (`concatDom`). `fold_lowerC` / `evaluate_sound_lowerC` are `fold_lower` / `evaluate_sound_lower` in this form; a
   graph without concatenations is the special case with every slot 0. -/
import TensorEngine.Proofs.RuleCheck.Lower2
import TensorEngine.Proofs.RuleCheck.Violated

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- Every part present: the present parts are the parts with their sizes. -/
theorem filterMap_zip_some (xs sizes : List Exp) :
    ((xs.map some).zip sizes).filterMap (fun (part, size) => part.map fun x => (x, size)) = xs.zip sizes := by
  induction xs generalizing sizes with
  | nil => simp
  | cons x xs ih =>
    cases sizes with
    | nil => simp
    | cons s sizes => simp [ih]

/-- The concatenation's j-th part dominates all its terms, on the inputs `xs` (a computable check). -/
def concatDom (op : OpInfo) (xs : List Exp) (j : Nat) : Bool :=
  match (concat op (xs.map some)).run {}, (dominantInputSize op).run {}, xs[j]?, op.inputSizes[j]? with
  | .ok (ts, _), .ok (tot, _), some x, some size => ts.all (fun t => t.le (concatTerm x size tot))
  | _, _, _, _ => false

/-- The checks the lower claims need on the computed inputs: `lowerOK`'s (an add's first input, a zero-initialised
    bias's input dominating), and a concatenation's part at slot j dominating. -/
def lowerOKC (op : OpInfo) (p : Option ParamScales) (xs : List Exp) (j : Nat) : Bool :=
  lowerOK op p xs && (if op.kind == "concat" then concatDom op xs j else true)

/-- An op's forward exponent is attained, given the lower bound of its input at slot j: the first-input claims of
    `LowHyp` (slot 0), or a concatenation through its part at slot j (claims.CONCAT_FORWARD from below: the output's
    mean square times the total size is at least c times that part's size times its mean square). -/
inductive LowHypC (A : Finset String) (r : String → ℝ) : OpInfo → Option ParamScales → Ctx → List (ℝ → ℝ) →
    (ℝ → ℝ) → Nat → Prop
  | base {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qIn : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (h : LowHyp A r op p ctx qIn qy) : LowHypC A r op p ctx qIn qy 0
  | concat {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qIn : List (ℝ → ℝ)} {qy qx n : ℝ → ℝ} {tot size : Exp}
      (j : Nat) (hk : op.kind = "concat") (htot : dominantInputSize op = pure tot) (hqx : qIn[j]? = some qx)
      (hsize : op.inputSizes[j]? = some size) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r size) (c : ℝ) (hc : 0 < c)
      (hid : ∀ N : ℝ, 1 ≤ N → c * (n N * qx N) ≤ qy N * N ^ val A r tot) : LowHypC A r op p ctx qIn qy j

theorem forall₂_getElem? {α β : Type} {R : α → β → Prop} :
    ∀ {l1 : List α} {l2 : List β}, List.Forall₂ R l1 l2 → ∀ (j : Nat) (a : α), l1[j]? = some a →
      ∃ b, l2[j]? = some b
  | _, _, .nil, j, a, h => by simp at h
  | _, _, .cons _ hrest, 0, a, h => by simp
  | _, _, .cons _ hrest, j + 1, a, h => by
    simp only [List.getElem?_cons_succ] at h ⊢
    exact forall₂_getElem? hrest j a h

/-- **Local lower soundness with a slot.** -/
theorem lowHypC_sound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    {qIn : List (ℝ → ℝ)} {qOut : ℝ → ℝ} {j : Nat} (hyp : LowHypC A r op p ctx qIn qOut j) (xs : List Exp)
    (hlen : List.Forall₂ (fun _ _ => True) qIn xs)
    (hxj : ∀ q x, qIn[j]? = some q → xs[j]? = some x → Lower A r q x)
    (hok : lowerOKC op p xs j = true) (ts : List Exp) (eff : Effects)
    (h : (forward op xs p ctx).run {} = .ok (ts, eff)) :
    ∀ m, maxList ts = some m → Lower A r qOut m := by
  simp only [lowerOKC, Bool.and_eq_true] at hok
  cases hyp with
  | base hb =>
    refine lowHyp_sound hb xs hlen (fun q x hq hx => hxj q x ?_ ?_) hok.1 ts eff h
    · rw [← List.head?_eq_getElem?]; exact hq
    · rw [← List.head?_eq_getElem?]; exact hx
  | @concat qx n tot size _ hk htot hqx hsize hn c hc hid =>
    have hkc : (op.kind == "concat") = true := by rw [hk]; rfl
    simp only [hkc, if_true] at hok
    have hdom := hok.2
    obtain ⟨x, hxs⟩ := forall₂_getElem? hlen j _ hqx
    have hrun : (concat op (xs.map some)).run {} = .ok (ts, eff) := by
      have hng : pretrainedShape p = false := by
        have := hok.1
        simp only [lowerOK, Bool.and_eq_true, beq_iff_eq] at this
        exact this.1
      rw [forward_of_noGrown hng] at h
      exact forwardPrim_concat_run hk htot h
    have htotr : (dominantInputSize op).run {} = .ok (tot, {}) := by rw [htot]; rfl
    simp only [concatDom, hrun, htotr, hxs, hsize] at hdom
    have hmem : (x, size) ∈ ((xs.map some).zip op.inputSizes).filterMap
        (fun (part, size) => part.map fun x => (x, size)) := by
      rw [filterMap_zip_some]
      exact List.mem_iff_getElem?.mpr ⟨j, by simp [List.getElem?_zip_eq_some, hxs, hsize]⟩
    exact concat_lower hr op (xs.map some) tot htot {} ts eff hrun x size hmem hdom qOut qx n
      (hxj qx x hqx hxs) hn c hc hid

/-- The input read at a slot is the value of that slot's tensor. -/
theorem mapM_getElem?_slot {V : Type} (env : List V) : ∀ (ins : List Nat) (vs : List V) (j i : Nat) (w : V),
    ins.mapM (env[·]?) = some vs → ins[j]? = some i → vs[j]? = some w → env[i]? = some w := by
  intro ins
  induction ins with
  | nil => intro vs j i w _ hi _; simp at hi
  | cons i' ins ih =>
    intro vs j i w h hi hw
    simp only [List.mapM_cons, Option.bind_eq_bind] at h
    cases he : env[i']? with
    | none => simp [he] at h
    | some v =>
      cases hrest : ins.mapM (env[·]?) with
      | none => simp [he, hrest] at h
      | some vs' =>
        simp [he, hrest] at h
        subst h
        cases j with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hi hw
          subst hi; subst hw; exact he
        | succ j =>
          simp only [List.getElem?_cons_succ] at hi hw
          exact ih vs' j i w hrest hi hw

/-- **The forward exponents of the sweep are attained, through concatenations**: `fold_lower` with each op's lower
    claim at its slot (`slot` of its output tensor), on a set P closed under those slots, with no split on its ops. -/
theorem fold_lowerC (hr : ∀ a, 0 ≤ r a) (P : Nat → Bool) (slot : Nat → Nat) (qF : Nat → ℝ → ℝ) (strict : Bool)
    (S : Streams) :
    ∀ (rest : List GOp) (env : List ChangeVal) (U : Streams) (vals : List ChangeVal) (V : Streams),
      rest.foldlM (sweepOp strict S) (env, U) = some (vals, V) →
      (∀ k (hk : k < rest.length), P (env.length + k) = true → rest[k].split = {}) →
      (∀ i (hi : i < env.length), P i = true → Lower A r (qF i) env[i].1) →
      (∀ k (hk : k < rest.length), P (env.length + k) = true →
        LowHypC A r rest[k].op rest[k].p rest[k].ctx (rest[k].inputs.map qF) (qF (env.length + k))
          (slot (env.length + k)) ∧
        ∀ i, rest[k].inputs[slot (env.length + k)]? = some i → P i = true) →
      (∀ k (hk : k < rest.length) (vs : List ChangeVal), P (env.length + k) = true →
        rest[k].inputs.mapM (vals[·]?) = some vs →
        lowerOKC rest[k].op rest[k].p (vs.map (·.1)) (slot (env.length + k)) = true) →
      ∀ i (hi : i < vals.length), P i = true → Lower A r (qF i) vals[i].1 := by
  intro rest
  induction rest with
  | nil =>
    intro env U vals V h _ henv _ _
    simp at h
    obtain ⟨rfl, -⟩ := h
    exact henv
  | cons o rest ih =>
    intro env U vals V h hsplit henv hnode hok
    rw [List.foldlM_cons] at h
    cases hst : sweepOp strict S (env, U) o with
    | none => simp [hst] at h
    | some st =>
      obtain ⟨env', U'⟩ := st
      simp only [hst, Option.bind_eq_bind, Option.bind_some] at h
      obtain ⟨vs, f, tS, tL, tP, tG, hm, hn, hcase⟩ := sweepOp_ok hst
      have hpre : ∃ v : ChangeVal, env' = env ++ [v] ∧ v.1 = f := by
        cases hs : o.stream with
        | none => rw [hs] at hcase; dsimp only at hcase; exact ⟨_, (Prod.mk.inj hcase).1, rfl⟩
        | some s => rw [hs] at hcase; dsimp only at hcase; exact ⟨_, (Prod.mk.inj hcase).1, rfl⟩
      obtain ⟨v, rfl, hv1⟩ := hpre
      have hprefix : env <+: vals := (List.prefix_append env _).trans (fold_prefix strict S rest _ U' vals V h)
      have hL : P env.length = true → Lower A r (qF env.length) f := by
        intro hP
        obtain ⟨ts, eff, hrun, hmax⟩ := nodeRun_forward (hsplit 0 (by simp) (by simpa using hP)) hn
        have hN := hnode 0 (by simp) (by simpa using hP)
        simp only [List.getElem_cons_zero, add_zero] at hN
        have hok0 := hok 0 (by simp) vs (by simpa using hP) (mapM_getElem_prefix hprefix _ _ hm)
        simp only [List.getElem_cons_zero, add_zero] at hok0
        have hlen : List.Forall₂ (fun _ _ => True) (o.inputs.map qF) (vs.map (·.1)) :=
          List.forall₂_map_left_iff.mpr (List.forall₂_map_right_iff.mpr
            (mapM_getElem_forall₂V (fun (_ : Nat) (_ : ChangeVal) => True) env id (fun _ _ => trivial)
              o.inputs vs hm |> fun h' => by simpa using h'))
        refine lowHypC_sound hr hN.1 (vs.map (·.1)) hlen (fun q x hq hx => ?_) hok0 ts eff hrun f hmax
        -- the input at the slot: its index is in P, so its value so far is attained
        obtain ⟨i0, hi0⟩ : ∃ i0, o.inputs[slot env.length]? = some i0 := by
          rw [List.getElem?_map] at hq
          cases hc : o.inputs[slot env.length]? with
          | none => rw [hc] at hq; simp at hq
          | some i0 => exact ⟨i0, rfl⟩
        rw [List.getElem?_map, hi0] at hq
        simp only [Option.map_some, Option.some.injEq] at hq
        subst hq
        rw [List.getElem?_map] at hx
        cases hw : vs[slot env.length]? with
        | none => rw [hw] at hx; simp at hx
        | some w =>
          rw [hw] at hx
          simp only [Option.map_some, Option.some.injEq] at hx
          subst hx
          obtain ⟨hlt, hw'⟩ := List.getElem?_eq_some_iff.mp (mapM_getElem?_slot env o.inputs vs _ i0 w hm hi0 hw)
          have := henv i0 hlt (hN.2 i0 hi0)
          rw [hw'] at this
          exact this
      refine ih (env ++ [v]) U' vals V h ?_ ?_ ?_ ?_
      · intro k hk hP
        have := hsplit (k + 1) (by simp; omega)
          (by simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using hP)
        simpa only [List.getElem_cons_succ] using this
      · intro i hi hP
        simp only [List.length_append, List.length_singleton] at hi
        by_cases hlt : i < env.length
        · rw [List.getElem_append_left hlt]; exact henv i hlt hP
        · have hi' : i = env.length := by omega
          subst hi'
          simpa [hv1] using hL hP
      · intro k hk hP
        have := hnode (k + 1) (by simp; omega) (by simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using hP)
        simp only [List.getElem_cons_succ] at this
        simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using this
      · intro k hk ws hP hws
        have := hok (k + 1) (by simp; omega) ws
          (by simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using hP)
        simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using this hws

/-- **`evaluate`'s propagation with the norms' deltas, lower bounds carried through concatenations**:
    `evaluate_sound_lower` with each op's lower claim at its slot (`LowHypC`, `slot` of the op's output tensor), the
    set P closed under those slots, and the dominance checks `lowerOKC` on the computed inputs. -/
theorem evaluate_sound_lowerC (hr : ∀ a, 0 ≤ r a) (P : Nat → Bool) (slot : Nat → Nat) (q : Nat → ChangeQ)
    (ops : List GOp) (nIn : Nat) (vals : List ChangeVal) (S : Streams) (k : Nat)
    (h : evaluateStreams true ops (inputVals nIn) MAX_STREAM_ITERATIONS [] 0 = some (vals, S, true, k))
    (hsplit : ∀ j (hj : j < ops.length), P (nIn + j) = true → ops[j].split = {})
    (hin : ∀ i, i < nIn → ChangeR A r (q i) (Exp.one, none, none, none, none) ∧ (P i = true → Lower A r (q i).1 Exp.one))
    (hlow : ∀ j (hj : j < ops.length), P (nIn + j) = true →
      LowHypC A r ops[j].op ops[j].p ops[j].ctx (ops[j].inputs.map fun i => (q i).1) (q (nIn + j)).1
        (slot (nIn + j)) ∧
      ∀ i, ops[j].inputs[slot (nIn + j)]? = some i → P i = true)
    (hok : ∀ j (hj : j < ops.length) (vs : List ChangeVal), P (nIn + j) = true →
      ops[j].inputs.mapM (vals[·]?) = some vs → lowerOKC ops[j].op ops[j].p (vs.map (·.1)) (slot (nIn + j)) = true)
    (hnode : ∀ j (hj : j < ops.length), (∀ i (hi : i < vals.length), P i = true → Lower A r (q i).1 vals[i].1) →
      NodeHyp A r ops[j] (ops[j].inputs.map q) (q (nIn + j))) :
    (∀ i (hi : i < vals.length), ChangeR A r (q i) vals[i]) ∧
      ∀ i (hi : i < vals.length), P i = true → Lower A r (q i).1 vals[i].1 := by
  obtain ⟨hfix, -⟩ := evaluateStreams_fixed true ops (inputVals nIn) _ [] 0 vals S k h
  have hL : ∀ i (hi : i < vals.length), P i = true → Lower A r (q i).1 vals[i].1 :=
    fold_lowerC hr P slot (fun i => (q i).1) true S ops (inputVals nIn) S vals S hfix
      (fun j hj hP => hsplit j hj (by simpa [inputVals] using hP))
      (fun i hi hP => by
        simp only [inputVals, List.length_replicate] at hi
        simpa [inputVals] using (hin i hi).2 hP)
      (fun j hj hP => by simpa [inputVals, Function.comp_def] using hlow j hj (by simpa [inputVals] using hP))
      (fun j hj vs hP => by simpa [inputVals] using hok j hj vs (by simpa [inputVals] using hP))
  refine ⟨sweep_fixed_point_sound hr q ops (inputVals nIn) vals S hfix (fun i hi => ?_) (fun j hj => ?_), hL⟩
  · simp only [inputVals, List.length_replicate] at hi
    simpa [inputVals] using (hin i hi).1
  · simpa [inputVals] using hnode j hj hL

end TensorEngine.Rules
