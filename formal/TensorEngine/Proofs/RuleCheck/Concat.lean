/- Soundness of the model's concatenation rule (`Gen.concat`'s forward and delta, which compute `concat`:
   `concat_forward_eq`, `concat_delta_eq`): claims.CONCAT_FORWARD, ms(cat) = Σ_i n_i ms_i / Σ_i n_i (the size-weighted
   mean square, exact), read with the total size Σ_i n_i ≥ N^total (the largest part's size, which the rule takes as
   the total). -/
import TensorEngine.Proofs.RuleCheck.ConcatBasic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Proofs.RuleCheck.Present
import TensorEngine.Rules.Forward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

theorem concat_part_run (x size total : Exp) (s : Effects) :
    (CONCAT_FORWARD.present [("a", some x), ("size_a", some size), ("total", some total)]).run s
      = .ok ([concatTerm x size total], s) := by
  simp [Claim.present, Claim.exponent, Claim.termValue, CONCAT_FORWARD, concatTerm]
  norm_num
  rfl

/-- The model's concatenation computes one `concatTerm` per present part. -/
theorem concat_run (op : OpInfo) (parts : List (Option Exp)) (tot : Exp) (htot : dominantInputSize op = pure tot)
    (s : Effects) : (concat op parts).run s
      = .ok ((((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)).map
          fun p => concatTerm p.1 p.2 tot), s) := by
  have hf : (fun p : Exp × Exp => CONCAT_FORWARD.present [("a", some p.1), ("size_a", some p.2), ("total", some tot)])
      = fun p => (pure [concatTerm p.1 p.2 tot] : RuleM (List Exp)) := by
    funext p; funext s'
    exact concat_part_run p.1 p.2 tot s'
  unfold concat
  by_cases he : ((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)).isEmpty
  · simp only [he, if_true]
    rw [List.isEmpty_iff] at he
    rw [he]; rfl
  · simp only [he, Bool.false_eq_true, if_false, htot]
    simp only [StateT.run_bind, StateT.run_pure]
    show (do let r ← ((List.filterMap _ _).mapM fun p : Exp × Exp => CONCAT_FORWARD.present [("a", some p.1),
      ("size_a", some p.2), ("total", some tot)]).run s; pure (r.1.flatten, r.2)) = _
    rw [hf, mapM_pure_run]
    simp [List.flatten, List.map_map]
    induction ((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)) with
    | nil => rfl
    | cons a l ih => simp [ih]

theorem concat_eq (op : OpInfo) (parts : List (Option Exp)) (tot : Exp) (htot : dominantInputSize op = pure tot) :
    concat op parts = pure (((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)).map
      fun p => concatTerm p.1 p.2 tot) := by
  funext s
  exact concat_run op parts tot htot s

/-! ### the generated rule computes `concat` -/

/-- An `each` whose body at every listed input is a value where `P` holds, else the failure `msg`: the values in
    order, or that failure. -/
theorem foldlM_each (msg : String) (P : Nat → Prop) [DecidablePred P] (F : Nat → List Exp)
    (g : Nat → RuleM (List Exp)) :
    ∀ (l : List Nat) (acc : List Exp), (∀ i ∈ l, g i = if P i then pure (F i) else throw msg) →
      l.foldlM (fun acc i => do return acc ++ (← g i)) acc
        = if ∀ i ∈ l, P i then pure (acc ++ l.flatMap F) else throw msg
  | [], acc, _ => by simp
  | i :: l, acc, hg => by
    have ih := foldlM_each msg P F g l (acc ++ F i) fun j hj => hg j (List.mem_cons_of_mem _ hj)
    rw [List.foldlM_cons, hg i List.mem_cons_self]
    by_cases hi : P i
    · simp only [hi, if_true, pure_bind, ih, List.forall_mem_cons, true_and, List.flatMap_cons, List.append_assoc]
    · simp [hi]

/-- `foldlM_each` for a backward `each` (one value per input). -/
theorem mapM_each {β : Type} (msg : String) (P : Nat → Prop) [DecidablePred P] (F : Nat → β) (g : Nat → RuleM β) :
    ∀ l : List Nat, (∀ i ∈ l, g i = if P i then pure (F i) else throw msg) →
      l.mapM g = if ∀ i ∈ l, P i then pure (l.map F) else throw msg
  | [], _ => by simp
  | i :: l, hg => by
    rw [List.mapM_cons, hg i List.mem_cons_self,
      mapM_each msg P F g l fun j hj => hg j (List.mem_cons_of_mem _ hj)]
    by_cases hi : P i
    · by_cases hl : ∀ j ∈ l, P j
      · rw [if_pos hi, if_pos hl, if_pos (List.forall_mem_cons.mpr ⟨hi, hl⟩)]
        rfl
      · rw [if_pos hi, if_neg hl, if_neg fun h => hl (List.forall_mem_cons.mp h).2]
        rfl
    · rw [if_neg hi, if_neg fun h => hi (List.forall_mem_cons.mp h).1]
      rfl

/-- Reading the parts by index, as `each` does, is reading them paired with the sizes when none is missing. -/
theorem flatMap_range_parts {α β : Type} (g : α → β → List Exp) :
    ∀ (xs : List α) (ys : List β), ys.length ≤ xs.length →
      (List.range ys.length).flatMap (fun i => (xs[i]?).elim [] fun x => (ys[i]?).elim [] (g x))
        = (xs.zip ys).flatMap fun q => g q.1 q.2
  | _, [], _ => by simp
  | [], _ :: _, h => by simp at h
  | x :: xs, y :: ys, h => by
    rw [List.length_cons, List.range_succ_eq_map, List.flatMap_cons, List.flatMap_map]
    simp only [Nat.succ_eq_add_one, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.elim_some,
      List.zip_cons_cons, List.flatMap_cons]
    rw [flatMap_range_parts g xs ys (by simpa using h)]

theorem flatMap_present (tot : Exp) : ∀ l : List (Option Exp × Exp),
    l.flatMap (fun q => q.1.elim [] fun x => [concatTerm x q.2 tot])
      = (l.filterMap fun (part, size) => part.map fun x => (x, size)).map fun p => concatTerm p.1 p.2 tot
  | [] => rfl
  | (none, _) :: l => by simp [flatMap_present tot l]
  | (some x, _) :: l => by simp [flatMap_present tot l]

theorem concat_present_eq (x size tot : Exp) :
    CONCAT_FORWARD.present [("a", some x), ("size_a", some size), ("total", some tot)] = pure [concatTerm x size tot] := by
  funext s
  exact concat_part_run x size tot s

/-- The generated forward rule of `concat` (`Gen.concatForward`) is `concat` of the inputs, all present, given the
    dominant size; it fails if an input is missing. -/
theorem concat_forward_eq (env : Env) (tot : Exp) (htot : dominantInputSize env.op = pure tot) :
    eval env Gen.concatForward
      = if env.op.inputSizes.length ≤ env.xs.length then concat env.op (env.xs.map some) else throw "missing xs[i]" := by
  simp only [Gen.concatForward, eval, Nat.sub_zero, ← List.range_eq_range']
  rw [foldlM_each "missing xs[i]" (· < env.xs.length) (fun i => ((env.xs.map some)[i]?).elim [] fun x =>
    (env.op.inputSizes[i]?).elim [] fun size => x.elim [] fun x => [concatTerm x size tot]) _ _ [] fun i hi => ?_,
    concat_eq _ _ tot htot]
  · have hall : (∀ i ∈ List.range env.op.inputSizes.length, i < env.xs.length)
        ↔ env.op.inputSizes.length ≤ env.xs.length := by
      constructor
      · intro h
        by_contra hlt
        exact absurd (h env.xs.length (List.mem_range.mpr (by omega))) (lt_irrefl _)
      · intro h i hi
        exact lt_of_lt_of_le (List.mem_range.mp hi) h
    by_cases hl : env.op.inputSizes.length ≤ env.xs.length
    · rw [if_pos (hall.mpr hl), if_pos hl, List.nil_append, ← flatMap_present]
      exact congrArg pure (flatMap_range_parts (fun (x : Option Exp) (size : Exp) =>
        x.elim [] fun x => [concatTerm x size tot]) _ _ (by simpa using hl))
    · rw [if_neg (mt hall.mp hl), if_neg hl]
  · have hs := List.mem_range.mp hi
    by_cases hx : i < env.xs.length
    · simp [eval, evalArgs, Env.itemRead, Env.currentItem, Env.var, nth, need, hx, hs, htot, claimTerms,
        combinations, concat_present_eq]
    · simp [eval, evalArgs, Env.itemRead, Env.currentItem, nth, need, hx, toString]

/-- The generated change rule of `concat` (`Gen.concat.delta`) is `concat` of the input changes, given the dominant
    size; it fails if a change is missing. -/
theorem concat_delta_eq (env : Env) (tot : Exp) (htot : dominantInputSize env.op = pure tot) :
    eval env Gen.concat.delta
      = if env.op.inputSizes.length ≤ env.dxs.length then concat env.op env.dxs else throw "missing dxs[i]" := by
  simp only [Gen.concat, eval, Nat.sub_zero, ← List.range_eq_range']
  rw [foldlM_each "missing dxs[i]" (· < env.dxs.length) (fun i => (env.dxs[i]?).elim [] fun x =>
    (env.op.inputSizes[i]?).elim [] fun size => x.elim [] fun x => [concatTerm x size tot]) _ _ [] fun i hi => ?_,
    concat_eq _ _ tot htot]
  · have hall : (∀ i ∈ List.range env.op.inputSizes.length, i < env.dxs.length)
        ↔ env.op.inputSizes.length ≤ env.dxs.length := by
      constructor
      · intro h
        by_contra hlt
        exact absurd (h env.dxs.length (List.mem_range.mpr (by omega))) (lt_irrefl _)
      · intro h i hi
        exact lt_of_lt_of_le (List.mem_range.mp hi) h
    by_cases hl : env.op.inputSizes.length ≤ env.dxs.length
    · rw [if_pos (hall.mpr hl), if_pos hl, List.nil_append, ← flatMap_present]
      exact congrArg pure (flatMap_range_parts (fun (x : Option Exp) (size : Exp) =>
        x.elim [] fun x => [concatTerm x size tot]) _ _ hl)
    · rw [if_neg (mt hall.mp hl), if_neg hl]
  · have hs := List.mem_range.mp hi
    by_cases hx : i < env.dxs.length
    · cases hd : env.dxs[i] <;>
        simp [eval, holds, evalArgs, Env.itemRead, Env.currentItem, Env.var, nth, need, hx, hs, hd, htot, claimTerms,
          combinations, concat_present_eq]
    · simp [eval, holds, Env.itemRead, Env.currentItem, nth, need, hx, toString]

/-- The generated change rule of `concat` with no input change: no term; it fails if a change is missing. -/
theorem concat_delta_absent (env : Env) (hnone : ∀ d ∈ env.dxs, d = none) :
    eval env Gen.concat.delta = if env.op.inputSizes.length ≤ env.dxs.length then pure [] else throw "missing dxs[i]" := by
  simp only [Gen.concat, eval, Nat.sub_zero, ← List.range_eq_range']
  rw [foldlM_each "missing dxs[i]" (· < env.dxs.length) (fun _ => []) _ _ [] fun i hi => ?_]
  · have hall : (∀ i ∈ List.range env.op.inputSizes.length, i < env.dxs.length)
        ↔ env.op.inputSizes.length ≤ env.dxs.length := by
      constructor
      · intro h
        by_contra hlt
        exact absurd (h env.dxs.length (List.mem_range.mpr (by omega))) (lt_irrefl _)
      · intro h i hi
        exact lt_of_lt_of_le (List.mem_range.mp hi) h
    by_cases hl : env.op.inputSizes.length ≤ env.dxs.length
    · rw [if_pos (hall.mpr hl), if_pos hl]
      simp
    · rw [if_neg (mt hall.mp hl), if_neg hl]
  · by_cases hx : i < env.dxs.length
    · have hd : env.dxs[i] = none := hnone _ (List.getElem_mem hx)
      simp [eval, holds, Env.itemRead, Env.currentItem, nth, need, hx, hd]
    · simp [eval, holds, Env.itemRead, Env.currentItem, nth, need, hx, toString]

/-- A successful forward run of a `concat` op is a run of `concat` on its inputs. -/
theorem forwardPrim_concat_run {op : OpInfo} (hk : op.kind = "concat") {tot : Exp}
    (htot : dominantInputSize op = pure tot) {xs : List Exp} {p : Option ParamScales} {ctx : Ctx} {s : Effects}
    {ts : List Exp} {s' : Effects} (h : (forwardPrim op xs p ctx).run s = .ok (ts, s')) :
    (concat op (xs.map some)).run s = .ok (ts, s') := by
  rw [show forwardPrim op xs p ctx = eval { op, xs, p, ctx } Gen.concatForward by simp [forwardPrim, hk],
    concat_forward_eq _ _ htot] at h
  split at h
  · exact h
  · cases h

/-! ### the generated backward rule -/

theorem dominantInputSize_cases (op : OpInfo) :
    (∃ t, dominantInputSize op = pure t) ∨ ∃ e, dominantInputSize op = throw e := by
  unfold dominantInputSize maxOf need
  cases hm : Exp.maxList op.inputSizes with
  | none => exact Or.inr ⟨_, by simp <;> rfl⟩
  | some t =>
    by_cases hc : t ∈ op.inputSizes
    · exact Or.inl ⟨t, by simp [hc]⟩
    · exact Or.inr ⟨_, by simp [hc] <;> rfl⟩

/-- A concatenation with a term has a dominant input size. -/
theorem dominantInputSize_of_concat {op : OpInfo} {parts : List (Option Exp)} {cts : List Exp}
    (h : concat op parts = pure cts) (hne : cts ≠ []) : ∃ tot, dominantInputSize op = pure tot := by
  rcases dominantInputSize_cases op with ht | ⟨e, he⟩
  · exact ht
  · have hrun : (concat op parts).run {} = .ok (cts, {}) := by rw [h]; rfl
    unfold concat at hrun
    dsimp only at hrun
    split at hrun
    · exact absurd (Prod.mk.inj (Except.ok.inj hrun)).1.symm hne
    · rw [he] at hrun
      cases hrun

theorem eval_concatSlice (env : Env) (g : Exp) (hg : env.g = some g) (hs : env.op.concatSliceCounts = true) :
    eval env Gen.concatSlice = pure [one.add g] := by
  simp [Gen.concatSlice, eval, holds, Env.flag, hs, evalArgs, Env.var, hg, claimTerms, combinations, need,
    Claim.exponent, Claim.termValue, CONCAT_BACKWARD_SLICE, maxList]

/-- One entry per input, each `some` of the input's term where none is missing. -/
theorem map_range_zip {β γ : Type} (c : Exp) (f : Exp → β → γ) :
    ∀ (n : Nat) (xs : List β), n ≤ xs.length →
      (List.range n).map (fun i => (xs[i]?).map (f c)) = ((List.replicate n c).zip xs).map (some ∘ fun x => f x.1 x.2)
  | 0, _, _ => rfl
  | n + 1, [], h => by simp at h
  | n + 1, x :: xs, h => by
    rw [List.range_succ_eq_map, List.map_cons, List.map_map]
    simp [Function.comp_def, map_range_zip c f n xs (by simpa using h), List.replicate_succ]

/-- The generated backward rule of `concat` at "init" scale: every input gets g's slice. -/
theorem concat_backward_init_eq (op : OpInfo) (xs : List Exp) (g : Exp) (p : Option ParamScales) (f : Option Exp)
    (a : Assumptions) (htr : a.gradientScale ≠ "training") (hslice : op.concatSliceCounts = true) :
    Gen.concat.runBackward op xs g p f a = pure ((List.range op.inputSizes.length).map fun _ => some (one.add g)) := by
  simp only [RuleSet.runBackward, Gen.concat]
  rw [mapM_each "" (fun _ => True) (fun _ => some (one.add g)) _ _ fun i _ => ?_]
  · simp
  · simp [eval, holds, Env.str, htr, eval_concatSlice _ g, hslice, maxList]

/-- The generated backward rule of `concat` at "training" scale: slice i is max(g, g + x_i - cat), cat the
    concatenation's scale; it fails if an input is missing. -/
theorem concat_backward_training_eq (op : OpInfo) (xs : List Exp) (g : Exp) (p : Option ParamScales)
    (f : Option Exp) (a : Assumptions) (htr : a.gradientScale = "training") (hslice : op.concatSliceCounts = true)
    (cts : List Exp) (cat : Exp)
    (hconcat : concat op (xs.map some) = pure cts) (hcat : maxList cts = some cat) :
    Gen.concat.runBackward op xs g p f a
      = if op.inputSizes.length ≤ xs.length then
          pure (((List.replicate op.inputSizes.length (one.add g)).zip xs).map
            (some ∘ fun x => x.1.max ((x.1.add x.2).sub cat)))
        else throw "missing xs[i]" := by
  obtain ⟨tot, htot⟩ := dominantInputSize_of_concat hconcat (by rintro rfl; simp [maxList] at hcat)
  simp only [RuleSet.runBackward, Gen.concat]
  rw [mapM_each "missing xs[i]" (fun _ => op.inputSizes.length ≤ xs.length)
    (fun i => (xs[i]?).map fun x => (one.add g).max (((one.add g).add x).sub cat)) _ _ fun i hi => ?_]
  · by_cases hl : op.inputSizes.length ≤ xs.length
    · rw [if_pos (fun _ _ => hl), if_pos hl,
        map_range_zip (one.add g) (fun c x => c.max ((c.add x).sub cat)) _ _ hl]
    · rw [if_neg hl, if_neg fun h => hl (h 0 (List.mem_range.mpr (by omega)))]
  · have hs := List.mem_range.mp hi
    have hfwd := concat_forward_eq { op, xs, g := some g, p, ctx := { assumptions := a, factor := f }, item := some i }
      tot htot
    simp only at hfwd
    by_cases hl : op.inputSizes.length ≤ xs.length
    · have hx : i < xs.length := by omega
      rw [hconcat] at hfwd
      have hml : ∀ e es, maxList (e :: es) = some (es.foldl Exp.max e) := fun _ _ => rfl
      simp [eval, holds, Env.str, htr, eval_concatSlice _ g, hslice, Env.itemRead, Env.currentItem, nth, need, hx, hl,
        hfwd, hcat, hml]
    · rw [if_neg hl] at hfwd
      by_cases hx : i < xs.length
      · simp [eval, holds, Env.str, htr, eval_concatSlice _ g, hslice, Env.itemRead, Env.currentItem, nth, need, hx, hl,
          hfwd]
      · simp [eval, holds, Env.str, htr, eval_concatSlice _ g, hslice, Env.itemRead, Env.currentItem, nth, need, hx, hl,
          toString]

/-- `concat` (the generated forward, or delta with absent parts, through `forwardPrim_concat_run` /
    `delta_concat_run`): claims.CONCAT_FORWARD. `hid`: the concatenation's mean square times N^total is at most
    K Σ_i n_i ms_i (the identity ms · Σ n_i = Σ n_i ms_i with Σ n_i ≥ N^total). `htot`: the rule's total (the largest
    part's size, `dominantInputSize`). -/
theorem concat_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (parts : List (Option Exp)) (tot : Exp)
    (htot : dominantInputSize op = pure tot) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (concat op parts).run s = .ok (ts, s')) (qy : ℝ → ℝ) (qs : List ((ℝ → ℝ) × (ℝ → ℝ)))
    (hparts : List.Forall₂ (ConcatPart A r) (parts.zip op.inputSizes) qs) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N * N ^ val A r tot ≤ K * (qs.map fun qn => qn.2 N * qn.1 N).sum) :
    UpperSum A r qy ts := by
  rw [concat_run op parts tot htot s] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj h)
  obtain ⟨C, hC0, hC⟩ := concat_parts_le _ _ hparts
  refine ⟨max K 0 * C, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hT : 0 < N ^ val A r tot := Real.rpow_pos_of_pos hN0 _
  have hsum : ((((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)).map
        fun p => concatTerm p.1 p.2 tot).map fun t => N ^ (2 * val A r t)).sum * N ^ val A r tot
      = (((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)).map
          fun p => N ^ (2 * val A r p.1 + val A r p.2)).sum := by
    rw [List.map_map, ← List.sum_map_mul_right]
    congr 1
    apply List.map_congr_left
    intro p _
    simp only [Function.comp, concatTerm, val_add, val_one, val_smul]
    rw [← Real.rpow_add hN0]
    congr 1
    push_cast
    ring
  have hS0 := upperSum_nonneg_sum (A := A) (r := r) N hN
    ((((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)).map
        fun p => concatTerm p.1 p.2 tot))
  have hq0 := concat_parts_nonneg _ _ hparts N hN
  have key : qy N * N ^ val A r tot ≤ (max K 0 * C * ((((parts.zip op.inputSizes).filterMap
      fun (part, size) => part.map fun x => (x, size)).map fun p => concatTerm p.1 p.2 tot).map
        fun t => N ^ (2 * val A r t)).sum) * N ^ val A r tot := by
    rw [mul_assoc, hsum]
    calc qy N * N ^ val A r tot ≤ K * (qs.map fun qn => qn.2 N * qn.1 N).sum := hid N hN
      _ ≤ max K 0 * (qs.map fun qn => qn.2 N * qn.1 N).sum := mul_le_mul_of_nonneg_right (le_max_left _ _) hq0
      _ ≤ max K 0 * (C * _) := mul_le_mul_of_nonneg_left (hC N hN) (le_max_right _ _)
      _ = _ := by ring
  exact le_of_mul_le_mul_right key hT

end TensorEngine.Rules
