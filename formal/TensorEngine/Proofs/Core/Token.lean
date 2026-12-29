/- Structural certificate for a token-local suffix, and its compositional
   interpretation in the real-valued term evaluator. -/
import Mathlib.Data.List.Induction
import TensorEngine.Core.Token
import TensorEngine.Proofs.Core.TermEval

namespace TensorEngine.Core.Token

open Term

private theorem once_iff (p : String) (ps : List String) : once p ps = true ↔ ps.count p = 1 := by
  induction ps with
  | nil => simp [once]
  | cons x xs ih =>
    by_cases h : p = x
    · subst x; simp [once, List.count_eq_zero]
    · simp [once, h, ih, Ne.symm h]

private theorem table_count {size : ℕ} (hs : 0 < size) (ps : List String) (p : String) :
    ((table size ps).getD (bucket size p) []).count p = ps.count p := by
  have hb : bucket size p < size := Nat.mod_lt _ hs
  have key (xs : List String) : (table size xs).size = size := by
    unfold table
    induction xs using List.reverseRecOn <;> simp_all
  induction ps using List.reverseRecOn with
  | nil => simp [table, hb]
  | append_singleton ps z ih =>
    have hp : bucket size p < (table size ps).size := by rw [key]; exact hb
    have e : table size (ps ++ [z]) =
        (table size ps).modify (bucket size z) (z :: ·) := by simp [table]
    rw [e, List.count_append]
    simp only [Array.getD_eq_getD_getElem?, Array.getElem?_modify, Array.getElem?_eq_getElem hp] at ih ⊢
    by_cases he : z = p
    · subst z; simpa using ih
    split <;> simp [he, ih] at *

private theorem tail_ok {ops : List Op} (h : (suffixes ops).headD true = true) :
    ∀ o ∈ ops, localOp o = true := by
  induction ops with
  | nil => simp
  | cons x xs ih =>
    have ht : (suffixes xs).headD true = true ∧ localOp x = true := by
      simpa [suffixes] using h
    exact List.forall_mem_cons.mpr ⟨ht.2, ih ht.1⟩

private theorem suffix_ok {ops : List Op} {j : ℕ} (h : (suffixes ops)[j]? = some true) :
    ∀ o ∈ ops.drop j, localOp o = true := by
  induction ops generalizing j with
  | nil => simp [suffixes] at h
  | cons x xs ih =>
    cases j with
    | zero => exact tail_ok (by simpa [suffixes] using h)
    | succ j => simpa using ih (j := j) (by simpa [suffixes] using h)

/-- The single-use count, all loss laws, and the complete suffix on the
    graph in execution order. No dependence on tensor names being hashes. -/
theorem flags_sound {ops : List Op} {j : ℕ} {o : Op} {p : String}
    (h : (flags ops)[j]? = some true) (ho : ops[j]? = some o) (hp : o.param = some p) :
    (ops.filterMap (·.param)).count p = 1 ∧
    (∃ g ∈ ops, g.loss = true) ∧ (∀ g ∈ ops, boundary g = true) ∧
    ∀ g ∈ ops.drop j, localOp g = true := by
  unfold flags at h
  split at h
  · rename_i hg
    simp only [Bool.and_eq_true, List.all_eq_true, List.any_eq_true] at hg
    rw [List.getElem?_map] at h
    obtain ⟨⟨a,b⟩, hz, he⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨ha, hb⟩ := List.getElem?_zip_eq_some.mp hz
    have hsame : a = o := Option.some.inj (ha.symm.trans ho)
    subst a
    simp only [hp, Option.any_some, Bool.and_eq_true, once_iff, table_count (Nat.succ_pos _)] at he
    exact ⟨he.2, hg.2, hg.1, suffix_ok (hb.trans (congrArg some he.1))⟩
  · simp at h

abbrev Slot := ℕ × ℕ
abbrev Values := String → List ℕ → ℝ

def Here (q : Slot) (a b : Values) : Prop :=
  ∀ s is, a s (q.1 :: q.2 :: is) = b s (q.1 :: q.2 :: is)

noncomputable def bindInputs (o : Op) (e : Env ℝ) (a : Values) : Env ℝ :=
  {e with input := fun i xs => ((o.ins[i]?).map (a · xs)).getD 0}

noncomputable def apply (o : Op) (e : Env ℝ) (a : Values) : List ℕ → ℝ := fun xs =>
  match decode o.wire with
  | none => 0
  | some t => t.eval (bindInputs o e a) (Coord.put (fun _ => 0) (t.labelsOf t.term.root) xs)

noncomputable def run (env : Op → Env ℝ) (ops : List Op) (a : Values) : Values :=
  ops.foldl (fun v o => Function.update v o.out (apply o (env o) v)) a

private theorem boxMax_congr (ext : ℕ → ℕ) (ls : List ℕ) {f g : Tensor ℝ} (c : Coord)
    (h : ∀ d : Coord, (∀ l, l ∉ ls → d l = c l) → f d = g d) :
    boxMax ext ls f c = boxMax ext ls g c := by
  induction ls generalizing c with
  | nil => exact h c (by simp)
  | cons l ls ih =>
    rw [boxMax, boxMax]
    have he (k : ℕ) : boxMax ext ls f (c.set l k) = boxMax ext ls g (c.set l k) := by
      apply ih
      intro d hd
      apply h d
      intro j hj
      simp only [List.mem_cons, not_or] at hj
      rw [hd j hj.2, Coord.set_ne _ _ hj.1]
    simp_rw [he]

private theorem headPair {b p : ℕ} {ls : List ℕ} (h : atRow b p ls = true) :
    ∃ ys, ls = b :: p :: ys := by
  rcases ls with _|⟨l,_|⟨m,ms⟩⟩ <;> simp [atRow] at h
  simp [h]

/-- All indices other than the two token coordinates are genuinely
    feature labels. In particular no reduction can hide another position. -/
theorem layout_sound {t : Valued} (h : pointwise t = true) :
    ∃ b p ys, t.labelsOf t.term.root = b :: p :: ys ∧
      (labelOf t.term b).sort = .batch ∧ (labelOf t.term p).sort = .position ∧
      ∀ l < t.term.labels.size, l ≠ b → l ≠ p → (labelOf t.term l).sort = .feature := by
  unfold pointwise at h
  split at h <;> try contradiction
  rename_i b p ys hl
  simp only [Bool.and_eq_true, layout, List.all_eq_true, List.mem_range, Bool.or_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨hb,hp⟩,ha⟩,_⟩,_⟩ := h
  refine ⟨b, p, ys, hl, ?_, ?_, ?_⟩
  · cases e : (labelOf t.term b).sort <;> rw [e] at hb <;> first | rfl | contradiction
  · cases e : (labelOf t.term p).sort <;> rw [e] at hp <;> first | rfl | contradiction
  · intro l hlt h1 h2
    have hh := (ha l hlt).resolve_left (by simp [h1,h2])
    cases e : (labelOf t.term l).sort <;> rw [e] at hh <;> first | rfl | contradiction

private theorem local_value {t : Valued} {q : Slot} {b p : ℕ} (o : Op) (e : Env ℝ)
    {a a' : Values} (ha : Here q a a')
    (hc : ∀ n < t.term.nodes.size, (∀ m ∈ (t.nd n).refs, m < n) ∧ keeps b p (t.nd n) = true)
    {n : ℕ} (hn : n < t.term.nodes.size) (c : Coord) (hb : c b = q.1) (hp : c p = q.2) :
    t.v (bindInputs o e a) n c = t.v (bindInputs o e a') n c := by
  have fix (d : Env ℝ) {j : ℕ} (hj : j < t.term.nodes.size) : t.v d j = t.step d (t.v d) j :=
    build_eq _ _ _ (fun k hk _ _ h => t.step_congr d k fun u hu =>
      h u ((hc k hk).1 u (Valued.refs_of_operands hu))) hj
  induction n using Nat.strong_induction_on generalizing c with
  | h n ih =>
    have hx := (hc n hn).2
    have hr := (hc n hn).1
    rw [fix _ hn, fix _ hn]
    cases he : t.nd n <;> rw [he] at hx hr <;> simp only [keeps, Node.refs, Node.operands] at hx hr <;> try contradiction
    case input i ls =>
      obtain ⟨ys,rfl⟩ := headPair hx
      simp only [Valued.step, he, bindInputs, List.map_cons, hb, hp]
      cases o.ins[i]? <;> simp [ha _]
    case leaf => simp [Valued.step, he, bindInputs]
    case draw => simp [Valued.step, he, bindInputs]
    case ein ls args =>
      obtain ⟨ys, rfl⟩ := headPair hx
      have hbs : b ∉ t.summed (b :: p :: ys) args := by simp [Valued.mem_summed]
      have hps : p ∉ t.summed (b :: p :: ys) args := by simp [Valued.mem_summed]
      simp only [Valued.step, he]
      refine boxSum_congr _ _ _ fun d hd _ => congrArg prodList (List.map_congr_left fun j hj => ?_)
      exact ih j (hr j hj) ((hr j hj).trans hn) d ((hd b hbs).trans hb) ((hd p hps).trans hp)
    case co ls f args =>
      have hm : args.map (fun j => t.v (bindInputs o e a) j c) =
          args.map (fun j => t.v (bindInputs o e a') j c) :=
        List.map_congr_left fun j hj => ih j (hr j hj) ((hr j hj).trans hn) c hb hp
      simp only [Valued.step, he]
      cases hfn : Fn.ofName f <;> simp only [hm]
    case red ls ds j sum =>
      simp only [Bool.and_eq_true, Bool.not_eq_true', ← Bool.not_eq_true, List.contains_iff_mem] at hx
      have heq : ∀ d : Coord, (∀ l, l ∉ ds → d l = c l) →
          t.v (bindInputs o e a) j d = t.v (bindInputs o e a') j d := by
        intro d hd
        have hj := hr j (List.mem_singleton_self _)
        exact ih j hj (hj.trans hn) d ((hd b hx.1.2).trans hb) ((hd p hx.2).trans hp)
      have hs := boxSum_congr e.ext ds c (fun d hd _ => heq d hd)
      have hm := boxMax_congr e.ext ds c heq
      simp only [Valued.step, he, bindInputs] at hs hm ⊢
      cases t.val n <;> try rfl
      case how w => cases w <;> simp only [hs, hm]

/-- All values at the selected token agree even when every other token
    changes. This checks locality of the evaluator, not of a role label. -/
theorem apply_here {o : Op} (h : localOp o = true) {q : Slot} {a a' : Values}
    (ha : Here q a a') (e : Env ℝ) (xs : List ℕ) :
    apply o e a (q.1 :: q.2 :: xs) = apply o e a' (q.1 :: q.2 :: xs) := by
  obtain ⟨t, ht, h⟩ := (Option.any_eq_true _ _).mp h
  unfold pointwise at h
  split at h <;> try contradiction
  rename_i b p ys hl
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
  have hn := h.1.2
  have nd := (h.2 _ hn).1.2
  rw [hl, List.nodup_cons, List.nodup_cons] at nd
  simp only [apply, ht]
  apply local_value (b := b) (p := p) o e ha (fun i hi => ⟨(h.2 i hi).1.1.2, (h.2 i hi).2⟩) hn
  · rw [hl, Coord.put, Coord.put, Coord.put_not_mem _ (by simp_all : b ∉ ys)]
    simp [Coord.set_ne _ _ (show b ≠ p by simp_all)]
  · rw [hl, Coord.put, Coord.put, Coord.put_not_mem _ nd.2.1, Coord.set_same]; rfl

theorem run_here {ops : List Op} (ho : ∀ o ∈ ops, localOp o = true) {q : Slot} {a a' : Values}
    (ha : Here q a a') (env : Op → Env ℝ) : Here q (run env ops a) (run env ops a') := by
  induction ops generalizing a a' with
  | nil => exact ha
  | cons o ops ih =>
    refine ih (fun g hg => ho g (List.mem_cons_of_mem _ hg)) ?_
    intro s is
    by_cases h : s = o.out
    · subst s; simp only [Function.update_self]; exact apply_here (ho o (by simp)) ha _ _
    simp only [Function.update_of_ne h]
    exact ha _ _

end TensorEngine.Core.Token
