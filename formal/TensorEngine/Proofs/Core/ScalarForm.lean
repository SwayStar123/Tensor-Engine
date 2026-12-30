/- What a normalising form means: the program spells it, so a reported `.normalized` value is `c · x / sqrt (mean x² + ε)`
   (in exact arithmetic) with `c` fixed or a nonzero literal, not merely some product next to a reciprocal root. -/
import TensorEngine.Proofs.Core.ScalarTerm

namespace TensorEngine.Core.Scalar

/-- Node `t`'s first and second operands, as `transfer` reads them. -/
def arg0 (n : Node) (t : Nat) := n.args.getD 0 t
def arg1 (n : Node) (t : Nat) := n.args.getD 1 t

/-- How the program spells each normalising form (`Form`): through aliases, stops and folds, a square `sq x`, its mean
    over local nonempty axes (`rms`), plus a nonnegative literal, its reciprocal root, and `x` times that root times
    fixed or nonzero literal factors. In exact arithmetic the last is `c · x / sqrt (mean x² + ε)`, `c ≠ 0`. -/
inductive Spells (ns : List Node) : Nat → Form → Prop
  | pass {t n f} : ns[t]? = some n → (n.op = .alias ∨ n.op = .stop ∨ (n.op = .fold ∧ arg0 n t ≠ arg1 n t) ∨
      (n.op = .cat ∧ n.args.drop 1 = [])) →
      Spells ns (arg0 n t) f → Spells ns t f
  | fixed {t n k} : ns[t]? = some n → n.op = .param k true → Spells ns t .fixed
  | const {t n q} : ns[t]? = some n → n.op = .const q → Spells ns t (.literal (q != 0) (decide (0 ≤ q)))
  | epsilon {t n} : ns[t]? = some n → n.op = .epsilon → Spells ns t (.literal true true)
  | square {t n} : ns[t]? = some n → n.op = .co "sq" → n.args.length = 1 → Spells ns t (.square (arg0 n t))
  | statistic {t n k how axes one g} {loc ne m : Bool} : ns[t]? = some n → n.op = .red how axes loc one g ne →
      (how = "mean" ∨ how = "sum") → Spells ns (arg0 n t) (.square k) →
      (m = true → how = "mean" ∧ loc = true ∧ ne = true) → Spells ns t (.statistic k m)
  | shifted {t n k m nz f} {sub : Bool} : ns[t]? = some n → n.op = .co (if sub then "sub" else "add") →
      Spells ns (arg0 n t) (.statistic k m) → Spells ns (arg1 n t) (.literal nz true) →
      Spells ns t (.shifted k (m && !sub) f)
  | inverse {t n k m f} : ns[t]? = some n → n.op = .co "rsqrt" → Spells ns (arg0 n t) (.shifted k m f) →
      Spells ns t (.inverse k m)
  | root {t n a b} : ns[t]? = some n → n.op = .co "mul" →
      (a = arg0 n t ∧ b = arg1 n t ∨ a = arg1 n t ∧ b = arg0 n t) → Spells ns b (.inverse a true) →
      Spells ns t .normalized
  | scaled {t n a b f} : ns[t]? = some n → n.op = .co "mul" →
      (a = arg0 n t ∧ b = arg1 n t ∨ a = arg1 n t ∧ b = arg0 n t) → Spells ns a .normalized →
      (f = .fixed ∨ ∃ nn, f = .literal true nn) → Spells ns b f → Spells ns t .normalized

/-- The forms with a spelling; a selection's and `other` carry none. -/
def Spelled (ns : List Node) (t : Nat) : Form → Prop
  | .other | .selector _ | .selected _ => True
  | f => Spells ns t f

theorem Spells.extend {ns : List Node} {t f} (h : Spells ns t f) (r : List Node) : Spells (ns ++ r) t f := by
  have get : ∀ {t n}, ns[t]? = some n → (ns ++ r)[t]? = some n := fun e => by
    rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp e).1]
    exact e
  induction h with
  | pass e o _ ih => exact .pass (get e) o ih
  | fixed e o => exact .fixed (get e) o
  | const e o => exact .const (get e) o
  | epsilon e o => exact .epsilon (get e) o
  | square e o l => exact .square (get e) o l
  | statistic e o how _ m ih => exact .statistic (get e) o how ih m
  | shifted e o _ _ ih ih' => exact .shifted (get e) o ih ih'
  | inverse e o _ ih => exact .inverse (get e) o ih
  | root e o ab _ ih => exact .root (get e) o ab ih
  | scaled e o ab _ f _ ih ih' => exact .scaled (get e) o ab ih f ih'

section
variable {env : Env} {st : Array Fact} {ns : List Node} {n : Node}

private theorem spells_of (old : ∀ a f, (atNode st a).form = f → Spelled ns a f) {a f}
    (e : (atNode st a).form = f) (h : match f with | .other | .selector _ | .selected _ => False | _ => True) :
    Spells ns a f := by
  have s := old a f e
  cases f <;> first | exact s | exact h.elim

theorem transfer_spelled (get : ns[st.size]? = some n)
    (old : ∀ a f, (atNode st a).form = f → Spelled ns a f) :
    Spelled ns st.size (transfer env st n).form := by
  have pass : ∀ f, (n.op = .alias ∨ n.op = .stop ∨ (n.op = .fold ∧ arg0 n st.size ≠ arg1 n st.size) ∨
      (n.op = .cat ∧ n.args.drop 1 = [])) →
      (atNode st (arg0 n st.size)).form = f → Spelled ns st.size f := by
    intro f o e
    have s := old _ f e
    cases f <;> first | trivial | exact .pass get o s
  obtain ⟨op, args⟩ := n
  cases op with
  | param k fixed =>
    cases fixed
    · simp [transfer, Spelled]
    · simp only [transfer]
      exact .fixed get rfl
  | const q => exact .const get rfl
  | epsilon => exact .epsilon get rfl
  | «alias» => exact pass _ (.inl rfl) rfl
  | stop => exact pass _ (.inr (.inl rfl)) rfl
  | fold =>
    simp only [transfer]
    split
    · trivial
    · rename_i ne
      exact pass _ (.inr (.inr (.inl ⟨rfl, by simpa [arg0, arg1] using ne⟩))) rfl
  | co fn =>
    by_cases hw : fn = "where"
    · subst hw
      trivial
    have shifted : ∀ sub : Bool, fn = (if sub then "sub" else "add") →
        Spelled ns st.size (add (atNode st (arg0 ⟨.co fn, args⟩ st.size))
          (atNode st (arg1 ⟨.co fn, args⟩ st.size)) sub).form := by
      intro sub hf
      simp only [add]
      split
      · rename_i k m nz ex ey
        exact .shifted (sub := sub) get (by rw [hf]) (spells_of old ex trivial) (spells_of old ey trivial)
      · trivial
    by_cases ha : fn = "add"
    · have h := shifted false ha
      subst ha
      exact h
    by_cases hs : fn = "sub"
    · have h := shifted true hs
      subst hs
      exact h
    by_cases hm : fn = "mul"
    · subst hm
      show Spelled ns st.size (product (arg0 ⟨.co "mul", args⟩ st.size) (arg1 ⟨.co "mul", args⟩ st.size)
        (atNode st (arg0 ⟨.co "mul", args⟩ st.size)) (atNode st (arg1 ⟨.co "mul", args⟩ st.size))).form
      simp only [product]
      split
      · trivial
      · trivial
      · split
        · rename_i k ey _ h
          simp only [Bool.and_eq_true, beq_iff_eq] at h
          rw [h.1] at ey
          exact .root get rfl (.inl ⟨rfl, rfl⟩) (spells_of old ey trivial)
        · trivial
      · split
        · rename_i k ex _ _ h
          simp only [Bool.and_eq_true, beq_iff_eq] at h
          rw [h.1] at ex
          exact .root get rfl (.inr ⟨rfl, rfl⟩) (spells_of old ex trivial)
        · trivial
      · rename_i ex ey
        exact .scaled get rfl (.inl ⟨rfl, rfl⟩) (spells_of old ex trivial) (.inl rfl) (spells_of old ey trivial)
      · rename_i ex ey
        exact .scaled get rfl (.inr ⟨rfl, rfl⟩) (spells_of old ey trivial) (.inl rfl) (spells_of old ex trivial)
      · rename_i nn ex ey
        exact .scaled get rfl (.inl ⟨rfl, rfl⟩) (spells_of old ex trivial) (.inr ⟨nn, rfl⟩)
          (spells_of old ey trivial)
      · rename_i nn ex ey
        exact .scaled get rfl (.inr ⟨rfl, rfl⟩) (spells_of old ey trivial) (.inr ⟨nn, rfl⟩)
          (spells_of old ex trivial)
      · trivial
    by_cases hd : fn = "div"
    · subst hd
      trivial
    by_cases hr : fn = "rsqrt"
    · subst hr
      simp only [transfer, reciprocalRoot]
      split
      · rename_i k m f e
        exact .inverse get rfl (spells_of old e trivial)
      · trivial
    have generic : transfer env st ⟨.co fn, args⟩ = if args.length == 1 then unary fn (arg0 ⟨.co fn, args⟩ st.size)
        (atNode st (arg0 ⟨.co fn, args⟩ st.size)) else { top with dominated := (atNode st (arg0 ⟨.co fn, args⟩ st.size)).dominated || (atNode st (arg1 ⟨.co fn, args⟩ st.size)).dominated } := by
      simp [transfer, arg0, arg1]
    rw [generic]
    split
    · simp only [unary]
      split
      · rename_i len sq
        simp only [beq_iff_eq] at sq len
        subst sq
        exact .square get rfl len
      · trivial
    · trivial
  | red how axes loc one g ne =>
    simp only [transfer]
    have stat : ∀ (mean l : Bool) row, (how = "mean" ∨ how = "sum") → ((mean && l) = true → how = "mean" ∧ loc = true ∧ ne = true) →
        Spelled ns st.size (reduce (atNode st) (arg0 ⟨.red how axes loc one g ne, args⟩ st.size) axes mean l g row).form := by
      intro mean l row hw hm
      simp only [reduce]
      split
      · rename_i k e
        exact .statistic get rfl hw (spells_of old e trivial) hm
      · trivial
    split
    · rename_i h
      simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
      exact stat _ _ _ h.2 (fun m => by simp_all)
    · split
      · rename_i h
        exact stat false false none (by simpa using h) (by simp)
      · trivial
  | ein =>
    simp only [transfer]
    trivial
  | cat =>
    simp only [transfer]
    cases h : List.drop 1 args with
    | nil => exact pass _ (.inr (.inr (.inr ⟨rfl, h⟩))) rfl
    | cons k rest =>
      simp only [List.foldl_cons]
      have keep : ∀ (l : List Nat) (acc : Fact), acc.form = .other →
          (l.foldl (fun acc k => cat acc (atNode st k)) acc).form = .other := by
        intro l
        induction l with
        | nil => exact fun _ h => h
        | cons x xs ih => exact fun _ _ => ih _ rfl
      rw [keep rest _ rfl]
      trivial
  | _ => simp [transfer, Spelled, normFloor, combine, top]
end

/-- Every form `facts` assigns is spelled by the program. -/
theorem facts_spelled (env : Env) (ns : List Node) : ∀ i f, (atNode (facts env ns) i).form = f → Spelled ns i f := by
  induction ns using List.reverseRecOn with
  | nil =>
    intro i f e
    subst e
    simp [facts, atNode, top, Spelled]
  | append_singleton ns n ih =>
    have push : facts env (ns ++ [n]) = (facts env ns).push (transfer env (facts env ns) n) := by
      simp [facts, List.foldl_append]
    intro i f e
    rw [push, atNode, Array.getElem?_push] at e
    split at e
    · rename_i hi
      subst hi
      have get : (ns ++ [n])[(facts env ns).size]? = some n := by simp [facts_size]
      have old : ∀ a f, (atNode (facts env ns) a).form = f → Spelled (ns ++ [n]) a f := fun a f e' => by
        have s := ih a f e'
        cases f <;> first | trivial | exact Spells.extend s [n]
      subst e
      exact transfer_spelled get old
    · cases hl : (facts env ns)[i]? with
      | none =>
        subst e
        simp [hl, top, Spelled]
      | some x =>
        have s := ih i f (by simpa [atNode, hl] using e)
        cases f <;> first | trivial | exact Spells.extend s [n]

end TensorEngine.Core.Scalar
