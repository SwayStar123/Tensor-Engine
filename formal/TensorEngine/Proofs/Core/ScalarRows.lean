/- Reply guarantees, including the cut selected by the size evidence and the
   endpoint at which dependence is reported. -/
import Mathlib.Data.List.Induction
import Mathlib.Analysis.SpecialFunctions.Exp
import TensorEngine.Core.ScalarRows
import TensorEngine.Proofs.Core.ScalarKeys
import TensorEngine.Proofs.Core.Term

namespace TensorEngine.Core.Scalar

private theorem mark_many (xs : List Nat) (a : Array Bool) (i : Nat)
    (h : marked a i ∨ i ∈ xs) :
    marked (xs.foldl (fun b j => b.setIfInBounds j true) a) i := by
  induction xs generalizing a with
  | nil => simpa using h
  | cons j xs ih =>
    simp only [List.mem_cons] at h
    apply ih
    by_cases eq : j = i
    · left
      simp [marked, Array.getElem?_setIfInBounds,eq]
      split <;> rfl
    · simp [marked,eq]
      simp [marked,Ne.symm eq] at h
      exact h

def Local (ns : List Node) (s : Nat) (P : Nat → Prop) :=
  ∀ l n r, ns = l ++ n :: r → s ∉ sourceSlots n →
    (∀ i ∈ n.args, P i) → P l.length

def Ordered (ns : List Node) :=
  ∀ l n r, ns = l ++ n :: r → ∀ i ∈ n.args, i < l.length

private theorem trace_sound {ns : List Node} {s base cut} {P : Nat → Prop}
    (law : Local ns s P) (ord : Ordered ns) (constant : ∀ i, cut = some i → P i)
    (seed : Array Bool) (miss : marked (traceRow base cut ns seed) (base+s) = false) :
    ∀ i < ns.length, marked seed i → P i := by
  induction ns using List.reverseRecOn generalizing seed with
  | nil => simp
  | append_singleton pre n ih =>
    let edges := n.args ++ (sourceSlots n).map (base + ·)
    let next := if marked seed pre.length && cut != some pre.length then
      edges.foldl (fun a j => a.setIfInBounds j true) seed else seed
    have old : marked (traceRow base cut pre next) (base+s) = false := by
      simp only [traceRow,List.zipIdx_append,List.foldr_append,List.zipIdx_cons,List.zipIdx_nil,List.foldr_cons,List.foldr_nil,Nat.zero_add] at miss
      exact miss
    have earlier := ih (fun l a r eq => law l a (r ++ [n]) (by simp [eq]))
      (fun l a r eq => ord l a (r ++ [n]) (by simp [eq])) next old
    intro i hi seen
    simp only [List.length_append,List.length_singleton] at hi
    by_cases last : i = pre.length
    · subst i
      by_cases endAt : cut = some pre.length
      · exact constant _ endAt
      have fired : next = edges.foldl (fun a j => a.setIfInBounds j true) seed := by
        simp [next,seen,endAt]
      apply law pre n [] rfl
      · intro uses
        have m : marked next (base+s) := by
          rw [fired]
          exact mark_many _ _ _ (Or.inr (List.mem_append_right _ (List.mem_map_of_mem uses)))
        have retain : ∀ (ls : List Node) (st : Array Bool), marked st (base+s) →
            marked (traceRow base cut ls st) (base+s) := by
          intro ls st
          unfold traceRow
          induction ls.zipIdx generalizing st with
          | nil => exact id
          | cons x xs more =>
            intro init
            simp only [List.foldr_cons]
            split
            · exact mark_many _ _ _ (Or.inl (more st init))
            exact more st init
        have bad := retain pre next m
        rw [old] at bad
        contradiction
      intro j hj
      apply earlier j (ord pre n [] rfl _ hj)
      rw [fired]
      exact mark_many _ _ _ (Or.inr (List.mem_append_left _ hj))
    · apply earlier i (by omega)
      unfold next
      split
      · exact mark_many _ _ _ (Or.inl seen)
      exact seen

theorem rowSlots_sound {p : Program} {s root cut} {P : Nat → Prop}
    (law : Local p.nodes s P) (ord : Ordered p.nodes) (constant : ∀ i, cut = some i → P i)
    (valid : root < p.nodes.length) (slot : s ≤ p.arity) (miss : marked (rowSlots p root cut) s = false) :
    P root := by
  have hs : s < p.arity+1 := by omega
  simp [rowSlots,marked,hs] at miss
  apply trace_sound (base := p.nodes.length) law ord constant _ miss root valid
  simp [marked,show root < p.nodes.length + p.arity + 1 by omega]

/-- Fixed labelled extents and producer insertions at a fold's initial
    state. Each entry is aligned with the read's input axis by the codec. -/
structure Sizes.Valid (e : Sizes) (size : Nat → Nat) : Prop where
  fixed : ∀ a n, (a,n) ∈ e.fixed → size a = n
  initial : ∀ a ∈ e.starts, a.step = a.state → a.slot ∉ e.states → size a.axis = a.extent

/-- A row's actual arithmetic links. The label tests concern the nodes
    used in the subtraction and division, not a separately supplied row. -/
def Shared (p : Program) (i k : Nat) :=
  ∃ ls, p.labels[i]? = some ls ∧ k ∉ ls

structure RowLinks (p : Program) (r : RowSite) (e d m total : Nat) : Prop where
  quotient : p.nodes.toArray[r.weight]? = some ⟨.co "div",[e,d]⟩
  numerator : exponential p.nodes.toArray e = some (r.scores,m)
  shift : Shared p m r.axis
  denominator : Shared p d r.axis
  sum : ∃ localOnly one, p.nodes.toArray[total]? =
    some ⟨.red "sum" [r.axis] localOnly one 1 true,[e]⟩
  extra : if r.sink then ∃ b s, p.nodes.toArray[d]? = some ⟨.co "add",[total,b]⟩ ∧
    exponential p.nodes.toArray b = some (s,m)
    else d = total

private theorem shared_of_read {p : Program} {i k n}
    (h : (readNodes p.nodes.toArray p.labels)[i]? = some n) (absent : k ∉ n.labels) :
    Shared p i k := by
  obtain ⟨⟨a,ls⟩,pair,rfl⟩ := Option.map_eq_some_iff.mp (Array.getElem?_map ▸ h)
  refine ⟨ls,(Array.getElem?_zip_eq_some.mp pair).2,?_⟩
  have eq : (asRead a ls).labels = ls := by unfold asRead; split <;> rfl
  exact eq ▸ absent

private theorem read_at {ns : Array Node} {ls : Array (List Nat)} {i : Nat} {a}
    (aligned : ls.size = ns.size) (h : ns[i]? = some a) :
    ∃ l, (readNodes ns ls)[i]? = some (asRead a l) := by
  have bound : i < ls.size := aligned.symm ▸ (Array.getElem?_eq_some_iff.mp h).choose
  refine ⟨ls[i],?_⟩
  rw [readNodes,Array.getElem?_map]
  exact Option.map_eq_some_iff.mpr ⟨(a,ls[i]),Array.getElem?_zip_eq_some.mpr
    ⟨h,Array.getElem?_eq_getElem bound⟩,rfl⟩

private theorem normalizer_args {ns : Array Node} {ls : Array (List Nat)} {w e d s m r}
    (aligned : ls.size = ns.size)
    (div : ns[w]? = some ⟨.co "div",[e,d]⟩)
    (num : exponential ns e = some (s,m))
    (ok : (readNodes ns ls)[w]?.bind (Term.normalizer ⟨#[],readNodes ns ls,w,[]⟩) = some r) :
    r.logits = s ∧
    (∃ z, (readNodes ns ls)[r.total]? = some (.red z [r.axis] e true)) ∧
    (if r.extra then ∃ u v, (readNodes ns ls)[d]? = some (.co u "add" [r.total,v]) else d = r.total) := by
  obtain ⟨l,hw⟩ := read_at aligned div
  rw [hw,Option.bind_some] at ok
  have hd : asRead ⟨.co "div",[e,d]⟩ l = .co l "div" [e,d] := rfl
  rw [hd] at ok
  obtain ⟨_,_,_,_,_,_,eq,_,_,total,extra⟩ := Term.normalizer_spec ok
  cases eq
  have lookup {i n} (h : Term.node ⟨#[],readNodes ns ls,w,[]⟩ i = n)
      (ne : n ≠ .opaque [] []) : (readNodes ns ls)[i]? = some n := by
    simp only [Term.node,Array.getD_eq_getD_getElem?] at h
    cases t : (readNodes ns ls)[i]? <;> simp [t] at h
    · exact (ne h.symm).elim
    rw [h]
  refine ⟨?_,⟨_,lookup total (by simp)⟩,?_⟩
  · simp only [exponential,Option.bind_eq_bind,Option.bind_eq_some_iff] at num
    obtain ⟨_,ha,num⟩ := num
    split at num <;> try contradiction
    simp only [Option.bind_eq_some_iff] at num
    obtain ⟨_,hs,num⟩ := num
    split at num <;> try contradiction
    cases num
    obtain ⟨le,he⟩ := read_at aligned ha
    obtain ⟨la,ha'⟩ := read_at aligned hs
    simp only [Term.normalizer,Term.node,Array.getD_eq_getD_getElem?,he,ha',
      Option.getD_some,asRead,bind,Option.bind,pure,Pure.pure] at ok
    repeat' first | contradiction | split at ok | (cases ok; rfl)
  · split at extra
    · rename_i h
      obtain ⟨u,v,b,y,add,_⟩ := extra
      rw [ite_eq_left h]
      exact ⟨u,v,lookup add (by simp)⟩
    · rename_i h
      rwa [ite_eq_right h]

private theorem pattern_of_row {p : Program} {r : RowSite}
    (aligned : p.labels.size = p.nodes.toArray.size)
    (ok : rowAt p.nodes.toArray (readNodes p.nodes.toArray p.labels) r.weight =
      some (r.scores,r.axis,r.sink)) :
    ∃ e d m total, RowLinks p r e d m total := by
  rcases r with ⟨i,s,k,b⟩
  simp only [rowAt,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
  obtain ⟨n,hn,ok⟩ := ok
  split at ok <;> try contradiction
  rename_i e d
  simp only [Option.bind_eq_some_iff] at ok
  obtain ⟨read,hr,site,hs,⟨a,m⟩,ha,ok⟩ := ok
  simp only at ok
  obtain ⟨shift,hshift,den,hden,_,shared,ok⟩ := ok
  obtain ⟨es,⟨_,ht⟩,extra⟩ := normalizer_args aligned hn ha (Option.bind_eq_some_iff.mpr ⟨read,hr,hs⟩)
  have labels : site.axis ∉ shift.labels ∧ site.axis ∉ den.labels := by
    by_contra bad
    simp [guard,bad] at shared
  let Extra : Prop := if site.extra then ∃ u v, p.nodes.toArray[d]? = some ⟨.co "add",[site.total,u]⟩ ∧
        exponential p.nodes.toArray u = some (v,m) else d = site.total
  have finish (red : Node) (hred : p.nodes.toArray[site.total]? = some red)
      (isSum : ∃ ax lo one args, red = ⟨.red "sum" ax lo one 1 true,args⟩)
      (output : (site.logits,site.axis,site.extra) = (s,k,b))
      (add : Extra) :
      ∃ e d m total, RowLinks p ⟨i,s,k,b⟩ e d m total := by
    cases output
    obtain ⟨ax,lo,one,args,rfl⟩ := isSum
    obtain ⟨_,ht'⟩ := read_at aligned hred
    rw [ht] at ht'
    rcases args with _ | ⟨a, _ | ⟨b,rest⟩⟩ <;> simp [asRead] at ht'
    obtain ⟨_,rfl,rfl⟩ := ht'
    exact ⟨e,d,m,site.total,hn,es ▸ ha,shared_of_read hshift labels.1,
      shared_of_read hden labels.2,⟨_,_,hred⟩,add⟩
  have tailOf (mx : Nat)
      (endEq : (do
        let ⟨.red "sum" _ _ _ 1 true, _⟩ ← p.nodes.toArray[site.total]? | none
        let ⟨.red "max" [j] _ _ 1 true, [src]⟩ ← p.nodes.toArray[mx]? | none
        guard (j == site.axis && src == site.logits)
        pure (site.logits,site.axis,site.extra)) = some (s,k,b)) :
      Extra → ∃ e d m total, RowLinks p ⟨i,s,k,b⟩ e d m total := by
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff] at endEq
    obtain ⟨red,hred,eq⟩ := endEq
    split at eq <;> try contradiction
    simp only [Option.bind_eq_some_iff] at eq
    obtain ⟨_,_,eq⟩ := eq
    split at eq <;> try contradiction
    simp only [Option.bind_eq_some_iff] at eq
    obtain ⟨_,_,eq⟩ := eq
    exact finish _ hred ⟨_,_,_,_,rfl⟩ (Option.some.inj eq)
  split at ok
  · rename_i withSink
    rw [ite_eq_left withSink] at extra
    obtain ⟨u,v,add⟩ := extra
    simp only [Option.bind_eq_some_iff] at ok
    obtain ⟨n,hd,ok⟩ := ok
    split at ok <;> try contradiction
    simp only [Option.bind_eq_some_iff] at ok
    obtain ⟨⟨sink,sm⟩,hsm,ok⟩ := ok
    simp only at ok
    obtain ⟨_,_,ok⟩ := ok
    split at ok <;> simp only [Option.bind_none] at ok <;> try contradiction
    simp only [Option.bind_eq_some_iff] at ok
    obtain ⟨_,_,ok⟩ := ok
    split at ok <;> try contradiction
    simp only [Option.bind_eq_some_iff] at ok
    obtain ⟨_,g,mx,hm,ok⟩ := ok
    have same : sm = m := by by_contra ne; simp [guard,ne] at g
    obtain ⟨_,ha'⟩ := read_at aligned hd
    rw [add] at ha'
    simp [asRead] at ha'
    obtain ⟨_,rfl,rfl⟩ := ha'
    apply tailOf mx
    · simp only [Option.bind_eq_bind,Option.bind_eq_some_iff]
      exact ok
    unfold Extra
    rw [ite_eq_left withSink]
    exact ⟨_,sink,hd,same ▸ hsm⟩
  · rename_i without
    apply tailOf m ok
    unfold Extra
    rwa [ite_eq_right without] at extra ⊢

/-- One coordinate line of a tensor, with the other coordinates (including
    distinct rows) indexed by ρ. None represents a masked entry. -/
abbrev Line (ρ : Type) (n : Nat) := ρ → Fin n → Option ℝ

/-- Kernel laws only for the individual instructions. Missing labels
    broadcast, so the node's storage has no index along that axis. We
    consider defined divisions, as required by the engine's divisor guard. -/
structure RowRun (p : Program) (k n : Nat) (ρ : Type) where
  value : Nat → Line ρ n
  storage : Nat → ρ → Option (Fin n) → Option ℝ
  read : ∀ i ls, p.labels[i]? = some ls → ∀ u j,
    value i u j = storage i u (if k ∈ ls then some j else none)
  stop : ∀ i a, p.nodes.toArray[i]? = some ⟨.stop,[a]⟩ → value i = value a
  sub : ∀ i x y, p.nodes.toArray[i]? = some ⟨.co "sub",[x,y]⟩ → ∀ u j,
    value i u j = (value x u j).bind fun z => (value y u j).map (z - ·)
  exp : ∀ i a, p.nodes.toArray[i]? = some ⟨.co "exp",[a]⟩ → ∀ u j,
    value i u j = some ((value a u j).elim 0 Real.exp)
  sum : ∀ i a lo one, p.nodes.toArray[i]? = some ⟨.red "sum" [k] lo one 1 true,[a]⟩ → ∀ u j,
    value i u j = some (∑ l, (value a u l).getD 0)
  add : ∀ i x y, p.nodes.toArray[i]? = some ⟨.co "add",[x,y]⟩ → ∀ u j,
    value i u j = (value x u j).bind fun z => (value y u j).map (z + ·)
  div : ∀ i x y, p.nodes.toArray[i]? = some ⟨.co "div",[x,y]⟩ → ∀ u j,
    ∃ d : ℝ, value y u j = some d ∧ d ≠ 0 ∧ value i u j = (value x u j).map (· / d)

variable {p : Program} {k n : Nat} {ρ : Type}

/-- A masked logit contributes zero, including to a singleton denominator. -/
noncomputable def mass (x m : Option ℝ) : ℝ :=
  (x.bind fun z => m.map (z - ·)).elim 0 Real.exp

private theorem mass_nonneg (x m : Option ℝ) : 0 ≤ mass x m := by
  cases x <;> cases m <;> simp [mass, (Real.exp_pos _).le]

private theorem shifted_exp (v : RowRun p k n ρ) {e x m}
    (h : exponential p.nodes.toArray e = some (x,m)) (u : ρ) (j : Fin n) :
    v.value e u j = some (mass (v.value x u j) (v.value m u j)) := by
  simp only [exponential,Option.bind_eq_bind,Option.bind_eq_some_iff] at h
  obtain ⟨_,he,h⟩ := h
  split at h <;> try contradiction
  simp only [Option.bind_eq_some_iff] at h
  obtain ⟨_,hs,h⟩ := h
  split at h <;> try contradiction
  cases h
  rw [v.exp _ _ he,v.sub _ _ _ hs]
  have copy (t : Nat) : v.value (unstop p.nodes.toArray t) = v.value t := by
    unfold unstop
    split
    · exact (v.stop _ _ (by assumption)).symm
    rfl
  rw [copy]
  rfl

private theorem Shared.constant {i} (h : Shared p i k) (v : RowRun p k n ρ)
    (u : ρ) (a b : Fin n) : v.value i u a = v.value i u b := by
  obtain ⟨ls,hl,hk⟩ := h
  simp [v.read i ls hl,hk]

/-- Every coordinate uses the same program shift and denominator. The
    denominator sums exactly these shifted exponentials and the optional
    sink's, and every weight divides by it. -/
def RowFormula (r : RowSite) (n : Nat) (m d : Nat) (sink : Option Nat) : Prop :=
  sink.isSome = r.sink ∧ ∀ {ρ : Type} (v : RowRun p r.axis n ρ) (u : ρ) (j : Fin n),
    ∃ shift den : ℝ, 0 < den ∧
      den = (∑ a, mass (v.value r.scores u a) (some shift)) +
        sink.elim 0 (fun s => mass (v.value s u j) (some shift)) ∧
      ∀ a, v.value m u a = some shift ∧ v.value d u a = some den ∧
        v.value r.weight u a = some (mass (v.value r.scores u a) (some shift) / den)

private theorem formula_of_pattern {r : RowSite} {e d m total}
    (h : RowLinks p r e d m total) (n : Nat) :
    ∃ sink, RowFormula (p := p) r n m d sink := by
  obtain ⟨lo,one,sum⟩ := h.sum
  have addon : ∃ sink : Option Nat, sink.isSome = r.sink ∧
      ∀ {ρ : Type} (v : RowRun p r.axis n ρ) u j,
        v.value d u j = some ((v.value total u j).getD 0 +
          sink.elim 0 (fun s => mass (v.value s u j) (v.value m u j))) := by
    have extra := h.extra
    split at extra
    · rename_i has
      obtain ⟨b,s,hd,hs⟩ := extra
      refine ⟨some s,has.symm,?_⟩
      intro ρ v u j
      rw [v.add _ _ _ hd,v.sum _ _ _ _ sum,shifted_exp v hs]
      rfl
    · rename_i no
      refine ⟨none,(Bool.eq_false_iff.mpr no).symm,?_⟩
      intro ρ v u j
      simp [extra,v.sum _ _ _ _ sum]
  obtain ⟨sink,flag,add⟩ := addon
  refine ⟨sink,flag,?_⟩
  intro ρ v u j
  obtain ⟨den,hd,nz,_⟩ := v.div _ _ _ h.quotient u j
  have num (a : Fin n) : v.value e u a =
      some (mass (v.value r.scores u a) (v.value m u j)) := by
    rw [shifted_exp v h.numerator,h.shift.constant v u a j]
  have eq := add v u j
  rw [hd,v.sum _ _ _ _ sum] at eq
  simp only [num,Option.getD_some,Option.some.injEq] at eq
  cases hm : v.value m u j with
  | none =>
    have zero (x : Option ℝ) : mass x none = 0 := by cases x <;> rfl
    rw [hm] at eq
    cases sink <;> simp [zero] at eq <;> contradiction
  | some shift =>
    rw [hm] at eq
    have nn : 0 ≤ den := by
      rw [eq]
      apply add_nonneg (Finset.sum_nonneg fun _ _ => mass_nonneg _ _)
      cases sink
      · exact le_rfl
      exact mass_nonneg _ _
    refine ⟨shift,den,lt_of_le_of_ne nn (Ne.symm nz),eq,?_⟩
    intro a
    have same := (h.denominator.constant v u a j).trans hd
    refine ⟨(h.shift.constant v u a j).trans hm,same,?_⟩
    obtain ⟨b,hb,_,hval⟩ := v.div _ _ _ h.quotient u a
    obtain rfl := Option.some.inj (hb.symm.trans same)
    rw [hval,num,hm]
    rfl

/-- A successful row match supplies *both* the instruction links and the
    formula for their values, at the same indices. -/
theorem rowAt_sound {r : RowSite} (aligned : p.labels.size = p.nodes.toArray.size)
    (ok : rowAt p.nodes.toArray (readNodes p.nodes.toArray p.labels) r.weight =
      some (r.scores,r.axis,r.sink)) (n : Nat) :
    ∃ e d m total sink, RowLinks p r e d m total ∧ RowFormula (p := p) r n m d sink := by
  obtain ⟨e,d,m,total,h⟩ := pattern_of_row aligned ok
  obtain ⟨sink,f⟩ := formula_of_pattern h n
  exact ⟨e,d,m,total,sink,h,f⟩

/-- A mask is below every real score. -/
def ScoreLess : Option ℝ → Option ℝ → Prop
  | none, some _ => True
  | some a, some b => a < b
  | _, _ => False

private theorem formula_ordered {r : RowSite} {m d sink}
    (f : RowFormula (p := p) r n m d sink) (v : RowRun p r.axis n ρ) (u : ρ) (i j : Fin n) :
    ScoreLess (v.value r.scores u i) (v.value r.scores u j) ↔
      ScoreLess (v.value r.weight u i) (v.value r.weight u j) := by
  obtain ⟨shift,den,pos,_,values⟩ := f.2 v u i
  rw [(values i).2.2,(values j).2.2]
  simp only [ScoreLess]
  rw [div_lt_div_iff_of_pos_right pos]
  cases v.value r.scores u i <;> cases v.value r.scores u j <;>
    simp [mass,Real.exp_pos,(Real.exp_pos _).le]

private theorem formula_single {r : RowSite} {m d sink}
    (f : RowFormula (p := p) r n m d sink) (len : n = 1) (no : r.sink = false)
    (v : RowRun p r.axis n ρ) : v.value r.weight = fun _ _ => some 1 := by
  have empty : sink = none := by
    have flag := f.1.trans no
    cases sink <;> simp_all only [Option.isSome_some, Bool.true_eq_false]
  funext u j
  obtain ⟨shift,den,pos,eq,values⟩ := f.2 v u j
  have only : (Finset.univ : Finset (Fin n)) = {j} := by
    ext a
    simp [show a = j by apply Fin.ext; omega]
  rw [only] at eq
  simp [empty] at eq
  rw [(values j).2.2,← eq,div_self pos.ne']

/-- Nodes are deterministic functions of their source slots and operands.
    This entails ordinary dependency propagation, not equality at a cut. -/
def Computes (v : RowRun p k n ρ)
    (op : Nat → List (Line ρ n) → List (Line ρ n) → Line ρ n) (inputs : Nat → Line ρ n) :=
  ∀ l x r, p.nodes = l ++ x :: r →
    v.value l.length = op l.length ((sourceSlots x).map inputs) (x.args.map v.value)

private theorem local_agreement {v w : RowRun p k n ρ} {op xs ys s}
    (left : Computes v op xs) (right : Computes w op ys) (agree : ∀ t, t ≠ s → xs t = ys t) :
    Local p.nodes s (fun i => v.value i = w.value i) := by
  intro l x r eq absent ih
  rw [left l x r eq,right l x r eq]
  congr 1
  · exact List.map_congr_left (fun t ht => agree t (by rintro rfl; contradiction))
  exact List.map_congr_left ih

private theorem cut_size {r : RowSite} {size e i} (sizes : Sizes.Valid e size)
    (cut : rowCut r e = some i) : i = r.weight ∧ size r.axis = 1 ∧ r.sink = false := by
  unfold rowCut at cut
  split at cut
  · rename_i h
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
    have len : size r.axis = 1 := by
      rcases Bool.or_eq_true_iff.mp h.1 with f | initial
      · exact sizes.fixed _ _ (by simpa using f)
      obtain ⟨a,ma,ok⟩ := List.any_eq_true.mp initial
      simp at ok
      rw [← ok.1.1.1,sizes.initial a ma ok.1.1.2 ok.2,ok.1.2]
    exact ⟨(Option.some.inj cut).symm,len,h.2⟩
  contradiction

/-- The selected site really is the quotient with this score node, axis and
    sink flag, and a reported direct input is bound to the same score node. -/
def Recognized (p : Program) (r : RowReply) : Prop :=
  let ns := p.nodes.toArray
  let site := r.site
  rowAt ns (readNodes ns p.labels) site.weight = some (site.scores,site.axis,site.sink) ∧
  ∀ i, r.direct = some i →
    (∃ extra, normalized ns p.labels = some (site.scores,site.axis,extra)) ∧
    (inputAt ns site.scores = some i ∨ ∃ c, ns[site.scores]?.bind (maskedInput ns) = some (i,c))

private theorem matched {site : RowSite} (h : rowSite p = some site) :
    rowAt p.nodes.toArray (readNodes p.nodes.toArray p.labels) site.weight =
      some (site.scores,site.axis,site.sink) := by
  simp only [rowSite] at h
  split at h
  · rename_i found eq
    have heq : found = site := Option.some.inj h
    rw [← heq]
    have mem := List.mem_singleton_self found
    rw [← eq] at mem
    obtain ⟨i,_,hit⟩ := List.mem_filterMap.mp mem
    simp only [bind,Option.bind,pure,Pure.pure] at hit
    split at hit <;> try contradiction
    rename_i a ha
    rcases a with ⟨s,k,b⟩
    cases hit
    exact ha
  contradiction

private theorem recognized {r : RowReply} (h : rowSite p = some r.site)
    (direct : directInput p r.site = r.direct) : Recognized p r := by
  refine ⟨matched h,?_⟩
  intro i hi
  rw [← direct] at hi
  simp only [directInput,bind,Option.bind] at hi
  split at hi <;> try contradiction
  rename_i a ha
  rcases a with ⟨s,k,b⟩
  by_cases ok : s = r.site.scores ∧ k = r.site.axis
  · obtain ⟨rfl,rfl⟩ := ok
    refine ⟨⟨b,ha⟩,?_⟩
    cases eq : inputAt p.nodes.toArray r.site.scores with
    | some j =>
      simp [eq,guard] at hi
      exact Or.inl (by rw [hi])
    | none =>
      right
      simp [eq,guard] at hi
      simpa [Option.bind] using hi
  · simp [guard,ok] at hi


private theorem sole_input {count i} (valid : p.valid count) (arity : p.arity = 1)
    (hit : (inputAt p.nodes.toArray i).isSome) : inputAt p.nodes.toArray i = some 0 := by
  obtain ⟨j,hj⟩ := Option.isSome_iff_exists.mp hit
  rw [hj]
  simp only [inputAt,Option.bind_eq_bind,Option.bind_eq_some_iff] at hj
  obtain ⟨a,ha,hj⟩ := hj
  have mem : (a,i) ∈ p.nodes.zipIdx := List.mem_zipIdx_iff_getElem?.mpr (by simpa using ha)
  have check := List.all_eq_true.mp (Bool.and_eq_true_iff.mp valid).2 _ mem
  split at hj <;> try contradiction
  cases hj
  simp [arity] at check
  simp [check]

/-- Ordering compares scores to the actual output in one run. For a flat
    slot two executions differing only there agree at the output: the
    matched quotient is one at a cut, even if its own score changes. -/
theorem rowReply_sound {count e r size} (sizes : Sizes.Valid e size)
    (valid : p.valid count)
    (ord : Ordered p.nodes) (reply : rowReply p e = some r) :
    Recognized p r ∧
    (r.ordered → r.site.weight = p.nodes.length-1 ∧
      inputAt p.nodes.toArray r.site.scores = some 0 ∧ p.arity = 1 ∧
      ∀ {ρ : Type} (v : RowRun p r.site.axis (size r.site.axis) ρ) u i j,
        ScoreLess (v.value r.site.scores u i) (v.value r.site.scores u j) ↔
        ScoreLess (v.value (p.nodes.length-1) u i) (v.value (p.nodes.length-1) u j)) ∧
    (∀ s ≤ p.arity, ∀ P : Nat → Prop, Local p.nodes s P →
      r.site.scores < p.nodes.length → marked r.used s = false → P r.site.scores) ∧
    ∀ s ≤ p.arity, 0 < p.nodes.length → marked r.flat s →
      ∀ {ρ : Type} (v w : RowRun p r.site.axis (size r.site.axis) ρ) op xs ys,
        Computes v op xs → Computes w op ys → (∀ t, t ≠ s → xs t = ys t) →
        v.value (p.nodes.length-1) = w.value (p.nodes.length-1) := by
  have aligned : p.labels.size = p.nodes.toArray.size := by
    simp only [Program.valid,Bool.and_eq_true,beq_iff_eq] at valid
    exact List.size_toArray.symm ▸ valid.1.1.2
  cases h : rowSite p with
  | none => simp [rowReply,h] at reply
  | some site =>
    simp only [rowReply,h,Option.bind_eq_bind,Option.bind_some,pure,Option.some.injEq] at reply
    subst r
    obtain ⟨_,_,_,_,_,_,formula⟩ := rowAt_sound (r := site) aligned (matched h) (size site.axis)
    refine ⟨recognized h rfl,?_,?_,?_⟩
    · simp only [Bool.and_eq_true, beq_iff_eq,List.size_toArray]
      intro q
      refine ⟨q.1.1.2,sole_input valid q.2 q.1.2,q.2,?_⟩
      intro ρ v u i j
      rw [← q.1.1.2]
      exact formula_ordered formula v u i j
    · exact fun _ slot _ law valid miss =>
        rowSlots_sound law ord (fun _ e => by contradiction) valid slot miss
    intro s slot pos flat ρ v w op xs ys left right agree
    have hs : s < p.arity+1 := by omega
    simp [marked,hs] at flat
    apply rowSlots_sound (cut := rowCut site e) (local_agreement left right agree)
      ord _ (by omega) slot flat.2
    intro i cut
    obtain ⟨eq,len,no⟩ := cut_size sizes cut
    rw [eq]
    exact (formula_single formula len no v).trans (formula_single formula len no w).symm

/-- Finite inputs, parameters, copies, zero padding, concatenation and
    addition preserve finiteness. Masked inputs do not supply this premise. -/
structure WindowRun (p : Program) (w : Windows) (s k : Nat) where
  row : List (Option ℝ)
  v : Nat → Option ℝ → Prop
  step : ∀ l n r, p.nodes = l ++ n :: r → windowMap w n →
    (∀ a ∈ n.args, ¬ v a none) → ¬ v l.length none
  member : ∀ i, i = s ∨ (s,k,i) ∈ w.pieces → ∃ x ∈ row, v i x

private theorem finite_sound {ns : List Node} {w} {v : Nat → Option ℝ → Prop}
    (step : ∀ l n r, ns = l ++ n :: r → windowMap w n →
      (∀ a ∈ n.args, ¬ v a none) → ¬ v l.length none) :
    (finiteWindows w ns).size = ns.length ∧
    ∀ i, (finiteWindows w ns)[i]?.getD false = true → ¬ v i none := by
  induction ns using List.reverseRecOn with
  | nil => exact ⟨rfl,fun _ h => by simp [finiteWindows] at h⟩
  | append_singleton pre n ih =>
    obtain ⟨size,ok⟩ := ih (fun l a r eq => step l a (r ++ [n]) (by simp [eq]))
    simp only [finiteWindows,List.foldl_append,List.foldl_cons,List.foldl_nil] at *
    refine ⟨by simp [size],fun i hi => ?_⟩
    rw [Array.getElem?_push,size] at hi
    split at hi
    · rename_i e
      subst i
      obtain ⟨allowed,args⟩ := Bool.and_eq_true_iff.mp hi
      exact step pre n [] rfl allowed (fun a ha => ok a (List.all_eq_true.mp args a ha))
    exact ok _ hi

private theorem window_positive {p : Program} {w : Windows} {s k d : Nat}
    (shape : window? p = some (s,k,d)) (ok : windowGuard w p = some true)
    (r : WindowRun p w s k) (exp : ℝ → ℝ) (nn : ∀ t, 0 ≤ exp t) (unit : exp 0 = 1) :
    let xs := r.row.filterMap id
    ∃ m ∈ xs, (∀ x ∈ xs, x ≤ m) ∧ 0 < (xs.map (fun x => exp (x - m))).sum := by
  simp only [windowGuard,shape,Option.map,Option.some.injEq,windowSafe,Bool.and_eq_true] at ok
  have visible : ∃ i, (i = s ∨ (s,k,i) ∈ w.pieces) ∧ (finiteWindows w p.nodes)[i]?.getD false := by
    rcases Bool.or_eq_true_iff.mp ok.2 with whole | joined
    · exact ⟨s, Or.inl rfl, whole⟩
    split at joined
    · obtain ⟨⟨c,l,a⟩,mem,h⟩ := List.any_eq_true.mp (Bool.and_eq_true_iff.mp joined).2
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨⟨rfl,rfl⟩,fin⟩ := h
      exact ⟨a, Or.inr mem, fin⟩
    contradiction
  obtain ⟨i, part, fin⟩ := visible
  obtain ⟨x, mem, val⟩ := r.member i part
  have present : r.row.filterMap id ≠ [] := by
    cases x with
    | none => exact False.elim ((finite_sound r.step).2 i fin val)
    | some a => exact List.ne_nil_of_mem (a := a) (List.mem_filterMap.mpr ⟨some a,mem,rfl⟩)
  exact softmax_safe (masked := false) (empty := true) (sink := false)
    _ (fun _ => present) exp nn unit rfl

/-- A successful guard identifies the row it certifies; no independently
    assumed match is needed. -/
theorem windowGuard_sound {p : Program} {w : Windows} (ok : windowGuard w p = some true) :
    ∃ s k d, window? p = some (s,k,d) ∧
    ∀ (r : WindowRun p w s k) (exp : ℝ → ℝ), (∀ t, 0 ≤ exp t) → exp 0 = 1 →
      let xs := r.row.filterMap id
      ∃ m ∈ xs, (∀ x ∈ xs, x ≤ m) ∧ 0 < (xs.map (fun x => exp (x-m))).sum := by
  obtain ⟨⟨s,k,d⟩,shape,_⟩ := Option.map_eq_some_iff.mp ok
  exact ⟨s,k,d,shape,window_positive shape ok⟩

end TensorEngine.Core.Scalar
