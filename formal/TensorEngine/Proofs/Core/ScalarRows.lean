/- Reply guarantees, including the cut selected by the size evidence and the
   endpoint at which dependence is reported. -/
import Mathlib.Data.List.Induction
import Mathlib.Analysis.SpecialFunctions.Log.Basic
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
def Shared (p : Program) (i : Nat) (k : List Nat) :=
  ∃ ls, p.labels[i]? = some ls ∧ k.any ls.contains = false

structure RowLinks (p : Program) (r : RowSite) (a d m total : Nat) : Prop where
  product : quotient p.nodes.toArray r.weight = some (a,d)
  numerator : shifted p.nodes.toArray a = some (r.scores,m)
  shift : Shared p m r.axes
  denominator : Shared p d r.axes
  sum : ∃ e localOnly one, p.nodes.toArray[total]? =
    some ⟨.red "sum" r.axes localOnly one 1 true,[e]⟩ ∧ exponential p.nodes.toArray e = some (r.scores,m)
  extra : if r.sink then ∃ b s, p.nodes.toArray[d]? = some ⟨.co "add",[total,b]⟩ ∧
    exponential p.nodes.toArray b = some (s,m)
    else d = total
  row : rowAt p.nodes.toArray (readNodes p.nodes.toArray p.labels) r.weight = some (r.scores,r.axes,r.sink)

private theorem shared_of_read {p : Program} {i n} {k : List Nat}
    (h : (readNodes p.nodes.toArray p.labels)[i]? = some n) (absent : k.any n.labels.contains = false) :
    Shared p i k := by
  obtain ⟨⟨a,ls⟩,pair,rfl⟩ := Option.map_eq_some_iff.mp (Array.getElem?_map ▸ h)
  refine ⟨ls,(Array.getElem?_zip_eq_some.mp pair).2,?_⟩
  have eq : (asRead a ls).labels = ls := by unfold asRead; split <;> rfl
  exact eq ▸ absent

private theorem denominator_spec {ns : Array Node} {d total extra}
    (h : denominator ns d = some (total,extra)) :
    if extra then ∃ b, ns[d]? = some ⟨.co "add",[total,b]⟩ else d = total := by
  unfold denominator at h
  split at h
  · obtain ⟨_,_,h⟩ := Option.map_eq_some_iff.mp h
    cases h
    exact ⟨_,by assumption⟩
  · cases h
    rfl

private theorem pattern_of_row {p : Program} {r : RowSite}
    (ok : rowAt p.nodes.toArray (readNodes p.nodes.toArray p.labels) r.weight =
      some (r.scores,r.axes,r.sink)) :
    ∃ a d m total, RowLinks p r a d m total := by
  have row := ok
  rcases r with ⟨i,s,k,b⟩
  simp only [rowAt,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨a,d⟩,hq,ok⟩ := ok
  obtain ⟨⟨x,shift⟩,hs,ok⟩ := ok
  obtain ⟨⟨total,extra⟩,hden,ok⟩ := ok
  obtain ⟨red,hred,ok⟩ := ok
  split at ok <;> try contradiction
  rename_i k' lo one e
  simp only [Option.bind_eq_some_iff] at ok
  obtain ⟨⟨y,m⟩,he,re,hre,rs,hrs,rd,hrd,_,g1,_,g2,ok⟩ := ok
  simp only [guard,Bool.and_eq_true,beq_iff_eq] at g1 g2
  split at g1 <;> try contradiction
  split at g2 <;> try contradiction
  obtain ⟨⟨⟨⟨rfl,rfl⟩,_⟩,_⟩,_⟩ := ‹(((y = x ∧ m = shift) ∧ _) ∧ _) ∧ _›
  have c2 := ‹(!k'.any rs.labels.contains) = true ∧ _›
  simp only at hs hden hq
  have hd := denominator_spec hden
  have links (sink : if extra then ∃ b s', p.nodes.toArray[d]? = some ⟨.co "add",[total,b]⟩ ∧
        exponential p.nodes.toArray b = some (s',m) else d = total)
      (out : (y,k',extra) = (s,k,b)) : ∃ a d m total, RowLinks p ⟨i,s,k,b⟩ a d m total := by
    cases out
    refine ⟨a,d,m,total,hq,hs,shared_of_read hrs ?_,shared_of_read hrd ?_,⟨e,lo,one,hred,he⟩,sink,row⟩
    · simpa using c2.1
    · simpa using c2.2
  split at ok
  · rename_i withSink
    simp only [withSink,ite_true] at hd
    obtain ⟨b',hb'⟩ := hd
    simp only [Option.bind_eq_some_iff] at ok
    obtain ⟨nd,hnd,ok⟩ := ok
    rw [hb'] at hnd
    cases hnd
    simp only [Option.bind_eq_some_iff] at ok
    obtain ⟨⟨s',m'⟩,hb,nm,hnm,ok⟩ := ok
    split at ok <;> try simp at ok
    rename_i mx slot
    simp only [Option.bind_eq_some_iff] at ok
    obtain ⟨np,hnp,ok⟩ := ok
    split at ok <;> try simp at ok
    simp only [Option.bind_eq_some_iff] at ok
    obtain ⟨_,hg,_,_,ok⟩ := ok
    simp only [guard] at hg
    split at hg <;> try contradiction
    obtain ⟨_,rfl⟩ := ‹s' = slot ∧ m' = m›
    split at ok <;> try simp at ok
    simp only [Option.bind_eq_some_iff] at ok
    obtain ⟨_,_,ok⟩ := ok
    exact links (by simp only [withSink,ite_true]; exact ⟨b',s',hb',hb⟩) (Option.some.inj ok)
  · rename_i without
    simp only [without] at hd
    simp only [Option.bind_eq_some_iff] at ok
    obtain ⟨_,_,nx,hnx,ok⟩ := ok
    split at ok <;> try simp at ok
    simp only [Option.bind_eq_some_iff] at ok
    obtain ⟨_,_,ok⟩ := ok
    exact links (by simpa [without] using hd) (Option.some.inj ok)

/-- One flattened coordinate block of a tensor, with the other coordinates (including
    distinct rows) indexed by ρ. None represents a masked entry. -/
abbrev Line (ρ : Type) (n : Nat) := ρ → Fin n → Option ℝ

/-- Kernel laws only for the individual instructions. Missing labels
    broadcast, so a node missing all row labels has no index in that block. Divisions
    are defined, as required by the engine's divisor guard; an inverse or a
    logarithm is constrained only on its domain, and a row's denominator, in
    any spelling, is nonzero (the same guard). -/
structure RowRun (p : Program) (k : List Nat) (n : Nat) (ρ : Type) where
  value : Nat → Line ρ n
  storage : Nat → ρ → Option (Fin n) → Option ℝ
  read : ∀ i ls, p.labels[i]? = some ls → ∀ u j,
    value i u j = storage i u (if k.any ls.contains then some j else none)
  stop : ∀ i a, p.nodes.toArray[i]? = some ⟨.stop,[a]⟩ → value i = value a
  sub : ∀ i x y, p.nodes.toArray[i]? = some ⟨.co "sub",[x,y]⟩ → ∀ u j,
    value i u j = (value x u j).bind fun z => (value y u j).map (z - ·)
  exp : ∀ i a, p.nodes.toArray[i]? = some ⟨.co "exp",[a]⟩ → ∀ u j,
    value i u j = some ((value a u j).elim 0 Real.exp)
  sum : ∀ i a lo one, p.nodes.toArray[i]? = some ⟨.red "sum" k lo one 1 true,[a]⟩ → ∀ u j,
    value i u j = some (∑ l, (value a u l).getD 0)
  add : ∀ i x y, p.nodes.toArray[i]? = some ⟨.co "add",[x,y]⟩ → ∀ u j,
    value i u j = (value x u j).bind fun z => (value y u j).map (z + ·)
  mul : ∀ i x y, p.nodes.toArray[i]? = some ⟨.co "mul",[x,y]⟩ → ∀ u j,
    value i u j = (value x u j).bind fun z => (value y u j).map (z * ·)
  div : ∀ i x y, p.nodes.toArray[i]? = some ⟨.co "div",[x,y]⟩ → ∀ u j,
    ∃ d : ℝ, value y u j = some d ∧ d ≠ 0 ∧ value i u j = (value x u j).map (· / d)
  reciprocal : ∀ i y, p.nodes.toArray[i]? = some ⟨.co "reciprocal",[y]⟩ → ∀ u j (d : ℝ),
    value y u j = some d → d ≠ 0 → value i u j = some d⁻¹
  pow : ∀ i y c, p.nodes.toArray[i]? = some ⟨.co "pow",[y,c]⟩ → p.nodes.toArray[c]? = some ⟨.const (-1),[]⟩ →
    ∀ u j (d : ℝ), value y u j = some d → d ≠ 0 → value i u j = some d⁻¹
  log : ∀ i y, p.nodes.toArray[i]? = some ⟨.co "log",[y]⟩ → ∀ u j (d : ℝ),
    value y u j = some d → 0 < d → value i u j = some (Real.log d)
  rowDenominator : ∀ i x sink a d, rowAt p.nodes.toArray (readNodes p.nodes.toArray p.labels) i = some (x,k,sink) →
    quotient p.nodes.toArray i = some (a,d) → ∀ u j, value d u j ≠ some 0

variable {p : Program} {k : List Nat} {n : Nat} {ρ : Type}

/-- A masked logit contributes zero, including to a singleton denominator. -/
noncomputable def mass (x m : Option ℝ) : ℝ :=
  (x.bind fun z => m.map (z - ·)).elim 0 Real.exp

private theorem mass_nonneg (x m : Option ℝ) : 0 ≤ mass x m := by
  cases x <;> cases m <;> simp [mass, (Real.exp_pos _).le]

private theorem shifted_value (v : RowRun p k n ρ) {a x m}
    (h : shifted p.nodes.toArray a = some (x,m)) (u : ρ) (j : Fin n) :
    v.value a u j = (v.value x u j).bind fun z => (v.value m u j).map (z - ·) := by
  simp only [shifted,Option.bind_eq_bind,Option.bind_eq_some_iff] at h
  obtain ⟨_,_,h⟩ := h
  split at h <;> try contradiction
  cases h
  rw [v.sub _ _ _ (by assumption)]
  have copy (t : Nat) : v.value (unstop p.nodes.toArray t) = v.value t := by
    unfold unstop
    split
    · exact (v.stop _ _ (by assumption)).symm
    rfl
  rw [copy]

private theorem shifted_exp (v : RowRun p k n ρ) {e x m}
    (h : exponential p.nodes.toArray e = some (x,m)) (u : ρ) (j : Fin n) :
    v.value e u j = some (mass (v.value x u j) (v.value m u j)) := by
  simp only [exponential,Option.bind_eq_bind,Option.bind_eq_some_iff] at h
  obtain ⟨_,he,h⟩ := h
  split at h <;> try contradiction
  rw [v.exp _ _ he,shifted_value v h]
  rfl

/-- A factor's value; an inverse is of a defined nonzero value. -/
noncomputable def Factor.value (v : RowRun p k n ρ) (u : ρ) (j : Fin n) : Factor → ℝ
  | .exp a => (v.value a u j).elim 0 Real.exp
  | .inv d => ((v.value d u j).getD 0)⁻¹

private theorem inverse_value (v : RowRun p k n ρ) {i d}
    (h : inverse p.nodes.toArray i = some d) (u : ρ) (j : Fin n) {x : ℝ}
    (hx : v.value d u j = some x) (nz : x ≠ 0) : v.value i u j = some x⁻¹ := by
  unfold inverse at h
  split at h
  · cases h
    exact v.reciprocal _ _ (by assumption) u j x hx nz
  · split at h <;> try contradiction
    split at h <;> try contradiction
    cases h
    subst_vars
    exact v.pow _ _ _ (by assumption) (by assumption) u j x hx nz
  · contradiction

/-- A product reading denotes the product of its factors' values when every inverted value is positive. -/
private theorem factors_value (v : RowRun p k n ρ) (u : ρ) (j : Fin n) :
    ∀ fuel i fs, productFactors p.nodes.toArray fuel i = some fs →
      (∀ d, Factor.inv d ∈ fs → ∃ x, v.value d u j = some x ∧ 0 < x) →
      v.value i u j = some (fs.map (Factor.value v u j)).prod := by
  intro fuel
  induction fuel with
  | zero =>
    intro i fs h
    simp [productFactors] at h
  | succ fuel ih =>
    intro i fs h pos
    unfold productFactors at h
    split at h
    · simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at h
      obtain ⟨xs,hx,ys,hy,rfl⟩ := h
      rw [v.mul _ _ _ (by assumption),ih _ _ hx fun d m => pos d (List.mem_append_left _ m),
        ih _ _ hy fun d m => pos d (List.mem_append_right _ m)]
      simp [List.prod_append]
    · simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at h
      obtain ⟨xs,hx,rfl⟩ := h
      obtain ⟨d,hd,nz,hv⟩ := v.div _ _ _ (by assumption) u j
      rw [hv,ih _ _ hx fun d m => pos d (List.mem_append_left _ m)]
      simp [List.prod_append,Factor.value,hd,div_eq_mul_inv]
    · rename_i he
      split at h
      · split at h
        · cases h
          rename_i a l hs _ d hl
          obtain ⟨x,hx,xpos⟩ := pos d (by simp)
          rw [v.exp _ _ he,v.sub _ _ _ hs,v.log _ _ hl u j x hx xpos]
          cases ha : v.value a u j <;>
            simp [Factor.value,hx,ha,Real.exp_sub,Real.exp_log xpos,div_eq_mul_inv]
        · cases h
          rw [v.exp _ _ he]
          simp [Factor.value]
      · cases h
        rw [v.exp _ _ he]
        simp [Factor.value]
    · obtain ⟨d,hd,rfl⟩ := Option.map_eq_some_iff.mp h
      obtain ⟨x,hx,xpos⟩ := pos d (by simp)
      simp [inverse_value v hd u j hx xpos.ne',Factor.value,hx]

private theorem quotient_value (v : RowRun p k n ρ) (u : ρ) (j : Fin n) {i a d den}
    (hq : quotient p.nodes.toArray i = some (a,d))
    (hd : v.value d u j = some den) (pos : 0 < den) :
    v.value i u j = some ((Factor.exp a).value v u j / den) := by
  have inv : ∀ fs, (fs = [.exp a, .inv d] ∨ fs = [.inv d, .exp a]) →
      ∀ d', Factor.inv d' ∈ fs → ∃ x, v.value d' u j = some x ∧ 0 < x := by
    rintro fs (rfl|rfl) d' mem <;> simp at mem <;> subst mem <;> exact ⟨den,hd,pos⟩
  unfold quotient at hq
  split at hq <;> try contradiction
  all_goals
    cases hq
    rename_i hf
    rw [factors_value v u j _ _ _ hf (inv _ (by simp))]
    simp [Factor.value,hd,div_eq_mul_inv,mul_comm]

/-- The denominator sums shifted exponentials (and the sink's): defined and nonnegative. -/
private theorem denominator_value {r : RowSite} {a d m total} (h : RowLinks p r a d m total)
    (v : RowRun p r.axes n ρ) (u : ρ) (j : Fin n) : ∃ den : ℝ, v.value d u j = some den ∧ 0 ≤ den := by
  obtain ⟨e,_,_,sum,he⟩ := h.sum
  have nn : 0 ≤ ∑ l, (v.value e u l).getD 0 := Finset.sum_nonneg fun l _ => by
    simp only [shifted_exp v he,Option.getD_some]
    exact mass_nonneg _ _
  have extra := h.extra
  split at extra
  · obtain ⟨b,s,hd,hb⟩ := extra
    refine ⟨_,?_,add_nonneg nn (mass_nonneg (v.value s u j) (v.value m u j))⟩
    rw [v.add _ _ _ hd,v.sum _ _ _ _ sum,shifted_exp v hb]
    rfl
  · subst extra
    exact ⟨_,v.sum _ _ _ _ sum u j,nn⟩

/-- The weight is one shifted exponential over a defined positive denominator. -/
private theorem weight_value {r : RowSite} {a d m total} (h : RowLinks p r a d m total)
    (v : RowRun p r.axes n ρ) (u : ρ) (j : Fin n) :
    ∃ den : ℝ, v.value d u j = some den ∧ 0 < den ∧
      v.value r.weight u j = some (mass (v.value r.scores u j) (v.value m u j) / den) := by
  have num : (Factor.exp a).value v u j = mass (v.value r.scores u j) (v.value m u j) := by
    simp only [Factor.value,shifted_value v h.numerator]
    rfl
  obtain ⟨den,hd,nn⟩ := denominator_value h v u j
  have pos : 0 < den := lt_of_le_of_ne nn fun z => v.rowDenominator _ _ _ _ _ h.row h.product u j (z ▸ hd)
  exact ⟨den,hd,pos,by rw [quotient_value v u j h.product hd pos,num]⟩

private theorem Shared.constant {i} (h : Shared p i k) (v : RowRun p k n ρ)
    (u : ρ) (a b : Fin n) : v.value i u a = v.value i u b := by
  obtain ⟨ls,hl,hk⟩ := h
  simp [v.read i ls hl,hk]

/-- Every coordinate uses the same program shift and denominator. The
    denominator sums exactly these shifted exponentials and the optional
    sink's, and every weight divides by it. -/
def RowFormula (r : RowSite) (n : Nat) (m d : Nat) (sink : Option Nat) : Prop :=
  sink.isSome = r.sink ∧ ∀ {ρ : Type} (v : RowRun p r.axes n ρ) (u : ρ) (j : Fin n),
    ∃ shift den : ℝ, 0 < den ∧
      den = (∑ a, mass (v.value r.scores u a) (some shift)) +
        sink.elim 0 (fun s => mass (v.value s u j) (some shift)) ∧
      ∀ a, v.value m u a = some shift ∧ v.value d u a = some den ∧
        v.value r.weight u a = some (mass (v.value r.scores u a) (some shift) / den)

private theorem formula_of_pattern {r : RowSite} {a d m total}
    (h : RowLinks p r a d m total) (n : Nat) :
    ∃ sink, RowFormula (p := p) r n m d sink := by
  obtain ⟨e,lo,one,sum,he⟩ := h.sum
  have addon : ∃ sink : Option Nat, sink.isSome = r.sink ∧
      ∀ {ρ : Type} (v : RowRun p r.axes n ρ) u j,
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
  obtain ⟨den,hd,pos,_⟩ := weight_value h v u j
  have nz := pos.ne'
  have num (a : Fin n) : v.value e u a =
      some (mass (v.value r.scores u a) (v.value m u j)) := by
    rw [shifted_exp v he,h.shift.constant v u a j]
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
    refine ⟨shift,den,pos,eq,?_⟩
    intro a
    have same := (h.denominator.constant v u a j).trans hd
    have shared := (h.shift.constant v u a j).trans hm
    refine ⟨shared,same,?_⟩
    obtain ⟨b,hb,_,hval⟩ := weight_value h v u a
    obtain rfl := Option.some.inj (hb.symm.trans same)
    rw [hval,shared]

private theorem denominator_of_links {r : RowSite} {a d m total} (h : RowLinks p r a d m total) :
    denominator p.nodes.toArray d = some (total,r.sink) := by
  have extra := h.extra
  obtain ⟨_,_,_,sum,_⟩ := h.sum
  unfold denominator
  split at extra
  · rename_i sink
    obtain ⟨b,s,hd,hb⟩ := extra
    simp [hd,hb,sink]
  · rename_i sink
    subst extra
    simp [sum,Bool.eq_false_iff.mpr sink]

/-- The reported parts are the row's own: `e` is the summed exponential, `d` its sum plus the optional sink's, and
    the weight is their quotient. -/
def RowParts (p : Program) (r : RowSite) (n e d : Nat) : Prop :=
  ∃ m total lo one, p.nodes.toArray[total]? = some ⟨.red "sum" r.axes lo one 1 true,[e]⟩ ∧
    exponential p.nodes.toArray e = some (r.scores,m) ∧
    (if r.sink then ∃ b s, p.nodes.toArray[d]? = some ⟨.co "add",[total,b]⟩ ∧
      exponential p.nodes.toArray b = some (s,m) else d = total) ∧
    ∀ {ρ : Type} (v : RowRun p r.axes n ρ) u j, ∃ den : ℝ, v.value d u j = some den ∧ 0 < den ∧
      v.value r.weight u j = (v.value e u j).map (· / den)

private theorem parts_sound {r : RowSite} {a d m total} (h : RowLinks p r a d m total) {e' d'}
    (parts : rowParts p.nodes.toArray r.weight = some (e',d')) (n : Nat) : RowParts p r n e' d' := by
  obtain ⟨e,lo,one,sum,he⟩ := h.sum
  simp only [rowParts,h.product,denominator_of_links h,Option.bind_eq_bind,Option.bind_some,sum] at parts
  cases parts
  refine ⟨m,total,lo,one,sum,he,h.extra,fun v u j => ?_⟩
  obtain ⟨den,hd,pos,hw⟩ := weight_value h v u j
  exact ⟨den,hd,pos,by rw [hw,shifted_exp v he]; rfl⟩

/-- A successful row match supplies *both* the instruction links and the
    formula for their values, at the same indices. -/
theorem rowAt_sound {r : RowSite}
    (ok : rowAt p.nodes.toArray (readNodes p.nodes.toArray p.labels) r.weight =
      some (r.scores,r.axes,r.sink)) (n : Nat) :
    ∃ a d m total sink, RowLinks p r a d m total ∧ RowFormula (p := p) r n m d sink := by
  obtain ⟨a,d,m,total,h⟩ := pattern_of_row ok
  obtain ⟨sink,f⟩ := formula_of_pattern h n
  exact ⟨a,d,m,total,sink,h,f⟩

/-- A mask is below every real score. -/
def ScoreLess : Option ℝ → Option ℝ → Prop
  | none, some _ => True
  | some a, some b => a < b
  | _, _ => False

private theorem formula_ordered {r : RowSite} {m d sink}
    (f : RowFormula (p := p) r n m d sink) (v : RowRun p r.axes n ρ) (u : ρ) (i j : Fin n) :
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
    (v : RowRun p r.axes n ρ) : v.value r.weight = fun _ _ => some 1 := by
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

def RowSite.count (r : RowSite) (size : Nat → Nat) := (r.axes.map size).prod

private theorem singleton_size {size e i} (sizes : Sizes.Valid e size)
    (h : singletonAxis e i) : size i = 1 := by
  rcases Bool.or_eq_true_iff.mp h with f | initial
  · exact sizes.fixed _ _ (by simpa using f)
  obtain ⟨a,ma,ok⟩ := List.any_eq_true.mp initial
  simp at ok
  rw [← ok.1.1.1,sizes.initial a ma ok.1.1.2 ok.2,ok.1.2]

private theorem cut_size {r : RowSite} {size e i} (sizes : Sizes.Valid e size)
    (cut : rowCut r e = some i) : i = r.weight ∧ r.count size = 1 ∧ r.sink = false := by
  unfold rowCut at cut
  split at cut
  · rename_i h
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
    refine ⟨(Option.some.inj cut).symm,?_,h.2⟩
    apply List.prod_eq_one
    intro x hx
    obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hx
    exact singleton_size sizes (List.all_eq_true.mp h.1 j hj)
  contradiction

/-- Within each row, a broadcast offset only reads the coordinates in `varies`.
    In particular offset zero recovers the *unshifted* quotient of finite scores. -/
def RowShift (p : Program) (r : RowSite) (size : Nat → Nat) (varies : List Nat) : Prop :=
  r.sink = false ∧ ∀ {ρ : Type} (v : RowRun p r.axes (r.count size) ρ) (u : ρ)
    (scores offset : Fin (r.count size) → ℝ) (coord : Fin (r.count size) → ∀ k ∈ r.axes, Fin (size k)),
    (∀ i, v.value r.scores u i = some (scores i)) →
    (∀ i j, (∀ k (hk : k ∈ r.axes), k ∈ varies → coord i k hk = coord j k hk) → offset i = offset j) →
    ∀ j, v.value r.weight u j = some (Real.exp (scores j + offset j) /
      ∑ i, Real.exp (scores i + offset i))

private theorem shift_sound {r : RowSite} {size e m d sink} {varies : List Nat} (sizes : Sizes.Valid e size)
    (f : RowFormula (p := p) r (r.count size) m d sink)
    (ok : (!r.sink && r.axes.all fun k => !varies.contains k || singletonAxis e k) = true) :
    RowShift p r size varies := by
  simp only [Bool.and_eq_true,Bool.not_eq_true',List.all_eq_true,Bool.or_eq_true] at ok
  refine ⟨ok.1,?_⟩
  intro ρ v u scores offset coord finite broadcast j
  have same (i) : offset i = offset j := by
    apply broadcast
    intro k hk mem
    have one : size k = 1 := singleton_size sizes ((ok.2 k hk).resolve_left (by simp [mem]))
    apply Fin.ext
    have := (coord i k hk).isLt
    have := (coord j k hk).isLt
    omega
  have empty : sink = none := by
    have flag := f.1.trans ok.1
    cases sink <;> simp_all only [Option.isSome_some, Bool.true_eq_false]
  obtain ⟨shift,den,_,eq,values⟩ := f.2 v u j
  rw [(values j).2.2,eq]
  simp only [empty,Option.elim_none,add_zero,finite,mass,Option.bind_some,Option.map_some,Option.elim_some,
    sub_eq_add_neg]
  simp_rw [same, Real.exp_add, ← Finset.sum_mul]
  rw [mul_div_mul_right _ _ (Real.exp_ne_zero (-shift)),mul_div_mul_right _ _ (Real.exp_ne_zero (offset j))]

/-- The list contains one parameter ID *per path*, not one per distinct ancestor.
    An input occurrence contributes its parent's entire list, even for a repeated port. -/
def CoversPaths (span : PathSpan) (xs : List Nat) : Prop :=
  span.1 ≤ span.2 ∧ xs.Nodup ∧ ∀ x ∈ xs, span.1 ≤ x ∧ x < span.2

theorem singleUse (x : Nat) : CoversPaths (x,x+1) [x] := by
  simp [CoversPaths]

private theorem joinSpan_sound {a b c : PathSpan} {xs ys}
    (ok : joinSpan a b = some c) (left : CoversPaths a xs) (right : CoversPaths b ys) :
    CoversPaths c (xs ++ ys) := by
  unfold joinSpan at ok
  split_ifs at ok <;> try contradiction
  all_goals
    cases ok
    try simp only [beq_iff_eq] at *
    have ha := left.1
    have hb := right.1
    refine ⟨by omega,List.nodup_append.mpr ⟨left.2.1,right.2.1,?_⟩,?_⟩
    · intro x l y r e
      subst y
      have := left.2.2 x l
      have := right.2.2 x r
      omega
    · intro x h
      rcases List.mem_append.mp h with l | r
      · have := left.2.2 x l
        try simp only
        omega
      · have := right.2.2 x r
        try simp only
        omega

/-- The local incidence rule at a DAG node. Starting at `singleUse` for the node's
    trainable weight, concatenating the summaries of every input occurrence gives
    a summary with no repeated parameter. Reuse a parent's span, not its unfolding. -/
theorem singlePaths_sound {children sources span}
    (ok : singlePaths children = some span) (ports : List.Forall₂ CoversPaths children sources) :
    CoversPaths span sources.flatten := by
  induction ports generalizing span with
  | nil =>
    cases ok
    simp [CoversPaths]
  | cons h _ ih =>
    obtain ⟨s,hs,join⟩ := Option.bind_eq_some_iff.mp ok
    exact joinSpan_sound join h (ih hs)

/-- The three local facts on an occurrence in the unfolded score DAG. -/
structure PathPoint where
  plain : Bool
  affine : Bool
  trained : Bool

structure PathProfile.Holds (p : PathProfile) (path : List PathPoint) : Prop where
  plain : p.plain → ∀ x ∈ path, x.plain
  affine : p.affine → ∀ x ∈ path, x.affine
  fixed : p.fixed → ∀ x ∈ path, x.trained = false
  separate : p.separate → ∀ x ∈ path, x.trained → ∀ y ∈ path, y.affine

/-- At each DAG node the reply holds for the one-node path and extends *every*
    input occurrence's guarantee to the path through that port. Thus a successful
    separation bit excludes a trainable use anywhere on a nonlinear score path. -/
theorem pathProfile_sound (node : PathPoint) (parents : List PathProfile) :
    let out := pathProfile node.plain node.affine node.trained parents
    out.Holds [node] ∧ ∀ p ∈ parents, ∀ path, p.Holds path → out.Holds (node :: path) := by
  dsimp only [pathProfile]
  constructor
  · constructor <;> simp [List.all_eq_true] <;> grind
  intro p mem path h
  have inherited (f : PathProfile → Bool) (all : parents.all f) : f p :=
    List.all_eq_true.mp all p mem
  constructor
  · intro ok
    obtain ⟨a,b⟩ := Bool.and_eq_true_iff.mp ok
    exact List.forall_mem_cons.mpr ⟨a,h.plain (inherited _ b)⟩
  · intro ok
    obtain ⟨a,b⟩ := Bool.and_eq_true_iff.mp ok
    exact List.forall_mem_cons.mpr ⟨a,h.affine (inherited _ b)⟩
  · intro ok
    obtain ⟨a,b⟩ := Bool.and_eq_true_iff.mp ok
    exact List.forall_mem_cons.mpr ⟨by simpa using a,h.fixed (inherited _ b)⟩
  · intro ok x hx train
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at ok
    rcases List.mem_cons.mp hx with rfl | m
    · obtain ⟨a,b⟩ := ok.1.2.resolve_left (by simp [train])
      exact List.forall_mem_cons.mpr ⟨a,h.affine (inherited _ b)⟩
    · have a := ok.2.resolve_right fun f => by
        have := h.fixed (inherited _ f.2) x m
        simp_all
      exact List.forall_mem_cons.mpr ⟨a,h.separate (inherited _ ok.1.1) x m train⟩

theorem fixedSlices_iff (xs : List (Rat × List Rat)) :
    fixedSlices xs ↔ ∀ a line, (a,line) ∈ xs → ∀ x ∈ line, x = a := by
  simp [fixedSlices,List.all_eq_true]

private theorem accepts_meet (a b : Broadcast) (xs : List Nat) :
    (a.meet b).accepts xs ↔ a.accepts xs ∧ b.accepts xs := by
  cases a <;> cases b <;> simp [Broadcast.meet, Broadcast.accepts, List.all_eq_true]
  exact ⟨fun h => ⟨fun i hi => (h i hi).1, fun i hi => (h i hi).2⟩,
    fun h i hi => ⟨h.1 i hi, h.2 i hi⟩⟩

/-- At every join the returned domain describes exactly the broadcasts admitted by *all*
    consumers. In particular, accepting the bias's axis occurrences gives the same real
    quotient for any such change at every row certifying a consumer domain. -/
theorem broadcastReply_sound (users : List Broadcast) (varies : List Nat) :
    (∀ xs, (broadcastReply users varies).1.accepts xs ↔ ∀ b ∈ users, b.accepts xs) ∧
    ((broadcastReply users varies).2 ↔ ∀ b ∈ users, b.accepts varies) ∧
    ((broadcastReply users varies).2 → ∀ axes, Broadcast.limit axes ∈ users →
      ∀ {p : Program} {r : RowSite} {size}, RowShift p r size axes → RowShift p r size varies) := by
  have meet (xs) : (users.foldr Broadcast.meet .free).accepts xs ↔ ∀ b ∈ users, b.accepts xs := by
    induction users with
    | nil => simp [Broadcast.accepts]
    | cons b tail ih => simp only [List.foldr_cons,accepts_meet,ih,List.forall_mem_cons]
  refine ⟨meet,meet varies,?_⟩
  intro ok axes mem p r size h
  have subset := (meet varies).mp ok (.limit axes) mem
  simp only [Broadcast.accepts,List.all_eq_true,List.contains_iff_mem] at subset
  refine ⟨h.1,?_⟩
  intro ρ v u scores offset coord finite read
  exact h.2 v u scores offset coord finite fun i j agree =>
    read i j fun k hk hv => agree k hk (subset k hv)

/-- The unbound arithmetic cut. It asserts an identity on finite real scores, not that
    unshifted exponentiation is a safe floating-point program. -/
theorem sourceAt_sound {i x}
    (hit : sourceAt p.nodes.toArray (readNodes p.nodes.toArray p.labels) i = some (x,k))
    (v : RowRun p k n ρ) (u : ρ) (scores : Fin n → ℝ)
    (finite : ∀ j, v.value x u j = some (scores j)) (j : Fin n) :
    v.value i u j = some (Real.exp (scores j) / ∑ a, Real.exp (scores a)) := by
  unfold sourceAt at hit
  split at hit
  · cases hit
    obtain ⟨_,_,_,_,sink,_,f⟩ := rowAt_sound (p := p) (r := ⟨i,x,k,false⟩) (by assumption) n
    have empty : sink = none := by
      have flag : sink.isSome = false := f.1
      cases sink <;> simp_all only [Option.isSome_some, Bool.true_eq_false]
    obtain ⟨shift,den,_,eq,values⟩ := f.2 v u j
    have val := (values j).2.2
    rw [eq] at val
    simpa only [empty,Option.elim_none,add_zero,finite,mass,Option.bind_some,Option.map_some,Option.elim_some,
      sub_eq_add_neg,Real.exp_add,← Finset.sum_mul,mul_div_mul_right _ _ (Real.exp_ne_zero (-shift))] using val
  · simp only [Option.bind_eq_bind,Option.bind_eq_some_iff] at hit
    obtain ⟨⟨a,d⟩,hq,red,hred,hit⟩ := hit
    split at hit <;> try contradiction
    simp only [Option.bind_eq_some_iff] at hit
    obtain ⟨e,he,hit⟩ := hit
    split at hit <;> try contradiction
    simp only [Option.bind_eq_some_iff] at hit
    obtain ⟨_,guarded,hit⟩ := hit
    cases hit
    simp only [guard,Bool.and_eq_true,beq_iff_eq] at guarded
    split at guarded <;> try contradiction
    obtain ⟨rfl,_⟩ := ‹a = x ∧ _›
    have hd : v.value d u j = some (∑ l, Real.exp (scores l)) := by
      rw [v.sum _ _ _ _ hred]
      simp only [v.exp _ _ he,finite,Option.elim_some,Option.getD_some]
    have pos : 0 < ∑ l, Real.exp (scores l) :=
      Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨j,Finset.mem_univ _⟩
    rw [quotient_value v u j hq hd pos]
    simp [Factor.value,finite]

/-- The selected site really is the quotient with this score node, axes and
    sink flag, and a reported direct input is bound to the same score node. -/
def Recognized (p : Program) (r : RowReply) : Prop :=
  let ns := p.nodes.toArray
  let site := r.site
  rowAt ns (readNodes ns p.labels) site.weight = some (site.scores,site.axes,site.sink) ∧
  ∀ i, r.direct = some i →
    (∃ extra, normalized ns p.labels = some (site.scores,site.axes,extra)) ∧
    (inputAt ns site.scores = some i ∨ ∃ c, ns[site.scores]?.bind (maskedInput ns) = some (i,c))

private theorem matched {site : RowSite} (h : rowSite p = some site) :
    rowAt p.nodes.toArray (readNodes p.nodes.toArray p.labels) site.weight =
      some (site.scores,site.axes,site.sink) := by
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
  by_cases ok : s = r.site.scores ∧ k = r.site.axes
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
theorem rowReply_sound {count e r size varies} (sizes : Sizes.Valid e size)
    (valid : p.valid count)
    (ord : Ordered p.nodes) (reply : rowReply p e varies = some r) :
    Recognized p r ∧
    (r.shift → RowShift p r.site size varies) ∧
    (∀ e d, r.parts = some (e,d) → RowParts p r.site (r.site.count size) e d) ∧
    (r.ordered → r.site.weight = p.nodes.length-1 ∧
      inputAt p.nodes.toArray r.site.scores = some 0 ∧ p.arity = 1 ∧
      ∀ {ρ : Type} (v : RowRun p r.site.axes (r.site.count size) ρ) u i j,
        ScoreLess (v.value r.site.scores u i) (v.value r.site.scores u j) ↔
        ScoreLess (v.value (p.nodes.length-1) u i) (v.value (p.nodes.length-1) u j)) ∧
    (∀ s ≤ p.arity, ∀ P : Nat → Prop, Local p.nodes s P →
      r.site.scores < p.nodes.length → marked r.used s = false → P r.site.scores) ∧
    ∀ s ≤ p.arity, 0 < p.nodes.length → marked r.flat s →
      ∀ {ρ : Type} (v w : RowRun p r.site.axes (r.site.count size) ρ) op xs ys,
        Computes v op xs → Computes w op ys → (∀ t, t ≠ s → xs t = ys t) →
        v.value (p.nodes.length-1) = w.value (p.nodes.length-1) := by
  cases h : rowSite p with
  | none => simp [rowReply,h] at reply
  | some site =>
    simp only [rowReply,h,Option.bind_eq_bind,Option.bind_some,pure,Option.some.injEq] at reply
    subst r
    obtain ⟨_,_,_,_,_,links,formula⟩ := rowAt_sound (r := site) (matched h) (site.count size)
    refine ⟨recognized h rfl,shift_sound sizes formula,fun _ _ parts => parts_sound links parts _,?_,?_,?_⟩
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

/-- A softmax row beside a log and a reciprocal of a masked input (node 6). -/
private def maskedLogRow : Program where
  nodes := [⟨.input 0 {},[]⟩, ⟨.red "max" [0] false false 1 true,[0]⟩, ⟨.co "sub",[0,1]⟩, ⟨.co "exp",[2]⟩,
    ⟨.red "sum" [0] false false 1 true,[3]⟩, ⟨.co "div",[3,4]⟩, ⟨.input 1 {masked := true},[]⟩, ⟨.co "log",[6]⟩,
    ⟨.co "reciprocal",[6]⟩]
  arity := 2
  labels := #[[0],[],[0],[0],[],[0],[0],[0],[0]]

private noncomputable def maskedLogValue : Nat → Option ℝ
  | 0 | 1 | 2 => some 0
  | 3 | 4 | 5 => some 1
  | _ => none

/-- The core finds its row, and it has a run: the out-of-domain log and reciprocal leave `rowReply_sound`'s
    conclusions about runs applicable. -/
example : (rowSite maskedLogRow).map RowSite.weight = some 5 ∧ Nonempty (RowRun maskedLogRow [0] 1 Unit) := by
  refine ⟨by decide +kernel,⟨{
    value := fun i _ _ => maskedLogValue i
    storage := fun i _ _ => maskedLogValue i
    read := fun _ _ _ _ _ => rfl
    stop := ?_, sub := ?_, exp := ?_, sum := ?_, add := ?_, mul := ?_, div := ?_,
    reciprocal := ?_, pow := ?_, log := ?_, rowDenominator := ?denominator }⟩⟩
  case denominator =>
    intro i x sink a d _ hq u j
    have small : ∀ i < 9, (quotient maskedLogRow.nodes.toArray i).all (·.2 == 4) = true := by decide
    have four : d = 4 := by
      by_cases lt : i < 9
      · simpa [hq] using small i lt
      · have none : maskedLogRow.nodes.toArray[i]? = none :=
          Array.getElem?_eq_none (by simp [maskedLogRow]; omega)
        simp [quotient,productFactors,none,inverse] at hq
    simp [four,maskedLogValue]
  all_goals
    intro i
    rcases i with _|_|_|_|_|_|_|_|_|i <;> simp [maskedLogRow] <;> simp [maskedLogValue]

end TensorEngine.Core.Scalar
