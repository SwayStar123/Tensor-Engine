/- Reply guarantees, including the cut selected by the size evidence and the
   endpoint at which dependence is reported. -/
import Mathlib.Data.List.Induction
import TensorEngine.Core.ScalarRows
import TensorEngine.Proofs.Core.ScalarKeys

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

def Weight (r : RowSite) (size : Nat → Nat) (y : ℝ) :=
  ∃ (xs : List ℝ) (x : ℝ), x ∈ xs ∧ xs.length = size r.axis + r.sink.toNat ∧
    xs.sum ≠ 0 ∧ y = x / xs.sum

private theorem cut_one {r : RowSite} {size e i} (sizes : Sizes.Valid e size)
    (cut : rowCut r e = some i) : i = r.weight ∧ ∀ y, Weight r size y → y = 1 := by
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
    refine ⟨(Option.some.inj cut).symm,?_⟩
    rintro y ⟨xs,x,mem,l,nz,rfl⟩
    rw [len,h.2] at l
    obtain ⟨z,rfl⟩ := List.length_eq_one_iff.mp l
    simp only [List.mem_singleton] at mem
    subst x
    rw [List.sum_singleton] at nz ⊢
    exact div_self nz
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

private theorem recognized {p : Program} {r : RowReply} (h : rowSite p = some r.site)
    (direct : directInput p r.site = r.direct) : Recognized p r := by
  constructor
  · simp only [rowSite] at h
    split at h
    · rename_i site eq
      have heq : site = r.site := Option.some.inj h
      rw [← heq]
      have mem := List.mem_singleton_self site
      rw [← eq] at mem
      obtain ⟨i,_,hit⟩ := List.mem_filterMap.mp mem
      simp only [bind,Option.bind,pure,Pure.pure] at hit
      split at hit <;> try contradiction
      rename_i a ha
      rcases a with ⟨s,k,b⟩
      cases hit
      exact ha
    contradiction
  · intro i hi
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

/-- A slot absent from used cannot affect the scores. For a flat slot
    any two executions differing there agree at the output, since the
    normalised coordinate agrees even if its own score changes. -/
theorem rowReply_sound {p : Program} {e r size} (sizes : Sizes.Valid e size)
    (ord : Ordered p.nodes) (reply : rowReply p e = some r) :
    Recognized p r ∧
    (r.ordered → r.site.weight = p.nodes.length-1 ∧
      (inputAt p.nodes.toArray r.site.scores).isSome ∧ p.arity = 1 ∧
      ∀ exp : ℝ → ℝ, StrictMono exp → ∀ a b m d : ℝ, a < b → 0 < d →
        exp (a-m) / d < exp (b-m) / d) ∧
    ∀ s ≤ p.arity, ∀ P : Nat → Prop, Local p.nodes s P →
      (r.site.scores < p.nodes.length → marked r.used s = false → P r.site.scores) ∧
      (0 < p.nodes.length → ((∀ y, Weight r.site size y → y = 1) → P r.site.weight) →
        marked r.flat s → P (p.nodes.length-1)) := by
  cases h : rowSite p with
  | none => simp [rowReply,h] at reply
  | some site =>
    simp only [rowReply,h,Option.bind_eq_bind,Option.bind_some,pure,Option.some.injEq] at reply
    subst r
    refine ⟨recognized h rfl,?_,?_⟩
    · simp only [Bool.and_eq_true, beq_iff_eq,List.size_toArray]
      exact fun q => ⟨q.1.1.2,q.1.2,q.2,fun _ inc _ _ _ _ lt pos =>
        div_lt_div_of_pos_right (inc (sub_lt_sub_right lt _)) pos⟩
    intro s slot P law
    refine ⟨fun valid miss => rowSlots_sound law ord (fun _ e => by contradiction) valid slot miss,?_⟩
    intro pos same flat
    have hs : s < p.arity+1 := by omega
    simp [marked,hs] at flat
    apply rowSlots_sound (cut := rowCut site e) law ord _ (by omega) slot flat.2
    intro i cut
    obtain ⟨rfl',one⟩ := cut_one sizes cut
    rw [rfl']
    exact same one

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
