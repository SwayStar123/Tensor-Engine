/- A fresh draw cannot affect the inputs it is applied to, even over successive layers. A local draw can affect
   the next layer's start, but the next layer reads a different copy. The op functions (including noise, masks
   and buffers) and data are held fixed; independence of distinct draws, noise and data and the bound graph's
   fidelity to the model are trusted. -/
import TensorEngine.Core.Dependence

namespace TensorEngine.Core.Dependence

variable {ns : List Node} {cs : List Carry} {n : Node} {p : String} {j l : Nat}
variable {ts : List String} {seed : Node → Bool} {through : Carry → Bool}

private theorem closure_closed (h : closure ns cs seed through = some ts) : closed ns cs seed through ts = true := by
  simp only [closure] at h
  split at h
  · cases h
    assumption
  · cases h

private theorem closed_node (h : closed ns cs seed through ts = true) (hn : n ∈ ns)
    (ht : n.out ∉ ts) : seed n = false ∧ ∀ t ∈ n.ins, t ∉ ts := by
  have hh := List.all_eq_true.mp (Bool.and_eq_true_iff.mp h).1 n hn
  simpa [ht] using hh

private theorem closed_carry (h : closed ns cs seed through ts = true) {c : Carry} (hc : c ∈ cs)
    (hp : through c = true) (ht : c.start ∉ ts) : c.output ∉ ts := by
  have hh := List.all_eq_true.mp (Bool.and_eq_true_iff.mp h).2 c hc
  simpa [ht, hp] using hh

/-- A zero reaches a tensor by any number of reads and stream carries. -/
inductive FromZero (ns : List Node) (cs : List Carry) : String → Prop
  | zero {n : Node} : n ∈ ns → n.zero = true → FromZero ns cs n.out
  | read {n : Node} {t : String} : n ∈ ns → t ∈ n.ins → FromZero ns cs t → FromZero ns cs n.out
  | carry {c : Carry} : c ∈ cs → FromZero ns cs c.output → FromZero ns cs c.start

theorem zero_mem (h : zeros ns cs = some ts) {t : String} (hz : FromZero ns cs t) : t ∈ ts := by
  have hc := closure_closed h
  induction hz with
  | zero hn hz =>
    have hh := List.all_eq_true.mp (Bool.and_eq_true_iff.mp hc).1 _ hn
    simpa [hz] using hh
  | @read n t hn ht _ ih =>
    have hh := List.all_eq_true.mp (Bool.and_eq_true_iff.mp hc).1 _ hn
    have hr : n.ins.any ts.contains = true := List.any_eq_true.mpr ⟨_, ht, List.contains_iff_mem.mpr ih⟩
    simpa [hr] using hh
  | carry hf _ ih =>
    have hh := List.all_eq_true.mp (Bool.and_eq_true_iff.mp hc).2 _ hf
    simpa [ih] using hh

theorem fresh_facts (h : (analyse ns cs).fresh n p = true) :
    wellFormed ns cs = true ∧ (∀ m ∈ ns, m.param = some p → m.draw = true ∧ m.zero = false) ∧
      ∃ ts, dependents ns cs p = some ts ∧ ∀ t ∈ n.ins, t ∉ ts := by
  obtain ⟨hv, ha⟩ := Bool.and_eq_true_iff.mp h
  obtain ⟨⟨q, ts⟩, hm, he⟩ := List.any_eq_true.mp ha
  have ⟨hp, hi⟩ := Bool.and_eq_true_iff.mp he
  obtain ⟨r, _, hr⟩ := List.mem_filterMap.mp hm
  split at hr
  · rename_i hdraw
    obtain ⟨xs, hd, heq⟩ := Option.map_eq_some_iff.mp hr
    cases heq
    have := eq_of_beq hp
    subst p
    refine ⟨hv, fun m hmem hparam => ?_, _, hd, by simpa using hi⟩
    simpa [hparam] using List.all_eq_true.mp hdraw m hmem
  · cases hr

private theorem independent_fresh (h : independentAt ns (analyse ns cs) j = true) (hn : ns[j]? = some n)
    (hp : n.param = some p) : (analyse ns cs).fresh n p = true ∧ ∃ ts, zeros ns cs = some ts ∧ ∀ t ∈ n.ins, t ∉ ts := by
  simpa [independentAt, analyse, hn, hp, Option.any_eq_true] using h

/-- All uses read a draw, none at zero, and no input is downstream of a zero, even across layers. -/
theorem independent_draw (h : independentAt ns (analyse ns cs) j = true) (hn : ns[j]? = some n)
    (hp : n.param = some p) :
    wellFormed ns cs = true ∧ (∀ m ∈ ns, m.param = some p → m.draw = true ∧ m.zero = false) ∧
      ∀ t ∈ n.ins, ¬FromZero ns cs t := by
  obtain ⟨hf, ts, hz, hi⟩ := independent_fresh h hn hp
  have facts := fresh_facts hf
  exact ⟨facts.1, facts.2.1, fun t ht hzero => hi t ht (zero_mem hz hzero)⟩

/-- One step in a run: op `j` in layer `l`, or stream `k`'s carry. -/
inductive Step
  | op (j l : Nat)
  | carry (k : Nat)

variable {Θ : Type u} {α : Type v} {f : Nat → Nat → Option Θ → List α → α} {θ θ' : String → Nat → Θ}
variable {pre : List Step} {s₀ : String → α}

private def run (ns : List Node) (cs : List Carry) (f : Nat → Nat → Option Θ → List α → α)
    (θ : String → Nat → Θ) (s : String → α) : Step → String → α
  | .op i m => match ns[i]? with
    | some a => fun t => if t = a.out then f i m (a.param.map (θ · m)) (a.ins.map s) else s t
    | none => s
  | .carry k => match cs[k]? with
    | some c => fun t => if t = c.start then s c.output else s t
    | none => s

/-- State after a trace. Each op reads its inputs and its parameter at the given layer. A carry assigns the
    block output to its start. Out-of-range indices do nothing. -/
def exec (ns : List Node) (cs : List Carry) (f : Nat → Nat → Option Θ → List α → α)
    (θ : String → Nat → Θ) (tr : List Step) (s₀ : String → α) : String → α :=
  tr.foldl (run ns cs f θ) s₀

/-- No stream owning `p` carries in `tr`. -/
def NoCarry (cs : List Carry) (p : String) (tr : List Step) : Prop :=
  ∀ k, Step.carry k ∈ tr → ∀ c, cs[k]? = some c → p ∉ c.own

/-- All owning carries precede all reads of copy `(p,l)`: split just after the last such carry. -/
def Ordered (ns : List Node) (cs : List Carry) (p : String) (l : Nat) (tr : List Step) : Prop :=
  ∃ before after, tr = before ++ after ∧
    (∀ i, Step.op i l ∈ before → ∀ a, ns[i]? = some a → a.param ≠ some p) ∧ NoCarry cs p after

private theorem exec_before (hθ : ∀ q m, (q, m) ≠ (p, l) → θ q m = θ' q m)
    (hpre : ∀ i, Step.op i l ∈ pre → ∀ a, ns[i]? = some a → a.param ≠ some p) :
    exec ns cs f θ pre s₀ = exec ns cs f θ' pre s₀ := by
  induction pre generalizing s₀ with
  | nil => rfl
  | cons step rest ih =>
    have hs : run ns cs f θ s₀ step = run ns cs f θ' s₀ step := by
      cases step with
      | carry => rfl
      | op i m =>
        cases hn : ns[i]? with
        | none => simp [run, hn]
        | some a =>
          cases hp : a.param with
          | none => simp [run, hn, hp]
          | some q =>
            have hne : (q, m) ≠ (p, l) := by
              rintro ⟨⟩
              exact hpre i (List.mem_cons_self ..) a hn hp
            simp [run, hn, hp, hθ q m hne]
    simp only [exec, List.foldl_cons, hs]
    exact ih fun i hi => hpre i (List.mem_cons_of_mem _ hi)

private theorem exec_off (hd : dependents ns cs p = some ts) (hpre : NoCarry cs p pre)
    (hθ : ∀ q m, q ≠ p → θ q m = θ' q m) {s s' : String → α} (hs : ∀ t ∉ ts, s t = s' t) :
    ∀ t ∉ ts, exec ns cs f θ pre s t = exec ns cs f θ' pre s' t := by
  have hc := closure_closed hd
  induction pre generalizing s s' with
  | nil => exact hs
  | cons step rest ih =>
    simp only [exec, List.foldl_cons]
    refine ih (fun k hk => hpre k (List.mem_cons_of_mem _ hk)) ?_
    intro t ht
    cases step with
    | op i m =>
      cases hn : ns[i]? with
      | none => simpa [run, hn] using hs t ht
      | some a =>
        by_cases he : t = a.out
        · subst t
          obtain ⟨hne, hi⟩ := closed_node hc (List.mem_iff_getElem?.mpr ⟨_, hn⟩) ht
          have ins := List.map_congr_left (fun u hu => hs u (hi u hu))
          have par : a.param.map (θ · m) = a.param.map (θ' · m) := by
            cases hp : a.param with
            | none => rfl
            | some q =>
              have hq : q ≠ p := by simpa [hp] using hne
              simp [hθ q m hq]
          simp [run, hn, ins, par]
        · simpa [run, hn, he] using hs t ht
    | carry k =>
      cases hk : cs[k]? with
      | none => simpa [run, hk] using hs t ht
      | some c =>
        by_cases he : t = c.start
        · subst t
          have hp := hpre k (List.mem_cons_self ..) c hk
          have ho := closed_carry hc (List.mem_iff_getElem?.mpr ⟨_, hk⟩) (by simp [hp]) ht
          simpa [run, hk] using hs c.output ho
        · simpa [run, hk, he] using hs t ht

/-- For every execution, varying the local draw before its carry, or a shared draw in all layers, leaves the
    inputs unchanged. -/
def Independent (ns : List Node) (cs : List Carry) (n : Node) (p : String) : Prop :=
  ∀ {Θ : Type u} {α : Type v} (f : Nat → Nat → Option Θ → List α → α) (θ θ' : String → Nat → Θ)
    (pre : List Step) (s₀ : String → α),
    ((∃ c ∈ cs, p ∈ c.own) → ∀ l, Ordered ns cs p l pre →
      (∀ q m, (q, m) ≠ (p, l) → θ q m = θ' q m) →
      ∀ t ∈ n.ins, exec ns cs f θ pre s₀ t = exec ns cs f θ' pre s₀ t) ∧
    ((∀ c ∈ cs, p ∉ c.own) → (∀ q m, q ≠ p → θ q m = θ' q m) →
      ∀ t ∈ n.ins, exec ns cs f θ pre s₀ t = exec ns cs f θ' pre s₀ t)

theorem fresh_independent (h : (analyse ns cs).fresh n p = true) : Independent ns cs n p := by
  obtain ⟨ts, hd, hi⟩ := (fresh_facts h).2.2
  intro Θ α f θ θ' pre s₀
  constructor
  · rintro _ l ⟨before, after, rfl, hb, ha⟩ hθ t ht
    have same := exec_before (cs := cs) (f := f) (s₀ := s₀) hθ hb
    have other : ∀ q m, q ≠ p → θ q m = θ' q m :=
      fun q m hq => hθ q m (fun he => hq (congrArg Prod.fst he))
    simp only [exec, List.foldl_append]
    exact exec_off hd ha other (fun _ _ => congrFun same _) t (hi t ht)
  · intro hshared hθ t ht
    have ha : NoCarry cs p pre := fun k _ c hk => hshared c (List.mem_iff_getElem?.mpr ⟨k, hk⟩)
    exact exec_off hd ha hθ (fun _ _ => rfl) t (hi t ht)

/-- For every execution, varying the local draw before its carry, or a shared draw in all layers, leaves `t`
    unchanged. -/
def Invariant (ns : List Node) (cs : List Carry) (t p : String) : Prop :=
  ∀ {Θ : Type u} {α : Type v} (f : Nat → Nat → Option Θ → List α → α) (θ θ' : String → Nat → Θ)
    (pre : List Step) (s₀ : String → α),
    ((∃ c ∈ cs, p ∈ c.own) → ∀ l, Ordered ns cs p l pre →
      (∀ q m, (q, m) ≠ (p, l) → θ q m = θ' q m) →
      exec ns cs f θ pre s₀ t = exec ns cs f θ' pre s₀ t) ∧
    ((∀ c ∈ cs, p ∉ c.own) → (∀ q m, q ≠ p → θ q m = θ' q m) →
      exec ns cs f θ pre s₀ t = exec ns cs f θ' pre s₀ t)

theorem invariant_of_not_dependent {t : String} (hd : dependents ns cs p = some ts) (ht : t ∉ ts) :
    Invariant ns cs t p := by
  intro Θ α f θ θ' pre s₀
  constructor
  · rintro _ l ⟨before, after, rfl, hb, ha⟩ hθ
    have same := exec_before (cs := cs) (f := f) (s₀ := s₀) hθ hb
    have other : ∀ q m, q ≠ p → θ q m = θ' q m :=
      fun q m hq => hθ q m (fun he => hq (congrArg Prod.fst he))
    simp only [exec, List.foldl_append]
    exact exec_off hd ha other (fun _ _ => congrFun same _) t ht
  · intro hshared hθ
    have ha : NoCarry cs p pre := fun k _ c hk => hshared c (List.mem_iff_getElem?.mpr ⟨k, hk⟩)
    exact exec_off hd ha hθ (fun _ _ => rfl) t ht

/-- Before this layer's carry, the use's inputs are invariant to the value of its local copy. -/
theorem independent_own (h : independentAt ns (analyse ns cs) j = true) (hn : ns[j]? = some n) (hp : n.param = some p)
    (hown : ∃ c ∈ cs, p ∈ c.own) (horder : Ordered ns cs p l pre)
    (hθ : ∀ q m, (q, m) ≠ (p, l) → θ q m = θ' q m) :
    ∀ t ∈ n.ins, exec ns cs f θ pre s₀ t = exec ns cs f θ' pre s₀ t :=
  (fresh_independent (independent_fresh h hn hp).1 f θ θ' pre s₀).1 hown l horder hθ

/-- A shared parameter can vary at every layer, in any trace. -/
theorem independent_shared (h : independentAt ns (analyse ns cs) j = true) (hn : ns[j]? = some n)
    (hp : n.param = some p)
    (hshared : ∀ c ∈ cs, p ∉ c.own) (hθ : ∀ q m, q ≠ p → θ q m = θ' q m) :
    ∀ t ∈ n.ins, exec ns cs f θ pre s₀ t = exec ns cs f θ' pre s₀ t :=
  (fresh_independent (independent_fresh h hn hp).1 f θ θ' pre s₀).2 hshared hθ

end TensorEngine.Core.Dependence
