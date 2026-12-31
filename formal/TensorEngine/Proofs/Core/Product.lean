/- The core's product-law decision (`Core/Product.lean`) in the bound graph's terms: for the op's operands `x`, `y`,
   neither is downstream of a zero at init, and every op of unknown parameter `p` that one operand reads alone
   (`Reaches`, never through a stream's carry) reads a nonzero draw (`Slices.Drawn`) that is `Dependence.Independent`
   of its input and of the other operand's tensor; `producers_iff` shows the sweep computes `Reaches` exactly.
   `Independent` (invariance of those inputs under changing the draw `θ p`) gives the premise's mutual independence of
   `x`, `p`, `w` only through the trusted fact that distinct draws, noise and data are independent
   (`Core/Dependence.lean`). The common part is safe to exclude: a common op never reads a one-sided op's output
   (`common_reads_no_one_sided`), and a draw shared with the other side is caught by `dependents`. Not proved: the
   premise itself and the per-op `unknown` flag. -/
import TensorEngine.Core.Product
import TensorEngine.Proofs.Core.Slices

universe u v

namespace TensorEngine.Core.Product

open Dependence

/-- Tensor `x` is read, through any number of ops, to compute `t`. -/
inductive Reaches (ns : List Node) (t : String) : String → Prop
  | refl : Reaches ns t t
  | step {n : Node} {x : String} : n ∈ ns → Reaches ns t n.out → x ∈ n.ins → Reaches ns t x

variable {ns : List Node} {t : String}

/-- An op reached from `t` reads no output that `t` does not reach: a common op reads no one-sided output. -/
theorem common_reads_no_one_sided {c m : Node} (hc : c ∈ ns) (hr : Reaches ns t c.out) (h : m.out ∈ c.ins) :
    Reaches ns t m.out := .step hc hr h

private theorem insert_fold (l : List String) (acc : List String) {x : String}
    (h : x ∈ l.foldl (·.insert ·) acc) : x ∈ acc ∨ x ∈ l := by
  induction l generalizing acc with
  | nil => exact Or.inl h
  | cons a l ih =>
    rcases ih _ h with hx | hx
    · rcases List.mem_insert_iff.mp hx with rfl | hx
      · exact Or.inr (List.mem_cons_self ..)
      · exact Or.inl hx
    · exact Or.inr (List.mem_cons_of_mem _ hx)

private theorem fold_sound (l : List Node) (hl : ∀ n ∈ l, n ∈ ns) (acc : List String)
    (hacc : ∀ x ∈ acc, Reaches ns t x) :
    ∀ x ∈ l.foldl (fun acc n => if acc.contains n.out then n.ins.foldl (·.insert ·) acc else acc) acc,
      Reaches ns t x := by
  induction l generalizing acc with
  | nil => exact hacc
  | cons n l ih =>
    refine ih (fun m hm => hl m (List.mem_cons_of_mem _ hm)) _ ?_
    simp only
    split
    · rename_i hc
      intro x hx
      rcases insert_fold _ _ hx with hx | hx
      · exact hacc x hx
      · exact .step (hl n (List.mem_cons_self ..)) (hacc _ (List.contains_iff_mem.mp hc)) hx
    · exact hacc

private theorem sweep_sound (fuel : Nat) : ∀ ts : List String, (∀ x ∈ ts, Reaches ns t x) →
    ∀ x ∈ producers.sweep ns fuel ts, Reaches ns t x := by
  induction fuel with
  | zero => intro ts h; simpa [producers.sweep] using h
  | succ fuel ih =>
    intro ts h
    simp only [producers.sweep]
    split
    · exact h
    · exact ih _ (fold_sound ns (fun _ => id) ts h)

/-- The sweep computes `Reaches` exactly. -/
theorem producers_iff (h : producers ns t = some ts) (x : String) : x ∈ ts ↔ Reaches ns t x := by
  unfold producers at h
  dsimp only at h
  split at h
  · rename_i hc
    cases h
    obtain ⟨ht, hall⟩ := Bool.and_eq_true_iff.mp hc
    constructor
    · exact sweep_sound _ _ (by simp [Reaches.refl]) x
    · intro hr
      induction hr with
      | refl => exact List.contains_iff_mem.mp ht
      | @step n x hn _ hx ih =>
        have := List.all_eq_true.mp hall n hn
        have hout : (producers.sweep ns (ns.length + 1) [t]).contains n.out = true := List.contains_iff_mem.mpr ih
        simp only [hout, Bool.not_true, Bool.false_or] at this
        exact List.contains_iff_mem.mp (List.all_eq_true.mp this x hx)
  · cases h

private theorem op_at {f : Nat → Bool} {n j : Nat}
    (h : ((List.range n).map f)[j]? = some true) : f j = true := by
  obtain ⟨k, hk, hf⟩ : ∃ k, (List.range n)[j]? = some k ∧ f k = true := by
    simpa [List.getElem?_map] using h
  have hj : j < n := by simpa using (List.getElem?_eq_some_iff.mp hk).1
  rw [List.getElem?_range hj] at hk
  cases hk
  exact hf

/-- An op `m` of unknown parameter `p` that is reached from `x` and not from `y` reads only fresh draws of `p`. -/
private theorem side_sound {ops : List Op} {cs : List Carry} {px py : List String} {x y : String}
    (hx : ∀ z, z ∈ px ↔ Reaches (ops.map (·.node)) x z) (hy : ∀ z, z ∈ py ↔ Reaches (ops.map (·.node)) y z)
    {m : Op} {p : String} (h : sideOk (analyse (ops.map (·.node)) cs) px py y m = true)
    (hp : m.node.param = some p) (hu : m.unknown = true) (hrx : Reaches (ops.map (·.node)) x m.node.out)
    (hry : ¬Reaches (ops.map (·.node)) y m.node.out) :
    Slices.Drawn (ops.map (·.node)) p ∧ Independent.{u, v} (ops.map (·.node)) cs (reading m.node y) p := by
  simp only [sideOk, hu, hp, Bool.not_true, Bool.false_or, Option.isNone_some, Bool.or_eq_true, Bool.not_eq_true',
    Option.any_some, List.contains_iff_mem] at h
  rcases h with (h | h) | h
  · have hc : px.contains m.node.out = true := List.contains_iff_mem.mpr ((hx _).mpr hrx)
    rw [h] at hc
    cases hc
  · exact absurd ((hy _).mp h) hry
  · exact ⟨(fresh_facts h).2.1, fresh_independent h⟩

theorem decide_sound {ops : List Op} {cs : List Carry} {j : Nat} (h : (decide ops cs)[j]? = some true) :
    wellFormed (ops.map (·.node)) cs = true ∧
    ∃ o x y, ops[j]? = some o ∧ o.node.ins = [x, y] ∧ ¬FromZero (ops.map (·.node)) cs x ∧
      ¬FromZero (ops.map (·.node)) cs y ∧
      ∀ m ∈ ops, ∀ p, m.node.param = some p → m.unknown = true →
        (Reaches (ops.map (·.node)) x m.node.out → ¬Reaches (ops.map (·.node)) y m.node.out →
          Slices.Drawn (ops.map (·.node)) p ∧ Independent.{u, v} (ops.map (·.node)) cs (reading m.node y) p) ∧
        (Reaches (ops.map (·.node)) y m.node.out → ¬Reaches (ops.map (·.node)) x m.node.out →
          Slices.Drawn (ops.map (·.node)) p ∧ Independent.{u, v} (ops.map (·.node)) cs (reading m.node x) p) := by
  have hj := op_at h
  simp only [decideAt, Option.any_eq_true] at hj
  obtain ⟨o, ho, hd⟩ := hj
  rcases hins : o.node.ins with _ | ⟨x, _ | ⟨y, _ | ⟨z, rest⟩⟩⟩ <;> rw [hins] at hd <;> try (cases hd; done)
  simp only [Bool.and_eq_true] at hd
  obtain ⟨⟨⟨⟨hv, -⟩, -⟩, hg⟩, hm⟩ := hd
  split at hm
  · rename_i px py hpx hpy
    simp only [analyse, Option.any_eq_true, Bool.and_eq_true, Bool.not_eq_true'] at hg
    obtain ⟨ts, hz, hxy⟩ := hg
    refine ⟨hv, o, x, y, ho, hins, fun hf => ?_, fun hf => ?_, fun m hm' p hp hu => ?_⟩
    · exact absurd (zero_mem hz hf) (by simpa [List.contains_iff_mem] using hxy.1)
    · exact absurd (zero_mem hz hf) (by simpa [List.contains_iff_mem] using hxy.2)
    · have hall := Bool.and_eq_true_iff.mp (List.all_eq_true.mp hm m hm')
      exact ⟨fun hrx hry => side_sound (producers_iff hpx) (producers_iff hpy) hall.1 hp hu hrx hry,
        fun hry hrx => side_sound (producers_iff hpy) (producers_iff hpx) hall.2 hp hu hry hrx⟩
  · cases hm

/-- Under the trusted draw law, the random sources of x are separate from y: no data, no shared
    op (including fresh noise), every unknown parameter a draw independent of y. -/
theorem isolated_sound {ops : List Op} {cs : List Carry} {fixed : List String} {x y : String}
    (h : isolated ops cs fixed x y = true) :
    let ns := ops.map (·.node)
    ¬FromZero ns cs x ∧ ¬FromZero ns cs y ∧
    (∀ c ∈ cs, ¬Reaches ns x c.start ∧ ¬Reaches ns y c.start) ∧
    (∀ t, Reaches ns x t → t ∈ fixed ∨ ∃ n ∈ ns, n.out = t) ∧
    ∀ m ∈ ops, Reaches ns x m.node.out → ¬Reaches ns y m.node.out ∧
      (∀ n ∈ ops, Reaches ns y n.node.out → ∀ p, m.node.param = some p → n.node.param ≠ some p) ∧
      ∀ p, m.node.param = some p → m.unknown = true →
        Slices.Drawn ns p ∧ Independent.{u, v} ns cs (reading m.node y) p := by
  unfold isolated at h
  dsimp only at h
  split at h
  · rename_i px py hpx hpy
    simp only [Bool.and_eq_true, Option.any_eq_true, Bool.not_eq_true', Bool.eq_false_iff, ne_eq, List.contains_iff_mem,
      List.all_eq_true, List.any_eq_true, Bool.or_eq_true, beq_iff_eq, producers_iff hpx, producers_iff hpy] at h
    obtain ⟨⟨⟨⟨ts, hz, hx, hy⟩, hc⟩, ht⟩, hm⟩ := h
    refine ⟨fun hf => hx (zero_mem hz hf), fun hf => hy (zero_mem hz hf), hc, ?_, ?_⟩
    · intro t hr
      exact ht t hr
    · intro m mem hr
      obtain ⟨⟨hne, hs⟩, sep⟩ := (hm m mem).resolve_left (fun hn => hn hr)
      refine ⟨hne, ?_, fun _ hp hu => side_sound (producers_iff hpx) (producers_iff hpy) hs hp hu hr hne⟩
      intro n hn hy p hp hq
      simpa [hy, hp, hq] using sep n hn
  · cases h

end TensorEngine.Core.Product
