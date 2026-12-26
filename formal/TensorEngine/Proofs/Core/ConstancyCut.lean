/- Soundness of the constancy cut (`Core/ConstancyCut.lean`).

   A path (`Path`) runs from a tensor along graph edges (`Edge`: an op's input to its output, an update to its stream
   start) to a root (a loss input), both ends included; cycles are allowed. Theorems: `cutUses_iff` (a use is reported
   exactly where it is a parameter use and every path from it to a loss input passes a tensor read constant),
   `edge_iff` (the edges are the ops' input and update edges), `hit_sound` (each such path has a tensor taking one
   value over every admissible scalar model sharing the powers, `constant_sound`), and `loss_eq` (two finite executions
   whose events at reported uses may differ, bound to the graph's edges and to admissible models, agree at every loss
   input). Not covered: that the executed per-use gradient satisfies `loss_eq`'s binding (the scalar models represent a
   perturbation of one use with the others and every stop held). -/
import TensorEngine.Core.ConstancyCut
import TensorEngine.Proofs.Core.Constancy

namespace TensorEngine.Core.Constancy.Cut

/-- An edge from `x` into `y`. -/
def Edge (G : List Wire) (x y : Nat) : Prop := ∃ e ∈ G, e.1 = y ∧ x ∈ e.2

theorem edge_iff (ops : List Op) (x y : Nat) :
    Edge (wires ops) x y ↔
      (∃ o ∈ ops, o.out = y ∧ x ∈ o.ins) ∨ (∃ o ∈ ops, o.update = some y ∧ o.out = x) := by
  unfold wires
  constructor
  · rintro ⟨e, he, hy, hx⟩
    rcases List.mem_append.mp he with h | h
    · obtain ⟨o, ho, rfl⟩ := List.mem_map.mp h
      exact .inl ⟨o, ho, hy, hx⟩
    · obtain ⟨o, ho, hu⟩ := List.mem_filterMap.mp h
      obtain ⟨s, hs, rfl⟩ := Option.map_eq_some_iff.mp hu
      subst hy
      exact .inr ⟨o, ho, hs, (List.mem_singleton.mp hx).symm⟩
  · rintro (⟨o, ho, hy, hx⟩ | ⟨o, ho, hy, rfl⟩)
    · exact ⟨(o.out, o.ins), List.mem_append.mpr (.inl (List.mem_map.mpr ⟨o, ho, rfl⟩)), hy, hx⟩
    · exact ⟨(y, [o.out]), List.mem_append.mpr (.inr (List.mem_filterMap.mpr ⟨o, ho, by simp [hy]⟩)), rfl,
        List.mem_singleton_self _⟩

/-- A path from `x` to a root, its tensors in order. -/
inductive Path (G : List Wire) (R : List Nat) : Nat → List Nat → Prop
  | root {x} : x ∈ R → Path G R x [x]
  | cons {x y p} : Edge G x y → Path G R y p → Path G R x (x :: p)

/-- Some path from `x` passes no marked tensor. -/
def Escapes (G : List Wire) (R : List Nat) (b : Nat → Bool) (x : Nat) : Prop :=
  ∃ p, Path G R x p ∧ ∀ z ∈ p, b z = false

/-- Every path from `x` passes a marked tensor. -/
def Covered (G : List Wire) (R : List Nat) (b : Nat → Bool) (x : Nat) : Prop :=
  ∀ p, Path G R x p → ∃ z ∈ p, b z = true

variable {G : List Wire} {R : List Nat} {b : Nat → Bool}

private theorem mem_keep {xs : List Nat} {x : Nat} : x ∈ keep b xs ↔ x ∈ xs ∧ b x = false := by
  simp [keep]

/-- The loop keeps what it has, adds only escaping tensors, and ends closed under every wire it was given. -/
private theorem work_spec (n : Nat) (todo : List Wire) (seen : List Nat) (len : todo.length ≤ n)
    (sub : ∀ e ∈ todo, e ∈ G) (ok : ∀ x ∈ seen, Escapes G R b x) :
    (∀ x ∈ seen, x ∈ work b n todo seen) ∧ (∀ x ∈ work b n todo seen, Escapes G R b x) ∧
    (∀ e ∈ todo, e.1 ∈ work b n todo seen → ∀ x ∈ e.2, b x = false → x ∈ work b n todo seen) := by
  induction n generalizing todo seen with
  | zero =>
    obtain rfl : todo = [] := List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero len)
    exact ⟨fun _ hx => hx, ok, by simp⟩
  | succ n ih =>
    cases hf : todo.find? (fun e => decide (e.1 ∈ seen)) with
    | none =>
      simp only [work, hf]
      refine ⟨fun _ hx => hx, ok, fun e he ho => ?_⟩
      exact absurd ho (by simpa using List.find?_eq_none.mp hf e he)
    | some e =>
      have he : e ∈ todo := List.mem_of_find?_eq_some hf
      have ho : e.1 ∈ seen := by simpa using List.find?_some hf
      have shorter : (todo.erase e).length ≤ n := by
        rw [List.length_erase_of_mem he]
        omega
      have sub' : ∀ f ∈ todo.erase e, f ∈ G := fun f h => sub f (List.mem_of_mem_erase h)
      have ok' : ∀ x ∈ keep b e.2 ++ seen, Escapes G R b x := by
        intro x hx
        rcases List.mem_append.mp hx with hk | hs
        · obtain ⟨hi, hb⟩ := mem_keep.mp hk
          obtain ⟨p, hp, hopen⟩ := ok _ ho
          refine ⟨x :: p, .cons ⟨e, sub e he, rfl, hi⟩ hp, fun z hz => ?_⟩
          rcases List.mem_cons.mp hz with rfl | hz
          · exact hb
          · exact hopen z hz
        · exact ok _ hs
      obtain ⟨persist, sound, closed⟩ := ih _ _ shorter sub' ok'
      simp only [work, hf]
      refine ⟨fun _ hx => persist _ (List.mem_append.mpr (.inr hx)), sound, fun f hm hout x hx hb => ?_⟩
      by_cases eq : f = e
      · subst f
        exact persist _ (List.mem_append.mpr (.inl (mem_keep.mpr ⟨hx, hb⟩)))
      · exact closed f ((List.mem_erase_of_ne eq).mpr hm) hout x hx hb

private theorem live_spec (G : List Wire) (R : List Nat) (b : Nat → Bool) :
    (∀ x ∈ keep b R, x ∈ live G R b) ∧ (∀ x ∈ live G R b, Escapes G R b x) ∧
    (∀ e ∈ G, e.1 ∈ live G R b → ∀ x ∈ e.2, b x = false → x ∈ live G R b) := by
  refine work_spec (G := G) G.length G (keep b R) le_rfl (fun _ h => h) fun x hx => ?_
  obtain ⟨hr, hb⟩ := mem_keep.mp hx
  exact ⟨[x], .root hr, by simp [hb]⟩

private theorem back {x y : Nat} (he : Edge G x y) (hy : y ∈ live G R b) (hx : b x = false) : x ∈ live G R b := by
  obtain ⟨e, hm, rfl, hi⟩ := he
  exact (live_spec G R b).2.2 e hm hy x hi hx

theorem live_iff (G : List Wire) (R : List Nat) (b : Nat → Bool) (x : Nat) :
    x ∈ live G R b ↔ Escapes G R b x := by
  refine ⟨(live_spec G R b).2.1 x, ?_⟩
  rintro ⟨p, hp, hf⟩
  induction hp with
  | root hr => exact (live_spec G R b).1 _ (mem_keep.mpr ⟨hr, hf _ (by simp)⟩)
  | cons he _ ih => exact back he (ih fun y hy => hf y (List.mem_cons_of_mem _ hy)) (hf _ (by simp))

theorem covered_iff (G : List Wire) (R : List Nat) (b : Nat → Bool) (x : Nat) :
    x ∉ live G R b ↔ Covered G R b x := by
  rw [live_iff]
  constructor
  · intro h p hp
    by_contra hit
    exact h ⟨p, hp, fun z hz => by simpa using fun hz' => hit ⟨z, hz, hz'⟩⟩
  · rintro h ⟨p, hp, hf⟩
    obtain ⟨z, hz, hit⟩ := h p hp
    simp [hf z hz] at hit

/-- The reported uses are exactly the parameter uses every path from which to a loss input passes a tensor read
    constant. -/
theorem cutUses_iff {ns : List Node} {ops : List Op} {xs : List Nat} (hr_run : cutUses ns ops R = some xs)
    (u : Nat) : u ∈ xs ↔ (∃ o ∈ ops, o.param = true ∧ o.out = u) ∧ Covered (wires ops) R (mask ns) u := by
  unfold cutUses at hr_run
  split at hr_run
  · cases hr_run
    simp [sites, covered_iff, and_assoc, mask]
  · contradiction

private theorem wf_of_run {ns : List Node} {ops : List Op} {xs : List Nat} (hr_run : cutUses ns ops R = some xs) :
    wellFormed ns = true := by
  by_contra h
  simp [cutUses, h] at hr_run

/-- Every path from a reported use to a loss input has a node, fixed before the models, taking one value over every
    admissible scalar model sharing the powers. -/
theorem hit_sound {ns : List Node} {ops : List Op} {xs : List Nat} {u : Nat} (hr_run : cutUses ns ops R = some xs)
    (hr_use : u ∈ xs) {p : List Nat} (hd_path : Path (wires ops) R u p) :
    ∃ k ∈ p, k < ns.length ∧ ∀ M N : Model, Admissible M ns → Admissible N ns → M.ρ = N.ρ →
      (values M ns).getD k 0 = (values N ns).getD k 0 := by
  obtain ⟨k, hk, hc⟩ := ((cutUses_iff hr_run u).mp hr_use).2 p hd_path
  simp only [mask, maskOf, Bool.and_eq_true, decide_eq_true_eq] at hc
  exact ⟨k, hk, hc.1, fun _ _ hm hn hρ => constant_sound (wf_of_run hr_run) hm hn hρ hc.1 hc.2⟩

/-- Coordinatewise, two evaluations are the node `k`'s values in admissible models sharing the powers. -/
def Represented {A : Type} (ns : List Node) (k : Nat) (x y : A → ℝ) : Prop :=
  ∀ c, ∃ M N : Model, Admissible M ns ∧ Admissible N ns ∧ M.ρ = N.ρ ∧
    x c = (values M ns).getD k 0 ∧ y c = (values N ns).getD k 0

private theorem fixed {A : Type} {ns : List Node} {k : Nat} {x y : A → ℝ} (hw : wellFormed ns = true)
    (h : Represented ns k x y) (hb : mask ns k = true) : x = y := by
  simp only [mask, maskOf, Bool.and_eq_true, decide_eq_true_eq] at hb
  funext c
  obtain ⟨M, N, hm, hn, hρ, hx, hy⟩ := h c
  exact hx.trans ((constant_sound hw hm hn hρ hb.1 hb.2).trans hy.symm)

/-- Two finite executions agree at every loss input event: events `i < n` labelled by tensors, each read from earlier
    events along graph edges (`hd_read`), each represented by admissible models (`hd_bind`), and computed by one local
    rule in both away from the reported uses (`hd_step`); at reported uses they may differ arbitrarily. -/
theorem loss_eq {A : Type} {ns : List Node} {ops : List Op} {xs : List Nat} (hr_run : cutUses ns ops R = some xs)
    (n : Nat) (label : Nat → Nat) (args : Nat → List Nat) (fn : Nat → List (A → ℝ) → A → ℝ) (v w : Nat → A → ℝ)
    (hd_read : ∀ i < n, ∀ j ∈ args i, j < i ∧ Edge (wires ops) (label j) (label i))
    (hd_bind : ∀ i < n, Represented ns (label i) (v i) (w i))
    (hd_step : ∀ i < n, label i ∉ xs → v i = fn i ((args i).map v) ∧ w i = fn i ((args i).map w)) :
    ∀ i < n, label i ∈ R → v i = w i := by
  have hw := wf_of_run hr_run
  have aux : ∀ i < n, label i ∈ live (wires ops) R (mask ns) → v i = w i := by
    intro i
    induction i using Nat.strong_induction_on with
    | h i ih =>
      intro hi hl
      have notCut : label i ∉ xs := fun hu => (covered_iff _ _ _ _).mpr ((cutUses_iff hr_run _).mp hu).2 hl
      obtain ⟨hv, hw'⟩ := hd_step i hi notCut
      have parents : (args i).map v = (args i).map w := by
        refine List.map_congr_left fun j hj => ?_
        obtain ⟨hlt, he⟩ := hd_read i hi j hj
        cases hb : mask ns (label j) with
        | true => exact fixed hw (hd_bind j (hlt.trans hi)) hb
        | false => exact ih j hlt (hlt.trans hi) (back he hl hb)
      rw [hv, hw', parents]
  intro i hi hr
  cases hb : mask ns (label i) with
  | true => exact fixed hw (hd_bind i hi) hb
  | false => exact aux i hi ((live_spec _ _ _).1 _ (mem_keep.mpr ⟨hr, hb⟩))

end TensorEngine.Core.Constancy.Cut
