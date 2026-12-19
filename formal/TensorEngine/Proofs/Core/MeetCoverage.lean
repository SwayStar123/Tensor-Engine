import TensorEngine.Core.MeetCoverage
import TensorEngine.Proofs.Core.TermEval

namespace TensorEngine.Core.Term.MeetCoverage

variable {p : Program} {r : Report} {i j k : Nat}

private theorem accepted (ok : analyse p = some r) :
    (∀ n < p.dag.term.nodes.size, ∀ a ∈ edges p n, a < n) ∧
    (∀ n < p.dag.term.nodes.size, r.sites[n]? = some (site p (support p) n)) ∧
    r.possible = pairs p.ports := by
  simp only [analyse] at ok
  split at ok
  · rename_i h
    simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
    cases ok
    exact ⟨fun n hn => (h.2 n hn).1, fun n hn => by simp [hn], rfl⟩
  · contradiction

/-- All distinct input pairs are charged, even two slots bound to one tensor. -/
theorem pairs_sound (ok : analyse p = some r) (lt : i < j) (hj : j < p.ports) :
    (i, j) ∈ r.possible := by
  rw [(accepted ok).2.2]
  exact List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj,
    List.mem_map.mpr ⟨i, List.mem_range.mpr lt, rfl⟩⟩

private theorem fixed (ok : analyse p = some r) (hi : i < p.dag.term.nodes.size) :
    (support p).getD i 0 = transfer p ((support p).getD · 0) i := by
  refine build_eq 0 (transfer p) _ (fun n hn f g h => ?_) hi
  unfold transfer
  have eq : ∀ a ∈ edges p n, f a = g a := fun a ha => h a ((accepted ok).1 n hn a ha)
  generalize (own p n).foldl _ _ = seed
  generalize edges p n = es at *
  induction es generalizing seed with
  | nil => rfl
  | cons a es ih =>
    rw [List.foldl_cons, List.foldl_cons, eq a (by simp)]
    exact ih _ (fun x hx => eq x (by simp [hx]))

private theorem union_bit {α : Type} {es : List α} {f : α → Nat} {seed : Nat}
    (h : seed.testBit k ∨ ∃ a ∈ es, (f a).testBit k = true) :
    (es.foldl (fun m a => m ||| f a) seed).testBit k := by
  induction es generalizing seed with
  | nil => simpa using h
  | cons a es ih =>
    apply ih
    simp only [Nat.testBit_or, Bool.or_eq_true]
    simp only [List.mem_cons, or_and_right, exists_or, exists_eq_left] at h
    exact or_assoc.mpr h

/-- One observed read, including auxiliary reads. A dynamic slot may read *any* source
    (in particular every earlier state and every outer argument of nested recurrences). -/
inductive Read (p : Program) (k : Nat) : Nat → Prop
  | ownKey {i : Nat} : k ∈ own p i → Read p k i
  | use {i a : Nat} : a ∈ edges p i → Read p k a → Read p k i

private theorem reads (ok : analyse p = some r) (hi : i < p.dag.term.nodes.size)
    (h : Read p k i) : ((support p).getD i 0).testBit k := by
  induction h with
  | ownKey hk =>
    rw [fixed ok hi]
    apply union_bit
    left
    apply union_bit (f := fun a => 1 <<< a)
    exact .inr ⟨k, hk, by simp [Nat.testBit_shiftLeft]⟩
  | use ha _ ih =>
    rw [fixed ok hi]
    exact union_bit (.inr ⟨_, ha, ih (((accepted ok).1 _ hi _ ha).trans hi)⟩)

/-- At *every* use, even inside another product or row, both sides of any mixed
    moment are in that use's source mask. No distinctness condition on reads. -/
theorem coverage_sound (ok : analyse p = some r) (hi : i < p.dag.term.nodes.size) :
    ∃ s, r.sites[i]? = some s ∧
      (∀ a b, Read p a i → Read p b i → s.sources.testBit a ∧ s.sources.testBit b) ∧
      s.over = axes p.dag i ∧
      (∀ l ∈ axes p.dag i, (if p.features.getD l false then s.feature else s.position) = true) ∧
      s.horizon = loop (p.dag.nd i) ∧ s.mixture = row p.dag i := by
  refine ⟨_, (accepted ok).2.1 i hi, fun _ _ ha hb => ⟨reads ok hi ha, reads ok hi hb⟩,
    rfl, ?_, rfl, rfl⟩
  intro l hl
  split
  · exact List.any_eq_true.mpr ⟨l, hl, by assumption⟩
  · exact List.any_eq_true.mpr ⟨l, hl, by simp_all⟩

private theorem collected {s : Site} (hs : r.sites[i]? = some s)
    (test : Site → Bool) (ht : test s) (hk : s.sources.testBit k) :
    (collect r test).testBit k := by
  apply union_bit (f := fun x : Site => if test x then x.sources else 0)
  exact .inr ⟨s, List.mem_of_getElem? (by simpa using hs), by simp [ht, hk]⟩

/-- Each reduced feature charges all the input's axes, every loop its layer or
    memory, and every position read its mean and all cross-position pairs. -/
theorem obligations_sound (ok : analyse p = some r) (hi : i < p.dag.term.nodes.size)
    (hk : Read p k i) :
    (∀ l ∈ axes p.dag i, p.features.getD l false → r.along.testBit k) ∧
    (loop (p.dag.nd i) = .layer → r.layers.testBit k) ∧
    ((loop (p.dag.nd i) = .memory ∨ ∃ l ∈ axes p.dag i, p.features.getD l false = false) →
      r.means.testBit k ∧ r.across = pairs p.ports) := by
  obtain ⟨s, hs, cover, _, axis, loopEq, _⟩ := coverage_sound ok hi
  have bit := (cover k k hk hk).1
  refine ⟨fun l hl h => collected hs _ (by simpa [h] using axis l hl) bit,
    fun h => collected hs _ (by simp [loopEq, h, show (Loop.layer == Loop.layer) = true from rfl]) bit, fun h => ?_⟩
  have hm : r.means.testBit k := by
    refine collected hs _ ?_ bit
    rcases h with h | ⟨l, hl, h⟩
    · simp [loopEq, h, show (Loop.memory == Loop.memory) = true from rfl]
    · have hp : s.position := by simpa [h] using axis l hl
      simp [hp]
  have nz : r.means ≠ 0 := by
    intro hz
    simp [hz] at hm
  exact ⟨hm, by simp [Report.across, nz, (accepted ok).2.2]⟩

/-- The effective horizon of a moment is a declaration at the outer recurrence
    only; it is not inferred from a row normaliser, nor a theorem about decay. -/
theorem memory_sound (ok : analyse p = some r) (hi : i < p.dag.term.nodes.size)
    {s} (hs : r.sites[i]? = some s) :
    (s.horizon = .memory ↔ ∃ ls args st slots nx out,
      p.dag.nd i = .recur ls args st slots nx out) ∧
    (s.effective = true ↔ p.hasCoherence = true ∧ i = p.dag.term.root) := by
  rw [(accepted ok).2.1 i hi] at hs
  cases hs
  constructor
  · change loop (p.dag.nd i) = .memory ↔ _
    cases p.dag.nd i <;> simp [loop]
  · simp [site]

/-- Opaque extension: a function of actual ordered children and local resources, no
    placeholder values. Slots can depend on the entire execution's external inputs. -/
def Executes {α β : Type} (p : Program) (fn : Nat → List α → List β → α)
    (env : Nat → β) (y : Nat → α) : Prop :=
  ∀ n < p.dag.term.nodes.size, y n = fn n ((edges p n).map y) ((own p n).map env)

/-- No evaluation (even of a mask, movement, or auxiliary) can change on an
    unreported source alone. This is NOT a statistical independence test. -/
theorem evaluation_sound {α β : Type} {fn : Nat → List α → List β → α}
    {env env' : Nat → β} {y y' : Nat → α} (ok : analyse p = some r)
    (run : Executes p fn env y) (run' : Executes p fn env' y')
    (hi : i < p.dag.term.nodes.size) {s} (hs : r.sites[i]? = some s)
    (same : ∀ a, s.sources.testBit a → env a = env' a) : y i = y' i := by
  rw [(accepted ok).2.1 i hi] at hs
  cases hs
  suffices ∀ n < p.dag.term.nodes.size, (∀ a, Read p a n → env a = env' a) → y n = y' n from
    this i hi fun a h => same a (reads ok hi h)
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro hn eq
    rw [run n hn, run' n hn]
    congr 1
    · exact List.map_congr_left fun a ha =>
        let h := (accepted ok).1 n hn a ha
        ih a h (h.trans hn) fun b hb => eq b (.use ha hb)
    · exact List.map_congr_left fun a ha => eq a (.ownKey ha)

variable {t : Valued} {env : Env ℝ} {y : Nat → Tensor ℝ}

/-- The fragment required of a row's execution; at unsupported nodes (e.g. Cat)
    the actual tensor is unconstrained, not Term.eval's placeholder. -/
def Fragment (t : Valued) (env : Env ℝ) (y : Nat → Tensor ℝ) : Prop :=
  ∀ n, (match t.nd n with
    | .co _ "div" [_,_] | .co _ "mul" [_,_] | .co _ "sub" [_,_] | .co _ "exp" [_]
    | .ein .. | .stop .. => True
    | .red .. => t.val n = .how .sum ∨ t.val n = .how .max
    | _ => False) → y n = t.step env y n

theorem fragment_eval (ht : t.evaluable) : Fragment t env (t.v env) := by
  intro n hn
  apply t.v_fix ht
  by_contra h
  simp [Valued.nd, node, Array.getD, h] at hn

/-- The labels reported for an additive reduction or contraction really index
    its sum, even away from the final instruction. -/
theorem reductions_sound (ok : analyse p = some r) (hi : i < p.dag.term.nodes.size)
    {s : Site} (hs : r.sites[i]? = some s) (run : Fragment p.dag env y) :
    (∀ ls over a b, p.dag.nd i = .red ls over a b → p.dag.val i = .how .sum →
      s.over = over ∧ y i = boxSum env.ext s.over (y a)) ∧
    (∀ ls args, p.dag.nd i = .ein ls args →
      (∀ l, l ∈ s.over ↔ (∃ a ∈ args, l ∈ p.dag.labelsOf a) ∧ l ∉ ls) ∧
      y i = boxSum env.ext s.over (fun c => prodList (args.map (y · c)))) := by
  rw [(accepted ok).2.1 i hi] at hs
  cases hs
  constructor
  · intro ls over a b h hv
    rw [run i (by simp [h, hv])]
    simp only [site, axes, h, Valued.step, hv, and_self]
  · intro ls args h
    rw [run i (by simp [h])]
    simp [site, axes, h, Valued.step, Valued.mem_summed]

noncomputable def probabilities (ext : Nat → Nat) (l : Nat) (z : Tensor ℝ) : Tensor ℝ :=
  let e := fun c => Real.exp (z c - boxMax ext [l] z c)
  fun c => e c / boxSum ext [l] e c

private theorem normalized_sound (run : Fragment t env y) {l w v : Nat} {q : Row}
    (h : normalized t l w v = some q) :
    q.axis = l ∧ q.weight = w ∧ q.value = v ∧
    y w = probabilities env.ext l (y q.logits) := by
  unfold normalized at h
  repeat' first | contradiction | split at h
  rename_i _ _ e d hw _ _ _ k a hd hdv _ _ b he _ _ z s hb _ _ u hs _ _ _ j x hu huv eq
  simp only [Bool.and_eq_true, beq_iff_eq] at eq
  obtain ⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, _⟩, _⟩ := eq
  cases h
  refine ⟨rfl, rfl, rfl, ?_⟩
  rw [run w (by simp [hw])]
  simp only [Valued.step, hw, Fn.ofName, Fn.apply, List.map_cons, List.map_nil]
  rw [run d (by simp [hd, hdv])]
  simp only [Valued.step, hd, hdv]
  rw [run e (by simp [he])]
  simp only [Valued.step, he, Fn.ofName, Fn.apply, List.map_cons, List.map_nil]
  rw [run b (by simp [hb])]
  simp only [Valued.step, hb, Fn.ofName, Fn.apply, List.map_cons, List.map_nil]
  rw [run s (by simp [hs])]
  simp only [Valued.step, hs]
  rw [run u (by simp [hu, huv])]
  simp only [Valued.step, hu, huv]
  rfl


private theorem weighted_sound (run : Fragment t env y) {l a b : Nat} {q : Row}
    (h : weighted t l a b = some q) :
    q.axis = l ∧ y q.weight = probabilities env.ext l (y q.logits) ∧
    (fun c => y q.weight c * y q.value c) = (fun c => y a c * y b c) := by
  unfold weighted at h
  split at h
  · rename_i r hr
    cases h
    obtain ⟨hl, hw, hv, hwgt⟩ := normalized_sound run hr
    rw [hw, hv]
    exact ⟨hl, hwgt, rfl⟩
  · obtain ⟨hl, hw, hv, hwgt⟩ := normalized_sound run h
    rw [hw, hv]
    exact ⟨hl, hwgt, funext fun _ => mul_comm _ _⟩

/-- Consumer identity at precisely the reported reduction, including order of
    operands, logits, and the denominator's axis and extent. -/
theorem mixture_sound (ok : analyse p = some r) (hi : i < p.dag.term.nodes.size)
    {s : Site} (hs : r.sites[i]? = some s) {q : Row} (hq : s.mixture = some q)
    (run : Fragment p.dag env y) :
    y q.weight = probabilities env.ext q.axis (y q.logits) ∧
    y i = boxSum env.ext [q.axis] (fun c => y q.weight c * y q.value c) := by
  rw [(accepted ok).2.1 i hi] at hs
  cases hs
  change row p.dag i = some q at hq
  unfold row at hq
  split at hq
  · split at hq
    · rename_i _ _ l m hi' _ _ _ w v hm hv
      obtain ⟨hl, hwgt, prod⟩ := weighted_sound run hq
      rw [hl, prod]
      refine ⟨hwgt, ?_⟩
      rw [run i (by simp [hi', hv])]
      simp only [Valued.step, hi', hv]
      rw [run m (by simp [hm])]
      simp only [Valued.step, hm, Fn.ofName, Fn.apply, List.map_cons, List.map_nil]
    · contradiction
  · split at hq
    · rename_i _ ls w v hi' _ l he
      obtain ⟨hl, hwgt, prod⟩ := weighted_sound run hq
      rw [hl, prod]
      refine ⟨hwgt, ?_⟩
      rw [run i (by simp [hi'])]
      simp [Valued.step, hi', he, prodList]
    · contradiction
  · contradiction

/-- Normalisation of this very row at every coordinate on a nonempty finite-real
    execution. The all-masked case is not such an execution. -/
theorem mass_sound (ok : analyse p = some r) (hi : i < p.dag.term.nodes.size)
    {s : Site} (hs : r.sites[i]? = some s) {q : Row} (hq : s.mixture = some q)
    (run : Fragment p.dag env y) (nonempty : 0 < env.ext q.axis) (c : Coord) :
    boxSum env.ext [q.axis] (y q.weight) c = 1 := by
  rw [(mixture_sound ok hi hs hq run).1]
  simp only [probabilities, boxSum_cons, boxSum_nil, Coord.set_set]
  rw [← Finset.sum_div]
  exact div_self (Finset.sum_pos (fun _ _ => Real.exp_pos _)
    (Finset.nonempty_range_iff.mpr nonempty.ne')).ne'

#print axioms mass_sound
#print axioms coverage_sound
#print axioms obligations_sound
#print axioms memory_sound
#print axioms pairs_sound
#print axioms evaluation_sound
#print axioms fragment_eval
#print axioms reductions_sound
#print axioms mixture_sound
end TensorEngine.Core.Term.MeetCoverage
