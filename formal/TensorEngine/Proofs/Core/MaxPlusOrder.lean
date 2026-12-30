/- What `MaxPlus.solve`'s values (`Core/MaxPlus.lean`) mean for gradient sizes: the certificate's backward sweep
   (`Core/StepCoef.lean`) reads each tensor's gradient order as its least solution. A realization gives each node a size
   at width `n` (a gradient's norm), each edge a contribution size and each node a seed size.

   Above (`upTo_least`): where each edge's contribution is at most a constant times `n^gain` times its source's size
   and each node's size at most its seed's plus the contributions of an acyclic choice of edges (the chain rule's
   terms; the triangle inequality), every node is `O(n^v)`. Below (`atLeast_tight`): every finite value is a seed plus
   a path of tight edges (`solve_reached`, `reach_tight`); on a set of nodes closed under edge sources, where every
   tight edge and seed into it is attained and passes into its target, every finite value's node is `Ω(n^v)`. A part
   passes where it is the only one at its order (`passes_dominant`, from the reverse triangle inequality) or a stated
   noncancellation says so. A node outside the rows fed by such contributions (a parameter's gradient from its uses):
   `upTo_fan`, `atLeast_step`.

   Not proved here, and trusted where the checker reads them: that the rows are the network's chain-rule terms and a
   credited claim's bound holds of its row's size (the realization), seeds' attainment, passing under a tie (and under
   strict dominance: `passes_dominant` is not yet composed), tight rows without claims (stream edges, claimless
   readings), and claims a what-if accepts. -/
import TensorEngine.Proofs.Core.MaxPlus
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics

open Filter

namespace TensorEngine.Core.MaxPlus

/-! ### Every finite value is reached -/

/-- A value's derivation: a seed, or a reached source plus an edge's gain. -/
inductive Reach (es : List Edge) (seeds : Values) : Nat → Rat → Prop
  | seed {i : Nat} {a : Rat} : seeds.at i = some a → Reach es seeds i a
  | step {e : Edge} {a : Rat} : e ∈ es → Reach es seeds e.src a → Reach es seeds e.dst (a + e.gain)

/-- Every finite value of `v` is reached. -/
def Reached (es : List Edge) (seeds v : Values) : Prop := ∀ i a, v.at i = some a → Reach es seeds i a

theorem omax_cases (a b : Option Rat) : omax a b = a ∨ omax a b = b := by
  unfold omax
  split <;> simp

theorem relax_reached {es : List Edge} {seeds : Values} :
    ∀ (l : List Edge) (v : Values), (∀ e ∈ l, e ∈ es) → Reached es seeds v → Reached es seeds (relax l v)
  | [], _, _, h => h
  | e :: l, v, hl, h => by
    refine relax_reached l _ (fun e' he' => hl e' (List.mem_cons_of_mem _ he')) (fun i a hi => ?_)
    rw [at_set] at hi
    split at hi
    · next hj =>
      obtain ⟨rfl, -⟩ := hj
      rcases omax_cases (v.at e.dst) (e.sends v) with ho | ho <;> rw [ho] at hi
      · exact h _ _ hi
      · unfold Edge.sends at hi
        cases hs : v.at e.src with
        | none => simp [hs] at hi
        | some b =>
          simp only [hs, Option.map_some, Option.some.injEq] at hi
          exact hi ▸ .step (hl e List.mem_cons_self) (h _ _ hs)
    · exact h _ _ hi

theorem iterate_reached {es : List Edge} {seeds : Values} :
    ∀ (n : Nat) (v : Values), Reached es seeds v → Reached es seeds (iterate es n v)
  | 0, _, h => h
  | n + 1, v, h => by
    unfold iterate
    simp only
    split
    · exact h
    · exact iterate_reached n _ (relax_reached es v (fun _ he => he) h)

/-- Every finite value of a solution is a seed plus a path's gains. -/
theorem solve_reached {es : List Edge} {seeds v : Values} (h : solve es seeds = some v) : Reached es seeds v := by
  unfold solve at h
  simp only at h
  split at h
  · rw [← Option.some.inj h]
    exact iterate_reached _ _ fun _ _ hi => .seed hi
  · exact absurd h (by simp)

/-- A reached value is at most any values meeting the rows and seeds. -/
theorem reach_le {es : List Edge} {seeds v : Values} (hr : Rows es v) (hs : Below seeds v) {i : Nat} {a : Rat}
    (h : Reach es seeds i a) : ole (some a) (v.at i) = true := by
  induction h with
  | seed hi => exact hi ▸ hs _
  | step he _ ih => exact ole_trans (by simpa [Edge.sends, ole] using
      (show ole (some (_ + _)) ((v.at _).map (· + _)) = true from by
        cases hv : v.at _ <;> simp_all [ole])) (hr _ he)

/-- `v`'s value at `i` comes from a seed or an edge at `v` itself: a tight seed, or a tight edge from a node holding
    its value. -/
def Tight (es : List Edge) (seeds v : Values) (P : Nat → Prop) : Prop :=
  (∀ i a, seeds.at i = some a → v.at i = some a → P i) ∧
  ∀ e ∈ es, ∀ b, v.at e.src = some b → v.at e.dst = some (b + e.gain) → P e.src → P e.dst

/-- A property every tight seed has and every tight edge carries holds at every finite value of a reached solution. -/
theorem reach_tight {es : List Edge} {seeds v : Values} {P : Nat → Prop} (hr : Rows es v) (hs : Below seeds v)
    (ht : Tight es seeds v P) {i : Nat} {a : Rat} (h : Reach es seeds i a) (hv : v.at i = some a) : P i := by
  induction h with
  | seed hi => exact ht.1 _ _ hi hv
  | @step e a' he hsrc ih =>
    have hle := reach_le hr hs hsrc
    cases hb : v.at e.src with
    | none => simp [hb, ole] at hle
    | some b =>
      have hab : a' ≤ b := by simpa [hb, ole] using hle
      have hrow := hr e he
      simp only [Edge.sends, hb, Option.map_some, hv, ole, decide_eq_true_eq] at hrow
      have hba : b = a' := le_antisymm (by linarith) hab
      subst hba
      exact ht.2 e he _ hb hv (ih hb)

/-! ### Sizes -/

/-- `f` is at most a constant times `n^a` from some `n` on; with no value, at most zero. -/
def UpTo (f : ℕ → ℝ) : Option ℚ → Prop
  | none => ∀ᶠ n : ℕ in atTop, f n ≤ 0
  | some a => ∃ C, ∀ᶠ n : ℕ in atTop, f n ≤ C * (n : ℝ) ^ (a : ℝ)

/-- `f` is at least a positive constant times `n^a` from some `n` on. -/
def AtLeast (f : ℕ → ℝ) (a : ℚ) : Prop := ∃ c > 0, ∀ᶠ n : ℕ in atTop, c * (n : ℝ) ^ (a : ℝ) ≤ f n

/-- A realization of rows `es`: each node's size, each edge's contribution (by its index in `es`) and each node's
    seed, at width `n`. -/
structure Sizes where
  node : Nat → ℕ → ℝ
  flow : Nat → ℕ → ℝ
  seed : Nat → ℕ → ℝ

/-- The contributions of the edges `terms` sends node `i`. -/
def Sizes.into (s : Sizes) (es : List Edge) (terms : List Nat) (i : Nat) (n : ℕ) : ℝ :=
  ((terms.filter fun k => (es[k]?.map (·.dst)) == some i).map (s.flow · n)).sum

/-- What the upper claims give: node sizes are norms, each contribution at most a constant times `n^gain` times its
    source's size, each seed within its value, and each node's size at most its seed's plus the contributions of the
    edges `terms` (acyclic: each from a node of lower `rank`) send it. -/
structure Bounded (s : Sizes) (es : List Edge) (seeds : Values) (terms : List Nat) (rank : Nat → Nat) : Prop where
  node_nonneg : ∀ i n, 0 ≤ s.node i n
  seed : ∀ i, UpTo (s.seed i) (seeds.at i)
  row : ∀ k e, es[k]? = some e → ∃ C, ∀ᶠ n : ℕ in atTop, s.flow k n ≤ C * (n : ℝ) ^ (e.gain : ℝ) * s.node e.src n
  acyclic : ∀ k ∈ terms, ∀ e, es[k]? = some e → rank e.src < rank e.dst
  fan : ∀ i n, s.node i n ≤ s.seed i n + s.into es terms i n

theorem upTo_mono {f g : ℕ → ℝ} {o : Option ℚ} (h : ∀ᶠ n : ℕ in atTop, f n ≤ g n) (hg : UpTo g o) : UpTo f o := by
  cases o with
  | none => exact (h.and hg).mono fun _ hn => hn.1.trans hn.2
  | some a =>
    obtain ⟨C, hC⟩ := hg
    exact ⟨C, (h.and hC).mono fun _ hn => hn.1.trans hn.2⟩

private theorem rpow_nonneg' (n : ℕ) (a : ℝ) : 0 ≤ (n : ℝ) ^ a := Real.rpow_nonneg (Nat.cast_nonneg n) a

theorem upTo_nonneg {f : ℕ → ℝ} {a : ℚ} (h : UpTo f (some a)) :
    ∃ C, 0 ≤ C ∧ ∀ᶠ n : ℕ in atTop, f n ≤ C * (n : ℝ) ^ (a : ℝ) := by
  obtain ⟨C, hC⟩ := h
  exact ⟨max C 0, le_max_right _ _, hC.mono fun n hn =>
    hn.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (rpow_nonneg' n _))⟩

/-- A larger value bounds what a smaller one does. -/
theorem upTo_ole {f : ℕ → ℝ} {o o' : Option ℚ} (ho : ole o o' = true) (h : UpTo f o) : UpTo f o' := by
  cases o with
  | none =>
    cases o' with
    | none => exact h
    | some a => exact ⟨0, h.mono fun _ hn => by simpa using hn⟩
  | some b =>
    cases o' with
    | none => simp [ole] at ho
    | some a =>
      have hba : (b : ℝ) ≤ a := by exact_mod_cast (by simpa [ole] using ho : b ≤ a)
      obtain ⟨C, hC0, hC⟩ := upTo_nonneg h
      refine ⟨C, (hC.and (eventually_ge_atTop 1)).mono fun n hn => hn.1.trans ?_⟩
      exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le (by exact_mod_cast hn.2) hba) hC0

theorem upTo_add {f g : ℕ → ℝ} {o : Option ℚ} (hf : UpTo f o) (hg : UpTo g o) : UpTo (fun n => f n + g n) o := by
  cases o with
  | none => exact (hf.and hg).mono fun _ hn => by linarith [hn.1, hn.2]
  | some a =>
    obtain ⟨C, hC⟩ := hf
    obtain ⟨D, hD⟩ := hg
    exact ⟨C + D, (hC.and hD).mono fun _ hn => by linarith [hn.1, hn.2]⟩

theorem upTo_zero (o : Option ℚ) : UpTo (fun _ => 0) o := by
  cases o with
  | none => exact Eventually.of_forall fun _ => le_rfl
  | some a => exact ⟨0, Eventually.of_forall fun _ => by simp⟩

theorem upTo_sum {ι : Type} {g : ι → ℕ → ℝ} {o : Option ℚ} :
    ∀ (l : List ι), (∀ k ∈ l, UpTo (g k) o) → UpTo (fun n => (l.map (g · n)).sum) o
  | [], _ => by simpa using upTo_zero o
  | k :: l, h => by
    simpa using upTo_add (h k List.mem_cons_self) (upTo_sum l fun k' hk => h k' (List.mem_cons_of_mem _ hk))

/-- An edge's contribution is bounded by what it sends at its source's value. -/
theorem flow_upTo {s : Sizes} {v : Values} {k : Nat} {e : Edge} (hnode : ∀ n, 0 ≤ s.node e.src n)
    (hrow : ∃ C, ∀ᶠ n : ℕ in atTop, s.flow k n ≤ C * (n : ℝ) ^ (e.gain : ℝ) * s.node e.src n)
    (hsrc : UpTo (s.node e.src) (v.at e.src)) : UpTo (s.flow k) (e.sends v) := by
  obtain ⟨C, hC⟩ := hrow
  unfold Edge.sends
  cases hv : v.at e.src with
  | none =>
    rw [hv] at hsrc
    refine (hC.and hsrc).mono fun n hn => ?_
    have h0 : s.node e.src n = 0 := le_antisymm hn.2 (hnode n)
    simpa [h0] using hn.1
  | some b =>
    rw [hv] at hsrc
    obtain ⟨D, hD0, hD⟩ := upTo_nonneg hsrc
    refine ⟨max C 0 * D, (hC.and (hD.and (eventually_gt_atTop 0))).mono fun n hn => ?_⟩
    have hpos : (0 : ℝ) < n := by exact_mod_cast hn.2.2
    have hpow : (n : ℝ) ^ (((b + e.gain : ℚ)) : ℝ) = (n : ℝ) ^ (b : ℝ) * (n : ℝ) ^ (e.gain : ℝ) := by
      push_cast
      exact Real.rpow_add hpos _ _
    have hg : 0 ≤ max C 0 * (n : ℝ) ^ (e.gain : ℝ) := mul_nonneg (le_max_right _ _) (rpow_nonneg' n _)
    calc s.flow k n ≤ C * (n : ℝ) ^ (e.gain : ℝ) * s.node e.src n := hn.1
      _ ≤ max C 0 * (n : ℝ) ^ (e.gain : ℝ) * s.node e.src n :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (le_max_left _ _) (rpow_nonneg' n _)) (hnode n)
      _ ≤ max C 0 * (n : ℝ) ^ (e.gain : ℝ) * (D * (n : ℝ) ^ (b : ℝ)) := mul_le_mul_of_nonneg_left hn.2.1 hg
      _ = max C 0 * D * (n : ℝ) ^ (((b + e.gain : ℚ)) : ℝ) := by rw [hpow]; ring

/-- Above: at any values meeting the rows and seeds, every node's size is `O(n^v)`. -/
theorem upTo_rows {s : Sizes} {es : List Edge} {seeds v : Values} {terms : List Nat} {rank : Nat → Nat}
    (hb : Bounded s es seeds terms rank) (hr : Rows es v) (hs : Below seeds v) (i : Nat) :
    UpTo (s.node i) (v.at i) := by
  induction h : rank i using Nat.strong_induction_on generalizing i with
  | _ r ih =>
    subst h
    refine upTo_mono (Eventually.of_forall (hb.fan i)) (upTo_add (upTo_ole (hs i) (hb.seed i)) ?_)
    refine upTo_sum _ fun k hk => ?_
    obtain ⟨hterm, hdst⟩ := List.mem_filter.mp hk
    cases he : es[k]? with
    | none => simp [he] at hdst
    | some e =>
      simp only [he, Option.map_some, beq_iff_eq, Option.some.injEq] at hdst
      subst hdst
      have hsrc := ih _ (hb.acyclic k hterm e he) e.src rfl
      exact upTo_ole (hr e (List.mem_of_getElem? he))
        (flow_upTo (hb.node_nonneg e.src) (hb.row k e he) hsrc)

/-- Above, at the least solution. -/
theorem upTo_least {s : Sizes} {es : List Edge} {seeds v : Values} {terms : List Nat} {rank : Nat → Nat}
    (hb : Bounded s es seeds terms rank) (h : solve es seeds = some v) (i : Nat) : UpTo (s.node i) (v.at i) :=
  upTo_rows hb (holds_rows (solve_holds h)).2 (holds_rows (solve_holds h)).1 i

/-- What the lower readings give at the tight seeds and edges into nodes of `S`: each attained (at least a constant times
    its bound) and passing into its node (the node's size at least a constant times it). -/
structure Attained (s : Sizes) (es : List Edge) (seeds v : Values) (S : Nat → Prop) : Prop where
  node_nonneg : ∀ i n, 0 ≤ s.node i n
  seed : ∀ i a, S i → seeds.at i = some a → v.at i = some a →
    AtLeast (s.seed i) a ∧ ∃ κ > 0, ∀ᶠ n : ℕ in atTop, κ * s.seed i n ≤ s.node i n
  edge : ∀ k e, es[k]? = some e → S e.dst → ∀ b, v.at e.src = some b → v.at e.dst = some (b + e.gain) →
    (∃ c > 0, ∀ᶠ n : ℕ in atTop, c * (n : ℝ) ^ (e.gain : ℝ) * s.node e.src n ≤ s.flow k n) ∧
    ∃ κ > 0, ∀ᶠ n : ℕ in atTop, κ * s.flow k n ≤ s.node e.dst n

/-- A source `Ω(n^b)`, a contribution at least `c n^gain` times it and a node at least `κ` times the contribution: the
    node is `Ω(n^(b + gain))`. -/
theorem atLeast_step {src flow node : ℕ → ℝ} {b g : ℚ} (hsrc : AtLeast src b)
    (hflow : ∃ c > 0, ∀ᶠ n : ℕ in atTop, c * (n : ℝ) ^ (g : ℝ) * src n ≤ flow n)
    (hpass : ∃ κ > 0, ∀ᶠ n : ℕ in atTop, κ * flow n ≤ node n) : AtLeast node (b + g) := by
  obtain ⟨c', hc', hC'⟩ := hsrc
  obtain ⟨c, hc, hC⟩ := hflow
  obtain ⟨κ, hκ, hK⟩ := hpass
  refine ⟨κ * c * c', by positivity, (hC.and (hK.and (hC'.and (eventually_gt_atTop 0)))).mono fun n hn => ?_⟩
  have hpos : (0 : ℝ) < n := by exact_mod_cast hn.2.2.2
  have hpow : (n : ℝ) ^ (((b + g : ℚ)) : ℝ) = (n : ℝ) ^ (b : ℝ) * (n : ℝ) ^ (g : ℝ) := by
    push_cast
    exact Real.rpow_add hpos _ _
  have hg : 0 ≤ c * (n : ℝ) ^ (g : ℝ) := mul_nonneg hc.le (rpow_nonneg' n _)
  calc κ * c * c' * (n : ℝ) ^ (((b + g : ℚ)) : ℝ)
      = κ * (c * (n : ℝ) ^ (g : ℝ) * (c' * (n : ℝ) ^ (b : ℝ))) := by rw [hpow]; ring
    _ ≤ κ * (c * (n : ℝ) ^ (g : ℝ) * src n) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hn.2.2.1 hg) hκ.le
    _ ≤ κ * flow n := mul_le_mul_of_nonneg_left hn.1 hκ.le
    _ ≤ node n := hn.2.1

/-- Below: at a reached solution meeting the rows and seeds, every finite value's node in `S` is `Ω(n^v)`, for `S`
    closed under edge sources (every node whose gradient reaches one in `S` is in `S`). -/
theorem atLeast_reached {s : Sizes} {es : List Edge} {seeds v : Values} {S : Nat → Prop}
    (hS : ∀ e ∈ es, S e.dst → S e.src) (ha : Attained s es seeds v S)
    (hr : Rows es v) (hs : Below seeds v) (hreach : Reached es seeds v) {i : Nat} {a : ℚ} (hi : S i)
    (hv : v.at i = some a) : AtLeast (s.node i) a := by
  let P : Nat → Prop := fun j => S j → ∀ b, v.at j = some b → AtLeast (s.node j) b
  refine reach_tight (P := P) hr hs ⟨fun j b hj hvj => ?_, fun e he b hb hd hp => ?_⟩ (hreach i a hv) hv hi a hv
  · intro hSj b' hb'
    rw [hvj] at hb'
    cases hb'
    obtain ⟨⟨c, hc, hC⟩, κ, hκ, hK⟩ := ha.seed j b hSj hj hvj
    exact ⟨κ * c, mul_pos hκ hc, (hC.and hK).mono fun n hn => by nlinarith [hn.1, hn.2]⟩
  · intro hSd b' hb'
    rw [hd] at hb'
    cases hb'
    obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem he
    obtain ⟨hflow, hpass⟩ := ha.edge k _ (List.getElem?_eq_getElem hk) hSd b hb hd
    exact atLeast_step (hp (hS _ he hSd) b hb) hflow hpass

/-- Below, at the least solution. -/
theorem atLeast_tight {s : Sizes} {es : List Edge} {seeds v : Values} {S : Nat → Prop}
    (hS : ∀ e ∈ es, S e.dst → S e.src) (ha : Attained s es seeds v S) (h : solve es seeds = some v) {i : Nat}
    {a : ℚ} (hi : S i) (hv : v.at i = some a) : AtLeast (s.node i) a :=
  atLeast_reached hS ha (holds_rows (solve_holds h)).2 (holds_rows (solve_holds h)).1 (solve_reached h) hi hv

/-! ### A fan-in node outside the rows: the parameter's gradient from its uses -/

/-- Above: a node at most the sum of contributions `flow k` from sources `uses[k]` (a node and a gain), each at most a
    constant times `n^gain` times its source's size, is `O(n^value)` where every source's value plus gain is at most
    `value`. -/
theorem upTo_fan {node flow : Nat → ℕ → ℝ} {P : ℕ → ℝ} {v : Values} {uses : List (Nat × ℚ)} {value : ℚ}
    (hnode : ∀ i n, 0 ≤ node i n) (hP : ∀ n, P n ≤ ((List.range uses.length).map (flow · n)).sum)
    (hrow : ∀ (k i : Nat) (g : ℚ), uses[k]? = some (i, g) →
      ∃ C, ∀ᶠ n : ℕ in atTop, flow k n ≤ C * (n : ℝ) ^ (g : ℝ) * node i n)
    (hsrc : ∀ (k i : Nat) (g : ℚ), uses[k]? = some (i, g) → UpTo (node i) (v.at i))
    (hval : ∀ (k i : Nat) (g : ℚ), uses[k]? = some (i, g) → ole ((v.at i).map (· + g)) (some value) = true) :
    UpTo P (some value) := by
  refine upTo_mono (Eventually.of_forall hP) (upTo_sum _ fun k hk => ?_)
  have hk := List.mem_range.mp hk
  have he : uses[k]? = some (uses[k].1, uses[k].2) := by simp [hk]
  exact upTo_ole (hval k _ _ he) (flow_upTo (s := ⟨node, flow, fun _ _ => 0⟩) (e := ⟨uses[k].1, 0, uses[k].2⟩)
    (v := v) (hnode _) (hrow k _ _ he) (hsrc k _ _ he))

/-- A contribution `x` at least `c n^a` passes into a node at least `x` less the rest, where the rest is `O(n^b)` for
    some `b < a` (strict dominance) or has no value (the only contribution): the node is at least half of `x`. -/
theorem passes_dominant {x rest node : ℕ → ℝ} {a : ℚ} {o : Option ℚ} (hlt : ∀ b, o = some b → b < a)
    (hx : AtLeast x a) (hrest : UpTo rest o) (hnode : ∀ᶠ n : ℕ in atTop, x n - rest n ≤ node n) :
    ∃ κ > 0, ∀ᶠ n : ℕ in atTop, κ * x n ≤ node n := by
  obtain ⟨c, hc, hC⟩ := hx
  -- the rest is eventually at most `c/2 n^a`
  have hsmall : ∀ᶠ n : ℕ in atTop, rest n ≤ c / 2 * (n : ℝ) ^ (a : ℝ) := by
    cases o with
    | none => exact hrest.mono fun n hn => hn.trans (mul_nonneg (by positivity) (rpow_nonneg' n _))
    | some b =>
      obtain ⟨D, hD0, hD⟩ := upTo_nonneg hrest
      have hd : (0 : ℝ) < (a : ℝ) - b := by exact_mod_cast sub_pos.mpr (hlt b rfl)
      have hgrow := ((tendsto_rpow_atTop hd).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop (2 * D / c)
      refine (hD.and (hgrow.and (eventually_gt_atTop 0))).mono fun n hn => hn.1.trans ?_
      have hpos : (0 : ℝ) < n := by exact_mod_cast hn.2.2
      have hsplit : (n : ℝ) ^ (a : ℝ) = (n : ℝ) ^ (b : ℝ) * (n : ℝ) ^ ((a : ℝ) - b) := by
        rw [← Real.rpow_add hpos]
        ring_nf
      have hg : 2 * D / c ≤ (n : ℝ) ^ ((a : ℝ) - b) := hn.2.1
      have hD' : D ≤ c / 2 * (n : ℝ) ^ ((a : ℝ) - b) := by
        rw [div_le_iff₀ hc] at hg
        linarith
      rw [hsplit]
      have hb0 := rpow_nonneg' n (b : ℝ)
      nlinarith
  refine ⟨1 / 2, by norm_num, (hC.and (hsmall.and hnode)).mono fun n hn => ?_⟩
  linarith [hn.1, hn.2.1, hn.2.2]

end TensorEngine.Core.MaxPlus
