/- Keymask's score dependence projected onto queries. This is support, not a lower bound on
   the loss gradient: a singleton class, for instance, gives zero cross-entropy derivative. -/
import TensorEngine.Core.ReadsDemand
import TensorEngine.Proofs.Core.ReadsCount

namespace TensorEngine.Core.Reads

private theorem rowFloors_valid {sh : Shape} {queries : Span} {n q lag : Nat}
    (hF : AtLeast (fun _ => 1) sh.ρ) (hn : sh.Has queries n) (hq : q < n) (hl : lag ≤ q) :
    AtLeast (rowFloors queries lag) sh.ρ := by
  intro i
  have h := hF i
  unfold rowFloors
  split
  · rename_i j
    split
    · subst j
      change (n : Int) = sh.E (.leaf i) at hn
      rw [sh.agrees _ _ (eval_of_inClass (e := .leaf i) (by simp [CExpr.inClass]) sh.ρ), CExpr.valueWith] at hn
      omega
    · exact h
  · exact h

private theorem short_sound {sh : Shape} {e : CExpr} {n need : Nat}
    (h : short e need) (hn : sh.Has (.expr e) n) : n < need := by
  obtain ⟨hc, hl⟩ := Bool.and_eq_true_iff.mp h
  have he := sh.agrees e _ (eval_of_inClass hc sh.ρ)
  change (n : Int) = sh.E e at hn
  cases hlim : e.limit with
  | inf => simp [hlim, Lim.le] at hl
  | fin v =>
    simp [hlim, Lim.le] at hl
    have := valueWith_le_limit hc hlim sh.ρ
    omega

/-- Sorting by score puts finite slots before all nonfinite ones, even with ties. -/
private theorem ranked_count (finite : Nat → Bool) (k : Nat) (ranked : List Nat)
    (order : ranked.Pairwise fun i j => finite j → finite i) :
    (ranked.take k).countP finite = min k (ranked.countP finite) := by
  induction ranked generalizing k with
  | nil => simp
  | cons i xs ih =>
    obtain ⟨hi, ht⟩ := List.pairwise_cons.mp order
    cases k with
    | zero => simp
    | succ k =>
      rw [List.take_succ_cons]
      by_cases h : finite i
      · simp only [List.countP_cons_of_pos h, ih k ht]
        omega
      · have hz : xs.countP finite = 0 := List.countP_eq_zero.mpr fun j hj hf => h (hi j hj hf)
        simp [h, ih k ht, hz]

private theorem prefix_count (finite : Nat → Bool) (K t : Nat)
    (h : ∀ i < K, finite i ↔ i < t) : (List.range K).countP finite = min K t := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [List.range_succ, List.countP_append, ih (fun i hi => h i (by omega))]
    simp only [List.countP_cons, List.countP_nil, h K (by omega)]
    split <;> omega

private theorem window_count (finite : Nat → Bool) (K q w : Nat)
    (h : ∀ i < K, finite i ↔ i ≤ q ∧ q < i + w) :
    (List.range K).countP finite = min K (q + 1) - (q + 1 - w) := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [List.range_succ, List.countP_append, ih (fun i hi => h i (by omega))]
    simp only [List.countP_cons, List.countP_nil, h K (by omega)]
    split <;> omega

/-- `keymask.visible` on finite scores before selection. In blocks mode there is no
    additional width cap. A window is certified only on matching query and key axes. -/
def MaskRow (ratio : Option Int) (n K w q : Nat) (finite : Nat → Bool) : Prop :=
  match ratio with
  | none => n = K ∧ ∀ i < K, finite i ↔ i ≤ q ∧ q < i + w
  | some r => w = K ∧ ∀ i < K, finite i ↔ i < q / r.toNat

private theorem row_count {n K k q w b c : Nat} {finite : Nat → Bool} {ratio : Option Int}
    (mask : MaskRow ratio n K w q finite) (hq : q < n)
    (hb : 0 < b) (hc : 0 < c) (hr : ratio.all (0 < ·))
    {ranked : List Nat} (slots : ranked.Perm (List.range K))
    (order : ranked.Pairwise fun i j => finite j → finite i) :
    let need := (c - 1) / b + 1
    let lag := match ratio with
      | some r => need * r.toNat
      | none => need - 1
    c ≤ (ranked.take (min k K)).countP finite * b ↔
      need ≤ K ∧ need ≤ k ∧ need ≤ w ∧ lag ≤ q := by
  have groups (x : Nat) : c ≤ x * b ↔ (c - 1) / b + 1 ≤ x := by
    rw [Nat.add_one_le_iff, Nat.div_lt_iff_lt_mul hb]
    omega
  rw [groups, ranked_count finite _ _ order, slots.countP_eq finite]
  cases ratio with
  | none =>
    obtain ⟨he, hw⟩ := mask
    rw [window_count finite _ _ _ hw]
    dsimp
    omega
  | some r =>
    obtain ⟨he, hw⟩ := mask
    rw [prefix_count finite _ _ hw]
    simp at hr
    have hd := Nat.le_div_iff_mul_le (x := (c - 1) / b + 1) (y := q) (by omega : 0 < r.toNat)
    dsimp
    omega

/-- Exact support of an existing query for a consumer needing c keys. The selected
    finite groups each expand to b members (b=1 ungrouped, k=K without selection).
    A short answer rules out competition at every query. No particular key is located. -/
theorem maskLag_sound {queries : Span} {keys count width : CExpr} {ratio : Option Int} {b c : Nat}
    {sh : Shape} (hF : AtLeast (fun _ => 1) sh.ρ) {n K k w q : Nat}
    (hn : sh.Has queries n) (hq : q < n)
    (hK : sh.Has (.expr keys) K) (hp : (Span.expr keys).Plain)
    (hk : sh.Has (.expr count) k) (hc : (Span.expr count).Plain)
    (hw : sh.Has (.expr width) w) (hd : (Span.expr width).Plain)
    {finite : Nat → Bool} (mask : MaskRow ratio n K w q finite)
    {ranked : List Nat} (slots : ranked.Perm (List.range K))
    (order : ranked.Pairwise fun i j => finite j → finite i) :
    let answer := maskLag queries keys count width ratio b c
    let members := (ranked.take (min k K)).countP finite * b
    (∀ lag, answer.1 = some lag → (c ≤ members ↔ lag ≤ q)) ∧ (answer.2 → members < c) := by
  simp only [maskLag]
  split
  · rename_i guard
    simp only [Bool.and_eq_true, decide_eq_true_eq] at guard
    obtain ⟨⟨hb, hpos⟩, hr⟩ := guard
    have hrow := row_count (k := k) mask hq hb hpos hr slots order
    dsimp only at hrow
    constructor
    · intro lag h
      simp only [ite_eq_iff, reduceCtorEq, and_false, or_false, Option.some.injEq, Bool.and_eq_true] at h
      obtain ⟨⟨⟨h1, h2⟩, h3⟩, rfl⟩ := h
      rw [hrow]
      refine ⟨fun h => h.2.2.2, fun hl => ?_⟩
      have hf := rowFloors_valid hF hn hq hl
      have e1 := (floorCmp_atLeast h1 hf).trans (lower_le_extent hp hK)
      have e2 := (floorCmp_atLeast h2 hf).trans (lower_le_extent hc hk)
      have e3 := (floorCmp_atLeast h3 hf).trans (lower_le_extent hd hw)
      exact ⟨by omega, by omega, by omega, hl⟩
    · intro bad
      apply Nat.lt_of_not_ge
      intro hge
      obtain ⟨h1, h2, h3, hl⟩ := hrow.mp hge
      simp only [Bool.or_eq_true] at bad
      rcases bad with ((h | h) | h) | h
      · exact Nat.not_lt_of_ge h1 (short_sound h hK)
      · exact Nat.not_lt_of_ge h2 (short_sound h hk)
      · exact Nat.not_lt_of_ge h3 (short_sound h hw)
      · cases queries with
        | expr e => exact Nat.not_lt_of_ge (Nat.lt_of_le_of_lt hl hq) (short_sound h hn)
        | _ => contradiction
  · simp


/- A structural witness is not a noncancellation proof. Active means that no opposite value
   operand is structurally absent; separate also excludes a forced common direction. -/
deriving instance ReflBEq, LawfulBEq for Life
deriving instance ReflBEq, LawfulBEq for Zone
deriving instance ReflBEq, LawfulBEq for Need

private theorem lineage_sound {values : List Life} (h : lineage values ≠ .unknown) :
    values ≠ [] ∧ ∀ v ∈ values, v ≠ .unknown ∧ (lineage values = .distinct → v = .distinct) := by
  unfold lineage at *
  split at h
  · contradiction
  · rename_i valid
    simp at valid
    refine ⟨valid.1, ?_⟩
    intro v hv
    have hu : v ≠ .unknown := by
      rintro rfl
      exact valid.2 hv
    refine ⟨hu, ?_⟩
    cases v with
    | unknown => contradiction
    | live => simp [hv, valid.1, valid.2]
    | distinct => simp

/-- A contraction checks both operands, never just the side being read. An
    entry map or a mask can only inherit a certificate or use its position rule. -/
theorem flow_sound (form : Form) (xs : List Rows) (values : List Life) (caps : Rows)
    (h : (flow form xs values caps).life ≠ .unknown) :
    let l := (flow form xs values caps).life
    let sources := match form with | .scores => xs.map (·.life) | _ => values
    (form ≠ .scores ∧ ∃ x ∈ xs, x.life = l) ∨
      (sources ≠ [] ∧ ∀ v ∈ sources, v ≠ .unknown ∧ (l = .distinct → v = .distinct)) := by
  dsimp only
  cases form <;> try exact Or.inr (lineage_sound h)
  case sum =>
    simp only [flow] at h ⊢
    split_ifs at * <;> simp_all
  all_goals simp only [flow] at h ⊢
  all_goals try split_ifs at *
  all_goals try contradiction
  all_goals try exact Or.inr (lineage_sound h)
  all_goals
    cases xs with
    | nil => exact False.elim (h rfl)
    | cons x xs => exact Or.inl ⟨by simp, x, List.mem_cons_self, rfl⟩

/-- A placed weight row needs both a non-sink slot and live values in every segment. -/
theorem weights_sound {values : List Life} {x y : Rows} {ds : List Need} {others : List (Option Nat × Bool)}
    {key inherited full uniform : Bool} {lag : Nat}
    (h : (demand (.whole values) x y ds others key inherited full uniform).2.2 = some lag)
    (zone : x.zone = .weights) :
    x.one = some lag ∧ values ≠ [] ∧ ∀ v ∈ values, v ≠ .unknown := by
  by_cases dead : lineage values = .unknown
  · simp [demand, need, project, zone, dead] at h
  obtain ⟨hne, ha⟩ := lineage_sound dead
  refine ⟨?_, hne, fun v hv => (ha v hv).1⟩
  simp [demand, need, project, zone, dead] at h
  exact h.2

private theorem common_sound {ds : List Need} (h : commonNeed ds ≠ .unknown) :
    ds ≠ [] ∧ ∀ d ∈ ds, d = commonNeed ds := by
  cases ds with
  | nil => exact False.elim (h rfl)
  | cons d ds =>
    simp only [commonNeed] at *
    split at h
    · rename_i same
      simp only [same, ↓reduceIte]
      simpa using List.all_eq_true.mp same
    · contradiction

/-- Concretization at one query. The count clauses come from `maskLag_sound` for
    masks, the operand clauses from the supplied source and position-map contracts. -/
structure RealizesRow (x : Rows) (q n : Nat) (active separate : Prop) : Prop where
  one : ∀ l, x.one = some l → (l ≤ q ↔ 1 ≤ n)
  two : ∀ l, x.two = some l → (l ≤ q ↔ 2 ≤ n)
  live : x.life ≠ .unknown → active
  different : x.life = .distinct → separate

def supported (d : Need) (n : Nat) (separate : Prop) : Prop :=
  match d with
  | .unknown => False
  | .compete | .partTwo => 2 ≤ n ∧ separate
  | _ => 1 ≤ n

private theorem placed {x : Rows} {q n lag : Nat} {a s : Prop} {d : Need}
    (hx : RealizesRow x q n a s) (h : x.place d = some lag) :
    d ≠ .unknown ∧ a ∧ (lag ≤ q ↔ supported d n s) := by
  cases d <;> simp [Rows.place, supported] at h ⊢
  all_goals first
    | exact ⟨hx.live h.1, hx.one lag h.2⟩
    | exact ⟨hx.live (by simp [h.1]), by simp [hx.different h.1, hx.two lag h.2]⟩

/-- At the mask, every admitted query has a whole-row cotangent, a sink/other
    competitor, or two competing visible slots. Entry maps preserve the incoming
    requirement; a joint denominator may supply the other slot from a sibling. -/
def sends (use : Use) (ds : List Need) (n : Nat) (separate other : Prop) : Prop :=
  match use with
  | .stop => False
  | .whole values => 1 ≤ n ∧ values ≠ [] ∧ ∀ v ∈ values, v ≠ .unknown
  | _ => ds ≠ [] ∧ ∀ d ∈ ds, match use with
    | .sink => d = .whole ∧ 1 ≤ n
    | .normalize => d = .whole ∧ 2 ≤ n ∧ separate
    | .part => 1 ≤ n ∧ (d = .single ∨ d = .compete ∧ (other ∨ 2 ≤ n ∧ separate))
    | _ => supported d n separate

private theorem sends_of_need {use : Use} {ds : List Need} {x : Rows} {others : List (Option Nat × Bool)}
    {n : Nat} {s o : Prop} (ho : (some 0, true) ∈ others → o)
    (h : supported (need use (commonNeed ds) x others) n s) : sends use ds n s o := by
  cases use with
  | stop => contradiction
  | whole values =>
    simp only [need] at h
    split at h
    · contradiction
    · rename_i live
      obtain ⟨hne, ha⟩ := lineage_sound (by simpa using live : lineage values ≠ .unknown)
      exact ⟨h, hne, fun v hv => (ha v hv).1⟩
  | sink | normalize | pass | mask | seed | part =>
    have hc : commonNeed ds ≠ .unknown := by
      intro he
      simp [need, he, supported] at h
    obtain ⟨hne, ha⟩ := common_sound hc
    refine ⟨hne, ?_⟩
    intro d hd
    rw [ha d hd]
    all_goals simp only [need] at h
    all_goals try split_ifs at h
    all_goals simp_all [supported] <;> omega

def scoreRow (use : Use) (x y : Rows) := match use with | .mask => y | _ => x

def onScore (use : Use) (x y : Rows) : Prop :=
  match use with
  | .mask => True
  | .part => y.zone = .joint
  | _ => x.zone = .masked

/-- Per-edge lower certificate, conditional on actual visibility and the primitive
    contracts. The graph walk supplies the readers and the sibling partitions.
    An unlocated key reaches only a uniform use unless independently read in full. -/
theorem demand_sound {use : Use} {x y : Rows} {ds : List Need} {others : List (Option Nat × Bool)}
    {key inherited full uniform : Bool} {lag q n : Nat} {a s o : Prop}
    (h : (demand use x y ds others key inherited full uniform).2.2 = some lag)
    (edge : onScore use x y)
    (hx : RealizesRow (scoreRow use x y) q n a s)
    (ho : (some 0, true) ∈ others → o) (hq : lag ≤ q) :
    ((key ∨ inherited ∧ ¬full) → uniform) ∧ a ∧ sends use ds n s o := by
  simp only [demand] at h
  split at h
  · contradiction
  · rename_i valid
    have he : Rows.place (scoreRow use x y)
        (need use (commonNeed ds) x others) = some lag := by
      cases use <;> simp only [onScore] at edge <;> simp_all [project, scoreRow]
    obtain ⟨_, ha, hs⟩ := placed hx he
    exact ⟨by simpa using valid, ha, sends_of_need ho (hs.mp hq)⟩

end TensorEngine.Core.Reads
