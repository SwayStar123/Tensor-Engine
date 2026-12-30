/- The fixed inputs of a compiled network: closure, separation of draws, and evaluation at
   the original terms. Conditioning on their values leaves the program's gauges unchanged. -/
import TensorEngine.Proofs.Core.NetsorTermSound

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert
open _root_.TensorEngine.Core.Term (Valued Env Coord)

namespace Inputs

variable (c : Cert)

private def seen (l : List GOp) (u : String) : Bool :=
  let table := l.foldl (featureStep c ((widthAxis c).getD "") (CutScales.ofCert c) c.ops.length (members (c.ops.map (·.out))))
    (Array.replicate (c.ops.length + 1) [])
  (table[bucket c.ops.length u]?.getD []).contains u

private theorem seen_snoc (l : List GOp) (g : GOp) (u : String) :
    seen c (l ++ [g]) u = true ↔ seen c l u = true ∨
      g.out = u ∧ fixedOp c ((widthAxis c).getD "") (CutScales.ofCert c) g = true ∧
        ∀ v ∈ g.ins, produced c v = true → seen c l v = true := by
  let table := l.foldl (featureStep c ((widthAxis c).getD "") (CutScales.ofCert c) c.ops.length (members (c.ops.map (·.out))))
    (Array.replicate (c.ops.length + 1) [])
  have hsize : table.size = c.ops.length + 1 := by
    unfold table
    induction l using List.reverseRecOn with
    | nil => simp
    | append_singleton pre g ih =>
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil, featureStep]
      split
      · rw [Array.size_modify]
        exact ih
      · exact ih
  have hlt : bucket c.ops.length u < table.size := by
    rw [hsize]
    exact Nat.mod_lt _ (Nat.succ_pos _)
  have he : ∀ v, members (c.ops.map (·.out)) v = produced c v := by
    intro v
    apply Bool.eq_iff_iff.mpr
    simp [produced, List.any_eq_true]
  unfold seen
  rw [List.foldl_append, List.foldl_cons, List.foldl_nil, featureStep]
  change ((if g.ins.all (fun v => !members (c.ops.map (·.out)) v ||
      (table[bucket c.ops.length v]?.getD []).contains v) && fixedOp c ((widthAxis c).getD "") (CutScales.ofCert c) g then
        table.modify (bucket c.ops.length g.out) (g.out :: ·) else table)[bucket c.ops.length u]?.getD []).contains u = true ↔ _
  split
  · rename_i h
    simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true', he] at h
    have hh : ∀ v ∈ g.ins, produced c v = true → seen c l v = true := by
      intro v hv hp
      exact (h.1 v hv).resolve_left (by simp [hp])
    change _ ↔ seen c l u = true ∨ g.out = u ∧ _ ∧ ∀ v ∈ g.ins, produced c v = true → seen c l v = true
    rw [Array.getElem?_modify, Array.getElem?_eq_getElem hlt]
    by_cases hgu : g.out = u
    · exact iff_of_true (by simp [hgu]) (Or.inr ⟨hgu, h.2, hh⟩)
    · have hget : seen c l u = table[bucket c.ops.length u].contains u := by
        change (table[bucket c.ops.length u]?.getD []).contains u = _
        rw [Array.getElem?_eq_getElem hlt]
        rfl
      rw [hget]
      split <;> simp [hgu, Ne.symm hgu]
  · rename_i h
    refine ⟨Or.inl, ?_⟩
    rintro (hh | ⟨_, hf, hs⟩)
    · exact hh
    · apply False.elim
      apply h
      rw [Bool.and_eq_true]
      refine ⟨List.all_eq_true.mpr fun v hv => ?_, hf⟩
      rw [he]
      cases hp : produced c v
      · rfl
      · exact hs v hv hp

private theorem persists (l r : List GOp) {u : String} (h : seen c l u = true) :
    seen c (l ++ r) u = true := by
  induction r using List.reverseRecOn with
  | nil => simpa
  | append_singleton r g ih =>
    rw [← List.append_assoc, seen_snoc]
    exact Or.inl ih

private theorem history (l : List GOp) {u : String} (h : seen c l u = true) :
    ∃ pre g post, l = pre ++ g :: post ∧ g.out = u ∧ fixedOp c ((widthAxis c).getD "") (CutScales.ofCert c) g = true ∧
      ∀ v ∈ g.ins, produced c v = true → seen c pre v = true := by
  induction l using List.reverseRecOn with
  | nil => simp [seen, bucket, Nat.mod_lt _ (Nat.succ_pos _)] at h
  | append_singleton l g ih =>
    rcases (seen_snoc c l g u).mp h with h | h
    · obtain ⟨pre, a, post, rfl, ha⟩ := ih h
      exact ⟨pre, a, post ++ [g], by simp, ha⟩
    · exact ⟨l, g, [], rfl, h⟩

/-- Each conditioned op reads only raw inputs and *earlier* conditioned ops. In particular
    no such op reads a width row, so the backward sweep omits no reader of a width row. -/
def Closed : Prop :=
  ∀ g ∈ (inputCut c).fixed, fixedOp c ((widthAxis c).getD "") (CutScales.ofCert c) g = true ∧
    ∃ pre post, (inputCut c).fixed = pre ++ g :: post ∧
      ∀ u ∈ g.ins, produced c u = true → u ∈ pre.map (·.out)

theorem closed (hn : (c.ops.map (·.out)).Nodup) : Closed c := by
  intro g hg
  let test := fun a : GOp => seen c c.ops a.out
  change g ∈ c.ops.filter test at hg
  obtain ⟨hg, hs⟩ := List.mem_filter.mp hg
  obtain ⟨l, a, r, he, ha, hf, hi⟩ := history c c.ops (u := g.out) hs
  have ham : a ∈ c.ops := by
    rw [he]
    simp
  obtain rfl : a = g := List.inj_on_of_nodup_map hn ham hg ha
  refine ⟨hf, l.filter test, r.filter test, ?_, ?_⟩
  · change c.ops.filter test = _
    exact (congrArg (List.filter test) he).trans (by simp [hs])
  intro u hu hp
  have hb := hi u hu hp
  obtain ⟨l', b, r', he', hb', -⟩ := history c l hb
  have hbm : b ∈ l := by
    rw [he']
    simp
  refine List.mem_map.mpr ⟨b, List.mem_filter.mpr ⟨hbm, ?_⟩, hb'⟩
  unfold test
  rw [hb', he]
  exact persists c l _ hb

/-- Even internal labels of a conditioned term have no growth. This uses the declared
    exponent, not the spelling of the ray or equality of concrete dimensions. -/
theorem stationary (hn : (c.ops.map (·.out)).Nodup) {g : GOp} (hg : g ∈ (inputCut c).fixed)
    {t : Valued} (ht : termOf g = some t) (k : ℕ) (hk : k < t.term.nodes.size)
    {l : ℕ} (hl : l ∈ t.term.nodes[k].labels) {e : Exp} (he : (labelSizes g t).getD l none = some e) :
    Structure.rate c.weights e = 0 := by
  have hf := (closed c hn g hg).1
  simp only [fixedOp, ht, Option.any_some, Bool.and_eq_true] at hf
  have hax := List.all_eq_true.mp (Array.all_eq_true.mp hf.2.1.1 k hk) l hl
  by_contra hb
  have raw : roles c g ((widthAxis c).getD "") t l ≠ some .unit ∧
      roles c g ((widthAxis c).getD "") t l ≠ some .fixed := by
    simp only [roles, he, Option.map_some]
    split <;> simp [hb]
  simp only [axOf, axes, labelTable, Array.getD_eq_getD_getElem?, Array.getElem?_map,
    Array.getElem?_range] at hax
  split at hax
  · simp [packedAxis, raw.2] at hax
    simp only [roles, he, Option.map_some] at hax
    split at hax <;> simp [hb] at hax
    split at hax <;> simp at hax
  · contradiction

theorem body_sublist : (inputCut c).body.ops.Sublist c.ops := List.filter_sublist

theorem fixed_sublist : (inputCut c).fixed.Sublist c.ops := List.filter_sublist

theorem partition (g : GOp) (h : g ∈ c.ops) : g ∈ (inputCut c).fixed ∨ g ∈ (inputCut c).body.ops := by
  by_cases hs : seen c c.ops g.out = true
  · exact Or.inl (List.mem_filter.mpr ⟨h, hs⟩)
  · change _ ∨ g ∈ c.ops.filter (fun a => !seen c c.ops a.out)
    exact Or.inr (List.mem_filter.mpr ⟨h, by simp [hs]⟩)

variable {c} {p : Prog}

/-- For every op, before *and* after the input boundary, the actual scalar on the
    certificate is one. Free factors have no shape-dependent base normalization. -/
theorem compile_factor (hc : compile c = .ok p) {g : GOp} (hg : g ∈ c.ops) :
    Cert.rat (Protocol.str g.fields "factorBase" "_") = .ok 1 ∧
      (g.factor = some none → Protocol.str g.fields "factorNorm" "_" = "0") := by
  obtain ⟨_, _, _, _, _, _, _, _, hb, _⟩ := compile_spec hc
  have he := hb g hg
  simp only [representedFactor, Bool.and_eq_true, beq_iff_eq, Bool.or_eq_true, bne_iff_ne] at he
  refine ⟨?_, fun h => he.2.resolve_left (not_not.mpr h)⟩
  have hr := he.1
  cases hx : Cert.rat (Protocol.str g.fields "factorBase" "_") <;> simp_all [Except.toOption]

/-- All points agreeing with the initial pins have the same fixed input, not just
    the optimizer of the LP. A zero start reads no initialization variable. -/
theorem compile_stationary (hc : compile c = .ok p) {g : GOp} (hg : g ∈ (inputCut c).fixed)
    {y : ℕ → ℝ} (hy : ∀ i ∈ c.lp.pins, y i = solved c i) :
    factorAt c y g = 0 ∧
      ∀ q, g.param = some q → Protocol.str g.fields "law" "-" ≠ "zero" → sigmaAt c y q = 0 := by
  obtain ⟨_, _, _, _, _, _, _, _, _, hfree, _⟩ := compile_spec hc
  change (inputCut c).fixed.find? (fun b => !(CutScales.ofCert c).stationary c b true) = none at hfree
  have hs : (CutScales.ofCert c).stationary c g true = true := by
    simpa using List.find?_eq_none.mp hfree g hg
  simp only [CutScales.stationary, CutScales.ofCert, Bool.and_eq_true, Bool.or_eq_true, Bool.not_true] at hs
  have pinned (i : ℕ) (h : c.lp.at i = 0 ∧ i ∈ c.lp.pins ∧ (i, (0 : Rat)) ∈ c.given) : y i = 0 := by
    rw [hy i h.2.1, solved, h.1]
    simp
  constructor
  · have hf := hs.2
    unfold factorAt fixedFactor
    rcases hx : g.factor with _ | _ | e
    · simp
    · simp only [hx, Option.any_eq_true] at hf
      obtain ⟨i, hi, hz⟩ := hf
      simp [hi, pinned i (by simpa using hz)]
    · have he : along c e = some 0 := by simpa [hx] using hf
      simp [he]
  · intro q hq hne
    have hz : g.paramZero ≠ true := by simp [GOp.paramZero, hne]
    have h := hs.1.resolve_left hz
    simp only [hq, Option.all_some, Option.any_eq_true] at h
    obtain ⟨i, hi, h0⟩ := h
    simp [sigmaAt, hi, pinned i (by simpa using h0)]

/-- No part of the conditioned data occurs in the program's draw or the reported rows. -/
theorem separate (h : (inputCut c).separate p = true) {g : GOp} (hg : g ∈ (inputCut c).fixed) :
    (∀ q, g.param = some q → q ∉ p.params ++ p.vecs ++ p.mats) ∧ g.out ∉ p.rows.map (·.tensor) := by
  have ha := List.all_eq_true.mp h g hg
  cases hq : g.param <;> simp [hq] at ha ⊢
  · exact ha.2
  · exact ⟨ha.1.1, ha.2⟩

/-- No fixed op's factor has a base constant in the program. -/
theorem separate_key (h : (inputCut c).separate p = true) {g : GOp} (hg : g ∈ (inputCut c).fixed) :
    factorKey g ∉ p.params := by
  intro hm
  have ha := List.all_eq_true.mp h g hg
  simp [hm] at ha

theorem modelAt_eq (h : (inputCut c).separate p = true) (μ : Model) (y : ℕ → ℝ) (n : ℕ) :
    modelAt (inputCut c).body p μ y n = modelAt c p μ y n := by
  suffices gaugeOf (inputCut c).body p = gaugeOf c p by
    have hs : solved (inputCut c).body = solved c := rfl
    unfold modelAt
    congr 1
    funext j
    simp only [gaugeGain, this, hs]
  funext k
  unfold gaugeOf
  cases he : p.params[k]? with
  | none => rfl
  | some q =>
    have hq := List.mem_of_getElem? he
    have hf : (inputCut c).body.ops.find? (·.param == some q) = c.ops.find? (·.param == some q) := by
      change (c.ops.filter (fun a => !seen c c.ops a.out)).find? _ = _
      rw [List.find?_filter]
      apply List.find?_congr
      intro g hg
      by_cases hp : g.param = some q
      · have hnot : seen c c.ops g.out ≠ true := fun hs =>
          (separate h (g := g) (List.mem_filter.mpr ⟨hg, hs⟩)).1 q hp (by simp [hq])
        simp [hnot, hp]
      · simp [hp]
    have hk : (inputCut c).body.ops.find? (factorKey · == q) = c.ops.find? (factorKey · == q) := by
      change (c.ops.filter (fun a => !seen c c.ops a.out)).find? _ = _
      rw [List.find?_filter]
      apply List.find?_congr
      intro g hg
      by_cases hp : factorKey g = q
      · have hnot : seen c c.ops g.out ≠ true := fun hs =>
          separate_key h (g := g) (List.mem_filter.mpr ⟨hg, hs⟩) (hp ▸ hq)
        simp [hnot, hp]
      · simp [hp]
    simp only [Option.bind_some, gaugeForm, gaugeFrom, hf, hk]
    rfl

/-- Readers of a program row in the original network are exactly its readers after conditioning. -/
theorem readers (hn : (c.ops.map (·.out)).Nodup) {u : String} (hu : produced (inputCut c).body u = true) :
    (inputCut c).body.ops.filter (·.ins.contains u) = c.ops.filter (·.ins.contains u) := by
  obtain ⟨a, ha, he⟩ := List.any_eq_true.mp hu
  have heq : a.out = u := by simpa using he
  have hpu : produced c u = true := List.any_eq_true.mpr ⟨a, (body_sublist c).subset ha, he⟩
  have hnot : u ∉ (inputCut c).fixed.map (·.out) := by
    intro hm
    obtain ⟨b, hb, hbu⟩ := List.mem_map.mp hm
    obtain rfl : a = b := List.inj_on_of_nodup_map hn ((body_sublist c).subset ha)
      ((fixed_sublist c).subset hb) (heq.trans hbu.symm)
    change a ∈ c.ops.filter (fun g => !seen c c.ops g.out) at ha
    change a ∈ c.ops.filter (fun g => seen c c.ops g.out) at hb
    simpa [(List.mem_filter.mp hb).2] using (List.mem_filter.mp ha).2
  change (c.ops.filter (fun g => !seen c c.ops g.out)).filter _ = _
  rw [List.filter_filter]
  apply List.filter_congr
  intro g hg
  by_cases hm : u ∈ g.ins
  · have hs : seen c c.ops g.out ≠ true := by
      intro h
      have hgf : g ∈ (inputCut c).fixed := List.mem_filter.mpr ⟨hg, h⟩
      obtain ⟨_, pre, post, hsplit, hi⟩ := closed c hn g hgf
      apply hnot
      rw [hsplit, List.map_append]
      exact List.mem_append_left _ (hi u hm hpu)
    simp [hs]
  · simp [hm]

abbrev Values := String → List ℕ → ℝ

/-- Raw inputs, fixed label extents and fixed parameter/buffer realizations, supplied independently
    of the program's draw. The same coordinates and leaf ordering as in the valued term. -/
structure Data where
  input : Values
  dimension : String → ℕ
  count : GOp → ℕ → ℕ
  κ : String → ℝ
  start : Values
  buffer : GOp → ℕ → List ℕ → ℝ

namespace Data

variable (d : Data)

/-- The conditioned computation keeps the full stationary box, including positions summed
    or gathered before choosing one output position. Implicit counts are supplied with the data. -/
def extent (g : GOp) (t : Valued) (j : ℕ) : ℕ :=
  match (TensorEngine.Core.Term.labelOf t.term j).extent with
  | .lit k => k.toNat
  | .dim a => d.dimension a
  | _ => d.count g j

def ext (g : GOp) (j : ℕ) : ℕ := (termOf g).elim 1 (fun t => d.extent g t j)

/-- The fixed part has zero scale and factor exponents at every point respecting the pins.
    Literal leaves are read directly by `Valued.step`; only buffer contents and actual
    parameter starts are supplied. -/
def leaf (g : GOp) (k : ℕ) (zs : List ℕ) : ℝ :=
  match ((termOf g).map (·.val k) : Option TensorEngine.Core.Term.Val) with
  | some .param =>
    let q := g.param.getD ""
    match Protocol.str g.fields "law" "-" with
    | "zero" => 0
    | "const" => d.κ q
    | _ => d.κ q * d.start q zs
  | some .factor => 1
  | some .buffer => d.buffer g k zs
  | _ => 0

/-- The factor on either side of the cut is the supplied multiplier times its LP power, in the body also times its
    own base constant (`factorScale`, one unless `ownsFactor`). The fixed evaluator reads one exactly because both
    obligations were checked. -/
theorem factor_leaf (hc : compile c = .ok p) {g : GOp} (hg : g ∈ c.ops)
    {t : Valued} (ht : termOf g = some t) {k : ℕ} (hk : t.val k = .factor)
    {b : Rat} (hb : Cert.rat (Protocol.str g.fields "factorBase" "_") = .ok b)
    {y : ℕ → ℝ} (hy : ∀ i ∈ c.lp.pins, y i = solved c i)
    (μ : Model) {n : ℕ} (W : TensorEngine.Programs.Idx (p.matrices μ) n → ℝ) (zs : List ℕ) :
    (envOf (inputCut c).body p μ y W g t).leaf k zs = factorScale p μ g t * (b * (n : ℝ) ^ factorAt c y g) ∧
    (g ∈ (inputCut c).fixed → d.leaf g k zs = b * (n : ℝ) ^ factorAt c y g) := by
  have hb' : b = 1 := Except.ok.inj (hb.symm.trans (compile_factor hc hg).1)
  have he : factorAt (inputCut c).body y g = factorAt c y g := rfl
  refine ⟨by simp [envOf, hk, hb', he], fun hm => ?_⟩
  simp [leaf, ht, hk, hb', (compile_stationary hc hm hy).1]

/-- At every comparison point the original parameter value includes exactly the
    same scale as the one supplied to the fixed evaluator. -/
theorem param_leaf (hc : compile c = .ok p) {g : GOp} (hg : g ∈ (inputCut c).fixed)
    {t : Valued} (ht : termOf g = some t) {k : ℕ} (hk : t.val k = .param)
    {q : String} (hq : g.param = some q) {y : ℕ → ℝ} (hy : ∀ i ∈ c.lp.pins, y i = solved c i)
    (n : ℕ) (zs : List ℕ) :
    d.leaf g k zs = d.κ q * (n : ℝ) ^ sigmaAt c y q *
      match Protocol.str g.fields "law" "-" with
      | "zero" => 0
      | "const" => 1
      | _ => d.start q zs := by
  simp only [leaf, ht, Option.map_some, hk, hq, Option.getD_some]
  by_cases hz : Protocol.str g.fields "law" "-" = "zero"
  · simp [hz]
  rw [(compile_stationary hc hg hy).2 q hq hz]
  split <;> simp_all

def env (xs : Values) (g : GOp) : Env ℝ where
  ext := d.ext g
  input k := (g.ins[k]?).elim (fun _ => 0) xs
  leaf := d.leaf g
  draw _ _ := 0

/-- A fixed two-position sum reads both positions, even at a single output position. -/
theorem sum_two {g : GOp} {t : Valued} (ht : termOf g = some t) (hev : t.evaluable)
    {k a l : ℕ} (hk : k < t.term.nodes.size) {ls : List ℕ}
    (hs : t.nd k = .red ls [l] a true) (hv : t.val k = .how .sum)
    (hi : (TensorEngine.Core.Term.labelOf t.term l).extent = .unknown) (hn : d.count g l = 2)
    (xs : Values) (z : Coord) :
    t.v (d.env xs g) k z = t.v (d.env xs g) a (z.set l 0) + t.v (d.env xs g) a (z.set l 1) := by
  have he : (d.env xs g).ext l = 2 := by simp [env, ext, ht, extent, hi, hn]
  rw [t.v_fix hev _ hk]
  simp [Valued.step, hs, hv, TensorEngine.Core.Term.boxSum_cons, he, Finset.sum_range_succ]

def step (xs : Values) (g : GOp) : Values :=
  match termOf g with
  | none => xs
  | some t => fun u => if u = g.out then fun zs =>
      t.eval (d.env xs g) (Coord.put (fun _ => 0) (t.labelsOf t.term.root) zs)
    else xs u

def values (c : Cert) : Values := (inputCut c).fixed.foldl d.step d.input

private theorem frame (xs : Values) (ops : List GOp) {u : String} (h : u ∉ ops.map (·.out)) :
    ops.foldl d.step xs u = xs u := by
  induction ops generalizing xs with
  | nil => rfl
  | cons g ops ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at h
    rw [List.foldl_cons, ih _ h.2]
    cases ht : termOf g <;> simp [step, ht, h.1]

/-- Every conditioned feature is computed by its own original term with the actual earlier values. -/
theorem eval (hn : (c.ops.map (·.out)).Nodup) {g : GOp} (hg : g ∈ (inputCut c).fixed) :
    ∃ t, termOf g = some t ∧ t.evaluable = true ∧ ∀ zs, d.values c g.out zs =
      t.eval (d.env (d.values c) g) (Coord.put (fun _ => 0) (t.labelsOf t.term.root) zs) := by
  obtain ⟨hf, pre, post, hsplit, hi⟩ := closed c hn g hg
  unfold fixedOp at hf
  cases ht : termOf g with
  | none => simp [ht] at hf
  | some t =>
    have hev : t.evaluable = true := by
      simp only [ht, Option.any_some, Bool.and_eq_true] at hf
      exact hf.2.1.2
    have hnd := hn.sublist ((fixed_sublist c).map GOp.out)
    rw [hsplit, List.map_append, List.map_cons, List.nodup_append] at hnd
    let xs := pre.foldl d.step d.input
    have he : d.values c = (g :: post).foldl d.step xs := by
      rw [values, hsplit, List.foldl_append]
    have henv : d.env (d.values c) g = d.env xs g := by
      suffices (fun k => (g.ins[k]?).elim (fun _ => (0 : ℝ)) (d.values c)) =
          (fun k => (g.ins[k]?).elim (fun _ => (0 : ℝ)) xs) by
        unfold env
        rw [this]
      funext k
      cases hu : g.ins[k]? with
      | none => rfl
      | some u =>
        rw [he]
        apply frame
        intro hm
        have hm' : u ∈ (inputCut c).fixed.map (·.out) := by
          rw [hsplit, List.map_append]
          exact List.mem_append_right _ hm
        obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hm'
        have hp : produced c a.out = true :=
          List.any_eq_true.mpr ⟨a, (fixed_sublist c).subset ha, by simp⟩
        exact hnd.2.2 _ (hi a.out (List.mem_of_getElem? hu) hp) _ hm rfl
    refine ⟨t, rfl, hev, fun zs => ?_⟩
    rw [henv, he, List.foldl_cons, frame _ _ _ (List.nodup_cons.mp hnd.2.1).1]
    simp [step, ht]

/-- The fixed output supplying `u`, only if it crosses the cut. -/
def producer (c : Cert) (p : Prog) (u : String) : Option (GOp × Valued) := do
  let g ← (inputCut c).fixed.find? (·.out == u)
  guard ((inputCut c).body.ops.any fun b => projected (inputCut c).body p b && source (inputCut c).body b == some u)
  return (g, ← termOf g)

/-- A fixed output vector in its own root label order. -/
def column (c : Cert) (g : GOp) (t : Valued) (j : ℕ) : ℝ :=
  d.values c g.out ((t.labelsOf t.term.root).map (fixedAt c g t j))

def size (c : Cert) (g : GOp) (t : Valued) : ℕ :=
  d.ext g (labelWith (axAt c g t) .fixed (t.labelsOf t.term.root))

/-- The nonzero effective-scale premise applies only to actual input projections. -/
def Live (c : Cert) (p : Prog) : Prop :=
  ∀ u g t, producer c p u = some (g, t) →
    ∑ j ∈ Finset.range (d.size c g t), d.column c g t j ^ 2 ≠ 0

/-- Even identically zero fixed computations need no liveness premise if all actual
    projections read raw inputs. Declaring an unused port does not create a projection. -/
theorem live_raw (h : ∀ u, ∀ b ∈ (inputCut c).body.ops, projected (inputCut c).body p b = true →
    source (inputCut c).body b = some u → produced c u = false) : d.Live c p := by
  intro u g t hu
  unfold producer at hu
  cases hf : (inputCut c).fixed.find? (·.out == u) with
  | none => simp [hf] at hu
  | some a =>
    have hname := List.find?_some hf
    have hp : produced c u = true :=
      List.any_eq_true.mpr ⟨a, (fixed_sublist c).subset (List.mem_of_find?_eq_some hf), hname⟩
    have hn : ((inputCut c).body.ops.any fun b => projected (inputCut c).body p b &&
        source (inputCut c).body b == some u) = false := by
      apply Bool.eq_false_iff.mpr
      intro hx
      obtain ⟨b,hb,hx⟩ := List.any_eq_true.mp hx
      simp only [Bool.and_eq_true, beq_iff_eq] at hx
      exact Bool.false_ne_true ((h u b hb hx.1 hx.2).symm.trans hp)
    simp [hf, hn] at hu

def condition (c : Cert) (p : Prog) (μ : Model) (h : d.Live c p) : Model :=
  { μ with feature := fun u => match he : producer c p u with
    | none => μ.feature u
    | some (g, t) => ⟨d.size c g t, d.column c g t, h u g t he⟩ }

/-- Trusted graph layout: each single-feature port of the body has the dimension of
    its producer. Raw inputs have the same supplied coordinates in both parts. -/
def Aligned (c : Cert) (p : Prog) (μ : Model) (hl : d.Live c p) : Prop :=
  ∀ b ∈ (inputCut c).body.ops, ∀ u, source (inputCut c).body b = some u →
    projected (inputCut c).body p b = true → ∀ t, termOf b = some t → ∀ k f, b.ins[k]? = some u →
    oneOf (axAt (inputCut c).body b t) .fixed (inLabels t k) = some f →
    ((d.condition c p μ hl).feature u).dim = d.extent b t f ∧
    (produced c u = false → ∀ j, (μ.feature u).value j =
      d.input u ((inLabels t k).map fun l => if l = f then j else 0))

end Data

end Inputs

/-- Soundness of the entire network: the input DAG evaluates before the independent program;
    the program retains the original readers of each width row. The body's gauge is algebraic at
    any point; the fixed inputs agree with the network at points respecting its initial pins.
    `WidthSound` quantifies over all fixed nonzero boundary values, in particular the evaluated ones. -/
structure CompileSound (c : Cert) (p : Prog) : Prop where
  unique : ((inputCut c).fixed.map (·.out)).Nodup
  closed : Inputs.Closed c
  separated : ∀ g ∈ (inputCut c).fixed,
    (∀ q, g.param = some q → q ∉ p.params ++ p.vecs ++ p.mats) ∧ g.out ∉ p.rows.map (·.tensor)
  fixed : ∀ (d : Inputs.Data) (g : GOp), g ∈ (inputCut c).fixed →
    ∃ t, termOf g = some t ∧ t.evaluable = true ∧ ∀ zs, d.values c g.out zs =
      t.eval (d.env (d.values c) g) (Coord.put (fun _ => 0) (t.labelsOf t.term.root) zs)
  readers : ∀ u, produced (inputCut c).body u = true →
    (inputCut c).body.ops.filter (·.ins.contains u) = c.ops.filter (·.ins.contains u)
  gauge : ∀ μ y n, modelAt (inputCut c).body p μ y n = modelAt c p μ y n
  passes : ∀ μ, WidthSound (inputCut c).body p μ

/-- The width passes with the actual fixed-network outputs as inputs. No hypothesis about the
    values of the program rows or of the fixed network is needed beyond nonzero input norms. -/
theorem CompileSound.conditioned {c : Cert} {p : Prog} (h : CompileSound c p)
    (d : Inputs.Data) (μ : Model) (hl : d.Live c p) :
    WidthSound (inputCut c).body p (d.condition c p μ hl) ∧
    ∀ b ∈ (inputCut c).body.ops, ∀ g ∈ (inputCut c).fixed,
      source (inputCut c).body b = some g.out → projected (inputCut c).body p b = true →
        ∃ t, termOf g = some t ∧ ∀ j,
          (featureOf (inputCut c).body (d.condition c p μ hl) b).value j =
            t.eval (d.env (d.values c) g) (Coord.put (fun _ => 0) (t.labelsOf t.term.root)
              ((t.labelsOf t.term.root).map (fixedAt c g t j))) := by
  refine ⟨h.passes _, fun b hb g hg hs hp => ?_⟩
  obtain ⟨t, ht, _, hv⟩ := h.fixed d g hg
  have hf : (inputCut c).fixed.find? (·.out == g.out) = some g := by
    cases he : (inputCut c).fixed.find? (·.out == g.out) with
    | none => simpa using List.find?_eq_none.mp he g hg
    | some a =>
      exact congrArg some (List.inj_on_of_nodup_map h.unique (List.mem_of_find?_eq_some he)
        hg (by simpa using List.find?_some he))
  have hr : ((inputCut c).body.ops.any fun a => projected (inputCut c).body p a && source (inputCut c).body a == some g.out) = true :=
    List.any_eq_true.mpr ⟨b, hb, by simp [hp, hs]⟩
  have he : Inputs.Data.producer c p g.out = some (g,t) := by
    simp [Inputs.Data.producer, hf, hr, ht]
  refine ⟨t, ht, fun j => ?_⟩
  simp only [featureOf, hs, Option.getD_some, Inputs.Data.condition]
  split
  · rename_i hnone
    rw [he] at hnone
    contradiction
  · rename_i a t' he'
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (he'.symm.trans he))
    exact hv _

end TensorEngine.Core.Netsor
