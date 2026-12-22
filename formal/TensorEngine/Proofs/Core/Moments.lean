/- The three typed replies of Cert.moment. As for Dependence and Slices, the graph, local
   op semantics, independent draw law and declared slice symmetries are the model boundary. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Core.CertData
import TensorEngine.Proofs.Core.Orthogonal
import TensorEngine.Proofs.Core.Product
import TensorEngine.Proofs.Core.ScalarTerm

namespace TensorEngine.Core.Cert

open MeasureTheory ProbabilityTheory

variable {c : Cert} {j : ℕ} {g : GOp}

private theorem moment_cases {r : String} (op : c.ops[j]? = some g) (h : c.moment j = some r) :
    (r = "nonzero norm rows" ∧ ∃ p m e, g.program = some (p, m, e) ∧ normPositive p) ∨
    (r = "independent product factors" ∧ ∃ x y, g.ins = [x, y] ∧ (c.apart x y ∨ c.apart y x)) ∨
    (r = "orthogonal addends" ∧ c.orthogonal g) := by
  simp only [Cert.moment, op, Option.bind_eq_bind, Option.bind] at h
  split at h
  · left
    simp [guard] at h
    split_ifs at h
    · rename_i ok
      cases h
      exact ⟨rfl, by simpa [Option.any_eq_true] using ok⟩
  split at h
  · right
    left
    split at h
    · rename_i x y eq
      simp [guard] at h
      split_ifs at h
      · rename_i ok
        cases h
        exact ⟨rfl, x, y, eq, ok⟩
    · cases h
  right
  right
  simp [guard] at h
  split_ifs at h
  · rename_i ok
    cases h
    exact ⟨rfl, ok.2⟩

/-- At every reciprocal root and clamped division of the bound program, the denominator
    is positive on every row, including the zero row. -/
theorem moment_sound_norm (op : c.ops[j]? = some g) (h : c.moment j = some "nonzero norm rows") :
    ∃ p m e, g.program = some (p, m, e) ∧ p.nodes.filterMap normDivisor ≠ [] ∧
      ∀ {K v}, Scalar.Executes K ⟨.exact, [], none, none, none⟩ p.nodes v →
      ∀ n ∈ p.nodes, ∀ i, normDivisor n = some i → ∀ x, v i (some x) →
        0 < (match n.op with | .co "rsqrt" => Real.sqrt x | _ => x) := by
  obtain ⟨-, p, m, e, hp, ok⟩ | ⟨bad, -⟩ | ⟨bad, -⟩ := moment_cases op h
    <;> try contradiction
  obtain ⟨ne, all⟩ := Bool.and_eq_true_iff.mp ok
  refine ⟨p, m, e, hp, by simpa using ne, ?_⟩
  intro K v run n hn i hi x hx
  have pos := (Scalar.model_sign (Scalar.facts_sound run) hx).pos
    (List.all_eq_true.mp all i (List.mem_filterMap.mpr ⟨n, hn, hi⟩))
  split
  · exact Real.sqrt_pos.2 pos
  · exact pos

/-! The data form a single random source. A parameter source includes all its copies;
    a noise source includes all fresh draws of that op. -/
inductive MomentDraw
  | data
  | noise (out : String)
  | param (name : String)

variable {Ω : Type} [mΩ : MeasurableSpace Ω] {μ : Measure Ω}
  {law : MomentDraw → MeasurableSpace Ω}

abbrev graphNodes (c : Cert) := c.ops.map (·.node c)

def sources (c : Cert) (t : String) : Set MomentDraw
  | .data => ∃ x, Product.Reaches (graphNodes c) t x ∧ x ∉ c.positions ∧ ¬∃ n ∈ (graphNodes c), n.out = x
  | .noise x => Product.Reaches (graphNodes c) t x ∧ ∃ o ∈ c.ops, o.out = x
  | .param p => ∃ o ∈ c.ops, Product.Reaches (graphNodes c) t o.out ∧ o.param = some p

/-- Coordinate semantics: position_index is one_hot(arange), not a random token.
    An op is any measurable map of the listed input tensors, its parameter and its
    own noise. Carries copy the block output. -/
inductive MomentEntry (c : Cert) (law : MomentDraw → MeasurableSpace Ω) : String → (Ω → ℝ) → Prop
  | position {x} (hx : x ∈ c.positions) (i k : ℕ) :
      MomentEntry c law x (fun _ => if i = k then 1 else 0)
  | data {x f} (hx : x ∉ c.positions) (leaf : ¬∃ n ∈ (graphNodes c), n.out = x)
      (meas : Measurable[law .data] f) : MomentEntry c law x f
  | op {o : GOp} (ho : o ∈ c.ops) (input : String → ℕ → Ω → ℝ) {f}
      (reads : ∀ x ∈ o.ins, ∀ k, MomentEntry c law x (input x k))
      (localMap : ∀ a : MeasurableSpace Ω, law (.noise o.out) ≤ a →
        (∀ p, o.param = some p → law (.param p) ≤ a) →
        (∀ x ∈ o.ins, ∀ k, Measurable[a] (input x k)) → Measurable[a] f) :
      MomentEntry c law o.out f
  | carry {b f} (hb : b ∈ c.streams) (input : MomentEntry c law b.output f) : MomentEntry c law b.start f

omit mΩ in
private theorem entry_measurable {t x f} (run : MomentEntry c law x f)
    (nc : ∀ b ∈ c.streams, ¬Product.Reaches (graphNodes c) t b.start)
    (reach : Product.Reaches (graphNodes c) t x) :
    Measurable[⨆ i ∈ sources c t, law i] f := by
  have incl (i) (hi : i ∈ sources c t) : law i ≤ ⨆ j ∈ sources c t, law j :=
    le_iSup_of_le i (le_iSup_of_le hi le_rfl)
  induction run with
  | position => exact measurable_const
  | data hx leaf meas => exact meas.mono (incl .data ⟨_, reach, hx, leaf⟩) le_rfl
  | @op o ho input f reads localMap ih =>
    refine localMap _ (incl (.noise o.out) ⟨reach, o, ho, rfl⟩)
      (fun p hp => incl (.param p) ⟨o, ho, reach, hp⟩) ?_
    exact fun x hx k => ih x hx k (.step (n := o.node c) (List.mem_map.mpr ⟨o, ho, rfl⟩) reach hx)
  | carry hb => exact absurd reach (nc _ hb)

private theorem apart_indep {x y X Y} (sep : c.apart x y)
    (le : ∀ i, law i ≤ mΩ) (ind : iIndep law μ)
    (hx : MomentEntry c law x X) (hy : MomentEntry c law y Y) : IndepFun X Y μ := by
  obtain ⟨-, -, nc, fixed, sides⟩ := Product.isolated_sound.{0, 0} sep
  simp only [List.map_map, Function.comp_def, GOp.productOp] at nc fixed sides
  have disjoint : Disjoint (sources c x) (sources c y) := by
    apply Set.disjoint_left.mpr
    intro i hi hj
    cases i with
    | data =>
      obtain ⟨t, ht, free, leaf⟩ := hi
      exact leaf ((fixed t ht).resolve_left free)
    | noise t =>
      obtain ⟨hr, o, ho, rfl⟩ := hi
      exact (sides (o.productOp c) (List.mem_map.mpr ⟨o, ho, rfl⟩) hr).1 hj.1
    | param p =>
      obtain ⟨o, ho, hr, hp⟩ := hi
      obtain ⟨n, hn, hs, hq⟩ := hj
      exact (sides (o.productOp c) (List.mem_map.mpr ⟨o, ho, rfl⟩) hr).2.1
        (n.productOp c) (List.mem_map.mpr ⟨n, hn, rfl⟩) hs p hp hq
  exact indep_of_indep_of_le (indep_iSup_of_disjoint le ind disjoint)
    (entry_measurable (t := x) hx (fun b hb => (nc b hb).1) .refl).comap_le
    (entry_measurable (t := y) hy (fun b hb => (nc b hb).2) .refl).comap_le

/-- Unconditional independence, not merely conditional on the input batch. -/
theorem moment_sound_mul (op : c.ops[j]? = some g) (h : c.moment j = some "independent product factors")
    (le : ∀ i, law i ≤ mΩ) (ind : iIndep law μ) :
    ∃ x y, g.ins = [x, y] ∧ ∀ X Y, MomentEntry c law x X → MomentEntry c law y Y → IndepFun X Y μ := by
  obtain ⟨bad, -⟩ | ⟨-, x, y, eq, sep⟩ | ⟨bad, -⟩ := moment_cases op h
    <;> try contradiction
  refine ⟨x, y, eq, fun _ _ hx hy => ?_⟩
  exact sep.elim (fun s => apart_indep s le ind hx hy) (fun s => (apart_indep s le ind hy hx).symm)


open Slices Orthogonal

/-- Input slots are numbered; none is the parameter, or the constant in an offset.
    The same trusted slice semantics as Slices.lean: a slice flip is measure preserving,
    odd on its coordinate, and leaves slots not reading the draw unchanged. -/
structure AddRun (c : Cert) (g : GOp) (μ : Measure Ω) (A : Option ℕ → Ω → ℝ) : Prop where
  slice : ∀ i t k ps b, g.ins[i]? = some t → Sliced.{0, 0} (graphNodes c) c.streams t k ps b →
    ∃ σ, MeasurePreserving σ μ μ ∧ Function.Involutive σ ∧
      (∀ w, A (some i) (σ w) = -A (some i) w) ∧
      (Through.{0, 0} (graphNodes c) c.streams (g.node c) i ps →
        ∀ z, z ≠ some i → ∀ w, A z (σ w) = A z w)
  parameter : ∀ p, g.param = some p → g.draw → Drawn (graphNodes c) p →
    Dependence.Independent.{0, 0} (graphNodes c) c.streams (g.node c) p → Negates μ A none
  offset : g.param = none → g.ins.length = 1 → ∀ u v, A none u = A none v

variable {A : Option ℕ → Ω → ℝ}

private theorem AddRun.negates (run : AddRun c g μ A) {i}
    (flip : FlipsAlone.{0, 0} (graphNodes c) c.streams (g.node c) i) : Negates μ A i := by
  cases i with
  | none =>
    obtain ⟨p, hp, hd, hi, draw⟩ := flip
    exact run.parameter p hp hd draw hi
  | some i =>
    obtain ⟨t, k, ps, b, ht, hs, through⟩ := flip
    obtain ⟨σ, mp, inv, odd, fix⟩ := run.slice i t k ps b ht hs
    exact ⟨σ, mp, inv, odd, fix through⟩

/-- The two addends actually read: slots zero and one for a sum, slot zero and
    the parameter or fixed table entry for a shift. -/
theorem moment_sound_add (op : c.ops[j]? = some g) (h : c.moment j = some "orthogonal addends")
    (run : AddRun c g μ A) :
    ∫ w, A (some 0) w * A (if g.ins.length = 2 then some 1 else none) w ∂μ = 0 := by
  obtain ⟨bad, -⟩ | ⟨bad, -⟩ | ⟨-, ok⟩ := moment_cases op h
    <;> try contradiction
  have pair {y : Option ℕ} (a : Addend (g.node c) (some 0)) (b : Addend (g.node c) y)
      (ne : y ≠ some 0)
      (u : uncorrelated (Dependence.analyse (graphNodes c) c.streams)
        (facts (graphNodes c) c.streams (Dependence.analyse (graphNodes c) c.streams)) (g.node c)) :
      ∫ w, A (some 0) w * A y w ∂μ = 0 := by
    rcases uncorrelated_sound.{0, 0} u a b ne.symm with flip | flip
    · exact cross_moment (run.negates flip) ne
    · simp_rw [mul_comm (A (some 0) _)]
      exact cross_moment (run.negates flip) ne.symm
  have decision := (Bool.and_eq_true_iff.mp ok).2
  split at decision
  · rename_i x ins param
    obtain ⟨⟨k, ps, b⟩, mem⟩ := List.exists_mem_of_ne_nil _ (by simpa using decision)
    obtain ⟨σ, mp, inv, odd, -⟩ := run.slice 0 x k ps b (by simp [ins]) (facts_sound mem)
    have len : g.ins.length = 1 := by simp [ins]
    simp only [len, show ¬(1 : ℕ) = 2 by decide, ite_false]
    let B : Bool → Ω → ℝ := fun z => if z then A (some 0) else A none
    have neg : Negates μ B true := by
      refine ⟨σ, mp, inv, odd, ?_⟩
      rintro (_|_) ne w
      · exact run.offset param len _ _
      · contradiction
    exact cross_moment (y := false) neg (by decide)
  · rename_i _ _ ins _
    simp only [ins, List.length_cons, List.length_nil, ite_true]
    exact pair (by simp [Addend, GOp.node, ins]) (by simp [Addend, GOp.node, ins]) (by decide) decision
  · rename_i _ _ ins param
    simp only [ins, List.length_cons, List.length_nil]
    exact pair (by simp [Addend, GOp.node, ins]) (by simp [Addend, GOp.node, param]) (by decide) decision
  · cases decision

end TensorEngine.Core.Cert
