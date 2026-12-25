/- Soundness of the uniform path obligations consumed by defn.scalar.uniform.
   Chart debt crosses every non-reset edge unless the frame is cleared by a fresh additive draw (`chart_sound`,
   `boundary_sound`). The clearing law: `shape_sound` (a program of shape `affine` in a target is entrywise u + g k in
   any scalar g the target is affine in, under any semantics whose sums are sums and whose products and contractions
   are bilinear), `clears_sound` (the decision's facts: both shapes, and the draw `Dependence.Independent` of the
   producer's inputs and of every other port) and the measure-theoretic law (`fresh_addend_null`,
   `fresh_addend_support`: D + k G with G independent of (D, k) has, off {k = 0}, no mass on a null set and mass on
   every set of positive measure). `cleared_affine` composes the first two: a cleared frame's output is u + g k in the
   draw. Not proved: its link to the measure lemmas (they name no engine definition), that `Independent` (invariance
   under changing the draw) is probabilistic independence, the draw's law and k not vanishing identically (stated in
   the derivation, `onset.fresh_addends`; `Core/ScalarSupport.lean`). -/
import TensorEngine.Core.ScalarSupport
import TensorEngine.Proofs.Core.Dependence
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Probability.Independence.Basic
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.MeasureTheory.Measure.Prod

namespace TensorEngine.Core.Scalar.Support

/-- Chart debt follows every non-reset edge of a frame no fresh additive draw clears; a direct chart retains it even
    at an exact zero. -/
theorem chart_sound (f : Frame) (a : Port) (ha : a ∈ f.ports)
    (hc : a.chart = true) (hr : a.reset = false ∨ a.direct = true) (hn : f.cleared = false) :
    (decideFrame f).chart = true := by
  have crossed : f.ports.any Port.crosses = true :=
    List.any_eq_true.mpr ⟨a, ha, by simp [Port.crosses, hc, hr]⟩
  simp [decideFrame, crossed, hn]

/-- A live chart path cannot silently terminate at an unresolved sensitive reader. -/
theorem boundary_sound (f : Frame) (a : Port) (ha : a ∈ f.ports)
    (hc : a.chart = true) (hr : a.reset = false ∨ a.direct = true) (hn : f.cleared = false)
    (hs : f.sensitive = true) (ok : (decideFrame f).boundary = false) :
    ∀ p ∈ f.ports, p.known = true := by
  have crossed : f.ports.any Port.crosses = true :=
    List.any_eq_true.mpr ⟨a, ha, by simp [Port.crosses, hc, hr]⟩
  simpa [decideFrame, crossed, hn, hs, List.all_eq_true] using ok

/-- Debt leaves a frame with a crossing port only by the fresh additive draw. -/
theorem chart_cleared (f : Frame) (a : Port) (ha : a ∈ f.ports)
    (hc : a.chart = true) (hr : a.reset = false ∨ a.direct = true) (h : (decideFrame f).chart = false) :
    ∃ d, f.addend = some d ∧ d.clears f = true := by
  cases hn : f.cleared with
  | false => rw [chart_sound f a ha hc hr hn] at h
             cases h
  | true => simpa [Frame.cleared, Option.any_eq_true] using hn

section Shape

variable {ι : Type}

/-- The semantics the shape reads: tensors as entry families, sums entrywise, products entrywise and bilinear
    contractions, a fold's value its step. Every other op is any function of its arguments. -/
structure Sem (ι : Type) where
  F : Op → List (ι → ℝ) → ι → ℝ
  neg : ∀ a, F (.co "neg") [a] = -a
  fold : ∀ a rest, F .fold (a :: rest) = a
  add : ∀ a b, F (.co "add") [a, b] = a + b
  sub : ∀ a b, F (.co "sub") [a, b] = a - b
  mul : ∀ a b, F (.co "mul") [a, b] = a * b
  ein_add_left : ∀ a a' b, F .ein [a + a', b] = F .ein [a, b] + F .ein [a', b]
  ein_smul_left : ∀ (c : ℝ) a b, F .ein [c • a, b] = c • F .ein [a, b]
  ein_add_right : ∀ a b b', F .ein [a, b + b'] = F .ein [a, b] + F .ein [a, b']
  ein_smul_right : ∀ (c : ℝ) a b, F .ein [a, c • b] = c • F .ein [a, b]

/-- A node's value as a function of one scalar `g`: the target is `τ`, every other node its op on its arguments. -/
def evalStep (S : Sem ι) (target : Op → Bool) (τ : ℝ → ι → ℝ) (acc : Array (ℝ → ι → ℝ)) (n : Node) : ℝ → ι → ℝ :=
  if target n.op then τ else fun g => S.F n.op (n.args.map fun a => acc.getD a (fun _ => 0) g)

def evals (S : Sem ι) (target : Op → Bool) (τ : ℝ → ι → ℝ) (p : Program) : Array (ℝ → ι → ℝ) :=
  p.nodes.zipIdx.foldl (fun acc (n, _) => acc.push (evalStep S target τ acc n)) #[]

def Const (v : ℝ → ι → ℝ) : Prop := ∃ u, ∀ g, v g = u

def Affine (v : ℝ → ι → ℝ) : Prop := ∃ u k, ∀ g, v g = u + g • k

def Inv : Shape → (ℝ → ι → ℝ) → Prop
  | .coef, v | .clear, v => Const v
  | .linear, v | .affine, v => Affine v
  | .other, _ => True

theorem Const.affine {v : ℝ → ι → ℝ} (h : Const v) : Affine v := by
  obtain ⟨u, hu⟩ := h
  exact ⟨u, 0, fun g => by simp [hu]⟩

private theorem inv_free {s : Shape} {v : ℝ → ι → ℝ} (h : Inv s v) (hf : s.free = true) : Const v := by
  cases s <;> simp_all [Shape.free, Inv]

private theorem inv_reads {s : Shape} {v : ℝ → ι → ℝ} (h : Inv s v) (hf : s.reads = true) : Affine v := by
  cases s <;> simp_all [Shape.reads, Inv]

private theorem inv_neg {s : Shape} {v : ℝ → ι → ℝ} (h : Inv s v) : Inv s (fun g => -v g) := by
  cases s
  case other => trivial
  case coef | clear =>
    obtain ⟨u, hu⟩ := h
    exact ⟨-u, fun g => by simp [hu]⟩
  case linear | affine =>
    obtain ⟨u, k, hu⟩ := h
    exact ⟨-u, -k, fun g => by simp only [hu, neg_add, smul_neg]⟩

private theorem const_bilin {B : (ι → ℝ) → (ι → ℝ) → ι → ℝ} {va vb : ℝ → ι → ℝ} (ha : Const va) (hb : Const vb) :
    Const fun g => B (va g) (vb g) := by
  obtain ⟨u, hu⟩ := ha
  obtain ⟨w, hw⟩ := hb
  exact ⟨B u w, fun g => by simp [hu, hw]⟩

private theorem inv_bilin {B : (ι → ℝ) → (ι → ℝ) → ι → ℝ} (e : Bool)
    (al : ∀ a a' b, B (a + a') b = B a b + B a' b) (sl : ∀ (c : ℝ) a b, B (c • a) b = c • B a b)
    (ar : ∀ a b b', B a (b + b') = B a b + B a b') (sr : ∀ (c : ℝ) a b, B a (c • b) = c • B a b)
    {a b : Shape} {va vb : ℝ → ι → ℝ} (ha : Inv a va) (hb : Inv b vb) :
    Inv (Shape.mul e a b) (fun g => B (va g) (vb g)) := by
  have left : Const va → Affine vb → Affine fun g => B (va g) (vb g) := by
    rintro ⟨u, hu⟩ ⟨w, k, hw⟩
    exact ⟨B u w, B u k, fun g => by simp [hu, hw, ar, sr]⟩
  have right : Affine va → Const vb → Affine fun g => B (va g) (vb g) := by
    rintro ⟨w, k, hw⟩ ⟨u, hu⟩
    exact ⟨B w u, B k u, fun g => by simp [hu, hw, al, sl]⟩
  cases a <;> cases b <;> simp only [Shape.mul, Shape.free, Inv, Bool.and_true, Bool.and_false,
    ↓reduceIte] at ha hb ⊢ <;>
    first
    | trivial
    | exact left ha hb
    | exact right ha hb
    | exact const_bilin ha hb
    | (cases e <;> exact const_bilin ha hb)

private theorem inv_add {B : (ι → ℝ) → (ι → ℝ) → ι → ℝ} (hB : (∀ a b, B a b = a + b) ∨ (∀ a b, B a b = a - b))
    {a b : Shape} {va vb : ℝ → ι → ℝ} (ha : Inv a va) (hb : Inv b vb) :
    Inv (Shape.add a b) (fun g => B (va g) (vb g)) := by
  have aff : Affine va → Affine vb → Affine fun g => B (va g) (vb g) := by
    rintro ⟨u, k, hu⟩ ⟨w, l, hw⟩
    rcases hB with hB | hB
    · exact ⟨u + w, k + l, fun g => by simp [hB, hu, hw, smul_add]; abel⟩
    · exact ⟨u - w, k - l, fun g => by simp [hB, hu, hw, smul_sub]; abel⟩
  unfold Shape.add
  split
  · rename_i h
    obtain ⟨h1, h2⟩ := Bool.and_eq_true_iff.mp h
    exact const_bilin (inv_free ha h1) (inv_free hb h2)
  · split
    · rename_i h
      rcases Bool.or_eq_true_iff.mp h with h | h
      · obtain ⟨h1, h2⟩ := Bool.and_eq_true_iff.mp h
        exact aff (inv_free ha h1).affine (inv_reads hb h2)
      · obtain ⟨h1, h2⟩ := Bool.and_eq_true_iff.mp h
        exact aff (inv_reads ha h1) (inv_free hb h2).affine
    · trivial

/-- One node: shapes describing the earlier values describe this one. -/
theorem step_sound (S : Sem ι) (target : Op → Bool) (clean : List Bool) (factor : Bool) {τ : ℝ → ι → ℝ}
    (hτ : Affine τ) (sh : Array Shape) (vs : Array (ℝ → ι → ℝ))
    (h : ∀ a, Inv (sh.getD a .other) (vs.getD a (fun _ => 0))) (n : Node) :
    Inv (shapeStep target clean factor sh n) (evalStep S target τ vs n) := by
  unfold shapeStep evalStep
  by_cases ht : target n.op = true
  · rw [if_pos ht, if_pos ht]
    exact hτ
  · rw [if_neg ht, if_neg ht]
    split
    · rename_i x hop hargs
      simpa [hop, hargs, S.neg] using inv_neg (h x)
    · rename_i x rest hop hargs
      simpa [hop, hargs, S.fold] using h x
    · rename_i x y hop hargs
      simpa [hop, hargs, S.mul] using inv_bilin (B := fun a b => a * b) true
        (fun a a' b => add_mul a a' b) (fun c a b => smul_mul_assoc c a b)
        (fun a b b' => mul_add a b b') (fun c a b => mul_smul_comm c a b) (h x) (h y)
    · rename_i x y hop hargs
      simpa [hop, hargs] using inv_bilin (B := fun a b => S.F .ein [a, b]) false
        S.ein_add_left S.ein_smul_left S.ein_add_right S.ein_smul_right (h x) (h y)
    · rename_i x y hop hargs
      simpa [hop, hargs] using inv_add (B := fun a b => S.F (.co "add") [a, b]) (Or.inl S.add) (h x) (h y)
    · rename_i x y hop hargs
      simpa [hop, hargs] using inv_add (B := fun a b => S.F (.co "sub") [a, b]) (Or.inr S.sub) (h x) (h y)
    · split
      · rename_i hall
        have hc : Const fun g => S.F n.op (n.args.map fun a => vs.getD a (fun _ => 0) g) := by
          refine ⟨S.F n.op (n.args.map fun a => vs.getD a (fun _ => 0) 0), fun g => ?_⟩
          refine congrArg (S.F n.op) (List.map_congr_left fun a ha => ?_)
          obtain ⟨u, hu⟩ := inv_free (h a) (List.all_eq_true.mp hall a ha)
          rw [hu g, hu 0]
        split <;> exact hc
      · trivial

private theorem fold_sound (S : Sem ι) (target : Op → Bool) (clean : List Bool) (factors : Array Bool)
    {τ : ℝ → ι → ℝ} (hτ : Affine τ) (l : List (Node × Nat)) :
    ∀ (sh : Array Shape) (vs : Array (ℝ → ι → ℝ)), sh.size = vs.size →
      (∀ a, Inv (sh.getD a .other) (vs.getD a (fun _ => 0))) →
      ∀ a, Inv ((l.foldl (fun acc (n, i) => acc.push (shapeStep target clean (factors.getD i false) acc n)) sh).getD
        a .other) ((l.foldl (fun acc (n, _) => acc.push (evalStep S target τ acc n)) vs).getD a (fun _ => 0)) := by
  induction l with
  | nil => intro sh vs _ h; exact h
  | cons x l ih =>
    intro sh vs hs h
    refine ih _ _ (by simp [hs]) fun a => ?_
    have new := step_sound S target clean (factors.getD x.2 false) hτ sh vs h x.1
    rcases Nat.lt_trichotomy a sh.size with hlt | heq | hgt
    · have := h a
      simpa [Array.getD_eq_getD_getElem?, Array.getElem?_push, Nat.ne_of_lt hlt, Nat.ne_of_lt (hs ▸ hlt)] using this
    · subst heq
      have e1 : (sh.push (shapeStep target clean (factors.getD x.2 false) sh x.1)).getD sh.size .other =
          shapeStep target clean (factors.getD x.2 false) sh x.1 := by simp [Array.getD_eq_getD_getElem?]
      have e2 : (vs.push (evalStep S target τ vs x.1)).getD sh.size (fun _ => 0) = evalStep S target τ vs x.1 := by
        simp [hs, Array.getD_eq_getD_getElem?]
      rw [e1, e2]
      exact new
    · have h1 : (sh.push (shapeStep target clean (factors.getD x.2 false) sh x.1)).getD a .other = .other := by
        simp [Array.getD_eq_getD_getElem?, Array.getElem?_push, Nat.ne_of_gt hgt,
          Array.getElem?_eq_none (Nat.le_of_lt hgt)]
      rw [h1]
      trivial

/-- A program's shape in a target describes its value in any scalar the target is affine in. -/
theorem shape_sound (S : Sem ι) (target : Op → Bool) (clean : List Bool) (factors : Array Bool) (p : Program)
    {τ : ℝ → ι → ℝ} (hτ : Affine τ) :
    Inv (shape target clean factors p)
      ((evals S target τ p).getD (p.nodes.length - 1) (fun _ => 0)) :=
  fold_sound S target clean factors hτ _ #[] #[] rfl (fun a => by simp [Inv]) _

end Shape

open Dependence in
/-- What the clearing decision establishes: the slot's port is obligation-free and the frame is `affine` in it; its
    producer `m`, an op of the bound graph, is `linear` in its parameter `p`, which is a draw at every use, is not the
    frame's own, and whose value neither `m`'s inputs nor any other port of the frame depends on. -/
theorem clears_sound {f : Frame} {a : Addend} (h : a.clears f = true) :
    (f.ports.map Port.clean).getD a.slot false = true ∧
    shape (isSlot a.slot) (f.ports.map Port.clean) a.factors f.program = .affine ∧
    shape isParam a.producerClean a.producerFactors a.producer = .linear ∧
    ∃ m p t, m ∈ a.nodes ∧ a.ports[a.slot]? = some t ∧ m.out = t ∧ m.param = some p ∧ a.param ≠ some p ∧
      (∀ u ∈ a.nodes, u.param = some p → u.draw = true) ∧
      Independent.{0, 0} a.nodes a.carries { m with ins := m.ins ++ a.ports.eraseIdx a.slot } p := by
  simp only [Addend.clears, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨hc, -⟩, hs⟩, hp⟩, hd⟩ := h
  refine ⟨hc, hs, hp, ?_⟩
  obtain ⟨⟨n, p⟩, hd⟩ := Option.isSome_iff_exists.mp hd
  simp only [Addend.draw, Option.bind_eq_bind, Option.bind_eq_some_iff] at hd
  obtain ⟨t, ht, m, hm, q, hq, hd⟩ := hd
  split at hd
  · rename_i hfresh
    clear hd
    obtain ⟨hf, hne⟩ := Bool.and_eq_true_iff.mp hfresh
    refine ⟨m, q, t, List.mem_of_find?_eq_some hm, ht, by simpa using List.find?_some hm, hq,
      by simpa using hne, fun u hu hup => ((fresh_facts hf).2.1 u hu hup).1, fresh_independent hf⟩
  · cases hd

/-- The composition: when the decision clears a frame, its output is u + g k in any scalar g its producer's parameter
    is affine in, the producer's value standing for the slot's port. -/
theorem cleared_affine {ι : Type} (S : Sem ι) {f : Frame} {a : Addend} (h : a.clears f = true) {τ : ℝ → ι → ℝ} (hτ : Affine τ) :
    Affine ((evals S (isSlot a.slot)
      ((evals S isParam τ a.producer).getD (a.producer.nodes.length - 1) (fun _ => 0)) f.program).getD
        (f.program.nodes.length - 1) (fun _ => 0)) := by
  obtain ⟨-, hs, hp, -⟩ := clears_sound h
  have producer := shape_sound S isParam a.producerClean a.producerFactors a.producer hτ
  rw [hp] at producer
  have frame := shape_sound S (isSlot a.slot) (f.ports.map Port.clean) a.factors f.program producer
  rw [hs] at frame
  exact frame

section Law

open MeasureTheory ProbabilityTheory

variable {Ω : Type} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {D k G : Ω → ℝ}

private def hit (N : Set ℝ) : Set ((ℝ × ℝ) × ℝ) := {x | x.1.2 ≠ 0 ∧ x.1.1 + x.1.2 * x.2 ∈ N}

private theorem hit_measurable {N : Set ℝ} (hN : MeasurableSet N) : MeasurableSet (hit N) := by
  refine MeasurableSet.inter ?_ ?_
  · exact (measurableSet_singleton (0 : ℝ)).compl.preimage (measurable_snd.comp measurable_fst)
  · exact hN.preimage (by fun_prop)

private theorem section_volume (N : Set ℝ) (d κ : ℝ) (hκ : κ ≠ 0) :
    volume (Prod.mk (d, κ) ⁻¹' hit N) = ENNReal.ofReal |κ⁻¹| * volume N := by
  have : Prod.mk (d, κ) ⁻¹' hit N = (fun g => κ * g) ⁻¹' ((fun g => d + g) ⁻¹' N) := by
    ext g
    simp [hit, hκ]
  rw [this, Real.volume_preimage_mul_left hκ, measure_preimage_add]

private theorem law_eq (hD : Measurable D) (hk : Measurable k) (hG : Measurable G)
    (hind : IndepFun (fun ω => (D ω, k ω)) G P) {N : Set ℝ} (hN : MeasurableSet N) :
    P {ω | k ω ≠ 0 ∧ D ω + k ω * G ω ∈ N} =
      ∫⁻ x, (P.map G) (Prod.mk x ⁻¹' hit N) ∂(P.map fun ω => (D ω, k ω)) := by
  have hDk : Measurable fun ω => (D ω, k ω) := hD.prodMk hk
  have : IsProbabilityMeasure (P.map G) := (Measure.isProbabilityMeasure_map_iff hG.aemeasurable).mpr inferInstance
  rw [← Measure.prod_apply (hit_measurable hN),
    ← (indepFun_iff_map_prod_eq_prod_map_map hDk.aemeasurable hG.aemeasurable).mp hind,
    Measure.map_apply (hDk.prodMk hG) (hit_measurable hN)]
  rfl

/-- The fresh additive draw, no atom: G independent of (D, k) with a law absolutely continuous to Lebesgue gives
    D + k G no mass on a Lebesgue-null set off {k = 0}. -/
theorem fresh_addend_null (hD : Measurable D) (hk : Measurable k) (hG : Measurable G)
    (hind : IndepFun (fun ω => (D ω, k ω)) G P) (hac : P.map G ≪ volume)
    {N : Set ℝ} (hN : MeasurableSet N) (h0 : volume N = 0) :
    P {ω | k ω ≠ 0 ∧ D ω + k ω * G ω ∈ N} = 0 := by
  rw [law_eq hD hk hG hind hN]
  refine (lintegral_congr fun x => ?_).trans lintegral_zero
  obtain ⟨d, κ⟩ := x
  by_cases hκ : κ = 0
  · have : Prod.mk (d, κ) ⁻¹' hit N = ∅ := by
      ext g
      simp [hit, hκ]
    simp [this]
  · exact hac (by rw [section_volume N d κ hκ, h0, mul_zero])

/-- The fresh additive draw, full support: if Lebesgue is also absolutely continuous to G's law (a density positive
    everywhere), D + k G charges every set of positive Lebesgue measure on {k ≠ 0}, whenever that event has mass. -/
theorem fresh_addend_support (hD : Measurable D) (hk : Measurable k) (hG : Measurable G)
    (hind : IndepFun (fun ω => (D ω, k ω)) G P) (hfull : volume ≪ P.map G)
    {N : Set ℝ} (hN : MeasurableSet N) (hpos : volume N ≠ 0) (hk0 : P {ω | k ω ≠ 0} ≠ 0) :
    P {ω | k ω ≠ 0 ∧ D ω + k ω * G ω ∈ N} ≠ 0 := by
  have hDk : Measurable fun ω => (D ω, k ω) := hD.prodMk hk
  have : IsProbabilityMeasure (P.map G) := (Measure.isProbabilityMeasure_map_iff hG.aemeasurable).mpr inferInstance
  rw [law_eq hD hk hG hind hN]
  intro hzero
  rw [lintegral_eq_zero_iff (measurable_measure_prodMk_left (hit_measurable hN))] at hzero
  refine hk0 ?_
  have hsub : {ω | k ω ≠ 0} ⊆ (fun ω => (D ω, k ω)) ⁻¹' {x | (P.map G) (Prod.mk x ⁻¹' hit N) ≠ 0} := by
    intro ω hω
    refine fun h => ?_
    have hv := hfull h
    rw [section_volume N (D ω) (k ω) hω] at hv
    rcases mul_eq_zero.mp hv with h1 | h1
    · exact hω (by simpa using h1)
    · exact hpos h1
  refine measure_mono_null hsub ?_
  have := (ae_iff.mp hzero)
  exact (Measure.map_apply_of_aemeasurable hDk.aemeasurable (by
    exact (measurableSet_singleton (0 : ENNReal)).compl.preimage
      (measurable_measure_prodMk_left (hit_measurable hN)))).symm.trans (by simpa using this)

end Law

/-- A join with no fresh source, whose operands have uniform ancestry, retains that
    obligation. An application cannot consume it without knowing every input value. -/
theorem join_sound (f : Frame) (hne : f.ports ≠ [])
    (hn : ∀ i n, f.program.nodes[i]? = some n →
      fresh f.zeroParam f.zeroStart (f.drawStart.getD i true) n.op = false)
    (hp : ∀ p ∈ f.ports, p.known = true ∨ p.pending = true) :
    (decideFrame f).pending = true ∧
    (∀ n, f.program.nodes.getLast? = some n → application n.op = true →
      (decideFrame f).needImage = false → ∀ p ∈ f.ports, p.known = true) := by
  have hclosed : f.program.nodes.zipIdx.all (fun (n,i) =>
      !fresh f.zeroParam f.zeroStart (f.drawStart.getD i true) n.op) = true := by
    refine List.all_eq_true.mpr ?_
    rintro ⟨n,i⟩ he
    change (!fresh f.zeroParam f.zeroStart (f.drawStart.getD i true) n.op) = true
    rw [hn i n (List.mem_zipIdx_iff_getElem?.mp he)]
    rfl
  have pending : f.ports.all (fun p => p.known || p.pending) = true := by
    simpa [List.all_eq_true] using hp
  have marked : (decideFrame f).pending = true := by
    simp only [decideFrame, hclosed, pending]
    simp [hne]
  refine ⟨marked, ?_⟩
  intro n hn' ha ok
  change ((decideFrame f).pending && (f.program.nodes.any (fun n => needsKernel n.op) ||
          (f.program.nodes.getLast?.any (fun n => application n.op) && !f.ports.all (·.known)))) = false at ok
  simp [marked, hn', ha, List.all_eq_true] at ok
  exact ok.2

/-- Neither a deterministic mask nor a constant parameter releases a pending image. -/
theorem kernel_sound (f : Frame) (pending : (decideFrame f).pending = true)
    (n : Node) (hn : n ∈ f.program.nodes) (hk : needsKernel n.op = true) :
    (decideFrame f).needImage = true := by
  have found : f.program.nodes.any (fun n => needsKernel n.op) = true :=
    List.any_eq_true.mpr ⟨n, hn, hk⟩
  change ((decideFrame f).pending && (f.program.nodes.any (fun n => needsKernel n.op) ||
          (f.program.nodes.getLast?.any (fun n => application n.op) && !f.ports.all (·.known)))) = true
  simp only [pending, found, Bool.true_or, Bool.true_and]

/-- No mixed zero verdict can be consumed as a nonzero update. -/
theorem consistent_sound (xs : List Rat) (ok : consistent xs = true) :
    (∀ x ∈ xs, x = 0) ∨ (∀ x ∈ xs, x ≠ 0) := by
  rcases Bool.or_eq_true_iff.mp ok with z | nz
  · left
    simpa [List.all_eq_true] using z
  · right
    intro x hx eq
    subst x
    have := List.all_eq_true.mp nz 0 hx
    norm_num [Precision.halfUlp] at this

/-- Conditional on the model/executor correspondence and error budget stated to the
    user, an enclosed square stays strictly between zero and the overflow threshold. -/
theorem margin_sound {lo hi : Rat} {realSquare executedSquare : ℝ}
    (ok : margin lo hi = true) (lower : lo ≤ realSquare) (upper : realSquare ≤ hi)
    (down : realSquare - (1 + hi) / 256 ≤ executedSquare)
    (up : executedSquare ≤ realSquare + (1 + hi) / 256) :
    0 < executedSquare ∧ executedSquare < 65504 ^ 2 := by
  simp only [margin, decide_eq_true_eq] at ok
  have realBounds : (0 : ℝ) < (lo : ℝ) - (1 + (hi : ℝ)) / 256 ∧
      (hi : ℝ) + (1 + (hi : ℝ)) / 256 < 65504 ^ 2 := by exact_mod_cast ok
  constructor <;> linarith [realBounds.1, realBounds.2]

end TensorEngine.Core.Scalar.Support
