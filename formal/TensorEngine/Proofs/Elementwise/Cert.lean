/- `mul_forward`, `add_forward` and `reshape_backward_scatter` with their stated premise replaced by the verified
   core's certificate fact (`Cert.moment`'s reply, `GOp.shows`), under the model boundary of
   `Proofs/Core/Moments.lean` (independent draws, `MomentEntry`, `AddRun`) and `Core/Selection.lean` (the moves'
   maps) only. `mul_forward_cert_example` shows the moment reply's premise holding of a concrete certificate. -/
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.Core.Moments

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Core Core.Cert

/-- `mul_forward_identity` at an op whose moment reply is `independent product factors`: its hypothesis
    `IndepFun X Y` is `Cert.moment_sound_mul`'s conclusion for every pair of entries of the two operands. -/
theorem mul_forward_of_cert {c : Cert} {j : ℕ} {g : GOp} {Ω : Type} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] {law : MomentDraw → MeasurableSpace Ω}
    (op : c.ops[j]? = some g) (h : c.moment j = some "independent product factors")
    (le : ∀ i, law i ≤ MeasureSpace.toMeasurableSpace) (ind : iIndep law (volume : Measure Ω)) :
    ∃ x y, g.ins = [x, y] ∧ ∀ X Y, MomentEntry c law x X → MomentEntry c law y Y →
      MemLp X 2 volume → MemLp Y 2 volume →
      (∫ ω : Ω, (Ops.mulElem (X ω) (Y ω)) ^ 2) = (∫ ω : Ω, (X ω) ^ 2) * ∫ ω : Ω, (Y ω) ^ 2 := by
  obtain ⟨x, y, ins, indep⟩ := moment_sound_mul op h le ind
  exact ⟨x, y, ins, fun X Y hx hy hX hY => mul_forward_identity_holds X Y hX hY (indep X Y hx hy)⟩

/-- `add_forward_identity` at an op whose moment reply is `orthogonal addends`: its hypothesis E[XY] = 0 is
    `Cert.moment_sound_add`'s conclusion for the two addends the op reads (the second input, else the parameter or
    fixed offset). -/
theorem add_forward_of_cert {c : Cert} {j : ℕ} {g : GOp} {Ω : Type} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] {A : Option ℕ → Ω → ℝ}
    (op : c.ops[j]? = some g) (h : c.moment j = some "orthogonal addends")
    (run : AddRun c g (volume : Measure Ω) A)
    (hX : MemLp (A (some 0)) 2 volume)
    (hY : MemLp (A (if g.ins.length = 2 then some 1 else none)) 2 volume) :
    ∫ ω, (Ops.biasAdd (A (some 0) ω) (A (if g.ins.length = 2 then some 1 else none) ω)) ^ 2
      = (∫ ω, (A (some 0) ω) ^ 2) + ∫ ω, (A (if g.ins.length = 2 then some 1 else none) ω) ^ 2 :=
  (add_forward_identity_holds _ _ 0).1 hX hY (moment_sound_add op h run)

/-- `add_forward_identity`'s offset form at such an op with a fixed offset: `AddRun.offset` makes the second addend
    a constant, and its orthogonality to the input is all the identity uses. -/
theorem add_forward_offset_of_cert {c : Cert} {j : ℕ} {g : GOp} {Ω : Type} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] {A : Option ℕ → Ω → ℝ}
    (op : c.ops[j]? = some g) (h : c.moment j = some "orthogonal addends")
    (run : AddRun c g (volume : Measure Ω) A) (param : g.param = none) (len : g.ins.length = 1)
    (hX : MemLp (A (some 0)) 2 volume) (ω₀ : Ω) :
    ∫ ω, (Ops.offsetBy (A (some 0) ω) (A none ω₀)) ^ 2 = (∫ ω, (A (some 0) ω) ^ 2) + (A none ω₀) ^ 2 := by
  have const : A none = fun _ => A none ω₀ := funext fun ω => run.offset param len ω ω₀
  have hY : MemLp (A (if g.ins.length = 2 then some 1 else none)) 2 volume := by
    rw [len, if_neg (by decide), const]
    exact memLp_const _
  have key := add_forward_of_cert op h run hX hY
  rw [len, if_neg (by decide), const] at key
  simpa [Ops.offsetBy, Ops.biasAdd] using key

/-- A term's moves compose to an injective position map where each move of an injective kind is injective. -/
private theorem moves_injective {α : Type} {kinds : List String} {fs : List (α → α)}
    (all : List.Forall₂ (fun k f => Selection.injectiveMove k = true → Function.Injective f) kinds fs)
    (h : Selection.once (some kinds) = true) : Function.Injective (fs.foldr (· ∘ ·) id) := by
  induction all with
  | nil => exact Function.injective_id
  | cons hf _ ih =>
    simp only [Selection.once, List.all_cons, Bool.and_eq_true] at h
    exact (hf h.1).comp (ih (by simpa [Selection.once] using h.2))

/-- `reshape_backward_scatter_identity` at an op that shows `injective selection` itself (`GOp.shows`): its hypothesis
    `Function.Injective σ` follows for the index map σ that reads the composed position maps `fs` of the term's moves
    in coordinates (`ι` numbers the output positions injectively, `π` the input positions), for any maps, one per
    move, that are injective at the injective kinds (the trusted part of `Core/Selection.lean`). -/
theorem reshape_backward_scatter_of_cert {g : GOp} (h : g.shows selectionPremise = true) :
    ∃ kinds, g.moves = some kinds ∧ ∀ {α : Type} (fs : List (α → α)),
      List.Forall₂ (fun k f => Selection.injectiveMove k = true → Function.Injective f) kinds fs →
      ∀ (m n : ℕ) (ι : Fin m → α) (π : Fin n → α) (σ : Fin m → Fin n) (dy : Fin m → ℝ),
        Function.Injective ι → (∀ i, π (σ i) = fs.foldr (· ∘ ·) id (ι i)) →
        (n : ℝ) * Ops.meanSquare n (Ops.scatter σ dy) = (m : ℝ) * Ops.meanSquare m dy := by
  have once : Selection.once g.moves = true := (Bool.and_eq_true_iff.mp h).2
  match eq : g.moves with
  | none => simp [eq, Selection.once] at once
  | some kinds =>
    refine ⟨kinds, rfl, fun fs all m n ι π σ dy hι hσ => ?_⟩
    refine reshape_backward_scatter_identity_holds m n σ dy fun i i' e => ?_
    exact hι (moves_injective all (eq ▸ once) (by rw [← hσ i, ← hσ i', e]))

/-- An op reading `ins` with its parameter `param` a sign-symmetric draw of unknown value, as `parse` would hold it
    without a term. -/
private def drawOp (ins encs : List String) (out : String) (param : Option String)
    (fields : Rules.Protocol.Fields) : GOp :=
  { ins, encs, out, stream := none, param, factor := none, budget := [], unit := false, mapped := false, split := false,
    zero := false, prog := none, draw := param.isSome, unknown := param.isSome, psum := false, odd := [], carry := [],
    blocks := [], regroup := [], sums := [], joint := [], addends := false, overlap := {}, loss := false, sends := [],
    csum := false, osum := false, live := false, ignored := false, cut := [], fields }

/-- The product of a position embedding (draw `W`) and a linear map (draw `V`) of the data `h`: two cones with no
    common draw. -/
private def mulCert : Cert :=
  { graph := [],
    ops := [drawOp ["pos"] ["position_index"] "x" (some "W") [],
      drawOp ["h"] ["_"] "y" (some "V") [],
      drawOp ["x", "y"] ["_", "_"] "z" none [("kind", "mul")]],
    vars := [("sigma", "W"), ("sigma", "V")], axis := "width", order := [],
    lp := { names := [], rows := [], baseRowCount := 0, pins := [], point := [], steps := [] },
    calls := [], whys := [], assume := [], stated := [], decided := [] }

/-- `mul_forward_of_cert`'s premise holds: `mulCert`'s reply at its product is `independent product factors`, so the
    product law holds of every model of it. -/
theorem mul_forward_cert_example {Ω : Type} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {law : MomentDraw → MeasurableSpace Ω} (le : ∀ i, law i ≤ MeasureSpace.toMeasurableSpace)
    (ind : iIndep law (volume : Measure Ω)) (X Y : Ω → ℝ) (hx : MomentEntry mulCert law "x" X)
    (hy : MomentEntry mulCert law "y" Y) (hX : MemLp X 2 volume) (hY : MemLp Y 2 volume) :
    (∫ ω : Ω, (Ops.mulElem (X ω) (Y ω)) ^ 2) = (∫ ω : Ω, (X ω) ^ 2) * ∫ ω : Ω, (Y ω) ^ 2 := by
  have reply : mulCert.moment 2 = some "independent product factors" := by decide
  obtain ⟨x, y, ins, law_holds⟩ := mul_forward_of_cert (c := mulCert) (j := 2) rfl reply le ind
  obtain ⟨rfl, rfl⟩ : "x" = x ∧ "y" = y := by simpa [drawOp] using ins
  exact law_holds X Y hx hy hX hY

end TensorEngine
