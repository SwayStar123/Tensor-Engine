/- Preconditions of the convex reads at init (`pool`, `depth_read`, `attend` over sizes of scale N^0): each executed
   through layout bijections as its `Ops` op (`Ops.pool` / `Ops.poolOverlap`, `Ops.depthRead`, `Ops.attendMap`), every
   output entry `Ops.attend` of weights over slots reading input entries (`ConvexRead`, shown in `Kinds/Mix.lean`):
   pool's and depth_read's own softmax, attend's probabilities row-stochastic by their certificate (`RowsTie`). -/
import TensorEngine.AbsInt.Node
import TensorEngine.Ops.ConvexRead
import TensorEngine.OpsReal

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- What a convex read's slot reads: entry `j` of input `a` (`some (a, j)`), or 0 (`none`, an empty slot). -/
def slotVal (xs : List (ℕ → ℝ)) : Option (ℕ × ℕ) → ℝ
  | some (a, j) => xs.getD a 0 j
  | none => 0

/-- A convex read: output entry `i` is `Ops.attend` of the weights `wt N ω xs i` over its `K N` slots, slot `k`
    reading `slotVal xs (slot N i k)` (zero past the output). -/
noncomputable def convexExec (od K : ℝ → ℕ) (slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ))
    (wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ) :
    ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N ω xs i =>
  if i < od N then Ops.attend (T := K N) (fun k => wt N ω xs i k) (fun k => slotVal xs (slot N i k)) else 0

/-- A convex read's constants: upper only, `Σ_a load_a hi_a` over its inputs, beyond their thresholds. -/
def convexκ (load : ℕ → ℝ) (cs : List Cert) : ℝ × Option ℝ × ℝ :=
  (∑ a ∈ Finset.range cs.length, load a * ((cs[a]?).map (·.hi)).getD 0, none, cs.foldr (fun c t => max c.N0 t) 0)

/-- The weights of a convex read at the node's inputs at `N`: nonnegative, summing to at most 1 over each output
    entry's slots, for every draw. -/
def SubProbAt (od K : ℝ → ℕ) (wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ) (ins : Inputs Ω)
    (N : ℝ) : Prop :=
  ∀ ω, ∀ i < od N, (∀ k < K N, 0 ≤ wt N ω (ins.vals.map (· N ω)) i k) ∧
    ∑ k : Fin (K N), wt N ω (ins.vals.map (· N ω)) i k ≤ 1

/-- Sub-probability weights at every `N ≥ 1`. -/
def SubProb (od K : ℝ → ℕ) (wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ)
    (ins : Inputs Ω) : Prop :=
  ∀ N : ℝ, 1 ≤ N → SubProbAt od K wt ins N

/-- The slots' load: every slot reads an entry of an input (or nothing), and for every inputs `xs` the squares the
    slots read average to at most `Σ_a load_a ms(xs_a)` over the output (input `a`'s entries each read by at most
    `load_a od / d_a` slots). -/
def SlotLoad (od K : ℝ → ℕ) (slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ)) (load : ℕ → ℝ)
    (ins : Inputs Ω) : Prop :=
  ∀ N : ℝ, 1 ≤ N → (∀ i < od N, ∀ k < K N, ∀ a j, slot N i k = some (a, j) →
      a < ins.dims.length ∧ j < (ins.dims.getD a 0) N) ∧
    ∀ xs : List (ℕ → ℝ), (∑ i : Fin (od N), ∑ k : Fin (K N), slotVal xs (slot N i k) ^ 2) / od N ≤
      ∑ a ∈ Finset.range ins.dims.length, load a * ms ((ins.dims.getD a 0) N) (xs.getD a 0)

/-- The weights are a measurable function of the inputs and the node's own draws: measurable for every σ-algebra
    the inputs' entries and the own draws' sources are measurable for (the sources sub-σ-algebras). -/
def WeightsMeas (S : String → ℝ → MeasurableSpace Ω) (n : Node Ω)
    (wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ)
    (ins : Inputs Ω) : Prop :=
  (∀ l ∈ n.op.src.getD [], ∀ N, S l N ≤ ‹MeasurableSpace Ω›) ∧
  ∀ (N : ℝ) (m : MeasurableSpace Ω), 1 ≤ N →
    (∀ a < ins.dims.length, Measurable[m] fun ω (j : Fin ((ins.dims.getD a 0) N)) => (ins.vals.getD a 0) N ω j) →
    (∀ l ∈ n.op.src.getD [], S l N ≤ m) → ∀ i k, Measurable[m] fun ω => wt N ω (ins.vals.map (· N ω)) i k

/-- A convex read with loads `load ≥ 0`, `K` slots per output entry read at `slot` with weights `wt`: no pretrained
    part, executed as `convexExec` with weights measurable in the inputs and own draws (`WeightsMeas`), the slots'
    load (`SlotLoad`), constants `convexκ load`, no law fact. -/
def ConvexRead (load : ℕ → ℝ) (K : ℝ → ℕ) (slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ))
    (wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ) (S : String → ℝ → MeasurableSpace Ω)
        (n : Node Ω) (ins : Inputs Ω)
    (od : ℝ → ℕ) : Prop :=
  pretrainedShape n.op.p = false ∧ ins.dims.length = ins.vals.length ∧ (∀ a, 0 ≤ load a) ∧
    n.exec = convexExec od K slot wt ∧ n.κ = convexκ load ∧ n.law = (fun _ => {}) ∧
    SlotLoad od K slot load ins ∧ WeightsMeas S n wt ins

/-- `g`, a function of the node's own draws: their sources are measurable, and `g` is for every σ-algebra they are
    measurable for. -/
def OwnMeas {ι : ℝ → Type*} (S : String → ℝ → MeasurableSpace Ω) (n : Node Ω)
    (g : ∀ N, Ω → ι N → ℝ) : Prop :=
  (∀ l ∈ n.op.src.getD [], ∀ N, S l N ≤ ‹MeasurableSpace Ω›) ∧
  ∀ (N : ℝ) (m : MeasurableSpace Ω), (∀ l ∈ n.op.src.getD [], S l N ≤ m) → ∀ x, Measurable[m] fun ω =>
      g N ω x

/-- `pool` without overlap through layouts: output entry `oix (l, i, j)` is lane `l`'s `Ops.pool` (blocks of `R`) of
    the values (input 0) and logits (input 1) at `vix (l, t, j)`, with the bias `bias N ω (l, s, j)`. -/
noncomputable def poolExec (L T R D d od : ℝ → ℕ) (vix : ∀ N, Fin (L N) × Fin (T N) × Fin (D N) ≃ Fin (d N))
    (oix : ∀ N, Fin (L N) × Fin (T N / R N) × Fin (D N) ≃ Fin (od N))
    (bias : ∀ N, Ω → Fin (L N) × Fin (R N) × Fin (D N) → ℝ) :
    ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N ω xs o =>
  if h : o < od N then
    let t := (oix N).symm ⟨o, h⟩
    Ops.pool (fun p c => xs.getD 0 0 (vix N (t.1, p, c))) (fun p c => xs.getD 1 0 (vix N (t.1, p, c)))
      (fun s c => bias N ω (t.1, s, c)) t.2.1 t.2.2
  else 0

/-- `pool` with overlap through layouts: as `poolExec`, by `Ops.poolOverlap` over `H + H` input channels. -/
noncomputable def poolOverlapExec (L T R H d od : ℝ → ℕ)
    (vix : ∀ N, Fin (L N) × Fin (T N) × Fin (H N + H N) ≃ Fin (d N))
    (oix : ∀ N, Fin (L N) × Fin (T N / R N) × Fin (H N) ≃ Fin (od N))
    (bias : ∀ N, Ω → Fin (L N) × Fin (R N) × Fin (H N + H N) → ℝ) :
    ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ :=
  fun N ω xs o =>
    if h : o < od N then
      let t := (oix N).symm ⟨o, h⟩
      Ops.poolOverlap (fun p c => xs.getD 0 0 (vix N (t.1, p, c))) (fun p c => xs.getD 1 0 (vix N (t.1, p, c)))
        (fun s c => bias N ω (t.1, s, c)) t.2.1 t.2.2
    else 0

/-- Pool over blocks of scale `N^0`: no pretrained part, executed as `poolExec` or `poolOverlapExec` (any layouts, a
    bias of the node's own draws) on its two inputs of one size `d ≤ load_0 od` (values read once each), loads
    `load ≥ 0` zero but on the values, constants `convexκ load`, no law fact, the rule's block size of value 0. -/
def poolFixed (load : ℕ → ℝ) : Precond Ω := fun A r _ S n _ ins od =>
  pretrainedShape n.op.p = false ∧ (∀ a, 0 ≤ load a) ∧ (∀ a, a ≠ 0 → load a = 0) ∧
      n.κ = convexκ load ∧
    n.law = (fun _ => {}) ∧ ∃ d, ins.dims = [d, d] ∧ ins.vals.length = 2 ∧
    (∀ N : ℝ, 1 ≤ N → (d N : ℝ) ≤ load 0 * od N) ∧
    ((∃ L T R D vix oix bias, OwnMeas S n bias ∧ n.exec = poolExec L T R D d od vix oix bias) ∨
      ∃ L T R H vix oix bias, OwnMeas S n bias ∧ n.exec = poolOverlapExec L T R H d od vix oix bias) ∧
    ∃ b, n.op.op.block = some b ∧ Exp.val A r b = 0

/-- `depth_read` through layouts: output entry `oix (l, f)` is `Ops.depthRead eps` at position `l` of the stack
    (input 0) at `six (l, s, f)` and the partial sums (input 1, `P ≤ 1` in torch) at `pix (l, p, f)`, by the query
    `query N ω`. -/
noncomputable def depthReadExec (eps : ℝ) (L Sd P F d0 d1 od : ℝ → ℕ)
    (six : ∀ N, Fin (L N) × Fin (Sd N) × Fin (F N) ≃ Fin (d0 N))
    (pix : ∀ N, Fin (L N) × Fin (P N) × Fin (F N) ≃ Fin (d1 N))
        (oix : ∀ N, Fin (L N) × Fin (F N) ≃ Fin (od N))
    (query : ∀ N, Ω → Fin (F N) → ℝ) : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N ω xs o =>
  if h : o < od N then
    let t := (oix N).symm ⟨o, h⟩
    Ops.depthRead eps (fun s f => xs.getD 0 0 (six N (t.1, s, f))) (fun p f => xs.getD 1 0 (pix N (t.1, p, f)))
      (query N ω) t.2
  else 0

/-- Depth read over a stack of scale `N^0`: no pretrained part, executed as `depthReadExec` (any eps and layouts, a
    query of the node's own draws) on at most two inputs (the op's input sizes), input `a` of size
    `≤ load_a od` (each entry read once), `load ≥ 0`, constants `convexκ load`, no law fact, the rule's stack depth
    of value 0. -/
def depthReadFixed (load : ℕ → ℝ) : Precond Ω := fun A r _ S n _ ins od =>
  pretrainedShape n.op.p = false ∧ (∀ a, 0 ≤ load a) ∧ n.κ = convexκ load ∧ n.law = (fun _ => {}) ∧
    ins.dims.length = ins.vals.length ∧ n.op.op.inputSizes.length = ins.dims.length ∧ ins.dims.length ≤ 2 ∧
    (∀ N : ℝ, 1 ≤ N → ∀ a < ins.dims.length, ((ins.dims.getD a 0) N : ℝ) ≤ load a * od N) ∧
    (∃ eps L Sd P F six pix oix query, OwnMeas S n query ∧
      n.exec = depthReadExec eps L Sd P F (ins.dims.getD 0 0) (ins.dims.getD 1 0) od six pix oix query) ∧
    ∃ δ, n.op.op.stackDepth = some δ ∧ Exp.val A r δ = 0

/-- Input 0's certificate (`cs`'s head) carries rows (`Law.rows`) that attend's reads follow: at every `N ≥ 1` its
    rows hold `K N` entries and output entry `i`'s slots read one row's entries, in order. -/
def RowsTie (od K : ℝ → ℕ) (wslot : ℝ → ℕ → ℕ → ℕ) (cs : List Cert) : Prop :=
  ∃ c w, cs.head? = some c ∧ c.law.rows = some w ∧ ∀ N : ℝ, 1 ≤ N → w.K N = K N ∧
    ∀ i < od N, ∃ ρ < w.R N, ∀ k < K N, wslot N i k = w.pos N ρ k

open Classical in
/-- `attend`'s missing fact: its probabilities not certified row-stochastic in the layout its slots read. -/
noncomputable def rowsMissing (od K : ℝ → ℕ) (wslot : ℝ → ℕ → ℕ → ℕ)
    (cs : List Cert) : Option String :=
  if RowsTie od K wslot cs then none else some "attend: probabilities not certified row-stochastic as read"

/-- `attend` through layouts: output entry `oix (l, q, c)` is lane `l`'s `Ops.attendMap` (lane: a batch element and
    head) of the probabilities (input 0) at `pix (l, q, k)` and the values (input 1) at `vix (l, k, c)`. -/
noncomputable def attendExec (L Q K C dp dv od : ℝ → ℕ)
    (pix : ∀ N, Fin (L N) × Fin (Q N) × Fin (K N) ≃ Fin (dp N))
    (vix : ∀ N, Fin (L N) × Fin (K N) × Fin (C N) ≃ Fin (dv N))
    (oix : ∀ N, Fin (L N) × Fin (Q N) × Fin (C N) ≃ Fin (od N)) :
    ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N _ xs o =>
  if h : o < od N then
    let t := (oix N).symm ⟨o, h⟩
    Ops.attendMap (fun q k => xs.getD 0 0 (pix N (t.1, q, k))) (fun k c => xs.getD 1 0 (vix N (t.1, k, c))) t.2.1 t.2.2
  else 0

/-- Where `attendExec` reads output entry `o`'s probability of key `k`: `pix (l, q, k)` for `o = oix (l, q, c)`. -/
noncomputable def attendWslot (Q K : ℝ → ℕ) {L C dp od : ℝ → ℕ}
    (pix : ∀ N, Fin (L N) × Fin (Q N) × Fin (K N) ≃ Fin (dp N))
    (oix : ∀ N, Fin (L N) × Fin (Q N) × Fin (C N) ≃ Fin (od N)) : ℝ → ℕ → ℕ → ℕ := fun N o k =>
  if h : o < od N ∧ k < K N then
    let t := (oix N).symm ⟨o, h.1⟩
    pix N (t.1, t.2.1, ⟨k, h.2⟩)
  else 0

/-- Attention over `K ≤ CK` keys of scale `N^0` (the rule's keys of value 0 along the ray): no pretrained part,
    executed as `attendExec` (any layouts) on the probabilities and values, the probabilities row-stochastic by their
    certificate as read (`rowsMissing` at `attendWslot`: else UNKNOWN); constants `convexκ` of load `CK` on the
    values, no law fact; a probability law, own draws' sources measurable, the output nonempty. It discharges
    `spread attention`: the upper bound holds for any row-stochastic weights. -/
def attendFixed (CK : ℝ) : Precond Ω := fun A r _ S n μ ins od =>
  n.discharged = ["spread attention"] ∧ pretrainedShape n.op.p = false ∧
    n.κ = convexκ (fun a => if a = 1 then CK else 0) ∧ n.law = (fun _ => {}) ∧ IsProbabilityMeasure μ ∧
    (∀ l ∈ n.op.src.getD [], ∀ N, S l N ≤ ‹MeasurableSpace Ω›) ∧
    ∃ L Q K C dp dv pix vix oix, ins.dims = [dp, dv] ∧ ins.vals.length = 2 ∧
      n.exec = attendExec L Q K C dp dv od pix vix oix ∧
          n.missingFact = rowsMissing od K (attendWslot Q K pix oix) ∧
      ∃ kx, n.op.op.keys = some kx ∧ Exp.val A r kx = 0 ∧ ∀ N : ℝ, 1 ≤ N → 0 < od N ∧ (K N : ℝ) ≤ CK

end TensorEngine.AbsInt.Pre
