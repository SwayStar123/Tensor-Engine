/- Preconditions of the convex reads at init (`pool`, `depth_read`, `attend` over sizes of scale N^0): each output
   entry `Ops.attend` of weights measurable in the inputs and own draws over slots that read input entries, the
   slots' load on each input bounded (`ConvexRead`); the weights sub-probability for every draw (`SubProb`: pool's and
   depth_read's own softmax is one instance), or attend's probabilities row-stochastic by their certificate
   (`RowsTie`). No Ops op for these kinds is modelled. -/
import TensorEngine.AbsInt.Node
import TensorEngine.Ops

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
    (wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ) : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N ω xs i =>
  if i < od N then Ops.attend (T := K N) (fun k => wt N ω xs i k) (fun k => slotVal xs (slot N i k)) else 0

/-- A convex read's constants: upper only, `Σ_a load_a hi_a` over its inputs, beyond their thresholds. -/
def convexκ (load : ℕ → ℝ) (cs : List Cert) : ℝ × Option ℝ × ℝ :=
  (∑ a ∈ Finset.range cs.length, load a * ((cs[a]?).map (·.hi)).getD 0, none, cs.foldr (fun c t => max c.N0 t) 0)

/-- The weights of a convex read at the node's inputs at `N`: nonnegative, summing to at most 1 over each output
    entry's slots, for every draw. -/
def SubProbAt (od K : ℝ → ℕ) (wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ) (ins : Inputs Ω) (N : ℝ) : Prop :=
  ∀ ω, ∀ i < od N, (∀ k < K N, 0 ≤ wt N ω (ins.vals.map (· N ω)) i k) ∧
    ∑ k : Fin (K N), wt N ω (ins.vals.map (· N ω)) i k ≤ 1

/-- Sub-probability weights at every `N ≥ 1`. -/
def SubProb (od K : ℝ → ℕ) (wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ) (ins : Inputs Ω) : Prop :=
  ∀ N : ℝ, 1 ≤ N → SubProbAt od K wt ins N

/-- The slots' load: every slot reads an entry of an input (or nothing), and for every inputs `xs` the squares the
    slots read average to at most `Σ_a load_a ms(xs_a)` over the output (input `a`'s entries each read by at most
    `load_a od / d_a` slots). -/
def SlotLoad (od K : ℝ → ℕ) (slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ)) (load : ℕ → ℝ) (ins : Inputs Ω) : Prop :=
  ∀ N : ℝ, 1 ≤ N → (∀ i < od N, ∀ k < K N, ∀ a j, slot N i k = some (a, j) →
      a < ins.dims.length ∧ j < (ins.dims.getD a 0) N) ∧
    ∀ xs : List (ℕ → ℝ), (∑ i : Fin (od N), ∑ k : Fin (K N), slotVal xs (slot N i k) ^ 2) / od N ≤
      ∑ a ∈ Finset.range ins.dims.length, load a * ms ((ins.dims.getD a 0) N) (xs.getD a 0)

/-- The weights are a measurable function of the inputs and the node's own draws: measurable for every σ-algebra
    the inputs' entries and the own draws' sources are measurable for (the sources sub-σ-algebras). -/
def WeightsMeas (S : String → ℝ → MeasurableSpace Ω) (n : Node Ω) (wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ)
    (ins : Inputs Ω) : Prop :=
  (∀ l ∈ n.op.src.getD [], ∀ N, S l N ≤ ‹MeasurableSpace Ω›) ∧
  ∀ (N : ℝ) (m : MeasurableSpace Ω), 1 ≤ N →
    (∀ a < ins.dims.length, Measurable[m] fun ω (j : Fin ((ins.dims.getD a 0) N)) => (ins.vals.getD a 0) N ω j) →
    (∀ l ∈ n.op.src.getD [], S l N ≤ m) → ∀ i k, Measurable[m] fun ω => wt N ω (ins.vals.map (· N ω)) i k

/-- A convex read with loads `load ≥ 0`, `K` slots per output entry read at `slot` with weights `wt`: no pretrained
    part, executed as `convexExec` with weights measurable in the inputs and own draws (`WeightsMeas`), the slots'
    load (`SlotLoad`), constants `convexκ load`, no law fact. -/
def ConvexRead (load : ℕ → ℝ) (K : ℝ → ℕ) (slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ))
    (wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ) (S : String → ℝ → MeasurableSpace Ω) (n : Node Ω) (ins : Inputs Ω)
    (od : ℝ → ℕ) : Prop :=
  pretrainedShape n.op.p = false ∧ ins.dims.length = ins.vals.length ∧ (∀ a, 0 ≤ load a) ∧
    n.exec = convexExec od K slot wt ∧ n.κ = convexκ load ∧ n.law = (fun _ => {}) ∧
    SlotLoad od K slot load ins ∧ WeightsMeas S n wt ins

/-- Some convex read with loads `load` by sub-probability weights. -/
def convexRead (load : ℕ → ℝ) : Precond Ω := fun _ _ _ S n _ ins od =>
  ∃ K slot wt, ConvexRead load K slot wt S n ins od ∧ SubProb od K wt ins

/-- Pool over blocks of scale `N^0`: a convex read of its values (input 0) only, by any sub-probability weights
    measurable in the inputs and own draws, two inputs, the rule's block size of value 0 along the ray. -/
def poolFixed (load : ℕ → ℝ) : Precond Ω := fun A r asm S n μ ins od =>
  convexRead load A r asm S n μ ins od ∧ (∀ a, a ≠ 0 → load a = 0) ∧ ins.dims.length = 2 ∧
    ∃ b, n.op.op.block = some b ∧ Exp.val A r b = 0

/-- Depth read over a stack of scale `N^0`: a convex read of its inputs (at most two, the op's input sizes) by any
    sub-probability weights measurable in the inputs and own draws, the rule's stack depth of value 0 along the
    ray. -/
def depthReadFixed (load : ℕ → ℝ) : Precond Ω := fun A r asm S n μ ins od =>
  convexRead load A r asm S n μ ins od ∧ n.op.op.inputSizes.length = ins.dims.length ∧ ins.dims.length ≤ 2 ∧
    ∃ δ, n.op.op.stackDepth = some δ ∧ Exp.val A r δ = 0

/-- Input 0's certificate (`cs`'s head) carries rows (`Law.rows`) that attend's reads follow: at every `N ≥ 1` its
    rows hold `K N` entries and output entry `i`'s slots read one row's entries, in order. -/
def RowsTie (od K : ℝ → ℕ) (wslot : ℝ → ℕ → ℕ → ℕ) (cs : List Cert) : Prop :=
  ∃ c w, cs.head? = some c ∧ c.law.rows = some w ∧ ∀ N : ℝ, 1 ≤ N → w.K N = K N ∧
    ∀ i < od N, ∃ ρ < w.R N, ∀ k < K N, wslot N i k = w.pos N ρ k

open Classical in
/-- `attend`'s missing fact: its probabilities not certified row-stochastic in the layout its slots read. -/
noncomputable def rowsMissing (od K : ℝ → ℕ) (wslot : ℝ → ℕ → ℕ → ℕ) (cs : List Cert) : Option String :=
  if RowsTie od K wslot cs then none else some "attend: probabilities not certified row-stochastic as read"

/-- Attention over `K ≤ CK` keys of scale `N^0` (the rule's keys of value 0 along the ray): a convex read of the
    values (input 1) with load `CK` whose weights are the probabilities (input 0) at `wslot`, row-stochastic by their
    certificate as read (`rowsMissing`: else UNKNOWN), each probability read by at most `Cw od / d_w` slots; a
    probability law, the output nonempty. -/
def attendFixed (CK Cw : ℝ) : Precond Ω := fun A r _ S n μ ins od =>
  ∃ K slot, ∃ wslot : ℝ → ℕ → ℕ → ℕ,
    ConvexRead (fun a => if a = 1 then CK else 0) K slot (fun N _ xs i k => xs.getD 0 0 (wslot N i k)) S n ins od ∧
    ins.dims.length = 2 ∧ IsProbabilityMeasure μ ∧ n.missingFact = rowsMissing od K wslot ∧
    ∃ kx, n.op.op.keys = some kx ∧ Exp.val A r kx = 0 ∧ ∀ N : ℝ, 1 ≤ N → 0 < od N ∧ (K N : ℝ) ≤ CK ∧
      ∀ x : ℕ → ℝ, (∑ i : Fin (od N), ∑ k : Fin (K N), x (wslot N i k) ^ 2) / od N ≤ Cw * ms ((ins.dims.getD 0 0) N) x

end TensorEngine.AbsInt.Pre
