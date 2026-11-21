/- Preconditions at init of the concatenations: `concat` of parts within declared size bounds (CONCAT_FORWARD's
   terms, `termsκ`) and `depth_push` of an entry onto a stack at least `L` times its size, both executed as nested
   `Ops.concat2` (torch.cat) through a bijection of the entries. -/
import TensorEngine.AbsInt.Node
import TensorEngine.AbsInt.Terms
import TensorEngine.Ops.Elementwise
import TensorEngine.Proofs.RuleCheck.ConcatBasic

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- `Ops.concat2` nested over parts of sizes `ds` with entries `xs`: `cat(x_0, cat(x_1, …))` (torch.cat). -/
def catN : (ds : List ℕ) → List (ℕ → ℝ) → Fin ds.sum → ℝ
  | [], _ => fun t => (Nat.not_lt_zero _ t.2).elim
  | d :: ds, xs => Ops.concat2 (fun t : Fin d => (xs.headD fun _ => 0) t) (catN ds xs.tail)

/-- The executed concatenation of inputs of sizes `ds`: `catN` laid out by `σ N` (torch.cat along an axis, then the
    output's flattening; a bijection when no entry is dropped or repeated). -/
def catExec (ds : List (ℝ → ℕ)) (od : ℝ → ℕ) (σ : ∀ N, Fin (od N) → Fin (ds.map (· N)).sum) :
    ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N _ xs i =>
  if h : i < od N then catN (ds.map (· N)) xs (σ N ⟨i, h⟩) else 0

/-- A concatenated part: its size `d`, within `[c, C] N^s` beyond the threshold. -/
structure CatPart where
  d : ℝ → ℕ
  s : Exp
  c : ℝ
  C : ℝ

/-- `concat`'s terms (CONCAT_FORWARD): part `i`'s `a_i + s_i/2 − tot/2` with constants `C_i hi_i / ct` and
    `c_i lo_i / Ct` (its share `d_i E ms(a_i) / d` of the output's mean square). -/
noncomputable def concatTerms (ps : List CatPart) (tot : Exp) (ct Ct : ℝ) (cs : List Cert) : List Term :=
  (ps.zip cs).map fun pc => (concatTerm pc.2.exp pc.1.s tot, pc.1.C * pc.2.hi / ct, pc.2.lo.map (pc.1.c / Ct * ·))

/-- `concat`'s constants: `termsκ` of `concatTerms`, beyond the inputs' thresholds and `N0`. -/
noncomputable def concatκ (ps : List CatPart) (tot : Exp) (ct Ct N0 : ℝ)
    (cs : List Cert) : ℝ × Option ℝ × ℝ :=
  termsκ (concatTerms ps tot ct Ct cs) (cs.foldr (fun c m => max c.N0 m) N0)

/-- `concat`'s law on the ray, when every part has the fact: entry fourth moment `Σ_i C_i M_i / ct` (`M_i` part `i`'s
    effective one, `Cert.m4e`) where each part's `4 ξ_i + s_i − tot` (its share's scale of its fourth moment) is at
    most four times some part's term; Gaussian-mixture ratio `max_i T_i⁺` where each `ξ_i` is at most some part's
    term (each entry is some part's entry). -/
noncomputable def concatLaw (ps : List CatPart) (tot : Exp) (ct : ℝ) (A : Finset String) (r : String → ℝ)
    (cs : List Cert) : Law :=
  let term := fun q : CatPart × Cert => val A r (concatTerm q.2.exp q.1.s tot)
  { m4 := if ∀ q ∈ ps.zip cs, q.2.m4e.isSome ∧ ∃ q' ∈ ps.zip cs,
        4 * val A r q.2.exp + val A r q.1.s - val A r tot ≤ 4 * term q'
      then some ((ps.zip cs).map fun q => q.1.C / ct * q.2.m4e.getD 0).sum else none
    gmix := if ∀ q ∈ ps.zip cs, q.2.law.gmix.isSome ∧ ∃ q' ∈ ps.zip cs, val A r q.2.exp ≤ term q'
      then some ((ps.zip cs).foldr (fun q T => max (q.2.law.gmix.getD 0) T) 0) else none }

/-- `concat` of the parts `ps` (the engine's input sizes their `s`, the dominant one `tot`) executed by `catExec`
    through a bijection, beyond `N0` each part's size within `[c, C] N^s` (`0 < c`) and the output's within
    `[ct, Ct] N^tot` (`0 < ct`), nonempty; any law, the law map `concatLaw`. -/
def Pre.concatParts (ps : List CatPart) (tot : Exp) (ct Ct N0 : ℝ) : Precond Ω := fun A r _ _ n _ ins od =>
  ∃ σ : ∀ N, Fin (od N) → Fin ((ps.map (·.d)).map (· N)).sum, ins.dims = ps.map (·.d) ∧
    ins.vals.length = ps.length ∧ n.op.op.inputSizes = ps.map (·.s) ∧ dominantInputSize n.op.op = pure tot ∧
    (∀ N, Function.Bijective (σ N)) ∧ n.exec = catExec (ps.map (·.d)) od σ ∧
        n.κ = concatκ ps tot ct Ct N0 ∧
    n.law = concatLaw ps tot ct A r ∧ pretrainedShape n.op.p = false ∧ 0 < ct ∧ (∀ q ∈ ps, 0 < q.c) ∧
    ∀ N : ℝ, 1 ≤ N → N0 ≤ N → 0 < od N ∧ ct * N ^ val A r tot ≤ od N ∧
        (od N : ℝ) ≤ Ct * N ^ val A r tot ∧
      ∀ q ∈ ps, q.c * N ^ val A r q.s ≤ q.d N ∧ (q.d N : ℝ) ≤ q.C * N ^ val A r q.s

/-- `depth_push`'s constants with the stack at least `L` times the pushed entry's size: hi = max(hi_stack, hi_entry),
    lo = L/(L+1) lo_stack, beyond the inputs' thresholds and `N0`. -/
noncomputable def pushκ (L N0 : ℝ) : List Cert → ℝ × Option ℝ × ℝ
  | [cs, ce] => (max cs.hi ce.hi, cs.lo.map (L / (L + 1) * ·), max (max cs.N0 ce.N0) N0)
  | _ => (0, none, 0)

/-- `depth_push`: the stack (input 0, size `ds`) and the pushed entry (input 1, size `de`) concatenated (`catExec`)
    through a bijection, beyond `N0` the stack at least `L > 0` times the entry's size and the output nonempty, the
    op's depth of value `≥ 0`; any law, none claimed. -/
def Pre.depthPushAppend (L N0 : ℝ) : Precond Ω := fun A r _ _ n _ ins od =>
  ∃ ds de vs ve, ∃ σ : ∀ N, Fin (od N) → Fin ([ds, de].map (· N)).sum, ins.dims = [ds, de] ∧
      ins.vals = [vs, ve] ∧
    (∀ N, Function.Bijective (σ N)) ∧ n.exec = catExec [ds, de] od σ ∧ n.κ = pushκ L N0 ∧
        n.law = (fun _ => {}) ∧
    pretrainedShape n.op.p = false ∧ 0 < L ∧
    (∀ N : ℝ, 1 ≤ N → N0 ≤ N → 0 < od N ∧ L * de N ≤ ds N) ∧
    ∃ δ, n.op.op.depth = some δ ∧ 0 ≤ Exp.val A r δ

end TensorEngine.AbsInt
