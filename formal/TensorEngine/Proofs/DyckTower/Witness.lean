import TensorEngine.Proofs.DyckTower.Chain
import TensorEngine.Proofs.DyckTower.Pivot

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate

variable {C : Type} {M k r : ℕ} {U : Usage C M 0}

/-- A tree, followed by a nonempty clean read path up to (and including) the tested step. -/
structure Witness (U : Usage C M 0) (k r : ℕ) where
  tree : Refocusing U k r
  first : ℕ
  rest : List ℕ
  reads : (k :: first :: rest).IsChain fun i j => i ∈ U.reads j
  simple : Once U.skeleton.mat U.skeleton.tr ((first :: rest).getLastD 0 + 1)
  fresh : ((first :: rest).map U.skeleton.mat).Nodup
  clean : ∀ i ∈ first :: rest, ∀ j ∈ tree.chain, U.skeleton.mat i ≠ U.skeleton.mat j

namespace Witness

variable (W : Witness U k r)

/-- Indicator of the window (true) or a two-sided tail (false). -/
def bit (b : Bool) (x : ℝ) : ℝ := (gate b 0 1).indicator 1 x

abbrev path := W.first :: W.rest
abbrev route := W.tree.chain ++ W.path
abbrev stop := W.path.getLastD 0 + 1

/-- Last active instruction strictly before j. -/
def prev (j : ℕ) := (W.route.filter (· < j)).getLastD 0

def input (j : ℕ) (u : Row j) : ℝ :=
  if j ∈ W.route then
    if j = r then 1
    else if j ≤ k then eg u (W.prev j)
    else bit (j == W.first) (eg u (W.prev j))
  else 0

/-- The VarDim program, including zero gates at all unused instructions. -/
def program : Program C M 0 :=
  { U.skeleton with toProgram := { U.skeleton.toProgram with
      φ := fun j x => W.input j x.1 } }

/-- Evaluation widths, not the widths of the vectors produced by the gates. -/
def widths (n : PosProfile C) :=
  (W.first :: W.rest).map fun i => n.1 (W.program.inputClass i)

lemma widths_eq (n : PosProfile C) :
    W.widths n = n.1 (U.skeleton.outputClass k) ::
      W.rest.map (fun i => n.1 (U.skeleton.inputClass i)) := by
  change n.1 (U.skeleton.inputClass W.first) :: _ = _
  rw [(U.causal _ _ W.reads.rel).2]
  rfl

def terminal (n : PosProfile C) :=
  n.1 (W.program.outputClass ((W.first :: W.rest).getLastD 0))

abbrev block := forest W.tree.derive
abbrev source (W : Witness U k r) := W.program.inputClass k

/-- The root's pivot, `power` of its derivation: an innovation variance, not an uncentred second moment. -/
def qStar (n : PosProfile C) := power n W.tree.derive

def shiftStar (n : PosProfile C) :=
  U.edgeRatio k n * W.tree.derive.weight U n

/-- The two test centres in the simple-use population recursion. -/
def targets (n : PosProfile C) :=
  (W.shiftStar n, centre (W.widths n) true (W.shiftStar n) (√(W.qStar n)))

lemma targets_eq (n : PosProfile C) : W.targets n = (W.tree.monomial U n, 1) :=
  Prod.ext ((W.tree.monomial_eq U n).symm)
    (centre_one _ _ _ (sqrt_pos.mpr (zero_lt_one.trans_le (onePower n W.tree.derive))))

/-- All independent draws in the scale-free chain execution (`run`). -/
def trial (n : PosProfile C) :=
  (W.block.draws n W.source).pair (pathDraw (W.terminal n) (W.widths n) true)

/-- Empirical linear test (the projected residual has zero mean) and nonzero test. -/
def tests (n : PosProfile C) (e : (W.trial n).Ω) : ℝ × ℝ :=
  let z := W.block.run n W.source e.1
  let m := n.1 (W.program.outputClass k)
  let d := U.edgeRatio k n * ip z.1 z.2
  let s := √(ip z.2 z.2) * √(1 - (m:ℝ)⁻¹)
  (d, readout (W.terminal n) (W.widths n) true d s e.2)

/-- A unit error of at least one of two fixed tests, relative to their moving centres. -/
def failure (n : PosProfile C) : Set (W.trial n).Ω :=
  {e | 1 ≤ |(W.tests n e).1 - (W.targets n).1| ∨ 1 ≤ |(W.tests n e).2 - (W.targets n).2|}

private lemma scale {x Q : ℝ} (h : x ≤ Q) (m : ℕ) :
    |√x * √(1 - (m:ℝ)⁻¹)| ≤ √Q := by
  rw [abs_of_nonneg (by positivity)]
  exact (mul_le_of_le_one_right (sqrt_nonneg _)
    (sqrt_le_one.mpr (sub_le_self _ (by positivity)))).trans (sqrt_le_sqrt h)

lemma conditional (n : PosProfile C) {t : ℝ} (ht : 1 < t) (hE : ∀ i ∈ W.widths n, 2 ≤ i)
    (hM : 2 < W.tree.monomial U n)
    (hr : rare (W.widths n) (exp (-(W.tree.monomial U n-2)^2 / (2*(W.qStar n*t)))))
    (e : (W.block.draws n W.source).Ω)
    (hq : let z := W.block.run n W.source e
          ip z.2 z.2 ≤ t * W.qStar n) :
    (1/2 : ℝ≥0∞)^(W.widths n).length ≤ (pathDraw (W.terminal n) (W.widths n) true).μ
      {x | (e,x) ∈ W.failure n} := by
  let z := W.block.run n W.source e
  let m := n.1 (W.program.outputClass k)
  let d := U.edgeRatio k n * ip z.1 z.2
  let s := √(ip z.2 z.2) * √(1 - (m:ℝ)⁻¹)
  by_cases hd : |d - W.tree.monomial U n| ≤ 1
  · have hpos : 0 < W.qStar n * t :=
      mul_pos (zero_lt_one.trans_le (onePower n W.tree.derive)) (by linarith)
    have hs : |s| ≤ √(W.qStar n * t) := scale (hq.trans_eq (mul_comm ..)) _
    have h := miss (W.terminal n) hE (windowBound hM hd hs hpos) (exp_pos _) hr
    refine h.trans (measure_mono fun x hx => ?_)
    apply Or.inr
    rw [targets_eq]
    change 1 ≤ |readout _ _ _ d s x - 1|
    rw [show readout _ _ _ d s x = 0 from hx]
    norm_num
  have he : {x : (pathDraw (W.terminal n) (W.widths n) true).Ω | (e,x) ∈ W.failure n} = Set.univ := by
    refine Set.eq_univ_of_forall fun x => Or.inl ?_
    rw [targets_eq]
    exact le_of_not_ge hd
  rw [he, measure_univ]
  exact pow_le_one₀ (by positivity) (by norm_num)

end Witness

end TensorEngine.BorelFeedback.VarDim.Tower
