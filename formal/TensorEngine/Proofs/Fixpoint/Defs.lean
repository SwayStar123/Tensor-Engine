import Mathlib.Basic.Real.Basic
import Mathlib.Data.List.MinMax
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Union

namespace TensorEngine.Fixpoint

/-- One variable's equation at a fixed ray: groups of pieces (a, c); the map is
    v ↦ max(0, max over groups of min over its pieces of c + a v) (`fixpoint._least`, `fixpoint._by_cells`). -/
abbrev Groups := List (List (ℝ × ℝ))

/-- Minimum of a group's piece values. The default is only used for empty groups. -/
noncomputable def groupMin (f : (ℝ × ℝ) → ℝ) (g : List (ℝ × ℝ)) : ℝ :=
  ((g.argmin f).map f).getD 0

/-- The outer maximum folds group minima with an initial floor of zero. -/
noncomputable def maxGroupMin (f : (ℝ × ℝ) → ℝ) (gs : Groups) : ℝ :=
  gs.foldr (fun g r => max (groupMin f g) r) 0

/-- One evaluation of the floored max-min-affine map on nonempty groups. -/
noncomputable def step (gs : Groups) (v : ℝ) : ℝ :=
  maxGroupMin (fun p => p.2 + p.1 * v) gs

/-- The fast-path lower bound in `fixpoint._least` from the groups with slopes below one. -/
noncomputable def decidedLower (decided : Groups) : ℝ :=
  maxGroupMin (fun p => p.2 / (1 - p.1)) decided

/-- The three slope cases in `fixpoint._holds`, evaluated at a fixed ray. -/
def holdsPiece (p : ℝ × ℝ) (k : ℝ) : Prop :=
  0 ≤ k ∧ (p.1 < 1 → p.2 / (1 - p.1) ≤ k) ∧ (p.1 = 1 → p.2 ≤ 0) ∧
    (1 < p.1 → k ≤ p.2 / (1 - p.1))

/-- `v` is a pre-fixed point in the range `v ≥ 0`: every group has a piece at most `v` (`fixpoint._holds`). -/
def Pre (gs : Groups) (v : ℝ) : Prop := 0 ≤ v ∧ ∀ g ∈ gs, ∃ p ∈ g, p.2 + p.1 * v ≤ v

/-- `v` is post-fixed: `v ≤ 0`, or some group's every piece is at least `v`. -/
def Post (gs : Groups) (v : ℝ) : Prop := v ≤ 0 ∨ ∃ g ∈ gs, ∀ p ∈ g, v ≤ p.2 + p.1 * v

/-- The candidates {0} ∪ {c / (1 - a) : a < 1} (`fixpoint._by_cells`). -/
noncomputable def candidates (gs : Groups) : List ℝ :=
  0 :: (gs.flatten.filter (fun p => decide (p.1 < 1))).map (fun p => p.2 / (1 - p.1))

/-- `solve.least_swept`'s sweep phase: from `count` sweeps without a new leaf, `seen` leaves reached so far and the state
    `s`, `some (state, settled)`: `true` if `sweep s = s`, `false` if `K` counted sweeps passed (the exact solve then
    decides); a sweep reaching a leaf no earlier state had resets the count (is not counted). `none`: out of
    ``fuel``, one per loop iteration. The loop's exit on a sweep past the scale cap only leaves sooner and is not modelled. -/
def sweepPhase {σ ι : Type} [DecidableEq σ] [DecidableEq ι] (sweep : σ → σ) (support : σ → Finset ι) (K : ℕ) :
    ℕ → ℕ → Finset ι → σ → Option (σ × Bool)
  | 0, _, _, _ => none
  | fuel + 1, count, seen, s =>
    if K ≤ count then some (s, false)
    else if sweep s = s then some (s, true)
    else
      let new := support (sweep s) \ seen
      sweepPhase sweep support K fuel (if new.Nonempty then 0 else count + 1) (seen ∪ new) (sweep s)

/-- The leaves reached by the first `m + 1` states `s, sweep s, ...`. -/
def reached {σ ι : Type} [DecidableEq ι] (sweep : σ → σ) (support : σ → Finset ι) (s : σ) (m : ℕ) : Finset ι :=
  (Finset.range (m + 1)).biUnion fun i => support (sweep^[i] s)

/-- What a result of `sweepPhase` from `s` means: `true`, `s` is a fixed point of `sweep`; `false`, the state is an
    iterate `j` of `s` whose last `K` sweeps (all after the `m`-th state) reached no leaf the first `m + 1` states
    did not. -/
def PhaseResult {σ ι : Type} [DecidableEq ι] (sweep : σ → σ) (support : σ → Finset ι) (K : ℕ) (s : σ)
    (r : σ × Bool) : Prop :=
  (r.2 = true → sweep r.1 = r.1) ∧
  (r.2 = false → ∃ j m, m + K ≤ j ∧ r.1 = sweep^[j] s ∧
    ∀ i, m < i → i ≤ j → support (sweep^[i] s) ⊆ reached sweep support s m)

end TensorEngine.Fixpoint
