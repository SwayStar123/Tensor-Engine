/- `Core/Split.lean`'s decision. An op it reads unsplit (`decide_false`): as a parameter use, its inputs are invariant to
   the parameter's value over every execution of the bound graph with the fresh maps of other parameters reading no
   input (`Dependence.Independent` on `cut`; each such map is a single fresh draw invariant to its own inputs,
   `freshMaps_spec`; that past it they carry none of the parameter's rows is the trusted fresh-matrix law) and its sum
   is not read coherent at init; as a stream update, its writes flip together under the block's own
   draws (`decide_false_flips`: mean zero and orthogonal to every earlier layer, so no part of them is identical in
   every block). Either way its forward is one reading of its inputs. -/
import TensorEngine.Core.Split
import TensorEngine.Proofs.Core.Dependence
import TensorEngine.Proofs.Core.DepthFlips

noncomputable section

namespace TensorEngine.Core.Split

open Dependence MeasureTheory

variable {ns : List Node} {cs : List Carry} {mean maps : List Bool} {coherent : String → Bool} {j : Nat} {n : Node}

private theorem readsOwn_false {deps : Option (List String)} (h : readsOwn deps n = false) :
    ∃ ts, deps = some ts ∧ ∀ t ∈ n.ins, t ∉ ts := by
  cases deps with
  | none => simp [readsOwn] at h
  | some ts => exact ⟨ts, rfl, by simpa [readsOwn] using h⟩

/-- Unsplit: a use's inputs are invariant to its parameter past fresh maps and its sum read CLT; an update's writes shown
    mean zero. -/
theorem decide_false (h : (decide ns cs mean maps coherent)[j]? = some false) (hn : ns[j]? = some n) :
    (∀ p, n.param = some p → Independent (cut ns maps p) cs n p ∧ coherent n.out = false) ∧
      (∀ c, DepthTie.carryOf cs n = some c → mean[j]? = some true) := by
  simp only [decide, List.getElem?_map, List.getElem?_zipIdx, hn, Option.map_some, Option.some.injEq,
    Bool.or_eq_false_iff, zero_add] at h
  obtain ⟨hp, hm⟩ := h
  refine ⟨fun p hpar => ?_, fun c hc => ?_⟩
  · simp only [hpar, Option.any_some, Bool.or_eq_false_iff] at hp
    obtain ⟨ts, hd, hi⟩ := readsOwn_false hp.1
    exact ⟨dependents_independent hd hi, hp.2⟩
  · have hs : n.stream.any (· != n.out) = true := by
      unfold DepthTie.carryOf at hc
      cases hst : n.stream with
      | none => simp [hst] at hc
      | some s =>
        simp only [hst, Option.bind_some] at hc
        split at hc
        · cases hc
        · rename_i hne
          simp only [Option.any_some, bne_iff_ne, ne_eq]
          intro h
          exact hne (by simp [h])
    simp only [hs, Bool.true_and, Bool.not_eq_false', List.getD_eq_getElem?_getD] at hm
    cases hj : mean[j]? with
    | none => simp [hj] at hm
    | some b => simp_all

/-- A fresh map is its op's own parameter's single use, drawn fresh: its inputs are invariant to that draw. -/
theorem freshMaps_spec {shape : List Bool} (h : (freshMaps ns cs shape)[j]? = some true) (hn : ns[j]? = some n) :
    shape[j]? = some true ∧ ∃ q, n.param = some q ∧ (analyse ns cs).fresh n q = true ∧
      (ns.filter (·.param == some q)).length = 1 ∧ Independent ns cs n q := by
  simp only [freshMaps, List.getElem?_map, List.getElem?_zipIdx, hn, Option.map_some, Option.some.injEq,
    Bool.and_eq_true, zero_add] at h
  obtain ⟨hs, hq⟩ := h
  refine ⟨?_, ?_⟩
  · rw [List.getD_eq_getElem?_getD] at hs
    cases hj : shape[j]? with
    | none => simp [hj] at hs
    | some b => simp_all
  · cases hp : n.param with
    | none => simp [hp] at hq
    | some q =>
      simp only [hp, Option.any_some, Bool.and_eq_true, beq_iff_eq] at hq
      exact ⟨q, rfl, hq.1, hq.2, fresh_independent hq.1⟩

variable {c : Carry} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {X : Ω → DepthTie.Sample} {L : Nat}

/-- An unsplit stream update's writes flip together at every layer of the unrolled block: the hypothesis of the
    residual claims (`DepthTie.decide_flips`). -/
theorem decide_false_flips (h : (decide ns cs (DepthTie.decide ns cs) maps coherent)[j]? = some false)
    (B : DepthTie.Block ns cs j n c) (bound : ∀ ω, DepthTie.Bound ns (X ω).f) (fresh : DepthTie.Fresh ns c μ X L)
    (a : List Nat) (l : Fin L) : DepthTie.Flips μ (fun m ω => DepthTie.branch B a (X ω) m) l :=
  -- `Independent`'s universes are free in `decide_false`; this half reads none
  DepthTie.decide_flips B ((decide_false.{0, 0} h B.node).2 c B.stream) bound fresh a l

end TensorEngine.Core.Split
