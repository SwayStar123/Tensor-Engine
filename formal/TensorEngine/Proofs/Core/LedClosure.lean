/- The shared lead gate covers every index of the actual decision, without assuming
   topological order, reachability, or that a rule mentions only its named inputs. -/
import TensorEngine.Core.Chain
import TensorEngine.Proofs.Core.Cert
import TensorEngine.Proofs.Core.Overlap

namespace TensorEngine.Core.Cert

/-- The two tables come from the same structural decision, before or after clearing minima. -/
def LeadTables (c : Cert) : Prop :=
  let ops := c.ops.map (·.overlapOp c)
  c.averages = Overlap.averages ops c.streams ∧ c.leads = Overlap.leads ops c.streams

theorem parse_leadTables {text : String} {c : Cert} (h : parse text = .ok c) :
    LeadTables (ready c) ∧ LeadTables (ready c).offMinima := by
  simp only [parse, bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
  repeat' split at h
  all_goals cases h
  exact ⟨⟨rfl, rfl⟩, ⟨rfl, rfl⟩⟩

open Overlap

/-- A two-sided decision anywhere in a gated replay (step or exponent) is lookup-built,
    or lookup-led with a table reaching the replayed scale of the very sum under that norm. -/
theorem coreAverage_closed {c : Cert} {j : Nat} (hc : LeadTables c)
    (gate : ledFault c (scales c (replays c) (exacts c)) = none) (ha : c.coreAverage j = some true) :
    let ops := c.ops.map (·.overlapOp c)
    let a := Dependence.analyse (ops.map (·.node)) c.streams
    ∃ o v m h, ops[j]? = some o ∧ o.node.ins[1]? = some v ∧ mapBehind ops c.streams v = some m ∧
      m.op.node.ins[0]? = some h ∧ (lookupBuilt a ops c.streams m h = true ∨
      ∃ x los, ledBy a ops c.streams m h = some (x, los) ∧ c.leads.getD j none = some (x, los) ∧
        x ∈ ledSums c.leadTable ∧ ∃ q, (scales c (replays c) (exacts c)).lookup x = some (.ok q) ∧
          ∃ k ∈ los, ∃ s, (c.ops.find? (·.out == k)).bind c.lookupScale = some s ∧ q ≤ s) := by
  intro ops a
  have hav := (coreAverage_true ha).1
  rw [hc.1, List.getD_eq_getElem?_getD] at hav
  have hv : (averages ops c.streams)[j]? = some (some true) := by
    change (averages ops c.streams)[j]?.getD none = some true at hav
    cases he : (averages ops c.streams)[j]? <;> simp [he] at hav
    exact congrArg some hav
  obtain ⟨o, ho, he⟩ := averages_sound hv
  obtain ⟨_, _, _, w, _, _, _, _, hs⟩ := averageAt_sound.{0,0} rfl he
  obtain ⟨v, m, _, h, h1, h2, _, h4, _, _, hd⟩ := hs rfl
  refine ⟨o, v, m, h, ho, h1, h2, h4, ?_⟩
  cases hb : lookupBuilt a ops c.streams m h with
  | true => exact .inl rfl
  | false =>
    change (lookupBuilt a ops c.streams m h || (ledBy a ops c.streams m h).isSome) = true at hd
    simp only [hb, Bool.false_or, Option.isSome_iff_exists] at hd
    obtain ⟨⟨x, los⟩, hl⟩ := hd
    suffices h : c.leads.getD j none = some (x, los) from .inr ⟨x, los, hl, h, ledFault_sound gate h ha⟩
    rw [hc.2]
    change (leads ops c.streams).getD j none = some (x, los)
    simp only [leads, List.getD_eq_getElem?_getD, List.getElem?_map, ho, Option.map_some,
      Option.getD_some, he, beq_self_eq_true, guard, ite_true, bind, Option.bind_some, h1, h2, h4]
    simp [a] at hb hl
    simp [hb, hl]

end TensorEngine.Core.Cert
