/- The shared lead gate covers every index of the actual decision, without assuming
   topological order, reachability, or that a rule mentions only its named inputs. -/
import TensorEngine.Core.Chain
import TensorEngine.Proofs.Core.Cert
import TensorEngine.Proofs.Core.Overlap
import TensorEngine.Proofs.Core.ValueRows

namespace TensorEngine.Core.Cert

/-- The two tables come from the same structural decision, before or after clearing minima. -/
def LeadTables (c : Cert) : Prop :=
  let ops := c.ops.map (·.overlapOp c (Overlap.members (c.ops.map (·.out))))
  let (cache, av, leads) := Overlap.assessed ops c.streams
  c.averages = av.toArray ∧ c.leads = (ValueRows.supplement ops cache av leads).toArray

/-- The overlap ops read a certificate only through its ops and variables. -/
theorem overlapOps_congr {c d : Cert} (ho : c.ops = d.ops) (hv : c.vars = d.vars) :
    d.ops.map (·.overlapOp d (Overlap.members (d.ops.map (·.out)))) =
      c.ops.map (·.overlapOp c (Overlap.members (c.ops.map (·.out)))) := by
  rw [← ho]
  exact List.map_congr_left fun g _ => by simp [GOp.overlapOp, GOp.node, hv]

/-- The tables read a certificate only through its ops, variables and streams. -/
theorem LeadTables.of_congr {c d : Cert} (ho : c.ops = d.ops) (hv : c.vars = d.vars) (hs : c.streams = d.streams)
    (ha : d.averages = c.averages) (hl : d.leads = c.leads) (h : LeadTables c) : LeadTables d := by
  unfold LeadTables at h ⊢
  rw [overlapOps_congr ho hv, ← hs, ha, hl]
  exact h

/-- `parse` ends in `analysed`, so the tables are its own whatever the lines read; no unfolding of the lines. -/
theorem analysed_leadTables (c : Cert) : LeadTables (ready c.analysed) ∧ LeadTables (ready c.analysed).offMinima := by
  have h : LeadTables c.analysed := by
    unfold LeadTables
    rw [overlapOps_congr (c := c) (d := c.analysed) rfl rfl]
    exact ⟨rfl, rfl⟩
  have hr : LeadTables (ready c.analysed) := .of_congr rfl rfl rfl rfl rfl h
  exact ⟨hr, .of_congr rfl rfl rfl rfl rfl hr⟩

theorem parse_leadTables {text : String} {c : Cert} (h : parse text = .ok c) :
    LeadTables (ready c) ∧ LeadTables (ready c).offMinima := by
  simp only [parse, bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
  repeat' split at h
  all_goals cases h
  all_goals exact analysed_leadTables _

open Overlap

/-- An ordinary two-sided decision in a gated replay has fixed support, is lookup-built,
    or has a lookup reaching the replayed scale of its sum or terminal carry. -/
theorem coreAverage_closed {c : Cert} {j : Nat} (hc : LeadTables c)
    (gate : ledFault c (replays c) (scales c (replays c) (exacts c)) = none) (ha : c.coreAverage j = some true) :
    let ops := c.ops.map (·.overlapOp c (members (c.ops.map (·.out))))
    let a := Dependence.analyse (ops.map (·.node)) c.streams
    let cache := carried a ops c.streams
    ∃ o v m h, ops[j]? = some o ∧ o.data.valueInput o.node.ins = some v ∧ valueMap ops c.streams cache o v = some m ∧
      m.op.node.ins[0]? = some h ∧ (fixedSupport cache o m h = true ∨ lookupBuilt a ops c.streams m h = true ∨
      ∃ x los, (ledBy a ops c.streams m h = some (x, los) ∨ streamLead cache m h = some (x, los)) ∧
        c.leads.getD j none = some (x, los) ∧ x ∈ ledSums c.leadTable ∧
        ∃ q, (scales c (replays c) (exacts c)).lookup x = some (.ok q) ∧
          ∃ k ∈ los, ∃ s, (c.ops.find? (·.out == k)).bind c.lookupScale = some s ∧ q ≤ s) := by
  intro ops a cache
  have hav := (coreAverage_true ha).1
  have hv : (averages ops c.streams).1[j]? = some (some true) := by
    rw [hc.1, Array.getD_eq_getD_getElem?, List.getElem?_toArray] at hav
    change (averages ops c.streams).1[j]?.getD none = some true at hav
    cases he : (averages ops c.streams).1[j]? <;> simp [he] at hav
    exact congrArg some hav
  obtain ⟨o, l, ho, he⟩ := averages_sound hv
  obtain ⟨_, _, w, _, _, _, _, hs⟩ := averageAt_sound he
  rcases hs with ⟨_, hs⟩ | ⟨hfalse, _⟩
  · obtain ⟨v, m, _, h, h1, h2, _, h4, _, _, hd⟩ := bothSides_sound.{0,0} rfl hs
    refine ⟨o, v, m, h, ho, h1, h2, h4, ?_⟩
    split at hd
    · exact .inl hd.2
    right
    cases l with
    | none => exact .inl hd
    | some l =>
      obtain ⟨x, los⟩ := l
      have hl : c.leads.getD j none = some (x, los) := by
        rw [hc.2, Array.getD_eq_getD_getElem?, List.getElem?_toArray]
        have hl := (leads_sound rfl ho he).2
        have hx := ValueRows.supplement_at (cs := c.streams) ho hv hl
        exact congrArg (·.getD none) hx
      have hdiv : c.divisorAverage j = some true := by simp [Cert.divisorAverage, hav, ha]
      obtain ⟨hm, q, hq, _, reach⟩ := ledFault_sound gate hl hdiv
      exact .inr ⟨x, los, hd, hl, hm, q, hq, reach⟩
  · contradiction

end TensorEngine.Core.Cert
