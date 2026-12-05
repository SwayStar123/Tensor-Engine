/- The number of stream sweeps is not bounded by the graph structure alone (computed by the kernel):
   `SlowStream.ops start` (`Rules/ExamplesMore.lean`: one residual block that narrows the stream, normalises and widens
   back; a hand-written parameterization, every rule check satisfied) is computed to need 40 sweeps for its stream to
   converge from an embedding step width^-5 and 80 from width^-10, the same graph structure in both. Each sweep raises
   the stream's change by width^1/8 (W_a's gain on a change, width^3/4, exceeds its gain on the stream, width^1/2)
   until the norm caps it; the fixed point of the stream's change through the init maps, depth^-1/2 width^-1/8, is
   an O(1) change in width (through the grown maps the change stays the embedding step's). With the model's default
   fuel `MAX_STREAM_ITERATIONS` = 20 the loop stops unconverged (`slowStream_unconverged_20`) although the iterates
   converge (`slowStream_converges_40`). solve does not count to it: it solves this fixed point exactly
   (`tests/test_stream_sweeps.py`); the differential test compares its plain sweeps with the model's at its own count. -/
import TensorEngine.Proofs.RuleCheck.Sweep
import TensorEngine.Rules.ExamplesMore

set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

instance decEqOptExpSC : DecidableEq (Option Exp) := inferInstance
instance decEqStreamsSC : DecidableEq Streams :=
  @instDecidableEqList _ (@instDecidableEqProd _ _ inferInstance (@instDecidableEqProd _ _ decEqOptExpSC decEqOptExpSC))
instance decEqLoopSC : DecidableEq (Option (Streams × Bool × Nat)) :=
  @Option.instDecidableEq _ (@instDecidableEqProd _ _ decEqStreamsSC inferInstance)

set_option maxRecDepth 100000 in
/-- With 20 sweeps from an embedding step width^-5 the loop stops unconverged, the stream's change through the init
    maps at depth^-1/2 width^-5/2, through the grown maps width^-5. -/
theorem slowStream_unconverged_20 :
    (evaluateStreams true (SlowStream.ops (-5)) (inputVals 1) MAX_STREAM_ITERATIONS [] 0).map (·.2)
      = some ([("stream", (some [("depth", -1/2), ("width", -5/2)], some (Ex.width (-5))))], false, 20) := by
  decide +kernel

set_option maxRecDepth 100000 in
/-- With enough sweeps the same loop converges, after 40 sweeps, at a stream change through the init maps
    depth^-1/2 width^-1/8; every rule check holds (the strict run). -/
theorem slowStream_converges_40 :
    (evaluateStreams true (SlowStream.ops (-5)) (inputVals 1) 60 [] 0).map (·.2)
      = some ([("stream", (some [("depth", -1/2), ("width", -1/8)], some (Ex.width (-5))))], true, 40) := by
  decide +kernel

set_option maxRecDepth 100000 in
/-- From an embedding step width^-10 the same ops need 80 sweeps. -/
theorem slowStream_converges_80 :
    (evaluateStreams true (SlowStream.ops (-10)) (inputVals 1) 100 [] 0).map (·.2)
      = some ([("stream", (some [("depth", -1/2), ("width", -1/8)], some (Ex.width (-10))))], true, 80) := by
  decide +kernel

/-- **Two instances of the same graph structure needing 40 and 80 sweeps**: the same ops (`SlowStream.ops`, only the
    embedding's step exponent differs) reach a fixed point of the sweep after 40 and after 80 sweeps, and the first is
    reported unconverged by `evaluate`'s 20-sweep loop. So no bound on the number of sweeps in terms of the graph
    structure alone can be below 80 for these ops; the computation suggests 8 (-start) for every start, which is not
    proved here. -/
theorem slowStream_sweeps_40_80 :
    (∃ vals S, evaluateStreams true (SlowStream.ops (-5)) (inputVals 1) 60 [] 0 = some (vals, S, true, 40) ∧
      sweep true (SlowStream.ops (-5)) (inputVals 1) S = some (vals, S)) ∧
    (∃ vals S, evaluateStreams true (SlowStream.ops (-10)) (inputVals 1) 100 [] 0 = some (vals, S, true, 80) ∧
      sweep true (SlowStream.ops (-10)) (inputVals 1) S = some (vals, S)) ∧
    (∃ vals S, evaluateStreams true (SlowStream.ops (-5)) (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = some (vals, S, false, 20)) := by
  refine ⟨?_, ?_, ?_⟩
  · have h := slowStream_converges_40
    cases hr : evaluateStreams true (SlowStream.ops (-5)) (inputVals 1) 60 [] 0 with
    | none => rw [hr] at h; cases h
    | some res =>
      obtain ⟨vals, S, c, k⟩ := res
      rw [hr] at h
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨-, rfl, rfl⟩ := h
      exact ⟨vals, S, rfl, (evaluateStreams_fixed true _ _ 60 [] 0 vals S 40 hr).1⟩
  · have h := slowStream_converges_80
    cases hr : evaluateStreams true (SlowStream.ops (-10)) (inputVals 1) 100 [] 0 with
    | none => rw [hr] at h; cases h
    | some res =>
      obtain ⟨vals, S, c, k⟩ := res
      rw [hr] at h
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨-, rfl, rfl⟩ := h
      exact ⟨vals, S, rfl, (evaluateStreams_fixed true _ _ 100 [] 0 vals S 80 hr).1⟩
  · have h := slowStream_unconverged_20
    cases hr : evaluateStreams true (SlowStream.ops (-5)) (inputVals 1) MAX_STREAM_ITERATIONS [] 0 with
    | none => rw [hr] at h; cases h
    | some res =>
      obtain ⟨vals, S, c, k⟩ := res
      rw [hr] at h
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨-, rfl, rfl⟩ := h
      exact ⟨vals, S, rfl⟩

end TensorEngine.Rules
