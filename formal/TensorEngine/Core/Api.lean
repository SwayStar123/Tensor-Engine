/- The verified core's one entry point (`te_core_call`, exported to C for `tensor_engine/core.py`).

   Protocol: a request is whitespace-separated tokens, the op name first; the reply is `ok <answer>` or
   `error <message>`. Scales (`le`, `witness`, `max`, `add`, `unit-shift`): `Core/ScaleApi.lean`; read ops (`reads.*`):
   `Core/ReadsApi.lean`; the C2 op (`support`): `Core/SupportApi.lean`; the Gaussian expectation (`quad`):
   `Core/GaussApi.lean`; the Gaussian half-line moments (`moment`): `Core/MomentApi.lean`; the zero set (`vanish`): `Core/VanishApi.lean`; the parity (`parity`):
   `Core/ParityApi.lean`; the tie decider (`ties`): `Core/TiesApi.lean`; the separability decider (`separable`):
   `Core/SeparableApi.lean`; the onset recurrence's step and class (`time.round`, `time.class`): `Core/TimeApi.lean`;
   the clock class, averaging order and filter report (`time.clock`, `time.filter`): `Core/TimeFilterApi.lean`;
   the schedule, dominance and clip (`time.schedule`, `time.dominant`, `time.clip`): `Core/TimeProgramApi.lean`;
   the product comparison (`sign-log`): `Core/SignLogApi.lean`;
   `structure <descriptor>` answers the update structure (`Core/Structure.lean`: `aligned`, `flat` or `sign`),
   `rank <descriptor>` its update rank (`Core/Rank.lean`: `_`, `exact` or a mono); `proved` answers the table
   `proved`. A request whose first line is `cert` is a derivation certificate (`Core/Cert.lean`): the reply is its
   report; `cert-whatif <family>|...` reports what it would be with those blocker families accepted (`Cert.accepts`;
   `decided`: the engine's decisions), a what-if, never a verdict. -/
import TensorEngine.Core.Cert
import TensorEngine.Core.MomentApi
import TensorEngine.Core.ParityApi
import TensorEngine.Core.ReadsApi
import TensorEngine.Core.ScalarKeysApi
import TensorEngine.Core.ScaleApi
import TensorEngine.Core.SeparableApi
import TensorEngine.Core.SignLogApi
import TensorEngine.Core.SupportApi
import TensorEngine.Core.TiesApi
import TensorEngine.Core.TimeProgramApi
import TensorEngine.Core.VanishApi

namespace TensorEngine.Core.Api

/-- Each theorem guarantees only its stated property of a typed reply, not the entire op or its codec.
    Checked in `Proofs/Core/Axioms.lean`. Not `cert`: rule replay need not be the rule model's term. -/
def proved : List (String × List String) :=
  let scale := fun (ts : List String) => ts.map ("TensorEngine.Core.Scale." ++ ·)
  let reads := fun (t : String) => ["TensorEngine.Core.Reads." ++ t]
  let time := fun (ts : List String) => ts.map ("TensorEngine.Core.Time." ++ ·)
  let interval := fun (ts : List String) => ts.map ("TensorEngine.Core.Interval." ++ ·)
  [("le", scale ["le_true", "le_false"]), ("witness", scale ["violation_none", "violation_some"]),
   ("max", scale ["sval_max", "wf_max"]), ("add", scale ["sval_add", "wf_add"]),
   ("unit-shift", time ["sval_unitShift", "wf_unitShift"]),
   ("reads.pull", reads "pullAt_sound"), ("reads.pullev", reads "pullEventually_sound"),
   ("reads.join", reads "join_sound"), ("reads.combine", reads "combine_sound"),
   ("reads.seed", reads "seedAt_sound"), ("reads.seedev", reads "seedEventually_sound"),
   ("reads.atleast", reads "atLeastAt_sound"),
   ("reads.action", ["TensorEngine.Core.Equiv.Sign.result_sound", "TensorEngine.Core.Equiv.Sign.oddSlots_sound",
     "TensorEngine.Core.Equiv.Sign.feedback_sound", "TensorEngine.Core.Equiv.Sign.spread_sound",
     "TensorEngine.Core.Equiv.Weight.prod_sound", "TensorEngine.Core.Equiv.Weight.add_sound",
     "TensorEngine.Core.Equiv.Weight.equations_sound", "TensorEngine.Core.Equiv.Shift.plus_sound",
     "TensorEngine.Core.Equiv.Shift.reduce_sound", "TensorEngine.Core.Equiv.copied_contraction",
     "TensorEngine.Core.Equiv.fixed_sum", "TensorEngine.Core.Equiv.single_selection",
     "TensorEngine.Core.Equiv.selected_scale", "TensorEngine.Core.Equiv.slice_statistic"]),
   ("reads.member", ["TensorEngine.Core.Term.Member.covers_all"]),
   ("scalar", ["TensorEngine.Core.Scalar.analyze_sound", "TensorEngine.Core.Scalar.facts_sound",
     "TensorEngine.Core.Scalar.keeps_sound", "TensorEngine.Core.Scalar.softmax_safe"]),
   ("scalar.cells", ["TensorEngine.Core.Scalar.cells_sound"]),
   ("scalar.pass", ["TensorEngine.Core.Scalar.resolve_sound"]),
   ("scalar.keys", ["TensorEngine.Core.Scalar.keyReply_sound"]),
   ("scalar.scaled", ["TensorEngine.Core.Scalar.scaledFloor_sound"]),
   ("scalar.taps", ["TensorEngine.Core.Scalar.taps_sound"]),
   ("scalar.powers", ["TensorEngine.Core.Scalar.multiplicities_sound"]),
   ("scalar.jet", ["TensorEngine.Core.Scalar.Sample.jet_sound"]),
   ("scalar.flat", ["TensorEngine.Core.Scalar.uniform_sound"]),
   ("support", ["TensorEngine.Core.Support.check_sound", "TensorEngine.Core.Support.check_average"]),
   ("ties", ["TensorEngine.Core.Ties.tie_invariant", "TensorEngine.Core.Ties.tied_trajectory"]),
   ("structure", ["TensorEngine.Core.Structure.Desc.decide_sound", "TensorEngine.Core.Structure.Spec.deterministic"]),
   ("rank", ["TensorEngine.Core.Structure.Desc.rank_sound", "TensorEngine.Core.Structure.RankSpec.deterministic"]),
   ("separable", ["TensorEngine.Core.Separable.run_agrees"]),
   ("sign-log", ["TensorEngine.Core.signLog_sound"]),
   ("moment", ["TensorEngine.Core.Moment.sound"]),
   ("time.dominant", time ["Program.dominant_sound"]),
   ("time.schedule", time ["Program.schedule_class", "Program.schedule_guards", "Program.schedule_certified",
     "Program.schedule_weights", "Program.schedule_follows", "Program.schedule_units", "Program.schedule_lr",
     "Program.schedule_regime", "Program.schedule_rows", "Program.schedule_unasserted", "Program.schedule_gain",
     "Program.schedule_size", "Program.schedule_readout", "Program.schedule_decay", "Program.schedule_per_step",
     "Program.schedule_coupled", "Program.schedule_update", "Program.schedule_diffusion", "Program.schedule_eps",
     "Program.schedule_damping", "Program.schedule_premises", "Program.schedule_offset", "Program.offset_sound"]),
   ("time.class", time ["staircase_collapse", "staircase_feedback"]), ("time.round", scale ["sval_neg", "wf_neg", "sval_smul", "wf_smul", "sval_sub", "wf_sub"]),
   ("time.clock", time ["clock_average", "clock_class", "clock_growing", "clock_batch", "clock_crossing",
     "clock_crossing_moves", "clock_no_average"]),
   ("time.filter", time ["Filter.report_defined", "Filter.report_total", "Filter.report_ratio",
     "Filter.report_nonneg", "Filter.report_negative", "Filter.report_moves", "Filter.report_carried"]),
   ("quad.cells", interval ["cellsInt_mem"]),
   ("quad", interval ["expectMany_sound"]), ("vanish", interval ["vanish_none", "vanish_simple"]),
   ("parity", interval ["parity_sound", "parity_odd_expectation"])]

/-- The quad format, integrating only between the given endpoints against the standard normal density. -/
def cells : Protocol.Parser String := do
  let prog ← GaussApi.program
  let ks ← GaussApi.slots prog
  let (g, pts) ← GaussApi.grid
  if g ≥ Interval.P then throw "grid too fine"
  let a :: rest := pts | throw "no grid"
  let sums ← StateT.lift (Interval.cellsInt g [] prog ks (ks.map fun _ => Interval.Ival.zero) a rest)
  pure (" ".intercalate (sums.map fun i => s!"{GaussApi.showEnd i.lo} {GaussApi.showEnd i.hi}"))

@[export te_core_call]
def call (request : String) : String :=
  let tokens : List String := (request.splitOn " ").filter (!·.isEmpty)
  let other := fun (_ : Unit) => match tokens.head? with
    | some "time.schedule" | some "time.dominant" | some "time.clip" => TimeProgramApi.run.run' tokens
    | some "unit-shift" => ScaleApi.shift.run' tokens.tail
    | some "scalar" => ScalarApi.run.run' tokens.tail
    | some "scalar.keys" => ScalarKeysApi.keys.run' tokens.tail
    | some "scalar.cells" => ScalarApi.cells.run' tokens.tail
    | some "scalar.pass" => ScalarKeysApi.restrictions.run' tokens.tail
    | some "scalar.scaled" => ScalarApi.scaled.run' tokens.tail
    | some "scalar.taps" => ScalarApi.windows.run' tokens.tail
    | some "scalar.powers" => ScalarApi.powers.run' tokens.tail
    | some "scalar.jet" => ScalarApi.jets.run' tokens.tail
    | some "scalar.flat" => ScalarApi.uniform.run' tokens.tail
    | some "support" => SupportApi.run.run' tokens
    | some "ties" => TiesApi.run.run' tokens
    | some "separable" => SeparableApi.run.run' tokens
    | some "sign-log" => SignLogApi.run.run' tokens.tail
    | some "structure" => (Structure.Desc.parse tokens.tail).map (·.decide.str)
    | some "rank" => (Structure.Desc.parse tokens.tail).map (·.rank.str)
    | some "quad.cells" => cells.run' tokens.tail
    | some "quad" => GaussApi.run.run' tokens
    | some "moment" => MomentApi.run.run' tokens
    | some "proved" => if tokens.length == 1
      then .ok ("\n".intercalate (proved.map fun (op, ts) => " ".intercalate (op :: ts)))
      else .error "trailing input"
    | some "vanish" => VanishApi.run.run' tokens
    | some "parity" => ParityApi.run.run' tokens
    | some t => if t.startsWith "reads." then ReadsApi.run.run' tokens
      else if t.startsWith "time." then TimeApi.run.run' tokens else ScaleApi.run.run' tokens
    | none => ScaleApi.run.run' tokens
  let reply := match request.splitOn "\n" with
    | "cert" :: certificate => Cert.answer ("\n".intercalate certificate)
    | first :: certificate => match first.dropPrefix? "cert-whatif " with
      | some families => Cert.answer ("\n".intercalate certificate) (families.toString.splitOn "|")
      | Option.none => other ()
    | [] => other ()
  match reply with
  | .ok answer => "ok " ++ answer
  | .error e => "error " ++ e

end TensorEngine.Core.Api
