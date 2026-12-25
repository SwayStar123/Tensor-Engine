/- Protocol: a request is whitespace-separated tokens, the op name first; the reply is `ok <answer>` or
   `error <message>`. Scales (`le`, `witness`, `max`, `add`, `unit-shift`): `Core/ScaleApi.lean`; read ops (`reads.*`):
   `Core/ReadsApi.lean`; the C2 op (`support`): `Core/SupportApi.lean`; the Gaussian expectation (`quad`):
   `Core/GaussApi.lean`; the Mehler tail enclosure (`mehler`): `Core/MehlerApi.lean`; the Gaussian half-line moments
   (`moment`): `Core/MomentApi.lean`; the zero set (`vanish`): `Core/VanishApi.lean`;
   the parity (`parity`): `Core/ParityApi.lean`; the tie decider (`ties`): `Core/TiesApi.lean`; the product
   comparison (`sign-log`): `Core/SignLogApi.lean`; separability (`separable`): `Core/SeparableApi.lean`; the onset
   recurrence's step and class (`time.round`, `time.class`): `Core/TimeApi.lean`; the step leaves (`step.leaf`):
   `Core/Step.lean`;
   `time.clock`, `time.filter` and `time.stepbound`: `Core/TimeFilterApi.lean`; `time.schedule`, `time.dominant` and
   `time.clip`:
   `Core/TimeProgramApi.lean`; the interval read's lower corner (`box.corner`): `Core/Box.lean`.
   The scalar projection (`scalar`, `scalar.*`): `Core/ScalarApi.lean`; `scalar.affine <program>` answers two bits
   (`Core/ScalarAffine.lean`): the output is affine in the inputs at a fixed parameter, and its input Jacobian reads
   no labelled constant. `scalar.uniformMap <program>` checks a uniform unary scalar application.
   `structure <descriptor>` answers the update structure (`Core/Structure.lean`: `aligned`, `flat` or `sign`),
   `rank <descriptor>` its update rank (`Core/Rank.lean`: `_`, `exact` or a mono); `proved` answers the table
   `proved`. -/
import TensorEngine.Core.Alternating
import TensorEngine.Core.AxisImage
import TensorEngine.Core.Box
import TensorEngine.Core.Canonical
import TensorEngine.Core.Chart
import TensorEngine.Core.CopyApi
import TensorEngine.Core.Degree
import TensorEngine.Core.Fold
import TensorEngine.Core.InitMoment
import TensorEngine.Core.MehlerApi
import TensorEngine.Core.MomentApi
import TensorEngine.Core.ParamUse
import TensorEngine.Core.ParityApi
import TensorEngine.Core.Premises
import TensorEngine.Core.Projection
import TensorEngine.Core.Rank
import TensorEngine.Core.RowApi
import TensorEngine.Core.ScalarBoundsApi
import TensorEngine.Core.ScalarKeysApi
import TensorEngine.Core.ScalarOnset
import TensorEngine.Core.ScalarSeries
import TensorEngine.Core.ScalarSupport
import TensorEngine.Core.ScaleApi
import TensorEngine.Core.SeparableApi
import TensorEngine.Core.SignLogApi
import TensorEngine.Core.Slots
import TensorEngine.Core.Step
import TensorEngine.Core.SupportApi
import TensorEngine.Core.TiesApi
import TensorEngine.Core.TimeProgramApi
import TensorEngine.Core.Transition
import TensorEngine.Core.Transport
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
   ("reads.pull", reads "pullAt_holds"), ("reads.pullev", reads "pullEventually_holds"),
   ("reads.flow", reads "flow_sound"), ("reads.demand", reads "demand_sound"),
   ("reads.join", reads "join_holds"), ("reads.combine", reads "combine_holds"),
   ("reads.seed", reads "seedAt_holds"), ("reads.seedev", reads "seedEventually_holds"),
   ("reads.atleast", reads "atLeastAt_sound"), ("reads.mask", reads "maskLag_sound" ++ reads "mask_shows"),
   ("reads.member", ["TensorEngine.Core.Term.Member.covers_all"]),
   ("alternating", ["TensorEngine.Core.Alternating.check_sound"]),
   ("equivalent", ["TensorEngine.Core.Term.Canonical.equivalent_sound"]),
   ("transition", ["TensorEngine.Core.Transition.check_sound", "TensorEngine.Core.Transition.unitBall_sound",
                   "TensorEngine.Core.Transition.Cap.erase", "TensorEngine.Core.Transition.directSum_sound"]),
   ("ray", ["TensorEngine.Core.Degree.ray_sound"]),
   ("degrees", ["TensorEngine.Core.Degree.exact_sound", "TensorEngine.Core.Degree.floor_sound",
                "TensorEngine.Core.Degree.eval_agrees"]),
   ("scalar", ["TensorEngine.Core.Scalar.analyze_sound", "TensorEngine.Core.Scalar.facts_sound",
     "TensorEngine.Core.Scalar.keeps_sound", "TensorEngine.Core.Scalar.softmax_safe"]),
   ("transport.project", ["TensorEngine.Core.Projection.paired_sound", "TensorEngine.Core.Projection.place_sound"]),
   ("transport.axes", ["TensorEngine.Core.AxisImage.slots_sound", "TensorEngine.Core.AxisImage.coverage",
                      "TensorEngine.Core.AxisImage.regroup_sound", "TensorEngine.Core.AxisImage.crop_sound"]),
   ("transport", ["TensorEngine.Core.Transport.analyse_sound"]),
   ("transport.fixes", ["TensorEngine.Core.Transport.fixes_sound"]),
   ("separate", ["TensorEngine.Core.Transport.separate_sound"]),
   ("scalar.row", ["TensorEngine.Core.Scalar.rowReply_sound"]),
   ("scalar.direction", ["TensorEngine.Core.Scalar.direction_sound"]),
   ("scalar.window", ["TensorEngine.Core.Scalar.windowGuard_sound"]),
   ("scalar.pass", ["TensorEngine.Core.Scalar.resolve_sound", "TensorEngine.Core.Scalar.addition_sound",
                    "TensorEngine.Core.Scalar.unionEmpty_sound", "TensorEngine.Core.Scalar.union_support"]),
   ("scalar.keys", ["TensorEngine.Core.Scalar.keyReply_sound", "TensorEngine.Core.Scalar.diagonal_sound",
                    "TensorEngine.Core.Scalar.gain_action_sound", "TensorEngine.Core.Scalar.masked_gain_sound",
                    "TensorEngine.Core.Scalar.shift_action_sound"]),
   ("scalar.powers", ["TensorEngine.Core.Scalar.multiplicities_sound"]),
   ("scalar.jet", ["TensorEngine.Core.Scalar.Sample.jet_sound", "TensorEngine.Core.Scalar.Sample.still_sound"]),
   ("scalar.support", ["TensorEngine.Core.Scalar.Support.chart_sound", "TensorEngine.Core.Scalar.Support.boundary_sound",
      "TensorEngine.Core.Scalar.Support.chart_cleared", "TensorEngine.Core.Scalar.Support.shape_sound",
      "TensorEngine.Core.Scalar.Support.clears_sound", "TensorEngine.Core.Scalar.Support.fresh_addend_null",
      "TensorEngine.Core.Scalar.Support.fresh_addend_support",
      "TensorEngine.Core.Scalar.Support.join_sound", "TensorEngine.Core.Scalar.Support.kernel_sound",
      "TensorEngine.Core.Scalar.Support.consistent_sound", "TensorEngine.Core.Scalar.Support.margin_sound"]),
   ("scalar.onset", ["TensorEngine.Core.Scalar.Onset.neg_sound",
      "TensorEngine.Core.Scalar.Onset.add_sound",
      "TensorEngine.Core.Scalar.Onset.mul_sound",
      "TensorEngine.Core.Scalar.Onset.inv_sound",
      "TensorEngine.Core.Scalar.Onset.exp_sound",
      "TensorEngine.Core.Scalar.Onset.max2_sound",
      "TensorEngine.Core.Scalar.Onset.repeated_sound",
      "TensorEngine.Core.Scalar.Onset.max_sound",
      "TensorEngine.Core.Scalar.Onset.mean_sound",
      "TensorEngine.Core.Scalar.Onset.mixedReduce_spec",
      "TensorEngine.Core.Scalar.Onset.mixed_sum_sound",
      "TensorEngine.Core.Scalar.Onset.mixed_max_sound",
      "TensorEngine.Core.Scalar.Onset.predicate_witness",
      "TensorEngine.Core.Scalar.Onset.witnessed_spec",
      "TensorEngine.Core.Scalar.Onset.witnessed_sum_sound",
      "TensorEngine.Core.Scalar.Onset.witnessed_max_sound"]),
   ("scalar.uniformMap", ["TensorEngine.Core.Scalar.uniformMap_sound"]),
   ("scalar.affine", ["TensorEngine.Core.Scalar.affinity_sound", "TensorEngine.Core.Scalar.plain_sound"]),
   ("slots", [
     "TensorEngine.Core.Slots.Diagram.shift_sound",
     "TensorEngine.Core.Slots.Diagram.absorbs_sound",
     "TensorEngine.Core.Slots.Poly.output_sound",
     "TensorEngine.Core.Slots.Poly.moves_sound",
     "TensorEngine.Core.Slots.Poly.pairs_iff",
     "TensorEngine.Core.Slots.Poly.gates_iff",
     "TensorEngine.Core.Slots.Poly.affine_value",
     "TensorEngine.Core.Slots.Poly.collect_distinct",
     "TensorEngine.Core.Slots.individual_sound",
     "TensorEngine.Core.Slots.joint_sound",
     "TensorEngine.Core.Slots.D.flip",
     "TensorEngine.Core.Slots.Diagram.gates_complete",
     "TensorEngine.Core.Slots.Diagram.pairs_complete",
     "TensorEngine.Core.Slots.Diagram.score_sound",
     "TensorEngine.Core.Slots.Diagram.adds_sound",
     "TensorEngine.Core.Slots.Diagram.plain_sound",
     "TensorEngine.Core.Slots.Diagram.gates_sound",
     "TensorEngine.Core.Slots.Diagram.pairs_sound",
     "TensorEngine.Core.Slots.Diagram.carries_sound",
     "TensorEngine.Core.Slots.Diagram.normalized_sound",
     "TensorEngine.Core.Slots.Diagram.unitWeight_sound",
     "TensorEngine.Core.Slots.Diagram.radial_sound",
     "TensorEngine.Core.Slots.Diagram.exchange_sound",
     "TensorEngine.Core.Slots.Diagram.keepsSign_sound"]),
   ("scalar.bounds", ["TensorEngine.Core.Scalar.scaled_sound", "TensorEngine.Core.Scalar.carriesStrict_sound",
     "TensorEngine.Core.Scalar.hazards_sound", "TensorEngine.Core.Scalar.evenPart_sound",
     "TensorEngine.Core.Scalar.shiftedMean_sound", "TensorEngine.Core.Scalar.strictImage_sound", "TensorEngine.Core.Scalar.known_sound"]),
   ("scalar.flat", ["TensorEngine.Core.Scalar.uniform_sound"]),
   ("step.leaf", ["TensorEngine.Core.Step.leaf_sound", "TensorEngine.Core.Step.change_sound",
     "TensorEngine.Core.Step.value_sound"]),
   ("chart", ["TensorEngine.Core.Chart.compute_sound"]),
   ("chart.action", ["TensorEngine.Core.Chart.action_sound"]),
   ("chart.leaf", ["TensorEngine.Core.Chart.localSlope_sound"]),
   ("chart.profile", ["TensorEngine.Core.Chart.profile_sound", "TensorEngine.Core.Chart.derivative_sound"]),
   ("scalar.series", ["TensorEngine.Core.ScalarMap.Series.compute_sound"]),
   ("scalar.map", ["TensorEngine.Core.ScalarMap.degree_sound", "TensorEngine.Core.ScalarMap.scalar_sound",
     "TensorEngine.Core.ScalarMap.multiple_sound"]),
   ("support", ["TensorEngine.Core.Support.check_sound", "TensorEngine.Core.Support.check_average"]),
   ("premise", ["TensorEngine.Core.Premises.apart_sound", "TensorEngine.Core.Premises.disjoint_reads",
     "TensorEngine.Core.Premises.scan_sound", "TensorEngine.Core.Premises.gate_sound",
     "TensorEngine.Core.Premises.quantity_sound", "TensorEngine.Core.Premises.conforms_sound",
     "TensorEngine.Core.Premises.active_sound",
     "TensorEngine.Core.Premises.fresh_sound", "TensorEngine.Core.Premises.covered_sound",
     "TensorEngine.Core.Premises.discharge_sound", "TensorEngine.Core.Premises.room_sound",
     "TensorEngine.Core.Premises.spread_sound",
     "TensorEngine.Core.Premises.massGuard_sound", "TensorEngine.Core.Premises.privateWrite_sound",
     "TensorEngine.Core.Premises.saturated_sound",
     "TensorEngine.Core.Premises.contracted_sound", "TensorEngine.Core.Premises.consumed_sound"]),
   ("copies", ["TensorEngine.Core.Copy.support_sound", "TensorEngine.Core.Copy.permute_sound",
     "TensorEngine.Core.Copy.anchor_sound", "TensorEngine.Core.Copy.contrast_zero"]),
   ("ties", ["TensorEngine.Core.Ties.tie_invariant", "TensorEngine.Core.Ties.tied_trajectory"]),
   ("init.moment", (["opposite_sound", "uncorrelated_sound",
      "combine_sound", "events_sound", "fresh_sound", "projected_sound",
      "shift_sound", "apart_sound", "normRead_sound", "projection_sound",
      "coupling_sound", "transfer_sound", "leaf_sound", "conditioned_sound",
      "addWrite_sound", "pass_sound", "retain_sound", "spread_sound",
      "budget_sound"]).map ("TensorEngine.Core.InitMoment." ++ ·)),
   ("row.facts", ["TensorEngine.Core.Term.Bound.Holds.nn", "TensorEngine.Core.Term.Bound.Holds.pos",
     "TensorEngine.Core.Term.Valued.rowReady_leaf", "TensorEngine.Core.Term.Valued.domain_sound",
     "TensorEngine.Core.Term.Valued.range_sound", "TensorEngine.Core.Term.Valued.shift_sound",
     "TensorEngine.Core.Term.Valued.rewrite_row", "TensorEngine.Core.Term.Valued.recenter", "TensorEngine.Core.Term.Valued.vjp_zero",
     "TensorEngine.Core.Term.Valued.simplex_sound", "TensorEngine.Core.Term.Valued.edge_sound",
     "TensorEngine.Core.Term.Valued.own_sound",
     "TensorEngine.Core.Term.Valued.normalized_sound", "TensorEngine.Core.Term.Valued.normalized_vjp"]),
   ("fold", ["TensorEngine.Core.Fold.decide_sound"]),
   ("fold.history", ["TensorEngine.Core.Fold.history_sound"]),
   ("param.support", ["TensorEngine.Core.ParamUse.coverage", "TensorEngine.Core.ParamUse.orientation",
     "TensorEngine.Core.ParamUse.outer"]),
   ("structure", ["TensorEngine.Core.Structure.Desc.decide_sound", "TensorEngine.Core.Structure.Spec.deterministic"]),
   ("rank", ["TensorEngine.Core.Structure.Desc.rank_sound", "TensorEngine.Core.Structure.RankSpec.deterministic"]),
   ("separable", ["TensorEngine.Core.Separable.run_agrees"]),
   ("sign-log", ["TensorEngine.Core.signLog_sound"]),
   ("moments", ["TensorEngine.Core.Cert.moment_sound_mul", "TensorEngine.Core.Cert.moment_sound_add",
     "TensorEngine.Core.Cert.moment_sound_norm"]),
   ("moment", ["TensorEngine.Core.Moment.sound"]),
   ("mehler", ["TensorEngine.Core.Mehler.sound",
               "TensorEngine.Core.HermiteGauss.correlation_mem_enclosure"]),
   ("time.dominant", time ["Program.dominant_sound"]),
   ("time.schedule", time ["Program.schedule_class", "Program.schedule_guards", "Program.schedule_certified",
     "Program.schedule_weights", "Program.schedule_follows", "Program.schedule_units", "Program.schedule_lr",
     "Program.schedule_regime", "Program.schedule_rows", "Program.schedule_unasserted", "Program.schedule_gain",
     "Program.schedule_size", "Program.schedule_readout", "Program.schedule_decay", "Program.schedule_per_step",
     "Program.schedule_coupled", "Program.schedule_update", "Program.schedule_diffusion", "Program.schedule_eps",
     "Program.schedule_damping", "Program.schedule_premises", "Program.schedule_offset", "Program.offset_sound"]),
   ("box.corner", ["TensorEngine.Core.Box.corner_sound", "TensorEngine.Core.Box.corner_init"]),
   ("time.class", time ["staircase_collapse", "staircase_feedback"]),
   ("time.round", time ["sval_stepOrder", "sval_compact", "sval_merge", "round_roundTrip"] ++
     scale ["sval_neg", "wf_neg", "sval_smul", "wf_smul", "sval_sub", "wf_sub"]),
   ("time.clock", time ["clock_average", "clock_class", "clock_growing", "clock_batch", "clock_crossing",
     "clock_crossing_moves", "clock_no_average"]),
   ("time.filter", time ["Filter.report_defined", "Filter.report_total", "Filter.report_ratio",
     "Filter.report_nonneg", "Filter.report_negative", "Filter.report_moves", "Filter.report_carried"]),
   ("time.stepbound", time ["stepBound_bounded", "stepBound_unsupported", "stepBound_growing",
     "stepBound_growing_unbounded", "stepBound_unsupported_unbounded"]),
   ("quad.cells", interval ["cellsInt_mem"]),
   ("quad", interval ["expectRat_sound"]), ("vanish", interval ["vanish_none", "vanish_simple"]),
   ("parity", interval ["parity_sound", "parity_odd_expectation"]),
   ("solver", ["TensorEngine.Core.SolverData.answer_sound"])]

/-- The quad format, integrating only between the given endpoints against the standard normal density. -/
def cells : Protocol.Parser String := do
  let prog ← GaussApi.program 0
  let ks ← GaussApi.slots prog
  let (g, pts) ← GaussApi.grid
  if g ≥ Interval.P then throw "grid too fine"
  let a :: rest := pts | throw "no grid"
  let sums ← StateT.lift (Interval.cellsInt g [] prog ks (ks.map fun _ => Interval.Ival.zero) a rest)
  pure (" ".intercalate (sums.map fun i => s!"{GaussApi.showEnd i.lo} {GaussApi.showEnd i.hi}"))

def query (request : String) : Except String String :=
  let tokens : List String := Protocol.tokens request
  match tokens.head? with
    | some "transport.project" => Projection.run.run' tokens.tail
    | some "transport.axes" => AxisImage.run.run' tokens.tail
    | some "transport" => Transport.answer tokens.tail
    | some "transport.fixes" => (do
        let src ← Protocol.ids
        let dst ← Protocol.ids
        pure (toString (Transport.fixes src dst)) : Protocol.Parser String).run' tokens.tail
    | some "separate" => (do
        let n ← Protocol.nat
        let parts ← Protocol.ids
        pure (toString (Transport.separate n parts)) : Protocol.Parser String).run' tokens.tail
    | some "row.facts" => RowApi.run.run' tokens.tail
    | some "fold" => Fold.reply.run' tokens.tail
    | some "fold.history" => Fold.direction.run' tokens.tail
    | some "alternating" => Alternating.query.run' tokens.tail
    | some "equivalent" => Term.Canonical.query.run' tokens.tail
    | some "transition" => Transition.reply.run' tokens.tail
    | some "degrees" => (Degree.run false).run' tokens.tail
    | some "ray" => (Degree.run true).run' tokens.tail
    | some "scalar" => ScalarApi.run.run' tokens.tail
    | some "scalar.keys" => ScalarKeysApi.keys.run' tokens.tail
    | some "scalar.pass" => ScalarKeysApi.restrictions.run' tokens.tail
    | some "scalar.row" => ScalarApi.row.run' tokens.tail
    | some "scalar.direction" => ScalarApi.rowDirection.run' tokens.tail
    | some "scalar.window" => ScalarApi.window.run' tokens.tail
    | some "scalar.powers" => ScalarApi.powers.run' tokens.tail
    | some "scalar.jet" => ScalarApi.jets.run' tokens.tail
    | some "scalar.support" => Scalar.Support.run.run' tokens.tail
    | some "scalar.onset" => Scalar.Onset.run.run' tokens.tail
    | some "scalar.uniformMap" => ScalarApi.uniformMap.run' tokens.tail
    | some "scalar.affine" => ScalarApi.affinity.run' tokens.tail
    | some "slots" => Slots.answer.run' tokens.tail
    | some "scalar.bounds" => ScalarApi.bounds.run' tokens.tail
    | some "scalar.flat" => ScalarApi.uniform.run' tokens.tail
    | some "step.leaf" => Step.run.run' tokens.tail
    | some "chart" => Chart.run.run' tokens.tail
    | some "chart.action" => Chart.runAction.run' tokens.tail
    | some "chart.leaf" => Chart.runLeaf.run' tokens.tail
    | some "chart.profile" => Chart.runProfile.run' tokens.tail
    | some "scalar.series" => ScalarMap.Series.run.run' tokens.tail
    | some "scalar.map" => ScalarMap.run.run' tokens.tail
    | some "quad.cells" => cells.run' tokens.tail
    | some "time.schedule" | some "time.dominant" | some "time.clip" => TimeProgramApi.run.run' tokens
    | some "box.corner" => Box.run.run' tokens
    | some "unit-shift" => ScaleApi.shift.run' tokens.tail
    | some "support" => SupportApi.run.run' tokens
    | some "ties" => TiesApi.run.run' tokens
    | some "premise" => Premises.run.run' tokens.tail
    | some "copies" => Copy.run.run' tokens.tail
    | some "separable" => SeparableApi.run.run' tokens
    | some "sign-log" => SignLogApi.run.run' tokens.tail
    | some "init.moment" => InitMoment.run.run' tokens.tail
    | some "param.support" => ParamUse.run.run' tokens.tail
    | some "structure" => (Structure.Desc.parse tokens.tail).map (·.decide.str)
    | some "rank" => (Structure.Desc.parse tokens.tail).map (·.rank.str)
    | some "quad" => GaussApi.run.run' tokens
    | some "moment" => MomentApi.run.run' tokens
    | some "mehler" => MehlerApi.run.run' tokens
    | some "proved" => if tokens.length == 1
      then .ok ("\n".intercalate (proved.map fun (op, ts) => " ".intercalate (op :: ts)))
      else .error "trailing input"
    | some "vanish" => VanishApi.run.run' tokens
    | some "parity" => ParityApi.run.run' tokens
    | some t => if t.startsWith "reads." then ReadsApi.run.run' tokens
      else if t.startsWith "time." then TimeApi.run.run' tokens else ScaleApi.run.run' tokens
    | none => ScaleApi.run.run' tokens

end TensorEngine.Core.Api
