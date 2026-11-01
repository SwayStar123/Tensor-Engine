/- What the rule model (`Rules/Model.lean`) reads: the op, its parameter's scales, the assumptions and the
   context, mirroring `tensor_engine/rules.py`. Lean core only. -/
import TensorEngine.Rules.Exp

namespace TensorEngine.Rules

/-- `assumptions.Propagation`: the exponent of the part of each linear use's input change that was built through the
    weight's transpose, relative to the change (`none`: no part is built; `Exp.one` is the exponent 0, the whole change
    built), per use (its output tensor's name), and the value of the uses not listed. -/
structure Propagation where
  shares : List (String × Option Exp) := []
  default : Option Exp := some Exp.one

/-- `rules.Assumptions` (the same fields and defaults). -/
structure Assumptions where
  updateAlignment : String := "aligned"
  structures : List (String × String) := []
  propagation : Propagation := {}   -- Python: None (not derived) reads as `Propagation()`
  activationAlignment : String := "aligned"
  gradientScale : String := "training"
  valueIndependence : String := "1"
  updateRanks : List (String × Exp) := []   -- per-parameter cap R on a "flat" update's rank
  usesRank : List String := []              -- parameters whose cap is `USES_RANK` (this use's hard count); disjoint from `updateRanks`
  initCoherent : Option (List String) := none   -- output names of the ops coherent at init (weight reuse)
  depthTied : List String := []   -- output names of the residual ops whose block shares every weight across depth
  copyCommon : Option (List String) := none   -- sums over copies (expand) whose gradients have a common part (none: all)
  broadcastMeans : List (String × Option Exp × Bool) := []   -- per broadcast use: the mean's exponent (none: exactly zero), and whether training alone builds it

/-- `rules.ParamScales`: `none` for an absent part (zero init, frozen parameters). -/
structure ParamScales where
  sigma : Option Exp
  mu : Option Exp
  grown : Option Exp := none

/-- What the rules read from an `Op`: its kind, attrs, the sizes of its tensors and its parameter's shape.
    `none` for an attribute the op does not have (Python: `op.attrs[key]` raises, `op.attrs.get(key, ONE)`
    defaults). -/
structure OpInfo where
  kind : String
  fn : String := ""                  -- attrs["fn"] (act)
  paramName : Option String := none  -- op.param.name
  paramFanIn : Exp := Exp.one        -- op.param.fan_in  (size of its in_dims)
  paramFanOut : Exp := Exp.one       -- op.param.fan_out (size of its out_dims)
  transpose : Bool := false          -- attrs.get("transpose")
  positions : Option Exp := none     -- attrs.get("positions", ONE)
  uses : Option Exp := none          -- attrs.get("uses", ONE)
  actionPositions : Option Exp := none -- attrs.get("action_positions", positions)
  backwardActionPositions : Option Exp := none -- attrs.get("backward_action_positions", action positions)
  normKind : String := ""            -- attrs.get("norm_kind")
  over : Option Exp := none          -- total_size(attrs["over"])
  keys : Option Exp := none          -- attrs["keys"]
  size : Option Exp := none          -- attrs["size"]: the positions a reduction sums
  top : Option Exp := none           -- route: selected members
  rows : Option Exp := none          -- sinkhorn: matrix side
  depth : Option Exp := none         -- attrs["depth"]
  block : Option Exp := none         -- attrs["block"].size (pool)
  summed : Option Exp := none        -- mix: values' remaining coordinates, including broadcast keys
  targets : Option Exp := none       -- mix: total_size(attrs["targets"]) (none: no target dims)
  kernel : Option Exp := none        -- shortconv: number of taps
  group : Option Exp := none         -- grouped: number of independent matrices
  support : Option Exp := none       -- linear / grouped: active routed blocks (attrs["support"])
  supportOver : Option Exp := none   -- linear / grouped: attrs["support_over"].size, the routed group
  batched : Bool := false            -- grouped: inputs carry the group coordinate
  routedGroup : Nat := 0             -- grouped routing: 0 absent, 1 over group, 2 invalid
  routedOutput : Option Exp := none  -- grouped routing over a contracted output dimension
  normalized : Bool := false         -- attrs.get("normalized")
  normalize : Bool := false          -- route: normalise selected scores
  memberValues : Bool := false       -- route: values are a member-private matrix use (`route.member_values`)
  privateInput : Bool := false       -- linear / grouped: routed, its input member-private (`route.member_private`)
  sameInputs : Bool := false         -- op.inputs[0] is op.inputs[1]
  inputSizes : List Exp := []        -- [t.size for t in op.inputs]
  outputSize : Exp := Exp.one        -- op.output.size
  outputName : String := ""          -- op.output.name
  per : String := "coordinate"       -- attrs["per"] (dropout: "coordinate" or "example")
  selects : Bool := false            -- linear: op.inputs[0] is a one-hot graph input (a column lookup)
  slots : List String := []          -- delta_rule: input roles, in input order
  keySize : Option Exp := none       -- delta_rule: key/query channel count
  valueSize : Option Exp := none     -- delta_rule: value channel count
  memory : Option Exp := none        -- delta_rule: effective remembered positions
  erase : Bool := false              -- delta_rule: enable the rank-one erasure
  scalarDecay : Bool := false        -- delta_rule: decay is per head, rather than per key channel
  streamSize : Option Exp := none    -- hyper_residual: number of streams
  streamAxis : String := ""         -- hyper_residual: the stream axis's name
  featureSize : Option Exp := none   -- hyper_residual: coordinates per stream
  defect : Option Exp := none        -- hyper_residual: scale of the mixing's column-sum shortfall (none: exact)
  insertsConstant : Bool := false    -- spatial_transform: padding inserts a nonzero constant

/-- What the rules read from the context: the channel, the assumptions, the resolved multiplier
    (`ctx.factor(op)`, `none` if the op has no `factor` attr) and the norm's input scale `exact` (which evaluation's
    `ctx.saturate` reads). `require_le` and `emit` are the effects of `RuleM`. -/
structure Ctx where
  assumptions : Assumptions := {}
  channel : String := "shared"
  factor : Option Exp := none
  exact : Option Exp := none
  deviationAxis : String := ""
  /-- `ctx.deviation(stream, deviationAxis)`: `none` absent, `some none` exact copies, `some (some e)` deviation `e`. -/
  deviation : Option (Option Exp) := none

end TensorEngine.Rules
