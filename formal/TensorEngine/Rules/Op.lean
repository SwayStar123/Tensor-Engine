/- What the rule model (`Rules/Model.lean`) reads: the op, its parameter's scales, the assumptions and the
   context, mirroring `tensor_engine/rules.py`. Lean core only. -/
import TensorEngine.Rules.Exp

namespace TensorEngine.Rules

/-- `assumptions.Propagation`: the exponent of the part of each linear use's input change that was built through the
    weight's transpose, absolute (`none`: no part is built), per use (its output tensor's name), the change each was
    derived at (`derivedAt`: read there instead of the given change), and whether the uses not listed read their whole change
    built (`whole`) or nothing. -/
structure Propagation where
  sizes : List (String × Option Exp) := []
  whole : Bool := true
  derivedAt : List (String × Exp) := []

/-- A parameter's "flat" update rank (`rules.update_rank`): a cap R the rule takes the min of with the fans
    (`Orthogonal(rank=R)`), or the rank r itself (`assumptions.ExactRank`, the shared rank reading). -/
inductive RankSetting
  | cap (R : Exp)
  | exact (r : Exp)

/-- `graph.AVERAGED`: the name of an op's averaged count in its `initCoherent` entry. -/
def averagedCount : String := "#averaged"

/-- `rules.Assumptions` (the same fields and defaults). -/
structure Assumptions where
  updateAlignment : String := "aligned"
  structures : List (String × String) := []
  propagation : Propagation := {}   -- Python: None (not derived) reads as `Propagation()`
  activationAlignment : String := "aligned"
  gradientScale : String := "training"
  valueIndependence : String := "1"
  depthCoherence : String := "aligned"   -- how the blocks' update-built changes add over depth (a coherence or a beta)
  updateRanks : List (String × RankSetting) := []   -- per-parameter rank of a "flat" update (cap or exact)
  initCoherent : Option (List (String × List (String × Exp))) := none   -- per op read coherent at init along some
    -- dims: its output name and each dim's name and size (a summed dim or count; `averagedCount`: its averaged count)
  acrossOverlaps : List (String × Exp) := []   -- per average reading its score-value covariance: P^1/2's exponent
  depthTied : List String := []   -- output names of the residual ops whose block shares every weight across depth
  copyCommon : Option (List String) := none   -- sums over copies (expand) whose gradients have a common part (none: all)
  broadcastMeans : List (String × Option Exp × Bool) := []   -- per broadcast use: the mean's exponent (none: exactly zero), and whether training alone builds it
  heldSelection : Bool := false   -- every top-k selection held over the step (no re-selection)
  routeMarginExponent : String := "1"   -- beta of the routes' margin law, a positive rational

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
  uses : Option Exp := none          -- attrs.get("uses"), required for the aligned routed gain
  actionPositions : Option Exp := none -- attrs.get("action_positions", positions)
  backwardActionPositions : Option Exp := none -- attrs.get("backward_action_positions", action positions)
  normKind : String := ""            -- attrs.get("norm_kind")
  zeroGain : Bool := false           -- norm: attrs.get("constant_gain", 1) == 0
  over : Option Exp := none          -- total_size(attrs["over"])
  keys : Option Exp := none          -- attrs["keys"]
  queries : Option Exp := none       -- attrs["queries"]
  size : Option Exp := none          -- attrs["size"]
  top : Option Exp := none           -- attrs.get("top")
  rows : Option Exp := none          -- attrs["rows"]'s size
  depth : Option Exp := none         -- attrs["depth"]
  stackDepth : Option Exp := none    -- vocabulary._stack_depth: the depth of the stream or depth stack input 0 is a view of
  block : Option Exp := none         -- attrs["block"].size
  targets : Option Exp := none       -- total_size(attrs["targets"]) (none: no target dims)
  kernel : Option Exp := none        -- attrs["kernel"].size
  group : Option Exp := none         -- op.param.group: its number of independent matrices
  support : Option Exp := none       -- attrs.get("support")
  supportOver : Option Exp := none   -- attrs["support_over"].size
  batched : Bool := false            -- attrs.get("batched")
  routedGroup : Nat := 0             -- a parameter's route: 0 absent, 1 over its group, 2 over another dim
  routedOutput : Option Exp := none  -- the routed dim's size where the route is over the map's output
  gradientLinear : Bool := true      -- no parameter or its step is linear in the gradient
  normalized : Bool := false         -- attrs.get("normalized")
  normalize : Bool := false          -- attrs.get("normalize")
  memberValues : Bool := false       -- route: values are a member-private matrix use (`route.member_values`)
  selectsAll : Bool := false         -- route: k = N at every size (`route._exposure`)
  privateInput : Bool := false       -- linear / grouped: routed, its input member-private (`route.member_private`)
  -- act: reads its input under assumptions.subgaussian_input (`act.subgaussian_read`)
  subgaussianInput : Bool := false
  sameInputs : Bool := false         -- op.inputs[0] is op.inputs[1]
  inputSizes : List Exp := []        -- [t.size for t in op.inputs]
  inFeatures : List (Option Exp) := []   -- [t.dims[-1].size for t in op.inputs] (none: an input without dims)
  outputSize : Exp := Exp.one        -- op.output.size
  outputName : String := ""          -- op.output.name
  per : String := "coordinate"       -- attrs["per"]
  selects : Bool := false            -- op.inputs[0] is a one-hot graph input (a linear map of it: a column lookup)
  readShare : Option Exp := none     -- a lookup row's share of the uses (`linear.read_share`)
  -- a flat use reading its route's declared sources (`linear.router_source_counts`): the occupied rank, the count
  routerOccupied : Option Exp := none
  routerSources : Option Exp := none
  meanCollision : Option Exp := none -- certified shared lookup's mean-square floor (`overlap.mean_collision`)
  slots : List String := []          -- attrs["slots"], in input order
  memory : Option Exp := none        -- attrs.get("memory")
  erase : Bool := false              -- attrs.get("erase")
  copyAxis : String := ""            -- attrs["copy_axis"].name: the dim an op records as its copy axis ("": none)
  copyAxisSize : Option Exp := none  -- attrs["copy_axis"].size
  fixedSums : List Bool := []        -- per input: its producer fixes its sums over the copy axis (`Primitive.fixed_sums`)
  defect : Option Exp := none        -- attrs.get("defect") (none: exact)
  insertsConstant : Bool := false    -- spatial_transform: padding inserts a nonzero constant

/-- `vocabulary._routed_output`: a matrix output dimension can carry only a declared selection. -/
def OpInfo.routedOutputSize (op : OpInfo) : Option Exp :=
  op.supportOver.bind fun _ => op.routedOutput

@[simp] theorem OpInfo.routedOutputSize_of_no_support {op : OpInfo} (h : op.supportOver = none) :
    op.routedOutputSize = none := by simp [OpInfo.routedOutputSize, h]

@[simp] theorem OpInfo.routedOutputSize_of_no_output {op : OpInfo} (h : op.routedOutput = none) :
    op.routedOutputSize = none := by cases hs : op.supportOver <;> simp [OpInfo.routedOutputSize, hs, h]

/-- What the rules read from the context: the channel, the assumptions, the resolved multiplier
    (`ctx.factor(op)`, `none` if the op has no `factor` attr) and the norm's input scale `exact` (which evaluation's
    `ctx.saturate` reads). `require_le` and `emit` are the effects of `RuleM`. -/
structure Ctx where
  assumptions : Assumptions := {}
  channel : String := "shared"
  factor : Option Exp := none
  exact : Option Exp := none
  /-- `ctx.deviation_axis`: the copy axis a `Channel.DEVIATION` call propagates along ("": none), read by `DeviatingAlong`. -/
  deviationAxis : String := ""
  /-- Per input i, `ctx.deviation(inputs[i], attrs["copy_axis"])`: `none` absent, `some none` exact copies,
      `some (some e)` deviation `e`; read by `Deviation` / `OnCopies` whatever `deviationAxis` is. -/
  deviations : List (Option (Option Exp)) := []

end TensorEngine.Rules
