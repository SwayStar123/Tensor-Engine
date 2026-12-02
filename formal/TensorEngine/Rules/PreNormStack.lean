/- The pre-norm residual relu-MLP stack of the TrainedDeep theorems (`tensor_engine/model_zoo/models.py`:
   `prenorm_mlp_stack`): a dense
   input -> W_e -> stream -> [RMS norm ln (no gain) -> W_a -> relu -> W_b] added to the stream over L = N^depth blocks
   with the branch multiplier depth^-alpha -> RMS norm ln_f (no gain) -> W_out, with the parameterization
   `solve.derive_for` finds for Adam under the default assumptions: alpha = 1 derived (the branch multiplier free),
   alpha = 1/2 imposed (`init_independent_of=("depth",)`, Depth-muP / Complete(d)P: the blocks' learning rates get
   depth^-1/2). `tests/test_rulecheck_differential.py` checks both evaluations equal solve's own
   (`rulecheck`'s `sweep_builtin name=prenorm_stack_adam` / `prenorm_stack_half_adam`). `coherence` selects the stated
   propagated-change depth policy: untied blocks are read independently and tied blocks coherently. Lean core only
   (the `rulecheck` executable). -/
import TensorEngine.Rules.Graph

namespace TensorEngine.Rules

namespace PreNorm

def width (q : Rat) : Exp := [("width", q)]
def depth (q : Rat) : Exp := [("depth", q)]

/-- The default assumptions with Adam's sign-like update structures and the prop channel's depth reading `pda`. -/
def assumptions (coherence : String) : Assumptions :=
  { updateAlignment := "sign",
    structures := [("W_e", "sign"), ("W_a", "sign"), ("W_b", "sign"), ("W_out", "sign")],
    depthTied := if coherence == "aligned" then ["res"] else [], initCoherent := some [] }

/-- A linear op `name` (fan in `fi`, fan out `fo`) reading tensor `i`: init scale `sigma`, step and grown part `mu`,
    multiplier 1, exact input scale 1. -/
def linear (pda name : String) (i : Nat) (fi fo sigma mu : Exp) : GOp :=
  { op := { kind := "linear", fn := "-", paramName := some name, paramFanIn := fi, paramFanOut := fo,
            positions := some Exp.one, normKind := "-", inputSizes := [fi], outputSize := fo, outputName := name },
    inputs := [i], p := some { sigma := some sigma, mu := some mu, grown := some mu },
    ctx := { assumptions := assumptions pda, factor := some Exp.one, exact := some Exp.one } }

/-- An RMS norm without a gain over width features, reading tensor `i`. -/
def norm (pda name : String) (i : Nat) : GOp :=
  { op := { kind := "norm", fn := "-", normKind := "rms", normUnitFixedGain := true,
            over := some (width 1), inputSizes := [width 1],
            outputSize := width 1, outputName := name },
    inputs := [i], p := none, ctx := { assumptions := assumptions pda, exact := some Exp.one } }

/-- Tensors: 0 x, then W_e, stream, ln, W_a, act, W_b, res, ln_f, W_out. `k`: the branch multiplier's depth exponent
    (-1 or -1/2), `mu`: the blocks' step scale. -/
def opsWith (pda : String) (k : Rat) (mu : Exp) : List GOp :=
  [linear pda "W_e" 0 Exp.one (width 1) Exp.one Exp.one,
   { op := { kind := "stream", fn := "-", normKind := "-", depth := some (depth 1), inputSizes := [width 1],
             outputSize := width 1, outputName := "stream" },
     inputs := [1], p := none, ctx := { assumptions := assumptions pda, exact := some Exp.one },
     stream := some "stream" },
   norm pda "ln" 2,
   linear pda "W_a" 3 (width 1) (width 1) (width (-1/2)) mu,
   { op := { kind := "act", fn := "relu", normKind := "-", inputSizes := [width 1], outputSize := width 1,
             outputName := "act" },
     inputs := [4], p := none, ctx := { assumptions := assumptions pda, exact := some Exp.one } },
   linear pda "W_b" 5 (width 1) (width 1) (width (-1/2)) mu,
   { op := { kind := "residual", fn := "-", normKind := "-", depth := some (depth 1),
             inputSizes := [width 1, width 1], outputSize := width 1, outputName := "res" },
     inputs := [2, 6], p := none,
     ctx := { assumptions := assumptions pda, factor := some (depth k), exact := some Exp.one },
     stream := some "stream" },
   norm pda "ln_f" 7,
   linear pda "W_out" 8 (width 1) Exp.one (width (-1)) (width (-1))]

/-- alpha = 1 (derived): branch multiplier depth^-1, the blocks' steps width^-1. -/
def ops (pda : String := "independent") : List GOp := opsWith pda (-1) (width (-1))

/-- alpha = 1/2 (imposed, init independent of depth): branch multiplier depth^-1/2, the blocks' steps
    depth^-1/2 width^-1. -/
def opsHalf (pda : String := "independent") : List GOp :=
  opsWith pda (-1/2) [("depth", -1/2), ("width", -1)]

end PreNorm

end TensorEngine.Rules
