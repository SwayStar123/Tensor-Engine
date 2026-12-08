/- A concrete graph for the end-to-end soundness corollary (`Proofs/RuleCheck/Sweep.lean`): the behaviour dump's
   `mlp2_relu` (`tests/models.py`: input -> [linear, zero-init bias, relu] x 2 -> linear -> zero-init bias, width
   scaling the hidden layers), with the parameterization `solve.derive_for` finds for Adam under the default
   assumptions (sign-like updates). `tests/test_rulecheck_differential.py` checks that this graph's evaluation
   (`rulecheck`'s `sweep_builtin name=mlp2_relu_adam`) equals solve's own on the derived network. Lean core only. -/
import TensorEngine.Rules.ExamplesBasic
import TensorEngine.Rules.Graph

namespace TensorEngine.Rules

namespace Mlp2

def assumptions : Assumptions :=
  { updateAlignment := "sign",
    structures := [("W_in", "sign"), ("b_in", "sign"), ("W_h1", "sign"), ("b_h1", "sign"), ("W_out", "sign"),
                   ("b_out", "sign")],
    activationAlignment := "aligned", gradientScale := "training",
    valueIndependence := "1", updateRanks := [],
    initCoherent := some [] }

/-- A linear op `name` (fan in `fi`, fan out `fo`) reading tensor `i`, with init scale `sigma`, step `mu`. -/
def linear (name : String) (i : Nat) (fi fo : Exp) (sigma mu : Exp) (exact : Exp) : GOp :=
  { op := { kind := "linear", fn := "-", paramName := some name, paramFanIn := fi, paramFanOut := fo,
            group := some Exp.one, positions := some Exp.one, normKind := "-", inputSizes := [fi], outputSize := fo,
            outputName := name },
    inputs := [i], p := some { sigma := some sigma, mu := some mu, grown := some mu },
    ctx := { assumptions, factor := some Exp.one, exact := some exact } }

/-- A zero-initialised bias `name` (size `n`) on tensor `i`, step `1`. -/
def bias (name : String) (i : Nat) (n : Exp) (exact : Exp) : GOp :=
  { op := { kind := "bias", fn := "-", paramName := some name, paramFanOut := n, normKind := "-",
            inputSizes := [n], outputSize := n, outputName := name },
    inputs := [i], p := some { sigma := none, mu := some Exp.one, grown := some Exp.one },
    ctx := { assumptions, exact := some exact } }

def relu (name : String) (i : Nat) (n : Exp) : GOp :=
  { op := { kind := "act", fn := "relu", normKind := "-", inputSizes := [n], outputSize := n, outputName := name },
    inputs := [i], p := none, ctx := { assumptions, exact := some Exp.one } }

/-- Tensors: 0 the input x, then W_in, b_in, h0, W_h1, b_h1, h1, W_out, b_out. -/
def ops : List GOp :=
  [linear "W_in" 0 Exp.one (width 1) Exp.one Exp.one Exp.one,
   bias "b_in" 1 (width 1) Exp.one,
   relu "h0" 2 (width 1),
   linear "W_h1" 3 (width 1) (width 1) (width (-1/2)) (width (-1)) Exp.one,
   bias "b_h1" 4 (width 1) Exp.one,
   relu "h1" 5 (width 1),
   linear "W_out" 6 (width 1) Exp.one (width (-1)) (width (-1)) Exp.one,
   bias "b_out" 7 Exp.one (width (-1/2))]

end Mlp2

/- The behaviour dump's `attn_plain` (`tests/models.py`, `attention_block()`: one pre-norm attention block over a
    growing number of positions, width scaling d_model and the heads) with the parameterization `solve.derive_for`
    finds for Adam under the default assumptions, its attention read coherent (q, k and v of one token input meet
    across the keys: `Assumptions.init_coherent`'s averaged count) with the score-value covariance read over the lookup's rows
    (`Assumptions.across_overlaps`, P^1/2 = 1: a fixed vocabulary, P >= 1 / vocab; the logits are attend's third
    operand);
    equal to solve's evaluation where one power law, a componentwise bound where piecewise, by the differential test
    (`sweep_builtin name=attn_plain_adam`). -/
namespace Attn

def assumptions : Assumptions :=
  { updateAlignment := "sign",
    structures := [("embed", "sign"), ("ln", "sign"), ("W_q", "sign"), ("W_k", "sign"), ("W_v", "sign"),
                   ("W_o", "sign"), ("ln_f", "sign"), ("unembed", "sign")],
    activationAlignment := "aligned", gradientScale := "training",
    valueIndependence := "1", updateRanks := [],
    initCoherent := some [("attn", [(averagedCount, seq 1)])], acrossOverlaps := [("attn", Exp.one)] }

def linear (name : String) (i : Nat) (fi fo : Exp) (sigma mu : Exp) (exact : Exp) : GOp :=
  { op := { kind := "linear", fn := "-", paramName := some name, paramFanIn := fi, paramFanOut := fo,
            group := some Exp.one, positions := some Exp.one, normKind := "-", inputSizes := [fi], outputSize := fo,
            outputName := name },
    inputs := [i], p := some { sigma := some sigma, mu := some mu, grown := some mu },
    ctx := { assumptions, factor := some Exp.one, exact := some exact } }

/-- An RMS norm with a gain (init 1, step 1) over d_model. -/
def norm (name : String) (i : Nat) : GOp :=
  { op := { kind := "norm", fn := "-", paramName := some name, paramFanOut := width 1, normKind := "rms",
            over := some (width 1), inputSizes := [width 1], outputSize := width 1, outputName := name },
    inputs := [i], p := some { sigma := some Exp.one, mu := some Exp.one, grown := some Exp.one },
    ctx := { assumptions, exact := some Exp.one } }

/-- Tensors: 0 tokens, then embed, ln, W_q, W_k, W_v, scores, probs, attn, merge, W_o, res, ln_f, unembed. -/
def ops : List GOp :=
  [linear "embed" 0 Exp.one (width 1) Exp.one Exp.one Exp.one,
   norm "ln" 1,
   linear "W_q" 2 (width 1) (width 1) (width (-1/2)) (width (-1)) Exp.one,
   linear "W_k" 2 (width 1) (width 1) (width (-1/2)) (width (-1)) Exp.one,
   linear "W_v" 2 (width 1) (width 1) (width (-1/2)) (width (-1)) Exp.one,
   { op := { kind := "contract", fn := "-", normKind := "-", over := some Exp.one, keys := some (seq 1),
             queries := some (seq 1),
             inputSizes := [width 1, width 1], outputSize := width 1, outputName := "scores" },
     inputs := [3, 4], p := none, ctx := { assumptions, factor := some Exp.one, exact := some Exp.one } },
   { op := { kind := "softmax", fn := "-", normKind := "-", keys := some (seq 1), inputSizes := [width 1],
             outputSize := width 1, outputName := "probs" },
     inputs := [6], p := none, ctx := { assumptions, exact := some Exp.one } },
   { op := { kind := "attend", fn := "-", normKind := "-", keys := some (seq 1), queries := some (seq 1),
             meanCollision := some Exp.one,
             inputSizes := [width 1, width 1], outputSize := width 1, outputName := "attn" },
     inputs := [7, 5, 6], p := none, ctx := { assumptions, exact := some (seq (-1)) } },
   { op := { kind := "reshape", fn := "-", normKind := "-", inputSizes := [width 1], outputSize := width 1,
             outputName := "merge" },
     inputs := [8], p := none, ctx := { assumptions, exact := some Exp.one } },
   linear "W_o" 9 (width 1) (width 1) (width (-1/2)) (width (-1)) Exp.one,
   { op := { kind := "add", fn := "-", normKind := "-", inputSizes := [width 1, width 1], outputSize := width 1,
             outputName := "res" },
     inputs := [1, 10], p := none, ctx := { assumptions, exact := some Exp.one } },
   norm "ln_f" 11,
   linear "unembed" 12 (width 1) Exp.one (width (-1)) (width (-1)) Exp.one]

end Attn

/- The behaviour dump's `deep` (`tests/models.py`, `deep_transformer()`: a width- and depth-scaled pre-norm transformer,
   one representative layer standing for L = N^depth layers on the residual stream, QK-norm, GELU MLP, the branch
   multiplier derived) with the parameterization `solve.derive_for` finds for Adam under the default assumptions;
   checked equal to solve's evaluation by the differential test (`sweep_builtin name=deep_adam`). The stream needs
   two sweeps (its accumulated change found in the first, confirmed in the second). -/
namespace Deep

def assumptions : Assumptions :=
  { updateAlignment := "sign",
    structures := [("embed", "sign"), ("ln_attn", "sign"), ("W_q", "sign"), ("W_k", "sign"), ("W_v", "sign"),
                   ("q_norm", "sign"), ("k_norm", "sign"), ("W_o", "sign"), ("ln_mlp", "sign"), ("W_up", "sign"),
                   ("W_down", "sign"), ("ln_f", "sign"), ("unembed", "sign")],
    activationAlignment := "aligned", gradientScale := "training",
    valueIndependence := "1", updateRanks := [],
    initCoherent := some [] }

def linear (name : String) (i : Nat) (fi fo : Exp) (sigma mu : Exp) : GOp :=
  { op := { kind := "linear", fn := "-", paramName := some name, paramFanIn := fi, paramFanOut := fo,
            group := some Exp.one, positions := some Exp.one, normKind := "-", inputSizes := [fi], outputSize := fo,
            outputName := name },
    inputs := [i], p := some { sigma := some sigma, mu := some mu, grown := some mu },
    ctx := { assumptions, factor := some Exp.one, exact := some Exp.one } }

/-- An RMS norm with a gain (init 1, step 1) over `over` (the gain's size `gs`). -/
def norm (name : String) (i : Nat) (over gs : Exp) : GOp :=
  { op := { kind := "norm", fn := "-", paramName := some name, paramFanOut := gs, normKind := "rms",
            over := some over, inputSizes := [width 1], outputSize := width 1, outputName := name },
    inputs := [i], p := some { sigma := some Exp.one, mu := some Exp.one, grown := some Exp.one },
    ctx := { assumptions, exact := some Exp.one } }

/-- A pre-norm residual (stream i, branch j) over L = N^depth blocks, branch multiplier depth^-1 (derived). -/
def residual (name : String) (i j : Nat) : GOp :=
  { op := { kind := "residual", fn := "-", normKind := "-", depth := some (depth 1),
            inputSizes := [width 1, width 1], outputSize := width 1, outputName := name },
    inputs := [i, j], p := none, ctx := { assumptions, factor := some (depth (-1)), exact := some Exp.one },
    stream := some "stream" }

def plain (kind name : String) (ins : List Nat) (fn : String := "-") (over keys queries : Option Exp := none)
    (factor : Option Exp := none) : GOp :=
  { op := { kind, fn, normKind := "-", over, keys, queries, inputSizes := ins.map fun _ => width 1,
            outputSize := width 1, outputName := name },
    inputs := ins, p := none, ctx := { assumptions, factor, exact := some Exp.one } }

/-- Tensors: 0 tokens, then embed, stream, ln_attn, W_q, W_k, W_v, q_norm, k_norm, scores, probs, attn, merge, W_o,
    res_attn, ln_mlp, W_up, act, W_down, res_mlp, ln_f, unembed. -/
def ops : List GOp :=
  [linear "embed" 0 Exp.one (width 1) Exp.one Exp.one,
   { op := { kind := "stream", fn := "-", normKind := "-", depth := some (depth 1), inputSizes := [width 1],
             outputSize := width 1, outputName := "stream" },
     inputs := [1], p := none, ctx := { assumptions, exact := some Exp.one }, stream := some "stream" },
   norm "ln_attn" 2 (width 1) (width 1),
   linear "W_q" 3 (width 1) (width 1) (width (-1/2)) (width (-1)),
   linear "W_k" 3 (width 1) (width 1) (width (-1/2)) (width (-1)),
   linear "W_v" 3 (width 1) (width 1) (width (-1/2)) (width (-1)),
   norm "q_norm" 4 Exp.one Exp.one,
   norm "k_norm" 5 Exp.one Exp.one,
   plain "contract" "scores" [7, 8] (over := some Exp.one) (keys := some Exp.one) (queries := some Exp.one)
     (factor := some Exp.one),
   plain "softmax" "probs" [9] (keys := some Exp.one),
   -- attend: `inputSizes` are the op's inputs (weights, values); `inputs` adds the logits operand (`rules.operands`)
   { plain "attend" "attn" [10, 6] (keys := some Exp.one) (queries := some Exp.one) with inputs := [10, 6, 9] },
   plain "reshape" "merge" [11],
   linear "W_o" 12 (width 1) (width 1) (width (-1/2)) (width (-1)),
   residual "res_attn" 2 13,
   norm "ln_mlp" 14 (width 1) (width 1),
   linear "W_up" 15 (width 1) (width 1) (width (-1/2)) (width (-1)),
   plain "act" "act" [16] (fn := "gelu"),
   linear "W_down" 17 (width 1) (width 1) (width (-1/2)) (width (-1)),
   residual "res_mlp" 14 18,
   norm "ln_f" 19 (width 1) (width 1),
   linear "unembed" 20 (width 1) Exp.one (width (-1)) (width (-1))]

end Deep

end TensorEngine.Rules
