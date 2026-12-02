/- A parallel attention + gated-MLP block without a pre-norm (`model_zoo.models.parallel_block`: attention and a
   SwiGLU MLP reading the token embedding, their outputs summed; a norm carries no law, so `mul` after it would be
   UNKNOWN) with RoPE on q and k, multi-query attention (one kv head repeated to the query heads by `expand`), a causal
   window keymask and a LayerScale gain on the MLP's output, with the parameterization `solve.derive_for` finds for
   Adam (`sweep_builtin name=parallel_block_adam`). No init witness reaches its keymask (`AbsInt/WitnessParallel.lean`
   stops at the scores): contract on distinct q, k is open, and keymask → softmax does not compose (ragged visible
   rows). A separate file so that the proofs importing `ExamplesMore` are not rebuilt. Lean core only. -/
import TensorEngine.Rules.ExamplesMore

namespace TensorEngine.Rules

namespace Parallel

open Ex (width)

def assumptions : Assumptions :=
  { Ex.assume "sign" [("embed", "sign"), ("W_q", "sign"), ("W_k", "sign"), ("W_v", "sign"), ("W_gate", "sign"),
      ("W_up", "sign"), ("W_down", "sign"), ("layer_scale", "sign"), ("W_o", "sign"), ("ln_f", "sign"),
      ("unembed", "sign")] with
    copyCommon := some ["k_rep", "v_rep"],
    broadcastMeans := [("layer_scale", some Exp.one, true), ("ln_f", some Exp.one, true)] }

/-- A parameterless op `kind` with inputs `ins` of sizes `szs`, output size `out`, input 0 at scale `exact`. -/
def plain (kind name : String) (ins : List Nat) (szs : List Exp) (out : Exp) (exact : Exp := Exp.one)
    (fn : String := "-") (over keys queries factor : Option Exp := none) : GOp :=
  { op := { kind, fn, normKind := "-", over, keys, queries, inputSizes := szs, outputSize := out, outputName := name },
    inputs := ins, p := none, ctx := { assumptions, factor, exact := some exact } }

/-- Tensors: 0 tokens, then embed, W_q, q_rope, W_k, k_rope, k_rep, W_v, v_rep, W_gate, gate, W_up, glu, W_down,
    layer_scale, scores, window, probs, attn, merge, W_o, res_attn, res_mlp, ln_f, unembed. The kv projections have a
    fixed fan-out (one kv head of a fixed head_dim), so their derived init scale is width^-1. -/
def ops : List GOp :=
  let a := assumptions
  let ex := Ex.linear a "embed" 0 Exp.one (width 1) Exp.one Exp.one
  [{ ex with op := { ex.op with selects := true } },
   Ex.linear a "W_q" 1 (width 1) (width 1) (width (-1/2)) (width (-1)),
   plain "rope" "q_rope" [2] [width 1] (width 1) (over := some Exp.one),
   Ex.linear a "W_k" 1 (width 1) Exp.one (width (-1)) (width (-1)),
   plain "rope" "k_rope" [4] [Exp.one] Exp.one (width (-1/2)) (over := some Exp.one),
   plain "expand" "k_rep" [5] [Exp.one] (width 1) (width (-1/2)),
   Ex.linear a "W_v" 1 (width 1) Exp.one (width (-1)) (width (-1)),
   plain "expand" "v_rep" [7] [Exp.one] (width 1) (width (-1/2)),
   Ex.linear a "W_gate" 1 (width 1) (width 1) (width (-1/2)) (width (-1)),
   plain "act" "gate" [9] [width 1] (width 1) (fn := "silu"),
   Ex.linear a "W_up" 1 (width 1) (width 1) (width (-1/2)) (width (-1)),
   plain "mul" "glu" [10, 11] [width 1, width 1] (width 1),
   Ex.linear a "W_down" 12 (width 1) (width 1) (width (-1/2)) (width (-1)),
   { op := { kind := "gain", fn := "-", paramName := some "layer_scale", paramFanOut := width 1,
             normKind := "-", inputSizes := [width 1], outputSize := width 1, outputName := "layer_scale" },
     inputs := [13], p := some { sigma := some Exp.one, mu := some Exp.one, grown := some Exp.one },
     ctx := { assumptions := a, exact := some Exp.one } },
   plain "contract" "scores" [3, 6] [width 1, width 1] (width 1) (over := some Exp.one) (keys := some Exp.one)
     (queries := some Exp.one) (factor := some Exp.one),
   plain "keymask" "window" [15] [width 1] (width 1) (width (-1/2)) (keys := some Exp.one) (queries := some Exp.one),
   plain "softmax" "probs" [16] [width 1] (width 1) (width (-1/2)) (keys := some Exp.one) (queries := some Exp.one),
   -- attend: `inputSizes` are the op's inputs (weights, values); `inputs` adds the logits operand (`rules.operands`)
   { plain "attend" "attn" [17, 8] [width 1, width 1] (width 1) (keys := some Exp.one) (queries := some Exp.one) with
     inputs := [17, 8, 16] },
   plain "reshape" "merge" [18] [width 1] (width 1) (width (-1/2)),
   Ex.linear a "W_o" 19 (width 1) (width 1) (width (-1/2)) (width (-1)) (width (-1/2)),
   plain "add" "res_attn" [1, 20] [width 1, width 1] (width 1),
   plain "add" "res_mlp" [21, 14] [width 1, width 1] (width 1),
   { op := { kind := "norm", fn := "-", paramName := some "ln_f", paramFanOut := width 1,
             normKind := "rms", normUnitFixedGain := true, over := some (width 1), inputSizes := [width 1],
             outputSize := width 1,
             outputName := "ln_f" },
     inputs := [22], p := some { sigma := some Exp.one, mu := some Exp.one, grown := some Exp.one },
     ctx := { assumptions := a, exact := some Exp.one } },
   Ex.linear a "unembed" 23 (width 1) Exp.one (width (-1)) (width (-1))]

end Parallel

end TensorEngine.Rules
