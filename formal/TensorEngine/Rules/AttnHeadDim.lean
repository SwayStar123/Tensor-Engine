/- The attention block of `Rules/Examples.lean` (`Attn.ops`, the behaviour dump's `attn_plain`: heads grow with width at
   a fixed head_dim) with the OTHER head structure: a fixed number of heads whose head_dim grows with width (the default
   of `tests/models.py`'s `transformer`; `attention_block(grow="head_dim")`). The parameterization is the one
   `solve.derive_for` finds for Adam under the default assumptions: the score contraction runs over head_dim (width^1)
   with the derived multiplier width^-1 (μP's 1/d attention), so the scores are width^-1/2 at init; every other op is
   `Attn.ops`'s. `tests/test_rulecheck_differential.py` checks that this graph's evaluation (`rulecheck`'s
   `sweep_builtin name=attn_head_dim_adam`) equals solve's on the derived network. Lean core only. -/
import TensorEngine.Rules.Examples

namespace TensorEngine.Rules

namespace AttnHd

open Attn (width seq assumptions)

/-- Tensors: 0 tokens, then embed, ln, W_q, W_k, W_v, scores, probs, attn, merge, W_o, res, ln_f, unembed. -/
def ops : List GOp :=
  [Attn.linear "embed" 0 Exp.one (width 1) Exp.one Exp.one Exp.one,
   Attn.norm "ln" 1,
   Attn.linear "W_q" 2 (width 1) (width 1) (width (-1/2)) (width (-1)) Exp.one,
   Attn.linear "W_k" 2 (width 1) (width 1) (width (-1/2)) (width (-1)) Exp.one,
   Attn.linear "W_v" 2 (width 1) (width 1) (width (-1/2)) (width (-1)) Exp.one,
   { op := { kind := "contract", fn := "-", normKind := "-", over := some (width 1), keys := some (seq 1),
             queries := some (seq 1),
             inputSizes := [width 1, width 1], outputSize := Exp.one, outputName := "scores" },
     inputs := [3, 4], p := none,
     ctx := { assumptions, factor := some (width (-1)), exact := some Exp.one } },
   { op := { kind := "softmax", fn := "-", normKind := "-", keys := some (seq 1), inputSizes := [Exp.one],
             outputSize := Exp.one, outputName := "probs" },
     inputs := [6], p := none, ctx := { assumptions, exact := some (width (-1/2)) } },
   -- attend: `inputSizes` are the op's inputs (weights, values); `inputs` adds the logits operand (`rules.operands`)
   { op := { kind := "attend", fn := "-", normKind := "-", keys := some (seq 1), queries := some (seq 1),
             meanCollision := some Exp.one,
             inputSizes := [Exp.one, width 1], outputSize := width 1, outputName := "attn" },
     inputs := [7, 5, 6], p := none, ctx := { assumptions, exact := some (seq (-1)) } },
   { op := { kind := "reshape", fn := "-", normKind := "-", inputSizes := [width 1], outputSize := width 1,
             outputName := "merge" },
     inputs := [8], p := none, ctx := { assumptions, exact := some Exp.one } },
   Attn.linear "W_o" 9 (width 1) (width 1) (width (-1/2)) (width (-1)) Exp.one,
   { op := { kind := "add", fn := "-", normKind := "-", inputSizes := [width 1, width 1], outputSize := width 1,
             outputName := "res" },
     inputs := [1, 10], p := none, ctx := { assumptions, exact := some Exp.one } },
   Attn.norm "ln_f" 11,
   Attn.linear "unembed" 12 (width 1) Exp.one (width (-1)) (width (-1)) Exp.one]

end AttnHd

end TensorEngine.Rules
