/- More concrete graphs for the end-to-end corollaries (`Proofs/RuleCheck/ConcreteMuon.lean`, `ConcreteNgpt.lean`,
   `ConcreteCatNorm.lean`, `SweepSlow.lean`), in the style of `Rules/Examples.lean` (a separate file so that the
   proofs importing `Examples` are not rebuilt). Each is checked against solve by `tests/test_rulecheck_differential.py`
   (`rulecheck`'s `sweep_builtin`): the behaviour-dump graphs (`tests/models.py`) with the parameterization
   `solve.derive_for` finds under the default assumptions, and the hand-written ones (`tests/models.py`:
   `slow_stream`, `cat_norm`) with theirs. Lean core only. -/
import TensorEngine.Rules.Graph

namespace TensorEngine.Rules

/-! ### shared builders -/

namespace Ex

def width (q : Rat) : Exp := [("width", q)]
def depth (q : Rat) : Exp := [("depth", q)]
def positions (q : Rat) : Exp := [("positions", q)]

/-- The default assumptions with update structures `st` (default `ua`) and caps `ranks` (init coherence resolved: no
    weight reuse). -/
def assume (ua : String) (st : List (String × String)) (ranks : List (String × RankSetting) := []) : Assumptions :=
  { updateAlignment := ua, structures := st, updateRanks := ranks, initCoherent := some [] }

/-- A linear op `name` (fan in `fi`, fan out `fo`) reading tensor `i`: init scale `sigma`, step (and grown part)
    `mu`, multiplier 1, exact input scale `exact`. -/
def linear (a : Assumptions) (name : String) (i : Nat) (fi fo sigma mu : Exp) (exact : Exp := Exp.one) : GOp :=
  { op := { kind := "linear", fn := "-", paramName := some name, paramFanIn := fi, paramFanOut := fo,
            positions := some Exp.one, normKind := "-", inputSizes := [fi], outputSize := fo, outputName := name },
    inputs := [i], p := some { sigma := some sigma, mu := some mu, grown := some mu },
    ctx := { assumptions := a, factor := some Exp.one, exact := some exact } }

/-- A zero-initialised bias `name` (size `n`) on tensor `i`, step `1`. -/
def bias (a : Assumptions) (name : String) (i : Nat) (n : Exp) (exact : Exp := Exp.one) : GOp :=
  { op := { kind := "bias", fn := "-", paramName := some name, paramFanOut := n, normKind := "-",
            inputSizes := [n], outputSize := n, outputName := name },
    inputs := [i], p := some { sigma := none, mu := some Exp.one, grown := some Exp.one },
    ctx := { assumptions := a, exact := some exact } }

/-- An RMS norm without a gain over `n` features. -/
def normNoGain (a : Assumptions) (name : String) (i : Nat) (n : Exp) (exact : Exp := Exp.one) : GOp :=
  { op := { kind := "norm", fn := "-", normKind := "rms", over := some n, inputSizes := [n], outputSize := n,
            outputName := name },
    inputs := [i], p := none, ctx := { assumptions := a, exact := some exact } }

/-- An op without a parameter whose tensors are all of size width (`kind`, inputs `ins`). -/
def plain (a : Assumptions) (kind name : String) (ins : List Nat) (fn : String := "-")
    (over keys queries : Option Exp := none) (factor : Option Exp := none) : GOp :=
  { op := { kind, fn, normKind := "-", over, keys, queries, inputSizes := ins.map fun _ => width 1,
            outputSize := width 1, outputName := name },
    inputs := ins, p := none, ctx := { assumptions := a, factor, exact := some Exp.one } }

/-- A residual stream's start (over L = depth blocks) on tensor `i`. -/
def stream (a : Assumptions) (name : String) (i : Nat) : GOp :=
  { op := { kind := "stream", fn := "-", normKind := "-", depth := some (depth 1), inputSizes := [width 1],
            outputSize := width 1, outputName := name },
    inputs := [i], p := none, ctx := { assumptions := a, exact := some Exp.one }, stream := some name }

end Ex

open Ex

/- The behaviour dump's `mlp2_relu` (input -> [linear, zero-init bias, relu] x 2 -> linear -> zero-init bias) with
   Muon: the matrices' updates orthogonalized ("flat": all singular values equal), the biases sign-like.
   `MlpMuon.ops` is plain Muon (`calculus.MUON`, `sweep_builtin name=mlp2_relu_muon`), `MlpMuon.opsRank` the
   rank-capped one (`Chain(Orthogonal(rank=positions), "muon")`: each matrix's update has rank at most R = the
   positions per step, `update_ranks`; `name=mlp2_relu_muon_rank`). -/
namespace MlpMuon

def structures : List (String × String) :=
  [("W_in", "flat"), ("b_in", "sign"), ("W_h1", "flat"), ("b_h1", "sign"), ("W_out", "flat"), ("b_out", "sign")]

/-- The rank caps: none, or R on every matrix. -/
def ranks : Option Exp → List (String × RankSetting)
  | none => []
  | some R => [("W_in", .cap R), ("W_h1", .cap R), ("W_out", .cap R)]

/-- The network with rank cap `rk` and the hidden matrix's step `muH`. Tensors: 0 the input x, then W_in, b_in, h0,
    W_h1, b_h1, h1, W_out, b_out. -/
def net (rk : Option Exp) (muH : Exp) : List GOp :=
  let a := assume "flat" structures (ranks rk)
  [linear a "W_in" 0 Exp.one (width 1) Exp.one Exp.one,
   bias a "b_in" 1 (width 1),
   plain a "act" "h0" [2] (fn := "relu"),
   linear a "W_h1" 3 (width 1) (width 1) (width (-1/2)) muH,
   bias a "b_h1" 4 (width 1),
   plain a "act" "h1" [5] (fn := "relu"),
   linear a "W_out" 6 (width 1) Exp.one (width (-1)) (width (-1)),
   bias a "b_out" 7 Exp.one (width (-1/2))]

/-- Muon: the hidden matrix's step width^-1/2. -/
def ops : List GOp := net none (width (-1/2))

/-- Rank-capped Muon: the hidden matrix's step width^-1. -/
def opsRank : List GOp := net (some (positions 1)) (width (-1))

end MlpMuon

/- The behaviour dump's `deep_normalized_logit` (`deep_transformer(stream="normalized", logit_scale=True)`): nGPT's
   normalised residual stream (`Graph.residual(normalized=...)`: the stream kept at unit RMS, each block moving it
   towards its normalised branch output by a learned step), no pre-norms, the embedding and the branches normalised
   (RMS norm without a gain), QK-norm, a GELU MLP and a learned logit scale; one representative layer standing for
   L = N^depth layers. The parameterization `solve.derive_for` finds for nGPT's optimizer
   (`Sphere(ADAM, per="row", step="raw")`; its exact evaluation equals Adam's); `sweep_builtin name=ngpt_sphere`. -/
namespace Ngpt

def assumptions : Assumptions :=
  assume "sign" [("embed", "sign"), ("W_q", "sign"), ("W_k", "sign"), ("W_v", "sign"), ("q_norm", "sign"),
    ("k_norm", "sign"), ("W_o", "sign"), ("step_attn", "sign"), ("W_up", "sign"), ("W_down", "sign"),
    ("step_mlp", "sign"), ("unembed", "sign"), ("logit_scale", "sign")]

/-- An RMS norm with a gain (init 1, step 1) over a fixed-size head dim (QK-norm). -/
def headNorm (name : String) (i : Nat) : GOp :=
  { op := { kind := "norm", fn := "-", paramName := some name, normKind := "rms", over := some Exp.one,
            inputSizes := [width 1], outputSize := width 1, outputName := name },
    inputs := [i], p := some { sigma := some Exp.one, mu := some Exp.one, grown := some Exp.one },
    ctx := { assumptions, exact := some Exp.one } }

/-- A normalised residual (stream i, normalised branch j) over L = N^depth blocks: the learned step (its own
    parameter, size d_model, init and step depth^-1), multiplier 1. -/
def residual (name step : String) (i j : Nat) : GOp :=
  { op := { kind := "residual", fn := "-", paramName := some step, paramFanOut := width 1, normKind := "-",
            depth := some (depth 1), normalized := true, keepsForwardDirection := true,
            inputSizes := [width 1, width 1], outputSize := width 1, outputName := name },
    inputs := [i, j], p := some { sigma := some (depth (-1)), mu := some (depth (-1)), grown := some (depth (-1)) },
    ctx := { assumptions, factor := some Exp.one, exact := some Exp.one }, stream := some "stream" }

/-- `g` keeping an init-direction change out of `shared`, as Python's `keeps_forward_direction` reads it. -/
def keeps (g : GOp) : GOp := { g with op := { g.op with keepsForwardDirection := true } }

/-- Tensors: 0 tokens, then embed, embed_norm, stream, W_q, W_k, W_v, q_norm, k_norm, scores, probs, attn, merge,
    W_o, res_attn_norm, res_attn, W_up, act, W_down, res_mlp_norm, res_mlp, unembed, logit_scale. -/
def ops : List GOp :=
  let a := assumptions
  [linear a "embed" 0 Exp.one (width 1) Exp.one Exp.one,
   normNoGain a "embed_norm" 1 (width 1),
   keeps (stream a "stream" 2),
   linear a "W_q" 3 (width 1) (width 1) (width (-1/2)) (width (-1)),
   linear a "W_k" 3 (width 1) (width 1) (width (-1/2)) (width (-1)),
   linear a "W_v" 3 (width 1) (width 1) (width (-1/2)) (width (-1)),
   headNorm "q_norm" 4,
   headNorm "k_norm" 5,
   plain a "contract" "scores" [7, 8] (over := some Exp.one) (keys := some Exp.one) (queries := some Exp.one)
     (factor := some Exp.one),
   plain a "softmax" "probs" [9] (keys := some Exp.one),
   -- attend: `inputSizes` are the op's inputs (weights, values); `inputs` adds the logits operand (`rules.operands`)
   { plain a "attend" "attn" [10, 6] (keys := some Exp.one) (queries := some Exp.one) with inputs := [10, 6, 9] },
   keeps (plain a "reshape" "merge" [11]),
   linear a "W_o" 12 (width 1) (width 1) (width (-1/2)) (width (-1)),
   normNoGain a "res_attn_norm" 13 (width 1),
   residual "res_attn" "step_attn" 3 14,
   linear a "W_up" 15 (width 1) (width 1) (width (-1/2)) (width (-1)),
   plain a "act" "act" [16] (fn := "gelu"),
   linear a "W_down" 17 (width 1) (width 1) (width (-1/2)) (width (-1)),
   normNoGain a "res_mlp_norm" 18 (width 1),
   residual "res_mlp" "step_mlp" 15 19,
   linear a "unembed" 20 (width 1) Exp.one (width (-1)) (width (-1)),
   { op := { kind := "gain", fn := "-", paramName := some "logit_scale", normKind := "-", inputSizes := [Exp.one],
             outputSize := Exp.one, outputName := "logit_scale", forwardDirectionUpdate := true,
             keepsForwardDirection := true },
     inputs := [21], p := some { sigma := some Exp.one, mu := some Exp.one, grown := some Exp.one },
     ctx := { assumptions, exact := some (width (-1/2)) } }]

end Ngpt

/- A hand-written parameterization whose residual stream needs 40 sweeps, more than the model's default cap (the
   caller's cap overrides it, `evaluate_sound_cap`) (`tests/models.py`: `slow_stream`;
   `Proofs/RuleCheck/SweepSlow.lean`): the block narrows the stream (W_a: fan-in width, fan-out width^1/2,
   whose RMS-to-RMS gain on a change, width^3/4, exceeds its gain on the stream itself, width^1/2), normalises
   (capping the relative change at O(1)), widens back (W_b) and is added with the multiplier
   depth^-1. From the embedding's step width^start each sweep raises the stream's change by width^1/8 until the norm's
   cap, width^-1/8. `sweep_builtin name=slow_stream` is `ops (-5)`. -/
namespace SlowStream

/-- Tensors: 0 x, then W_e, stream, W_a, nb, W_b, res, W_out. -/
def ops (start : Rat) : List GOp :=
  let a := assume "aligned" []
  [linear a "W_e" 0 Exp.one (width 1) Exp.one (width start),
   stream a "stream" 1,
   linear a "W_a" 2 (width 1) (width (1/2)) (width (-3/2)) (width (-100)),
   normNoGain a "nb" 3 (width (1/2)) (exact := width (-1)),
   linear a "W_b" 4 (width (1/2)) (width 1) (width (-3/8)) (width (-100)),
   { op := { kind := "residual", fn := "-", normKind := "-", depth := some (depth 1),
             inputSizes := [width 1, width 1], outputSize := width 1, outputName := "res" },
     inputs := [2, 5], p := none, ctx := { assumptions := a, factor := some (depth (-1)), exact := some Exp.one },
     stream := some "stream" },
   linear a "W_out" 6 (width 1) Exp.one (width (-1)) (width (-100))]

end SlowStream

/- Two linear embeddings concatenated and normalised (RMS norm without a gain), then read out (`tests/models.py`:
   `cat_norm`): the smallest graph whose norm needs a lower bound carried through a concatenation
   (`Proofs/RuleCheck/ConcreteCatNorm.lean`), with the parameterization `solve.derive_for` finds for Adam;
   `sweep_builtin name=cat_norm_adam`. -/
namespace CatNorm

/-- Tensors: 0 x, then W_1, W_2, cat, ln, W_out. -/
def ops : List GOp :=
  let a := assume "sign" [("W_1", "sign"), ("W_2", "sign"), ("W_out", "sign")]
  [linear a "W_1" 0 Exp.one (width 1) Exp.one Exp.one,
   linear a "W_2" 0 Exp.one (width 1) Exp.one Exp.one,
   { op := { kind := "concat", fn := "-", normKind := "-", inputSizes := [width 1, width 1], outputSize := width 1,
             outputName := "cat" },
     inputs := [1, 2], p := none, ctx := { assumptions := a, exact := some Exp.one } },
   normNoGain a "ln" 3 (width 1),
   linear a "W_out" 4 (width 1) Exp.one (width (-1)) (width (-1))]

end CatNorm

end TensorEngine.Rules
