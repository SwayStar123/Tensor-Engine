**Status:** this is a pen-and-paper derivation; I did not run any numerical checks.

Throughout, Adam is treated as a sign-like optimizer: one step moves every entry of P by about `lr`, and aligned sums over fan-in add linearly. Width is n, depth is L.

## (a) Derivation per parameter class

**Tied embedding / head (`embed.weight`) and `head_multiplier` m**
- Input side: the stream is `sqrt(n)·E`, so Θ(1) coordinates need σ_E ∝ n^-1/2. One step moves the stream by `sqrt(n)·lr`, so lr ∝ n^-1/2.
- Output side: the final normed state h has Θ(1) coordinates and is correlated with E through the tie and the residual path. The logit is `m·Σ_i E_vi h_i`, which is `m·n·n^-1/2` when aligned, so m ∝ n^-1/2.
- One step changes a logit by `m·n·lr = sqrt(n)·lr`, again giving lr ∝ n^-1/2. The two roles agree.
- Gradient: the head side gives `m·δ·h` ~ n^-1/2; the input side gives `sqrt(n)·dL/dx` with dL/dx ~ 1/n, also n^-1/2. So eps ∝ n^-1/2.
- No depth dependence.

**Block-interior "hidden" weights (`v_proj`, `gate_proj`, `up_proj`)**
- Inputs are RMS-normed with Θ(1) coordinates and fan-in n, so σ ∝ n^-1/2.
- An aligned update changes the output by `lr·n`, so lr ∝ n^-1.
- Depth exponent is 0 for both, so features inside the block keep moving by Θ(1) per step and no block goes lazy.
- Gradient is `dL/d(pre-activation) · input`. Back-propagating through an output projection of scale 1/L gives 1/(nL), so eps ∝ n^-1 L^-1.

**Query / key (`q_proj`, `k_proj`)**
- The attention scale is fixed at d^-1/2 with d = n/2. Once q and k align, the score is `d·q_c·k_c/sqrt(d)`, so stability forces q_c·k_c ~ n^-1/2.
- The symmetric split is q_c = k_c = n^-1/4, giving σ ∝ n^-1/2 · n^-1/4 = n^-3/4.
- At init the scores are ~ n^-1/2, so attention starts uniform, which is allowed.
- Maximal update needs Δq_c ~ n^-1/4 = `lr·n`, so lr ∝ n^-5/4. Then Δscore = `sqrt(d)·Δq_c·k_c` = Θ(1).
- Gradient: dL/dscore ~ 1/L once `o_proj` has aligned with the values. Then dL/dq_c ~ `(1/L)·k_c/sqrt(d)` ~ n^-3/4 L^-1, times a Θ(1) input. So eps ∝ n^-3/4 L^-1.

**Residual-writing weights (`o_proj`, `down_proj`)**
- Each block must write Θ(1/L) into the stream and there is no branch multiplier, so the 1/L goes in the weight: σ ∝ n^-1/2 L^-1.
- One step changes the block output by `lr·n`, which must be Θ(1/L), so lr ∝ n^-1 L^-1.
- Gradient is `dL/dx (1/n) · Θ(1) input`, so eps ∝ n^-1 with no depth dependence.

**RMSNorm gains (`1 + weight`, zero init)**
- An Adam step of size lr changes every normed coordinate by a relative lr. That is a Θ(1) aligned change in what the next layer reads, so lr ∝ n^0 L^0.
- Block norms: the gradient is `dL/d(normed input) · Θ(1)` ~ 1/(nL) through both the v path and the q/k path, so eps ∝ n^-1 L^-1.
- Final norm: the gradient is `m·E·δ` ~ 1/n, so eps ∝ n^-1 with no depth dependence.

**Weight decay**
- By maximal update, one gradient step changes the layer output by Θ(its own scale).
- One decay step changes it by `lr·wd·(P·input)`, which is `lr·wd` times that same scale.
- So `lr·wd` must be size-independent, giving wd ∝ 1/lr for every tensor.
- For gains the decayed quantity is the deviation `weight` (decay pulls the gain toward 1), which is Θ(1) after training, so wd ∝ n^0 L^0. At init the decay is exactly zero.

## (b) Assumptions

- Adam is in its sign-like regime (eps a fixed fraction of the gradient scale), so per-entry update ≈ lr.
- Worst-case alignment: updates align with their inputs, q with k, head with final features, and `o_proj`/`down_proj` with the features they read.
- eps tracks the gradient scale in the trained (aligned) regime, reached from step 2 onward. For q/k the very first step's gradient is smaller by n^-1/2 (dL/dscore is ~ n^-1/2 L^-1 before `o_proj` aligns), so that one step is damped.
- "Hidden coordinates Θ(1)" is applied to the residual stream and to v / gate / up pre-activations. Query and key coordinates necessarily shrink as n^-1/4 because the d^-1/2 attention scale is fixed.
- The depth target is the one stated: Θ(1/L) per block with interior learning rates independent of L. At init the summed block contributions are ~ L^-1/2, which vanishes but is allowed.
- Constants such as the MLP's 4n fan-in, heads = 2, and the soft caps are absorbed in base constants. Both tanh caps stay in their linear range.

## (c) Answer

```json
{"axes": ["width", "depth"],
 "knobs": {"head_multiplier": {"width": "-1/2", "depth": "0"}},
 "params": {
  "embed.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps": {"width": "-1/2", "depth": "0"}, "wd": {"width": "1/2", "depth": "0"}},
  "blocks.*.input_layernorm.weight": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.q_proj.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-5/4", "depth": "0"}, "eps": {"width": "-3/4", "depth": "-1"}, "wd": {"width": "5/4", "depth": "0"}},
  "blocks.*.attn.k_proj.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-5/4", "depth": "0"}, "eps": {"width": "-3/4", "depth": "-1"}, "wd": {"width": "5/4", "depth": "0"}},
  "blocks.*.attn.v_proj.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.attn.o_proj.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "blocks.*.pre_feedforward_layernorm.weight": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.gate_proj.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mlp.up_proj.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mlp.down_proj.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "norm.weight": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}}
 },
 "open": [
  {"what": "Split of the n^-1/2 score suppression between queries and keys (the attention scale d^-1/2 is fixed, so q_c*k_c ~ n^-1/2 is forced, but not each factor).", "family": "q_proj: init n^(-1/2-a), lr n^(-1-a), eps n^(-1+a) L^-1, wd n^(1+a); k_proj: same with a -> 1/2-a; 0<=a<=1/2. Picked the symmetric a=1/4."},
  {"what": "Overall residual-stream scale: every reader is RMS-normed, so the stream scale n^c is a symmetry.", "family": "embed init and lr n^(-1/2+c), embed wd n^(1/2-c), head_multiplier n^(-1/2-c), o_proj/down_proj init and lr times n^c (their wd times n^-c); eps of embed unchanged (n^-1/2), eps of all block weights and gains times n^-c. Picked c=0 so stream coordinates are Theta(1)."},
  {"what": "Depth exponent of o_proj/down_proj init: the lr exponent -1 is fixed by criterion 3, but init only needs the summed init contribution to be O(1).", "family": "init depth exponent anywhere <= -1/2 (or zero init) is stable; picked -1 so each block writes Theta(1/L) at init and init matches the scale of the trained weights (keeps lr/init and the wd balance depth-independent)."},
  {"what": "eps for q_proj/k_proj depends on whether the init or trained gradient scale is used (dL/dscore is n^-1/2 L^-1 at the first step, L^-1 once o_proj aligns with the values).", "family": "eps width exponent -3/4 (trained, picked) or -5/4 (first step only); depth -1 either way."},
  {"what": "Weight decay on RMSNorm gains: the parameter is the deviation from gain 1 and is exactly zero at init, so decay has no effect then and pulls toward gain 1 rather than 0.", "family": "Reading used: weight is Theta(1) after training, so lr*wd = Theta(1), wd exponents 0/0."}
 ],
 "assumptions": [
  "Adam in sign-like regime: per-entry update ~ lr; eps a fixed fraction of the gradient scale",
  "Worst-case alignment: updates align with inputs, queries with keys, head with final features, residual-writing weights with the features they read",
  "eps set from the trained (aligned) gradient scale, which holds from step 2 on",
  "Residual stream and v/gate/up pre-activations Theta(1); q/k coordinates necessarily n^-1/4 because the d^-1/2 attention scale is fixed",
  "Each block writes Theta(1/L) with depth-independent interior learning rates; summed init contribution L^-1/2 is allowed to vanish",
  "Weight decay criterion reduces to lr*wd size-independent because one maximal update moves a layer output by its own scale",
  "Fixed constants (4n MLP fan-in, heads=2, soft caps, batch, sequence, vocab) absorbed into base constants; tanh caps in linear range",
  "Derivation only; not checked numerically"
 ]}
```