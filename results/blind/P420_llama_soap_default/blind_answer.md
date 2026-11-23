I derived the exponents analytically and did not run any numerical checks, so nothing below is verified by experiment.

## Update geometry of SOAP

Under the given premises the gradient is G = Σᵢ sᵢ uᵢvᵢᵀ with rank r ≤ 64 and comparable sᵢ, and it is diagonal in (Q_L, Q_R). Adam in that basis turns each sᵢ into sᵢ/(|sᵢ|+eps) ≈ 1, so:

- **Matrix step:** ΔP ≈ −lr · Σᵢ uᵢvᵢᵀ, an orthogonalised gradient with spectral norm lr and rank Θ(1).
- **Effect on an aligned input:** if x has coordinate scale c_in, then ‖ΔP x‖ ≈ lr·c_in·√f_in, spread over f_out coordinates. The output coordinate change is lr·c_in·√(f_in/f_out).
- **lr rule:** lr = c_out·√f_out / (c_in·√f_in), where c_out is the coordinate change we want. This is the Adam mu-P rule times √(f_in·f_out).
- **eps rule:** eps tracks a singular value s ≈ ‖G‖_F/√r ≈ (δ_c·√f_out)(c_in·√f_in), where δ_c is the loss gradient per output coordinate. Equivalently s ≈ κ/lr, where κ is the loss change of one maximal step: Θ(1) for embedding, head and final norm, Θ(1/L) for anything inside a block.
- **Gains (plain Adam):** each entry moves by lr, and eps tracks |g_j| ≈ κ/(n·lr).
- **wd rule:** one step of decay moves the layer output by lr·wd·‖P x‖, and the update moves it by ‖ΔP x‖. In the trained regime these have the same scale for every tensor here, so lr·wd = Θ(1) and wd ∝ 1/lr.

## (a) Derivation per parameter class

**`tok_emb.weight`**
- Init: stream coordinates must be Θ(1), so std ∝ n⁰.
- lr: the input is one-hot (‖x‖ = 1, f_in = 64) and the update is spread over n columns, so lr ∝ n^{1/2}.
- eps: the stream gradient is n⁻¹ per coordinate, so ‖G‖_F ≈ n⁻¹·√n = n^{-1/2}.
- wd ∝ n^{-1/2}. No depth dependence.

**`lm_head.weight`**
- Init: a Θ(1) stream update is aligned with the head's rows, giving n·std in the logits, so std ∝ n⁻¹ is the largest stable choice.
- lr: c_in = 1, f_in = n, f_out = 64, so lr ∝ n^{-1/2}.
- eps: ‖δ‖ = Θ(1) and ‖x‖ = √n, so eps ∝ n^{1/2}.
- wd ∝ n^{1/2}.

**`attn.q`, `attn.k`**
- Constraint: `attn_scale` is fixed at 1/√d rather than 1/d, so aligned q and k give logit ≈ √d·c_q·c_k. That forces c_q·c_k = n^{-1/2}; the symmetric choice is c_q = c_k = n^{-1/4}.
- Init: std = n^{-1/2}·n^{-1/4} = n^{-3/4}. Logits at init are about n^{-1/2}, i.e. uniform attention, as in mu-P.
- lr: lr = c_out = n^{-1/4}. Then Δq·k/√d = Θ(1), and the bilinear term Δq·Δk/√d is also Θ(1), so attention is not linearised.
- eps: δ_c = (1/L)·n^{-1/4}/√d ≈ n^{-3/4}/L, so ‖G‖_F ≈ n^{1/4}/L.
- wd ∝ n^{1/4}. Depth exponent of lr is 0, because a Θ(1) logit change moves the block output by Θ(1/L) through `o`.

**`attn.v`, `mlp.gate`, `mlp.up`**
- Init: Θ(1) pre-activations from Θ(1) normed inputs, so std ∝ n^{-1/2}, with no depth dependence.
- lr: f_out/f_in is constant, so lr ∝ n⁰. A Θ(1) change inside the block passes through `o`/`down` (spectral norm Θ(1/L)) and moves the stream by Θ(1/L), so the depth exponent is 0 and the inner features keep learning.
- eps: δ_c = n⁻¹/L, so ‖G‖_F ≈ (n⁻¹/L)·√n·√n = 1/L.
- wd ∝ 1.

**`attn.o`, `mlp.down`**
- Init: the residual multipliers are fixed at 1, so these tensors must carry the 1/L. Std ∝ n^{-1/2}·L⁻¹.
- lr: the output coordinate change equals lr (up to a constant), and it must be Θ(1/L), so lr ∝ L⁻¹.
- eps: δ_c = n⁻¹ (stream gradient, depth-independent) and the input is Θ(1), so ‖G‖_F = Θ(1) and eps ∝ n⁰L⁰.
- wd ∝ L.

**Block gains (`attn_norm`, `mlp_norm`)**
- Init is the constant 1.
- lr: an Adam step of lr changes the normed output by lr per coordinate, so lr ∝ 1. As for the inner weights, the block output then moves by 1/L.
- eps: g_j ≈ (1/L)/n, so eps ∝ n⁻¹L⁻¹.
- wd ∝ 1.

**`final_norm.weight`**
- Same as the block gains but with κ = 1: lr ∝ 1, eps ∝ n⁻¹ with depth 0, wd ∝ 1.

## (b) Assumptions

1. The SOAP step equals lr times the orthogonalised gradient, with rank r = Θ(1). This uses the given flat-spectrum and diagonal premises, with eps well below the singular values.
2. The base width 32 has r = 32 while larger widths have r = 64. I treat this as a constant factor, not an exponent.
3. Worst-case alignment holds: inputs lie in the update's row space, backward signals are dense in the output space, and trained q aligns with k.
4. eps and wd are sized in the trained (aligned) regime.
5. Block branches are Θ(1/L) at init, as criterion 3 states (not 1/√L), so the init sum over blocks is about L^{-1/2} and the stream is dominated by the embedding.
6. Hidden coordinates are Θ(1), which pins the stream scale and the v-output and gate/up pre-activation scales.
7. Weight decay reading: `P x` is the trained-regime layer output, which gives wd ∝ 1/lr for every tensor. For gains, "layer output" is g⊙x̂.

## (c) Answer

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "tok_emb.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "1/2", "depth": "0"}, "eps": {"width": "-1/2", "depth": "0"}, "wd": {"width": "-1/2", "depth": "0"}},
  "blocks.*.attn_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.q.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-1/4", "depth": "0"}, "eps": {"width": "1/4", "depth": "-1"}, "wd": {"width": "1/4", "depth": "0"}},
  "blocks.*.attn.k.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-1/4", "depth": "0"}, "eps": {"width": "1/4", "depth": "-1"}, "wd": {"width": "1/4", "depth": "0"}},
  "blocks.*.attn.v.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.o.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "0", "depth": "-1"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "blocks.*.mlp_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.gate.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.up.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.down.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "0", "depth": "-1"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "final_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "lm_head.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps": {"width": "1/2", "depth": "0"}, "wd": {"width": "1/2", "depth": "0"}}
 },
 "open": [
  {"what": "Query/key scale split under the fixed 1/sqrt(head_dim) attention scale: only the product c_q*c_k = n^(-1/2) is fixed.",
   "family": "q out-coords n^(-a), k out-coords n^(-(1/2-a)), a in [0,1/2]: init_std width -(1/2+a) and -(1-a); lr width -a and -(1/2-a); eps width +a and +(1/2-a); wd width +a and +(1/2-a). Picked symmetric a = 1/4."},
  {"what": "q/k init std may be smaller than n^(-3/4) (down to zero for one of them) since init logits vanish anyway; n^(-3/4) is the largest init consistent with trained q.k alignment.",
   "family": "init_std width exponent <= -3/4 for q,k; lr/eps/wd unchanged. Picked -3/4 (init at the scale the updates produce)."},
  {"what": "Alternative reading for q/k: keep q,k coordinates Theta(1) at init (init_std width -1/2, logits O(1) at init) and cap updates at lr width -1/2. Logits still move Theta(1) per step but the bilinear term dq.dk/sqrt(d) vanishes (attention linearised in q,k), so I rejected it as not maximal-update.",
   "family": "init_std -1/2, lr -1/2, eps +1/2, wd +1/2 (width) for q,k under that reading."},
  {"what": "q/k eps at init vs trained: at init dL/dlogit is n^(-1/2) smaller than in the aligned regime (values not yet aligned with the backward signal), so the q/k gradient singular value is n^(-1/4)/L at init and n^(1/4)/L once aligned.",
   "family": "eps width exponent for q,k in [-1/4, 1/4]; picked 1/4 (trained/aligned regime, consistent with kappa/lr)."},
  {"what": "lm_head init may be smaller than n^(-1) (e.g. zero); n^(-1) is the largest stable value.",
   "family": "init_std width exponent <= -1; picked -1."},
  {"what": "Exact v<->o rescaling symmetry of the attention branch (v -> c v, o -> o/c with lr and eps co-scaled); the analogous gate/up/down split is not exact because of SiLU.",
   "family": "v: init n^(-1/2) L^(-b), lr L^(-b), eps L^(-1+b), wd L^(b); o: init n^(-1/2) L^(-1+b), lr L^(-1+b), eps L^(-b), wd L^(1-b). Picked b = 0 so v outputs stay Theta(1) and are not collapsed in depth."},
  {"what": "Global residual-stream scale: with pre-norm everywhere and a final norm, the function is invariant (up to NORM_EPS) to scaling the stream by n^s.",
   "family": "tok_emb init n^s, lr n^(1/2+s), eps n^(-1/2-s), wd n^(-1/2-s); o/down init n^(-1/2+s), lr n^s, eps n^(-s), wd n^(-s). Picked s = 0 (hidden coordinates Theta(1))."},
  {"what": "Weight decay criterion for lm_head and q/k: the init-time layer output is smaller than the trained one (logits n^(-1/2) at init), so decay-vs-update balance differs at init.",
   "family": "Used the trained-regime output scale, giving wd = 1/lr scaling for all tensors."}
 ],
 "assumptions": [
  "SOAP step = lr times the orthogonalised gradient (unit singular values on the gradient's r = Theta(1) singular directions), from the given flat-spectrum and diagonal-in-eigenbasis premises with eps below the singular values.",
  "Rank r = min(64, fans) is treated as Theta(1); the 32 -> 64 change from base width 32 is a constant factor.",
  "Worst-case alignment: inputs lie in the update's row space, backward signals are dense in output space, trained queries align with keys, stream updates align with lm_head rows.",
  "lr rule: lr = c_out*sqrt(f_out)/(c_in*sqrt(f_in)); gains (Adam) move by lr per entry.",
  "eps tracks the gradient singular value ~ kappa/lr (matrices) or gradient entry ~ kappa/(n*lr) (gains), with kappa = 1 for embedding/head/final norm and 1/L for block parameters, in the trained regime.",
  "Block branches are Theta(1/L) at init and per step (criterion 3), carried by attn.o and mlp.down since residual multipliers are fixed at 1.",
  "Hidden coordinates Theta(1) fixes stream scale, value outputs and gate/up pre-activations; q/k outputs are necessarily n^(-1/4) because attn_scale is fixed at 1/sqrt(head_dim).",
  "wd criterion read as lr*wd*|P x| ~ |dP x| with P x the trained-regime layer output, giving wd proportional to 1/lr.",
  "Derivation only; no numerical experiments were run."
 ]}
```
