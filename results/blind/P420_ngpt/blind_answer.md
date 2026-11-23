# Scaling rules for the normalised-stream transformer (Adam, width n, depth L)

These exponents are derived by hand; I did not run a numerical check. Several exponents sit on symmetry families, listed under "open", and I picked the member that leaves the knobs untouched wherever possible.

## (a) Derivation per parameter class

Notation: n = width, L = depth, σ_P = init std of P. A weight vector along the model dimension has norm σ_P·√n, which is fixed for the whole run. Stream coordinates are Θ(1) by construction (unit RMS). An Adam step moves each entry by about lr, with signs correlated with the input it acts on.

**Residual step (`alpha_*`, `ALPHA_INIT`, `ALPHA_SCALE`).**
- A block moves the stream by α_eff·(Norm(branch) − h), which is Θ(α_eff) per coordinate. Criterion 3 therefore forces α_eff = ALPHA_INIT ∝ L⁻¹, with no width dependence.
- One step changes α_eff by lr·ALPHA_INIT/ALPHA_SCALE. Summed coherently over L blocks this must be Θ(1), so lr ∝ ALPHA_SCALE, i.e. a Θ(1) relative change.
- I keep ALPHA_SCALE fixed, so lr is (0, 0).
- Stored gradient is (INIT/SCALE)·∂L/∂h·(b − h) ~ L⁻¹·n⁻¹, so eps is (−1, −1). The stream gradient is n⁻¹, derived under the head below.
- Decay shrinks α by a relative lr·wd and the update moves it by a relative lr/SCALE, both coherent, so wd ∝ 1/ALPHA_SCALE, i.e. (0, 0).

**Head and `s_z`.**
- Logit = s_z·(w_c·h). With the row norm pinned at σ_h√n and ‖h‖ = √n, the aligned logit is s_z·σ_h·n. Stability forces SZ_eff·σ_h ∝ n⁻¹.
- I pick σ_h ∝ n⁻¹ and leave SZ_INIT unchanged (the standard μP output layer). Init logits are then ~n^(−1/2), which is allowed.
- The head update changes the logit by s_z·lr·n, so lr ∝ n⁻¹. That is a Θ(1) relative change of the row, so the renormalisation acts as an O(1) decay here.
- Head gradient is s_z·δ_c·h_i = Θ(1), so eps is (0, 0).
- The stream gradient is ∂L/∂h_i = Σ_c δ_c·s_z·w_ci ~ n⁻¹. Normalisation and residual Jacobians preserve this, so it is depth-independent.
- `s_z`: the logit change is lr·(INIT/SCALE)·σ_h·n, so lr ∝ SZ_SCALE, i.e. (0, 0). Its gradient is (INIT/SCALE)·δ·(w·h), which is Θ(1) once trained, so eps is (0, 0). wd is (0, 0).

**Embedding.**
- h₀ = Norm(e), so σ_e is a pure scale symmetry. Inputs are one-hot, so there is no alignment gain: Δh₀ ~ lr/σ_e, giving lr ∝ σ_e.
- I pick σ_e ∝ n⁰ (the μP input layer), so lr is (0, 0).
- Gradient is (∂L/∂h₀)/σ_e ~ n⁻¹, so eps is (−1, 0).
- Depth exponent is 0 because the embedding moves the whole stream directly.

**`up`.**
- This is the only block matrix whose scale is not absorbed by a norm. gelu needs Θ(1) pre-activations, so σ·√n = Θ(1) and σ ∝ n^(−1/2).
- The aligned update changes the pre-activation by lr·n, so lr ∝ n⁻¹.
- The row changes by a relative n^(−1/2), so the norm projection is asymptotically inert. The same holds for all block matrices.
- Depth: the branch must change by a relative Θ(1) per step so the block is not lazy. The stream then moves α·Θ(1) = 1/L per block and Θ(1) in total, so lr has depth exponent 0.
- Gradient is ∂L/∂g·gelu′·h. Here ∂L/∂branch ~ α·n⁻¹ = n⁻¹L⁻¹, and back-propagation through `down`ᵀ keeps it at n⁻¹L⁻¹. So eps is (−1, −1).

**`down`, `v`, `o`, `q`, `k`.**
- Each is followed (possibly through a linear map) by `unit_rms`, so σ is a scale symmetry. I pick σ ∝ n^(−1/2), which gives width-independent vector norms.
- Maximal update means the aligned change lr·fan_in equals the init output scale σ·√fan_in, so lr ∝ σ·n^(−1/2) = n⁻¹. Depth exponent is 0, as for `up`.
- Gradient is (n⁻¹L⁻¹)/(σ√n)·Θ(1) = n⁻¹L⁻¹, so eps is (−1, −1).
- For `q` and `k` this uses ∂L/∂score ~ L⁻¹ in the trained regime.

**Attention scores (`SCORE_SCALE`, `s_q`, `s_k`, `SQK_*`).**
- score = SCORE_SCALE·s_q·s_k·Σ_d q̂_d·k̂_d. The sum is ~√n at init but n/2 once queries align with keys.
- Stability forces SCORE_SCALE·SQK_eff² ∝ n⁻¹. I pick SCORE_SCALE ∝ n⁻¹ and leave SQK_* fixed (1/d attention).
- The `s_q` update changes the score by SCORE·n·lr·INIT²/SCALE, so lr ∝ SQK_SCALE, i.e. (0, 0).
- Gradient is (INIT/SCALE)·∂L/∂score·SCORE·q̂·k̂·s ~ L⁻¹·n⁻¹, so eps is (−1, −1). wd is (0, 0).

**Weight decay.** Matrices are norm-constrained, so wd is "n/a". For the vectors, both decay and update act coherently on the same coordinates, so the criterion reduces to wd·P_stored ~ 1, i.e. wd ∝ 1/X_SCALE. The criterion is unambiguous there.

## (b) Assumptions

- Adam is in its sign-like regime (eps below the gradient scale), with updates fully correlated with their inputs.
- Batch, sequence length and vocabulary are fixed, so sums over them are Θ(1).
- eps uses trained-regime gradient scales. At exact initialisation three gradients are smaller by n^(−1/2): `s_z` (because w·h ~ n^(−1/2)), and `s_q`/`s_k` and `q`/`k` (because ∂L/∂score ~ n^(−1/2)L⁻¹). They reach the stated scale after O(1) steps.
- Depth follows the stated Θ(1/L)-per-block criterion, not 1/√L.
- Renormalisation is not tangent-projected. It is O(1) for `embed` and `head`, and vanishing (relative n^(−1/2)) for the block matrices.

## (c) Answer

```json
{"axes": ["width", "depth"],
 "knobs": {
  "ALPHA_INIT": {"width": "0", "depth": "-1"},
  "ALPHA_SCALE": {"width": "0", "depth": "0"},
  "SQK_INIT": {"width": "0", "depth": "0"},
  "SQK_SCALE": {"width": "0", "depth": "0"},
  "SZ_INIT": {"width": "0", "depth": "0"},
  "SZ_SCALE": {"width": "0", "depth": "0"},
  "SCORE_SCALE": {"width": "-1", "depth": "0"}},
 "params": {
  "embed.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": "n/a"},
  "blocks.*.q.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": "n/a"},
  "blocks.*.k.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": "n/a"},
  "blocks.*.v.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": "n/a"},
  "blocks.*.o.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": "n/a"},
  "blocks.*.up.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": "n/a"},
  "blocks.*.down.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": "n/a"},
  "blocks.*.s_q": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.s_k": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.alpha_attn": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.alpha_mlp": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "head.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "0", "depth": "0"}, "wd": "n/a"},
  "s_z": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "0"}}},
 "open": [
  {"what": "Scale of matrices absorbed by a following unit_rms (q, k, v, o, down)", "family": "init_std ~ width^a (any a, per matrix), lr ~ width^(a-1/2), eps ~ width^(-3/2-a); depth exponents unchanged. Picked a = -1/2 (width-independent vector norms). up is not in the family: a = -1/2 is forced by gelu."},
  {"what": "Embedding scale (h0 = Norm(embed))", "family": "init_std ~ width^a, lr ~ width^a, eps ~ width^(-1-a). Picked a = 0; a = -1/2 (unit-norm rows) is the same function."},
  {"what": "Head scale vs logit gain", "family": "SZ_INIT ~ width^c, head init_std and lr ~ width^(-1-c), head eps ~ width^c; s_z unchanged. Picked c = 0 (no knob change); c = -1/2 gives unit-norm head rows."},
  {"what": "Attention temperature split", "family": "SCORE_SCALE * SQK_INIT^2 ~ width^-1: SQK_INIT ~ width^b, SCORE_SCALE ~ width^(-1-2b); s_q/s_k lr and wd unchanged, eps ~ width^(-1-b). Picked b = 0."},
  {"what": "Stored scale of reparameterised vectors (ALPHA_SCALE, SQK_SCALE, SZ_SCALE)", "family": "X_SCALE ~ size^s with the effective value held fixed: lr ~ size^s, eps ~ size^-s, wd ~ size^-s. Adam makes s unobservable; picked s = 0. For alpha this means ALPHA_INIT/ALPHA_SCALE ~ depth^-1 with ALPHA_INIT carrying it."},
  {"what": "eps for s_z, s_q, s_k, q, k: init vs trained gradient scale", "family": "At exact init these gradients are smaller by width^(-1/2) (head.h and dL/dscore are unaligned sums); trained-regime exponents are given. Using init scales would subtract 1/2 from their width eps exponents."},
  {"what": "Learning rate of norm-absorbed matrices above the chosen rate", "family": "For q, k, v, o, down any lr between sigma*width^(-1/2) and sigma stays bounded because of the norms and renormalisation; the lower end was chosen as the maximal rate at which the update does not swamp the init in one step."}],
 "assumptions": [
  "Adam in sign-like regime with eps below gradient scale; updates fully aligned with their inputs (worst-case alignment)",
  "Batch, sequence length, vocabulary fixed, so sums over them are Theta(1)",
  "After training, queries align with keys (score sum ~ width) and head rows align with h (logit ~ s_z * sigma_head * width)",
  "eps exponents use trained-regime gradient magnitudes",
  "Depth criterion is Theta(1/L) stream change per block with Theta(1) relative branch change per step, as stated in the task",
  "Norm reprojection is O(1) for embed/head (acts as their decay) and asymptotically negligible for block matrices (relative row change ~ width^(-1/2))",
  "Vector wd: decay and update act coherently on the same coordinates, so wd * stored value ~ 1",
  "Derivation only; not numerically verified"]}
```