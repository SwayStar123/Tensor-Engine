I've derived the full table and checked it numerically; the JSON is at the end. The coordinate scales and per-step updates match the derivation. The two choices that need your attention are B_proj/C_proj init and head init, and the "trained" epsilon cells are derived rather than measured.

## (a) Derivation per parameter class

**Signals.** Every hidden coordinate is Θ(1): the stream h, the normed input u, z, x, B, C, y and the gated-norm output a. AdamW's step has entries of size about lr whatever the gradient's size, so lr follows from fan-in: a step whose entries all move together shifts an output coordinate by lr × fan_in × |input|. Weight decay with lr·wd held fixed removes a fixed fraction of P each step, so every wd exponent is minus the lr exponent.

**Depth.** The gated RMSNorm output a is Θ(1) whatever the scale of y, and its gain must stay at 1. So the only way a block can add Θ(1/L) to the stream is through out_proj: init std n^-1/2·L^-1 and lr 1/(nL). With that, a Θ(1) change of any inner feature also moves the stream by Θ(1/L). So the inner parameters keep lr Θ(1) in L, keep learning features, and the L blocks together move the function by Θ(1) per step.

**Gradient scales (for eps).**
- At the stream: dh ~ 1/n, because the head weights are ~1/n.
- Inside a block: da = W_outᵀdh ~ 1/(nL), at init and after training (out_proj's largest singular value is Θ(1/L)). So every in-block gradient is ~1/(nL).
- B and C are the exception. Their gradient sums over all 2n channels: a random sum at init (n^-1/2/L), an aligned sum after training (1/L).
- dt_bias, dt_proj and A_log sum over only the 16 channels of a head, so they stay ~1/(nL).

| Class | init std | lr | eps_init / eps_trained | wd |
|---|---|---|---|---|
| encoder.weight (fan-in 3), encoder.bias | n⁰ / zero | n⁰ | n⁻¹ | n⁰ |
| z_proj, x_proj, dt_proj (n → ∝n or H) | n^-1/2 | n⁻¹ | n⁻¹L⁻¹ | n⁺¹ |
| B_proj, C_proj (n → 8) | n^-1/2 | n⁻¹ | n^-1/2·L⁻¹ / L⁻¹ | n⁺¹ |
| conv_x (fan-in 4, per channel) | n⁰ | n⁰ | n⁻¹L⁻¹ | n⁰ |
| conv_B, conv_C (8 × 4) | n⁰ | n⁰ | n^-1/2·L⁻¹ / L⁻¹ | n⁰ |
| dt_bias, A_log, D, both RMSNorm gains in the block | fixed distribution or const | n⁰ | n⁻¹L⁻¹ | n⁰ |
| out_proj | n^-1/2·L⁻¹ | n⁻¹L⁻¹ | n⁻¹ | n·L |
| norm_f.weight | const | n⁰ | n⁻¹ | n⁰ |
| head.weight (n → 2) | n⁻¹ | n⁻¹ | n⁰ | n⁺¹ |
| head.bias | zero | n⁰ | n⁰ | n⁰ |

Why each class gets that row:
- **Gains, D, dt_bias, A_log:** a step of size lr changes the value they act on by Θ(lr).
- **norm_f.weight:** its gradient is W_headᵀdy ~ 1/n.
- **head.weight:** it is a µP readout layer. With Adam, an n^-1/2 init lets the upstream updates line up with the head's rows and the output grows like √n, so the init has to be 1/n.

## Numerical checks
- **Init scales** at widths 64/256/1024 (L=2) and depths 1/4/16 (n=128): z, x and y stay flat around 1 and 0.55. The block output scales as 1/L (0.96, 0.26, 0.06) and h_L stays ~1. The model output shrinks as n^-1/2, as the 1/n head init predicts.
- **One sign-step per parameter class, alone,** at the same sizes:
  - The step's effect on the layer it feeds stays flat in width: projections ≈0.15, conv_x ≈0.012, D and mixer.norm ≈0.005, out_proj ≈0.05.
  - Every block parameter's effect on the stream scales as 1/L.
  - out_proj's effect on its block output scales as 1/L (0.12, 0.03, 0.007).
  - The head's step effect drifts down slightly, from 0.11 to 0.07 between widths 64 and 1024.
- **Gradient RMS at init,** averaged over 6 seeds:
  - Width exponents: about -1.1 for the n⁻¹ group, -0.5 to -0.65 for B/C and their convs, ≈0 for the head, -1.1 for out_proj and norm_f.
  - Depth exponents (L=4→16): about -1 for in-block parameters and ≈0 for out_proj and the encoder.
  - The noisy ones are A_log (width -0.73) and dt_bias/A_log/B/C in depth.
- **B/C init n^-1/2 vs n⁻¹,** testing whether a pre-norm-gain step blows B up, at init and after 30 Adam steps, n up to 2048:
  - With n^-1/2 there was no blow-up: ΔB stayed flat at about 0.01–0.014. The share of the B/C path in the input gradient did grow, from 0.06 to 0.3.
  - With n⁻¹, B starts at ~n^-1/2, which is a collapse.

  I kept n^-1/2 (see below).

The eps_trained cells come from the derivation, not a measurement. With 16 positions per step the larger models fit the data within about 30 steps and the gradients vanish, so that regime couldn't be measured cleanly.

## (b) Decisions and assumptions
- **B_proj/C_proj init: I chose n^-1/2.** It is the only choice that keeps B and C Θ(1) at init, as criterion 1 asks.
  - The catch: standard µP theory treats any n → fixed matrix as a readout layer and requires 1/n. Under the worst-case alignment assumption, the n^-1/2 init lets the B/C gradient path (~n^-1/2/L per block) dominate the stream gradient after training. Then updates to the encoder and the norm gains could move B by √n.
  - I didn't see that up to n=2048, but the B/C share of the input gradient was rising. If you weight post-training stability over the at-init requirement, use n⁻¹. Then eps_init becomes n⁻¹L⁻¹ for B_proj/C_proj and n^-3/2·L⁻¹ for conv_B/conv_C weights.
  - The eps_trained cells for the stream and the parameters upstream of B ignore that B/C path.
- **head.weight init is n⁻¹, not the source's n^-1/2.** At init the output is O(1) and goes to 0 as n grows, which criterion 1 allows for outputs.
- **wd rule.** In the trained regime the update and the decay both move a layer's output in proportion to that output, so lr·wd is held fixed. For biases and other zero- or const-initialised vectors the decay pulls toward 0, which matters for dt_bias, A_log and D; I applied the same rule to them anyway.
- **"First steps" for eps_init** means the gradient at initialisation, with the dt distribution of the init (0.001–0.1).

## (c) Table

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "encoder.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "encoder.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.z_proj.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mixer.x_proj.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mixer.B_proj.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "-1/2", "depth": "-1"}, "eps_trained": {"width": "0", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mixer.C_proj.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "-1/2", "depth": "-1"}, "eps_trained": {"width": "0", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mixer.dt_proj.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mixer.conv_x.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.conv_x.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.conv_B.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1/2", "depth": "-1"}, "eps_trained": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.conv_B.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1/2", "depth": "-1"}, "eps_trained": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.conv_C.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1/2", "depth": "-1"}, "eps_trained": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.conv_C.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1/2", "depth": "-1"}, "eps_trained": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.dt_bias": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.A_log": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.D": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.out_proj.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "norm_f.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "head.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "0", "depth": "0"}, "eps_trained": {"width": "0", "depth": "0"}, "wd": {"width": "1", "depth": "0"}},
  "head.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "0"}, "eps_trained": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "0"}}
 },
 "open": [
  {"what": "B_proj / C_proj init std (n -> fixed 8 map)", "family": "width exponent in [-1, -1/2]: -1/2 keeps B,C Theta(1) at init (criterion 1) but under worst-case backward alignment lets the B/C path dominate the stream gradient (n^-1/2) after training; -1 (muP readout) avoids that but B,C start at n^-1/2 (then eps_init: B/C_proj -1, conv_B/C.weight -3/2, depth -1). Picked -1/2."},
  {"what": "head.weight init std", "family": "width exponent <= -1 (zero init also allowed); -1/2 keeps outputs O(1) at init but lets aligned Adam updates of hidden features move the output by sqrt(n). Picked -1."},
  {"what": "wd for zero/const-init vectors (biases, gains, D, A_log, dt_bias)", "family": "criterion 5 read as decay of the parameter value relative to its Theta(1) trained value; decay pulls toward 0, not toward init; exponent 0 = -lr exponent"}
 ],
 "assumptions": [
  "AdamW update entries are Theta(lr) independent of gradient scale (eps negligible); fan-in sums are fully aligned after training",
  "The 1/L block scale can only enter through out_proj (gated RMSNorm output is scale-invariant and its gain keeps init 1), so in-block parameters keep depth-independent lr and learn features (CompleteP-like, alpha=1)",
  "Stream gradient dh ~ 1/n, in-block gradient ~ 1/(nL); B/C gradients sum over 2n channels: random (n^-1/2) at init, aligned (1) when trained; per-head dt/A gradients sum over 16 channels only",
  "eps_trained for the stream-side parameters ignores the B/C backward path into the stream (see open item)",
  "wd chosen so lr*wd is size-independent: in the trained regime the gradient update and the decay both move a layer's output in proportion to its current size",
  "eps_init measured at the initialisation gradient with dt drawn from the init distribution",
  "dt_bias init is a fixed-distribution O(1) random draw, so its std exponent is 0"
 ]}
```

The check scripts are in `/tmp/claude-0/-home-user/772fbe70-8e63-5073-b633-dd4475cf625f/scratchpad/`: `check.py`, `g2.py`, `bc.py`, `bc2.py` and `bc3.py`.
