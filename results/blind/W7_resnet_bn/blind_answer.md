I derived the table below and checked it numerically; the width and depth checks agree with it, and the batch rule is only partly checked (a toy problem, stationary distribution only). Three choices are judgement calls: the block-closing BatchNorm gain is rescaled with depth, weight decay on BN-followed convs uses a pre-BN reading, and the batch rule moves momentum.

## (a) Derivation per parameter class

Notation: n is width, L is blocks per stage, B is batch. Hidden coordinates are Θ(1). With the head at std ∝ 1/n, the loss gradient with respect to any hidden coordinate is Θ(1/n).

**Convs followed by BatchNorm (every conv here).**
- **Init:** BN makes the function exactly independent of the conv's scale σ, so the init exponent is a gauge choice. I keep the source's σ ∝ n^(-1/2).
- **lr:** one step moves the normalised output by lr/(n·σ²) times the gradient scale at that output, for any fan-in (stem, 3x3, 1x1 alike). Setting this to Θ(1) gives lr ∝ n·σ² = n⁰.
- **Depth:** inside a repeated block the gradient carries the branch gain 1/L, so lr ∝ L keeps the block's internal features moving by Θ(1) per step. That moves the stream by Θ(1/L) per block.
- **wd:** decay does not change the output of a BN-followed conv, so criterion 5 is literally inapplicable. I read it on the pre-BN output: relative shrink per step equals relative aligned update, so lr·wd is size-independent and wd ∝ 1/lr.

**BN gains and shifts (not closing a repeated branch).**
- **lr:** the gradient per coordinate is Θ(1/n) and acts directly on the output, so lr ∝ n. Inside a repeated block (`bn1`) the gradient is 1/(nL), so lr ∝ nL.
- **wd:** wd ∝ 1/lr.
- **Init:** gains stay at 1 and shifts at 0.

**`stages.*.*.bn2.weight` and `.bias` (close the repeated branch).**
- **Init:** there is no knob, and conv2's scale is erased by BN, so this gain is the only branch multiplier. Criterion 3 forces its constant to scale as 1/L. The shift stays zero.
- **lr:** the gradient is Θ(1/n) with no 1/L factor, and the step must be Θ(1/L), so lr ∝ n/L.
- **wd:** the trained value is Θ(1/L) and the update is Θ(1/L), so wd ∝ 1/lr = L/n.

**Transition blocks, their shortcuts, and the stem.** These do not repeat, so they are ordinary Θ(1) layers with depth exponent 0. Width exponents follow the conv and BN rules above.

**`fc.weight`.**
- **Init:** std ∝ 1/n, not the source's n^(-1/2). With n^(-1/2) the features could only move by n^(-1/2) per coordinate without blowing up the logits, which is the lazy regime.
- **lr:** the gradient is Θ(1) per entry and the aligned update sums n terms, so lr ∝ 1/n.
- **wd:** wd ∝ n.

**`fc.bias`.** It acts directly on the logits, so lr, wd and init are all n⁰.

**Batch.** Steps ∝ 1/B and per-step noise variance ∝ 1/B.
- Drift and diffusion per fraction of the run are both preserved iff the effective lr, lr/(1−μ), scales as B (linear scaling). This matches the given fact that distance travelled is B-independent.
- The momentum horizon 1/(1−μ) must be a fixed fraction of the run, so 1−μ ∝ B, and therefore lr ∝ B².
- Decay per fraction of the run requires lr·wd ∝ B, so wd ∝ 1/B.
- This holds for every parameter, with no interaction with n or L.

## Numerical checks

All checks use the derived init and lr, at batch 16 with fixed data.

- **Init scales, width 16 to 256 (6 seeds):** stream rms stays at 1.07–1.08 (stage 1) and 1.28–1.30 (stage 3). Logits fall as n^(-1/2) (0.78 to 0.20), as expected with the 1/n head.
- **Init scales, depth 1/4/16:** stream rms goes 1.08, 0.84, 0.74 and levels off. Per-block stream change times L is 0.85–0.95 for L = 2 to 16.
- **One SGD step on a single tensor, width 16 to 256:** the change in the layer it feeds is flat or converging for every class:
  - stem conv: 0.67–0.76
  - block conv1: about 0.39
  - block conv2: 0.36 falling to 0.30
  - BN gains and shifts: about 0.01
  - `fc.weight`: about 7
  - `fc.bias`: about 0.08
- **1x1 shortcut conv:** this was the one suspicious row, drifting 0.136 down to 0.050 over n = 16 to 256. An extra run to n = 512 gave 0.073, 0.057, 0.049, 0.047, so it converges to a constant with a 1/√n correction. No revision needed.
- **One step on a single tensor, depth 2/4/8/16:**
  - block conv1 and bn1: internal change is constant (0.37–0.41)
  - conv2: branch output times L is constant (0.31–0.33)
  - bn2 gain and shift: change times L is constant (about 0.01 and 0.006)
- **One step on a whole class across all repeated blocks:** logit change is Θ(1) in L (0.51, 0.57, 0.66 for conv1; 0.61, 0.59, 0.63 for conv2).
- **Batch rule, noisy quadratic toy (SGD with momentum and decoupled decay, 400 replicas):** the toy had already equilibrated by the first quarter of the run, so this checks only the stationary distribution, not the transient.
  - The full rule keeps mean and sd from B = 4 to 16 (sd 0.46 to 0.47).
  - It breaks at B = 64 (sd 0.58), where 1−μ = 0.32 and lr times curvature is O(1).
  - Momentum fixed with lr ∝ B did not preserve sd (0.46, 0.38, 0.25).

## (b) Assumptions

- Head std ∝ 1/n, so hidden-coordinate gradients are Θ(1/n).
- Updates are aligned with their inputs, and all stage widths are ∝ n.
- BN batch statistics are treated at leading order in B, as given.
- The run is noise-dominated with total images fixed, as given.
- Weight decay on BN-followed convs is read on the pre-BN output. In Frobenius norm the balance differs: the update is low-rank, so its norm is smaller than the decay by about √n.
- 1−μ ∝ B is valid only while 1−μ ≤ 1 and lr times curvature stays small. Beyond that, cap μ at 0 and scale lr ∝ B.

## (c) Table

An extra key `one_minus_momentum` carries the 1−μ exponents. For `stages.*.*.bn2.weight` the `init_std` entry gives the exponents of its constant init value.

```json
{"axes": ["width", "depth", "batch"],
 "knobs": {},
 "params": {
  "conv1.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "bn1.weight": {"init_std": "const", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "bn1.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},

  "stages.0.*.conv1.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "-1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.0.*.conv2.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "-1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.0.*.bn1.weight": {"init_std": "const", "lr": {"width": "1", "depth": "1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "-1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.0.*.bn1.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "-1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.0.*.bn2.weight": {"init_std": {"width": "0", "depth": "-1", "batch": "0"}, "lr": {"width": "1", "depth": "-1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.0.*.bn2.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "-1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},

  "transitions.0.conv1.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.0.conv2.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.0.shortcut.0.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.0.bn1.weight": {"init_std": "const", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.0.bn1.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.0.bn2.weight": {"init_std": "const", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.0.bn2.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.0.shortcut.1.weight": {"init_std": "const", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.0.shortcut.1.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},

  "stages.1.*.conv1.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "-1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.1.*.conv2.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "-1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.1.*.bn1.weight": {"init_std": "const", "lr": {"width": "1", "depth": "1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "-1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.1.*.bn1.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "-1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.1.*.bn2.weight": {"init_std": {"width": "0", "depth": "-1", "batch": "0"}, "lr": {"width": "1", "depth": "-1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.1.*.bn2.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "-1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},

  "transitions.1.conv1.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.1.conv2.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.1.shortcut.0.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.1.bn1.weight": {"init_std": "const", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.1.bn1.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.1.bn2.weight": {"init_std": "const", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.1.bn2.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.1.shortcut.1.weight": {"init_std": "const", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "transitions.1.shortcut.1.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},

  "stages.2.*.conv1.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "-1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.2.*.conv2.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "-1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.2.*.bn1.weight": {"init_std": "const", "lr": {"width": "1", "depth": "1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "-1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.2.*.bn1.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "-1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.2.*.bn2.weight": {"init_std": {"width": "0", "depth": "-1", "batch": "0"}, "lr": {"width": "1", "depth": "-1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "stages.2.*.bn2.bias": {"init_std": "zero", "lr": {"width": "1", "depth": "-1", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "-1", "depth": "1", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},

  "fc.weight": {"init_std": {"width": "-1", "depth": "0", "batch": "0"}, "lr": {"width": "-1", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "1", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}},
  "fc.bias": {"init_std": {"width": "0", "depth": "0", "batch": "0"}, "lr": {"width": "0", "depth": "0", "batch": "2"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0", "batch": "-1"}, "one_minus_momentum": {"width": "0", "depth": "0", "batch": "1"}}
 },
 "open": [
  {"what": "Scale gauge of every conv (each is followed by BatchNorm, so the function is independent of its scale)", "family": "init_std width exponent a free; lr width exponent 1+2a; wd width exponent -(1+2a); depth and batch exponents unchanged. Picked a = -1/2 (the source's init), giving lr 0 and wd 0."},
  {"what": "stages.*.*.bn2.weight is constant-initialised but is the only available branch multiplier", "family": "Under a strict 'const keeps its init' reading criterion 3 cannot hold at init (stream grows like sqrt(L) per stage). Picked: constant value scaled as L^-1 (base 1 at depth 1)."},
  {"what": "Weight decay on BN-followed convs: decay does not change the layer's output, so criterion 5 is inapplicable literally", "family": "Reading used: balance on the pre-BN output, giving lr*wd size-independent (wd = 1/lr exponents). A Frobenius-norm-equilibrium reading would differ by a width factor because the update is low-rank."},
  {"what": "fc.bias init", "family": "Any width exponent <= 0 is stable and does not affect learning; picked 0 (source formula corresponds to -1/2). fc.weight may also use any exponent <= -1 including zero init; picked -1."},
  {"what": "Momentum along batch", "family": "Exact trajectory matching: 1-mu ~ B, lr ~ B^2, wd ~ B^-1 (picked). If the momentum horizon is negligible against the run: mu fixed, lr ~ B, wd ~ B^0; both have lr/(1-mu) ~ B and lr*wd ~ B. The picked rule saturates when 1-mu reaches 1."}
 ],
 "assumptions": [
  "Head std ~ 1/n so hidden-coordinate gradients are Theta(1/n); updates aligned with their inputs; all stage widths proportional to n",
  "Repeated-block branch gain Theta(1/L); transitions, stem and head are non-repeating Theta(1) layers",
  "BatchNorm batch statistics at leading order in B; gradient is the mean of B per-example gradients",
  "Noise-dominated run with total images fixed (steps ~ 1/B); distance travelled independent of B",
  "Weight decay on scale-invariant convs is balanced on the pre-BN output",
  "1-mu ~ B valid while 1-mu <= 1 and lr times curvature stays small",
  "No eps exists for this optimizer, so eps_init and eps_trained are n/a"
 ]}
```

The check scripts are in `/tmp/claude-0/-home-user/9eb8c725-1a1a-5fd2-a3b9-a16ebdc5fbac/scratchpad/` (`check.py`, `check2.py`, `check3.py`).
