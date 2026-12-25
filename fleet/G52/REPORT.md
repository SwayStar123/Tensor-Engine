F200-G52 | DONE | 11 of 13 torch.optim steps are straight-line term programs; only LBFGS (and fused Adam's found_inf skip) branch on data; 9 reader discrepancies listed

Every class but LBFGS lowers to a recurrence over ops {lerp, mul/div/sqrt/abs/sign/max/clamp/where, step-count scalars}; SparseAdam also needs a row mask. RAdam's branch and NAdam's mu_t are functions of the step count only. What blocks today's term calculus is state, not ops: `defn.term.Rec` has one zero-initialised summing state, while the steps need several states, nonzero inits, max-states and output feedback. Eps sits in five different places. Main reader discrepancies: SGD dampening is a first-step init rather than "no form"; ASGD steps with last step's lr; RAdam and SparseAdam put eps on the uncorrected root; beta^t against the engine's product of betas. Nothing was run (no torch in the VM): every claim is read from the 2.14.0 wheel's source.

# torch.optim steps as term programs (torch 2.14.0, master bbf02df)

Source: `torch/optim/*.py` from the `torch-2.14.0-cp313-manylinux_2_28_x86_64` wheel, single-tensor and
`_multi_tensor_*` bodies, `_fused_adam`, `_functional.sparse_adam`, `lbfgs.py`. Engine side: `stock_reading.py`,
`calculus.py` (`Identity`, `Momentum`, `Elementwise.moments`, `_bias_correction`), `update_norms.PostSecondMoment`,
`torch_optim.EngineOptimizer.step`, `defn/term.py` (`Rec`, `Co`).

## Op set

`g` the gradient, `θ` the weight, `t` the parameter's own step count (steps where its grad is not None), `η` lr,
`λ` weight_decay.

- State: `ema(s, x, β) = β s + (1-β) x` (torch `lerp_`, or `mul_().addcmul_()`), `acc(s, x) = s + x`,
  `runmax(s, x) = max(s, x)`, each with a declared init.
- Entrywise: `mul div sqrt abs sign neg max clamp where`.
- Step-count scalars: `bc(β,t) = 1-β^t`, products `Π_{i≤t} f(i)`, comparisons of a function of `t`.
- Masks: `rows(g)` (the coalesced index set of a sparse gradient).

Shared prelude, free in every class: `g ← -g` if maximize; `g ← g + λθ` (coupled L2, reads θ); or `θ ← θ(1-ηλ)`
before the step (decoupled).

## Programs

| class | program (after the prelude) | eps sits |
|---|---|---|
| SGD | `b₁ = g₁`; `b_t = μ b + (1-τ) g`; `u = g + μ b` (nesterov) or `b`; `θ -= η u`. μ=0: `u = g` | none |
| Adam, AdamW | `m = ema(m,g,β1)`; `v = ema(v,g²,β2)`; amsgrad: `v = v̂max = runmax(v̂max, v)`; `θ -= η (m/bc1) / (sqrt(v/bc2) + ε)` | on the corrected root |
| Adamax | `m = ema(m,g,β1)`; `u = max(β2 u, abs(g) + ε)`; `θ -= η (m/bc1) / u` | inside the running max, on abs(g); u is never below ε |
| NAdam | `μ_t = β1(1 - ½·0.96^(tψ))`; `P_t = Π_{i≤t} μ_i`; m, v as Adam; `d = sqrt(v/bc2) + ε`; `θ -= η[(1-μ_t)/(1-P_t) g + μ_{t+1}/(1-P_t μ_{t+1}) m] / d` | on the corrected root |
| RAdam | m, v as Adam; `ρ_t = ρ∞ - 2tβ2^t/bc2`, `ρ∞ = 2/(1-β2) - 1`; `θ -= η (m/bc1) · where(ρ_t > 5, r_t sqrt(bc2)/(sqrt(v) + ε), 1)` | on the uncorrected root: effective ε/sqrt(bc2) |
| Adagrad | `S = acc(S, g²)`, `S₀ = initial_accumulator_value`; `θ -= η/(1+(t-1)·lr_decay) · g/(sqrt(S) + ε)` | on the root of an undecayed sum |
| Adadelta | `v = ema(v,g²,ρ)`; `Δ = sqrt(a+ε)/sqrt(v+ε) · g`; `a = ema(a,Δ²,ρ)`; `θ -= η Δ` | inside both roots, one ε for g² and Δ² |
| RMSprop | `v = ema(v,g²,α)`; centered: `ḡ = ema(ḡ,g,α)`, `d = sqrt(v - ḡ²) + ε`, else `d = sqrt(v) + ε`; momentum: `b = μ b + g/d`, `θ -= η b`; else `θ -= η g/d` | on the uncorrected root |
| Rprop | `s = sign(g·p)`; `f = where(s>0, η⁺, where(s<0, η⁻, 1))`; `z = clamp(z·f, min, max)`, `z₀ = η`; `g = where(s<0, 0, g)`; `θ -= sign(g)·z`; `p = g` | none |
| ASGD | `θ ← θ(1 - Λ e) - e g` with `e` the stored eta; `ax += μ_s(θ - ax)`; then `e = η/(1+Ληt)^α`, `μ_s = 1/max(1, t-t0)` | none |
| SparseAdam | on `rows(g)` only: m, v as Adam; `θ -= η sqrt(bc2)/bc1 · m/(sqrt(v) + ε)`; `t` and the bc's count every step | on the uncorrected root: effective ε/sqrt(bc2) |
| LBFGS | no program: see below | none |

`r_t = sqrt((ρ_t-4)(ρ_t-2)ρ∞ / ((ρ∞-4)(ρ∞-2)ρ_t))`.

## What lowers for free, what needs a rule

- **Free** (ops and one zero-init EMA or sum): the prelude; SGD without dampening; Adam and AdamW without amsgrad;
  RMSprop plain; Adagrad's accumulator with `S₀ = 0`.
- **Step-count scalars** (a rule for `bc`, products and comparisons of functions of `t`, nothing else): Adam's bias
  corrections, NAdam's `μ_t` and `P_t`, RAdam's `ρ_t`, `r_t` and its `where`, Adagrad's `lr_decay`, ASGD's `e` and `μ_s`.
- **Nonzero or data inits** (`Rec` states start at zero): SGD's `b₁ = g₁`, Adagrad's `S₀`, NAdam's `P₀ = 1`,
  Rprop's `z₀ = η`, ASGD's `e₀ = η`, `μ_s = 1`.
- **Max states** (`Rec.memory` reads a state that sums): amsgrad's `runmax`, Adamax's decayed max.
- **Several coupled states in one recurrence**: everything with m and v; RMSprop centered (`v - ḡ²`, a difference
  under a root, non-negative only by Jensen on the same weights) and with momentum (a filter after the division).
- **Output feedback**: Adadelta (`a` reads the step it sizes) and Rprop (`z` reads its own past); both make ε or an
  absolute bound the step's scale, so lr is not the step size.
- **Row masks**: SparseAdam, Adagrad's sparse path, SGD's sparse path (linear, so masking is free there).

## Flags

- `maximize`: one `neg` on g, before the coupled L2. Free.
- `decoupled_weight_decay` (Adam, AdamW, NAdam, RAdam): `θ(1-ηλ)` before the step in place of `g + λθ`. Adamax,
  Adagrad, Adadelta, RMSprop, SGD and ASGD have coupled only; Rprop, SparseAdam and LBFGS take no weight decay.
- `amsgrad` (Adam, AdamW only): max of the uncorrected v, corrected by the current `bc2`.
- `momentum_decay` ψ (NAdam): 0 gives a constant `μ = β1/2`, not β1.
- `foreach`: the same maths in every class (checked body by body, ASGD's `θ - e(g + Λθ)` included). Adagrad and
  SGD fall back to per-tensor on sparse grads.
- `capturable`: the same maths with tensor step counts. RAdam turns its `if` into `where` (the dead branch's NaN
  is masked); Adam divides by `-step_size` inside the denominator. Rounding only.
- `differentiable`: clones for autograd; Adamax takes `amax` of a stack in place of `maximum`. Same values.
- `fused` (Adam, AdamW, SGD, Adagrad): the same maths in a kernel, with one exception: under `GradScaler` it takes
  `grad_scale` and `found_inf`, skips the step and decrements the step count when a gradient is non-finite.
- `dampening` τ (SGD): scales every gradient after the parameter's first. `nesterov` requires τ = 0.
- `centered`, `momentum` (RMSprop), `lr_decay`, `initial_accumulator_value` (Adagrad), `lambd`, `alpha`, `t0`
  (ASGD), `etas`, `step_sizes` (Rprop): in the programs above.

## Cannot be lowered

- **LBFGS**: the closure is re-evaluated inside the step; the loop count, the curvature-pair update (`ys > 1e-10`),
  five tolerance exits and the strong-Wolfe search all branch on data; one flat vector over all parameters; one
  group only.
- **Fused Adam / SGD under GradScaler**: the `found_inf` skip is a data branch. The reader cannot see it: it is an
  attribute GradScaler sets on the optimizer, not a group setting.
- Everything else is straight-line. RAdam's branch is on `ρ_t`, a function of `t` and β2 only: it rectifies from
  step 6 for β2 from 0.9 to 0.999, from step 10 at β2 = 0.7, and never for β2 ≤ 2/3 (`ρ∞ ≤ 5`). Rprop's and
  Adamax's choices are entrywise `where` and `max`, not control flow.

## How the engine reads each today

| class | today (`stock_reading`) | agrees with the source? |
|---|---|---|
| SGD | `Identity` none / heavy ball / Nesterov, coupled L2; dampening refused | yes for τ = 0; see D1 |
| Adam, AdamW | `Elementwise(amsgrad=…)`, coupled or decoupled from the group | yes; see D4, D8 |
| RMSprop | `PostSecondMoment(plain SGD, ENTRY, beta=alpha)`; centered and momentum refused | yes |
| ASGD | plain SGD with coupled L2 at lambd = 0, else refused | see D2 |
| NAdam, RAdam, Adamax, Adagrad, Adadelta, Rprop, SparseAdam, LBFGS | refused with a reason | reasons hold; see D3, D5, D6, D7 |

## Discrepancies

- **D1. SGD dampening is an init, not a missing form.** The refusal says torch "scales every gradient after the
  first by 1 - dampening, which no `Momentum` form executes". True, but the step is a scaled heavy ball plus a
  first-step term: `b_t = (1-τ)·HB_t + τ μ^(t-1) g₁`. At τ = μ it is an EMA initialised at `g₁` instead of 0, so
  `Momentum.EMA` is not torch's dampened SGD at any setting. The buffer init is keyed on "buffer is None", per
  parameter, not on the step count.
- **D2. ASGD steps with the stored eta, which lags the group lr by one step.** `eta` is state, set from `lr` at
  the first step and rewritten after each step. At lambd = 0 it equals lr only while lr is constant: under a
  scheduler every step uses the previous step's lr. It is also stored in float32. The reader's "plain SGD" holds
  for a constant lr only, and it says nothing about this.
- **D3. RAdam's and SparseAdam's eps are on the uncorrected root.** `sqrt(bc2)/(sqrt(v) + ε)` is Adam with
  ε/sqrt(bc2): about 32ε at step 1 for β2 = 0.999. The RAdam refusal calls the later steps "rectified Adam
  steps" and the SparseAdam one does not mention it; a lowering must keep the placement.
- **D4. Bias correction under a changing beta.** torch computes `1 - β^t` from the current β; the engine's
  `_bias_correction` keeps the product of the betas actually used. Equal for constant betas, different once a
  beta is changed mid-run (a beta schedule, or the engine's own beta clocks re-rendered on resume).
- **D5. RAdam's "about five" is β2-dependent.** Five un-rectified steps for β2 ≥ 0.9, nine at 0.7, and for
  β2 ≤ 2/3 every step is the degree-1 momentum step: a bias-corrected EMA of the gradient, one degree throughout (no
  `Momentum` form bias-corrects, so it still needs a form).
- **D6. SparseAdam's refusal omits the global bias correction.** A row first touched late gets `m = (1-β1) g`,
  `v = (1-β2) g²` with corrections near 1: a step of `η (1-β1)/sqrt(1-β2)`, 3.2 η at the defaults, against η for
  a row touched from step 1.
- **D7. Adagrad's refusal omits two settings.** `lr_decay` (a second step-indexed schedule) and
  `initial_accumulator_value` (a constant under the root, in units of g², a second damping beside ε).
- **D8. The fused GradScaler skip is unread.** The module docstring says `fused` changes only how the step is
  computed; with a GradScaler attached it also decides whether the step happens.
- **D9. NAdam at momentum_decay = 0** has a constant `μ = β1/2`: no step-indexed `μ_t`, and `P_t = μ^t` is an
  ordinary bias correction. The refusal's stated obstacle is absent there, but the group is still refused.

Not discrepancies, checked: the AdamW reader honours a group that sets `decoupled_weight_decay=False`; amsgrad's
max-then-correct order matches `Elementwise.moments`; the engine's decoupled decay is applied before the step as
torch's; Nesterov is `g + μ b` with `b` updated first on both sides; RMSprop is uncorrected and zero-initialised
on both sides; every class skips a parameter whose grad is None, as `EngineOptimizer.step` does.

## Also in 2.14, outside the task's list

`torch.optim.Muon` and `Adafactor` exist and are refused today (`_REFUSALS`); `_stateless.py` is new. Not read here.
