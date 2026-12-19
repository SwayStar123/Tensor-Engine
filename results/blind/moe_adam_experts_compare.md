# Blind differential — normalized MoE with AdamW

**Bottom line: no demonstrated coefficient bug.** The engine matches the hand calculation with bounded individual experts (hand B), sparse globally averaged gradients and **onset** rather than trained ε. My primary hand A demands a unit mixture at initialization, allowing each expert output to grow; that is a different optimization problem. There is a genuine coverage limitation: the router's joint maximum is not established, and routed ε is conditional on selection counts. The engine tells us both.

## Run and coordinates

Checkout `c75872cfbf3b8e52011a9d0abf264aab9b899aae`. Frozen hand file SHA-256 `30cf00a128ddd60c26981050a46248b2d78bd9914dea989b98582be20df07717` before graph inspection. No training, reference-test matching or fitting. After the hand calculation I used the public Graph patterns of `tensor_engine/model_zoo/models.py:deep_transformer` and `topk_moe`; the latter alone lacks attention and a depth stream and ties its growing axes. Actual builder, calls and logs are adjacent to this file:

```sh
cd /home/user/Tensor-Engine
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/user/venv/bin/python -B /home/user/blind/moe_adam_experts_run.py free
# sensitivity checks, sequential:
/home/user/venv/bin/python -B /home/user/blind/moe_adam_experts_run.py independent cone
```

See `moe_adam_experts_free.log` (primary) and `moe_adam_experts_details.log` (controls). All settled (`d.unsettled == ()`); a settled result can still be qualified. The primary run derives both residual factors **L⁻¹**, rather than assuming them. All three use a representative untied pre-RMSNorm transformer block, learned gains, fixed head size with growing head count, ungated ReLU two-layer experts of width ∝ n, untied fixed-vocab readout and cross-entropy, no biases. The shipped recipe uses selected **sigmoids renormalized by their sum**, not the selected softmax in the hand model. The exact logit derivative is π_e(1−sigmoid(z_e)) δ·(o_e−y) on hits; the extra factor is order one under the stated unsaturated, spread-score premise. No exponent consequence. Fixed top-1 would be a different, degenerate experiment.

* Top count a = 2 A, total N = 8 A C, so p = a/N = 1/(4 C). A is the log's `active`, C is `capacity`. This expresses separate active-count and inverse-density axes without letting a outgrow N. The symbols A/B for hand alternatives below refer to initialization choices, not these ratios.
* In `free` and `cone`, physical width ratio n/n₀ = w A, where **the log prints w as n**. The four independent graph axes are w, A, C, L. This spans the hand regime with active count growing no faster than width. E.g. the router init entry A^(-1/2) w^(-1) means √a/n, not 1/(n√a). Capacity alone changes N at fixed a. A monomial n^x a^y N^z maps to w^x A^(x+y+z) C^z, ignoring base constants.
* `cone` fixes the residual factors to L⁻¹. `independent` also fixes those factors but n/n₀ = w, allowing active count to grow even at fixed n. This last specification includes rays outside the hand regime. Details below.

## Group comparison

Use `parameterize(d, ADAM)` (multiplier-free). Tuples are **(init std, forward multiplier, LR, ε, WD)**, as powers of physical n, a, N, L; 1 = zero powers. Define r = 1/L and q = √(a/N); the table already includes q for sparse groups, with the global mean loss. No additional p is to be applied. **For the scheduled run multiply LR and WD by √(B/D), ε by B^(-1/2) and both 1−β by B/D in every row.** No init or multiplier changes. This completely specifies both tables, including all zero exponents. The hand column uses primary A unless noted.

| Group | Hand exponent tuple | Engine exponent tuple, free | Verdict | Reasoning |
|---|---|---|---|---|
| embed | (1,1,1,1/n,1) | (1,1,1,1/n,1) | Match | One-hot, unit sign step; residual adjoint 1/n. |
| ln_attn | (1,1,1,r/n,1) | (1,1,1,r/n,1) | Match | Gain per coordinate; no growing contraction. |
| W_q, W_k, W_v, W_o (each) | (1/√n,1,1/n,r/n,n) | (1/√n,1,1/n,r/n,n) | Match | Fixed head dimension, width fan-in, aligned sign step. Score scale constant. |
| ln_moe | (1,1,1,r/n,1) | (1,1,1,r/(n√a),1) | Different ε time and init | Engine's **trained** gradient equals hand. Its random expert sum is smaller initially. |
| router | (√a/n,1,1/n,qr/a,n) | (√a/n,1,1/n,qr/(a√n),n) | Init agrees on hand cone, joint max qualified; ε time differs | LLN for learned expert contrasts vs first independent dot product. |
| up | (1/√n,1,1/(n√a),qr/(n√a),n√a) | (1/√n,1,1/n,qr/(na),n) | B exact; A different stability constraint | Smaller random down projection eliminates √a amplification in up-gradient and in propagation of the up-step. WD follows LR inversely. |
| down | (√(a/n),1,1/n,qr/(na),n) | (1/√n,1,1/n,qr/(na),n) | B exact; A different stability constraint | Independent expert RMS bounded vs aggregate RMS fixed. Same direct gradient, coherent step. |
| ln_f | (1,1,1,1/n,1) | (1,1,1,1/n,1) | Match | Outside stack, back through readout. |
| head | (1,1/n,1,1/n,1) | (1/n,1,1/n,1,n) | Gauge only | Multiply hand std and LR by m=1/n, divide ε and WD by m. |
| res_attn, res_moe | r each | r each | Match | Coherent trained L-block sum, no compensating depth exponent in LR or WD at α=1. |

## Why the disagreements arise

1. **What must be bounded.** `tensor_engine/solve.py:2142` imposes an O(1) upper bound on **every** forward tensor at initialization. This includes `down` before routing. The `grouped` fan is per member; the route reports “uncorrelated selected members”, “spread routing weights”, “uncorrelated members' own changes”, and “aligned members” for grown backward contributions. At std s, down has RMS √n s and mix has RMS √(n/a) s. Thus the largest allowed s is n^(-1/2), and `d.forward` explicitly reports down = 1, mix = a^(-1/2). The residual bypass remains order one. My A used s = √(a/n), incompatible for growing a. This is **not** a gauge difference: the output of the physical expert before mixing changes. Nor does B require *all* propagation to cancel: the sign-correlated projection of D_e Δu_e along the common output adjoint is order √n s times the up preactivation change, which is already order one at B's s. Averaging cannot magnify it. This justifies 1/n LR rather than A's smaller up LR; the random-transpose up-gradient is also smaller by √a. Down's own gradient is independent of s at fixed incoming adjoint. The non-lazy and tested-use premises, declared fixed P_eff, activation alignment and depth coherence are conditional statements, not measured properties. Hand B is the like-for-like expert test. Compare the active-width matching assumption in `docs/papers/complete_mue.md` §§4.1–4.4 and the distinct joint regimes of `moe_mss.md` §6; neither paper establishes that A and B are equivalent.
2. **Adam ε is not always the trained gradient.** `solve.py:eps_readings,size_eps` sizes ordinary Adam at the minimum over readings so it does not damp onset. See “coefficient-gradient independence”, “eps below the trained gradient”, “attainment step undetermined” and the log's separate trained gradients. With B's O(1) values, the initial independent dot of n terms with δ_i ~ r/n has size r/√n. Selected-score centering leaves that power for a ≥ 2, then weight 1/a and support q give qr/(a√n). At training, nonvanishing aligned contrasts give qr/a, exactly the printed trained gradient. A's larger fresh values would instead give qr/√(an) at onset. My trained ε convention is legitimate for preserving the denominator share later, **but would suppress the first router step by n^(-1/2) under B** for fixed nonzero base ε in the asymptotic regime. It would be my error to claim it also gives maximal onset. The engine is right for its declared objective.
3. **MoE norm ε.** Under B each active expert sends order r/(na) per coordinate to the pre-norm output at init, through two independent square maps. The a contributions add in RMS, giving r/(n√a); the router path at init is at most that large (√a · √a/n · r/(a√n) = r/(n√n) for a ≲ n). There is no sparse q for the shared norm. Coherent learned contributions reach r/n. Under A the initial expert path would already reach r/n. This reconciles the other ε gap without changing the LN parameter's LR.
4. **Batch and exposure.** `Rule.exposure` is exactly `Exposure(scale=capacity^-1, constant=Fraction(1,4))` on router, up and down, 1 elsewhere. All logits are evaluated but only selected rows get a derivative. Under balanced independent hits, the globally averaged gradient's noise factor is q/√B = p/√(Bp), not 1/√(Bp). The static table already has q; the “exposed gradient in the rule's units” schedule converts the selected-token law by √p so the *additional* factor is just B^(-1/2). Both Bp and Dp change together: no extra LR, WD or slow clock exponent. The scheduled run explicitly asserts `TrainingScale.noise_dominated(..., duration_exponent=Fraction(-1,2))`, not a graph prediction of duration optimality. It states slow memory, Gaussian innovations, co-scaled ε and the onset batch-law extrapolation. Example: expert ε including batch is 1/(Ln√(aNB)), router ε is 1/(L√(naNB)); at fixed a increasing N gives −1/2 in both, not +1/2. For a∝N∝n, expert ε is n^(-2)/L and router ε n^(-3/2)/L before batch. These powers are conditional: `^` on all three reports **ε undetermined where selection counts move**, crossover unlocated because the absolute number P of eligible positions is unspecified. The balanced-exposure, every-step selection and limiting-member-tail premises may fail when P a/N is small. This is not a prediction for starved experts.

## Joint-axis sensitivity and reproduction

**No unqualified counterexample found.** A compact reproduction of the limitation is to use the builder above and inspect only the router (from `/home/user/blind`, with the same venv):

```python
from moe_adam_experts_run import build, ADAM, derive_for, parameterize, format_stated
d = derive_for(build('free'), ADAM)
r = parameterize(d, ADAM)['router']
print(r.init_std, r.eps, r.exposure)
print(format_stated(r.qualified_by))
```

* In `free`, `*` marks the router: “per-axis product kept”. The coupled crossed-fan trial failed the residual-gradient fixed point; this is **not** a claim that the returned fallback diverged. The product √a/n matches my selected-row CLT bound. Other inits are also stated held on joint rays; joint maximization of those inits was not checked.
* Pinning the very same L⁻¹ factors (`cone`) preserves the table but extends `*` to all rows. A nontrivial imposed factor adds an input-scale desideratum (`primitives/residual.py:residual`, `solve.py:2091–2105`); on the joint active/depth ray the held down init gives a shrinking mix, not unit input to that imposed scale. The solver explicitly reports infeasibility under the pins. Thus fixing a factor is not the same solver request as letting it be derived.
* `independent` returns the same physical table as `cone` **except router std 1/n**; joint coupling is reported held after the atlas work budget, in addition to the imposed-scale issue. This matters even evaluating the products on a common ray a∝n: one gives n^(-1), the other n^(-1/2). At fixed n the √a/n extrapolation eventually violates √n σ_R ≲ 1, so a plain product valid for independent growth cannot take the hand's +1/2 power of a everywhere. Combining that bound with the trained back-signal bound suggests min(n^(-1/2), √a/n) under my assumptions. On the common ray the smaller returned product is conservative, **not maximal under the hand assumptions**. The engine explicitly declines joint maximality, so this is a limitation of the qualified product, not a false claim of maximal transfer.

No repository changes. The useful follow-up would be joint router-init coverage and absolute selection-count declarations, not a blanket expert-LR correction.
