# Blind differential — ViT encoder × Lion

**Bottom line:** No coefficient bug found in the default derivation. All 22 parameter rules match the hand prediction at the engine's chosen α = 1 after converting just the classifier gauge. At imposed α = 1/2, there are two real differences: whether Q/K init may shrink with depth and what decay should preserve. Neither is a Lion sign/ε error. The latter has a practical limitation: fixed nonzero horizon decay at α = 1/2 exceeds the assumed learned-step scale on an ordinary initialized matrix. It is not a guarantee of maximal **total** per-layer movement. A one-weight reproduction is below.

## Protocol

* Checkout `/home/user/Tensor-Engine`, commit `c75872cfbf3b8e52011a9d0abf264aab9b899aae`. Before opening the implementation I wrote [the hand derivation](vit_lion_hand.md), SHA-256 `e1f1ff89234497640bc32fc4baad2f0cd950102e1d3075f6441c27bf8f7055da`. No goldens or test expectations needed.
* [Graph and driver](vit_lion_run.py). I used the repeated-stack pattern of `tensor_engine/model_zoo/models.py:deep_transformer`, not its token embedding, default RMSNorm/QK norm or token readout. Dense flattened patches of fixed size → biased patch linear + learned position table → untied depth-L stream, two pre-LayerNorm residuals (full multihead self-attention and GELU MLP) → final LayerNorm → fixed-position mean → linear head + bias → cross-entropy. LayerNorm uses gain and zero-init shift, numerical ε = 1e−5. All biases zero-init; no shared K bias (softmax null direction), no CLS parameter. The pooling input layout is declared batch × fixed sequence × model. Score multiplier free in width only, as in the shipped stack. No batch/duration scaling or decay run declared.
* Ran `derive_for(g, LION)` then `parameterize(d, LION)`, with the native core available, one process, serial. Inspected `d.stated`, `Rule.assumes`, `d.issues`, `d.unmet()` and the factors, not just the printed table. All five runs settled, 22 stepped parameters each, zero refused rules and no stability violations reported. Unmet **additional** requirements at half depth are detailed below. Raw files have diagnostics and factors at lines 1–17, rules at 18–65 and the premises after that.
* [Free, fixed head size](vit_lion_free.txt), [imposed α = 1](vit_lion_one.txt), [free, growing head size](vit_lion_grow_d.txt), [imposed α = 1/2](vit_lion_half.txt), and a post-comparison control [α = 1/2 with depth-independent init](vit_lion_half_fixed_init.txt). I compared all five fields of all 22 rows against the hand formulas in the same gauge.

## Width and free depth

Below each tuple is **(stored init std factor B, forward parameter factor A, LR η, optimizer ε, decay λ)**. Monomials encode the exponents directly, e.g. 1 = (0,0), n⁻¹ = (−1,0). **0** means identically zero at init, not exponent zero; **1** on a gain means unchanged base initialization, not a random draw of std 1. **—** means absent. Residual and score factors are separate. All **parameter** depth powers in this table are zero. The same parameter table applies to both width paths and imposed α = 1.

| Group (exact rule names) | Hand | Engine | Verdict | Reason |
|---|---|---|---|---|
| patch | (1,1,1,—,1) | (1,1,1,—,1) | Match | Dense fan-in fixed; P⁻¹ᐟ² belongs to the base constant. |
| patch_bias | (0,1,1,—,1) | (0,1,1,—,1) | Match | Single additive coordinate, outside stack. |
| pos | (1,1,1,—,1) | (1,1,1,—,1) | Match | One selected position row per patch. |
| attn_ln_gain, mlp_ln_gain | (1,1,1,—,1) | (1,1,1,—,1) | Match | Per-channel; own movement 1 before the residual factor. |
| attn_ln_shift, mlp_ln_shift | (0,1,1,—,1) | (0,1,1,—,1) | Match | No fan sum; same movement. |
| Q, K | (n⁻¹ᐟ²,1,n⁻¹,—,n) | (n⁻¹ᐟ²,1,n⁻¹,—,n) | Match | Fan-in n, independent draws, signed updates aligned with LN features. |
| V, O | (n⁻¹ᐟ²,1,n⁻¹,—,n) | (n⁻¹ᐟ²,1,n⁻¹,—,n) | Match | Fixed-token mixing; concatenated value width ∝ n. |
| Q_bias, V_bias, O_bias | (0,1,1,—,1) | (0,1,1,—,1) | Match | Coordinatewise additions, not projections. |
| up, down | (n⁻¹ᐟ²,1,n⁻¹,—,n) | (n⁻¹ᐟ²,1,n⁻¹,—,n) | Match | Both fans grow proportionally; GELU adds no size power. |
| up_bias, down_bias | (0,1,1,—,1) | (0,1,1,—,1) | Match | Broadcast over a fixed count. |
| final_ln_gain | (1,1,1,—,1) | (1,1,1,—,1) | Match | Outside the stack even at α = 1/2. |
| final_ln_shift | (0,1,1,—,1) | (0,1,1,—,1) | Match | Same; pooling over a fixed count. |
| head | (1,n⁻¹,1,—,1) | (n⁻¹,1,n⁻¹,—,n) | Gauge only | AB = Aη = n⁻¹ and ηλ = 1 on both sides. |
| head_bias | (0,1,1,—,1) | (0,1,1,—,1) | Match | Added separately, not multiplied by the hand head factor. |

| Operator | Hand | Engine, free | Verdict and reason |
|---|---|---|---|
| scores, fixed d and H ∝ n | 1 | 1 | Match: contraction size fixed. |
| scores, fixed H and d ∝ n | n⁻¹ | n⁻¹ | Match: allow coherent q·k after learning. The engine's diagnostic n⁻¹ᐟ² initial/trained ratio is expected, not a failed trained-scale requirement. |
| res_attn, res_mlp | L⁻ᵅ, preferred L⁻¹ᐟ² for nonvanishing initial fluctuations; L⁻¹ also predicted | L⁻¹ each | Different objective. Independent init writes require α ≥ 1/2, not equality. With coherent learned writes and order-one own changes, L · L⁻ᵅ ∼ 1 forces α = 1; the initial random total then falls as L⁻¹ᐟ². |

**Classifier conversion.** The default is `MultiplierFree` (`tensor_engine/parameterization.py:57,472`), not the hand Table 8-style gauge. Put θ′ = θ/n, A′ = nA. Then g′ = ng, hence the same sign including Lion momentum; η′ = η/n, λ′ = nλ gives exactly θ′ after every update. The measured exponents are thus equivalent, including decay. For *maximal* initial readout size, the hand's coherent-read argument needs correlation of the **initial** readout with feature changes, not just of the learned weights with inputs. The engine explicitly assumes this in `readout coherence, generic constants (at head)`. For example, a final-shift sign update can correlate with the initial head transpose applied to the error. This is not a claim for every constant or dataset.

## Imposed α = 1/2, fixed d

These tuples are **depth exponents only**, in the same order (B,A,η,ε,λ); **z** = zero-initialized. Width powers are exactly as above. Both residual factors are imposed L⁻¹ᐟ², scores factor 1. The main half-depth run fixes the residual multiplier only.

| Group | Hand | Engine | Verdict | Reason |
|---|---|---|---|---|
| patch, pos, final_ln_gain, head | (0,0,0,—,0) | (0,0,0,—,0) | Match | No repeated writes. |
| patch_bias, final_ln_shift, head_bias | (z,0,0,—,0) | (z,0,0,—,0) | Match | Same. |
| attn_ln_gain, mlp_ln_gain | (0,0,−½,—,0) | (0,0,−½,—,+½) | Decay objective | Step share L⁻¹ᐟ²; constant retention vs feature parity. |
| attn_ln_shift, mlp_ln_shift | (z,0,−½,—,0) | (z,0,−½,—,+½) | Decay convention | Offsets start at zero and store their steps. |
| Q, K | (0,0,−½,—,0) | (−¼,0,−¼,—,+¼) | Init/priority + decay | Engine shrinks both factors of the score product; see below. |
| Q_bias | (z,0,−½,—,0) | (z,0,−¼,—,+¼) | Same | Can move as L⁻¹ᐟ⁴ against the smaller K. |
| V, O, up, down | (0,0,−½,—,0) | (0,0,−½,—,+½) | Decay objective | Same LR and init, different preserved quantity. |
| V_bias, O_bias, up_bias, down_bias | (z,0,−½,—,0) | (z,0,−½,—,+½) | Decay convention | Same reasoning as pre-LN shifts. |

**Q/K adjudication.** At fixed d put t = L⁻¹ᐟ². My order-one q,k give Δq,Δk ∼ t, so Δscores ∼ t with a subleading quadratic term. The half run without an explicit depth-init constraint instead has q,k,Δq,Δk ∼ √t: all three product changes are of order t. This also fits the branch budget r t = 1/L. But now the *scores themselves* are of order t and softmax tends to uniform. The split between Q and K is the reported `exchange midpoint (at K, Q)`; the smaller **product** is not a gauge change. The engine reports a conflict between stability and the full non-laziness/nondegeneracy requirements, then uses its upstream-first order, not a minimum-violations solution (`assumptions.py:2737–2744`, `solve.py:_objective_segments`). It explicitly flags the vanishing score read in `d.issues` and `d.unmet()`, and states a `previous-solve fixed point` rather than proving global optimality. My choice preserves score scale but accepts small relative movements. Indeed `derive_for(g, LION, init_independent_of=("depth",))` restores order-one q,k, depth −½ for Q/K/Q_bias LR and 0 for Q/K init. The score issue disappears; non-laziness still fails. Only WD now differs on the 15 block parameters. **Differing constraints, not evidence that Lion requires quarter powers.**

**Decay adjudication.** Both sides use −ηλθ, not L2 inside sign. I matched the decayed order-one feature to the learned change t, hence ηλ ∼ t. Without a declared run, the default update-radius rule gives ηλ ∼ 1 (`calculus.py:308–327`, `parameterization.py:_rendered`, `decay_reading.py:step_shares`). For V/O/up/down and both pre-LN gains the half run states `decay box` and `decay horizon`: keep (1−ηλ) per step, **not** decay/feature-update parity. Q/K have step share 1 before pinning init, L⁻¹ᐟ² after. Zero starts have share 1: the nonzero stored offset after finite steps is only the step scale. The engine's λ then matches the offset's own scale better than my optional common affine-reference prescription; λ is unidentifiable from step one. The rules also state `decay step stationarity` and `decay equilibrium`; stationarity is not implied by Lion. Compare the hand reference `docs/papers/completep.md` §§4.1, 4.3 (hidden weight decay only, not a Lion or bias table).

### Scope caveat and smallest reproduction

For a square residual W with n⁻¹ᐟ² init, at fixed n and growing L, a generic unit-RMS x gives Wx of order one. With η ∼ 1/(n√L) a sign step on x is at most O(1/√L); nonzero default λ ∼ n√L gives decay ηλWx of order **one**. Including the residual multiplier the two are O(1/L) and Θ(1/√L), respectively. Thus the literal executed decay cannot fit the learned-step budget uniformly here. This limitation is explicitly named in `grown update operator: decay` (`assumptions.py:1247–1251`, `solve.py:_descriptor_operators`); the transform bound alone does not cover it. It is a limitation of applying the conditional guarantee, not a contradiction in the horizon exponent calculation. The changes due to shrinking independent random initial writes need not add coherently, so this does **not** establish divergence. It disappears as a depth-power gap for α = 1 or with decay off.

[One-weight diagnostic](vit_lion_min.py), no ViT components needed: dense input → repeated `x + L⁻¹ᐟ² W x` → MSE. It returns B = n⁻¹ᐟ², η = L⁻¹ᐟ² n⁻¹, λ = L¹ᐟ² n, step share L⁻¹ᐟ², no issues/refusals and the above operator and horizon premises. A useful warning would distinguish this from a verified total-step bound. No default-case bug to reproduce.

## Other premise checks and rerun

The free result states independent init/orthogonal depth writes (`depth coherence policy`), a nonvanishing cross-layer component at the tuning horizon (`trained depth coherence`, not a theorem about each step), near-identity grown maps and attainment. The rules include `sign arguments nonzero`, `tested-use noncancellation`, `declared P_eff` fixed at 1 in exponent units, and `conditionally Gaussian update coherence`: the actual sign response must be nonvanishing, not just a covariance. LN needs `bounded centred share` and an above-floor branch; attention needs the conditional contraction product law, spread and attained score changes. These are compatible with the hand regime, not all derived from it. The comparison is per axis; `inits held on joint rays` cautions against inferring joint maximality.

~~~bash
cd /home/user/blind
export PYTHONPATH=/home/user/Tensor-Engine PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c 11 /home/user/venv/bin/python -B vit_lion_run.py free one grow_d half half_fixed_init
taskset -c 11 /home/user/venv/bin/python -B vit_lion_min.py
~~~
