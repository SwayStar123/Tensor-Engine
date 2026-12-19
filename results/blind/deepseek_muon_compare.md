# Blind differential — DeepSeek-style MoE × Muon

**Result.** No unexplained init, multiplier, LR or WD discrepancy for the requested MoE. There is a concrete **MLA onset-ε miss** when a shared positional key is concatenated with a nonshared key. The engine's equal-slice approximation is false for that graph; the same computation expressed as two dot products gives the correct exponent. I classify this as an engineering limitation with a wrong coefficient for the application, not a counterexample to the calculus *under its stated premises*. It is not a router bug. The V4 replica does not use this MLA layout and has separate range restrictions.


## Protocol

- Checkout `c75872cfbf3b8e52011a9d0abf264aab9b899aae`. Read CLAUDE first. Hand file SHA-256 `15e4afd96ba9088f38969ee8a336347ce950ca7f0901e174c99f40b5cddb8d51` before builder inspection and unchanged since. No goldens, test expectations or training data used. Code, logs, full `format_stated(d.stated)` and per-rule premise lists are in [deepseek_muon_repro/](deepseek_muon_repro/).
- The shipped full-family example is in **experiments/models/deepseek.py**, not the library model zoo. V4 uses compressed MQA, not classical decoupled MLA. I therefore ran (i) the exact shipped MoE inside an MLA stack matching the blind model, and (ii) the registered reduced V4 architecture itself, `DeepSeekV4(...,hca_moe=False)`: one CSA, MoE, HCA per repeated unit (experiments/models/frontier.py, REDUCED). No V4.1 encoder/decoder or headwise variant. V4-only predictions, necessarily after reading its architecture, were noted separately before inspecting coefficients ([supplement](deepseek_muon_repro/v4_supplement.md)); they are **not** presented as blind predictions.
- `trace` at width 64→128 (third width checked by the tracer), depth 1→2, 8×64 tokens, 256 classes, cross-entropy, one example batch shape fixed for transfer. Checked the trace against torch on MLA and the small counterexample. Skipped the optional torch conformance pass on the much larger V4 trace to limit work. Both main calls to `derive_for` settled with empty issues and unresolved lists. No inference of unconditional validity from those lists. `parameterize` uses default MultiplierFree. Symbolic coefficients only, no fitting.
- **Split matters.** Stock `MUON` selects `Orthogonal` on graph matrices and `Elementwise` on vectors (tensor_engine/calculus.py:2474–2475,3474–3479,3601). A traced `nn.Embedding` here is a **matrix** (frontend.py:6436–6447; trace printout). To implement the question literally I used public `Assignment`: Adam for `embed.weight` and every nonmatrix (including norms), MUON otherwise, including LM head. Thus I compare the hand **Muon head** row. This is neither blindly applying the stock descriptor to all matrices nor copying the V4 paper's shape factor and Adam head (docs/papers/deepseek_v4.md:43–48).
- Muon uses per-matrix ‖momentum‖F + ε and five quintic Newton–Schulz steps, no additional √max multiplier. “orthogonal_flat_spectrum”, “orthogonal saturated Newton-Schulz branch” and “orthogonal input-covariance capture” are real qualifications. Polar LR follows from an order-one response on input energy, not universal full rank. Fixed tokens can cap rank, and saturation at growing rank is expressly finite range. No claim for an arbitrary spectrum. Default decoupled WD gives LR × WD of constant exponent here; its “grown update operator: decay” and stationarity assumptions are not a guarantee of norm equilibrium for an arbitrary decay constant.
- Routed ε is conditional even at fixed E,k: `Rule.past_crossover` asks for the selection tail with c=Pk/E=256 ≥ 8 ln(4T/0.01) over T steps, plus its exposure assumptions. This is not a guarantee that every expert is selected. An initial smaller 2×64-token trace with the generic unit loss seed gave the same powers with c=64; tables below use the cross-entropy runs.

## Direct blind test: MLA + the shipped DeepSeek MoE

In `stack.py`, B×T tokens → embedding → L pre-RMSNorm blocks → RMSNorm → untied LM head. Each block has causal MLA and then `experiments.models.deepseek.MoE(n,4)` (code at experiments/models/deepseek.py:99–143). Each uses a plain residual add. MLA has n/2 q and kv latents, n/8 heads, 8 content/value channels per head and 4 rotary channels, including one shared rotated key. The FFN is the replica's **actual** sqrt-softplus top-2 normalized route ×1.5 with a balance buffer, four routed SwiGLUs, and one shared SwiGLU (each intermediate n/2). The stacked expert parameters are stacks of independent matrices. The balancing buffer, softmax scale (fixed head size) and RoPE have no trainable coefficient.

**Comparison key.** Items in each cell are `(init std, forward multiplier, LR, optimizer ε, WD)`. Entries are monomials encoding both exponents: `1` = (0,0), `r` = L⁻¹, `s` = n⁻¹ᐟ², `b` = n⁻¹, `h` = n¹ᐟ²; juxtaposition adds powers. A zero initializer is written `zero`. No batch or duration scaling. Hand is the frozen α=1, **bare Muon** alternative, put into the engine's multiplier-free gauge by the precommitted conversion. This is not a refit: if a factor z moves from stored W to its multiplier, std and LR divide by z, ε and WD multiply by z (zero-degree optimizer, same shrinkage). For clarity the three residual exits show the hand branch multiplier **before** absorption, placed on the exit matrix. The head and router have already absorbed their hand 1/n. E.g. the hand Muon head originally reads (1,b,h,s,s).

| group (omit blocks.0 and .weight) | hand | engine | verdict | reason |
|---|---|---|---|---|
| embed | 1,1,1,b,1 | 1,1,1,b,1 | agree | Adam on selected rows, no width sum |
| norm (final) | 1,1,1,b,1 | 1,1,1,b,1 | agree | learned gain sees the stream adjoint, not the logit adjoint |
| head | b,1,s,h,h | b,1,s,h,h | agree | finite-output Muon, order-one gradient entries and √n Frobenius scale |
| na, nf (pre norms) | 1,1,1,br,1 | 1,1,1,br,1 | agree | block gradient includes r |
| nq, nkv (latent norms) | 1,1,1,br,1 | 1,1,1,br,1 | agree | latent is proportional to n, not head-shared fixed-d |
| wqa, wkva | s,1,1,r,1 | s,1,1,r,1 | agree | bounded aspect and capture, n × br = r |
| wqb, wkb, wvb | s,1,1,r,1 | s,1,1,r,1 | agree | packed per-token matrices, fixed channel dot products |
| wqr (per-head rotary query) | s,1,1,r,1 | s,1,1,r,1 | agree for trained scale only | onset exception below |
| wkr (one shared rotary key) | b,1,s,hr,h | b,1,s,r,h | ε convention | trained coherent head sum vs init CLT |
| wo | s,r,1,r,1 | sr,1,r,1,L | gauge only | absorbs r |
| ff.router | b,1,s,hr,h | b,1,s,r,h | ε convention | trained coherent expert contraction vs init CLT |
| ff.w_gate, ff.w_up | s,1,1,r,1 | s,1,1,r,1 | agree | k/E fixed, Muon per expert |
| ff.w_down | s,r,1,r,1 | sr,1,r,1,L | gauge only | route is linear in expert values |
| ff.shared_gate, ff.shared_up | s,1,1,r,1 | s,1,1,r,1 | agree | no selection factor |
| ff.shared_down | s,r,1,r,1 | sr,1,r,1,L | gauge only | same branch factor, once |

This accounts for all 22 named parameter tensors. For the exits the explicit skip additions offer no free scalar (`d.factors={}`). Replacing W by rW commutes with the final linear projections and weighted expert sum, leaves the earlier gradients unchanged, makes the stored gradient 1/r times bigger, and changes C to rC and w to w/r. The effective branch and decay agree. No extra α-dependent scale is to be applied on top. The assumptions “depth coherence policy” and “trained depth coherence” use independent centered untied init writes but a nonvanishing learned cross-block Gram ratio. The readout coherence condition requires input motion built through the transpose; the engine does not assert this for every base constant.

### Why the router and shared-key epsilons are smaller

The stored router gradient is g xᵀ. The logit adjoint g contains a contrast of dot products of n terms of size r/n. With centered experts independent of the leading incoming error at init this gives r/√n (not r); fixed k≥2, comparable selected weights and a generic contrast retain it. With coherent learned alignment it gives r. The shared positional key similarly sums Θ(n) order-r/n head contributions: uncorrelated at init, potentially coherent in training. Each matrix has fixed output count so multiply both readings by √n for ‖G‖F. Thus **r at onset, r√n trained**. This is the initial alternative anticipated in the hand calculation, not an Adam/Muon or variance/std confusion.

The hand matches a trained envelope; for a non-negligible normalizer the engine's choice is better for first-step maximality. With the larger ε the first normalized singular values would be O(n⁻¹ᐟ²); five fixed polynomial steps cannot restore their power. At the smaller ε, damping's *trained* share can vanish. See tensor_engine/solve.py:4164–4197,4210–4259 (minimum across readings), calculus.py:2465–2475,3579–3580 and newton_schulz.py:47–61. The actual statements include “coefficient-gradient independence”, “uncorrelated copy gradients”, “common part of copy sum at expand”, “eps below the trained gradient”, and “eps-damped onset”. The common copy mean in training is a bound, not a proof of attainment; the router also has a “one-sided gradient coefficients” warning. For discontinuous top-k this analysis is of the differentiable weight path. “route margin”, “two-scale selection”, “balanced exposure”, “polar router rows”, and “router's own maximality” qualify it; no symmetry argument alone ensures balanced exposure or controls switches.

### Differential finding: rotary query ε at initialization

The frozen hand table and the joined graph **both** say r for wqr. My table is correct for the declared learned-scale target but **I missed the smaller first gradient** of this separately parameterized query. For the engine's no-damping-at-onset goal the correct reading under the independent-init assumptions is **rs**, and the discrepancy is reproducible with no routing, depth, RMSNorm, or RoPE rotation.

For fixed per-head sizes write a score as S = Q Kᵀ + Qᵣ Kᵣᵀ, with Kᵣ computed **once** from width n and repeated across Θ(n) heads. At init Kᵣ has entries of order s (n inputs, std b), unlike K of order one. The score adjoint D is of order rb per head: the downstream projection gives rb, a fixed number of value channels and positions gives no further power, and the content score gives a nondegenerate softmax. Then **∂loss/∂Qᵣ = D Kᵣ**, not D K. Its entries are O(rbs), generically Θ(rbs) for nonconstant keys and a nonzero contrast. Orthogonal token rotations preserve the power. The wqr gradient has the same entry power and Θ(n²) entries, so its Frobenius norm is Θ(rs). With ε=r, the normalized matrix has spectral norm at most O(s); the finite quintic composition is linear to leading order at zero. Thus its first-step RMS response vanishes rather than remaining maximal. Once Kᵣ has learned order-one entries, r can be the right *trained* value.

**Small isolating reproduction**: [paired.py](deepseek_muon_repro/paired.py) and [output](deepseek_muon_repro/paired.log). One attention, H=n/4, two 4-channel parts, the second key shared. Hold all weights and the optimizer construction fixed; compare these equivalent expressions, followed by the same softmax, value mix and linear readout:

```python
torch.cat((q, qr), -1) @ torch.cat((k, kr), -1).transpose(-1, -2)
(q @ k.transpose(-1, -2)) + (qr @ kr.transpose(-1, -2))
```

| parameter | joined ε | sum ε | verdict |
|---|---|---|---|
| qr.weight | 1 | n⁻¹ᐟ² | sum is right for onset |
| kr.weight | 1 | 1 | same, init std n⁻¹ in both |
| all others | unchanged | unchanged | no other coefficient changed |

The joined run has no issues, but `qr.weight.assumes` includes **“contracted concat axis”**, “input-proportional consumer update” and “attained step magnitude”. These are not innocuous here. The first assumes that at init the gradient slices have the whole tensor's scale. An inner product with a second heterogeneous activation is not a projection against homogeneous random weight columns. See tensor_engine/primitives/concat.py:124–139,160–173 (the init backward uses SLICE), assumptions.py:2032–2038, solve.py:4804–4813,4887–4899 (an undecided reader retains the premise). Neither the cross-entropy stack's wqr nor the reduced joined qr has the additional “eps-damped onset” warning in its own rule; the stack's router does. The equal-slice premise is present on both joined query rules. The split run drops the equal-slice premise and states “eps below the trained gradient”. This is a falsified approximation, **not** evidence that the optimizer geometry or solver miscomputed a row given that approximation. A generic remedy would propagate paired contraction blocks separately, or mark the affected onset coefficient one-sided when operand scales differ. The discrepancy needs separate Qᵣ weights; a joint query parameter sharing one whole-matrix denominator can legitimately be dominated by its content rows.

## Shipped reduced DeepSeek V4 (supplementary)

[Actual table and crossover footers](deepseek_muon_repro/v4split.log) · [stated assumptions](deepseek_muon_repro/v4split.stated) · [per-group assumptions](deepseek_muon_repro/v4split.details).

**Important domain limit.** Every V4 row is marked `^`. The following are the printed **base-branch** powers, *not* usable unconditionally at larger widths. With a fixed-dimensional KV normalized after an n⁻¹ projection, the pre-norm second moment scales like n⁻¹. A fixed RMSNorm floor eventually matters. The recorded width ratios are about 4.19×10⁶ (CSA raw), 1.41×10⁻¹⁴ (CSA pooled and HCA raw) and 4.92×10⁻²⁷ (HCA pooled). These are **not measured transition points**: the location premises include upstream rows above ε, Sinkhorn logit bounds and very small pooled RMS lower values. Some bounds are already below 1. `PastCrossover.excludes` (parameterization.py:91–146) exempts the base itself; do not infer even a 2× width authorization here from the displayed powers. With no derived location, checking the target's actual divisor rows is a separate way to establish the branch. I did not validate those rows. This is a conservative domain restriction, not a numerical prediction that real KV norms are below their floor.

Same notation as above. “Hand” below means applying the frozen geometry to the observed shapes and the separate V4 hypotheses, not a claim that the original file foresaw mHC. Prefix `blocks.0`, `.body` and `.weight` suppressed. `both` = CSA and HCA. Unit gains / fixed nonzero gate initializers are 1 in powers. All multipliers are 1 except where the hand shows the explicit branch r. This covers the 65 parameters, including the 3 mHC sets.

| group | hand | engine | verdict | reason |
|---|---|---|---|---|
| embed, norm | 1,1,1,b,1 | 1,1,1,b,1 | agree | as above |
| head | b,1,s,h,h | b,1,s,h,h | agree | as above |
| all three sublayer norms; both q_norm | 1,1,1,br,1 | 1,1,1,br,1 | agree | stream and q latent grow |
| moe1 router | b,1,s,hr,h | b,1,s,r,h | ε convention | same contrast CLT as above |
| moe1 routed and shared gate/up (4) | s,1,1,r,1 | s,1,1,r,1 | agree | independent expert matrices |
| moe1 routed and shared down (2) | s,r,1,r,1 | sr,1,r,1,L | gauge | both exits absorb r |
| both wq_a, wq_b, out.wo_a | s,1,1,r,1 | s,1,1,r,1 | agree | n/2 latent, packed queries; fixed output group count, growing ranks |
| both out.wo_b | s,r,1,r,1 | sr,1,r,1,L | gauge | absorbs r |
| both sink | zero,1,1,br,1 | zero,1,1,br,1 | agree | one scalar per head, fixed channels |
| both wkv and wkv_c | b,1,s,hr,h | b,1,s,hr,h | coherent-init-motion option, conditional | finite shared projected values; norm amplification below |
| CSA wgate_c | b,1,s,hr,h | b,1,s,hr,h | agree as envelope only | pooled contrast, onset not established |
| HCA wgate_c | b,1,s,hr,h | b,1,s,r,h | ε convention | contrast suppresses onset |
| CSA kv_norm, c_norm | 1,1,1,r,1 | 1,1,1,r,1 | agree as envelope only | shared fixed gains |
| HCA kv_norm, c_norm | 1,1,1,r,1 | 1,1,1,rs,1 | ε convention | sum over heads at onset |
| CSA ape | zero,1,1,r,1 | zero,1,1,r,1 | agree as envelope only | fixed pooling bias |
| HCA ape | zero,1,1,r,1 | zero,1,1,rs,1 | ε convention | same contrast as gate |
| CSA indexer wq, wk, wgate, weights | s,1,s,h,h | s,1,s,h,h | detached option | auxiliary finite-output objective, not an LM readout |
| all hc.fn | b,1,s,hr,h | b,1,s,r,h | ε convention | one projection, onset dominated by write rows |
| all hc.base_post, base_res | zero,1,1,r,1 | zero,1,1,rs,1 | ε convention | write / mixing gradient CLT |
| all hc.alpha_post, alpha_res | 1,1,1,r,1 | 1,1,1,rb,1 | ε convention | extra s for dynamic logit |
| CSA hc.base_pre | zero,1,1,r,1 | zero,1,1,r²,1 | hand overestimate | consensus; first read can have zero gradient |
| CSA hc.alpha_pre | 1,1,1,r,1 | 1,1,1,r²,1 | hand overestimate | first live reading can be trained |
| MoE and HCA hc.base_pre | zero,1,1,r,1 | zero,1,1,r²b,1 | hand overestimate + onset | read sees only disagreement |
| MoE and HCA hc.alpha_pre | 1,1,1,r,1 | 1,1,1,r²bs,1 | same | extra s |
| collapse.fn | b,1,s,h,h | b,1,s,rs,h | hand overestimate + onset | final read sees only disagreement, matrix norm |
| collapse.base | zero,1,1,1,1 | zero,1,1,rb,1 | same | no branch factor on final read |
| collapse.alpha | 1,1,1,1,1 | 1,1,1,rbs,1 | same | extra s |

### Adjudication of V4-specific rows

**Attention and indexer.** I favor the engine's b over my alternative s init on a shared main KV readout under the stated transpose-built, coherent input motion: s would give order-one iid logits but can move √n on such motion. The b option necessarily gives a vanishing pre-norm signal. On the *eps-free branch* its RMSNorm multiplies by h at init; at learned order-one signal it does not. Thus a CLT shared-value adjoint rs can become r before normalization's input projection, and a dense finite-output matrix adds h to the Frobenius scale. For a pool-logit derivative there is an extra value-minus-mean factor of size s, restoring rs; a fixed norm gain sees normalized order-one coordinates, not h. This explains the smaller HCA ε for wgate_c, ape and the two gains. At training scale coherence can replace rs by r on each. CSA's corresponding ε remains at the larger scale. The table does **not** prove that the selector changes this exponent: these rows explicitly carry “one-sided gradient coefficients”, “eps-damped onset”, “attainment step undetermined” where applicable and several “row-block step unchecked” warnings. Under independent per-head init cotangents I would use the smaller HCA onset estimate for those CSA rows too; the printed CSA value is defensible only as an envelope, not demonstrated undamped. An extra isolated init diagnostic was time-capped before completion; I do not attribute the asymmetry to a specific internal step. The “normaliser input attained” premise explicitly records a failed interval-box evaluation (`BoxDiverges`); taking the changed inputs at upper order is a fallback assumption, not an unconditional gradient certificate.

The indexer instead receives detached inputs and a separately seeded score objective (`Indexer.forward`; “auxiliary selector objective”, “selection fixed over a step”). With no reverse path from those weights forcing input motion through their transpose, independent movement allows fan-in std s, not the coherent readout b. A fixed number of index logits and a unit-order auxiliary seed give ‖G‖F ∼ h, with no residual r. This needs the stated auxiliary objective; top-k indices alone do not backpropagate. A run with only the LM loss and no indexer objective would not learn those parameters this way.

**Hyper-connections.** The extra V4 guesses treated the pre-read like a generic finite gate; this was too crude. Under “stream consensus”, bounded positive mixing contracts centered deviations geometrically. The engine also scales all three *numerical* Sinkhorn epsilons by r (not optimizer ε): a per-layer order-ε mean leak compounded L times needs Lε bounded. See primitives/sinkhorn.py:179–184 and “positive sinkhorn epsilon transfer”. This, not an order-one defect, is the operative branch.

Write Xᵢ = X̄ + dᵢ. Because the next operation after the weighted read is RMSNorm, the change proportional to the read itself is invisible in the **“norm eps negligible”** idealization. Hence the meaningful gradient of a read weight contracts with dᵢ, not the whole stream (primitives/mix.py:370–409). At init all streams start identical, post gates differ by O(s) from their common value (dynamic fn outputs s; static biases zero), and writes have size r. Thus an order-rs deviation is natural after a write; the learned counterpart is order r. For a branch pre-read the incoming gradient is rb, so an init CLT contraction gives √n·rb·rs = r²b, versus r² learned under alignment. A gate scalar multiplies this by the fn output, s initially, one learned. The first CSA read in the first block has exactly copied inputs and can be null; the engine's r² is the learned, nonzero scale, **not** evidence of nonzero first-step gradients for every layer. Its α/base rows carry “exact cancellation”, “eps-damped onset” and “attainment step undetermined”. For the final collapse drop the branch r: rb for a bias, rbs for its scalar, h·rb = rs for its fn's Frobenius ε. This resolves the apparent outside-the-stack depth dependence. A real added RMSNorm ε leaks a radial share ε/(m+ε); setting that to zero is a material assumption if these other terms shrink.

For post weights the inner product with an order-r branch gives rs by CLT. Mixing a common stream affects it through the order-r Sinkhorn defect, or via centered deviations; rs is a bound for the init contraction, not a proven tight residual-mixing derivative after 20 iterations. Add s for alpha; the packed fn's post rows alone supply order-rs entry gradients, hence r Frobenius ε. See “finite Sinkhorn mixing with eps”, “mixing independent of the writes”, “copy deviation”, “one-sided gradient coefficients”. In particular I would not infer maximality for an individual static mixing row from that of the packed matrix.

## Reproduction and bottom line

From the checkout, no repository edits (outputs below go to a temporary directory):

```bash
cd /home/user/Tensor-Engine
export PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=/home/user/venv/bin/python
R=/home/user/blind/deepseek_muon_repro
cd "$(mktemp -d)"
"$P" -B "$R/paired.py"                 # minimal A/B
"$P" -B "$R/check.py" mla ce          # blind case
"$P" -B "$R/check.py" v4 split        # optional, larger reduced replica
```

**Bottom line:** No demonstrated MoE scaling bug. Moving the residual factor into the exits gives identical effective coefficients; the smaller router and shared-key ε values reflect onset rather than trained alignment. One concrete application-level miss: concatenated MLA gives rotary-query Muon ε = L⁻¹ instead of L⁻¹n⁻¹ᐟ² at onset. The equal-slice assumption explicitly attached to that result fails; the split-dot reproduction isolates it. No unconditional V4 width transfer is established past the norm guards.
