# Scaling General Architectures and Optimizers with Automatic Parameterization (AutoP)

GitHub shikaiqiu/automatic-parameterization @ 20c99344 (MIT, commit `20c99344711db001ef891d3628522c5857f56aa8`) · Shikai Qiu, Martin Marek, Zixi Chen, Andres Potapczynski, Andrew Gordon Wilson · NeurIPS 2026 [RM:3-5] · no arXiv id (OpenReview N6J19VlnAM is behind a bot check), so the repo is the source: `README.md`, `docs/{FORMULATION,MATH,RESULTS,GUIDE}.md`, and `autop/`, `experiments/` code where the docs point to it.

Anchor convention: `[RM:N]` README.md, `[F:N]` docs/FORMULATION.md, `[M:N]` docs/MATH.md, `[R:N]` docs/RESULTS.md, `[G:N]` docs/GUIDE.md, `[code: <path>:N]`, all relative to `references/papers/autop/` at the pinned commit. The paper text itself was not available; nothing here is taken from it.

## 1. Scope and setting

- A library that, given a JAX training program, determines how initialization, learning rate and other hyperparameters scale with width, depth, context length, batch size or any other size [RM:11-13]; also diagnoses a given parameterization [RM:16] and claims one principle, maximal balance, unifying µP, Depth-µP, CompleteP and the SDE batch rules [RM:17-18].
- The program is `program_at(sizes) -> (fn, (params, data, hp))`; `fn(params, data, hp)` trains and returns a loss of the trained parameters [G:57-58, F:261-262]. It is traced at the base sizes and at sizes where the symbol is 2 times larger (or at `scaled`) [M:28-31, G:64-66].
- Unknowns: the init scale `init:<leaf>` of every parameter and every scalar leaf `hp:<path>` of `hp` (learning rates, multipliers, Adam ε, decay rates 1−β, weight decays, clipping thresholds) [F:268-269, G:58-60, RM:33-34].
- Output: **exponents only** (`width^s`), no constants [RM:94, G:59-60]; `multipliers(ratio)` = ratio^(exponent − written) rescales the program as written [G:386-389]; a range per exponent where not unique [G:371-376]; exact symmetries, violations, warnings [G:377-383].
- Supported sizes: width, depth, context length, heads, experts, loop iterations, graph nodes, batch at a fixed data budget [RM:35-36]. Optimizers: custom and Optax (SGD, Adam, AdamW, Muon, NorMuon, Shampoo, SOAP, Lion, LAMB, Adafactor, schedule-free AdamW, SAM) [RM:37-38].
- The answer is the large-size, long-training one: requirements are judged at training's steady state [G:68-70, G:295-298].

## 2. Notation and objects

- Size n is the growing quantity; over the batch size n = b = 1/B at a fixed number of samples [M:22-24]. `a ≍ n^s`: s is the scale of a; exact zero has scale `NEG = -1e9` [M:25-26].
- **Record**: per value, the scale of an entry, the scale of its mean, dependences on fresh Gaussians, terms, parity components [F:273-275]; "Tensor Programs' limit variable power-counted" [M:57-61]. Kinds `sca, vec, pred, mat, had, stack, spec/eigb/smat/eblk/halfL/halfR` [M:77-92]. Every scale is a max-plus function of the exponents carrying its gradient [F:275-277, M:53-55].
- **Axis exponents** are read from shapes at the two sizes: `e = log_r(size ratio)` to the nearest integer within 0.3, likewise scan lengths, changing literals, closed-over constants' RMS and convolution group counts [M:35-39]; a literal zero at one size only or changing sign is refused [M:39-42]. As-written scales are snapped to quarters [M:49-52].
- **Data model**: every data leaf is one sample source whose entries have a centered part and a mean of order one, the same at every step (inputs and targets of one sample pair) [F:376-381, M:72-73].
- **Parameters**: initial arrays are random vector/matrix (centered), constant or zeros; a vector whose mean dominates its spread keeps that mean [F:263-265, M:45-52, M:67-72]. A zero-initialized leaf gets no `init:` exponent [G:178-179].

## 3. The principle, conventions and safeguards

### 3.1 Maximal balance [F:17-24]

Choose the exponents under which **every term of every nonlinear instruction's input sits at the instruction's own scale**. Where infeasible, the network at initialization (initial weights read at whatever earlier layers compute, with no learned change, gradient or hyperparameter among a term's origins) gives way first: no term exceeds its instruction's scale, the fewest other terms fall short, every short term by the least, and they are named. Stability needs no separate condition: a growing value meets somewhere a term that does not grow, which then falls short (also [F:312-316]).

Clauses [F:26-79]:
1. **Nonlinear instruction** = anything but a layout op, sum or product. A division is nonlinear in its denominator; max/min is a ReLU of the difference; a comparison is the unit step of the difference (degree 0), so a select is what its cases share plus each case's rest times its step. A value times a function of itself (normalization, GELU `xΦ(x)`, SiLU), and a sum of functions of one value one of which is nonlinear, is one instruction of that value [F:27-36].
2. **Own scale**: 1 for a transcendental other than log; the order of its input for a homogeneous instruction and for log [F:37-38, F:332-333].
3. **Term**: one product along the linear stretch feeding the instruction, known by its factors' **origins** whatever path computed it: data (and dropout mask), each centered draw along a growing axis, earlier nonlinear outputs, each objective's gradient, each parameter's initial value or learned change, and coefficients (hyperparameters or literals, a factor where it scales, a term of its own where added) [F:39-47]. What instructions with no own scale compute from parameters alone is a parameter; a closed-over random array is a non-learning parameter [F:48-50]. A safeguard is taken in its limit [F:50-52].
4. **Loops** add their iterations' increments, so each origin's terms over iterations are one term. A carry's factor near 1 compounds into `exp(-rT)`, so `rT` sits at scale 1 in every loop, growing or fixed (weight decay is such a carry). A replaced carry adds nothing up; a running maximum has the scale of the values it compares [F:53-59].
5. **Training** is the outermost loop, judged at its steady state: a moment (order-one decay per step) sits at its fixed point, a parameter keeps every step [F:60-62]. Each **objective** (loss summands one weight scales) gives one gradient origin and one learned-change origin; a parameters-only penalty is no objective [F:62-68]. A learned change and a fresh draw along a growing axis that it does not covary with give no term [F:68-76]. Everything else in the loop is compared like the rest (ε vs √v, clipping threshold vs gradient norm, coupled λp vs gradient) [F:76-79].

### 3.2 Gauge and symmetries (convention)

- Along directions the principle leaves free, hyperparameters move only as the gauge asks: each parameter's output at its **first use**, read with **every multiplier at one**, is Θ(1) at init, imposed in order from the input; multipliers carry the scaling (CompleteP 1/L, looped 1/R). A direction the gauge does not see stays as written [F:81-88, F:356-368]. A hyperparameter that changes nothing gets no exponent [F:88-91].
- Exact symmetries are found by **null-space analysis**: rescaling the hyperparameters by c^v keeps the loss iff every value can be rescaled consistently (products add, sums/comparisons/max share, powers scale, transcendental inputs, nonzero literals and the loss are dimensionless); the null space projected onto hyperparameters [F:369-375, code: autop/symmetry.py:10-20, autop/symmetry.py:195-223]. A literal safeguard pins nothing [code: autop/symmetry.py:17-20].

### 3.3 What exponents cannot decide [F:93-99]

A saddle (learned term made of learned changes, linear attention without output norm) is left after ~log n steps via a feedback whose sign exponents do not carry: flagged (Q10). A coherent term with a small prefactor can win on exponents while practical widths follow the incoherent one (QK-norm linear attention under SGD, DoRA's magnitude): AutoP returns the limit.

### 3.4 Why each clause is there (program that fails without it) [F:101-184]

- Every term at scale: µP, CompleteP, Adam ε, SDE and context rules [F:102-103]. Per-origin only (tried) lets a residual branch swamp the stream [F:104-111]. No excess first [F:112-113].
- Origins make the count independent of spelling and autodiff paths [F:114-117]. Init-network first: least total alone spreads a residual net's shortfall at off-grid exponents [F:118-126].
- Value×own function as one instruction [F:127-130]; normalization as one instruction [F:131-135]; division [F:136]; max as ReLU and coefficient as term, comparison as step (clipping) [F:137-140].
- Transcendental scale 1: tanh input, RoPE base ~S [F:141]. Parameters-from-parameters: weight norm, LAMB [F:142-145]. Safeguards in limit [F:146-148]. exp(−rT): wd ~1/T, SSM decay ~1/S [F:149]. Moments forget (Q13) [F:150-151]. One term per objective (Q11; batch CE) [F:152-154].
- Gauge read with multipliers at one [F:155-159]; random draws as own origins (noise) [F:160-181]; random constant is a non-learning parameter [F:182-184].

### 3.5 Safeguards

- A literal that does not change with size with magnitude ≤1e-3 or >1e6 (and a constant holding one such value everywhere) is a safeguard, ε→0, sentinel→∞; so is a safeguard times or over a constant, but a hyperparameter times a safeguard is a term [F:382-394, G:161-163]. Code: `x <= 1.0001e-3 or not x < 1e6` [code: autop/prims.py:77-83]; MATH says "at least 1e6" [M:1106-1108].
- Exact-zero guards: `where(x == 0, a, b)` (or `x <= 0` for a nonnegative x) takes b wherever x is not exactly zero; the never-taken branch is a safeguard [F:393-400, M:1129-1130]. A small safeguard matters only where what it guards is zero (0/ε = 0) [F:382-385, M:1113-1117]. The branch only a loop's first steps take (ADOPT, NovoGrad) is a safeguard [F:51-52].

## 4. Rules

Evidence: **sweep** = a training sweep or coordinate check reported in RESULTS; **solver** = solver output (or a suite/hand-answer check) only. "s" = the growing size.

### 4.1 One-page "each known rule is one comparison" [F:190-257]

| Rule | Comparison | Anchor |
|---|---|---|
| Hidden init (µP, SP) | gauge (ReLU) or transcendental scale 1 | [F:194-195] |
| Hidden lr (Adam n^-1, SGD n^0) | (ΔW)x against W0x | [F:196-197] |
| Readout init n^-1 and lr | softmax: W_out,0 h and ΔW_out h | [F:198-200] |
| Adam ε at gradient scale | √v against ε | [F:201] |
| Attention 1/d | softmax: (Δq)·k at scale 1 | [F:202-203] |
| CompleteP 1/L, ε and lr L^-1 | stream's next nonlinearity, L learned terms | [F:204-205] |
| Batch (Adam lr √B) | Adam's division: gradient mean and noise vs ε over T~1/B | [F:206-207] |
| Context: decay r~1/S; RoPE base ~S | exp(−rS); sine input | [F:208-209] |
| wd ~1/T, coupled λ ~1/(lr T) | carry's exp(−rT) | [F:210-212] |
| SAM ρ ~ √(fan_out/fan_in) | perturbed forward pass | [F:213-215] |
| LoRA+ (B a factor n above A) | (ΔB)(Ah), B(ΔA)h vs Wh | [F:216-219] |
| Weight norm: V lr n^-1/2 (Adam), n^1 (SGD) | W where it meets data (F says measured flat 64-1024) | [F:220-222] |
| LAMB/LARS width: n^0, n^-1/2, n^0 | trust ratio is W's entry scale | [F:223-224] |
| LAMB batch lr B, LARS √B | drift over T~1/B | [F:225-227] |
| One shared ε | µP moved to equal gradient scales (n^-2/3, 3 layers) | [F:228-229] |
| LayerScale init and lr L^-1; LR layer decay r~1/L; ALiBi slope 1/S; warmup ~T | stream / transcendental input | [F:230-234] |
| Clipping threshold B^-1/2; weight-EMA rate B | threshold vs noisy norm; rate×T | [F:235-236] |
| Weight standardization gain init and lr n^-1/2; spectral norm: V lr as weight norm | | [F:237-242] |
| Grad centralization, soft cap c at n^0: µP; parallel branches: CompleteP + µP | | [F:243-245] |
| Looped stack branch 1/R | | [F:246-248] |
| Linear attention 1/S; MLP-Mixer init S^-1/2, lr S^-1 (Adam); GRU gate ~1/S | | [F:249-255] |

### 4.2 Width

| Setting / optimizer | Quantity : exponent | Evidence | Anchor |
|---|---|---|---|
| 3-layer MLP, Adam | init W0 0, W1 −1/2, w −1; lr 0, −1, −1; ε −1, −1, 0 | solver | [RM:82-92] |
| MLPs/transformers: SGD, Adam, Muon, Shampoo, SOAP | µP per optimizer | sweep (table 4.6) / solver | [RM:178] |
| Transformer, optax optimizers (logits ÷√d_head) | µP per class, key projection n^-1/2 below | sweep | [R:134-144] |
| ″ Adam ε | n^-1 per hidden layer | sweep (ε sweep) | [R:144-147] |
| ″ RMSprop ε (inside root) | n^-2 | solver (lr sweep only) | [R:144-145] |
| ″ Adagrad initial accumulator | n^-2 | solver (lr sweep only) | [R:144-145] |
| ″ Lion weight decay | n | solver | [R:145] |
| ″ Muon hidden lr | n^0 | solver (lr sweep only) | [R:145] |
| LAMB, Adafactor | nearly transfer under standard practice (−0.28, −0.17 octaves/doubling) | sweep | [R:141-142] |
| Matrix optimizers on hidden matrices | Shampoo/SOAP: Muon's spectral lr; NorMuon: Adam's µP; Hyperball: radius ∝D^1/2, step ∝D^-1/2 (one term negligible) | sweep (SOAP needs ε≈1e-3) | [R:166, R:181-186] |
| Shampoo/SOAP ε | Shampoo n^-1, 1, n; SOAP n^-1/2, 1, n^1/2 (input, hidden, readout) | solver (suite) | [M:1256-1261] |
| HF, logits ÷√d, separate QKV | key init n^-1, lr n^-3/2 | sweep (hf_coord, transfer) | [R:53-57] |
| HF, unscaled logits (GPT-Neo, T5, mT5, LongT5) | key init n^-3/2, lr n^-2 | sweep (GPT-Neo, T5) | [R:58-59, R:107-118] |
| Fused QKV (GPT-2, BLOOM) | init n^-3/4, lr n^-5/4 (n^-1/4 below µP); output projection n^1/4 above | sweep does not separate it from µP's table (best lr unmoved under both; table better at small rates) | [R:60-63, R:121-132] |
| Fused QKV, logits ÷d | µP | solver | [R:62-63] |
| Gemma (√d embed, norms) | output projections n^1/2 above µP (gauge) | solver | [R:64-68] |
| Wav2Vec2 positional conv gain | n^1/2 | measured RMS, solver | [R:68-71] |
| Cautious Adam | Adam's µP; the literal 1 in the rescaling reported short (n^-2 hidden, n^-1 others) | solver | [R:150-155] |
| ResNet/RegNet | µP, channels as width | solver (the CIFAR CNN sweep [R:171] is a different network) | [R:63-64] |
| 35 HF families | one answer each; BlenderbotSmall, Marian fall short | sweep on 12 causal LMs | [R:50-53, R:74-80, R:164] |
| MLP input dim 49→3136 (first-layer lr 1/d); CNN image side (readout lr 1/fan-in) | | sweep | [R:172-173] |
| optax contrib: Momo, SF-SGD, Momo-Adam, AdEMAMix, D-Adaptation, Prodigy | µP of class; D-Adaptation/Prodigy d0 = layer's µP lr (n^0, n^-1, n^-1); Prodigy meets only with ε per parameter (n^-1, n^-1, n^0), none at its default [R:416-418] | Prodigy sweep; rest solver | [R:397-403, R:414-420] |
| optax contrib: DoWG; DoG; MADGRAD, Mechanic, COCOB | DoWG initial squared distance n, 1, n^-1; DoG only lr × initial distance pinned; MADGRAD etc. a wide family (inits n^-1/2, lrs open below); one shared instance: D-Adaptation, MADGRAD meet no exponents | solver (DoWG sweep uninformative [R:432-435]) | [R:405-413, R:421-423] |
| Weight norm; spectral norm V0 | see 4.1 | sweep (flat 64-1024) | [F:221-222, F:241-242] |
| Head dim, MLP hidden at fixed width; autoencoder bottleneck; GRU hidden; ViT CIFAR | little or no effect | sweep | [R:188-189] |
| Heads at fixed width and head dim | no exponents | solver | [R:189-190] |

### 4.3 Batch size at a fixed number of examples

Lr exponent in B; "SDE" = lr B^1/2, 1−β B, ε B^-1/2 [R:25-26, R:246-247; example output RM:125-135]. "Slope" = measured exponent of best lr, 3-layer MLP at 2^15 and 2^17 examples [R:267-274].

| Optimizer | Rule | Evidence | Anchor |
|---|---|---|---|
| SGD (plain) | lr B (linear) | sweep | [R:202-203] |
| Adam | SDE | sweep: 0.59, 0.55 (transformer too) | [R:246-247, R:271, R:209-212] |
| AMSGrad | SDE (lr B^1/2) | sweep: 0.54, 0.52 | [R:248-251, R:271, R:198-199] |
| RMSprop | ε inside root, v~1/B; lr √B | sweep: 0.35 (0.42-0.46 without B=64), 0.48 | [R:264-265, R:271, R:277-278, R:585] |
| Schedule-free AdamW (x carried) | SDE; interpolation weight free | sweep b1=0.9: 0.51, 0.47 (run on optax's) | [R:250-253, R:272] |
| Schedule-free AdamW (optax) | **no exponents** (cancellation not read) | solver | [R:304-310] |
| Adamax | SDE (lr B^1/2) | sweep: 0.18, 0.08; fails (heavy tails) | [R:249-250, R:273-274, R:283-289] |
| ADOPT | SDE; optax default clipping: no exponents | sweep: exception, optimum still moves 4× (B 1→16) | [R:253-258, R:197-198] |
| AdaBelief, NAdam, Adan | SDE | solver | [R:312-313] |
| AdamW | SDE; wd B^1/2 (decay per step ∝ B) | sweep of wd (fixed pool, curves coincide to B=64; optimum below rule from 128) | [R:313-314, R:376-381, R:214-220] |
| NovoGrad | lr B^3/2 (rates B) | sweep MLP: 1.76, 1.52; transformer: no exponents | [R:258-261, R:272, R:239-241] |
| SGD momentum (optax, undamped) | lr B^2; momentum rate transfers (same curve) | sweep: 2.03, 1.93 | [R:261-263, R:273, R:214] |
| Lion | lr B; 1−b1 B^1/2 "or anything smaller" ("or faster") | sweep: 1.09, 1.17 | [R:263-264, R:272, R:300] |
| Muon | lr B; optax's inner Adam B^1/2 | solver (the 8 swept optimizers [R:175] are not named) | [RM:185, R:294-296] |
| Adagrad | lr B^0 (ε 1/B) | sweep: 0.20, 0.15; optax form meets no exponents (literal 0.1 accumulator) | [R:273-274, R:585-586, R:204-205] |
| LAMB | lr B | sweep (transformer batch 1-16) | [R:175, R:314, F:225-226] |
| LARS | √B | solver | [F:225-227, R:565] |
| RAdam | SDE, constants short | solver | [R:315-318] |
| AdEMAMix | SDE, slow-momentum weight free | solver | [R:298-302, R:315] |
| Fromage | **no exponents** | solver | [R:318-320] |
| SM3 (refused), Yogi (v misread short of g²) | not read | | [R:320-322] |
| EMA of weights | rate B | solver (no sweep result reported) | [R:298-300] |
| Contrastive InfoNCE temperature | τ B^0 (with Adam SDE) | sweep of τ, B=16-256 | [R:387-393] |
| Clipping threshold | B^-1/2 | solver | [F:235-236] |
| DP-SGD noise multiplier | B^1/2 (SGD, momentum, Adam) | "training confirms" | [G:246-249] |

Rules hold below the critical batch size; above it the scaled lr exceeds the stable one (B≈128 Adam, ≈16 SGD-momentum) [R:192-196]. At B=1..16 on the transformer, lr rule alone (moment rates, ε fixed) does not transfer [R:209-212].

### 4.4 Depth, context, loops, other sizes

| Setting / axis | Rule | Evidence | Anchor |
|---|---|---|---|
| Pre-norm residual MLP / depth L | branch γ L^-1 (CompleteP); SGD block lr L^(2α−1); only α=1 meets | solver | [RM:137-145, R:27-29, code: autop/examples/depth.py:49-55] |
| Adam | residual 1/L with ε and lr L^-1 | stated only; the suite expects lr L^0 (9a.5) | [F:204-205] |
| Transformer/CNN depth | γ 1/L | sweep: best γ halves per doubling | [R:222-224, R:170, R:174] |
| One matrix per block | Depth-µP | solver | [R:593-595] |
| Context: selective SSM | step multiplier m S^-1 | solver; sweep slower than 1/S on flattened images | [R:30-33, R:222-226, R:168] |
| Context: RoPE | scale (angle base) S | solver | [R:32-34, F:208-209] |
| Context: linear attention | normalization 1/S | solver; sweep "not a usable test" | [RM:181, F:249-251, R:235-237] |
| GRU | gate 1/S | sweep (loss < 0.35; optimum falls slower than 1/S [R:224-226]) | [F:254-255, R:168] |
| Looped transformer / recurrences R | branch 1/R | solver | [RM:180, F:246-248] |
| Heads at fixed head dim (width = 16×heads) | µP, logits unchanged | sweep: 32× → unchanged | [RM:182, R:167] |
| Heads at fixed width (head dim shrinks) | query/key lr H^0 (training wants ≈H^1/2) | sweep disagrees | [G:255-260, M:1570-1575] |
| Set network / set size N | layer after sum 1/N | sweep (optimum unchanged in both arms; loss 1.09 fixed, 0.94 AutoP) | [RM:183, R:169] |
| Graph net / nodes N | message init and lr N^-1, ε N | sweep (accuracy, fresh graph) | [R:324-333] |
| MoE soft routing / experts E | Adam: router and expert ε E^-1, lr and init fixed; SGDm: lr E; load-balance weight fixed | SGDm sweep; Adam solver | [R:339-341, R:341-345] |
| MoE top-k over E | **refused** | | [R:345-347] |
| LoRA / rank r | α/r: exponents 0, ε r^-1 (Adam); A and B lr r (SGD) | sweep does not separate it from α/√r; coordinate check favours α/√r | [R:351-355] |
| LoRA / width | A lr 1/n, B lr 1 | solver | [R:40-42] |
| AdamW / width | each decay = 1/its lr (n hidden and readout, n^3/2 key, 1 embeddings, gains) | solver; pilot sweep only | [R:372-376, R:381-383] |
| SAM | µP, radius √(fan_out/fan_in) | solver | [R:36-39] |
| Width+depth+batch jointly | product of per-size rules | sweep: within 2× (32× fixed) | [R:228-233] |

### 4.5 Duration (number of steps T)

- Independent wd ~1/T, coupled λ ~1/(lr T) [F:210-212]. Over the number of steps each gradient is read at its init scale, so lr ~1/T and every loop-forgetting rate (1−β, weight-average rate) ~1/T: "finer steps over the same trajectory", more steps buy nothing [G:207-211, M:1756-1759].
- Their own measurements: best lr near T^-0.24 (online SGD) and T^-0.5 (diffusion); weight-average rate near T^-0.8, T^-0.6 [G:211-214, M:1758-1759]. A recurrence over a growing context reads alike (decay rate L^-1) where an RG-LRU trains best with its rate as written [G:214-216, M:1764-1767].

### 4.6 Learning-rate transfer on a GPU (sweeps) [R:156-175]

12 HF causal LMs (width 64-1024): fixed 4-64× drift, AutoP within 2× [R:164]. 12 optax optimizers: fixed >10× for nine, 2-4× LAMB/Adafactor/Muon; AutoP within 2× [R:165]. Matrix optimizers [R:166]; heads [R:167]; GRU/SSM sequence length [R:168]; set size [R:169]; CNN depth 8× → 2× [R:170]; CNN channels, input dim, image side [R:171-173]; transformer depth 2-64 under Adam/SGD/Lion/Muon within 2× [R:174]; batch 1-16 at 64,000 sequences, 8 optimizers, within 2× (4× ADOPT) [R:175].

## 5. Guarantees, refusals, approximations, open questions

The source states no theorem. **Nothing certifies an answer**: the search is a float trust-region walk whose LPs are solved by scipy/HiGHS [code: autop/search.py:135-159, autop/search.py:162-200], steps snapped to a 1/24 grid [code: autop/search.py:184], a deficit under 1e-4 counted as none [code: autop/search.py:107-110]; the verdict re-reads the same calculus at the answer at steady state [code: autop/api.py:186-199]. The only dual-style argument is a local Farkas explanation of a *miss* [code: autop/api.py:240-262].

### 5.1 Refusals (by name; "rather than a silent wrong answer" [RM:41])

- Kronecker-factored layer (and product of two initial matrices over one axis) [M:1356-1359, F:464-465, R:608-610].
- Complex values (FFT) [M:1354-1355].
- Over a growing loop: a carry that is neither carry+increment nor replaced/running max: post-norm stack stream, running minimum, some selects [M:1360-1363, F:466-468].
- Prefix sum of a matrix, cumprod of values not near one, window reduction along a growing axis, growing convolution groups [M:1364-1365].
- A scatter of a fixed number of entries along a growing axis (**top-k router** of experts) [M:1364-1368, F:474-476]; `top_k` with fixed k over a growing axis, k growing (expert choice), sort [M:1380-1386, G:271-274].
- One-hot over a growing axis times or selecting a varying value (**cross-entropy over a growing class count**; smoothed targets are read) [M:1380-1382, G:266-270, M:1524-1530].
- An elementwise map of outer products against an initial matrix [F:476]; a **sum of two different initial matrices** at one scale, or a matrix plus its transpose [M:1374-1375, M:1658-1660, F:476-478].
- **Sliding-window** (fixed-width band) attention, B-spline knot intervals written with `&` [M:1375-1377, F:478-479].
- Eigendecomposition of non-outer-product matrices, rotation of a factor outside the preconditioner span, `while` loops, a shrinking loop [M:1369-1372].
- Carry written or rebuilt by inner `scan`/`map`; cache rows, ring buffers, resets along a growing loop [M:1377-1379, M:1638-1644].
- SM3 [R:320-321]; penalty with a learned coefficient [M:1531-1534]; weight noise (random matrix added to a matrix) [F:450-452, M:1223-1224]; three-axis centered draws and nested fresh draws [M:1225-1227].
- Any instruction without a rule [M:1352-1353].

### 5.2 Readings that stay approximations (MATH §10) [M:1388-1845]

The four found by measurement are items 1, 2, 3, 4 [F:481-485].
1. A re-indexing (roll, reversal, permutation, tril/triu) pairs with the original entry by entry [M:1390-1393].
2. Prefix sum / running max summed again along its axis loses shared increments [M:1394-1395].
3. Centering over a growing axis keeps the mean [M:1396-1400].
4. Derivatives of tanh/logistic (and symmetric clamp, hard_tanh, |x|) as autodiff writes them read the larger of cancelling pairings [M:1401-1413].
- Select cases agreeing at the threshold without a shared part read a jump [M:1414-1416].
- No parity for matrix entries: even functions of a matrix lose their slope [M:1417-1421].
- A matrix select is joined; a matrix times its own comparison reads as the matrix; a squared ReLU over two growing axes can give a "confident answer" (also a supermask solved away from µP with `meets=True`) [M:1422-1437].
- Derivative of max over a growing axis read dense; top-k threshold found by a loop reads dense [M:1438-1447].
- 0/1 masks compared as values; sparse masks read as none [M:1448-1455]; positions bound holding at a vanishing fraction reads dense [M:1456-1457]; `xor` of signs and running max's first position read a mean [M:1458-1460].
- Vector broadcast along a new growing axis keeps one axis [M:1461-1469].
- Outer maps keep no mean over both indices, merge by dependence axes, lose a factor's sign in even functions [M:1470-1487].
- A vector beside a matrix is spread over the fixed axis (overcount) [M:1488-1494]; a stack beside a fused weight taken for its blocks [M:1495-1497].
- Decays: lost through other functions, select cases, packed states, cancelling factors [M:1498-1513].
- Coupled L2 under Adam meets no exponents; the principle's compromise is not what training prefers [M:1514-1523]. A linearly-entering coefficient is bounded only where its terms reach a nonlinearity (label-smoothing α) [M:1524-1529].
- Inner fixed loops cost ×16 per doubling of length [M:1535-1538]. Dropout rate is not judged [M:1539-1543]. Keys [M:1544-1549].
- Tables of powers, quotients by selects, data masks (lose batch noise), shrinking axes (heads) [M:1550-1575]. Normalization of parameters-only values depends on spelling [M:1576-1581]. Data always read uncentered (a mean at full scale) [M:1582-1585]. Log moving averages off grid [M:1586-1588]. eye(n) over two axes [M:1589-1591].
- **Sparse codes read as dense** (SAE at encoder n^-1 with `meets=True`, active latents 47→280) [M:1592-1597]; localized bases (KAN grid solved G^-4 with `meets=True`, training ≈G^-1.2) read dense unless refused [M:1598-1605]; traced random tables [M:1606-1608]; ±∞ vs literal 1000 [M:1609-1611].
- Max over many draws read at typical scale (heavy tails, Adamax) [M:1618-1619]. Only a value against its negation, and values near one, cancel: coefficient × inverse, two masks' means, exp(u)exp(−u), telescoping sums, coupled carries and Yogi's fixed point are missed [M:1620-1637].
- Select by flag table between value and negation; stacked rows share a Gaussian [M:1645-1648]. Caps keep the largest [M:1649-1657]; sum of two initial matrices keeps the larger; two outer maps against each other read **zero** (Newton-Schulz XXᵀX: cubic terms n^-1 below linear) [M:1658-1665].
- Scalar jax.random draws read with a mean; key numbering across spellings; fresh random features each step; noise in a noisy-student; fresh-draw product dropped in contractions; scanned drawn arrays; Python-loop training; uniform splits under grad; warmup predicates (diverging) [M:1666-1718].
- Duration and growing-context readings (4.5); growing-loop vectors, Adam's sign-like step without parity, Z-hat parity keyed by input, fixed-axis sums without parity, bounds taken positive [M:1719-1755, M:1756-1767].
- Loop rule: carry pairs, fixed points, forgotten starts, parallel recurrences, geometric growth read as decay, bands not meeting in one `&`, decay twins across data, non-power init scales (log(1..N)), shrinking literal exponents, stored copies, index-map limits, log n bookkeeping [M:1768-1845].
- Gradient of a top-k router reads dense in a record; hence refused [F:474-476].

### 5.3 Open questions

- Q8 (resolved): residual stream read out without final norm; init network gives way first [F:424-427]; Q14 (resolved) what counts as init network [F:429-438].
- Q10 (flag): saddles of linear attention without output norm [F:418-422].
- Q13: family of answers in linear-attention blocks with key norm; resolved under Adam, stays under SGD [F:404-416].
- Q15: resolved for noise added to computations, **open** for noise added to parameters (SGLD leaves lrs free; a fix needs a draw origin and key-by-label of earlier steps) [F:440-462].
- LoRA α/r vs α/√r over rank [R:357-368]; Adan, AdEMAMix reading [M:1760-1764].
- Limits list: Kronecker, growing-loop replaced carries, traced constants, heavy tails, dense records [F:464-485].

## 6. Derivation logic

**Calculus.** Sum over n^E entries: `s = max(E + m_u, E/2 + s_u)`; dot: `max(E + cov(u,v), E/2 + s_u + s_v)` [M:186-192]. Initial W (entry scale σ) on x: Z-hat `σ + s_x + E/2`; Z-dot (x built from Wᵀy): `σ + σ_z + E + d̄ − s_z + s_y` [M:224-231, F:279-280]. Moments by Wick's rule [M:208-213]. Elementwise functions: Taylor around the dominant part; a transcendental never expanded at infinity [F:294-297, M:324-328]. Caps: factors `MAX_FACTORS=3`, summands `MAX_SUMMANDS=4` [code: autop/calculus/records.py:169], `MOMENT_DEPTH=2` [code: autop/calculus/records.py:170], `DMAX_PARTS=24` (`DMERGE=0.25`) [code: autop/calculus/records.py:255]; past caps the small parts are merged, not dropped [M:634-644, F:281-293].

**Sites and requirements.** Homogeneous: each term ≥ every other term and ≥ the input; own-scale instruction: each term ≥0 (`term:`) and ≤0 (`scale:`); decays add `term:decay`/`scale:decay` [M:732-744]. Terms are keyed by origin (factor directions with degrees; coefficients left out) [M:646-650]. Sites include transcendentals, powers, max, comparisons deciding branches, divisions with ≥2 origins in the denominator, normalizations [M:652-681]. Homogeneous functions of parameters alone are no sites [M:687-694].

**Loops.** Fixed scans run step by step [M:758-762]; a trained parameter has two terms, initial value (with decay) and learned change per objective [M:762-770]; a carry from a parameter that is not it (EMA) has its own label [M:768-770]. Steady state: repeat the training step until no carry level changes, at most `STEADY_MAX=12` more, else `unsettled`; the search reads only the traced steps [M:772-779, F:345-352, code: autop/calculus/loops.py:19]. A carry's rate is read from the new carry as `u·c + d·c`; every spelling `(1−r)c, c−rc, c+r(g−c), c/(1+r), p−ηλp` counts; `rL` is the requirement [M:779-815, F:334-339]. Growing loops: one pass over all slots, a fixed point of the carry; independent increments add e/2, others e; a carry that decays remembers min(n^e, 1/r) [F:298-304, M:817-832]; a carry past n^50 is diverging, 40 passes without settling is `unsettled` [M:828-836].

**Search** [code: autop/search.py]: walk from the small-init corner (2 below written), then the written point, then seeded random points; box ±4 around written [code: autop/search.py:25, autop/search.py:203-216]; up to `MAX_STARTS=32` (more with warm starts) [code: autop/search.py:29, autop/search.py:251-268]; stops when two ends meet every kept requirement at the best value [code: autop/search.py:282-296, G:86-92]. Init-network terms weigh `SOFT=1` against `REQ=100`, gauge `1e-3·2^-i` [code: autop/search.py:22-24, autop/search.py:85-98]. If a term is above its scale, search again with all terms free and order (excess, short non-init terms, total shortfall) decides [code: autop/api.py:330-400, F:17-24]. Ranges: segments between answers, extensions and free directions, up to 8 units [code: autop/api.py:693-737, M:1342-1348]; `check(program_at, base, symbol, exponents)` tests a given table [code: autop/api.py:299-326, G:397-402].

**Optimizers** are read from their code, with no optimizer descriptor: the written step is traced and each instruction is analysed like the forward pass [G:119-139, G:174-177, F:76-79]; a preconditioner's eigendecomposition has span and bulk parts [M:1231-1248]; library spellings (optax guards, floors, clipping select, MultiSteps) [M:1280-1294]. Each hyperparameter must be a separate `hp` leaf per parameter, else it gets one compromise exponent, typically with `meets=False` [G:121-127].

**Weight decay** is found structurally (independent or coupled, the parameter's own value times a rate of hyperparameters alone) [F:300-304, M:766-768].

**Batch size**: trace B halving while T doubles (`base={"B":8,"T":4}, scaled={"B":4,"T":8}`), exponents in b=1/B; batch increasing is refused (loop shrinks) [G:180-183]. The batch axis has E=−1, the fluctuation leads the sum; a program-fixed mask sums exactly [M:306-320].

**Noise** [F:160-181, M:1134-1227]: centered draws along growing axes are origins; a change that does not covary with a draw meets it in no term; regularizer strengths are not judged [G:219-224].

**Fused projections** are re-traced as one matrix per block [M:1314-1335]. **Gauge**: applied after search, `_gauge_project` then `_gauge_walk` [code: autop/api.py:664-690].

## 7. Empirical claims and validation

- 155 suite programs: known answer meets every requirement and moving any single exponent by 1/2 misses one [R:549-569, G:436-440]; four residual no-final-norm cases are "short" [R:569-572]. Some expected values are the calculus's own derivation (`predicted`) [code: autop/suite.py:27-36].
- 667 rule tests with hand-derived exponents [RM:202, G:441-442] (661 literal entries plus 6 generated [code: autop/rule_tests.py:5048-5050]).
- Fuzzers (~3,200 programs, each required to solve uniquely to the hand answer or be refused; the listed exceptions do not solve) [R:573-606, G:452-453]; counts 1440 + 162 + 54 + 120 + 504 + 144 + 160 + 540 + 84 = 3208 [R:577-595].
- Growth checks: ~400 small programs; 95 disagreements found: 63 read the measurement, 14 refused, 18 remain approximations [R:437-481]; loop_check 1000 random loops [R:519-536]; review-found misreads [R:455-468, R:538-545].
- Line coverage 93% over suite, paper programs, rule tests, fuzzer sample [R:611-614].
- Coordinate checks, 28 text models: logit-change exponent −0.41..+0.02 (1 step) under AutoP, +0.11..+0.94 under µP's table (widths 256-1024) [R:96-103]; one third still fall slowly [R:101-103].
- Solve cost: MLP 5 s, transformer block 1 min, suite median 5 s, max 3.5 min; HF <1 min to >1 h [G:77-83, R:49-50].

## 8. Reference code pointers

- `autop/api.py` (`autop`, `check`, order, gauge, ranges); `search.py` (walk); `symmetry.py`; `program.py` (`site_requirements`); `calculus/{records,products,terms,loops,interp,spectral}.py`; `trace.py`, `unfuse.py`; `prims.py` [G:404-432].
- `cases/`, `suite.py`, `rule_tests.py`; `examples/` [RM:157-167]; `experiments/{batch_optimizers,transformer_optimizers,lr_transfer,moe_experts,graph_nodes,contrastive_batch,gpt2_fused_attention,optax_contrib}` [code: experiments/README.md:6-16]; `scripts/` fuzzers [RM:209-212].

## 9. Notes (ours, not the source's)

### 9a. Errors and inconsistencies inside AutoP

1. **VERIFIED**: the optax width sweep has "eleven" optimizers in the text [R:134] and 12 in the table [R:165] and the script's run list [code: experiments/transformer_optimizers/README.md:17-22].
2. **SUSPECTED**: optax's schedule-free AdamW meets no exponents over the batch [R:304], yet the sweep of "optimizers as optax ships them" scores its 0.51/0.47 against 0.5 [R:267-272], an answer of the hand-written variant with x carried, which R:307-309 calls the same optimizer.
3. **SUSPECTED** (overclaim): "Raises an explicit error on unsupported operations instead of silently returning a wrong answer" [RM:41]. Supported operations read approximately can return wrong exponents with `meets=True` and no error: sparse autoencoder [M:1592-1597, G:286-294], KAN radial/hat bases [G:278-285], supermask [M:1436-1437]. The limits are documented [M:1388].
4. **SUSPECTED** (unqualified headline): README's batch row gives Adagrad B⁰ and NovoGrad B^(3/2) [RM:185]; optax's Adagrad has no solution and measures 0.20, 0.15 [R:273-274], and optax's NovoGrad has none on the transformer [R:239-241].
5. **VERIFIED**: "Residual multiplier 1/L with Adam's epsilon and learning rate L^-1 (CompleteP)" [F:204] contradicts AutoP's own expected answers: in the multiplier gauge a hidden matrix's Adam lr is L^(alpha-1) = L^0 [code: autop/cases/resmlp.py:154-161]; L^-1 holds only for the branch outputs in the absorbed gauge [code: autop/cases/transformer.py:105-116], whose gradient carries no 1/L, so no one matrix has lr and ε both L^-1.

### 9b. Where our files bear on AutoP

Engine comparisons: the AUTOP_* records [tests/references.py:612-679] and their tests (`test_*autop*` in
tests/test_optimizer_references.py, test_mlp_width.py, test_transformer_width.py, test_routing.py, test_depth.py).

- **Agree**: Adam, AdamW and undamped SGDm at a fixed data budget; Lion and Muon lr B once their momentum is slow, as
  AutoP's decays-as-rates make it (the engine's default Lion memory is fixed, lr B^1/2; default Muon undetermined);
  the quick-start MLP; width ε, decays and Muon's rate per optimizer; heads at a fixed head dim; fused QKV n^-3/4,
  n^-5/4 with W_o n^1/4 above µP; soft-routed experts (ε E^-1, SGDm lr E); 1 − β and weight decay ~ 1/T.
- **Gauge only**: separate Q, K with logits over √d or unscaled: the engine splits the missing factor over q and k
  (n^-3/4 / n^-5/4 and n^-1 / n^-3/2 each), AutoP puts it on k [R:57-59].
- **Disagree** [tests/references.py:659-679]: CompleteP's hidden Adam lr (9a.5; the engine sides with AutoP's code);
  SGD lr ~ 1/T over steps [G:207-209] against T^-1/2 at the engine's asserted matched horizon (γ_D otherwise open; a
  differing criterion, findings 2026-12-24); LAMB lr ~ B and LARS √B [F:225-227], underived in the engine (fuzzer finding A10, docs/research/fuzz_report.md).
- **Adam ε over duration.** AutoP states ε ∝ B^-1/2 at a fixed budget only [R:246-247] and no D-axis rule; along B it
  agrees with Complete(d)P and the engine, so it takes no side in the recorded Complete(d)P ε disagreement
  [tests/references.py:391-401]; its reading of each step's gradient at its initial scale [G:207-208] would give
  ε ~ T^0, the engine's.
- **Memory class / decay clocks.** Engine: `MemoryClass` declared [tensor_engine/calculus.py:375-383]; AutoP reads
  each carry's rate from the program and requires rT = Θ(1) [F:53-59, M:779-815].
- **Top-k routing.** AutoP refuses it over a growing expert count [R:345-347, G:271-274]; the engine derives it
  (`tensor_engine/topk_dispatch.py`, `primitives/route.py`).
- **Matrix optimizers.** AutoP's suite answers (lr (d_out/d_in)^1/2; Shampoo ε n^-1, 1, n; SOAP ε n^-1/2, 1, n^1/2)
  [M:1256-1261] match [docs/papers/precond_transfer.md:74-77] evaluated unblocked at L=1 with d_in or d_out fixed at
  the ends.

## Literal excerpts

Verbatim lines of the repository's Markdown at the pinned commit 20c99344 (trailing spaces dropped); `% [P:N]` is line N of file P (RM `README.md`, F `docs/FORMULATION.md`, G `docs/GUIDE.md`, M `docs/MATH.md`, R `docs/RESULTS.md`). `tests/references.py` points every sourced value here.

`README.md`:

```text
  init:W0    +0 % [RM:83]
  init:W1    -0.5 % [RM:84]
  init:w     -1 % [RM:85]
  hp:eps/W0  -1 % [RM:86]
  hp:eps/W1  -1 % [RM:87]
  hp:eps/w   +0 % [RM:88]
  hp:lr/W0   +0 % [RM:89]
  hp:lr/W1   -1 % [RM:90]
  hp:lr/w    -1 % [RM:91]
An exponent `s` means the hyperparameter scales as `width^s`. Here AutoP recovers µP for Adam, including the % [RM:94]
4. **Other scaling dimensions.** For batch size at a fixed number of training examples, AutoP recovers the SDE % [RM:125]
scaling rules for Adam: % [RM:126]
  hp:lr   B^+0.50 % [RM:132]
  hp:r1   B^+1.00 % [RM:133]
  hp:r2   B^+1.00 % [RM:134]
  hp:eps  B^-0.50 % [RM:135]
| Transformer | heads at a fixed head dimension | µP, with the attention logits unchanged | % [RM:182]
```

`docs/FORMULATION.md`:

```text
- Residual multiplier 1/L with Adam's epsilon and learning rate L^-1 (CompleteP): at the stream's % [F:204]
  next nonlinearity, the sum over the L blocks of each block's learned term against the stream. % [F:205]
- Weight decay, independent (p - lr u - wd p) or coupled (g + lambda p, PyTorch's): the carry's % [F:210]
  rate over the T steps, the input of the exponential it compounds, at its own scale (wd ~ 1/T, % [F:211]
  lambda ~ 1/(lr T)). % [F:212]
- LAMB over the batch size: over T ~ 1/B steps, the drift at the next nonlinearity, with the trust ratio % [F:225]
  dividing out the B^1/2 that the noise puts in Adam's update, so the learning rate ~ B (measured), and % [F:226]
  LARS, a normalized step, sqrt B. % [F:227]
```

`docs/GUIDE.md`:

```text
- **Number of training steps.** Over the number of training steps, AutoP reads each step's gradient at the scale it % [G:207]
  has at initialization, as it does over every other size: T steps of SGD add up to a learned change T times one % [G:208]
  step's, so a learning rate comes out as 1/T, and with it every rate a loop forgets by (Adam's 1 - beta, a weight % [G:209]
  average's rate): the answer is the same training in continuous time, finer steps over the same trajectory, under % [G:210]
  which more steps buy nothing. Training that converges, whose gradients shrink as the loss falls, can take larger % [G:211]
  rates (sweeps of online SGD and of a diffusion model's training over T found the best learning rate near T^-0.24 and % [G:212]
```

`docs/RESULTS.md`:

```text
it what keeps the logits' learned part at order one for the way the model's code writes them. Where the logits % [R:53]
need n^(-1/2) more on q·k, and AutoP puts it on the key projection (initialization n^(-1), rate n^(-3/2)). % [R:57]
Where they are not scaled (GPT-Neo, whose code multiplies the query by √d against Flax's division by it, T5, % [R:58]
mT5 and LongT5), the key takes µP's whole n^(-1) (initialization n^(-3/2), rate n^(-2)). Where Q, K and V are % [R:59]
one weight (GPT-2, and BLOOM, which interleaves them head by head), Q and K share the missing n^(-1/2): the % [R:60]
fused projection sits n^(-1/4) below µP (initialization n^(-3/4), rate n^(-5/4)) and the attention's output % [R:61]
projection, whose input V shrinks with it, n^(1/4) above. The same fused code with logits over d returns µP % [R:62]
root of the head dimension), with Adam's epsilon n^-1 per hidden layer, RMSprop's n^-2 (it sits inside the root), % [R:144]
Adagrad's initial accumulator n^-2, Lion's weight decay n, and Muon's hidden matrices n^0. Adam's epsilon matters: % [R:145]
with momentum is undamped in the same way, t = g + b t, and comes out at B^2 (`batch-optax-sgdm`). Lion's % [R:262]
learning rate comes out as B, the sign of a momentum averaged over the run moving as a deterministic sign % [R:263]
method's, with its interpolation weight 1 - b1 at B^(1/2) or anything smaller (`batch-optax-lion`), and optax's % [R:264]
programs write, cancelling 1 - (1 - rate) exactly. optax's Muon applies Adam to vectors, and with its % [R:294]
decays passed as rates that Adam takes its own SDE rule, B^(1/2) against Muon's B, once `adam_learning_rate` % [R:295]
The rest of optax as it ships, each decay passed as its rate: AdaBelief, NAdam and Adan solve to Adam's SDE % [R:312]
rules, AdamW to them with its weight decay as B^(1/2) (optax multiplies it by the learning rate, so the decay % [R:313]
per step goes as B and over the run's 1/B steps stays of order one), LAMB to its learning rate as B, and % [R:314]
its gradient and the router's. Under Adam, which normalizes each entry's step, AutoP keeps every learning rate and % [R:339]
initialization fixed and puts the router's and the experts' epsilons at E^-1, and under SGD with momentum it puts % [R:340]
their learning rates at E. A Switch transformer's load-balancing weight stays fixed. In a sweep on a fixed random % [R:341]
2^-3 and the best loss stays between 0.0066 and 0.0096, lowest at E = 128. Top-k routing over E at a % [R:345]
fixed batch is refused: the k experts each input reaches make sparse gradients in the experts, and Adam's division of % [R:346]
own (`experiments/transformer_optimizers`, `solve.py width` and `solve.py batch` with `adamw`), AutoP returns µP over % [R:373]
the width with each decay one over its learning rate: n for the hidden matrices and the readout (n^3/2 for the key, % [R:374]
whose rate is n^-3/2), order one for the embeddings and the gains, so the decay per step, the learning rate times the % [R:375]
decay, is of order one for every parameter (2 minutes). Over the batch size at a fixed number of examples it returns % [R:376]
```
