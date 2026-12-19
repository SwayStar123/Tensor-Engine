# Blind prediction — dense pre-norm GPT, Adam

Written before inspecting the model builders, solver, outputs or tests. I read CLAUDE.md first and used the requested local paper transcriptions. Caveat on blindness: CLAUDE.md flags the duration-ε disagreement and the Complete(d)P paper file includes an editorial note naming the engine's ε convention. I saw that note; the criterion below is independently checkable. No engine run or test expectation used.

## Contract and limits

- Scale ratios written n (model width), L (block count), B (tokens per update), T (total training tokens); fixed context and vocabulary, fixed head dimension d and MLP expansion, number of independent heads proportional to n. Dense full MHA, causal softmax, standard pointwise MLP (a gate times another O(1) feature is fine), pre-norm on each sublayer, final norm, separate input and output weights. Take the bias-free case, per-channel learned norm scales, no shared QK norms. Optional ordinary biases and position table below. No tying or other reuse across layers. Ordinary unconstrained Euclidean weights. No global clipping, gradient rescaling, nonlinear loss scaling or mixed-precision effects.
- Width/depth counting first at fixed data shape and finite step count, then multiply by a separate local noise/horizon prescription. Not a joint infinite-time TP theorem. Ratios suppress nonzero constants. Typical per-coordinate RMS on active paths; nondegenerate data, multiple distinguishable attended tokens, fixed-size average cross entropy with O(1) output cotangent. No claims for dead or symmetry-zero gradients.
- Raw parameters θ; forward uses n^(-a) θ, init std n^(-b), LR n^(-c) (c here is the **group** exponent). μP vector gauge: output a=1,b=c=0; hidden matrices a=0,b=1/2,c=1; vectors a=b=c=0. Residual coefficient L^(-α) outside the branch. Main choice α=1; also give 1/2 ≤ α ≤ 1 and L=1 (depth not scaled). Separate Adam damping per tensor, added to sqrt(v_hat); weight decay λ means AdamW shrink θ ← (1−ηλ)θ plus the adaptive step, not L2 inside Adam. If no decay is applied its coefficient remains zero.
- Width/depth WD criterion here: decay of the **function** on typical inputs, at the same local order as the learned change. Not equality of entrywise decay on random init and entrywise Adam. Batch/time criterion: preserve the integrated shrink of each group at fixed n,L.

## Counting

1. Centered independent finite-variance matrix draws, independent of their inputs at init, give sqrt(fan-in) contraction. Active token row and per-channel gains are O(1); matrices with either n or a constant times n inputs need std n^(-1/2). Assume bounded nonzero normalized variances, well-conditioned norm Jacobian on the relevant tangent directions, ordinary nondegenerate nonlinearities and derivatives. Branch outputs are centered by independent last projections, with weak enough cross-block covariance for RMS accumulation sqrt(L) L^(-α) ≤ 1. The skip stream stays order one. Attention uses q·k/d, allowing alignment in training (at fixed d both usual dot-product conventions have zero width exponent). Fixed-size attention and its VJP cost no powers. The raw readout std 1 with 1/n outside yields vanishing O(n^(-1/2)) random logits, deliberately **bounded**, not unit random logits. An aligned readout can grow to order one.
2. Readout backprop gives per-channel stream derivative 1/n and raw readout derivative 1/n. Assume generic, nonzero projections through the final norm; skip gradients stay of this order by centered, variance-stable residual Jacobians and no coherent explosion. In each branch the residual factor enters once, giving G = L^(-α)/n. Transposed random hidden maps contract by sqrt(n) against std n^(-1/2) (gradient-independence scale counting, not literal independence of a reused forward draw from its adjoint); trained coherent 1/n entries can also transmit order one. Q,K,V each see G with fixed d; there is no summation over heads for one projected coordinate. Outer products with unit features, norm gains multiplying unit normalized features and ordinary biases all have raw gradients G. At the final norm and embedding G = 1/n instead, including active rows of a lookup. Assume no additional powers from cancellations or variation of token frequencies. A uniform key shift that cancels identically in softmax is excluded, not assigned a nonzero gradient. A separate post-multiplier logit bias would have gradient 1.
3. For gradients of scale G, Adam's first moment scales as G, second as G², bias corrections dimensionless in n,L; ε ∝ G keeps the normalized update order one. At fixed B,T assume this direction has nonvanishing alignment with its own training inputs: a row dot product with them gives n times the typical entry, not sqrt(n). For example a one-example first-step sign outer product recovers a sum of absolute feature values. Assume learned branch contributions add coherently across depth in relevant feature/loss directions. Permit 1/L per residual contribution → raw branch target R = L^(α−1). Thus n η = R in a hidden matrix, η = R for a branch vector, η = 1 for an external vector or lookup, n η/n = 1 for readout. These are local changes isolating each group; for Q/K require nondegenerate attention sensitivity. No assertion that all directions or held-out samples align.
4. Scaling θ by (1−ηλ) changes a typical unscaled linear output of size one by ηλ. Require ηλ ∼ R inside branches, ∼ 1 outside (for readout use its learned scale, not its tiny random logits). Gives λ ∼ n for hidden matrices and 1 for vectors, including readout in this gauge. Equivalently shrink against the learned entry scale 1/n vs 1. Assume ordinary local, non-null sensitivities, not radial movement canceled perfectly by normalization. Requiring a common fractional lifetime across **depth** instead gives an extra R^(-1) inside, identical at α=1. Matching random entry RMS instead of the function would give sqrt(n) rather than n for hidden WD and need not preserve decay of features.

### Predicted factors before B,T

Factors are monomials (powers are the exponents); 1 means (0,0). Init is **std**, or scale of a deterministic initializer (unit gain has zero literal variance; zero bias stays zero). The multiplier is per parameter use, not the residual edge.

| group | init | forward | η | ε | λ if used |
|---|---|---|---|---|---|
| token embedding, optional fixed-context learned positions |1|1|1|1/n|1|
| attention pre-norm gain/shift |1|1|R|G|1|
| Wq, Wk, Wv, Wo (also fused QKV) |1/√n|1|R/n|G|n|
| MLP pre-norm gain/shift |1|1|R|G|1|
| MLP up, optional gate, down |1/√n|1|R/n|G|n|
| ordinary active branch biases if present |1|1|R|G|1|
| final norm gain/shift |1|1|1|1/n|1|
| untied LM head weight |1|1/n|1|1/n|1|
| separate additive logit bias if present |1|1|1|1|1|

Both attention and MLP skip additions multiply only their new branch by L^(-α); skip coefficient 1. No B,T factors on these or attention temperature. Gauge check: moving a factor s into θ scales std and η by s, divides multiplier, ε and λ by s (chain rule plus unchanged ηλ). Hence a multiplier-free head is (1/n,1,1/n,1,n). No n,L powers on β's.

## Stochastic time on top of each row

Let K = T/B updates in ratio units, h = 1/K. Fixed per-run B and LR (or heuristic same schedule shape in fractional time), dense exposure, independent sampled sequences or bounded fixed correlations within an example, batch **mean**. Write per-coordinate g = G(μ + σ z), zero-mean unit-RMS z with weak temporal dependence, σ ∝ B^(-1/2). Assume finite moments, regular dynamics, stable normalized noise law, noise-dominated second moments σ ≫ |μ| over the range, no extra T dependence of the single-example noise at comparable states. For sparse lookups this is a moment estimate with fixed occurrence probabilities; near-empty rows or very short EMA windows can violate the approximation.

- ε tracks sqrt(v_hat) ∼ G σ, **not** the RMS of the filtered first moment. Thus extra B^(-1/2) T^0. Extending an experiment at fixed B does not change the first batch distribution or introduce T in the conditional noise floor.
- Write η = η_width,depth × u. With denominator scale G σ and quasi-stationary preconditioning, accumulated noise variance in local units is order K u² (EMA on noise has unit DC gain; for a slow window comparable to K, still K times a shape constant at fixed window fraction). Choose K u² constant: u = √(B/T). At fixed T this also preserves accumulated signal K u μ/σ. Equivalently for batch-only changes, keep ση, εη and (1−β_i)/η² constant with n,L fixed. For variable T the signal scales like √T at fixed μ; **not** invariance of the full SDE. This is a fixed diffusion horizon convention, not a theorem about optimal LR or the only possible duration law.
- Shrink over K steps is approximately exp(−Kηλ) at small ηλ. Need the extra λ factor 1/(K u) = √(B/T). A separately specified per-step shrink ηλ would instead take B/T.
- Slow moments: keep K(1−β_i) constant, i.e. (1−β_i)' = (1−β_i) B/T for each i=1,2. Discrete exact retention would use β_i' = β_i^(B/T) since β_i'^K' = β_i^K_base; the gap rule is first order near one and invalid if it makes β negative. These are not powers multiplying β itself. Primary prediction: slow/slow, as in the two-slow-moment SDE. Hybrid (fast m, slow v): β1 fixed in steps, only gap 2 gets B/T. Fixed step memories: neither gap changes. If a memory is specified in fixed tokens rather than training fractions its gap instead gets B alone. These choices do not follow from the graph; fast clocks need a short-memory approximation, not the two-slow-moment theorem.

| quantity (all groups) | B exponent | T exponent |
|---|---:|---:|
| init, forward, residual |0|0|
| η |1/2|−1/2|
| ε |−1/2|0|
| λ |1/2|−1/2|
| slow 1−β1, slow 1−β2 (each) |1|−1|
| fixed step gap |0|0|
| number of steps |−1|1|

Diagnostic: B,T both ×4 leaves steps, LR, decay and slow gaps unchanged, but halves ε. An alternative convention holding εη constant even across duration instead gives √(T/B), hence unchanged ε in this diagnostic and ε/σ growing like √T. It is not the same damping criterion.

## Source checks (all under docs/papers/, anchors in those files)

- tp5.md §4 Table 8 [TP5.tex:1033–1061], §2 Def. 4.1 [519–523]: vector gauge, Adam LR and attention convention. tp4b.md §2.4 [TP4b.tex:489–493] puts **ε²** inside the root; same units, not the exact denominator assumed here.
- completep.md §§4.2–4.3 [app:82,113–123,131–137,181–184,207–224]: depth targets, hidden WD and layerwise ε strategy (use the actual final skip path for the final norm). adamw_wd.md §4 [L:407–413,868–877,955–966]: lifetime and learned weight interpretation.
- adaptive_sde.md §§1–5 [prelim:48–77,228–230; sde:171–203; sqrt_scaling:8–10,48–55]: batch rule and scope. Uses lagged v, slow moments, regular noisy oracle and positive-time matching; not a duration or WD theorem, nor a guarantee for this discrete GPT.
- complete_d_p.md §§4.1–4.3 [tab:39–61; cdp:99–104,147–154,173–174] and §5 [app:176–186]: iso-horizon motivation, multiplier-free output, embedding ε, LR/WD √(B/T), both gaps B/T and **alternative** ε √(T/B) with their D = our T. I use steps T/B by token accounting, not the inconsistent printed batch-step line. No fitted exponents or constants.
