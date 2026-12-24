# Hyperparameter Transfer with Mixture-of-Experts Layers
arXiv 2601.20205v3 · Tianze Jiang, Blake Bordelon, Cengiz Pehlevan, Boris Hanin · source: references/papers/moe_dmft/ICML_Paper.tex (the `toplevel` file of `00README.json`; `\input`s `packages.tex` and, at [M:896], `DMFT.tex`)

Anchors: `[M:N]` = `ICML_Paper.tex:N`, `[D:N]` = `DMFT.tex:N`. Dead text, not transcribed: `%` lines, the commented block [M:199-231] and `\iffalse` [M:585-612] (an older DMFT section).

## 1. Scope and setting

- Decoder-only pre-LN Transformer LM whose FFN layers are sparse MoE layers [M:274-288]; optimizer standard Adam [M:317] (experiments $\beta_1,\beta_2=0.9,0.95$, $\epsilon=10^{-12}$ [M:735]).
- Scaling axes: depth $L$, width $n_{\rm embd}$, expert width via $\alpha_{\rm ffn}\in\Omega(1)$, expert count $n_{\rm exp}$ [M:363], at **fixed sparsity** $\kappa=n_{\rm act}/n_{\rm exp}$ (not fixed $n_{\rm act}$) [M:331-333]. No batch-size, Adam-$\beta$ or LR-schedule rules [M:670]; weight decay discussed, not used [M:774].
- Heuristic $\mu$P / CompleteP derivation of the MoE rows [M:361-492]; CompleteP [Dey et al.] taken unchanged for depth and width [M:288, M:367]; DMFT of a simplified model (MoE residual layers only, no attention, gradient flow) [D:2, M:545-555].
- Empirical: transfer of base LR and base init std at a fixed token budget [M:147, M:637].

## 2. Notation and definitions

- Block: $h^{(2\ell+1)}=h^{(2\ell)}+\frac1L f_{\rm MHSA}({\rm LN}(h^{(2\ell)}))$, $h^{(2\ell+2)}=h^{(2\ell+1)}+\frac1L f_{\rm MoE}({\rm LN}(h^{(2\ell+1)}))$ [M:281-285].
- $f_{\rm MoE}(h)=\frac1{n_{\rm act}}\sum_{i\in A(h)}g_i(h)E_i(h)$, $g_i=\sigma(r_i)$ (sigmoid, not renormalised), $r_i=(W^{(i)}_{\rm router})^Th$, $W^{(i)}_{\rm router}\in\mathbb R^{n_{\rm embd}}$ [M:289-296].
- $A(h)={\rm top}_{n_{\rm act}}\{g_i(h)+b_i\}$; the biases $b_i$ are trainable and only affect hard routing [M:298-307].
- $E_i(h)=W^{(i)}_{\rm down}\phi((W^{(i)}_{\rm up})^Th)$, hidden size $\alpha_{\rm ffn}n_{\rm embd}$; $W_{\rm up},W_{\rm down}\in\mathbb R^{n_{\rm embd}\times\alpha_{\rm ffn}n_{\rm embd}}$ [M:309-311].
- Router matrices get gradients only through $g_i$; $A(h)$ is treated as no-grad [M:317].
- Load balancing (auxiliary-loss-free): $b_i\leftarrow b_i-\eta_{\rm bias}({\rm Load}_i-\kappa)$, ${\rm Load}_i$ the batch share of tokens routed to expert $i$ [M:318-326].
- $\theta\in\Theta(C)$ for $\theta\in\mathbb R^k$ means $\|\theta\|_2^2\in\Theta(kC)$; $\overline{\nabla W}$ is the normalised Adam step, approximated by SignGD [M:371-372].
- DMFT shorthand: $K=n_{\rm act}$, $E=n_{\rm exp}$, $N=n_{\rm embd}$, $N_e=\alpha_{\rm ffn}N$; $\nu=E/N$, $\alpha_\star=N/(N_eEL)$ [D:4, D:98].

## 3. Assumptions

- Max-update condition per component: for $z\in\{f_{\rm MoE},E_i,h_{\rm up},g_i\}$, $\eta_W\overline{\nabla W}\,\partial z/\partial W=\Theta(1)$, separately per parameter group [M:374-381].
- "LLN" alignment $\cos(v,w)\in\Theta(1)$ between (pre-activation or its change) and (weight update or weight); random vectors give $O(1/\sqrt d)$ [M:382-386].
- $\sigma'\in\Theta(1)$, $h\in\Theta(1)$ from pre-LN [M:389-395]; $\phi'\in\Theta(1)$ [M:461].
- Fixed $\kappa$: each expert sees $\kappa B$ tokens of a batch of $B$ (assuming balance), attention and router see $B$; HPs are not expected to transfer across $\kappa$ [M:337].
- DMFT: $N,E,N_e,L\to\infty$ with $K=\kappa E$ and $\lim N/(N_eLE)=\alpha_\star<\infty$, specialised to $\alpha_\star=0$ [D:9-13]; gradient flow [D:2]; all initial weights unit variance (in the DMFT gauge) except the router $r_k(0)=0$, with random initial biases $b_k(0)$ [D:16].

## 4. Rules / parameterization tables

### 4.1 Full table `table: moe scaling complete` (per layer) [M:696-726]

| Parameter group | Dimension | Init std $\sigma$ | LR $\eta$ | Adam $\varepsilon$ | tex |
|---|---|---|---|---|---|
| Embedding and un-embedding | $V\times n$ | $1$ | $1$ | $n^{-1}$ | [M:705] |
| LayerNorm (scale and bias) | $2n$ | $1$ | $1$ | $1$ | [M:707] |
| Attention $W_Q,W_K,W_V,W_O$ | $n\times4n$ | $n^{-1/2}$ | $n^{-1}$ | $n^{-1}L^{-1}$ | [M:709] |
| Router $W^{(i)}$ | $n\times n_{\rm exp}$ | $n^{-\gamma}$, $\gamma\ge1/2$ | $n^{-1}$ | $n^{-1}L^{-1}$ | [M:711] |
| Expert bias $b_i$ | $n_{\rm exp}$ | $0$ | $1$ | N/A | [M:713] |
| Expert up | $n\times\alpha n$ | $n^{-1/2}$ | $n^{-1}$ | $n^{-1}L^{-1}\alpha^{-1}$ | [M:715-716] |
| Expert down | $n\times\alpha n$ | $n^{-1/2}\alpha^{-1}$ | $n^{-1}\alpha^{-1}$ | $n^{-1}L^{-1}\alpha^{-2}$ | [M:718] |
| All other biases | | $1$ | $1$ | $L^{-1}$ | [M:720] |

($n=n_{\rm embd}$, $\alpha=\alpha_{\rm ffn}$; every entry is a scaling factor.) The main-text table `table: moe scaling` gives the router, bias and expert init/LR rows with the same values [M:348-353]. Branch multiplier $1/L$ on both residual blocks [M:281-285]. No entry has a factor in $n_{\rm exp}$ or $\kappa$; no LR or init entry has a factor in $L$. In the constant-tuning discussion of the MoE groups all weight multipliers are taken to be one [M:781].

Not specified: whether the un-embedding keeps a forward multiplier in $n$; weight decay per group; batch or duration factors; how $\varepsilon$ factors compose with the fixed $10^{-12}$ of the experiments. Non-FFN and LN HPs are referred to Table 1 of Dey et al. [M:738]. Experiments use tied embeddings and learned position embeddings [M:739], a fixed $d_{\rm head}=64$ with head count $\propto n_{\rm embd}$, and attention logits $QK^T/d_{\rm head}$ [M:736-737]. No derivation of the $\varepsilon$ column appears in the source.

### 4.2 Router [M:389-410]

- Desideratum: $h^T\Delta W^{(i)}_{\rm router}=\Theta(1)$ [M:390-396]. Rule: $\eta_{\rm router}\in\Theta(1/n)$ [M:405-407].
- Init: $g_i\in O(1)$ needs $W^{(i)}_{\rm router}\in\Theta(n^{-\gamma})$, $\gamma\ge0.5$; no practical effect observed unless too large; all main-text experiments use $\gamma=1$ [M:408-410].

### 4.3 Expert bias [M:439-450, M:744-760]

- Desideratum: each bias step changes $|A_t(h)\setminus A_{t+1}(h)|\in\Theta(n_{\rm act})$ [M:442-444].
- Rule: init $0$, $\eta_{\rm bias}\in\Theta(1)$ [M:447-450]; justified by a simulation with random logits, biases and bias increments [M:745-760].

### 4.4 Expert MLP [M:452-492]

- Desiderata: $W_{\rm up}^T\Delta h$, $h^T\Delta W_{\rm up}$, $W_{\rm down}\Delta h_{\rm up}$, $\Delta W_{\rm down}\phi(h_{\rm up})$ all $\Theta(1)$ [M:462-466].
- $\sigma(W_{\rm up})=n^{-1/2}$, $\eta(W_{\rm up})=n^{-1}$, $\sigma(W_{\rm down})=\alpha^{-1}n^{-1/2}$, $\eta(W_{\rm down})=\alpha^{-1}n^{-1}$ for all $i$ [M:484-490].
- The $\alpha^{-1}$ down init is noted as distinct from fan-in init; heuristic: at $n=1$ treat $\alpha$ as the width of a mean-field two-layer MLP [M:491].

## 5. Theorems, lemmas, propositions, corollaries

None (no theorem environments). The statements made as results, all derived by a saddle-point / path-integral argument rather than proved:

- A limit of the training dynamics exists under gradient flow as $N,E\to\infty$ at constant $\kappa$, also with $N_e,L\to\infty$ while $N/(N_eEL)$ stays bounded [M:555-556].
- With $N,E,N_e\to\infty$ and $\alpha_{\rm ffn}\in\Theta(1)$ the dynamics do not depend on $\alpha_{\rm ffn}$ [M:571]; joint scalings with $\alpha_\star=0$ give identical dynamics [M:573].
- $L\to\infty$ gives a neural ODE per residual neuron if $\alpha_\star=0$, possibly a neural SDE if $\alpha_\star>0$ [M:576, D:261-265].
- $N_e$ need not diverge: for $N,E\to\infty$ the output obeys a deterministic evolution depending on $N_e$ but not on $\nu=E/N$ [M:579].
- Error estimate (heuristic) $|f-f_\infty|=\mathcal O\big(N^{-1/2}+E^{-1/2}+N_e^{-1}+\tfrac{N}{N_eEL}+L^{-1}\big)$ [D:283-286]; with $E\sim N$, $L\sim N_e\sim\sqrt N$ and $P=NEN_eL\sim N^3$, $\mathcal O(P^{-1/6})$ [D:287-291].

## 6. Derivation logic / heuristics

1. **Router LR:** LLN alignment of $h$ and $\Delta W_{\rm router}$ turns $h^T\Delta W=\Theta(1)$ into $\eta=\Theta(1/n)$ [M:397-407].
2. **Up:** alignment of $h$ with each update row gives $\|\Delta(W_{\rm up})_j\|\in\Theta(n^{-1/2})$ [M:467-470]; $\|W_{\rm up}^T\Delta h\|\approx\|\Delta h\|\,\|W_{\rm up}\|_{\rm op}\in\Theta(\sqrt{\alpha n})$ with $\|W_{\rm up}\|_{\rm op}\approx\sqrt{\alpha n}\,\sigma$ gives $\sigma=n^{-1/2}$ [M:471-479].
3. **Down:** same alignment for the LR; $\|W_{\rm down}\Delta h_{\rm up}\|\approx\sqrt{\alpha n}\cdot\sqrt{\alpha n}\,\sigma$ set to $\Theta(n^{1/2})$ gives $\sigma=\alpha^{-1}n^{-1/2}$ [M:479-483].
4. **DMFT:** residual update $h^{\ell+1}=h^\ell+\frac{\sqrt N}{LN_eE}\sum_{k=1}^E\sigma_kW^{\ell,2}_k\phi(h^\ell_k)$, $h_k=W^{\ell,1}_kh^\ell/\sqrt N$, readout $f=\frac1{\gamma_0N}w^L\cdot h^L$ [D:22-34]; $\sigma_k=1_{q\ge q_\star(\kappa)}\sigma(p_k)$ with $q=\sigma(p)+b$ and $[1_{q\ge q_\star}]=\kappa$ [D:185-192].
5. Limit equations: residual $h^{\ell+1}=h^\ell+L^{-1}u^\ell+L^{-1}\!\int[\bar R_{\phi\xi}+\gamma_0\,p\,\Delta\,M_{\sigma\sigma C_\phi}]g^{\ell+1}$ and its backward analogue, with $u^\ell\sim\mathcal{GP}(0,\alpha_\star LM_{\sigma\sigma C_\phi})$ [D:201-209]; router preactivation, bias $b(t)=b(0)+\gamma_0\int(\kappa-\mathbb E_x1_{q\ge q_\star})$ and expert output overlap $\mathcal A$ per expert [D:214-221]; per-neuron processes within an expert [D:226-236]. Three levels of mean field: residual neurons, experts, neurons within an expert [M:557-566].

## 7. Empirical claims

- Fixed-token runs: about 1B tokens, 2000 batches of 500K, context 1024, 1000-step linear warmup then constant LR [M:637]. FineWeb at $\kappa=1/4$, C4 at $\kappa=1/12$ [M:634-635]. Base $n=512$, $L=8$, $(n_{\rm exp},n_{\rm act})=(4,1)$, $\alpha=1$; 20M to 1.8B parameters, one dimension at a time [M:239]; combined scaling up to 2.54B total / 944M active [M:858].
- Base LR and base init std transfer across width, depth, expert count and expert size at fixed $\kappa$ [M:642-644]; early loss curves collapse across width, expert count and expert size [M:646-649].
- Constant multipliers were needed for stability, tuned on the base model: attention QKV LR $1/16$, attention V init $1/16$, router LR $1/16$, MLP-down init $1/4$, MLP-down LR $1/16$ [M:639, M:777-785].
- Fan-in down init ($\alpha^{-1/2}$) breaks early-loss invariance in $\alpha$; $\alpha^{-1}$ keeps it [M:821, M:843].
- With top-1 fixed and more experts ($\kappa\to0$) the optimal LR does not transfer [M:836].
- Weight decay: the paper cites both constant $\eta\lambda$ and a constant "effective EMA timescale" $\tau=T\eta\lambda$ ($T$ steps), which conflict when $T$ grows with the model [M:770-772]; at $T=2000$ non-zero decay did not significantly beat zero, so main experiments use none [M:774].
- More, smaller experts beat fewer, larger ones at fixed parameter count [M:660-662].

## 8. Reference code pointers

No repository link; "see the supplementary materials for empirical implementation details" [M:743]. Setup follows nanoGPT [M:734]. The bias-LR simulation is inline [M:747-759].

## 9. Notes (ours, not the paper's)

### 9a. Errors and inconsistencies

1. **VERIFIED: init notation.** Under [M:371], $W\in\Theta(n^{-\gamma})$ means mean square $n^{-\gamma}$, i.e. std $n^{-\gamma/2}$; [M:408] uses it with $\gamma\ge0.5$ for $g_i\in O(1)$, while the tables call $n^{-\gamma}$ the std [M:350, M:711]. Under [M:371] with $\gamma=1/2$, $h^TW\sim\sqrt n\,n^{-1/4}$ diverges; the tables' std reading is the consistent one.
2. **VERIFIED: router-LR step.** [M:399] states $\|\Delta W_{\rm router}\|\in\Theta(\sqrt n)$; with that and LLN alignment $h^T\Delta W=\Theta(n)$, against [M:393]. The norm is that of $\overline{\nabla W}$; $\eta=1/n$ is unaffected.
3. **VERIFIED: independence of $\nu$ at finite $N_e$.** [M:579] takes only $N,E\to\infty$ and says the output does not depend on $\nu=E/N$. The residual noise there has variance $\alpha_\star LM=M/(\nu N_e)$ [D:197, D:209], which depends on $\nu$; it drops out only if also $L\to\infty$ or $N_e\to\infty$.
4. **VERIFIED: DMFT and recipe initialise differently.** The DMFT needs random initial biases, its "main source" of expert disorder [D:16, D:223]; the recipe sets biases to zero [M:448, M:713]. Its $r_k(0)=0$ reduction [D:16] also does not cover $\gamma=1/2$, which [M:711] allows.
5. **SUSPECTED: the $\varepsilon$ column is unsupported.** The paper states no principle for Adam $\varepsilon$ and derives none of the entries: its derivation replaces Adam by SignGD, where $\varepsilon$ does not appear [M:372], and its experiments use a fixed "negligible" $\varepsilon=10^{-12}$ [M:735]. See 9b for what the entries look like against gradient scales.
6. **SUSPECTED: scope of the DMFT justification.** [M:666] says the whole recipe is "rigorously justified" by the DMFT "in a slightly simplified setup"; that setup is gradient flow without attention [D:2] or LN [M:547-553], the derivation is a saddle-point calculation, not a proof, and it derives no Adam LR or $\varepsilon$; and [M:675] calls a rigorous Adam treatment open.
7. **VERIFIED, typos:** doubled $\sum_k$ in $M_{\sigma\sigma C_g}$ [D:78]; kernel $H^\ell$ in the router equation is undefined ([D:215]; [D:58] has $C_h$); the snippet prints the overlap fraction and labels it symmetric difference [M:758]; "$L\cdot n_{\rm embd}$ total experts" should be $L\cdot n_{\rm exp}$ [M:886].

### 9b. Our files

- **No record of this paper** in `tests/references.py` or `docs/research/`. Its router LR ($n^{-1}$, Adam) equals `MUP_MOE_ROUTER_FIXED` in effective units, `COMPLETE_MUE_ROUTER` and both `MSSP_ROUTER_REGIME_*` (`tests/references.py:425-443`).
- **Router init.** Paper: std $n^{-\gamma}$, any $\gamma\ge1/2$, experiments $\gamma=1$ [M:408-410], same at all expert counts. `MUP_MOE_ROUTER_FIXED` effective $n^{-1}$ (`tests/references.py:425-427`); `COMPLETE_MUE_ROUTER` $n^{-1/2}$ (`:431-433`); MSSP $n^{-1}$ (I), $n^{-1/2}$ (III) (`:438-443`). Engine: $n^{-1}$ with fixed experts, $n^{-1/2}$ with experts $\propto$ width (`docs/findings_log.md:9485-9495`, `tests/test_routing.py:176-186`); both lie in the paper's range but the growing-expert value is not its $\gamma=1$ choice.
- **Router $\varepsilon$.** Paper $n^{-1}L^{-1}$ [M:711]. MSSP $L^{-1}$ (I), $M^{-1}L^{-1}$ (II, III) (`docs/papers/moe_mss.md:84`). Engine (multiplier-free, width exponents): $n^{-1/2}$ with fixed experts (`tests/test_routing.py:181`); with experts and top-k both $\propto$ width, the paper's fixed-$\kappa$ regime, $n^{-3/2}$ (MSSP III's $n^{-1}$ shifted by the init-to-trained gradient ratio $n^{-1/2}$, `tests/test_routing.py:202-209`, `tests/references.py:445-451`).
- **Expert down init in $\alpha$.** Paper $\alpha^{-1}$ [M:718]. `docs/papers/moe_mss.md:89` (expert layer 2): $N_e^{-1/2}$, i.e. $\alpha^{-1/2}$ at $N_e=\alpha N$, the fan-in init the paper's ablation rejects [M:843]. `docs/papers/mup_moe.md` §4.1 (experts as hidden weights, var $1/d_{\rm input}$) gives $\alpha^{-1/2}$ likewise, but derives width only. `docs/papers/complete_mue.md` Table 2: std $\propto(ah/d)^{1/2}$ with multiplier $d/(ah)$, effective $(a\alpha)^{-1/2}$ (with the route factor $a$ on normalised weights: $a^{1/2}\alpha^{-1/2}$ on the average of expert outputs), versus this paper's $\alpha^{-1}a^0$. Effective down LR $\propto\alpha^{-1}$ agrees with all three.
- **Expert LR.** Up $n^{-1}$ and down $(\alpha n)^{-1}$ equal MSSP's Adam rows $N^{-1}$, $N_e^{-1}$ (`docs/papers/moe_mss.md:87-91`).
- **Expert $\varepsilon$.** MSSP III: $N^{-1}M^{-1}L^{-1}$ for both layers (`docs/papers/moe_mss.md:88,92`). Under our convention that $\varepsilon$ tracks the gradient (MSSP's faithfulness, `docs/papers/moe_mss.md:38`; not a principle the paper states), with stream gradients $\Theta(1/n)$ the paper's own init scales give down-weight gradients no $\alpha$ dependence (paper: $\alpha^{-2}$) and up-weight gradients $\alpha^{-1}$ (paper agrees), and the $1/n_{\rm act}$ of the mixture would add an $n_{\rm exp}^{-1}$ at fixed $\kappa$ that neither row has.
- **LN / bias $\varepsilon$.** Paper $1$ (LN) and $L^{-1}$ (other biases), neither shrinking with $n$. MSSP pre-LN $N^{-1}L^{-1}$, final LN $N^{-1}$ (`docs/papers/moe_mss.md:73,101`); CompleteP, which the paper says it keeps unchanged [M:288], has no LN/bias $\varepsilon$ row, only residual-block $m_N^{-1}m_L^{-\alpha}$ and embedding $m_N^{-1}$ (`docs/papers/completep.md:76-79`).
- **Depth.** $1/L$ branches with depth-free LRs is CompleteP $\alpha=1$ (`docs/papers/completep.md` §4.1); the paper gives no $\alpha<1$ family.
- **Weight decay naming.** This paper's $\tau=T\eta\lambda$ [M:771] is the reciprocal of $\tau=B/(\eta\lambda D)$ in `docs/papers/power_lines.md:24` and of $\tau_{\rm EMA}$ in `docs/papers/completep.md:24`; holding either fixed is the same rule.
- **Per-expert data.** $\kappa B$ tokens per expert [M:337] is the engine's balanced exposure $k/N$ (`tensor_engine/primitives/route.py:31-33`, `tensor_engine/sde.py:81-108`), constant at fixed $\kappa$.
- **Engine coverage.** `route` expresses unnormalised top-k gating with a scale $c$ (`tensor_engine/primitives/route.py:3-10`); expert width and count are declared as `Dim` axes (e.g. `route.py:905-919`), so $\alpha_{\rm ffn}$ needs its own axis on the hidden dim. The expert bias is a non-gradient buffer there (`route.py:6-7`), so the engine has no $\eta_{\rm bias}$ rule and the load-balancing update is outside its optimizer calculus. No recorded engine derivation of this paper's $\alpha_{\rm ffn}$ rows (none in `tests/test_routing.py` or `tests/references.py`).
