# Loop-μP: Residual Scaling and Hyperparameter Transfer in Looped Transformers
arXiv 2606.18524v3 · Shaowen Wang, Bingrui Li, Tansheng Zhu, Ge Zhang, Wenhao Huang, Shen Yan, Jian Li · source: references/papers/loop_mup/seed.tex (single file, bibliography inlined)

Anchor convention: `[s:N]` = line N of `seed.tex`. Figures (PDF) were not read; figure numbers quoted below come from captions and prose. The source arrives comment-stripped; nothing dead is transcribed.

## 1. Scope and setting

- A stack of $L$ distinct layers reused for $N$ loops (executed depth $NL$, parameters of $L$) [s:357]. Question: how branch multiplier and learning rate scale with $N$ (and with $L$).
- Theory model: width-$n$ MLP, scalar input and output, mean-subtracted branch, trained hidden matrices, frozen input/readout [s:736-749] [s:765]. Variants: one shared matrix [s:716], a branch of fixed depth $k$ shared over loops [s:1755-1790], $L$ distinct blocks looped $N$ times [s:1821-1873].
- Optimizers: SGD (proofs) and entrywise maps including Adam (under assumptions) [s:774] [s:4357-4386].
- Proved: the classification claims for **linear** networks with SGD; nonlinear activations and Adam are "justified" under extra assumptions [s:646-647] [s:2251-2254] [s:4249-4256]. Attention and normalization are outside the theory [s:2255].
- A training routine has a finite horizon $T$ and does not depend on $n$ or $N$ (or $L$) [s:1565-1567] [s:2028].
- Experiments: pre-LN Transformer language models [s:973-975].

## 2. Notation and definitions

- $c_N=aN^{-\alpha_N}$, constant $a>0$ [s:739]; with depth, $c=aN^{-\alpha_N}L^{-\alpha_L}$ [s:1841].
- Model (one block): $h^r=W x^{r-1}$, $x^r=x^{r-1}+c_N\,\mathrm{MS}(\phi(h^r))$, $f=V^\top x^N$, $\mathrm{MS}(z)=z-\mathbf 1\mathbf 1^\top z/n$ [s:740-749].
- μP init: $U_i\sim\mathcal N(0,1)$, $V_i\sim\mathcal N(0,n^{-2})$, $W_{ij}\sim\mathcal N(0,n^{-1})$; limits $n\to\infty$ then $N\to\infty$ [s:758-761]. Stack: $n\to\infty$, then $L\to\infty$, then $N\to\infty$ [s:1854-1855].
- Update (one block): $\tilde G_t=nN^{\alpha_N-1}G_t$, $W_{t+1}=W_t-\eta n^{-1}N^{-\gamma_N}Q_t(\tilde G_0,\dots,\tilde G_t)$; $G_t$ is the full shared gradient [s:766-777]. Stack: $\tilde G^l=nN^{\alpha_N-1}L^{\alpha_L}G^l$, step $\eta n^{-1}N^{-\gamma_N}L^{-\gamma_L}Q_t$ [s:1861-1869].
- Scales: $\nu_N=N^{1-\alpha_N}$, $s_N=N^{-\gamma_N}$, $\rho_N=\nu_N s_N$ [s:4290-4295]; $\nu_{N,L}=N^{1-\alpha_N}L^{1/2-\alpha_L}$, $s_{N,L}=N^{-\gamma_N}L^{-\gamma_L}$, $\rho_{N,L}=N^{1-\alpha_N-\gamma_N}L^{1-\alpha_L-\gamma_L}$ [s:3588-3595].
- Definitions: stable at init / during training [s:1572-1581]; nontrivial [s:1585-1588]; faithful (preactivations $\Theta(1)$) [s:1594-1596]; feature learning (state and preactivation change $\Theta(1)$ at every loop fraction) [s:1601-1606]; feature-diversity exponent $\kappa$: sup of $\kappa\ge0$ with increment $\Omega(\varepsilon^{1-\kappa})$ [s:1614-1623]; loop increment $D_N$ and $N$-rescaled depth increment $D_L$ [s:2074-2090].
- $m_n=n/n_{\rm base}$, $m_L=L/L_{\rm base}$ [s:957].

## 3. Assumptions

- Desiderata: stable init (states, preactivations, output $O(1)$, uniformly over loops) [s:790-792]; after one step, state and preactivation changes $O(1)$ and output change $\Theta(1)$ [s:840-843]; maximal depth feature diversity $N\|x^{1,(\lambda+\varepsilon)L}-x^{1,\lambda L}\|_{\rm rms}=\Theta(\sqrt\varepsilon)$ [s:1945-1949].
- Linear proofs: identity activation, no mean subtraction [s:2532-2560] [s:3557-3575]; mean subtraction does not change the limits [s:4390-4392].
- Nonlinear (Assumption `asm:one-block-nonlinear-limits` [s:4307-4353]): $\phi(0)=0$, $\phi\in C^2$ with bounded derivatives [s:4310]; joint width limits of the initialized and trained computation, a covariance lower bound, response and preactivation nondegeneracy, "integrated secant alignment" [s:4314-4350]. For Adam the response conditions must be assumed along Adam's direction [s:4357-4386].
- Stack case: the same assumptions block-indexed, uniform in $L$ [s:4885-4895].
- **Alignment across loop visits** is derived, not assumed, in the linear case: the shared gradient collects $N$ aligned terms [s:855] [s:3201-3206]. For nonlinear networks it enters through the assumed response conditions [s:4327-4350].

## 4. Rules / parameterization tables

### 4.1 Exponents

| setting | $(\alpha_N;\gamma_N)$ | $(\alpha_L;\gamma_L)$ | anchor |
|---|---|---|---|
| one shared block (any fixed branch depth $k$) | $(1;0)$ | — | [s:910-912] [s:1802-1804] |
| Loop-μP (stack) | $(1;0)$ | $(1/2;1/2)$ | [s:2093-2100] |

Branch multiplier $a/(N\sqrt L)$; raw SGD rate $\eta$; Adam coefficient on $Q_t$ (rescaled gradient) $\eta/(n\sqrt L)$; one-block: SGD $\eta$, Adam $\eta/n$ [s:913-914] [s:2126-2171].

### 4.2 Transformer recipe (`tab:loop-mup-recipe` [s:860-899])

Untied column is credited to CompleteP [s:863]; $\alpha_L\in[1/2,1]$ allowed, Loop-μP takes $1/2$ [s:960]. ‡ = "uses the loop-depth theory", † = "retains the untied recipe" [s:866].

| quantity | untied, $L$ | looped, $L\times N$ | anchor |
|---|---|---|---|
| Emb. init var† / LR† | $\sigma^2$ / $\eta$ | same | [s:879-880] |
| Pre-LN init var† | $\sigma^2$ | same | [s:881] |
| Pre-LN LR† | $\eta\,m_L^{\alpha_L-1}$ | same | [s:882] |
| Hidden init var‡ | $\sigma^2 m_n^{-1}$ | same | [s:883] |
| Hidden LR‡ | $\eta\,m_n^{-1}m_L^{\alpha_L-1}$ | same | [s:884] |
| Hidden bias LR† | $\eta\,m_L^{\alpha_L-1}$ | same | [s:885] |
| Hidden WD† | $\omega\,m_n$ | same | [s:886] |
| MHA / MLP residual‡ | $X+m_L^{-\alpha_L}F(\mathrm{LN}(X))$ | $X+N^{-1}m_L^{-\alpha_L}F(\mathrm{LN}(X))$ | [s:887-888] |
| Final-LN init var† / LR† | $\sigma^2$ / $\eta$ | same | [s:889-890] |
| Unemb. init var† / LR† | $\sigma^2$ / $\eta$ | same | [s:891-892] |
| Unemb. forward† | $XW^\top m_n^{-1}$ | same | [s:893] |
| AdamW $\epsilon$, residual blocks‡ | $\epsilon\,m_n^{-1}m_L^{-\alpha_L}$ | same | [s:894] |
| AdamW $\epsilon$, emb./unemb.† | $\epsilon\,m_n^{-1}$ | same | [s:895] |

Only the branch multiplier depends on $N$: no LR, $\epsilon$, init or WD carries $N$ [s:967].

Experiment instance (`tab:completep-loop-param` [s:2302-2341], $m_n=1$, $L_{\rm base}=12$): Pre-LN, hidden and hidden-bias LR $\eta_0m_L^{-1/2}$; embedding, final-LN, unembedding LR $\eta_0$; hidden WD $\omega_0$; residual $\epsilon m_L^{-1/2}$; emb./unemb. $\epsilon$; branches $aN^{-1}m_L^{-1/2}$; all init variances $\sigma_0^2$.

**Not specified:** SGD table for the Transformer; momentum/$\beta$ scaling; batch size, duration, sequence length, vocabulary, head count or experts as axes; any $N$ rule for Muon or other matrix optimizers.

## 5. Theorems, claims, lemmas

"Claim" environments are the paper's main statements; proofs are for linear SGD [s:2522-2528] [s:3549-3551], the nonlinear versions are labelled "Justification" [s:4601] [s:4819] [s:4841].

- `clm:one-block-initialization-stability`: stable at init iff $\alpha_N\ge1$ [s:1637-1639]; proof [s:3230].
- `clm:one-block-training-and-nontriviality`: given init stability, training-stable iff $\gamma_N\ge0$ and $\alpha_N+\gamma_N\ge1$; nontrivial iff $\alpha_N+\gamma_N\le1$ [s:1641-1648]; proof [s:3417].
- `clm:one-block-loop-mup-and-diversity`: at $(1,0)$ faithful, feature learning, $\kappa_N=0$ [s:1657-1660].
- Fixed branch depth $k\ge2$, given init stability: training-stable iff $\gamma_N\ge0$; nontrivial iff $\alpha_N+\gamma_N\le1$ **only inside the training-stable region** [s:1793-1800]; a $k=2$ counterexample with $(\alpha_N,\gamma_N)=(4,-1)$ changes its output after two SGD steps [s:3427-3444] [s:3544]. At $(1,0)$: faithful and feature learning at every internal preactivation, $\kappa_N=0$ [s:1808-1811].
- `clm:loop-depth-initialization-stability`: iff $(1/2-\alpha_L,\,1-\alpha_N)\preceq_{\rm lex}(0,0)$ (depth compared first) [s:2035-2037] [s:2028].
- `clm:loop-depth-training-and-nontriviality`: given init stability, training-stable iff $(-\gamma_L,-\gamma_N)\preceq(0,0)$ and $(1-\alpha_L-\gamma_L,1-\alpha_N-\gamma_N)\preceq(0,0)$; nontrivial iff the second $\succeq(0,0)$ [s:2044-2055]. Stable and nontrivial: $\gamma_L=1-\alpha_L$, $\gamma_N=1-\alpha_N$, and $\alpha_L=\tfrac12,\alpha_N\ge1$; or $\tfrac12<\alpha_L<1$, any $\alpha_N$; or $\alpha_L=1,\alpha_N\le1$ [s:1929-1938].
- `clm:loop-depth-distinguished-point`: the only point of that region with nondegenerate initialization loop increments and $\kappa_L=1/2$ is Loop-μP; there $D_N=\Theta(\varepsilon)$, $D_L=\Theta(\sqrt\varepsilon)$ [s:2093-2110].

## 6. Derivation logic

- **Init.** Shared matrix: all $\binom Nm$ choices of $m$ residual terms give the same $W^mU$, so the squared norm is $\sum_m\binom Nm^2c^{2m}$; untied: $(1+c^2)^N$. The linear term is $Nc$ shared vs $\sqrt N c$ untied [s:795-810].
- **Gradient.** Backward signals carry $1/n$; $N$ aligned terms times $c_N$ give $G\sim\nu_N/n$, hence the rescaling $nN^{\alpha_N-1}$ [s:852-857].
- **Step.** The first loop's $\Delta h^1=\Delta W\,U\zeta$ has scale $s_N$, so $\gamma_N\ge0$; the output change scales as $Nc_Ns_N=a\rho_N$, so $\alpha_N+\gamma_N=1$ [s:902-912].
- **Stack.** Init: $\sqrt L c$ per cycle, coherent over $N$ cycles [s:1887-1900]. Stability and nontriviality leave a region [s:1929-1940]; depth feature diversity selects $\alpha_L=1/2$, then $\alpha_N=1$ [s:1952-1955].

## 7. Empirical claims

- Init and first step (AdamW, loop factors $1,N^{-1/2},N^{-1},N^{-3/2}$, $N\le64$, 10 seeds, random tokens): without scaling the looped norm grows linearly in $N$; only $N^{-1}$ keeps both norm and one-step change roughly constant [s:997-1026].
- LM: FineWeb-Edu, $d=768$, 12 heads, $L\in\{12,24,48\}$, $N\in\{1,2,4,8\}$, 10B tokens, 20k steps, AdamW $(0.9,0.95)$ [s:2270-2290]; $a=1$, $\eta_0=1.25\times10^{-3}$, $\sigma_0=0.02$, WD 0.1, $\epsilon=10^{-8}$, single seed [s:2363-2371].
- Under $N^{-1}$ the best $\eta_0$ stays $1.25\times10^{-3}$ for every $N$ and $L$; without a loop factor it falls to $7.5\times10^{-4}$ at $N=8$; under $N^{-3/2}$ it rises to $3\times10^{-3}$; under $N^{-1/2}$ it moves at $N\ge4$; $N^{-1}$ has the lowest best loss at every $N>1$ [s:1042-1051].
- With LR $\times m_L^{-1/2}$ the best base LR is the same at all depths [s:1053-1056].
- After training, pass increments remain positively correlated except with the final pass [s:1079-1083]; final residual norm varies by at most 1.33× across $N$ within a depth [s:1086-1089].

## 8. Reference code

None linked.

## 9. Notes (ours)

### 9a. Errors and inconsistencies

1. **VERIFIED (internal inconsistency, minor).** "Loop-μP combines this loop factor with either depth exponent" [s:708], against Loop-μP being defined with $\alpha_L=1/2$ only [s:865] [s:960] [s:2093-2100]. Moreover for $\alpha_L>1/2$ all initialization loop increments vanish [s:4021] and stability plus nontriviality do not single out $\alpha_N=1$ [s:1929-1938], so the stack theory does not select the table's $N^{-1}$ for $\alpha_L\in(1/2,1]$.
2. **SUSPECTED (overstated scope).** "Only the branch multiplier $1/N$ with an $N$-independent learning rate keeps the forward pass stable and the updates maximal" [s:707] holds for the one-block theorem. The paper's own stack region allows any $\alpha_N$ for $\tfrac12<\alpha_L<1$ [s:1929-1938]: e.g. $(\alpha_N,\alpha_L;\gamma_N,\gamma_L)=(0,\tfrac34;1,\tfrac14)$ passes both claims [s:2035-2055] (no loop factor; Adam coefficient $\propto N^{-1}$, raw SGD rate $\propto N^{-2}$), as does $(2,\tfrac12;-1,\tfrac12)$. Only the additional feature-diversity criteria exclude them [s:2093-2100]. The first example rests on $L\to\infty$ before $N\to\infty$: at fixed $L$ its forward increment $\propto NL^{-1/4}$ grows with $N$.

### 9b. Against our files

Agreements:
- Untied column vs `docs/papers/completep.md:61-77`: same cells.
- Coherence of tied layers: `tensor_engine/roles.py:162-167` reads depth-tied layers' propagated changes as adding coherently ($L$, not $\sqrt L$), the paper's mechanism [s:795-810]; `tensor_engine/solve.py:9249-9254` states it (near-identical inputs taken, not derived; claim `RESIDUAL_DEPTH_SUMS`, `tensor_engine/claims/rule_bundles.py:307`).
- `tests/test_hyper_depth_tied.py:27-43`: a tied hyper-residual stack whose writes read the embedding, with depth-independent init, has no derivation at $L^{-1/2}$ (tested for Adam, Muon and SGD); its derivation at $L^{-1}$ is tested for Adam only, consistent with $\alpha_N\ge1$ [s:1637-1639].

Other cells:
- One tied block at depth $N$ (Adam): the engine derives every recorded one-block cell, branch $N^{-1}$ and no $N$ in init, LR, $\epsilon$ or WD (`tests/references.py` `LOOP_MUP_ONE_BLOCK`, `tests/test_depth_tied.py`).
- WD: the paper's hidden WD has no depth factor [s:886], the CompleteP cell already recorded at `tests/references.py:186-194`.
- The engine has no depth feature-diversity desideratum (the one that selects $\alpha_L=1/2$ [s:1945-1955]).

Gaps (what the engine cannot express):
- **One tied block in the Graph IR only.** `Graph.tie_depth` shares a parameter across every layer of its stream's block (`tensor_engine/graph.py:582-591`), so the one-block loop axis is expressible there as the depth axis. First-step constants are refused for it (`tensor_engine/step_constants.py:2043-2045`).
- **The frontend cannot trace looped depth.** Depth is found from parameters a deeper build adds (`tensor_engine/frontend.py:4393-4397`), and a loop count adds none; a parameter shared between repeated blocks is refused (`frontend.py:4445-4447`; one held outside the stack and read by every block is tied, `frontend.py:5506-5513`, but adds no loop axis), and blocks must execute once (`frontend.py:4486-4488`). See also `docs/todo.md:1715-1719`.
- **$L$ distinct $\times$ $N$ tied, the paper's Loop-μP, is not expressible:** `tie_depth` shares across all layers of a stream, with no second depth axis along which layers stay independent, and the frontend refuses nested stacks (`frontend.py:4353`).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`loop_mup/seed.tex`:

```tex
Pre-LN LR$^{\dagger}$ & $\eta\,\dterm{m_L^{\alpha_L-1}}$ & $\eta\,\dterm{m_L^{\alpha_L-1}}$ \\ % [s:882]
Hidden init.\ var.$^{\ddagger}$ & $\sigma^2\,\wterm{m_n^{-1}}$ & $\sigma^2\,\wterm{m_n^{-1}}$ \\ % [s:883]
Hidden LR$^{\ddagger}$ & $\eta\,\wterm{m_n^{-1}}\,\dterm{m_L^{\alpha_L-1}}$ & $\eta\,\wterm{m_n^{-1}}\,\dterm{m_L^{\alpha_L-1}}$ \\ % [s:884]
Hidden bias LR$^{\dagger}$ & $\eta\,\dterm{m_L^{\alpha_L-1}}$ & $\eta\,\dterm{m_L^{\alpha_L-1}}$ \\ % [s:885]
Hidden WD$^{\dagger}$ & $\omega\,\wterm{m_n}$ & $\omega\,\wterm{m_n}$ \\ % [s:886]
AdamW $\epsilon_{\mathrm{opt}}$, residual blocks$^{\ddagger}$ & $\epsilon_{\mathrm{opt}}\,\wterm{m_n^{-1}}\,\dterm{m_L^{-\alpha_L}}$ & $\epsilon_{\mathrm{opt}}\,\wterm{m_n^{-1}}\,\dterm{m_L^{-\alpha_L}}$ \\ % [s:894]
The branch multiplier is therefore $a/N$. % [s:912]
Apart from the branch multiplier, the two columns share the same initialization, learning-rate, weight-decay, and AdamW $\epsilon_{\mathrm{opt}}$ rules, so a model tuned at $N=1$ can be looped by rescaling only its residual branches. % [s:967]
\begin{claim}\label{clm:one-block-initialization-stability} % [s:1637]
A parameterization is stable at initialization if and only if $\alpha_N\ge1$. % [s:1638]
\end{claim} % [s:1639]
```
