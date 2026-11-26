# Don't be lazy: CompleteP enables compute-efficient deep transformers
arXiv 2505.01618v4 · Nolan Dey, Bin Claire Zhang, Lorenzo Noci, Mufan Li, Blake Bordelon, Shane Bergsma, Cengiz Pehlevan, Boris Hanin, Joel Hestness · source: references/papers/completep/main.tex (+ appendix.tex via `\input{appendix}` at main.tex:617). The TeX is gitignored and absent in the current checkout; this pinned transcription is the source used by `tests/references.py`.

Anchor convention: `[main:N]` = `main.tex:N`, `[app:N]` = `appendix.tex:N`. Both are relative to `references/papers/completep/`.

## 1. Scope and setting

- Architecture: decoder-only pre-LN transformer, untied embeddings, ALiBi, $\text{ReLU}^2$, $d_\text{head}=64$, FFN width $4N$ [main:156]. Theory is also stated for a generic residual network $\mathbf h^{\ell+1}=\mathbf h^\ell+L^{-\alpha}\mathcal F_\ell(\mathbf h^\ell;\bm\theta^\ell)$ [main:93, main:402].
- Optimizer: AdamW ($\beta_1=0.9,\ \beta_2=0.95,\ \epsilon=10^{-16}$ in experiments) [main:156]. Theory uses a SignGD-like proxy for Adam [app:60, app:141]. The paper says the desiderata apply to other optimizers too [main:412: "the desiderata below can be equally well applied to any optimizer"].
- Scaling axes: width $N$ and depth $L$ (a layer = 2 residual blocks, MHA + MLP [main:160]). Fixed token count in the theory; experiments also at fixed tokens-per-parameter (20 and 200 TPP) with batch size from a FLOP power law [main:276, app:321-324]. Batch size and duration are NOT parameterized (only tuned empirically) [main:585-587, app:98].
- Depth exponent family: $\alpha\in[\tfrac12,1]$. $\alpha=1$ is named CompleteP. SP and $\mu$P (no depth scaling) are also compared [main:98, main:179-181].
- Proved vs empirical: no theorem environments. Everything is a heuristic derivation (appendix "Scalings that Guarantee Our Desiderata", [app:17]) plus experiments. The CompleteP table extends prior work with bias/LN LR, AdamW $\epsilon$, weight decay [main:164].

## 2. Notation and definitions

- $N$ width (residual activations $h^\ell\in\mathbb R^N$); $L$ depth; $N_\text{base}=256,\ L_\text{base}=2$ [main:160-162]. $m_N=N/N_\text{base}$, $m_L=L/L_\text{base}$ [main:161]. At $m_N=m_L=1$ "all parameterizations are equivalent" [main:161]. With only $m_N=1$, SP equals $\mu$P (labelled "SP/$\mu$P") [main:163].
- $\sigma_\text{base}^2$ base init variance, $\eta_\text{base}$ base AdamW LR, $\lambda_\text{base}$ base weight decay, $\epsilon_\text{base}$ base AdamW $\epsilon$ (blue in Table 1) [main:172].
- "Hidden" = all linear layers in the transformer backbone [main:172].
- $\alpha$: residual-branch exponent, $L^{-\alpha}$ [main:93].
- Macros (preamble.tex): `\nlratio` = $N\!:\!L$ (width-to-depth ratio, preamble.tex:48). `\QB,\KB,\XB,\ZB,\WB` are used as bold matrices ($\mathbf Q,\mathbf K,\mathbf X,\mathbf Z,\mathbf W$); their definitions are not in the included files (`grep` finds none), so this is inferred from usage.
- Weights: embedding $\mathbf W^0$, unembedding $\mathbf W^L$, hidden $\mathbf W^\ell$, $\ell\in\{1,\dots,L-1\}$ [app:112, app:199-203].
- AdamW update $\Delta\bm\theta^\ell=-\eta^\ell\,\mathbf g^\ell_\text{AdamW}$ [main:405-407].
- $H^\ell\equiv\frac1N\|\mathbf h^\ell\|^2$ [app:27].
- Weight-decay time-scale $\tau_\text{EMA}=(\eta_\text{base}\lambda_\text{base}\,n_\text{steps})^{-1}$ [app:329].
- Linearization (Def. in text) [main:459-463]:
$$\mathbf h^{\text{lin},\theta}(\bm\theta,\bm\theta_0)=\mathbf h(\bm\theta_0)+\langle\nabla_{\bm\theta}\mathbf h(\bm\theta)|_{\bm\theta_0},\bm\theta-\bm\theta_0\rangle.$$
$\mathbf h$ is *linear* in $\bm\theta$ if $\mathbf h=\mathbf h^{\text{lin},\theta}$ [main:463].
- **Definition (lazy)**, `\label{def:lazy}` [main:465-473]: a layer $\mathbf h^\ell$ is lazy w.r.t. a subset $\theta\subset\{\theta_j\}_{j<\ell}$ if at finite depth and width $\mathbf h^\ell$ is not linear in $\theta$ and the change at initialization from updating only $\theta$ satisfies
$$\frac{|\Delta_\theta\mathbf h^\ell-\Delta_\theta\mathbf h^{\text{lin},\theta}_\ell|}{|\Delta_\theta\mathbf h^{\text{lin},\theta}_\ell|}=o(1),\quad N,L\to\infty.\qquad(\texttt{eq:lazy\_def})$$
- **Desideratum 1 (Stable Initialization)**, `des:init` [main:418-422]: for all $\ell\in[L]$, $\frac1N\|\mathbf h^\ell\|_2^2\in\Theta(1)$ and $f\in O(1)$, as $N\to\infty,L\to\infty$.
- **Desideratum 2 (Maximal Residual Stream Update)**, `des:mu` [main:446-452]: "Each residual block's weights should contribute order $1/L$ to feature movements, and each non-residual block should contribute constant order." Precisely: for all $\ell\in[L-1]$, each block's update $\bm\theta^\ell\mapsto\bm\theta^\ell+\Delta\bm\theta^\ell$ should contribute $\frac1N\|\Delta_{\bm\theta^\ell}\mathbf h^{\ell+1}\|_2^2\in\Theta(1/L)$. For embedding/unembedding: $\frac1N\|\Delta\mathbf W^0x\|_2^2\in\Theta(1)$ and $\frac1N\|\Delta\mathbf W^L\mathbf h^L\|_2^2\in\Theta(1)$.
- **Desideratum 3 (Complete Feature Learning)**, `des:cfl` [main:474-478]: neither the hidden layers $\{h^\ell\}_{\ell\in[L]}$ nor the model output $f$ are lazy w.r.t. any subset of model parameters.

## 3. Assumptions

None are labelled as such. The conditions the derivations use:

- Residual block $\mathcal F_\ell$ is "a fixed depth neural network" (bounded depth), only the number of blocks scales [main:403, main:554].
- $\alpha\in[0.5,1]$ is taken as given by prior work and derived from D1 ($\alpha\ge\frac12$) and $\mathcal F=\Theta(1)$ in $L$ ($\alpha\le1$) [main:404, main:454].
- Backward variables are strongly correlated across layers (chain rule $\mathbf g^\ell=\mathbf g^{\ell+1}+L^{-\alpha}\dot\phi(\mathbf h^\ell)\odot[(\mathbf W^\ell)^\top\mathbf g^{\ell+1}]$), so a sum over $L$ layers of $\mathbf v^\ell$ is $\Theta(L)$ [app:51-59, app:80].
- $\phi(h^\ell_j(t'))$ and $\phi(h^\ell_j(t))$ are random variables with $\Theta(1)$ correlation [app:76].
- Adam is treated as sign-GD; momentum "does not change the scaling with $N,L$" [app:64]. The $\epsilon\to0$ limit for LR derivation [app:211].
- Weight-decay derivation assumes $\Delta\phi(\mathbf h^\ell)$ is well behaved (induction hypothesis) and that the normalizer $\mathbf Z^\ell$ is $\Theta(1)$ because $g$ and $\phi(h)$ are $\Theta(1)$ in the previous iterate [app:160, app:169].
- Embedding init variance independent of input dimension because input is one-hot; "if the input data is dense, then we would require a pre-factor of $N_\text{in}^{-1/2}$" [main:159].
- Derivations are for finitely many data points and training steps [app:98]. Limitation: fixed token count [main:587].
- Attention logits use $\mathbf Q^\top\mathbf K/N$ for all parameterizations, "as proposed in" Yang et al. 2021 (TP5) "to account for correlation between $Q$ and $K$" [main:156-157] (text writes $/N$, not $/d_\text{head}$; exactly as printed).
- The engine fixture represents fixed $d_\text{head}$, the literal $1/N$ score factor, and ALiBi as a named fixed-table
  offset. The exponent-only graph records that the number of heads and FFN width grow with $N$; constants 64 and 4
  are below its resolution.

## 4. Rules / parameterization tables

### 4.1 Table 1 `tab:parameterization-summary` [main:168-243]

Caption [main:171-173]: "Summary of SP, $\mu$P, and $\alpha\in\{0.5,1\}$ for a pre-LN transformer language model." Width terms orange, depth terms green, tunable parameters blue. "*Hidden* refers to all linear layers in the transformer backbone." Footnote on embedding [main:159]: init variance independent of input dimension (one-hot). Footnote on $\epsilon$ [main:166]: thanks to Mlodozeniec et al. 2025 (Complete(d)P) "for finding typos in our Table AdamW $\epsilon$ emb. & unemb. prescriptions and mistakes in our official code"; the table and code "have been updated to reflect the $\epsilon_\text{base}\cdot m_N^{-1}$ prescriptions from Equation `eqn:adam_eps` and [TP4b]".

Columns: SP | $\mu$P | $\alpha\in\{0.5,1\}$ (a single column in which $m_L^{\pm\alpha}$ and $m_L^{\alpha-1}$ appear as formulas in $\alpha$). Every optimizer cell is for AdamW; the paper gives no SGD table.

| Row (TeX line) | SP | $\mu$P | $\alpha\in\{0.5,1\}$ |
|---|---|---|---|
| Emb. Init. Var. [183] | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ |
| Emb. LR (AdamW) [186] | $\eta_\text{base}$ | $\eta_\text{base}$ | $\eta_\text{base}$ |
| Pre-LN Init. Var. [190] | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ |
| Pre-LN LR (AdamW) [193] | $\eta_\text{base}$ | $\eta_\text{base}$ | $\eta_\text{base}\,m_L^{\alpha-1}$ |
| Hidden Init. Var. [197] | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2\cdot m_N^{-1}$ | $\sigma_\text{base}^2\cdot m_N^{-1}$ |
| Hidden LR (AdamW) [200] | $\eta_\text{base}$ | $\eta_\text{base}\cdot m_N^{-1}$ | $\eta_\text{base}\cdot m_N^{-1}\cdot m_L^{\alpha-1}$ |
| Hidden Bias LR (AdamW) [203] | $\eta_\text{base}$ | $\eta_\text{base}$ | $\eta_\text{base}\,m_L^{\alpha-1}$ |
| Hidden WD (AdamW) [206] | $\lambda_\text{base}$ | $\lambda_\text{base}\cdot m_N$ | $\lambda_\text{base}\cdot m_N$ |
| MHA Residual [210] | $\mathbf X^l+\text{MHA}(\text{LN}(\mathbf X^l))$ | $\mathbf X^l+\text{MHA}(\text{LN}(\mathbf X^l))$ | $\mathbf X^l+m_L^{-\alpha}\cdot\text{MHA}(\text{LN}(\mathbf X^l))$ |
| MLP Residual [213] | $\mathbf Z^l+\text{MLP}(\text{LN}(\mathbf Z^l))$ | $\mathbf Z^l+\text{MLP}(\text{LN}(\mathbf Z^l))$ | $\mathbf Z^l+m_L^{-\alpha}\cdot\text{MLP}(\text{LN}(\mathbf Z^l))$ |
| Final-LN Init. Var. [217] | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ |
| Final-LN LR (AdamW) [220] | $\eta_\text{base}$ | $\eta_\text{base}$ | $\eta_\text{base}$ |
| Unemb. Init. Var. [224] | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ |
| Unemb. LR (AdamW) [227] | $\eta_\text{base}$ | $\eta_\text{base}$ | $\eta_\text{base}$ |
| Unemb. Fwd. [230] | $\mathbf X^L\mathbf W_\text{unemb}^\top$ | $\mathbf X^L\mathbf W_\text{unemb}^\top\cdot m_N^{-1}$ | $\mathbf X^L\mathbf W_\text{unemb}^\top\cdot m_N^{-1}$ |
| AdamW $\epsilon$ (Residual blocks) [234] | $\epsilon_\text{base}$ | $\epsilon_\text{base}\cdot m_N^{-1}$ | $\epsilon_\text{base}\cdot m_N^{-1}\cdot m_L^{-\alpha}$ |
| AdamW $\epsilon$ (Emb. & Unemb.) [237] | $\epsilon_\text{base}$ | $\epsilon_\text{base}\cdot m_N^{-1}$ | $\epsilon_\text{base}\cdot m_N^{-1}$ |

Row-label notes (exactly as printed): there is no separate row for LN/bias *init* beyond "Pre-LN Init. Var." and "Final-LN Init. Var."; there is no "Hidden bias init" row; there is no weight-decay row for any non-hidden parameter; there is no depth factor in any WD cell; no row for $\epsilon$ of LN gains or biases (the $\epsilon$ rows are labelled "Residual blocks" and "Emb. & Unemb."); no depth factor on embedding/unembedding rows in any column.

### 4.2 Which cells depend on depth ($m_L$)

Cells containing $m_L$ (all in the $\alpha$ column; SP and $\mu$P columns have none):

| Cell | general $\alpha$ | $\alpha=1$ (CompleteP) | $\alpha=\tfrac12$ |
|---|---|---|---|
| Pre-LN LR | $\eta_\text{base}m_L^{\alpha-1}$ | $\eta_\text{base}$ (no depth dependence) | $\eta_\text{base}m_L^{-1/2}$ |
| Hidden LR | $\eta_\text{base}m_N^{-1}m_L^{\alpha-1}$ | $\eta_\text{base}m_N^{-1}$ | $\eta_\text{base}m_N^{-1}m_L^{-1/2}$ |
| Hidden Bias LR | $\eta_\text{base}m_L^{\alpha-1}$ | $\eta_\text{base}$ | $\eta_\text{base}m_L^{-1/2}$ |
| MHA residual multiplier | $m_L^{-\alpha}$ | $m_L^{-1}$ | $m_L^{-1/2}$ |
| MLP residual multiplier | $m_L^{-\alpha}$ | $m_L^{-1}$ | $m_L^{-1/2}$ |
| AdamW $\epsilon$ (residual blocks) | $\epsilon_\text{base}m_N^{-1}m_L^{-\alpha}$ | $\epsilon_\text{base}m_N^{-1}m_L^{-1}$ | $\epsilon_\text{base}m_N^{-1}m_L^{-1/2}$ |

Cells with no $m_L$ in any column (depth-independent): Emb. init var, Emb. LR, Pre-LN init var, Hidden init var, Hidden WD, Final-LN init var, Final-LN LR, Unemb. init var, Unemb. LR, Unemb. fwd, $\epsilon$ (Emb. & Unemb.). In particular, per the table, CompleteP ($\alpha=1$) has depth dependence only in the residual multiplier $m_L^{-1}$ and in the residual-block $\epsilon$ ($m_L^{-1}$); every LR is depth-independent, and the weight decay has no depth correction (stated explicitly at [app:184]). (Table 1 and the appendix disagree on Final-LN LR; see 9a.)

### 4.3 Appendix scaling statements (order-of-magnitude rules)

Hidden-weight LR [app:82]: $\eta^\ell=\eta_\text{base}N^{-1}L^{\alpha-1}$.

Bias, one-hidden-layer-block model with $f=\frac1N\mathbf W^L\phi(\mathbf h^L)$, $\mathbf h^{\ell+1}=\mathbf h^\ell+L^{-\alpha}[\mathbf W^\ell\phi(\mathbf h^\ell)+\mathbf b^\ell]$, $\mathbf h^1=\mathbf W^0\mathbf x$ [app:109-111]. Init: $\mathbf b^\ell\sim\mathcal N(0,\mathbf I)$; $\mathbf W^\ell\sim\mathcal N(0,1/N)$ for $\ell\in\{1,\dots,L-1\}$; $\mathcal N(0,1)$ for $\ell\in\{0,L\}$ [app:112]. Update sizes [app:113-115]:
$$\Delta W^\ell_{ij}=\Theta(N^{-1}L^{\alpha-1}),\quad\Delta b^\ell_i=\Theta(L^{\alpha-1}),\quad\ell\in\{1,\dots,L-1\}$$
and for Adam, [app:117-119] $\eta_{W^\ell}=\Theta(N^{-1}L^{\alpha-1})$, $\eta_{b^\ell}=\Theta(L^{\alpha-1})$. For first and last layer [app:121-123]: $\Delta W^\ell_{ij}=\Theta(1)$, $\Delta b^\ell_i=\Theta(1)$, $\ell\in\{0,L\}$.

LayerNorm $\mathrm{LN}^\ell(\mathbf h^\ell)=\frac{1}{\sqrt{\sigma_h^2+\epsilon}}[\mathbf h^\ell-\mu_h\mathbf 1]\odot\mathbf g^\ell+\mathbf b^\ell$ [app:127-129]:
$$\forall\ell\in\{1,\dots,L-1\}:\ \Delta g_i=\Theta(L^{\alpha-1}),\ \Delta b^\ell_i=\Theta(L^{\alpha-1})\quad[\text{app:131-133}]$$
$$\text{first and last layer}:\ \Delta g_i=\Theta(L^{\alpha-1}),\ \Delta b^\ell_i=\Theta(L^{\alpha-1}),\ \ell\in\{0,L\}\quad[\text{app:135-137}]$$
(verbatim; compare Table 1 Final-LN LR $=\eta_\text{base}$; see 9a.)

Weight decay [app:141-184]: heuristic SignGD-with-decay; result $\eta=\eta_\text{base}L^{\alpha-1}/N$ [app:181-183] and "$\lambda=\Theta_{N,L}(N)$". "The contribution of this section is to show no additional depth correction to the weight decay parameter $\lambda$ is required" [app:184]. The rule is "also used in" Wang & Aitchison 2024, Wortsman 2023, $\mu$nit scaling [app:184].

AdamW $\epsilon$ [app:186-244]. Update $\Delta\theta^\ell=\frac{\eta^\ell}{\sqrt{v^\ell_t}+\epsilon^\ell}m^\ell_t$ [app:189]. Strategy 1 ("Layer-wise $\epsilon,\eta$") [app:193-224]: model $f=\frac1N\mathbf W^L\phi(\mathbf h^L)$, $\mathbf h^{\ell+1}=\mathbf h^\ell+L^{-\alpha}\mathbf W^\ell\phi(\mathbf h^\ell)$, $\mathbf h^1=\mathbf W^0\mathbf x$; $W^\ell_{ij}(0)\sim\mathcal N(0,N^{-1})$, $\ell\in\{1,\dots,L-1\}$; $W^0_{ij}(0),W^L_{ij}(0)\sim\mathcal N(0,1)$ [app:199-204]. Moments [app:207-209]:
$$m^\ell_t=\Theta(L^{-\alpha}N^{-1}),\ \sqrt{v^\ell_t}=\Theta(L^{-\alpha}N^{-1}),\ \ell\in\{1,\dots,L-1\};\qquad m^\ell_t=\Theta(N^{-1}),\ \sqrt{v^\ell_t}=\Theta(N^{-1}),\ \ell\in\{0,L\}.$$
LRs [app:213-215]: $\eta^\ell=\eta_0N^{-1}L^{\alpha-1}$ ($\ell\in\{1,\dots,L-1\}$), $\eta^\ell=\eta_0$ ($\ell\in\{0,L\}$). $\epsilon$ (Eq. `eqn:adam_eps`) [app:219-222]:
$$\epsilon^\ell=\epsilon_0L^{-\alpha}N^{-1}\ \ (\text{hidden}),\qquad\epsilon^\ell=\epsilon_0N^{-1},\ \ell\in\{0,L\}.$$
"This will ensure that $\epsilon$ is of the same order as $\sqrt{v_t}$ for all hidden layers. For the read-in and readout we can pre-multipy gradients by a constant" [app:224].

Strategy 2 ("Reparameterize the Definition of the Model") [app:226-244]: $f=\frac{1}{NL^\alpha}\mathbf W^L\phi(\mathbf h^L)$, $\mathbf h^{\ell+1}=\mathbf h^\ell+L^{-\alpha}\mathbf W^\ell\phi(\mathbf h^\ell)$, $\mathbf h^1=\frac1{L^\alpha}\mathbf W^0\mathbf x$ [app:228]; $W^0_{ij}(0)\sim\mathcal N(0,L^{2\alpha})$, $W^L_{ij}(0)\sim\mathcal N(0,L^{2\alpha})$ [app:232]; global $\epsilon=\epsilon_0L^{-\alpha}N^{-1}$ [app:236]; LRs $\eta^\ell=\eta_0L^\alpha$ for $\ell\in\{0,L\}$, $\eta^\ell=\eta_0L^{\alpha-1}N^{-1}$ for $\ell\in\{1,\dots,L-1\}$ [app:240-242].

"In practice, we observe that a 'small enough' $\epsilon$ is sufficient to achieve consistent dynamics and transfer across width depth" [main:165 footnote].

### 4.4 Other prescriptions

- Batch size in compute-optimal runs, Eq. `eqn:flops-bs` [app:324]: $B=\max(32,\ 0.7857\cdot F^{0.1527}-306.8)$, rounded to a multiple of 8; $F$ = training FLOPs [app:321].
- Weight decay chosen to hold $\tau_\text{EMA}=(\eta_\text{base}\lambda_\text{base}n_\text{steps})^{-1}$ fixed; $\tau_\text{EMA}=0.1407$ [app:329-333].
- LR schedule: linear warmup $\min(10\%\text{ of steps},375\text{M tokens})$ then linear decay to zero [main:156].
- Generalizability remarks [app:89-105]: no modification needed for LN at any position, biases anywhere, LR schedule, "well-normalized Adam-like algorithms (e.g. SignGD, Adagrad, Lion)", position embeddings; SGD needs modified LR (their ref: Table 1 of Bordelon et al. 2024); needing further derivation: MoE, long context, batch size, gradient clipping, LAMB, momentum.

## 5. Theorems, lemmas, propositions, corollaries

None in the source (no theorem environments; only the three desiderata and one definition, see Section 2). Derivation-level claims:

- **Claim (D1 ⇒ $\alpha\ge\frac12$)** [app:21-46]. Residual MLP block depth 1, $\mathbf h^{\ell+1}=\mathbf h^\ell+L^{-\alpha}\mathbf W^\ell\phi(\mathbf h^\ell)$, $W_{ij}\sim\mathcal N(0,\sigma_W^2/N)$. At large $N$, $H^{\ell+1}=H^\ell+L^{-2\alpha}\sigma_W^2\,\mathbb E_{h\sim\mathcal N(0,H^\ell)}\phi(h)^2$. For ReLU: $H^{\ell+1}=H^\ell+\frac{\sigma_W^2}{2}L^{-2\alpha}H^\ell=[1+\frac{\sigma_W^2}{2}L^{-2\alpha}]^\ell H^0$, and
$$\lim_{L\to\infty}H^L=\begin{cases}H^0&\alpha>\frac12\\ e^{\sigma_W^2/2}H^0&\alpha=\frac12\\ \infty&\alpha<\frac12.\end{cases}$$
  Proof idea: iterate the recursion; compound growth $(1+cL^{-2\alpha})^L$.
  Remark in paper: for $\alpha>\frac12$ signal propagation becomes trivial in the infinite-depth limit; for $\alpha=\frac12$ it depends on $\phi$ and $\sigma_W^2$ [app:46].
- **Claim (D2 ⇒ $\eta=\eta_\text{base}N^{-1}L^{\alpha-1}$)** [app:49-84]. Sign-GD update $W^\ell_{ij}(t+1)=W^\ell_{ij}(t)+\eta^\ell\frac1{Z^\ell_{ij}}g^{\ell+1}_i\phi(h^\ell_j)$, $Z^\ell_{ij}=\sqrt{(g^{\ell+1}_i)^2\phi(h^\ell_j)^2}$. Define $v^\ell_i(t,t')\equiv\frac1N\sum_j\frac{g^{\ell+1}_i(t')\phi(h^\ell_j(t'))}{Z^\ell_{ij}(t')}\phi(h^\ell_j(t))=\Theta_{N,L}(1)$. Then
$$\mathbf h^L(t)=\mathbf h^0(t)+\underbrace{L^{-\alpha}\sum_{\ell=0}^{L-1}\mathbf W^\ell(0)\phi(\mathbf h^\ell(t))}_{\text{stable by D1 for }\alpha\ge1/2}+\underbrace{L^{-\alpha}N\sum_{\ell=0}^{L-1}\eta^\ell\sum_{t'<t}\mathbf v^\ell(t,t')}_{\text{desired}=\Theta(1)}.$$
  Proof idea: the $\mathbf v^\ell$ are strongly correlated across layers (via backward-variable chain rule [app:53]), so the sum over layers is $\Theta(L)$; hence $L^{-\alpha}\cdot N\cdot L\cdot\eta=\Theta(1)$ gives $\eta^\ell=\eta_\text{base}N^{-1}L^{\alpha-1}$ [app:82].
- **Claim (D3 ⇒ $\alpha=1$)** [main:506-566]. Toy model $N=1$: $h^{\ell+1}=h^\ell+L^{-\alpha}W^\ell_{(2)}W^\ell_{(1)}h^\ell$ (Eq. `eq:toy-model`, [main:508]). D1+D2 require $\Delta w^i_\ell=\Theta(L^{\alpha-1})$ for $i=1,2$ [main:510]. Taylor expansion [main:513-550]:
$$\Delta_{\bm\theta^\ell}h^{\ell+1}=\underbrace{L^{-\alpha}\big(W^\ell_{(2)}h^\ell\,\underbrace{\Delta W^\ell_{(1)}}_{L^{\alpha-1}}+W^\ell_{(1)}h^\ell\,\underbrace{\Delta W^\ell_{(2)}}_{L^{\alpha-1}}\big)}_{L^{-1}}+\underbrace{L^{-\alpha}h^\ell\underbrace{\Delta W^\ell_{(1)}\Delta W^\ell_{(2)}}_{L^{2(\alpha-1)}}}_{L^{\alpha-2}}.$$
  First term is exactly $\Delta h^{\text{lin},\theta_\ell}_{\ell+1}$ (order $\Theta(L^{-1})$); the second is the nonlinear remainder, of order $\Theta(L^{\alpha-2})$. "The two terms have the same order only when $\alpha=1$" [main:551]. For general bounded-depth $\mathcal F_\ell$, order-$k$ terms are [main:555-559]
$$\nabla^k\mathbf h^{\ell+1}\cdot[[\Delta\bm\theta^\ell]^{\otimes k}]=\Theta\big(L^{-\alpha}\cdot L^{k(\alpha-1)}\big),\qquad[\Delta\bm\theta^\ell]^{\otimes k}=\Theta(L^{k(\alpha-1)}).$$
  Conclusion (boxed "Finding", [main:564]): "Only CompleteP ($\alpha=1$) ensures stable training, maximal updates, and complete feature learning as $N\to\infty,L\to\infty$." Uses: D1, D2 (for the $\Theta(L^{\alpha-1})$ update size), a Taylor expansion.
- **Claim (LR depth exponent in the text)** [main:410, main:454]: see 9a for the sign conflict.

## 6. Derivation logic / heuristics

In the paper's order [main:394-566, appendix]:
1. Consider the residual recursion $\mathbf h^{\ell+1}=\mathbf h^\ell+L^{-\alpha}\mathcal F_\ell(\mathbf h^\ell;\bm\theta^\ell)$ with $\Delta\bm\theta^\ell=-\eta^\ell\mathbf g^\ell_\text{AdamW}$ [main:399-407].
2. D1 (stable init): fixes weight variances as in Table 1 and gives $\alpha\ge\frac12$ [main:424-426, app:21-46].
3. D2 (maximal residual stream update): the first-order change $\Delta\mathbf h^{\ell+1}=\Delta\mathbf W^\ell\phi(\mathbf h^\ell)+\mathbf W^\ell\Delta\phi(\mathbf h^\ell)$ [main:433-437]; $\mu$P (Yang et al. 2021) requires both the total relative change and the part due to the layer's own weights to be $\Theta(1)$, excluding degenerate cases such as training only the first layers [main:439]. For depth, the requirement is imposed per residual block (D2). Example for $\alpha=0.5$, $\mathcal F_\ell=\mathbf W^\ell\phi(\mathbf h^\ell)$: "one must actually require $\|\Delta\mathbf W^\ell\phi(\mathbf h^\ell)\|^2/\|\mathbf h^{\ell+1}\|_2^2=\Theta(L^{-0.5})$" [main:442-443]. D2 determines the AdamW LR exponent in $L$ [main:454]; $\mathcal F=\Theta(1)$ in $L$ implies $\alpha\le1$ [main:454]. "additional care must be taken to correctly determine learning rates for biases and LayerNorm (LN) parameters, otherwise $\alpha=0.5$ fails Desideratum 2 for a pre-LN transformer" [main:454].
4. D3 (new): complete feature learning, via laziness and the Taylor-expansion argument of Section 5; singles out $\alpha=1$ [main:457-566].
5. Extensions for bias, LN gain/bias, WD, and $\epsilon$ as in 4.3 [app:87-244]: "Here biases $\mathbf b^\ell$ are updated such that it contributes the same amount of changes to $\mathbf h^{\ell+1}$ as the usual weights $\mathbf W^\ell$" [app:103]; "All other modifications follow the same mechanism" [app:105]. $\epsilon$ is matched to the scale of $\sqrt{v_t}$/$m_t$ [app:217, app:224].
6. WD: choose $\lambda$ so the decay term $\eta\lambda\mathbf h^{\ell+1}$ is on the same scale as the gradient term; given $\eta=\eta_\text{base}L^{\alpha-1}/N$, "$\lambda=\Theta_{N,L}(N)$" [app:180-184].

The only prior-literature positioning: Yang et al. 2023 (Depth-$\mu$P) argued HP transfer is impossible at any $\alpha$ and $\alpha=0.5$ works best in practice; Bordelon et al. 2024 find $\alpha=1$ allows better learning as $L\to\infty$ [main:98].

## 7. Empirical claims

Setup common to all [main:156-157, app:298-311 Table `tab:experimental-details`]: SlimPajama, GPT-2 tokenizer, seq len 2048, AdamW $(0.9,0.95)$, $\epsilon=10^{-16}$, warmup min(10%, 375M tokens) + linear-to-zero decay; $N_\text{base}=256$, $L_\text{base}=2$; Cerebras CS-3. Tuned base HPs: $\sigma_\text{base}=0.02$, $\eta_\text{base}=0.0039$ ($=2^{-8}$, optimum for $L=L_\text{base}$ from Fig. `mutransfer-lr-300m`) [app:327], $\tau_\text{EMA}=0.1407$ [app:332]. Seeds: not stated for LM runs (50 seeds only for the toy linearization experiment [app:457]).

Experimental table `tab:experimental-details` (cells as printed) [app:300-310]:

| Figure | $N$ | $L$ | $\sigma_\text{init}$ | $\eta_\text{base}$ | $\lambda_\text{base}$ | $T_\text{EMA}$ | $B$ | Steps | Tokens | TPP |
|---|---|---|---|---|---|---|---|---|---|---|
| hook left, mutransfer-300m top, 300m_training_curves (both) | 256 | Vary | 0.02 | Vary | 0 | N/A | 128 | 1144 | 300M | Vary |
| mutransfer-300m bottom | 256 | Vary | Vary | 2E-08 | 0 | N/A | 128 | 1144 | 300M | Vary |
| mutransfer-lr-20tpp-tepoch | 256 | Vary | 0.02 | Vary | Vary | 0.1407 | Eqn flops-bs | Vary | Vary | 20 |
| aspect, aspect-range-how, hook middle & right | Vary | Vary | 0.02 | 2E-08 | Vary | 0.1407 | Eqn flops-bs | Vary | Vary | 20 |
| nonlinear-coordinate-check | 256 | Vary | 0.06 | 2E-03 | 0 | N/A | 4 | 10 | 82K | Vary |
| mutransfer-eps | 256 | Vary | 0.02 | 2E-08 | 0 | N/A | 128 | 1144 | 300M | Vary |
| wd-lr-grid | Vary | 6 | 0.09 | Vary | Vary | Vary | Eqn flops-bs | Vary | Vary | 20 |
| t-epoch-sweep | Vary | Vary | 0.02 | 2E-08 | Vary | Vary | Eqn flops-bs | Vary | Vary | 20 |
| parameterization_comparison_200tpp | Vary | Vary | 0.02 | 2E-08 | Vary | 0.1407 | Eqn flops-bs | Vary | Vary | 200 |

Claims:
- **Depth transfer, 300M tokens, $B=128$, $\lambda_\text{base}=0$, $L$ from 2 to 128** (Fig. `mutransfer-300m`, [main:253-273]): SP, $\mu$P and $\alpha=0.5$ do not share optimal $\eta_\text{base}$ or $\sigma_\text{base}$ across $L$; $\alpha=1$ has stable optima (concentric curves) and is the only one whose loss consistently improves with depth. Finding: "With SP, $\mu$P, and $\alpha=0.5$, as $L$ is varied, models do not share the same optimal HPs" [main:259].
- **Compute-optimal 20 TPP** (Fig. `mutransfer-lr-20tpp-tepoch`, [main:275-291]): less sensitive to $\eta_\text{base}$; $\alpha=1$ gives best loss without retuning. Findings: "Only CompleteP ($\alpha=1$) achieves reliable depth-wise HP transfer" [main:280]; "Empirically, we observe larger TPP reduces HP sensitivity" [main:291].
- **Training curves** [app:275-288]: at $\eta=2^{-8}$ (CompleteP optimum), $\alpha=1$ gets lower training loss as depth increases; $\alpha=0.5$ shows loss "crossing"; $\alpha=0.5$ prefers larger $\eta$ with depth (first shows deeper-lower-loss ordering at $\eta=2^{-6}$) [app:276, app:286].
- **Coordinate check** (Fig. `nonlinear-coordinate-check`, [app:5-14]): Frobenius norm of activations after merged residual streams, models of increasing depth, steps $t$. Columns: (1) SP/$\mu$P, (2) $\alpha=0.5$ as in literature, (3) $\alpha=0.5$ with Table 1 bias/LN adjustments, (4) $\alpha=1$. Claim: literature $\alpha=0.5$ is not stable; both $\alpha\in\{0.5,1\}$ with the adjustments are stable at any depth. "necessary but not sufficient condition" for D2 [app:7].
- **$\epsilon$ depth transfer** (Fig. `mutransfer-eps`, [app:249-258]): with $\alpha=1$, the depth rule for $\epsilon$ "enables stable training for a wider range of $\epsilon_\text{base}$".
- **$N{:}L$ study**, $P_\text{non-emb}=12N^2L\in\{50\text{M},300\text{M},1.5\text{B}\}$, 20 TPP [main:293-333, app:355-401]: optimal $N{:}L$ grows with scale but is $<\approx60$; optimal $N{:}L$ is the same for $\mu$P and $\alpha=1$, $\alpha=0.5$ prefers slightly wider; CompleteP gives lower loss in all cases [main:319]. Finding: "Compute-optimal $N{:}L$ trends larger with increasing scale, for all parameterizations" [main:322]. FLOP savings vs $\mu$P grow with depth (1.5B: 11.8% at optimal $N{:}L$, 34.4% for the deepest) [main:329]. For 1.5B, $N{:}L=11.8$ is within 1% of compute-optimal for $\alpha=1$ vs 38.7 for $\mu$P [main:332]. Fit: $\hat X(F)=(F/a)^{-b}$ fitted on 3 points only [main:317, main:588].
- **Downstream, 1.5B** (Table `tab:downstream-1p5b`, [main:338-366]): Optimal ($N=1984,L=32$) | Deepest ($N=832,L=179$); columns $\mu$P / $\alpha=0.5$ / CompleteP. SlimPJ val. xent.: Random 4.701; optimal 2.302 / 2.326 / 2.286; deepest 2.386 / 2.417 / 2.330. FLOP savings vs $\mu$P: optimal 0% / -19.6% / 11.8%; deepest 0% / -23.7% / 34.4%. Downstream avg.: Random 29.2; optimal 54.3 / 54.3 / 55.2; deepest 52.0 / 50.1 / 54.3. Per-task numbers are in the TeX at [main:354-359].
- **200 TPP** (Table `tab:parameterization_comparison_200tpp_flopsbs`, [main:370-390]): val. loss, order ($\mu$P, $\alpha=0.5$, CompleteP): 50M optimal ($N=512,L=16$) 2.867, 2.874, 2.859; 50M deepest ($N=256,L=63$) 2.973, 2.998, 2.950; 300M optimal ($N=1024,L=24$) 2.451, 2.455, 2.443; 300M deepest ($N=448,L=125$) 2.537, 2.534, 2.497.
- **Weight decay** [app:329-353]: Fig. `wd-lr-grid`: optimal $\tau_\text{EMA}$ stable across $\eta_\text{base}$ and $\lambda_\text{base}$; Fig. `t-epoch-sweep`: $\tau_\text{EMA}=0.1407$ close to optimal for all parameterizations (caption notes it "seems slightly off" for $\mu$P and $\alpha=1$ and that aspect ratio affects the optimum [app:349-350]).
- **Laziness toy** (Fig. `linearization-distance`, [main:497, app:437-463]): toy $\mathbf h^{\ell+1}=\mathbf h^\ell+L^{-\alpha}\mathbf W^\ell_{(2)}\mathbf W^\ell_{(1)}\mathbf h^\ell$, $N=256$, LR $\eta=\eta_0L^{\alpha-1}$ ($\alpha\in[\frac12,1]$) or $\eta_0$ ($\mu$P), $\eta_0=0.0001$, MNIST, a single gradient step on $\mathbf W^\ell_{(2)}$ of one layer, 50 seeds, median and quartiles [app:449-462]. Claim: "SP/$\mu$P diverges at large depth (triangles are NaNs), while $\alpha=0.5$ converges to the linearization at a rate of $1/\sqrt L$" [main:497]; only $\alpha=1$ does not.
- Fig. 1/hook [main:77]: depth-wise HP transfer, FLOP savings, larger range of compute-efficient width/depth ratios.
- Aspect study model sizes are in Table `tab:aspect-sizes` [app:362-401] (not repeated here beyond the cited optimal/deepest shapes; bold = optimal for $\mu$P and $\alpha=1$: 50M $N=512,L=16$; 300M $N=1024,L=24$; 1.5B $N=1984,L=32$; italic = optimal for $\alpha=0.5$: 50M $N=640,L=10$; 300M $N=1280,L=16$; 1.5B $N=2624,L=18$).

## 8. Reference code pointers

- Minimal implementation: `https://github.com/EleutherAI/nanoGPT-mup/tree/completep` [main:62, main:165-166]; it reproduces Fig. `nonlinear-coordinate-check`. Footnote [main:166]: the official code was updated to the $\epsilon_\text{base}m_N^{-1}$ emb./unemb. prescriptions.
- Code for the laziness plot is "in supplementary material" [app:463].
- No pseudocode in the paper.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, sign of the LR depth exponent.** [main:410] "we shall have to take $\eta^\ell=\Theta(L^{\alpha-1})$", and Table 1 and [app:82] use $m_L^{\alpha-1}$, but [main:454] says D2 "uniquely determines the depth-dependence of the learning rate in AdamW to be $\eta=\Theta(L^{1-\alpha})$". These are inverse exponents; $L^{\alpha-1}$ is the one all derivations and the table use.
2. **VERIFIED, Final-LN LR.** Table 1 [main:220-222] gives Final-LN LR $=\eta_\text{base}$ (no depth factor) for all columns, while [app:135-136] says for the first and last layer "$\Delta g_i=\Theta(L^{\alpha-1})$, $\Delta b^\ell_i=\Theta(L^{\alpha-1})$, $\ell\in\{0,L\}$" (which for Adam would mean LR $\propto L^{\alpha-1}$).
3. **VERIFIED, `tab:experimental-details` $\eta_\text{base}$ "2E-08".** [app:303, 305, 307, 309, 310] list $\eta_\text{base}=$ 2E-08 for runs that [app:327] says use $\eta_\text{base}=0.0039$ ($=2^{-8}$). Almost certainly $2^{-8}$ mis-typed as 2E-08 (the coordinate-check row writes 2E-03 for $2\times10^{-3}$).
4. **SUSPECTED, units in D2.** D2 as stated [main:450] is on the squared norm, $\frac1N\|\Delta_{\bm\theta^\ell}\mathbf h^{\ell+1}\|^2\in\Theta(1/L)$, but the derivations use entrywise change $\Theta(1/L)$ (e.g. [main:541] "$L^{-1}$" for the block's first-order change, [app:78-84] $\Theta(1)$ sum over $L$ coherent blocks, each $\Theta(1/L)$). Squared norm $\Theta(1/L)$ would be per-entry $\Theta(L^{-1/2})$. Similarly [main:443] (which concerns the relative change of the total stream, not the per-block change) states the squared ratio equals $\Theta(L^{-0.5})$ for $\alpha=0.5$; with block output scaled by $L^{-1/2}$ and required entry change $L^{-1}$, $\Delta\mathbf W\phi$ must be $\Theta(L^{-1/2})$, whose square is $\Theta(L^{-1})$, not $L^{-0.5}$.
5. **VERIFIED, FLOP-savings formula sign (recomputed).** [app:405] $\text{savings}=1-(1-(d_{\mu P}-d_{\alpha=1}))^{-1/b}$. With $d=(X-\hat X_{\alpha=1})/X$ [app:403] and $F=aX^{-1/b}$, the FLOPs ratio at equal loss is $F'/F=((1-d_{\mu P})/(1-d_{\alpha=1}))^{1/b}$; savings $=1-F'/F\approx1-(1-(d_{\mu P}-d_{\alpha=1}))^{+1/b}$. The printed exponent is $-1/b$, which makes the savings negative whenever $d_{\mu P}>d_{\alpha=1}$.
6. Typos (cosmetic): "Defintion" [app:226], "ComplteP" [app:256], "pre-multipy" [app:224].
7. **VERIFIED, table typo (v2-v3).** v2-v3 Table 1 [main:237-239] gave Emb./Unemb. $\epsilon$ no width factor (v1 had no such row) while every version's appendix [app:212/221/222] has $\epsilon\propto N^{-1}$; found by Complete(d)P, fixed in v4 [main:166]. The appendix derivation was right (audit completep-cdp-emb_eps, arXiv 2505.01618v4).

### 9b. Discrepancies between this paper and our files

Compared with `docs/research/completep.md` (note) and `tests/references.py`. Stable note fragments below are checked by `tests/test_paper_references.py`.

1. **Version and Emb./Unemb. $\epsilon$.** The note now says `docs/research/completep.md`, content "arXiv:2505.01618 (pinned v4; `docs/papers/completep.md:208`)" and `docs/research/completep.md`, content "In pinned v4, Table 1 and Eq. 40 both give ε_emb, ε_unemb ∝ N^{-1}; earlier versions differed", agreeing with [main:166, 237-239].
2. **Weight decay.** The note says `docs/research/completep.md`, content "the appendix and table agree on λ = Θ_{N,L}(N), with no depth correction", agreeing with [app:184].
3. **Reparameterization alternative.** The note says `docs/research/completep.md`, content "Alternative: reparameterize read-in/readout so one global ε ∝ L^{-α}N^{-1} suffices" and retains general $\alpha$, agreeing with [app:236, 240-242].
4. **Attention scaling.** The note says `docs/research/completep.md`, content "Attention logits use QKᵀ/d_head (1/d, not 1/√d) for all parameterizations (μP convention for correlated Q,K).". The paper literally prints $\mathbf Q^\top\mathbf K/N$ [main:156-157], so this reading remains plausible but is not verbatim.
5. The paper has no Final-LN $\epsilon$ row; `COMPLETEP_ALPHA_HALF` and `COMPLETEP_ALPHA_ONE` therefore make no such claim.
6. **WD convention and heads.** The note now says `docs/research/completep.md`, content "The paper writes −ηλW but does not name a coupled/decoupled implementation" and `docs/research/completep.md`, content "d_head = 64 is stated, but how width is scaled is not". Both correctly mark what the paper leaves unstated [app:143, main:156].

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`completep/main.tex`:

```tex
Parameterization & SP % [main:179]
& \textmu P % [main:180]
& $\alpha \in \{0.5, 1\}$ \\ % [main:181]
Emb. Init. Var. & $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ % [main:183]
& $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ % [main:184]
& $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ \\ % [main:185]
Emb. LR (AdamW) & $\begingroup\color{blue}\eta_{\text{base}}\endgroup$ % [main:186]
& $\begingroup\color{blue}\eta_{\text{base}}\endgroup$ % [main:187]
& $\begingroup\color{blue}\eta_{\text{base}}\endgroup$\\ % [main:188]
Pre-LN Init. Var. & $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ % [main:190]
& $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ % [main:191]
& $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ \\ % [main:192]
Pre-LN LR (AdamW) & $\begingroup\color{blue}\eta_{\text{base}}\endgroup$ % [main:193]
& $\begingroup\color{blue}\eta_{\text{base}}\endgroup$ % [main:194]
& $\begingroup\color{blue}\eta_{\text{base}}\endgroup\begingroup\color{ForestGreen}{m_L}^{\alpha-1}\endgroup$ \\ % [main:195]
Hidden Init. Var. & $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ % [main:197]
& $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup \cdot \begingroup\color{orange}m_N^{-1}\endgroup$ % [main:198]
& $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup \cdot \begingroup\color{orange}m_N^{-1}\endgroup$ \\ % [main:199]
Hidden LR (AdamW) & $\begingroup\color{blue}\eta_{\text{base}}\endgroup$ % [main:200]
& $\begingroup\color{blue}\eta_{\text{base}}\endgroup \cdot \begingroup\color{orange}m_N^{-1}\endgroup$ % [main:201]
& $\begingroup\color{blue}\eta_{\text{base}}\endgroup \cdot \begingroup\color{orange}m_N^{-1}\endgroup \cdot \begingroup\color{ForestGreen}{m_L}^{\alpha-1}\endgroup$ \\ % [main:202]
Hidden Bias LR (AdamW) & $\begingroup\color{blue}\eta_{\text{base}}\endgroup$ % [main:203]
& $\begingroup\color{blue}\eta_{\text{base}}\endgroup$ % [main:204]
& $\begingroup\color{blue}\eta_{\text{base}}\endgroup\begingroup\color{ForestGreen}{m_L}^{\alpha-1}\endgroup$ \\ % [main:205]
Hidden WD (AdamW) & $\begingroup\color{blue}\lambda_{\text{base}}\endgroup$ % [main:206]
& $\begingroup\color{blue}\lambda_{\text{base}}\endgroup \cdot \begingroup\color{orange}m_N \endgroup$ % [main:207]
& $\begingroup\color{blue}\lambda_{\text{base}} \cdot \endgroup\begingroup\color{orange}m_N \endgroup$ \\ % [main:208]
MHA Residual & $\XB^l + \text{MHA}(\text{LN}(\XB^l))$ % [main:210]
& $\XB^l + \text{MHA}(\text{LN}(\XB^l))$ % [main:211]
& $\XB^l + \begingroup\color{ForestGreen}{m_L}^{-\alpha}\endgroup \cdot \text{MHA}(\text{LN}(\XB^l))$ \\ % [main:212]
MLP Residual & $\ZB^l + \text{MLP}(\text{LN}(\ZB^l))$ % [main:213]
& $\ZB^l + \text{MLP}(\text{LN}(\ZB^l))$ % [main:214]
& $\ZB^l + \begingroup\color{ForestGreen}{m_L}^{-\alpha}\endgroup \cdot \text{MLP}(\text{LN}(\ZB^l))$ \\ % [main:215]
Final-LN Init. Var. & $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ % [main:217]
& $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ % [main:218]
& $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ \\ % [main:219]
Final-LN LR (AdamW) & $\begingroup\color{blue}\eta_{\text{base}}\endgroup$ % [main:220]
& $\begingroup\color{blue}\eta_{\text{base}}\endgroup$ % [main:221]
& $\begingroup\color{blue}\eta_{\text{base}}\endgroup$ \\ % [main:222]
Unemb. Init. Var. & $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ % [main:224]
& $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ % [main:225]
& $\begingroup\color{blue}\sigma_{\text{base}}^2\endgroup$ \\ % [main:226]
Unemb. LR (AdamW) & $\begingroup\color{blue}\eta_{\text{base}}\endgroup$ % [main:227]
& $\begingroup\color{blue}\eta_{\text{base}}\endgroup$ % [main:228]
& $\begingroup\color{blue}\eta_{\text{base}}\endgroup$\\ % [main:229]
Unemb. Fwd. & $\XB^{L} \WB^\top_{\text{unemb}}$ % [main:230]
& $\XB^{L} \WB^\top_{\text{unemb}} \cdot \begingroup\color{orange}m_N^{-1}\endgroup$ % [main:231]
& $\XB^{L} \WB^\top_{\text{unemb}} \cdot \begingroup\color{orange}m_N^{-1}\endgroup$ \\ % [main:232]
AdamW $\epsilon$ (Residual blocks) & $\begingroup\color{blue}\epsilon_{\text{base}}\endgroup$ % [main:234]
& $\begingroup\color{blue}\epsilon_{\text{base}}\endgroup \cdot \begingroup\color{orange}m_N^{-1}\endgroup$ % [main:235]
& $\begingroup\color{blue}\epsilon_{\text{base}}\endgroup \cdot \begingroup\color{orange}m_N^{-1}\endgroup \cdot \begingroup\color{ForestGreen}{m_L}^{-\alpha}\endgroup$ \\ % [main:236]
AdamW $\epsilon$ (Emb. \& Unemb.) & $\begingroup\color{blue}\epsilon_{\text{base}}\endgroup$ % [main:237]
& $\begingroup\color{blue}\epsilon_{\text{base}}\endgroup \cdot \begingroup\color{orange}m_N^{-1}\endgroup$ % [main:238]
& $\begingroup\color{blue}\epsilon_{\text{base}}\endgroup \cdot \begingroup\color{orange}m_N^{-1}\endgroup$ \\ % [main:239]
```

`completep/appendix.tex`:

```tex
In this section, we consider the Adam learning rate necessary to achieve $\Theta(1)$ changes to the residual stream variables. First, we note that the backward pass variables $\mathbf g^{\ell} \equiv \frac{\partial \mathcal L}{\partial \mathbf h^{\ell}}$ are strongly correlated across layers since, from the chain rule, % [app:51]
Since $\alpha \geq \frac{1}{2}$, the stability of the middle term is guaranteed from the D\ref{des:init} analysis. The $\mathbf v^\ell$ variables are strongly correlated across layers, so a sum over all $L$ layers will give a result of order $\Theta(L)$. To make this final term $\Theta_{N,L}(1)$ we must choose a learning rate of scale % [app:80]
f = \frac{1}{N} \mathbf W^L \phi(\mathbf h^L) \ , \     \mathbf h^{\ell+1} = \mathbf h^{\ell} + \frac{1}{L^{\alpha}} \left[  \mathbf W^\ell \phi(\mathbf h^\ell)  + \mathbf b^{\ell} \right]  \ , \ \mathbf h^1 = \mathbf W^0 \mathbf x % [app:110]
The entries of the bias vectors $\mathbf b^\ell$ are initialized with unit variance $\mathbf b^\ell \sim \mathcal{N}(0, \mathbf I)$ for all layers while $\mathbf W^\ell$ entries are $\mathcal{N}(0, \frac{1}{N})$ for intermediate layers $\ell \in \{1,...,L-1\}$ and $\mathcal{N}(0,1)$ for encoder and decoder layers $\ell \in \{0,L\}$. With this choice, stable signal propagation is guaranteed for $\alpha \geq \frac{1}{2}$. To obtain the desired $\frac{1}{L}$ increment in the residual stream, the weight and bias parameters must be updated with scale % [app:112]
\Delta W_{ij}^\ell = \Theta\left( N^{-1} L^{\alpha-1} \right) \ , \  \Delta b^{\ell}_{i} = \Theta( L^{\alpha - 1} )  \ , \ \ell \in \{1,...,L-1\} % [app:114]
```
