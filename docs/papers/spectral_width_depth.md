# Spectral Condition for μP under Width-Depth Scaling
arXiv 2603.00541v3 · Chenyu Zheng, Rongzhen Wang, Xinyu Zhang, Chongxuan Li · source: references/papers/spectral_width_depth/main_arxiv.tex (the only `toplevel` file in 00README.json; macros in math_commands.tex)

Anchor convention: `[main:N]` = `main_arxiv.tex:N`, relative to `references/papers/spectral_width_depth/`. Macros: `\normrms` = $\mathrm R$, `\nin`/`\nout` = $n_\text{in}$/$n_\text{out}$ (math_commands.tex:532, 544-545).

## 1. Scope and setting

- Linear residual MLP, one gradient step, one datum: $h_0=\alpha_0W_0x$, $h_l=h_{l-1}+\alpha_lW_l^{(2)}W_l^{(1)}h_{l-1}$, $h_{L+1}=\alpha_{L+1}W_{L+1}h_L$ [main:238-240]; $d_0,d_{L+1}=\Theta(1)$, $n_l=\Theta(n)$, $n,L\to\infty$ [main:248]. $k$ = linear maps per residual branch; main text $k=2$, appendices $k=1$, fixed $k\ge2$, biases.
- Axes: width $n$ and depth $L$ only. No rules for batch, duration, heads, experts or $\beta$'s; no normalisation layers or attention in the theory.
- Optimizers: Muon-Kimi, Muon, Shampoo, SOAP, AdamW, Lion, Sophia, SGD, SSO; initialisation and multipliers are optimizer-independent, the rest per optimizer [main:135, main:2262-2282].
- Status: order-of-magnitude derivations under stated assumptions; experiments on GPT-2 (base $n=256$, $L=4$) [main:808].

## 2. Notation and definitions

- $\|a\|_\mathrm R=\|a\|_2/\sqrt n$; RMS operator norm $\|A\|_\mathrm R=\sqrt{n/m}\,\|A\|_2$ for $A\in\mathbb R^{m\times n}$ [main:167-170].
- Init $(W_l)_{ij}\sim\mathcal N(0,\sigma_l^2)$; per-layer LR $\eta_l$, forward multiplier $\alpha_l$ [main:243-244]. $r_n=n/n_\text{base}$, $r_L=L/L_\text{base}$ [main:783].
- Updates are written $\Delta W=-\eta(A+\lambda W)$, $A$ the optimizer direction [main:2180]: **weight decay is multiplied by the LR** (decoupled, inside $\eta$), for every optimizer including SGD.
- **μP principle**: (P1) $\|h_l\|_\mathrm R,\|\Delta h_l\|_\mathrm R=\Theta(1)$, $l\in[L]$; (P2) maximise each $\Delta W_l$'s contribution to $\Delta h_L$ [main:204-205].

## 3. Assumptions

- $\|x\|_\mathrm R=\Theta(1)$ (one-hot included) [main:252-253]; zero-mean i.i.d. Gaussian init, residual summands approximately independent [main:401].
- Update Coherent Accumulation: $\|\sum u_i\|_\mathrm R=\Theta(\sum\|u_i\|_\mathrm R)$ [main:5468-5475].
- Low-rank updates: $r(A_l)=\Theta(1)$ for vector optimizers [main:2237].
- Sophia: a constant fraction of clipped entries [main:3066-3068].
- Momentum omitted ($\beta=0$); practical $\beta$'s are $\Theta(1)$ [main:2225]. $\varepsilon=0$ for LR derivations [main:2851].
- Weight-decay convention: $\|\lambda_lW_l\|_\mathrm R=\Theta(\|A_l\|_\mathrm R)$ [main:2207] (a chosen "non-degenerate implementation convention", not derived from the principle [main:2212-2213]).
- Extensions (assumed, plotted): no cancellation in $W+\Delta W$, $h+\Delta h$ [main:5672-5675]; activation preserves norm order [main:5707]; $B=\Theta(1)$ [main:5726].

## 4. Rules / parameterization tables

### 4.1 Spectral conditions (derived; optimizer-independent)

| quantity | $k\ge2$ (Condition `scale-invariant fl`, `multi-layer`) | $k=1$ (Condition `one-layer`) |
|---|---|---|
| input/output | $\alpha\|W\|_\mathrm R=\Theta(1)$, $\alpha\|\Delta W\|_\mathrm R=\Theta(1)$ [main:275, main:286] | same [main:1076, main:1083] |
| hidden init | $\alpha_l\prod_i\|W_l^{(i)}\|_\mathrm R=\Theta(1/L)$ [main:279, main:1318] | $\alpha_l\|W_l\|_\mathrm R=\mathcal O(1/\sqrt L)$ [main:1077] |
| hidden update | each first-order product (one factor replaced by $\Delta$) $=\Theta(1/L)$ [main:291-292, main:1326-1328]; all higher orders too [main:298-299, main:1329-1332] | $\alpha_l\|\Delta W_l\|_\mathrm R=\Theta(1/L)$ [main:1085-1086] |

- Transition: at $k=1$ there is no second-order term, so any $\alpha_l=\mathcal O(1/\sqrt L)$ is allowed at $\|W\|_\mathrm R=\Theta(1)$: $\Theta(L^{-1/2})$ (Depth-μP, extra criterion maximising the zero-order term [main:1240]) or $\Theta(1/L)$ (MLU) [main:315-316, main:1098]. For $k\ge2$, $\alpha_l=\Theta(1/L)$ [main:322]; fixed $k>2$ adds nothing [main:1355].
- Biases ($k=2$): $\alpha_l\|W^{(2)}\|\,\|b^{(1)}\|=\Theta(1/L)$, $\alpha_l\|b^{(2)}\|=\mathcal O(1/\sqrt L)$ [main:1675-1676]; sufficient: $\|b_l\|_\mathrm R,\|\Delta b_l\|_\mathrm R=\Theta(1)$ [main:1706-1708].

### 4.2 Optimizer-independent init and multipliers (derived; the split between $\sigma$ and $\alpha$ is chosen to match width-μP [main:610])

- $\sigma_l=\Theta\big(n_\text{in}^{-1/2}\min\{1,\sqrt{n_\text{out}/n_\text{in}}\}\big)$ (**std**) for $l\le L$; $\sigma_{L+1}=\Theta(1)$ [main:617-618]. In ratios: input var $\sigma^2_\text{base}(/d_0)$, hidden $\sigma^2_\text{base}/r_n$, output $\sigma^2_\text{base}$; bias var $\sigma^2_\text{base}$ ($\sigma_{b}=\Theta(1)$ [main:1712]).
- $\alpha_0=\Theta(1)$, $\alpha_{L+1}=\Theta(1/n_\text{in})$ [main:649], $\alpha_l=\Theta(1/L)$ ($k\ge2$) [main:658] or $\Theta(1/\sqrt L)$ (Depth-μP tables) [main:3421]. Multipliers: input $\alpha_\text{base}$, hidden branch and hidden bias $\alpha_\text{base}/r_L$ (or $/\sqrt{r_L}$), output $\alpha_\text{base}/r_n$.

### 4.3 $k\ge2$ (CompleteP-style), ratios to base; in = input weights (and biases), hid = hidden weights, out = output weights, hb = hidden biases

| optimizer | quantity | in | hid | out | hb | anchors |
|---|---|---|---|---|---|---|
| Muon-Kimi ($A=0.2\sqrt{\max(n_\text{in},n_\text{out})}UV^\top$) | $\eta$ | 1 | $r_n^{-1/2}$ | 1 | - | [main:692-695, main:2318-2321] |
| | $\lambda$ | 1 | $r_n^{1/2}$ | 1 | - | [main:2323-2326] |
| Muon, Shampoo, SOAP ($A=UV^\top$) | $\eta$ | $r_n^{1/2}$ | 1 | $r_n^{1/2}$ | - | [main:2405-2408] |
| | $\lambda$ | $r_n^{-1/2}$ | 1 | $r_n^{-1/2}$ | - | [main:2410-2413] |
| | Shampoo $\varepsilon$ (added to $GG^\top$, $G^\top G$) | $r_n^{-1}$ | $r_L^{-2}$ | $r_n^{-1}$ | - | [main:2415-2418] |
| SGD | $\eta$ | $r_n$ | $r_L$ | $r_n$ | $r_Lr_n$ | [main:2562-2566] |
| | $\lambda$ | $r_n^{-1}$ | $r_L^{-1}$ | $r_n^{-1}$ | $(r_Lr_n)^{-1}$ | [main:2568-2572] |
| AdamW, Lion, Sophia | $\eta$ | 1 | $r_n^{-1}$ | 1 | 1 | [main:2804-2808] |
| | $\lambda$ | 1 | $r_n$ | 1 | 1 | [main:2810-2814] |
| | $\varepsilon$ | $r_n^{-1}$ | $(r_Lr_n)^{-1}$ | $r_n^{-1}$ | $(r_Lr_n)^{-1}$ | [main:2816-2820] |
| SSO ($A=R\Phi$, $R=\sqrt{n_\text{out}/n_\text{in}}$) | $\eta$ | 1 | 1 | $r_n$ | - | [main:3305-3308] (see 9a-1) |
| | $\lambda$ | 1 | 1 | $r_n^{-1}$ | - | [main:3310-3313] |

- All derived (first step, $\beta=\varepsilon=0$). Lion reuses AdamW's table [main:3035], Sophia via the clipping assumption [main:3087]; Shampoo and SOAP reduce to Muon [main:3182, main:3269]. LRs at $k\ge2$ for all but SGD are width-μP LRs, depth-independent [main:771]. Matrix optimizers get no bias rule [main:2221].
- $\varepsilon$: matched to the RMS entry of the gradient (Adam) [main:2962] or to $\|G\|_2^2$ (Shampoo) [main:3188]. No SOAP (inner AdamW) or Sophia-specific $\varepsilon$ rule.
- Cited from Muon-CP's Table 1 as consistency checks, not derived here (hidden; $n_\text{blk}$ = preconditioner blocks): Shampoo $\eta=(n_\text{out}/n_\text{in})^{1-(e_L+e_R)}/(L^{2(e_L+e_R)-1}n_\text{blk}^{e_L+e_R})$ [main:3184] and $\varepsilon=n_\text{in}/(L^2n_\text{out}n_\text{blk})$ [main:3213]; SOAP $\eta=n_\text{out}^{e_L/2}n_\text{in}^{e_R/2}/n_\text{in}$ [main:3271].
- Per step $\eta\lambda=\Theta(1)$ in every column above (implied by the convention of section 3).

### 4.4 $k=1$, Depth-μP choice $\alpha_l\propto r_L^{-1/2}$ (derived; in and out columns as in 4.3)

| optimizer | hid $\eta$ | hid $\lambda$ | hid $\varepsilon$ | hb $\eta$, $\lambda$, $\varepsilon$ | anchors |
|---|---|---|---|---|---|
| Muon-Kimi | $(r_nr_L)^{-1/2}$ | $r_n^{1/2}$ | - | - | [main:3545-3553] |
| Muon, Shampoo, SOAP | $r_L^{-1/2}$ | 1 | $r_L^{-1}$ (Shampoo) | - | [main:3667-3680] |
| SGD | 1 | $r_L^{-1/2}$ | - | $r_n$, $(r_n\sqrt{r_L})^{-1}$, - | [main:3842-3852] |
| AdamW, Lion, Sophia | $(r_n\sqrt{r_L})^{-1}$ | $r_n$ | $(r_n\sqrt{r_L})^{-1}$ | $r_L^{-1/2}$, 1, $(r_n\sqrt{r_L})^{-1}$ | [main:4083-4099] |
| SSO | $r_L^{-1/2}$ | 1 | - | - | [main:4303-4311] |

- MLU alternative at $k=1$ (cited from Chizat et al.): $\alpha_l=a/L$, SGD $\eta_l=L\eta_\text{base}/a^2$ [main:4030-4032].

### 4.5 Experiment conventions (chosen, not derived)

Base matrix init std 0.02; biases zero; batch 240, 1221 steps, warmup 120 then cosine; clip 1.0 [main:4470-4472]. Muon-Kimi/Muon/Shampoo with AdamW on embeddings, head, biases; AdamW $\beta=(0.9,0.95)$, $\epsilon_\text{base}=10^{-16}$ [main:4538]; Shampoo $\epsilon_\text{base}=10^{-8}$ (width) and $10^{-5}$ (depth) [main:5154].
LR-transfer runs use no weight decay [main:5154]; base LR of the AdamW group relative to the matrix group: $1$ (Muon-Kimi [main:4539]), $1/10$ (Muon [main:4977]), $2$ (Shampoo [main:5154]). Momentum 0.95 (Muon-Kimi, Muon), Shampoo $\beta=(0.95,0.95)$, Sophia alone with $\beta=(0.965,0.99)$, $\rho=0.05$ [main:4538, main:4977, main:5154, main:5333]. WD sweeps fix $\eta_\text{base}=2^{-7}$ [main:4543].

## 5. Theorems, lemmas, propositions, corollaries

No theorem or lemma environments. Principle `mup` [main:199-207]; Conditions `scale-invariant fl` [main:267-302], `one-layer` [main:1069-1089], `multi-layer` [main:1310-1335], `bias` [main:1664-1714], all "sufficient".
- Claim `init` [main:5532-5542]: $n_l=\Theta(n)$ gives $\|W^{(2)}W^{(1)}h\|_\mathrm R=\Theta(\prod\|\cdot\|_\mathrm R)$ w.h.p.; proof: Gaussian concentration twice. Output layer is loose by $\sqrt n$ [main:5585].
- Claim `update` [main:5603-5609]: the same tightness for a batch-1 GD update; proof: the update is rank one and aligned with its input.

## 6. Derivation logic / heuristics

1. Sum of $L$ independent branches at init gives $\mathcal O(1/\sqrt L)$ per branch [main:413].
2. Sum of $L$ aligned update terms gives $\Theta(1/L)$ per term [main:498-502].
3. Product of the two first-order conditions divided by the second-order one gives init $\Theta(1/L)$ [main:551-569].
4. Per optimizer, $\|A_l\|_\mathrm R$: Muon-Kimi $(1,\sqrt n,n)$ (input, hidden, output) [main:2354-2356]; Muon $(n^{-1/2},1,n^{1/2})$ [main:2456-2458]; SGD $(1/n,1/L,1)$ [main:2642-2644]; sign $(1,n,n)$ [main:2875-2877]; SSO $1$ [main:3339]. Then solve 4.1 for $\eta$, the decay convention for $\lambda$.

## 7. Empirical claims

- Coordinate checks (10 steps, 3 seeds): SP feature norms grow, CompleteP-style stay flat [main:4422, main:873-874].
- Muon-Kimi width: SP best $\log_2\eta$ moves $-6\to-9$, CompleteP-style $-7\to-8$ (tables `width sp/cp`, [main:4561-4587]). Depth with LayerNorm: SP and CompleteP-style both constant at $-7$; Depth-μP moves $-7\to-5$ [main:4609-4660]; same at $k=3$ [main:4778-4830]. Without LayerNorm see 9a-4 [main:4724-4732, main:4748-4756].
- "CompleteP-style yields more stable HP transfer than Depth-μP" [main:924, main:937]; "similar trends" for Shampoo and Sophia [main:939]; holds in the Muon-Kimi, Muon (weakly: one grid step against two) and Sophia tables, not Shampoo (9a-3).
- Weight decay transfer (Muon-Kimi): CompleteP-style best $\log_2\lambda$ within one grid step across widths and depths [main:4872-4926].
- Limitations: no finite-size guarantee; small HP shifts remain; SP reaches lower tuned loss for Sophia [main:966-969].

## 8. Reference code pointers

Project page `https://github.com/ML-GSAI/Width-Depth-muP` [main:104]. No pseudocode.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, SSO output layer.** SSO keeps $\|W_l\|_2=R=\sqrt{n_\text{out}/n_\text{in}}$ [main:3331-3333], i.e. $\|W_l\|_\mathrm R=1$ for every layer, but the derivation uses $\|W_{L+1}\|_\mathrm R=\Theta(n)$ [main:3361] with $\alpha_{L+1}=1/n$. On the sphere $\alpha_{L+1}\|W_{L+1}\|_\mathrm R=1/n$, violating C1.1; and $\eta_{L+1}=\Theta(n)$ [main:3359] is infeasible, since $\|W-\eta\Phi\|_2=\|W\|_2$, $\|\Phi\|_2=1$ forces $\eta\le2\|W\|_2$, which is $2R=\Theta(n^{-1/2})$ on the sphere and $\Theta(\sqrt n)$ even at the table's own init ($\|W_{L+1}\|_\mathrm R=n$): never $\Theta(n)$. The table's out column is wrong for SSO as defined (ours: on the sphere $\alpha_{L+1}$, $\eta_{L+1}$, $\lambda_{L+1}$ are all $\Theta(1)$); also [main:4346-4348]. Separately, the update steps by $\eta R\Phi$ [main:3326] while the constraint uses $\eta\Phi$ [main:3333].
2. **VERIFIED, MLU "not equivalent" to CompleteP.** [main:325, main:1120] say the other HPs (e.g. LR) differ. At $\alpha_l=1/L$, $\|W\|_\mathrm R=1$, both $k=1$ and $k=2$ first-order conditions give $\|\Delta W\|_\mathrm R=1$; the paper's SGD LRs are $\Theta(L)$ in both [main:4032, main:2698].
3. **VERIFIED, Shampoo depth transfer.** Row argmins over $L=4..256$: SP $-4$ everywhere [main:5215-5221]; Depth-μP $-4$ everywhere [main:5260-5266]; CompleteP-style $-4,-5,-5,-4,-4,-5,-5$ [main:5237-5243]. This contradicts "substantially more reliable depth-wise HP transfer than SP" [main:900] and "similar trends" [main:939] for Shampoo (CompleteP-style does reach lower loss at large $L$). Sophia is weak support too: argmins over $L$ are SP $-13,-12,-13,-13,-13,-13,-14$ [main:5395-5401] and CompleteP-style $-13,-12,-12,-12,-12,-13,-13$ [main:5417-5423].
4. **VERIFIED, no-LayerNorm depth transfer.** The text says SP transfer "breaks down" while CompleteP-style shows "robust HP transfer" up to $L=256$ [main:897]. The tables say otherwise: SP argmin $\log_2\eta$ is $-10$ for $L=4..128$ and $-11$ at $256$ [main:4726-4732]; CompleteP-style is $-10$ for $L\le16$ and $-7$ (grid edge) for $L\ge32$ [main:4750-4756]. The base $-10$ transferred to $L=256$ gives loss 5.045 against 3.724 at $-7$. (SP's divergence at $-9$ holds; so does transfer among $L\ge32$, the caption's claim [main:4740].)
5. **VERIFIED, "just width-$\mu$P plus $\alpha_l$".** For all optimizers but SGD the paper says the optimizer HP rule equals width-$\mu$P's [main:767-769, main:776]; its own $\varepsilon$ rows depend on depth: AdamW $(r_Lr_n)^{-1}$ [main:2818], Shampoo $r_L^{-2}$ [main:2417]. It holds for LR and weight decay only.
6. SUSPECTED: Sophia shares the "AdamW $\varepsilon$" row [main:3087, main:2816], but Sophia's $\varepsilon$ floors $\rho h$ (Hessian diagonal) [main:3045], whose scale is not derived; SOAP's inner-AdamW $\varepsilon$ is likewise absent.
7. Gap: "one-layer specialization of Condition bias" [main:3476] is never stated; the $k=1$ bias condition is used implicitly [main:3969].

### 9b. Discrepancies between this paper and our files

- Already cited: docs/papers/gqa_mup.md:195 (GQA-μP's bib cites v2 with this title; we pin v3) and docs/research/gqa_mup.md:123-124 ("apply the spectral framework to many optimizers"): both consistent with [main:1028-1030, main:135]. Nothing in `tests/references.py` or `tensor_engine/` cites it.
- AdamW table (4.3) agrees with CompleteP at $\alpha=1$ (docs/papers/completep.md:66-77): hidden LR $1/r_n$, WD $r_n$, $\varepsilon$ $1/(r_nr_L)$, in/out $\varepsilon$ $1/r_n$, multiplier $1/r_L$, readout multiplier $1/r_n$.
- Engine comparison (`tests/references.py` `SPECTRAL_WD`, `SPECTRAL_WD_DEPTH_MUP`; `tests/test_optimizer_references.py`). $k\ge2$ tables: the engine, rendered in the paper's output-multiplier gauge on a two-layer pre-norm ReLU residual stack (the paper's analysis is linear, without normalisation), derives the branch multiplier $L^{-1}$ and every recorded AdamW, SGD, Muon, Muon-Kimi and Shampoo-$\varepsilon$ cell (Shampoo at a $\Theta(1)$-rank gradient, the paper's $\|G\|_2^2$ matching; the engine's full-rank default has hidden $\varepsilon\propto L^{-2}n^{-1}$). Depth-$\mu$P tables ($k=1$, imposed $L^{-1/2}$): lr and $\varepsilon$ agree; the three weight-decay cells disagree with the engine's default (lr·wd depth-free) and equal its fixed-point reading (lr·wd $\propto L^{-1/2}$): a differing decay desideratum, as for CompleteP's $\alpha=\tfrac12$ cells. Not recorded: the hidden-bias column, Muon-Kimi's weight decay and $k=1$ cells, Shampoo's lr and weight decay (Muon's rows), SSO (the engine's `Sphere` is Frobenius), Lion and Sophia.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`spectral_width_depth/main_arxiv.tex`:

```tex
&\|\vh_l(\vx)\|_{\normrms}=\Theta(1), \ \|\Delta\vh_l(\vx)\|_{\normrms}=\Theta(1),\ l\in[L]. \tag{P1} \label{principle: stable} \\ % [main:204]
& \text{maximize $\Delta\mW_l$'s contribution to $\Delta\vh_L(\vx),\ l\in[L]$}. \tag{P2} \label{principle: max} % [main:205]
& \vh_0(\vx) = \alpha_0\mW_0\vx, \nonumber \\ % [main:238]
& \vh_l(\vx) = \vh_{l-1}(\vx) + \alpha_l\mW_l^{(2)}\mW_l^{(1)}\vh_{l-1}(\vx), \ l \in [L] \label{eqn: resnet} \\ % [main:239]
&\vh_{L+1}(\vx) = \alpha_{L+1}\mW_{L+1}\vh_L(\vx), \nonumber % [main:240]
$\mW_0 \in \R^{n\times d_0}, \mW_l^{(1)} \in \R^{n_l\times {n}}, \mW_l^{(2)} \in \R^{n \times {n}_{l}}, \mW_{L+1} \in \R^{d_{L+1}\times n}$ are all initialized with Gaussian distribution $\left({\mW}_l\right)_{ij} \overset{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0,\sigma_l^2)$\footnote{For notation simplicity, when quantities associated with $\mW_l^{(1)}$ and $\mW_l^{(2)}$ take the same form, we omit the superscript.} % [main:243]
and trained with layerwise learning rates $\eta_l$. Furthermore, $\{\alpha_l\}_{l=0}^{L+1}$ are block multipliers that control the effective strength of each transformation. % [main:244]
d_0, d_{L+1} = \Theta(1), \quad n_l = \Theta(n),\quad n,L \to \infty . % [main:248]
Moreover, we assume $\|\vx\|_{\normrms} = \Theta(1)$, % [main:252]
which holds for common data modalities such as natural images ($\|\vx\|_\normrms=\Theta(1)$) and one-hot encoded language inputs ($\|\vx\|_\normrms=\sqrt{1/d_0}=\Theta(1)$). % [main:253]
\alpha_0 \|\mW_0\|_{\normrms} = \Theta(1), \ \alpha_{L+1}\|\mW_{L+1}\|_{\normrms} = \Theta(1). \tag{C1.1} \label{eq:init_inandout} % [main:275]
\alpha_l \|\mW_l^{(2)}\|_{\normrms}\,\|\mW_l^{(1)}\|_{\normrms}=\Theta(1/L), \ l\in[L]. \tag{C1.2} \label{eq:init_hidd} % [main:279]
&\alpha_0\|\Delta \mW_0\|_{\normrms} = \Theta(1),\ \alpha_{L+1}\|\Delta \mW_{L+1}\|_{\normrms} = \Theta(1). \tag{C2.1} \label{eq:update_inandout} % [main:286]
&\alpha_l\|\Delta \mW_l^{(2)}\|_{\normrms}\,\|\mW_l^{(1)}\|_{\normrms}=\Theta(1/L), \ l\in[L] \\ &\alpha_l\|\mW_l^{(2)}\|_{\normrms}\,\|\Delta\mW_l^{(1)}\|_{\normrms} % [main:291]
=\Theta(1/L), \ l\in[L]. % [main:292]
\alpha_l\|\Delta \mW_l^{(2)}\|_{\normrms}\,\|\Delta \mW_l^{(1)}\|_{\normrms} % [main:298]
=\Theta(1/L), \ l\in[L]. \tag{C2.3} \label{eq:update_hidd_2} % [main:299]
same analysis gives the looser Condition~\ref{condition: one-layer} in Appendix~\ref{app: spec one-layer}, whose initialization condition only requires $\alpha_l\|\mW_l\|_{\normrms}=\mathcal{O}(1/\sqrt{L})$. % [main:315]
Under the width-$\mu$P initialization $\|\mW_l\|_{\normrms}=\Theta(1)$ in Equation~(\ref{eqn:spec-width}), it therefore permits the range $\alpha_l=\mathcal{O}(1/\sqrt{L})$, including both $\alpha_l=\Theta(1/\sqrt{L})$ and $\alpha_l=\Theta(1/L)$, which recovers Depth-$\mu$P-style results~\citep{TP-6,DBLP:conf/iclr/BordelonNLHP24-dmft-depth} and MLU-style results~\citep{chizat2025hidden}, respectively. % [main:316]
In contrast, the $k=2$ case introduces the second-order constraint~(\ref{eq:update_hidd_2}), which requires the stricter product scale $\Theta(1/L)$ and leads to residual multipliers $\alpha_l=\Theta(1/L)$ under the same initialization convention. This recovers % [main:322]
We note that, despite sharing $\alpha_l=\Theta(1/L)$, the MLU-style choice is not equivalent to the CompleteP-style formulation because the derived rule for other HPs (e.g., learning rate) differs. % [main:325]
\Theta\big(\frac{1}{\sqrt{\nin}}\min\{1,\sqrt{\frac{\nout}{\nin}}\}\big), & 0 \leq l \leq L,\\ % [main:617]
\Theta(1), & l = L+1. % [main:618]
\alpha_0=\Theta(1), \quad \alpha_{L+1}=\Theta(1/\nin). \label{eq:alpha_inandout} % [main:649]
\alpha_l=\Theta(1/L), \ l\in[L]. \label{eq:alpha_l} % [main:658]
Block Multiplier % [main:682]
& $\alpha_{\mathrm{base}}$ % [main:683]
& \hl{$\alpha_{\mathrm{base}}/r_L$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:684]
& \hl{$\alpha_{\mathrm{base}}/r_n$} \ \ll{($\alpha_{\mathrm{base}}$)} \\ % [main:685]
Initial Variance % [main:687]
& $\sigma^2_{\mathrm{base}}/d_0$ or $\sigma^2_{\mathrm{base}}$ % [main:688]
& \hl{$\sigma^2_{\mathrm{base}}/r_n$} \ \ll{($\sigma^2_{\mathrm{base}}$)} % [main:689]
& $\sigma^2_{\mathrm{base}}$ \\ % [main:690]
Learning Rate % [main:692]
& $\eta_{\mathrm{base}}$ % [main:693]
& \hl{$\eta_{\mathrm{base}}/\sqrt{r_n}$} \ \ll{($\eta_{\mathrm{base}}$)} % [main:694]
& $\eta_{\mathrm{base}}$ \\ % [main:695]
= % [main:710]
-\,\eta_l \cdot 0.2 \sqrt{\max\{\nin,\nout\}} % [main:711]
\cdot \mU_l \mV_l^\top, % [main:712]
=\left\{ % [main:720]
\begin{array}{ll} % [main:721]
\Theta(\eta_l), & l = 0,\\ % [main:722]
\Theta(\eta_l\sqrt{\nin}), & l \in [L],\\ % [main:723]
\Theta(\eta_l\nin), & l = L+1. % [main:724]
\eta_l^{(2)} = \Theta(\frac{1}{\sqrt{\nin}}), \ l\in[L]. % [main:753]
For the modern optimizers considered in this paper, except SGD, implementing Condition~\ref{condition: scale-invariant fl} amounts to taking the corresponding width-scaling $\mu$P implementation and adding the hidden residual multiplier $\alpha_l=\Theta(1/L)$. % [main:767]
The reason is that preconditioned updates remove the depth factor $\alpha_l$ inherited by the raw hidden-layer gradients. % [main:768]
As a result, their update norms do not depend on $\alpha_l$, and the optimizer-specific HP rule remains the same as in width-scaling $\mu$P. % [main:769]
After setting $\alpha_l=\Theta(1/L)$, the spectral update condition therefore still requires an additional $\alpha_l$-dependent learning rate rescaling. % [main:771]
For most modern optimizers, normalization or preconditioning removes the depth factor $\alpha_l$ of hidden gradients, so the {CompleteP-style $\mu$P formulation from Condition~\ref{condition: scale-invariant fl} ($k = 2$)} is just width-scaling $\mu$P plus a hidden residual multiplier $\alpha_l = \Theta(1/L)$. % [main:776]
We define width and depth scaling ratios as $r_n = n/n_{\mathrm{base}}$ and $r_L = L/L_{\mathrm{base}}$, where $n_{\mathrm{base}}$ and $L_{\mathrm{base}}$ are some fixed base model constants. % [main:783]
We vary model width and depth around a base model $(n_{\mathrm{base}}, L_{\mathrm{base}})=(256,4)$, with widths up to $4096$ and depths up to $256$. % [main:808]
The results in Figure~\ref{figures: mup vs sp-hp-nonLN} show that SP training becomes unstable and depth-wise HP transfer breaks down, while the {CompleteP-style parameterization} remains stable even at large depths ($L=256$) and continues to exhibit robust HP transfer. % [main:897]
Figure~\ref{figures: mup vs sp shampoo} and~\ref{figures: mup vs sp sophia} in Appendix~\ref{app: Additional Experimental Details} show that for Shampoo-AdamW and Sophia, the {CompleteP-style parameterization} gives substantially more reliable depth-wise HP transfer than SP. % [main:900]
Condition~\ref{condition: scale-invariant fl} yields more stable HP transfer, empirically supporting it as the appropriate {depth-scaling condition} for architectures with multi-transformation residual branches. % [main:924]
In contrast, Depth-$\mu$P-style formulation shifts the optimal learning rate as depth increases, indicating a failure of HP transfer in practical multi-transformation architectures. % [main:937]
The same comparison for Shampoo-AdamW and Sophia in Figures~\ref{figures: cp vs dmup shampoo} and~\ref{figures: cp vs dmup sophia} at Appendix~\ref{app: Additional Details of HP Transfer Experiments} shows similar trends, further supporting the effectiveness of Condition~\ref{condition: scale-invariant fl} ($k\ge 2$). % [main:939]
$\alpha_0 \|\mW_0\|_{\normrms},\ \alpha_{L+1}\|\mW_{L+1}\|_{\normrms}=\Theta(1)$. % [main:1076]
\item Hidden weights: $\alpha_l\|\mW_l\|_{\normrms}=\mathcal{O}(1/\sqrt{L})$, % [main:1077]
$\alpha_0\|\Delta\mW_0\|_{\normrms},\ \alpha_{L+1}\|\Delta\mW_{L+1}\|_{\normrms}=\Theta(1)$. % [main:1083]
$\alpha_l\|\Delta\mW_l\|_{\normrms} % [main:1085]
=\Theta(1/L),\ \forall l\in[L].$ % [main:1086]
Given the standard width-$\mu$P initialization $\|\mW_l\|_{\normrms}=\Theta(1)$ in Equation~(\ref{eqn:spec-width}), Condition~\ref{condition: one-layer} therefore permits any $\alpha_l=\mathcal{O}(1/\sqrt{L})$, including both $\Theta(1/\sqrt{L})$ and $\Theta(1/L)$. % [main:1098]
We also note that, although the MLU choice shares $\alpha_l=\Theta(1/L)$ with CompleteP, the two are not equivalent because the derived rule for other HPs (e.g., learning rate) differs.} % [main:1120]
{\emph{The additional feature-diversity criterion in the original Depth-$\mu$P formulation~\citep{TP-6} selects the boundary $\alpha_l\|\mW_l\|_{\normrms}=\Theta(1/\sqrt{L})$ for all $l\in[L]$; equivalently, this makes $\|\vepsilon_0(L)\|_{\normrms}=\Theta(1)$ maximized. We note that this additional criterion is not part of Principle~(\ref{principle: max}).}} % [main:1240]
\item Hidden weights: $\alpha_l\prod_{i=1}^k \|\mW_l^{(i)}\|_{\normrms}=\Theta(1/L)$, % [main:1318]
$\alpha_l\|\Delta\mW_l^{(i)}\|_{\normrms} % [main:1326]
\prod_{m\neq i}\|\mW_l^{(m)}\|_{\normrms} % [main:1327]
=\Theta(1/L),\ \forall l\in[L], i\in[k].$ % [main:1328]
\item Hidden weights ($j$-order, $j\ge2$), automatically satisfied by combining the initial condition and the first-order update condition: $\alpha_l \prod_{i\in S}\|\Delta\mW_l^{(i)}\|_{\normrms} % [main:1329]
\prod_{i\notin S}\|\mW_l^{(i)}\|_{\normrms} % [main:1330]
= % [main:1331]
\Theta(1/L),\ \forall S \subseteq [k],\ |S|=j,\ j\in [k],\ l\in[L]$. % [main:1332]
Therefore, requiring the first-order update condition yields $\|\Delta{\mW}_l^{(i)}\|_{\normrms} = \Theta(1)$ for $\forall l\in[L],i\in[k]$. This is also in the same way as the two-layer case ($\|\Delta{\mW}_l^{(i)}\|_{\normrms} = \Theta(1)$ for $\forall l\in[L],i\in[2]$), thus leading to the same optimizer-related HPs adjustment. % [main:1355]
\item $\alpha_l \|\mW_l^{(2)}\|_{\normrms} \|\vb_l^{(1)}\|_{\normrms} = \Theta(1/L),\quad \forall l\in[L]$. % [main:1675]
\item $\alpha_l\|\vb_l^{(2)}\|_{\normrms} = \mathcal{O}(1/\sqrt{L}),\quad \forall l\in[L]$. % [main:1676]
\|\vb_l\|_{\normrms} = \Theta(1), % [main:1706]
\quad % [main:1707]
\|\Delta \vb_l\|_{\normrms} = \Theta(1), % [main:1708]
The initial condition $\|\vb_l\|_{\normrms} = \Theta(1)$ can be satisfied by setting $\sigma_{\vb_l} = \Theta(1)$, and the implementation for update condition $\|\Delta \vb_l\|_{\normrms} = \Theta(1)$ will be derived in Appendix~\ref{app: implementation opts HPs}. % [main:1712]
\Delta \mW_l = -\eta_l \bigl( \mA_l + \lambda_l \mW_l \bigr), % [main:2180]
\|\lambda_l \mW_l\|_{\normrms} % [main:2207]
This is a non-degenerate implementation convention: it keeps weight decay active % [main:2212]
in the update dynamics without letting it dominate the optimizer-driven term. % [main:2213]
Since matrix-based optimizers such as Muon and Shampoo are typically not used for bias parameters, we restrict our analysis of bias parameterization to vector-based optimizers such as SGD and AdamW. The same two rules, Equations~(\ref{eq:condition_wd_1}) and~(\ref{eq:condition_wd_2}), are then % [main:2221]
We note that momentum is typically omitted in standard $\mu$P analyses~\citep{TP4,TP4b,TP5} (e.g., by setting $\beta_1=\beta_2=0$ in AdamW), while in practical $\mu$P implementations the momentum coefficients are taken to be $\Theta(1)$. % [main:2225]
For vector-based optimizers such as SGD and AdamW, we assume that the effective update term $\mA_l$ has constant rank with respect to width and depth, i.e., $r(\mA_l)=\Theta(1)$. % [main:2237]
Block Multiplier % [main:2308]
& $\alpha_{\mathrm{base}}$ % [main:2309]
& \hl{$\alpha_{\mathrm{base}}/r_L$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:2310]
& \hl{$\alpha_{\mathrm{base}}/r_n$} \ \ll{($\alpha_{\mathrm{base}}$)} \\ % [main:2311]
Initial Variance % [main:2313]
& $\sigma^2_{\mathrm{base}}/d_0$ or $\sigma^2_{\mathrm{base}}$ % [main:2314]
& \hl{$\sigma^2_{\mathrm{base}}/r_n$} \ \ll{($\sigma^2_{\mathrm{base}}$)} % [main:2315]
& $\sigma^2_{\mathrm{base}}$ \\ % [main:2316]
Learning Rate % [main:2318]
& $\eta_{\mathrm{base}}$ % [main:2319]
& \hl{$\eta_{\mathrm{base}}/\sqrt{r_n}$} \ \ll{($\eta_{\mathrm{base}}$)} % [main:2320]
& $\eta_{\mathrm{base}}$ \\ % [main:2321]
Weight Decay % [main:2323]
& $\lambda_{\mathrm{base}}$ % [main:2324]
& \hl{$\lambda_{\mathrm{base}}\sqrt{r_n}$} \ \ll{($\lambda_{\mathrm{base}}$)} % [main:2325]
& $\lambda_{\mathrm{base}}$ \\ % [main:2326]
\Theta(1), & l = 0,\\ % [main:2354]
\Theta(\sqrt{\nin}), & l \in [L], \\ % [main:2355]
\Theta({\nin}), & l = L+1. % [main:2356]
\Theta(1), & l = 0,\\ % [main:2364]
\Theta(\sqrt{\nin}), & l \in [L], \\ % [main:2365]
\Theta(1), & l = L+1. % [main:2366]
Block Multiplier % [main:2395]
& $\alpha_{\mathrm{base}}$ % [main:2396]
& \hl{$\alpha_{\mathrm{base}}/r_L$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:2397]
& \hl{$\alpha_{\mathrm{base}}/r_n$} \ \ll{($\alpha_{\mathrm{base}}$)} \\ % [main:2398]
Initial Variance % [main:2400]
& $\sigma^2_{\mathrm{base}}/d_0$ or $\sigma^2_{\mathrm{base}}$ % [main:2401]
& \hl{$\sigma^2_{\mathrm{base}}/r_n$} \ \ll{($\sigma^2_{\mathrm{base}}$)} % [main:2402]
& $\sigma^2_{\mathrm{base}}$ \\ % [main:2403]
Learning Rate % [main:2405]
& \hl{$\eta_{\mathrm{base}}\sqrt{r_n}$} \ \ll{($\eta_{\mathrm{base}}$)} % [main:2406]
& $\eta_{\mathrm{base}}$ % [main:2407]
& \hl{$\eta_{\mathrm{base}}\sqrt{r_n}$} \ \ll{($\eta_{\mathrm{base}}$)} \\ % [main:2408]
Weight Decay % [main:2410]
& \hl{$\lambda_{\mathrm{base}}/\sqrt{r_n}$} \ \ll{($\lambda_{\mathrm{base}}$)} % [main:2411]
& $\lambda_{\mathrm{base}}$ % [main:2412]
& \hl{$\lambda_{\mathrm{base}}/\sqrt{r_n}$} \ \ll{($\lambda_{\mathrm{base}}$)} \\ % [main:2413]
Shampoo $\varepsilon$ % [main:2415]
& \hl{$\varepsilon_{\mathrm{base}}/r_n$} \ \ll{($\varepsilon_{\mathrm{base}}$)} % [main:2416]
& \hl{$\varepsilon_{\mathrm{base}}/r_L^2$} \ \ll{($\varepsilon_{\mathrm{base}}$)} % [main:2417]
& \hl{$\varepsilon_{\mathrm{base}}/r_n$} \ \ll{($\varepsilon_{\mathrm{base}}$)} \\ % [main:2418]
= % [main:2434]
-\,\eta_l \bigl(\,\underbrace{\mU_l \mV_l^\top}_{\mA_l} % [main:2435]
+ \lambda_l {\mW}_l\bigl), % [main:2436]
\Theta(1/\sqrt{\nout}), & l = 0,\\ % [main:2456]
\Theta(1), & l \in [L],\\ % [main:2457]
\Theta(\sqrt{\nin}), & l = L+1. % [main:2458]
\eta_0=\Theta(\sqrt{\nout}), \quad \eta_{L+1}=\Theta(\sqrt{\nin}). % [main:2477]
\end{align*} % [main:2492]
\eta_l^{(2)}=\Theta(1). % [main:2503]
\lambda_l^{(2)}=\Theta(1). % [main:2512]
Block Multiplier % [main:2550]
& $\alpha_{\mathrm{base}}$ % [main:2551]
& \hl{$\alpha_{\mathrm{base}}/r_L$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:2552]
& \hl{$\alpha_{\mathrm{base}}/r_n$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:2553]
&\hl{$\alpha_{\mathrm{base}}/r_L$} \ \ll{($\alpha_{\mathrm{base}}$)} \\ % [main:2554]
Initial Variance % [main:2556]
& $\sigma^2_{\mathrm{base}}/d_0$ or $\sigma^2_{\mathrm{base}}$ % [main:2557]
& \hl{$\sigma^2_{\mathrm{base}}/r_n$} \ \ll{($\sigma^2_{\mathrm{base}}$)} % [main:2558]
& $\sigma^2_{\mathrm{base}}$ % [main:2559]
&$\sigma^2_{\mathrm{base}}$ \\ % [main:2560]
Learning Rate % [main:2562]
& \hl{$\eta_{\mathrm{base}}{r_n}$} \ \ll{($\eta_{\mathrm{base}}$)} % [main:2563]
& \hl{$\eta_{\mathrm{base}}r_L$} \ \ll{($\eta_{\mathrm{base}}$)} % [main:2564]
& \hl{$\eta_{\mathrm{base}}{r_n}$} \ \ll{($\eta_{\mathrm{base}}$)} & % [main:2565]
\hl{$\eta_{\mathrm{base}}r_Lr_n$} \ \ll{($\eta_{\mathrm{base}}$)} \\ % [main:2566]
Weight Decay % [main:2568]
& \hl{$\lambda_{\mathrm{base}}/{r_n}$} \ \ll{($\lambda_{\mathrm{base}}$)} % [main:2569]
& \hl{$\lambda_{\mathrm{base}}/r_L$} \ \ll{($\lambda_{\mathrm{base}}$)} % [main:2570]
& \hl{$\lambda_{\mathrm{base}}/{r_n}$} \ \ll{($\lambda_{\mathrm{base}}$)} % [main:2571]
& \hl{$\lambda_{\mathrm{base}}/(r_Lr_n)$} \ \ll{($\lambda_{\mathrm{base}}$)} \\ % [main:2572]
\Theta(1/{\nout}), & l=0,\\ % [main:2642]
\Theta(1/L), & l\in[\,L\,],\\ % [main:2643]
\Theta(1), & l=L+1. % [main:2644]
\eta_0 = \Theta({\nout}), \quad % [main:2667]
\eta_{L+1} = \Theta({\nin}). % [main:2668]
\lambda_0 = \Theta(1/{\nout}), \quad % [main:2681]
\lambda_{L+1} = \Theta(1/{\nin}). % [main:2682]
\eta_l^{(2)} = \Theta(L). % [main:2698]
\lambda_l^{(i)}=\Theta(1/L),\qquad i=1,2. % [main:2706]
\Theta(\nout), & l=0,\\ % [main:2755]
\Theta(L\nout), & l\in[L]. % [main:2756]
\Theta(1/\nout), & l=0,\\ % [main:2763]
\Theta\left(1/(L\nout)\right), & l\in[L]. % [main:2764]
Block Multiplier % [main:2792]
& $\alpha_{\mathrm{base}}$ % [main:2793]
& \hl{$\alpha_{\mathrm{base}}/r_L$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:2794]
& \hl{$\alpha_{\mathrm{base}}/r_n$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:2795]
&\hl{$\alpha_{\mathrm{base}}/r_L$} \ \ll{($\alpha_{\mathrm{base}}$)} \\ % [main:2796]
Initial Variance % [main:2798]
& $\sigma^2_{\mathrm{base}}/d_0$ or $\sigma^2_{\mathrm{base}}$ % [main:2799]
& \hl{$\sigma^2_{\mathrm{base}}/r_n$} \ \ll{($\sigma^2_{\mathrm{base}}$)} % [main:2800]
& $\sigma^2_{\mathrm{base}}$ % [main:2801]
&$\sigma^2_{\mathrm{base}}$ \\ % [main:2802]
Learning Rate % [main:2804]
& $\eta_{\mathrm{base}}$ % [main:2805]
& \hl{$\eta_{\mathrm{base}}/r_n$} \ \ll{($\eta_{\mathrm{base}}$)} % [main:2806]
& $\eta_{\mathrm{base}}$ % [main:2807]
& $\eta_{\mathrm{base}}$ \\ % [main:2808]
Weight Decay % [main:2810]
& $\lambda_{\mathrm{base}}$ % [main:2811]
& \hl{$\lambda_{\mathrm{base}}r_n$} \ \ll{($\lambda_{\mathrm{base}}$)} % [main:2812]
& $\lambda_{\mathrm{base}}$ % [main:2813]
& $\lambda_{\mathrm{base}}$ \\ % [main:2814]
AdamW $\varepsilon$ % [main:2816]
& \hl{$\varepsilon_{\mathrm{base}}/r_n$} \ \ll{($\varepsilon_{\mathrm{base}}$)} % [main:2817]
& \hl{$\varepsilon_{\mathrm{base}}/(r_Lr_n)$} \ \ll{($\varepsilon_{\mathrm{base}}$)} % [main:2818]
& \hl{$\varepsilon_{\mathrm{base}}/r_n$} \ \ll{($\varepsilon_{\mathrm{base}}$)} % [main:2819]
& \hl{$\varepsilon_{\mathrm{base}}/(r_Lr_n)$} \ \ll{($\varepsilon_{\mathrm{base}}$)}\\ % [main:2820]
We simplify the full update rule by omitting the momentum and the stabilization term, i.e., setting $\beta_1 = 0$, $\beta_2 = 0$, and $\varepsilon_l = 0$. % [main:2851]
\Theta(1), & l = 0,\\ % [main:2875]
\Theta(\nin), & l \in [L],\\ % [main:2876]
\Theta(\nin), & l = L+1. % [main:2877]
\eta_0=\Theta(1), \quad \eta_{L+1}=\Theta(1). % [main:2896]
\lambda_0=\Theta(1), \quad \lambda_{L+1}=\Theta(1). % [main:2910]
\eta_l^{(2)}=\Theta(1/\nin). % [main:2922]
\lambda_l^{(2)}=\Theta(\nin). % [main:2931]
\eta_{\vb_l}=\Theta(1), \quad 0 \leq l \leq L, % [main:2951]
\lambda_{\vb_l}=\Theta(1), \quad 0 \leq l \leq L. % [main:2955]
Therefore, we need to ensure $\varepsilon_l = \Theta(\|\nabla_{\mathrm{Vec}(\mW_l)}\mathcal{L}\|_\normrms)$, the latter can be estimated based on the derivation for $\Vert\nabla_{\mW_l}\mathcal{L}\Vert_\normrms$ in Equation~(\ref{eqn: sgd gradient matrix}) of Appendix~\ref{app:sgd_mup}. % [main:2962]
$$\varepsilon_0 = \Theta(\frac{1}{\nout}).$$ % [main:2973]
$$\varepsilon_l = \Theta(\frac{1}{L\nout}), \quad l \in [L].$$ % [main:2983]
$$\varepsilon_{L+1} = \Theta(\frac{1}{\nin}).$$ % [main:2993]
\Theta(1/{\nout}), & l=0,\\ % [main:3009]
\Theta(1/(L\nout)), & l\in[L]. % [main:3010]
Therefore, we reuse AdamW's parameterizations in Table~\ref{tab: adamw-mup} for Lion. % [main:3035]
\mW_l^{(t)} = \mW_l^{(t-1)} - \eta^{(t)} \left(\mathrm{clip}\left(\frac{\vm_l^{(t)}}{\max\{\rho \vh_l^{(t)}, \varepsilon\}}, 1 \right) + \lambda_l {\mW_l^{(t-1)}}\right), % [main:3045]
It shows that Sophia has the same update-norm scaling as AdamW in Equation~(\ref{eq:Anorm_adam}), so Sophia shares AdamW's parameterizations in Table~\ref{tab: adamw-mup}. % [main:3087]
Therefore, the learning rate and weight decay of Shampoo share Muon's parameterizations in Table~\ref{tab: muon-wd mup}. % [main:3182]
Note that the hidden layer learning rate parameterization derived in~\citet[Table 1]{muon-cp} is $\frac{(\nout/\nin)^{1-(e_L+e_R)}}{L^{2(e_L+e_R)-1}n_{\mathrm{blk}}^{e_L+e_R}}$, where the $e_L$ and $e_R$ are the exponents of $\mL_l^{(t)}$ and $\mR_l^{(t)}$ which equal $\frac{1}{4}$ in the standard Shampoo as Equation~(\ref{eq:full_shampoo}), and $n_{\mathrm{blk}}$ is the number of blocks which equals $1$ when blocking is not used. In this case, $\frac{(\nout/\nin)^{1-(e_L+e_R)}}{L^{2(e_L+e_R)-1}n_{\mathrm{blk}}^{e_L+e_R}} = \sqrt{\nout/\nin} = \Theta(1)$, consistent with our result for Shampoo in Table~\ref{tab: muon-wd mup}. % [main:3184]
To make the stabilization term $\varepsilon_l$ effective and not dominate the update, we desire it to be of the same scale as the {spectral norms} of $\widehat{\mL}_l^{(t)}$ and $\widehat{\mR}_l^{(t)}$. % [main:3188]
\Theta({\frac{\nin}{\nout}}) = \Theta({\frac{1}{\nout}}), & l = 0,\\ % [main:3196]
\Theta(\frac{1}{L^2}{\frac{\nin}{\nout}}) = \Theta(\frac{1}{L^2}), & l \in [L],\\ % [main:3197]
\Theta({\frac{1}{\nin\nout}}) = \Theta({\frac{1}{\nin}}), & l = L+1, % [main:3198]
\Theta({\frac{1}{\nout}}), & l = 0,\\ % [main:3207]
\Theta(\frac{1}{L^2}), & l \in [L],\\ % [main:3208]
\Theta({\frac{1}{\nin}}), & l = L+1. % [main:3209]
Note that the hidden layer $\varepsilon_l$ parameterization derived in~\citet[Table 1]{muon-cp} is $\frac{\nin}{L^2\nout n_{\mathrm{blk}}}$, where the $n_{\mathrm{blk}}$ is the number of blocks which equals $1$ when blocking is not used. In this case,$\frac{\nin}{L^2\nout n_{\mathrm{blk}}} = \frac{\nin}{L^2\nout} = \Theta(\frac{1}{L^2})$, consistent with our result for Shampoo in Table~\ref{tab: muon-wd mup}. % [main:3213]
Therefore, SOAP shares Muon's parameterizations in Table~\ref{tab: muon-wd mup}. % [main:3269]
Note that the hidden layer learning rate parameterization derived in~\citet[Table 1]{muon-cp} is $\frac{\nout^{e_L/2}\nin^{e_R/2}}{\nin}$, where the $e_L$ and $e_R$ are the indicators for left- and right-side preconditioners, which equals $1$ for standard SOAP. In this case, $\frac{\nout^{e_L/2}\nin^{e_R/2}}{\nin} = \frac{\sqrt{\nout\nin}}{\nin} = \Theta(1)$, consistent with our result for SOAP in Table~\ref{tab: muon-wd mup}. % [main:3271]
Block Multiplier % [main:3295]
& $\alpha_{\mathrm{base}}$ % [main:3296]
& \hl{$\alpha_{\mathrm{base}}/r_L$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:3297]
& \hl{$\alpha_{\mathrm{base}}/r_n$} \ \ll{($\alpha_{\mathrm{base}}$)} \\ % [main:3298]
Initial Variance % [main:3300]
& $\sigma^2_{\mathrm{base}}/d_0$ or $\sigma^2_{\mathrm{base}}$ % [main:3301]
& \hl{$\sigma^2_{\mathrm{base}}/r_n$} \ \ll{($\sigma^2_{\mathrm{base}}$)} % [main:3302]
& $\sigma^2_{\mathrm{base}}$ \\ % [main:3303]
Learning Rate % [main:3305]
& $\eta_{\mathrm{base}}$ % [main:3306]
& $\eta_{\mathrm{base}}$ % [main:3307]
& \hl{$\eta_{\mathrm{base}}{r_n}$} \ \ll{($\eta_{\mathrm{base}}$)} \\ % [main:3308]
Weight Decay % [main:3310]
& $\lambda_{\mathrm{base}}$ % [main:3311]
& $\lambda_{\mathrm{base}}$ % [main:3312]
& \hl{$\lambda_{\mathrm{base}}/{r_n}$} \ \ll{($\lambda_{\mathrm{base}}$)} \\ % [main:3313]
\Delta{\mW}_l = -\eta_l\bigl(\,\underbrace{R\boldsymbol{\Phi}_l}_{\mA_l} + \lambda_l {\mW}_l\bigl), % [main:3326]
R = \Theta\left(\sqrt{\frac{\nout}{\nin}}\right),\quad \text{and} \quad \boldsymbol{\Phi}_l = \arg\max_{\boldsymbol{\Phi}} \langle \nabla_{\mW_l}\mathcal{L}, \boldsymbol{\Phi}\rangle % [main:3331]
\ \mathrm{s.t.} \ % [main:3332]
\Vert \boldsymbol{\Phi} \Vert_2 = 1, \ \Vert \mW_l - \eta_l \boldsymbol{\Phi} \Vert_2 = \Vert \mW_l\Vert_2 = R. % [main:3333]
= \sqrt{\frac{\nin}{\nout}} \Vert \mA_l \Vert_{2} = \sqrt{\frac{\nin}{\nout}}R \Vert \boldsymbol{\Phi}_l \Vert_{2} = \sqrt{\frac{\nin}{\nout}}\Theta\left(\sqrt{\frac{\nout}{\nin}}\right) = {\Theta(1)}. % [main:3339]
\eta_0=\Theta(1), \quad \eta_{L+1}=\Theta({\nin}). % [main:3359]
When $\lambda_l \neq 0$, given Equation~(\ref{eq:w_norm}) that $\|{\mW}_0\|_{\normrms} = \Theta(1)$ and $\|{\mW}_{L+1}\|_{\normrms} = \Theta(\nin)$, we have % [main:3361]
\lambda_0=\Theta(1), \quad \lambda_{L+1}=\Theta(1/{\nin}), % [main:3373]
\eta_l^{(2)}=\Theta(1). % [main:3385]
\lambda_l^{(2)}=\Theta(1). % [main:3394]
$\alpha_l=\Theta(1/\sqrt{L})$, which corresponds to maximizing the % [main:3421]
corresponding one-layer specialization of spectral Condition~\ref{condition: bias}. % [main:3476]
Block Multiplier % [main:3535]
& $\alpha_{\mathrm{base}}$ % [main:3536]
& \hl{$\alpha_{\mathrm{base}}/\sqrt{r_L}$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:3537]
& \hl{$\alpha_{\mathrm{base}}/r_n$} \ \ll{($\alpha_{\mathrm{base}}$)} \\ % [main:3538]
Initial Variance % [main:3540]
& $\sigma^2_{\mathrm{base}}/d_0$ or $\sigma^2_{\mathrm{base}}$ % [main:3541]
& \hl{$\sigma^2_{\mathrm{base}}/r_n$} \ \ll{($\sigma^2_{\mathrm{base}}$)} % [main:3542]
& $\sigma^2_{\mathrm{base}}$ \\ % [main:3543]
Learning Rate % [main:3545]
& $\eta_{\mathrm{base}}$ % [main:3546]
& \hl{$\eta_{\mathrm{base}}/\sqrt{r_n r_L}$} \ \ll{($\eta_{\mathrm{base}}$)} % [main:3547]
& $\eta_{\mathrm{base}}$ \\ % [main:3548]
Weight Decay % [main:3550]
& $\lambda_{\mathrm{base}}$ % [main:3551]
& \hl{$\lambda_{\mathrm{base}}\sqrt{r_n}$} \ \ll{($\lambda_{\mathrm{base}}$)} % [main:3552]
& $\lambda_{\mathrm{base}}$ \\ % [main:3553]
\eta_l=\Theta(\frac{1}{\sqrt{\nin L}}). % [main:3615]
\lambda_l=\Theta(\sqrt{\nin}). % [main:3629]
Block Multiplier % [main:3657]
& $\alpha_{\mathrm{base}}$ % [main:3658]
& \hl{$\alpha_{\mathrm{base}}/\sqrt{r_L}$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:3659]
& \hl{$\alpha_{\mathrm{base}}/r_n$} \ \ll{($\alpha_{\mathrm{base}}$)} \\ % [main:3660]
Initial Variance % [main:3662]
& $\sigma^2_{\mathrm{base}}/d_0$ or $\sigma^2_{\mathrm{base}}$ % [main:3663]
& \hl{$\sigma^2_{\mathrm{base}}/r_n$} \ \ll{($\sigma^2_{\mathrm{base}}$)} % [main:3664]
& $\sigma^2_{\mathrm{base}}$ \\ % [main:3665]
Learning Rate % [main:3667]
& \hl{$\eta_{\mathrm{base}}\sqrt{r_n}$} \ \ll{($\eta_{\mathrm{base}}$)} % [main:3668]
& \hl{$\eta_{\mathrm{base}}/\sqrt{r_L}$} \ \ll{($\eta_{\mathrm{base}}$)} % [main:3669]
& \hl{$\eta_{\mathrm{base}}\sqrt{r_n}$} \ \ll{($\eta_{\mathrm{base}}$)} \\ % [main:3670]
Weight Decay % [main:3672]
& \hl{$\lambda_{\mathrm{base}}/\sqrt{r_n}$} \ \ll{($\lambda_{\mathrm{base}}$)} % [main:3673]
& $\lambda_{\mathrm{base}}$ % [main:3674]
& \hl{$\lambda_{\mathrm{base}}/\sqrt{r_n}$} \ \ll{($\lambda_{\mathrm{base}}$)} \\ % [main:3675]
Shampoo $\varepsilon$ % [main:3677]
& \hl{$\varepsilon_{\mathrm{base}}/r_n$} \ \ll{($\varepsilon_{\mathrm{base}}$)} % [main:3678]
& \hl{$\varepsilon_{\mathrm{base}}/r_L$} \ \ll{($\varepsilon_{\mathrm{base}}$)} % [main:3679]
& \hl{$\varepsilon_{\mathrm{base}}/r_n$} \ \ll{($\varepsilon_{\mathrm{base}}$)} \\ % [main:3680]
\eta_l=\Theta(1/\sqrt{L}). % [main:3746]
\lambda_l=\Theta(1). % [main:3760]
\Theta(\frac{1}{L}), & l \in [L],\\ % [main:3797]
Block Multiplier % [main:3830]
& $\alpha_{\mathrm{base}}$ % [main:3831]
& \hl{$\alpha_{\mathrm{base}}/\sqrt{r_L}$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:3832]
& \hl{$\alpha_{\mathrm{base}}/r_n$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:3833]
& \hl{$\alpha_{\mathrm{base}}/\sqrt{r_L}$} \ \ll{($\alpha_{\mathrm{base}}$)} \\ % [main:3834]
Initial Variance % [main:3836]
& $\sigma^2_{\mathrm{base}}/d_0$ or $\sigma^2_{\mathrm{base}}$ % [main:3837]
& \hl{$\sigma^2_{\mathrm{base}}/r_n$} \ \ll{($\sigma^2_{\mathrm{base}}$)} % [main:3838]
& $\sigma^2_{\mathrm{base}}$ % [main:3839]
&$\sigma^2_{\mathrm{base}}$ \\ % [main:3840]
Learning Rate % [main:3842]
& \hl{$\eta_{\mathrm{base}}{r_n}$} \ \ll{($\eta_{\mathrm{base}}$)} % [main:3843]
& {$\eta_{\mathrm{base}}$} % [main:3844]
& \hl{$\eta_{\mathrm{base}}{r_n}$} \ \ll{($\eta_{\mathrm{base}}$)} & % [main:3845]
\hl{$\eta_{\mathrm{base}} r_n$} \ \ll{($\eta_{\mathrm{base}}$)} \\ % [main:3846]
Weight Decay % [main:3848]
& \hl{$\lambda_{\mathrm{base}}/{r_n}$} \ \ll{($\lambda_{\mathrm{base}}$)} % [main:3849]
& \hl{$\lambda_{\mathrm{base}}/\sqrt{r_L}$} \ \ll{($\lambda_{\mathrm{base}}$)} % [main:3850]
& \hl{$\lambda_{\mathrm{base}}/{r_n}$} \ \ll{($\lambda_{\mathrm{base}}$)} % [main:3851]
& \hl{$\lambda_{\mathrm{base}}/(r_n\sqrt{r_L})$} \ \ll{($\lambda_{\mathrm{base}}$)} \\ % [main:3852]
\Theta(1/\sqrt{L}), & l\in[\,L\,],\\ % [main:3908]
\Theta(1), & l=L+1. % [main:3909]
\end{cases} % [main:3910]
\eta_0 = \Theta({\nout}),\quad % [main:3922]
\eta_{L+1} = \Theta({\nin}),\quad % [main:3923]
\lambda_0 = \Theta(1/{\nout}), \quad % [main:3924]
\lambda_{L+1} = \Theta(1/{\nin}). % [main:3925]
\eta_l = \Theta(1). % [main:3944]
\lambda_l =\Theta(1/\sqrt{L}). % [main:3954]
\Theta(\nout), \quad l \leq L. % [main:3998]
\Theta(1/\nout), & l=0,\\ % [main:4008]
\Theta\left(1/(\nout\sqrt{L})\right), & l\in[L]. % [main:4009]
\alpha_l=\frac{a}{L}=\Theta(1/L), % [main:4030]
\quad % [main:4031]
\eta_l=\frac{L\eta_{\mathrm{base}}}{a^2}=\Theta(L). % [main:4032]
Block Multiplier % [main:4071]
& $\alpha_{\mathrm{base}}$ % [main:4072]
& \hl{$\alpha_{\mathrm{base}}/\sqrt{r_L}$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:4073]
& \hl{$\alpha_{\mathrm{base}}/r_n$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:4074]
&\hl{$\alpha_{\mathrm{base}}/\sqrt{r_L}$} \ \ll{($\alpha_{\mathrm{base}}$)} \\ % [main:4075]
Initial Variance % [main:4077]
& $\sigma^2_{\mathrm{base}}/d_0$ or $\sigma^2_{\mathrm{base}}$ % [main:4078]
& \hl{$\sigma^2_{\mathrm{base}}/r_n$} \ \ll{($\sigma^2_{\mathrm{base}}$)} % [main:4079]
& $\sigma^2_{\mathrm{base}}$ % [main:4080]
&$\sigma^2_{\mathrm{base}}$ \\ % [main:4081]
Learning Rate % [main:4083]
& $\eta_{\mathrm{base}}$ % [main:4084]
& \hl{$\eta_{\mathrm{base}}/(r_n\sqrt{r_L})$} \ \ll{($\eta_{\mathrm{base}}$)} % [main:4085]
& $\eta_{\mathrm{base}}$ % [main:4086]
& \hl{$\eta_{\mathrm{base}}/\sqrt{r_L}$} \ \ll{($\eta_{\mathrm{base}}$)} \\ % [main:4087]
Weight Decay % [main:4089]
& $\lambda_{\mathrm{base}}$ % [main:4090]
& \hl{$\lambda_{\mathrm{base}}r_n$} \ \ll{($\lambda_{\mathrm{base}}$)} % [main:4091]
& $\lambda_{\mathrm{base}}$ % [main:4092]
& $\lambda_{\mathrm{base}}$ \\ % [main:4093]
AdamW $\varepsilon$ % [main:4095]
& \hl{$\varepsilon_{\mathrm{base}}/r_n$} \ \ll{($\varepsilon_{\mathrm{base}}$)} % [main:4096]
& \hl{$\varepsilon_{\mathrm{base}}/(r_n\sqrt{r_L})$} \ \ll{($\varepsilon_{\mathrm{base}}$)} % [main:4097]
& \hl{$\varepsilon_{\mathrm{base}}/r_n$} \ \ll{($\varepsilon_{\mathrm{base}}$)} % [main:4098]
& \hl{$\varepsilon_{\mathrm{base}}/(r_n\sqrt{r_L})$} \ \ll{($\varepsilon_{\mathrm{base}}$)}\\ % [main:4099]
\eta_l=\Theta(\frac{1}{\nin \sqrt{L}}). % [main:4162]
\lambda_l=\Theta(\nin). % [main:4176]
\eta_{\vb_0}=\Theta(1), \quad \eta_{\vb_l}=\Theta(1/\sqrt{L}), \quad l \in [L]. % [main:4189]
\varepsilon_0 = \Theta(\frac{1}{\nout}). % [main:4220]
\varepsilon_l = \Theta(\frac{1}{\nout\sqrt{L}}), \quad l \in [L]. % [main:4232]
\varepsilon_{L+1} = \Theta(\frac{1}{\nin}). % [main:4244]
\Theta(1/{\nout}), & l=0,\\ % [main:4261]
\Theta(1/(\nout\sqrt{L})), & l\in[L]. % [main:4262]
Block Multiplier % [main:4293]
& $\alpha_{\mathrm{base}}$ % [main:4294]
& \hl{$\alpha_{\mathrm{base}}/\sqrt{r_L}$} \ \ll{($\alpha_{\mathrm{base}}$)} % [main:4295]
& \hl{$\alpha_{\mathrm{base}}/r_n$} \ \ll{($\alpha_{\mathrm{base}}$)} \\ % [main:4296]
Initial Variance % [main:4298]
& $\sigma^2_{\mathrm{base}}/d_0$ or $\sigma^2_{\mathrm{base}}$ % [main:4299]
& \hl{$\sigma^2_{\mathrm{base}}/r_n$} \ \ll{($\sigma^2_{\mathrm{base}}$)} % [main:4300]
& $\sigma^2_{\mathrm{base}}$ \\ % [main:4301]
Learning Rate % [main:4303]
& $\eta_{\mathrm{base}}$ % [main:4304]
& \hl{$\eta_{\mathrm{base}}/\sqrt{r_L}$} \ \ll{($\eta_{\mathrm{base}}$)} % [main:4305]
& \hl{$\eta_{\mathrm{base}}{r_n}$} \ \ll{($\eta_{\mathrm{base}}$)} \\ % [main:4306]
Weight Decay % [main:4308]
& $\lambda_{\mathrm{base}}$ % [main:4309]
& $\lambda_{\mathrm{base}}$ % [main:4310]
& \hl{$\lambda_{\mathrm{base}}/{r_n}$} \ \ll{($\lambda_{\mathrm{base}}$)} \\ % [main:4311]
\eta_{L+1}=\Theta({\nin}),\quad % [main:4346]
\lambda_0=\Theta(1), \quad % [main:4347]
\lambda_{L+1}=\Theta(1/{\nin}). % [main:4348]
\eta_l=\Theta(1/\sqrt{L}). % [main:4366]
\lambda_l=\Theta(1). % [main:4380]
The base initialization variance for matrix weights is set to $0.02^2$, and biases are initialized to zero. % [main:4470]
All models are trained with batch size $240$ for $1221$ iterations, corresponding to about $300$M tokens, using $120$ warmup iterations followed by cosine learning-rate decay to a minimum learning rate of $3\times10^{-5}$, gradient clipping of $1.0$, and the optimizer-specific settings described in the following sections. % [main:4472]
Following common practice~\citep{muon-kimi}, hidden matrix parameters are optimized by Muon-Kimi with Nesterov-style momentum $0.95$, while all other parameters (e.g., embeddings, LM head, and biases) are optimized by AdamW with $\beta_1=0.9$, $\beta_2=0.95$, and $\epsilon_\mathrm{base}=10^{-16}$. % [main:4538]
For learning-rate transfer experiments, both Muon-Kimi and AdamW use the same base learning rate $\eta_{\mathrm{base}}$, and weight decay is disabled. % [main:4539]
For weight-decay transfer experiments, we fix the base learning rate to $2^{-7}$ and sweep the base weight decay $\lambda_{\mathrm{base}}$. % [main:4543]
4 & 7.318 & 6.394 & 5.784 & {5.169} & 13.77 \\ % [main:4726]
8 & 6.775 & 5.974 & 5.426 & {4.811} & NaN \\ % [main:4727]
16 & 6.115 & 5.631 & 5.052 & {4.409} & 10.814 \\ % [main:4728]
32 & 5.809 & 5.328 & 4.706 & {4.233} & 4.282 \\ % [main:4729]
64 & 5.519 & 5.038 & 4.516 & {4.189} & 7.251 \\ % [main:4730]
128 & 5.316 & 4.896 & 4.484 & {4.313} & NaN \\ % [main:4731]
256 & 5.179 & 4.867 & {4.678} & 5.752 & NaN \\ % [main:4732]
\caption{\textbf{For Muon-Kimi-AdamW, without LayerNorm, the {CompleteP-style $\mu$P parameterization from Condition~\ref{condition: scale-invariant fl} ($k\ge2$)} has stable runs and approximately transfers the optimal base learning rate at large depth $L\ge 32$.} % [main:4740]
4 & 5.791 & \textbf{5.169} & 11.6 & NaN & 345.85 \\ % [main:4750]
8 & 5.741 & \textbf{5.084} & 131.43 & NaN & NaN \\ % [main:4751]
16 & 5.73 & \textbf{5.059} & 8.732 & 246.45 & 122.99 \\ % [main:4752]
32 & 5.734 & 5.069 & 4.275 & 3.964 & \textbf{3.894} \\ % [main:4753]
64 & 5.73 & 5.051 & 4.253 & 3.912 & \textbf{3.815} \\ % [main:4754]
128 & 5.728 & 5.052 & 4.214 & 3.862 & \textbf{3.742} \\ % [main:4755]
256 & 5.733 & 5.045 & 4.217 & 3.859 & \textbf{3.724} \\ % [main:4756]
Following common practice~\citep{jordan6muon,modded_nanogpt_2024}, hidden matrix parameters are optimized by Muon with a base learning rate of $\eta_{\mathrm{base}}$, and a Nesterov-style momentum of 0.95, while all other parameters (e.g., embedding layer, LM head, all biases) are updated by AdamW with a base learning rate of $\eta_{\mathrm{base}}/10$, $\beta_1=0.9$, $\beta_2=0.95$, $\epsilon_{\mathrm{base}}=10^{-16}$. We do not use weight decay in all learning rate transfer experiments. % [main:4977]
Following common practice~\citep{modded_nanogpt_2024}, hidden matrix parameters are optimized by Shampoo with a base learning rate of $\eta_{\mathrm{base}}$, $\beta_1=0.95$, $\beta_2=0.95$, a shampoo precondition frequency of $1$, a maximal precondition dimension of $20000$, $\epsilon_{\mathrm{base}}=10^{-8}$ for width scaling, and $\epsilon_{\mathrm{base}}=10^{-5}$ for depth scaling, while all other parameters (e.g., embedding layer, LM head, all biases) are updated by AdamW with a base learning rate of $2\eta_{\mathrm{base}}$, $\beta_1=0.9$, $\beta_2=0.95$, and $\epsilon_{\mathrm{base}}=10^{-16}$. We do not use weight decay in all learning rate transfer experiments. % [main:5154]
4 & 4.696 & 4.617 & 4.503 & 4.425 & 4.62 \\ % [main:5215]
8 & 4.721 & 4.638 & 4.511 & 4.421 & 4.634 \\ % [main:5216]
16 & 4.728 & 4.662 & 4.61 & 4.491 & 4.811 \\ % [main:5217]
32 & 4.783 & 4.754 & 4.72 & 4.704 & 4.966 \\ % [main:5218]
64 & 4.886 & 4.855 & 4.851 & 4.802 & 5.131 \\ % [main:5219]
128 & 5.033 & 5.023 & 4.994 & 4.983 & 5.276 \\ % [main:5220]
256 & 5.281 & 5.27 & 5.207 & 5.183 & 5.945 \\ % [main:5221]
4 & 4.696 & 4.605 & 4.511 & \textbf{4.487} & 4.623 \\ % [main:5237]
8 & 4.567 & 4.391 & \textbf{4.335} & 4.339 & 4.535 \\ % [main:5238]
16 & 4.544 & 4.293 & \textbf{4.265} & 4.273 & 4.415 \\ % [main:5239]
32 & 4.451 & 4.267 & 4.172 & \textbf{4.166} & 4.373 \\ % [main:5240]
64 & 4.407 & 4.198 & 4.134 & \textbf{4.109} & 4.625 \\ % [main:5241]
128 & 4.381 & 4.176 & \textbf{4.112} & 4.163 & 5.603 \\ % [main:5242]
256 & 4.371 & 4.159 & \textbf{4.1} & 4.379 & 5.601 \\ % [main:5243]
4 & 4.704 & 4.613 & 4.534 & 4.471 & 4.616 \\ % [main:5260]
8 & 4.693 & 4.472 & 4.383 & 4.349 & 4.548 \\ % [main:5261]
16 & 4.749 & 4.56 & 4.337 & 4.314 & 4.425 \\ % [main:5262]
32 & 4.82 & 4.597 & 4.439 & 4.277 & 4.377 \\ % [main:5263]
64 & 4.913 & 4.651 & 4.457 & 4.314 & 4.433 \\ % [main:5264]
128 & 5.045 & 4.787 & 4.575 & 4.428 & 4.493 \\ % [main:5265]
256 & 5.128 & 4.918 & 4.693 & 4.503 & 4.57 \\ % [main:5266]
Following common practice~\citep{DBLP:conf/iclr/Liu0HL024-sophia}, parameters are updated by Sophia with a base learning rate of $\eta_{\mathrm{base}}$, $\beta_1=0.965$, $\beta_2=0.99$, $\rho=0.05$, and a Hessian update frequency of $10$. % [main:5333]
4 & 5.967 & 5.61 & 5.235 & 5.249 & 5.314 \\ % [main:5395]
8 & 5.902 & 5.547 & 5.189 & 4.999 & 5.315 \\ % [main:5396]
16 & 5.881 & 5.541 & 5.226 & 5.263 & 5.76 \\ % [main:5397]
32 & 5.894 & 5.58 & 5.267 & 5.525 & 5.737 \\ % [main:5398]
64 & 5.922 & 5.65 & 5.402 & 6.047 & 6.29 \\ % [main:5399]
128 & 6.041 & 5.731 & 5.492 & 5.95 & 6.389 \\ % [main:5400]
256 & 6.087 & 5.822 & 6.892 & 6.498 & 6.51 \\ % [main:5401]
4 & 5.966 & 5.603 & \textbf{5.242} & 5.319 & 5.375 \\ % [main:5417]
8 & 5.895 & 5.544 & 5.178 & \textbf{4.935} & 5.225 \\ % [main:5418]
16 & 5.861 & 5.532 & 5.19 & \textbf{4.994} & 5.362 \\ % [main:5419]
32 & 5.812 & 5.497 & 5.162 & \textbf{4.906} & 5.237 \\ % [main:5420]
64 & 5.837 & 5.527 & 5.238 & \textbf{5.154} & 5.402 \\ % [main:5421]
128 & 5.861 & 5.599 & \textbf{5.329} & 5.384 & 5.915 \\ % [main:5422]
256 & 5.841 & 5.537 & \textbf{5.271} & 5.702 & 5.709 \\ % [main:5423]
```
