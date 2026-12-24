# DeepLoop: Depth Scaling for Looped Transformers

arXiv 2607.13491v2 · Shuzhen Li, Yifan Zhang, Jiacheng Guo, Quanquan Gu, Mengdi Wang (Princeton / UCLA) · source: `main.tex` (self-contained; `\input`s only `figures/fig1_overview.tex`, `main.tex:393`).

Anchors are `[m:N]` = `main.tex` line N. Dead text: the commented-out TikZ figure before `main.tex:391` is not transcribed.

## 1. Scope and setting

- A looped Transformer stores $K$ physical blocks and applies them for $R$ rounds: unrolled depth $N=KR$ [m:506-518], $J=2K$ physical residual sublayers (attention, MLP), $M=JR=2N$ sublayer visits [m:627-631]. Regime studied: $K$ fixed or small, $R$ growing [m:522-524].
- Subject: residual scale $\alpha$ and residual-branch init gain $\beta$ for **Post-LN** (DeepNorm-style) blocks with an added inner branch-input normalization [m:457-465, 632-646]. Pre-LN appears only as the experimental baseline [m:531-534, 1129-1132].
- Scaling axis: depth only (loop count at fixed $K$). No rule for width, batch, duration, vocabulary, experts or heads. No learning-rate, $\epsilon$ or weight-decay rule; optimizer dependence is absorbed into $O(\cdot)$ [m:694-697, 766-767].
- Proved: a first-order perturbation bound under an assumed per-visit sensitivity (sufficient condition) and the exponent threshold of that condition [m:1515-1585]. Empirical: LM ablations, downstream tasks, HRM on ARC-AGI, a $p$-sweep.

## 2. Notation and definitions

- Physical sublayer $j=(k,s)$, $s\in\{\mathrm{attn},\mathrm{ffn}\}$, $r$-th visit $i=(r,j)$ [m:627-630].
- Pre-LN $x_{\ell+1}=x_\ell+g_\ell(\mathrm{Norm}(x_\ell))$; Post-LN $x_{\ell+1}=\mathrm{Norm}(x_\ell+g_\ell(x_\ell))$ [m:531-539]; DeepNorm $x_{\ell+1}=\mathrm{Norm}(\alpha x_\ell+g_\ell(x_\ell;\theta_\ell))$ [m:550-552].
- **DeepLoop block** [m:633-642]: $x_{i+1}=\mathrm{Norm}\big(\alpha x_i+f_j(\mathrm{Norm}(x_i);\phi_j)\big)$, $i=1..M$, same $\phi_j$ for all $r$; both norms RMSNorm [m:643]; the loop entry is normalized by an input-embedding RMSNorm [m:646-647].
- $\beta$ is a per-matrix init gain, $W^{(0)}_{j,q}=\beta\,\widetilde W^{(0)}_{j,q}$, $q\in\mathcal S_j$ (the matrices DeepNorm scales), not a per-visit multiplier and not the sublayer output's std [m:658-677]. In the DeepNet background, $\mathcal S$ is "such as the value and output projections in attention and the feed-forward matrices" [m:563-566].
- **Visit-alignment coefficient** [m:769-785], with $\|U_{r,j}\|\le C_U\beta/\alpha$, $\|G_{r,j}\|\le C_G\beta/\alpha$:
  $$\kappa_R=\max_j\frac{\|\sum_r U_{r,j}\|\,\|\sum_r G_{r,j}\|}{R\,C_UC_G(\beta/\alpha)^2},\qquad 0\le\kappa_R\le R.$$
  $G_{r,j}$: the visit's effective update if it had its own parameter; $U_{r,j}$: its linearized output-sensitivity operator [m:752-755]. Orthogonal/independent visits $\kappa_R=O(1)$; fully aligned $\Theta(R)$ [m:784-785].

## 3. Assumptions

- **DeepNorm-scale local sensitivity** (`ass:local-sensitivity`) [m:688-692]: at each visit, both the linearized output map from a branch-parameter perturbation and the visit-wise effective update are $O(\beta/\alpha)$ in norm. Width, norm gain, heads, learning rate and optimizer preconditioning are constants inside $O(\cdot)$ [m:694-697].
- Analysis at initialization (norm gains 1, $\mathrm{RMS}(x_i)=1$) [m:647-649].
- Exponent threshold: $K$ fixed, $N=KR$, $M=2N$, $\kappa_R=\Theta(R^\gamma)$, $\gamma\in[0,1]$ [m:817-819].
- The worst case $\kappa_R=\Theta(R)$ is not claimed to be attained empirically [m:900, 1085-1086].

## 4. Rules

Family: $\alpha=(cN)^p$, $\beta=(dN)^{-p}$, so $\beta/\alpha=(cd)^{-p}N^{-2p}$ [m:806-813]; DeepNorm constants $(c,d)=(2,8)$ for a two-sublayer decoder block [m:847-848].

| quantity | DeepNorm | DeepLoop | anchor |
|---|---|---|---|
| skip scale $\alpha$ (inside the outer norm) | $(2N)^{1/4}$ | $(2N)^{1/2}$ | [m:877-878] |
| per-matrix init gain $\beta$ on $\mathcal S_j$ | $(8N)^{-1/4}$ | $(8N)^{-1/2}$ | [m:879-883] |
| $\beta/\alpha$ | $1/(2\sqrt N)$ | $1/(4N)$ | [m:884-885] |
| untied bound $M(\beta/\alpha)^2$ | $\Theta(1)$ | $\Theta(N^{-1})$ | [m:886-887] |
| aligned tied bound $MR(\beta/\alpha)^2$, fixed $K$ | $\Theta(R)$ | $\Theta(1/K)$ | [m:888-889] |

- Threshold: $p\ge(1+\gamma)/4$: $1/4$ decorrelated, $1/2$ aligned [m:824-832].
- Hierarchical reasoner with one-step gradient: $\alpha=(2N_g)^{1/2}$, $\beta=(8N_g)^{-1/2}$ with $M_g=2(K_H+C_LK_L)$, $N_g=M_g/2$ [m:962-966, 1030-1032, 1300]. Per-module $(\alpha_H,\beta_H),(\alpha_L,\beta_L)$ are admitted [m:1018-1025].
- **Not specified**: the base initializer $\widetilde W$ [m:578-579]; scales of the other matrices, norm gains, embeddings, head; LM learning rate, optimizer, $\epsilon$, weight decay (only "shared" with the baseline [m:1138-1139]); any Pre-LN looped rule.

## 5. Results

- **Lemma** `lem:rmsnorm-local` [m:1411-1427] (proof [m:1429-1449]): $\mathrm{RMS}(x)=1$, $\mathrm{RMS}(z)/\alpha\le c<1$, $\mathcal R(y)=y/\mathrm{RMS}(y)$ give $\mathcal R(\alpha x+z)=x+\dfrac{z-\langle x,z\rangle_d x}{\alpha}+O(\mathrm{RMS}(z)^2/\alpha^2)$.
- **Lemma** `lem:inner-norm` [m:1451-1468] (proved): $\mathcal R(x)=x$ at unit RMS; for $\mathrm{RMS}(x)>0$, $d\ge2$, $\partial\mathcal R(x)=\mathrm{RMS}(x)^{-1}(I-\hat x\hat x^\top)$. Text: the inner norm leaves the visit-wise constants unchanged or smaller, so all bounds hold for the DeepLoop block [m:1488-1510].
- **Proposition** `prop:untied` [m:1515-1524] (proved): under the assumption, $\|\Delta F\|\le C'M(\beta/\alpha)^2$; $M(\beta/\alpha)^2=O(1)$ is sufficient.
- **Proposition** `prop:tied-perturbation` [m:1541-1547] (proved [m:1555-1573]): $\|\Delta F\|\le C''M\kappa_R(\beta/\alpha)^2$; $M\kappa_R(\beta/\alpha)^2=O(1)$ is sufficient.
- **Corollary** `cor:aligned-loop` [m:1549-1553]: $\kappa_R=\Theta(R)\Rightarrow MR(\beta/\alpha)^2=O(1)$.
- **Proposition** `prop:exponent-threshold` [m:815-827] (proved [m:1575-1585]): the condition $M\kappa_R(\beta/\alpha)^2=O(1)$ holds uniformly as $R\to\infty$ iff $p\ge(1+\gamma)/4$.

## 6. Derivation logic

- Tying makes two aggregations: the update to $\phi_j$ is written by all $R$ visits and read by all $R$: $\Delta F_{\rm tied}=-\eta\sum_j(\sum_rU_{r,j})(\sum_tG_{t,j})+O(\eta^2)$ [m:436-441, 757-767].
- The relevant ratio is $\beta/\alpha$ because RMSNorm passes the branch through $1/\alpha$; RMSNorm keeps forward scale fixed, so only the update sensitivity binds [m:706-712].
- HRM: its blocks are Post-LN **without** the inner branch norm [m:925-929]; the bound is for the truncated training graph (last outer cycle) [m:959]; $\|\Delta F\|\le C''[J_H R_g^{H}\kappa_g^{H}+J_L R_g^{L}\kappa_g^{L}](\beta/\alpha)^2$ with $R_g^H=1$, $R_g^L=C_L$ [m:969-989]; $\bar\kappa_g=(J_H+J_LC_L\kappa_g^L)/M_g$ [m:1003-1015]. Aligned with $C_L\to\infty$ at fixed $K_H,K_L$: $p\ge1/2$; decorrelated, or $C_L$ fixed and $K\to\infty$: $p\ge1/4$ [m:1044-1065]. The paper takes $\mathcal L$ to be aligned and predicts $p=1/2$ [m:1067-1083].

## 7. Empirical claims

- LM: GPT-2 small / medium (hidden 768 / 1024, 12 / 24 layers), FineWeb-Edu 50B tokens, context 1024, batch 480, $R\in\{1,3,5,7\}$; baseline is pre-LN with standard init and no residual scaling, DeepLoop is the full sandwich block plus rule [m:1129-1150]. Single seed [m:1162].
- Final validation loss (baseline / DeepLoop) [m:1167-1176]:

| | $R=1$ | $R=3$ | $R=5$ | $R=7$ |
|---|---|---|---|---|
| small | 2.8627 / 2.8631 | 2.8077 / 2.7917 | 2.7910 / 2.7679 | 2.7700 / 2.7514 |
| medium | 2.6253 / 2.6264 | 2.5779 / 2.5627 | 2.5640 / 2.5444 | 2.5558 / 2.5280 |

- Eight `lm-evaluation-harness` tasks: best medium cell DeepLoop $R=7$, 1-shot Avg 55.20 vs baseline 54.62 [m:1228-1260]; small table, $R\in\{1,3,5\}$ only, [m:1614-1631].
- ARC-AGI-1, HRM ($K_H=K_L=4$, $C_L=2$, $M_g=24$, AdamATan2): vanilla HRM vs DeepLoop two-vote 36.50% → 39.75% [m:1300-1302, 1334-1335].
- $p$-sweep (GPT-2 small, $R=3$, DeepLoop block, $\alpha=(2N)^p$, $\beta=(8N)^{-p}$, 90-minute runs): seeds escaping the unigram floor $0/5,1/5,2/5,2/5,3/5,5/5,5/5$ for $p=0.30,0.35,\dots,0.60$; mean trained-attempt loss at step 2000 rises with $p$ (3.70 at 0.45 to 3.80 at 0.60) [m:1670-1683, 1707-1722].

## 8. Reference code

Project page: https://github.com/lszshu/DeepLoop [m:113].

## 9. Notes (ours, not the paper's)

### 9a. Errors and inconsistencies in the paper

1. **VERIFIED**: the $p$-sweep is said to test the threshold "directly" [m:1668-1671], but the threshold is boundedness as $R\to\infty$ [m:820-823] and the sweep has one $R=3$ [m:1670-1671], where changing $p$ changes only a finite ratio. At the chosen $p=0.5$, two of five seeds do not escape the floor [m:1711-1714].
2. **SUSPECTED**: the update side of the assumption ("visit-wise effective update $O(\beta/\alpha)$" [m:690-692]) does not hold for scale-invariant optimizers at a fixed learning rate: an Adam-like step's size is set by lr, not by the gradient's $\beta/\alpha$. The paper puts optimizer preconditioning into constants [m:694-697] and gives no lr rule, while its HRM runs use AdamATan2 [m:1301].
3. **SUSPECTED** (overclaim): the ARC-AGI result is said to bear out $p=1/2$ [m:1313-1318], but the only comparison is against vanilla HRM [m:1299-1301, 1334-1335], with no $p=1/4$ run, and $C_L=2$ is fixed, so $\kappa_g^L\le2$ and the $C_L\to\infty$ regime [m:1059-1064] is not exercised. Likewise the LM tables compare pre-LN with the whole DeepLoop block [m:1134-1138], so they do not isolate the exponent.
4. **SUSPECTED** (wording): "the minimal exponent for uniform boundedness" [m:900] is minimal for the upper bound $M\kappa_R(\beta/\alpha)^2$, a sufficient condition [m:1546]; necessity for $\Delta F$ is not shown (the abstract says the aligned regime "requires" the increase [m:101-102]).

The arithmetic of §4 and the thresholds was recomputed and agrees.

### 9b. Our files against the paper

**Looped depth in the engine.**
- The graph IR expresses full depth tying: `Graph.tie_depth` (`tensor_engine/graph.py:582-590`) shares a parameter across all layers of a stream; a $K$-layer looped unit would be a $K$-update block with every weight tied and depth $=R$ (our reading; no model or test derives that form here).
- The traced frontend cannot: a parameter shared between stack blocks is refused (`tensor_engine/frontend.py:4446-4447`; ALBERT-style tying, `docs/todo.md:1715-1718`). Probed on a one-block module looped in Python: with the loop count as a depth axis the trace raises "the builds trace to different graphs" (`frontend.py:5440`); at a fixed $R=3$ it traces, with no depth axis and `graph.depth_tied` empty. So the loop count is not a scaling axis of any traced model.
- First-step constants refuse depth-tied graphs (`tensor_engine/step_constants.py:2043-2045`).

**Alignment.**
- The engine reads depth-tied writes as coherent over depth (`Assumptions.depth_tied`, derived in `tensor_engine/roles.py:162-184`; forward requirement `tensor_engine/defn/fold.py:255-267`; `docs/findings_log.md:10224-10236`, inputs stated near-identical). That is the paper's $\gamma=1$. There is no tied analogue of an intermediate $\gamma$ (the `depth_coherence` $\beta$ option, `tensor_engine/assumptions.py:2923-2926`, is for update-built changes).
- The paper bounds only update sensitivity, not the forward sum of coherent branch writes (RMSNorm fixes forward scale [m:706-708]); the engine requires the branches summed over depth to stay within the stream's scale at init (`fold.py:265-267`) and applies coherent gains to tied gradients (`tensor_engine/solve.py:9147-9159`).

**Post-LN in the engine.**
- `x = N(x + f(x))` is a `stream_map` on the stream (`tensor_engine/primitives/stream_map.py:1-11`, a stated transport premise; `README.md:673`).
- `N(αx + f(x))` with $\alpha\ne1$ does not trace (probed: "no residual add found", `frontend.py:5240`; with $\alpha=(2N)^{1/2}$ over a depth axis the added blocks do not pair). An eps-free RMSNorm gives $\mathrm{RMSNorm}(\alpha x+f)=\mathrm{RMSNorm}(x+f/\alpha)$ for $\alpha>0$ (ours), so the paper's $\alpha$ acts as a branch multiplier $1/\alpha$, which the engine derives rather than reads.
- Untied Post-LN golden (an MLP stack with LayerNorm; `tests/golden/derivation/post_norm.txt:297-312`, Adam, μP): branch multiplier $L^{-1}$, hidden-matrix init $n^{-1/2}$ (no depth factor), lr $n^{-1}$, $\epsilon$ $L^{-1}n^{-1}$, in-block norm gain lr $L^{-1}$. The paper instead puts depth into $\alpha$ and the init gain $\beta$ and states no lr, $\epsilon$ or gain rule.

**Branch exponent.** `CLAUDE.md:23` takes residual multipliers $L^{-\alpha_{\rm eng}}$, $\alpha_{\rm eng}\in[\tfrac12,1]$. The paper's per-visit ratio $\beta/\alpha$ is $N^{-1/2}$ (DeepNorm) and $N^{-1}$ (DeepLoop) [m:884-885]; it is a ratio involving an init gain per matrix, not a branch multiplier with $\Theta(1)$ weights.

No file of ours cites this paper.
