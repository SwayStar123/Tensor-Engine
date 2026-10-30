# The AdEMAMix Optimizer: Better, Faster, Older
arXiv 2409.03137v2 · Matteo Pagliardini, Pierre Ablin, David Grangier · source: references/papers/ademamix/main.tex (the only content file; `math_commands.tex` only defines notation, e.g. `\vm`, `\vnu`, `\vg`, `\vtheta`, `\eps`)

Anchor convention: `[L:N]` = `[tex: main.tex:N]`, relative to `references/papers/ademamix/`. Paper labels are given as `label`. Lines starting with `%` are commented out and not transcribed.

## 1. Scope and setting

- Optimizer paper: Adam(W) plus a second, slow EMA of the gradient (AdEMAMix), with two schedulers (for $\alpha$ and $\beta_3$) [L:188, L:295-312].
- Models: decoder transformers 110M / 330M / 1.3B on RedPajama v2 (sequences of 1024 tokens, batch 64 / 96 / 128, 256k to 1.5M iterations) [L:378]; Mamba 168M on FineWeb [L:418, L:807]; ViT 24M / 86M on ImageNet-1k / -21k, batch 4096 [L:448, L:864].
- Scaling axes studied: model size, number of iterations (256k to 1.5M; fewer-iterations study at fixed 17B tokens) [L:405, L:1077]; batch size only in the fewer-iterations and $\beta_1=0$ studies [L:1094, L:1185]. No parameterization or width/depth/batch/duration transfer theory; no theorem or lemma environment in the source.
- Everything is empirical; the only derivations are the $\beta_3$ scheduler [L:481-504] and an $(\eta,\alpha)$ reparametrization [L:1214-1218].

## 2. Notation and definitions

- $\mathcal L_\theta$ loss; $g=\nabla_\theta\mathcal L_\theta(x)$ stochastic gradient on a batch $x$; $t>0$ timestep; $\eta$ learning rate; $\epsilon$ small constant; $\lambda\in\mathbb R^+$ weight decay; $m,\nu$ first and second moments, $(\beta_1,\beta_2)\in[0,1[^2$; initially $m^{(0)}=\nu^{(0)}=0$ [L:279, L:287].
- $\mathrm{EMA}(\beta,\mathcal G^T)=\beta\,\mathrm{EMA}(\beta,\mathcal G^{(T-1)})+(1-\beta)g^{(T)}=\sum_{i=0}^T\beta^i(1-\beta)g^{(T-i)}$ [L:176-179].
- $t_{half}=\ln(0.5)/\ln(\beta)-1$: number of past gradients receiving cumulative EMA weight 0.5; $t_{half}\approx6$ for $\beta=0.9$, $\approx6930$ for $\beta=0.9999$ [L:290, L:292]. Inverse $f^{-1}(t)=0.5^{1/(t+1)}$ [L:493].
- AdamW [L:280-285]: $m^{(t)}=\beta_1m^{(t-1)}+(1-\beta_1)g^{(t)}$, $\hat m^{(t)}=m^{(t)}/(1-\beta_1^t)$; $\nu^{(t)}=\beta_2\nu^{(t-1)}+(1-\beta_2)(g^{(t)})^2$, $\hat\nu^{(t)}=\nu^{(t)}/(1-\beta_2^t)$; $\theta^{(t)}=\theta^{(t-1)}-\eta\big(\hat m^{(t)}/(\sqrt{\hat\nu^{(t)}}+\epsilon)+\lambda\theta^{(t-1)}\big)$.
- New hyperparameters: $\beta_3$ (slow EMA), $\alpha$ (mixing weight), warmup times $T_\alpha$, $T_{\beta_3}$ ("up to four") [L:365, L:1010]; $\beta_{start}$ [L:310]; $T_{\alpha,\beta_3}$ [L:312].

## 3. Assumptions

None stated (no theory). Conditions the paper states for its empirical claims:
- The schedulers are for training from scratch; they have "no impact when AdEMAMix is activated later during training" and are only needed "to stabilise the optimization during the early training phase" [L:312, L:1276].
- "The method is best suited to settings where the number of iterations is important" (limitation); retaining gradient information over many thousands of steps "can pose a problem in domains requiring fast adaptation to a sudden distribution shift" [L:367].
- AdEMAMix "seems to perform best in scenarios with large" capacity/data ratio (ViT: outperforming the baseline "becomes difficult" at 320 epochs on ImageNet-1k) [L:450].

## 4. Rules / parameterization tables

### 4.1 AdEMAMix update [L:298-302]
- $m_1^{(t)}=\beta_1m_1^{(t-1)}+(1-\beta_1)g^{(t)}$, $\hat m_1^{(t)}=m_1^{(t)}/(1-\beta_1^t)$ [L:298].
- $m_2^{(t)}=\beta_3m_2^{(t-1)}+(1-\beta_3)g^{(t)}$ (slow EMA, no bias correction) [L:299].
- $\nu^{(t)}$, $\hat\nu^{(t)}$ as in AdamW [L:300].
- $\theta^{(t)}=\theta^{(t-1)}-\eta\big(\frac{\hat m_1^{(t)}+\alpha m_2^{(t)}}{\sqrt{\hat\nu^{(t)}}+\epsilon}+\lambda\theta^{(t-1)}\big)$ [L:301].
- Bias corrections: on $m_1$ and $\nu$ only. "Despite not using bias correction over $m_2$, which lets the momentum buffer fill itself slowly" [L:306]; code comment "no correction for beta3's EMA" [L:569].
- $\epsilon$ sits outside the square root of $\hat\nu$ [L:301, L:584]; weight decay is decoupled and multiplied by $\eta$ with the update [L:301, L:588-591].
- $\beta_1=0$: replace $\hat m_1^{(t)}$ by $g^{(t)}$; memory then equals AdamW's [L:359]. Otherwise extra memory is one buffer the size of $\theta$ [L:361].

### 4.2 Schedulers [L:309-312]
- $\alpha^{(t)}=f_\alpha(t,\alpha,T_\alpha)=\min\big(t\alpha/T_\alpha,\ \alpha\big)$ (linear) [L:309].
- $\beta_3^{(t)}=f_{\beta_3}(t,\beta_3,\beta_{start},T_{\beta_3})=\min\Big(\exp\Big(\frac{\ln\beta_{start}\ln\beta_3}{(1-t/T_{\beta_3})\ln\beta_3+(t/T_{\beta_3})\ln\beta_{start}}\Big),\ \beta_3\Big)$ [L:310].
- Why not a linear $\beta_3$ ramp: the same increment of $\beta$ changes $t_{half}$ very differently ($\delta_\beta=10^{-4}$ barely changes $t_{half}$ at $\beta=0.9$, but $0.999\to0.999+\delta_\beta$ increases it by 77); the scheduler is designed to "increase $t_{half}$ linearly" [L:307].
- Derivation [L:496-504]: $\beta(\mu)=f^{-1}((1-\mu)f(\beta_{start})+\mu f(\beta_{end}))=\exp\big(\frac{\ln\beta_{start}\ln\beta_{end}}{(1-\mu)\ln\beta_{end}+\mu\ln\beta_{start}}\big)$ with $\beta_{end}=\beta_3$, $\mu=t/T_{\beta_3}$ [L:504].
- Warmup times: $T_\alpha$ and $T_{\beta_3}$ are the times for $\alpha^{(t)}$, $\beta_3^{(t)}$ to reach their final values; "in practice we always set those two to the same value: $T_\alpha=T_{\beta_3}=T_{\alpha,\beta_3}$, and we typically use $T_{\alpha,\beta_3}=T$, with $T$ being the total number of iterations"; $\beta_{start}=\beta_1$ in all experiments [L:312, L:365, L:708].
- Exceptions to $T_{\alpha,\beta_3}=T$: constant-lr runs use $T_{\alpha,\beta_3}=500k$ with $\alpha=5$ [L:273]; switching from AdamW mid-training uses $T_{\alpha,\beta_3}=0$ [L:798], with $m_2^{(t_{switch})}=0$ and $t$ replaced by $t-t_{switch}$ in the scheduler equations if schedulers are used [L:411].
- $T_\alpha$, $T_{\beta_3}$ "should only be large enough to prevent instabilities early during training"; when training from scratch $T_{\alpha,\beta_3}$ "needs simply to be large enough to avoid early divergence" [L:365, L:1010]. $T_\alpha$ must be large enough to avoid divergence; "the necessity of increasing $\alpha$ linearly depends on the value of $\alpha$": smaller $\alpha$ can work with $T_\alpha=0$ [L:1037]. Without schedulers the update norm explodes early, even for small $\alpha$ [L:1288, L:1300]. For $1.3$B, without an $\alpha$-scheduler only $\alpha=1$ converges stably [L:1053].
- Algorithm `alg:ademamix` [L:314-333]: schedulers are "Optional" [L:322].

### 4.3 Defaults and tuned values
| Quantity | Value | Anchor |
|---|---|---|
| $\beta_1$, $\beta_2$ (AdEMAMix) | 0.9, 0.999 ("remain similar to AdamW") | [L:304, L:730-731, L:759-760, L:790-791] |
| $\beta_3$ | 0.9999 in all LLM experiments; 0.999 and 0.99999 also beat AdamW; 0.999995 does not; 0.99999 / 0.999 swept | [L:304, L:365, L:732, L:1022] |
| $\alpha$ | "$\alpha\in[4,10]$ work well in practice"; LLM runs use $\alpha\in\{5,8,10\}$ by model: 110M swept 2 to 20, bold 8 and 10; 330M bold 8; 1.3B bold 5; Mamba 8 | [L:304, L:378, L:733, L:762, L:793, L:818] |
| $\beta_{start}$ | $\beta_1$ | [L:312] |
| $T_\alpha=T_{\beta_3}$ | $T$ (total iterations) | [L:312, L:708, L:818] |
| code defaults | `lr=1e-3, betas=(0.9,0.999,0.9999), alpha=5.0, T_beta3=0, T_alpha=0, eps=1e-8, weight_decay=0.0` | [L:533-539] |
| $\epsilon$ | $10^{-8}$ (code skeleton default; no other value stated) | [L:538, L:626] |
| Weight decay $\lambda$ | 0.1 (LLMs, Mamba); 110M also swept 0.0 | [L:722, L:751, L:780, L:814] |
| Learning rate | 110M 0.001; 330M 0.0005; 1.3B AdamW 0.0005 and AdEMAMix 0.0003 (the AdamW lr "too high" for AdEMAMix, causing instabilities clipping could not fix); Mamba 0.0006; constant-lr 1.3B run $10^{-4}$ | [L:719, L:748, L:785, L:789, L:708, L:811, L:800] |
| lr schedule | 3000 warmup steps (2000 to 6000 swept at 110M), cosine decay to $10^{-5}$ | [L:378, L:720, L:723] |
| Gradient clipping | 110M 0.5; 330M and 1.3B 0.1; Mamba 1 | [L:725, L:754, L:783, L:813] |
| Batch size | 64 / 96 / 128 (110M / 330M / 1.3B); Mamba 120 sequences; ViT 4096 | [L:378, L:807, L:864] |
| AdamW baseline | $\beta_1=0.9$ ($0.99$ to $0.9999$ swept, worse), $\beta_2=0.999$ ($0.95$ swept) | [L:402, L:727-728, L:756-757, L:786-787] |
| ViT | AdamW lr $0.001$ to $0.005$, wd $0.03$ to $0.7$; AdEMAMix reuses them and sweeps $\alpha\in\{1,5,10,15,20\}$, $\beta_3\in\{0.999,0.9999\}$ | [L:860-861, L:847] |

No lr, $\epsilon$, $\beta$ or weight-decay scaling rule with width, depth, model size, batch size or duration is stated. The tuning protocol: tune AdamW at 110M, tune $\beta_3,\alpha$ for AdEMAMix on top, then re-tune only lr and clipping at 330M and 1.3B [L:708].

### 4.4 Statements on duration and batch size
- $T_{\alpha,\beta_3}$ tied to the total number of iterations $T$ [L:312]; no rule for $\beta_3$ versus $T$ or batch size.
- Fewer iterations at fixed 17B tokens ($110$M, batch $\{64,128,256,512\}$, iterations $\{256k,128k,64k,32k\}$): final loss rises as iterations fall, more for AdEMAMix ($\beta_3=0.9999$); at $32k$ and $64k$ iterations AdEMAMix still beats AdamW; $\beta_3=0.999$ is better for $T\in\{32k,64k\}$ and $0.9999$ for $T\in\{128k,256k\}$; "this experiment does not suggest that AdEMAMix is performing worse when using larger batches" (ViT batch 4096) [L:1077, L:1094, L:1118].
- $\beta_1=0$: more unstable at larger batch (batch $\{4,\dots,128\}$ at 110M), final loss similar to $\beta_1=0.9$; at 1.3B $\beta_1=0$ final loss slightly better [L:1185, L:1197].
- $\beta_3$ chosen so $t_{half}$ is on the order of thousands of steps; $\beta_3=0.9999$ spreads half the mass over about 6930 steps [L:292].

### 4.5 Reparametrization [L:1214-1218]
$\eta(m_1+\alpha m_2)=\hat\eta((1-\hat\alpha)m_1+\hat\alpha m_2)$ with $\hat\eta=\eta(\alpha+1)$, $\hat\alpha=\alpha/(\alpha+1)$ [L:1216]. With schedulers on $\eta$ (cosine) and $\alpha$ (linear) the two forms are "not equivalent" unless the schedulers are changed to $\hat\eta^{(t)}=\eta^{(t)}(\alpha^{(t)}+1)$, $\hat\alpha^{(t)}=\alpha^{(t)}/(\alpha^{(t)}+1)$ [L:1214-1218, L:1252-1254]. The convex form tested worse for all $(\eta,\alpha)$ pairs tried [L:1235].

### 4.6 Vectors, embeddings, head
No distinction between parameter types: the update applies elementwise to every parameter. Nothing stated about embeddings, norms or output layers.

## 5. Theorems, lemmas, propositions, corollaries
None. Derivation of the $\beta_3$ scheduler: [L:481-504] (Section 4.2). Reparametrization identity: [L:1216].

## 6. Derivation logic / heuristics

1. A single EMA cannot give both a high weight to recent gradients and a non-negligible weight to old ones (Fig. `fig:limitation-EMA`) [L:184, L:273].
2. Add a slow EMA ($\beta_3$ large) next to a fast one ($\beta_1$ small): "While changing the direction of the slow momentum is difficult, any adjustment orthogonal to that direction is easy" [L:184-186, L:188].
3. Large $\beta_3$ early causes large update norms and divergence, so $\alpha$ and $\beta_3$ are warmed up; $\alpha$ linearly, $\beta_3$ so that $t_{half}$ grows linearly [L:306-307].
4. Raising AdamW's $\beta_1$ (even with the same scheduler) does not reproduce the gain [L:402, L:1148, L:1162].
5. $\alpha$ is applied as $m_1+\alpha m_2$ rather than a convex combination [L:1214-1218]; lr is reduced to compensate for $\alpha$ [L:233].

## 7. Empirical claims

- LLM (Fig. `fig:llm_results`) [L:204, L:405]: 110M, 256k iterations $\approx$ AdamW at 500k; 1.3B, 770k iterations on par with AdamW at 1.5M ("$51\%$ fewer tokens (an economy of $96$M tokens)"); 1.3B on 101B tokens $\approx$ AdamW on 197B (+95%). The gap grows with iterations then stays constant under a constant lr [L:405, L:409].
- Training time: slightly slower per step; AdamW's extra iterations in the same time (2379 at 110M, 5421 at 1.3B) would not close the gap [L:397, L:407].
- Resume from AdamW (Fig. `fig:time_resume`): $m_2=0$, no schedulers; the earlier the switch the larger the gain, with diminishing returns; $\alpha=2$ (110M), $\alpha=1$ (1.3B), $\beta_3=0.9999$ [L:411, L:798, L:1276].
- Forgetting: AdamW forgets a training batch faster; AdEMAMix's loss on a batch keeps improving for thousands of iterations; decaying lr is the main control of how much a batch is remembered [L:413, L:946-967].
- Mamba 168M, $T\in\{64k,128k\}$: consistent improvement [L:418-419, L:818].
- ViT: easy to beat AdamW at low capacity/data ratio, hard at 320 epochs on ImageNet-1k [L:443, L:450].
- Sensitivity: $\alpha$ sweet spot 10 at 110M with $\beta_3=0.9999$, and $\beta_3$ sweet spot 0.9999 (0.999995 does not beat AdamW) [L:1022]; gradient clipping smooths curves, little effect on final loss; $\beta_1<0.9$ gives spikes, final loss unaffected [L:1010, L:1069].
- Lion tuned on 110M does not beat tuned AdamW; $\beta>0.99$ mostly diverged [L:1436]. A third momentum (Ad3EMAMix) gives no gain [L:1470, L:1477]. DEMA / AdMeta use nested EMAs that reduce recent-gradient weight [L:1363-1384].
- ICL benchmarks at 1M steps, batch 128, about 131B tokens: AdEMAMix wins most tasks [L:894].
- Seeds: not stated in the TeX.

## 8. Reference code pointers

- Official implementation https://github.com/apple/ml-ademamix (PyTorch and Optax/JAX) [L:521, L:601].
- PyTorch skeleton [L:523-595]; Optax skeleton [L:603-680]. In both, the step counter used for the schedulers and for bias correction is separate: Optax keeps `count` (bias correction) and `count_m2` (scheduler clock) [L:612-613, L:657-658, L:662-664].

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

- VERIFIED (typo): Algorithm `alg:ademamix` line "Apply bias corrections" writes $\hat\nu_1^{(t)}\leftarrow\nu_1^{(t)}/(1-\beta_2^t)$ [L:328]; only $\nu$ is defined [L:327, L:300] (no $\nu_1$).
- VERIFIED (arithmetic): [L:405] says 770k vs 1.5M iterations reach the same loss with "$51\%$ fewer tokens (an economy of $96$M tokens)". With batch 128 and 1024 tokens ($131{,}072$ tokens/step) [L:378]: $770k/1.5M=51.3\%$ of the baseline's tokens, i.e. $48.7\%$ fewer; the saving is $730k\times131{,}072\approx95.7$B tokens, i.e. $96$B, not $96$M.
- VERIFIED (inconsistent captions): the 2D toy example starts at $x^{(0)}=(0.3,1.5)$ in the text [L:1130] and at $[0.3,-1.5]$ in the figure caption [L:1142].
- SUSPECTED: the schedulers divide by $T_\alpha$, $T_{\beta_3}$ [L:309-310], but the paper uses $T_{\alpha,\beta_3}=0$ when resuming from AdamW [L:798] and the code defaults are `T_alpha=0, T_beta3=0` [L:536-537]; at $T=0$ the formulas are undefined and the convention ($\alpha^{(t)}=\alpha$, $\beta_3^{(t)}=\beta_3$ at $T=0$) is not stated in the formulas.
- VERIFIED (typo in code skeleton): the Optax state is declared with field `count_m2` [L:613] but `init_fn` builds it with `count_mu2=` [L:649]; `update_fn` reads `state.count_m2` [L:657].
- SUSPECTED: after a switch the text says to replace $t$ by $t-t_{switch}$ in the scheduler equations [L:411]; it does not say whether bias correction of $m_1,\nu$ also restarts (the Optax skeleton keeps two clocks, `count` for bias correction and `count_m2` for the schedulers [L:662-664]).
- The symbol $\alpha$ is reused for Lion's interpolation weight [L:1407], unrelated to AdEMAMix's $\alpha$ (notation only).

### 9b. Discrepancies with our files

- `docs/cloud_leads/24.md:18` states "AdEMAMix: two momentum EMAs. The slow EMA's clock must follow the engine's memory classes." The paper fixes $\beta_3=0.9999$ and ties $T_{\alpha,\beta_3}$ to $T$ [L:312]; it states no rule for $\beta_3$ as a function of duration or batch size. `tests/references.py` `ADEMAMIX_CLOCKS` records the fixed $\beta_3$ against the engine's $1-\beta_3\propto B/D$ (`filter_transforms.ADEMAMIX_CLOCK`), with the fewer-iterations study [L:1094, L:1118] as evidence, and the warmup $T_{\alpha,\beta_3}=T\propto D/B$, which the engine states rather than derives.
- The update is $m_1+\alpha m_2$ with $\alpha$ unnormalised (not $\sum$ of weights 1) [L:301]; any engine step-size accounting must carry the effective gain $1+\alpha$ (the paper's own statement: lr "reduced ... to compensate for the influence of $\alpha$" [L:233], and AdEMAMix at 1.3B needs a lower lr than AdamW [L:708, L:785, L:789]).
- Engine: `filter_transforms.ADEMAMIX`.
- `experiments/prodigy.py:26` and `experiments/xarch_adamg.py:24` use a `beta3` argument with a different meaning (Prodigy's / AdamG's numerator / denominator EMA); not AdEMAMix's $\beta_3$.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. `tests/references.py` points every sourced value here.

`ademamix/main.tex`:

```tex
A key component in many of these iterative optimization algorithms is momentum, which has long been shown to accelerate convergence~\citep{nemirovskii1985optimal} and often leads to solutions with superior generalization properties \citep{sutskever13}. By accumulating gradient vectors over successive optimization steps, momentum helps overcome small local variations of the loss landscape, potentially escaping shallow local minima, and accelerate in plateau regions \citep{QIAN1999145,Ruder16,goh2017why}. Both SGD with momentum (SGD+M) and Adam incorporate momentum under the form of Exponential Moving Averages (EMAs) of past gradients $\gG^T = \{\vg^{(0)},\ldots,\vg^{(T)}\}$: % [L:176]
\begin{align*}\tag{EMA} % [L:177]
\text{EMA}(\beta, \gG^T) \triangleq \beta \cdot \text{EMA}(\beta, \gG^{(T-1)}) + (1-\beta) \vg^{(T)} = \sum_{i=0}^T \beta^i (1-\beta) \vg^{(T-i)} . % [L:178]
\end{align*} % [L:179]
\begin{align*} % [L:280]
\begin{cases} % [L:281]
\vm^{(t)} = \beta_1 \vm^{(t-1)} + (1-\beta_1) \vg^{(t)} , \quad \quad \hat{\vm}^{(t)} = \frac{\vm^{(t)}}{1-\beta_1^t} \\ % [L:282]
\vnu^{(t)} = \beta_2 \vnu^{(t-1)} + (1-\beta_2) {\vg^{(t)}}^2 , \quad \quad \hat{\vnu}^{(t)} = \frac{\vnu^{(t)}}{1-\beta_2^t} \\ % [L:283]
\vtheta^{(t)} = \vtheta^{(t-1)} - \eta \big( \frac{\hat{\vm}^{(t)}}{\sqrt{\hat{\vnu}^{(t)}}+\eps} + \lambda \vtheta^{(t-1)} \big) . % [L:284]
\end{cases}\tag{AdamW}\label{eq:adam} % [L:285]
\end{align*} % [L:286]
With $t>0$ being the timestep, $\eta$ being the learning rate, and $\eps$ a small constant. Initially $\vm^{(t=0)}=\vnu^{(t=0)}=\mathbf{0}$. To prevent the bias induced by the initial $\vm^{(t=0)}$ and $\vnu^{(t=0)}$, the outputs of the two EMAs are corrected into $\hat{\vm}^{(t)}$ and $\hat{\vnu}^{(t)}$. Those are used to compute the final weight update, scaled by the learning rate. % [L:287]
\textbf{How far to look into the past?} A typical value for $\beta_1$ is $0.9$. Fig.~\ref{fig:limitation-EMA} shows the weights given to past gradients for different values of $\beta$. The larger the $\beta$, the more uniform the average is. To put this in perspective---observing that $\sum_{i=0}^\infty \beta^i(1-\beta)=1$ for $\beta\in [0,1[$---the number of successive previous steps receiving a cumulative weight of $0.5$, is $t_{half}=\frac{\ln(0.5)}{\ln(\beta)}-1$. For $\beta=0.9$, $t_{half}\approx 6$, meaning that half of the weight is given to the previous six gradients. This observation can also be extended to SGD with e.g. polyak or nesterov momentums \citep{polyak,Nesterov1983AMF}, which typically relies on similar $\beta$ values. The value of $\beta_1$ is rarely increased beyond $\sim 0.9$. % [L:290]
\begin{align*} % [L:296]
\begin{cases} % [L:297]
\vm_1^{(t)} = \beta_1 \vm_1^{(t-1)} + (1-\beta_1) \vg^{(t)} , \quad \quad \hat{\vm}_1^{(t)} = \frac{\vm_1^{(t)}}{1-\beta_1^t} \\ % [L:298]
\textcolor{blue}{\vm_2^{(t)}} \textcolor{blue}{= \beta_3 \vm_2^{(t-1)} + (1-\beta_3) \vg^{(t)}} \\ % [L:299]
\vnu^{(t)} = \beta_2 \vnu^{(t-1)} + (1-\beta_2) {\vg^{(t)}}^2 , \quad \quad \hat{\vnu}^{(t)} = \frac{\vnu^{(t)}}{1-\beta_2^t} \\ % [L:300]
\vtheta^{(t)} = \vtheta^{(t-1)} - \eta \big(\frac{\hat{\vm}_1^{(t)} \textcolor{blue}{+ \alpha \vm_2^{(t)}}}{\sqrt{\hat{\vnu}^{(t)}}+\eps} + \lambda \vtheta^{(t-1)} \big) . % [L:301]
\end{cases}\tag{AdEMAMix}\label{eq:ademamix} % [L:302]
\end{align*} % [L:303]
In our experiments, while the values of $\beta_1, \beta_2$ remain similar to those of \eqref{eq:adam}, we often use $\beta_3=0.9999$. We find $\alpha \in[4,10]$ to work well in practice. % [L:304]
\textbf{Tackling early training instabilities.} Early training instabilities are commonplace when training deep models, and empirically motivated the introduction of methods such as learning rate warmup and gradient clipping. \citet{gilmer2022a} show how the use of learning rate warmup can be justified from a curvature perspective; allowing the iterates to move to parts of the optimization landscape where larger learning rates are stable. While we use learning rate warmup in all our experiments, we still noticed AdEMAMix models using a large $\beta_3$ would diverge early. This, despite not using bias correction over $\vm_2$, which lets the momentum buffer fill itself slowly. Those failed runs are characterized by updates of large magnitudes in the early phase of training (see App.~\ref{app:misc}, Fig.~\ref{fig:exploding-norm}). % [L:306]
For this reason, we progressively increase the values of $\beta_3$ and $\alpha$ using schedulers. For $\alpha$ we use a linear scheduler. A linear scheduler for $\beta_3$ would be ill-fitted as the same increment of $\beta_3$ has a different impact for different values of $\beta_3$. For instance, observe that an increase of $\beta$ of $\delta_\beta=0.0001$ barely increases the $t_{half}$ for $\beta=0.9$, while $0.999\rightarrow 0.999+\delta_\beta$ increases the $t_{half}$ of $77$. For this reason, we design the $\beta_3$ scheduler to \emph{increase $t_{half}$ linearly} (see App.~\ref{app:beta_scheduler} for a derivation of that scheduler). The two schedulers are summarized below: % [L:307]
\begin{align*} % [L:308]
\alpha^{(t)} &= f_\alpha(t,\alpha,T_\alpha) = \min(\frac{t\alpha}{T_\alpha}, \alpha), \tag{$f_\alpha$} \\ % [L:309]
\beta_3^{(t)} &= f_{\beta_3}(t,\beta_3,\beta_{start},T_{\beta_3}) = \min\big(\exp\big(\frac{\ln(\beta_{start})\ln(\beta_3)}{(1-\frac{t}{T_{\beta_3}})\ln(\beta_3)+ \frac{t}{T_{\beta_3}} \ln(\beta_{start})}\big), \beta_3\big) . \tag{$f_{\beta_3}$}\label{eq:schedulers} % [L:310]
\end{align*} % [L:311]
With $T_\alpha$ and $T_{\beta_3}$ are resp. the warmup times for $\alpha^{(t)}$ and $\beta^{(t)}_3$ to reach their final and maximal values. In practice we always set those two to the same value: $T_\alpha=T_{\beta_3}=T_{\alpha,\beta_3}$, and we typically use $T_{\alpha,\beta_3}=T$, with $T$ being the total number of iterations. $\beta_{start}$ is always set to $\beta_1$ in our experiments. The use of those schedulers is not always required, especially, we found those have no impact when AdEMAMix is activated later during training (see Fig.~\ref{fig:time_resume}). The full AdEMAMix optimizer, including the schedulers, is shown in Alg.~\ref{alg:ademamix}. % [L:312]
\begin{algorithmic}[1] % [L:317]
\State {\bfseries Input:} Data distribution $\gD$. Initial model parameters $\vtheta^{(0)}$. Number of iterations $T$. Learning rate $\eta$. $\epsilon$ a small constant. AdamW parameters: $\beta_1$, $\beta_2$ and $\lambda$. \textcolor{blue}{AdEMAMix parameters $\beta_3$, $\alpha$. Warmup parameter $T_{\alpha,\beta_3}$, note that we usually set it to $T$. $\beta_{start}$ is usually set to $\beta_1$.} % [L:318]
\State Initialize timestep: $t \leftarrow 0$ \State Initialize EMAs: $\vm_1^{(0)} \leftarrow \mathbf{0}$ , \textcolor{blue}{$\vm_2^{(0)} \leftarrow \mathbf{0}$} , $\vnu^{(0)} \leftarrow \mathbf{0}$ % [L:319]
\For{$t \in [T]$} % [L:320]
\State $t \leftarrow t+1$ % [L:321]
\State Optional: use schedulers $\eta^{(t)}$\textcolor{blue}{, $\beta_3^{(t)}\leftarrow f_{\beta_3}(t,\beta_3,\beta_{start},T_{\alpha,\beta_3})$ and $\alpha^{(t)}\leftarrow f_{\alpha}(t,\alpha,T_{\alpha,\beta_3})$} % [L:322]
\State Sample batch: $x \sim \gD$ % [L:323]
\State Compute gradient: $\vg^{(t)} \leftarrow \nabla_{\vtheta} \gL_{\vtheta^{(t-1)}}(\vx)$ % [L:324]
\State Update the fast EMA $\vm_1$: $\vm_1^{(t)} \leftarrow \beta_1 \vm_1^{(t-1)} + (1-\beta_1) \vg^{(t)}$ % [L:325]
\State \textcolor{blue}{Update the slow EMA $\vm_2$: $\vm_2^{(t)} \leftarrow \beta_3^{(t)} \vm_2^{(t-1)} + (1-\beta_3^{(t)}) \vg^{(t)}$} % [L:326]
\State Update the second moment estimate: $\vnu^{(t)} \leftarrow \beta_2 \vnu^{(t-1)} + (1-\beta_2) {\vg^{(t)}}^2$ % [L:327]
\State Apply bias corrections: $\hat{\vm}_1^{(t)} \leftarrow \frac{\vm_1^{(t)}}{1-\beta_1^t}$ , $\hat{\vnu}_1^{(t)} \leftarrow \frac{\vnu_1^{(t)}}{1-\beta_2^t}$ % [L:328]
\State Update parameters: $\vtheta^{(t)} \leftarrow \vtheta^{(t-1)} - \eta^{(t)} \big(\frac{\hat{\vm}_1^{(t)} \textcolor{blue}{+ \alpha^{(t)} \vm_2^{(t)}}}{\sqrt{\hat{\vnu}^{(t)}}+\eps} + \lambda \vtheta^{(t-1)} \big)$ % [L:329]
\EndFor % [L:330]
\State \textbf{Return} optimized parameters $\vtheta^{(T)}$ % [L:331]
\textbf{Using $\beta_1=0$ to save memory.} By setting $\beta_1=0$, we can save on memory by replacing $\hat{\vm}_1^{(t)}$ by $\vg^{(t)}$. In this case, the memory cost of AdEMAMix is the same as for AdamW. We show in App.~\ref{app:hyperparam_sensitivity} (Fig.~\ref{fig:b1_sweep}) and App.~\ref{app:removing_m1} that using $\beta_1=0$ often works, at the cost of potentially less stable training. % [L:359]
\textbf{Hyperparameter sensitivity.} While we introduce up to four new hyperparameters: $\alpha$, $\beta_3$, $T_{\alpha}$, and $T_{\beta_3}$, in practice we always set $T_\alpha=T_{\beta_3}=T_{\alpha,\beta_3}$, and use $T_{\alpha,\beta_3}=T$ in most cases. We show in App.~\ref{app:hyperparam_sensitivity} that $T_{\alpha}$ and $T_{\beta_3}$ should only be large enough to prevent instabilities early during training. While all of our experiments on language modeling use $\beta_3=0.9999$, other values such as $0.999$ or even $0.99999$ still can outperform the AdamW baseline (see App.~\ref{app:hyperparam_sensitivity}, Fig.~\ref{fig:alpha_beta_hyp}). On vision tasks, the scatter plots in Fig.~\ref{fig:vit_results} show all the AdEMAMix models trained for those experiments, highlighting how easy it can be to find good $\alpha$ and $\beta_3$ values. Overall, we find the ranges of values of $\alpha,\beta_3$ and $T_{\alpha,\beta_3}$ providing improvements over AdamW to be wide. See App.~\ref{app:hyperparam_sensitivity} for hyperparameter sweeps. % [L:365]
\textbf{Limitations.} AdEMAMix consists in leveraging very old gradients. Therefore, the method is best suited to settings where the number of iterations is important. We report on this effect in App.~\ref{app:fewer_iters}, additionally showing how smaller values of $\beta_3$ (e.g. $\beta_3=0.999$) can be better for low iterations scenarios. Moreover, retaining gradient information over many thousands steps can pose a problem in domains requiring fast adaptation to a sudden distribution shift. % [L:367]
Let's consider $S(t)$, the sum of the weights given to the last $t$ gradients by an EMA parameterized by $\beta \in [0,1[$: % [L:481]
\begin{equation*} % [L:482]
S(t) = (1-\beta) \sum_{i=0}^t \beta^i % [L:483]
\end{equation*} % [L:484]
We want to know which timestep $t$ would correspond to a cumulative weight of $0.5$: % [L:485]
\begin{equation*} % [L:486]
(1-\beta) \sum_{i=0}^t \beta^i = 0.5 \Leftrightarrow \beta^{t+1} = 0.5 \Leftrightarrow t = \frac{\ln(0.5)}{\ln(\beta)}-1 % [L:487]
\end{equation*} % [L:488]
Let $f(\beta) = \frac{\ln(0.5)}{\ln(\beta)}-1$. This function provides how many past consecutive gradients receive a cumulative weight of $0.5$. % [L:489]
Its inverse is: % [L:491]
\begin{equation*} % [L:492]
f^{-1}(t) = 0.5^{\frac{1}{t+1}} % [L:493]
\end{equation*} % [L:494]
We want a scheduler which increases $\beta$ from $\beta_{start}$ to $\beta_{end}$ such that $f(\beta)$ increases linearly. Given an interpolating parameter $\mu\in[0,1]$, this scheduler can be written as: % [L:496]
\begin{equation*} % [L:497]
\beta(\mu) = f^{-1}((1-\mu) f(\beta_{start}) + \mu f(\beta_{end})) % [L:498]
\end{equation*} % [L:499]
By replacing $f$ and $f^{-1}$ by their respective formula, one can arrive to: % [L:500]
\begin{equation*} % [L:501]
\beta(\mu) = \exp\big(\frac{\ln(\beta_{start})\ln(\beta_{end})}{(1-\mu)\ln(\beta_{end})+ \mu \ln(\beta_{start})}\big) % [L:502]
\end{equation*} % [L:503]
By setting $\beta_{end}=\beta_3$ and $\mu=\frac{t}{T_{\beta_3}}$, we arrive to the $\beta_3$-scheduler introduced in \S~\ref{sec:method}. We show the shape of our scheduler and compare it to a linear scheduler in Fig.~\ref{fig:beta_scheduler}. % [L:504]
def __init__(self, % [L:531]
params, % [L:532]
lr=1e-3, % [L:533]
betas=(0.9,0.999,0.9999), % [L:534]
alpha=5.0, % [L:535]
T_beta3=0, % [L:536]
T_alpha=0, % [L:537]
eps=1e-8, % [L:538]
weight_decay=0.0): % [L:539]
beta1, beta2, beta3_final = group["betas"] % [L:550]
T_beta3 = group["T_beta3"] % [L:551]
T_alpha = group["T_alpha"] % [L:552]
alpha_final = group["alpha"] % [L:553]
# Bias correction: no correction for beta3's EMA % [L:569]
state["step"] += 1 % [L:570]
bias_correction1 = 1 - beta1 ** state["step"] % [L:571]
bias_correction2 = 1 - beta2 ** state["step"] % [L:572]
# Calling the schedulers for alpha and beta3 % [L:574]
alpha = alpha_scheduler(state["step"], start=0, end=alpha_final, T=T_alpha) % [L:575]
beta3 = beta3_scheduler(state["step"], start=beta1, end=beta3_final, T=T_beta3) % [L:576]
# Update the EMAs % [L:578]
m1.mul_(beta1).add_(grad, alpha=1 - beta1) % [L:579]
m2.mul_(beta3).add_(grad, alpha=1 - beta3) % [L:580]
nu.mul_(beta2).addcmul_(grad, grad, value=1 - beta2) % [L:581]
# Compute step % [L:583]
denom = (nu.sqrt() / math.sqrt(bias_correction2)).add_(eps) % [L:584]
update = (m1.div(bias_correction1) + alpha * m2) / denom % [L:585]
# Add weight decay % [L:587]
update.add_(p, alpha=lmbda) % [L:588]
# Apply the update scaled by the learning rate % [L:590]
p.add_(-lr * update) % [L:591]
count: chex.Array % [L:612]
count_m2: chex.Array % [L:613]
eps=1e-8, % [L:626]
weight_decay=0.0): % [L:627]
return combine.chain( % [L:628]
scale_by_ademamix(b1, b2, b3, alpha, b3_scheduler, alpha_scheduler, eps), % [L:629]
transform.add_decayed_weights(weight_decay), % [L:630]
transform.scale_by_learning_rate(lr), % [L:631]
count_mu2=jnp.zeros([], jnp.int32), % [L:649]
c_b3 = b3_scheduler(state.count_m2) if b3_scheduler is not None else b3 % [L:657]
c_alpha = alpha_scheduler(state.count_m2) if alpha_scheduler is not None else alpha % [L:658]
count_inc = numerics.safe_int32_increment(state.count) % [L:662]
count_m2_inc = numerics.safe_int32_increment(state.count_m2) % [L:663]
m1_hat = tree_bias_correction(m1, b1, count_inc) % [L:664]
Learning rate $\eta$ & $0.005$, $0.002$, $\mathbf{0.001}$, $0.0005$, $0.0001$ \\ % [L:719]
Number of warmup steps & $2000$, $\mathbf{3000}$, $4000$, $5000$, $6000$ \\ % [L:720]
Sequence length & $1024$ \\ % [L:721]
Weight decay $\lambda$ & $\mathbf{0.1}$, $0.0$ \\ % [L:722]
Learning rate decay scheduler & no-decay, \textbf{cosine-decay} \\ % [L:723]
Batch size & $64$ \\ % [L:724]
Gradient clipping & None, $5.0$, $1.0$, $\mathbf{0.5}$ \\ % [L:725]
AdamW $\beta_1$ & $\mathbf{0.9}$, $0.99$, $0.999$, $0.9999$ \\ % [L:727]
AdamW $\beta_2$ & $0.95$, $\mathbf{0.999}$ \\ % [L:728]
AdEMAMix $\beta_1$ & $0.9$ \\ % [L:730]
AdEMAMix $\beta_2$ & $0.999$ \\ % [L:731]
AdEMAMix $\beta_3$ & $0.999$, $\mathbf{0.9999}$, $0.99999$ \\ % [L:732]
AdEMAMix $\alpha$ & $2$, $4$, $6$, $\mathbf{8}$, $\mathbf{10}$, $15$, $20$ \\ % [L:733]
Learning rate $\eta$ & $0.001$, $\mathbf{0.0005}$, $0.0001$ \\ % [L:748]
Number of warmup steps & $3000$ \\ % [L:749]
Sequence length & $1024$ \\ % [L:750]
Weight decay $\lambda$ & $0.1$ \\ % [L:751]
Learning rate decay scheduler & cosine-decay \\ % [L:752]
Batch size & $96$ \\ % [L:753]
Gradient clipping & $1.0$, $0.5$, $\mathbf{0.1}$ \\ % [L:754]
AdamW $\beta_1$ & $0.9$ \\ % [L:756]
AdamW $\beta_2$ & $0.999$ \\ % [L:757]
AdEMAMix $\beta_1$ & $0.9$ \\ % [L:759]
AdEMAMix $\beta_2$ & $0.999$ \\ % [L:760]
AdEMAMix $\beta_3$ & $0.999$, $\mathbf{0.9999}$, $0.99999$ \\ % [L:761]
AdEMAMix $\alpha$ & $5$, $\mathbf{8}$, $10$, $15$ \\ % [L:762]
Number of warmup steps & $3000$ \\ % [L:778]
Sequence length & $1024$ \\ % [L:779]
Weight decay $\lambda$ & $0.1$ \\ % [L:780]
Learning rate decay scheduler & cosine-decay \\ % [L:781]
Batch size & $128$ \\ % [L:782]
Gradient clipping & $1.0$, $0.5$, $\mathbf{0.1}$ \\ % [L:783]
Learning rate $\eta$ for AdamW & $0.001$, $\mathbf{0.0005}$, $0.0003$, $0.0001$, $0.00005$ \\ % [L:785]
AdamW $\beta_1$ & $0.9$ \\ % [L:786]
AdamW $\beta_2$ & $0.999$ \\ % [L:787]
Learning rate $\eta$ for AdEMAMix & $0.0005$, $\mathbf{0.0003}$\\ % [L:789]
AdEMAMix $\beta_1$ & $0.9$ \\ % [L:790]
AdEMAMix $\beta_2$ & $0.999$ \\ % [L:791]
AdEMAMix $\beta_3$ & $0.999$, $\mathbf{0.9999}$, $0.99999$ \\ % [L:792]
AdEMAMix $\alpha$ & $1$, $3$, $\mathbf{5}$, $8$, $10$, $15$ \\ % [L:793]
\textbf{Hyperparameters for experiments switching from AdamW and AdEMAMix.} For experiments in Fig.~\ref{fig:from_adamw_110} and Fig.~\ref{fig:from_adamw_1300}, when we switch from AdamW to AdEMAMix during training, for our $110$M parameter models (Fig.~\ref{fig:from_adamw_110}), we use $\alpha=2, \beta_3=0.9999$ and $T_{\alpha,\beta_3}=0$. For our $1.3$B parameter models (Fig.~\ref{fig:from_adamw_1300}), we use $\alpha=1, \beta_3=0.9999$ and $T_{\alpha,\beta_3}=0$. Other hyperparameters are inherited from the AdamW model we are switching from. % [L:798]
\textbf{Hyperparameters used our constant learning rate scheduler experiments.} For Fig.~\ref{fig:constant_lr} we use $\eta=10^{-4}$, the remaining of the hyperparameters are identical as those used for our other $1.3$B experiments and provided in Table~\ref{tab:1300_hyper}. % [L:800]
\item Learning rate: $\eta=0.0006$, % [L:811]
\item Warmup steps: $3k$, % [L:812]
\item $\eta$-scheduler type: cosine decay to $10^{-5}$, % [L:813]
\item Weight-decay: $\lambda=0.1$, % [L:814]
\item Gradient clipping value: $1$, % [L:815]
\item Total training steps $T\in \{64k,128k\}$. % [L:816]
\end{itemize} % [L:817]
For experiments with AdamW, we use $\beta_1=0.9$ and $\beta_2=0.999$. For AdEMAMix, we use $\beta_1=0.9, \beta_2=0.999, \beta_3=0.9999, T_{\alpha,\beta_3}=T$ and $\alpha=8$. % [L:818]
\eta (\vm_1 + \alpha \vm_2) = \hat{\eta} ((1-\hat{\alpha}) \vm_1 + \hat{\alpha} \vm_2), \quad \text{with $\hat{\eta}=\eta(\alpha+1)$ and $\hat{\alpha}=\frac{\alpha}{\alpha+1}$}. % [L:1216]
\textbf{Getting the same results by changing the schedulers for the convex combination.} We concluded before that---unless we tamper with the schedulers---it is not possible to find a reparametrization that would work for all timesteps and make the two formulations equivalent. What if we could change the schedulers? Which schedulers would we need to use with the convex formulation, to get the same results as with the other formulations. The answer is simple, let $\eta^{(t)}$ and $\alpha^{(t)}$ denote the cosine and linear schedulers for resp. $\eta$ and $\alpha$. The convex combination would need to use the following schedulers: % [L:1252]
\begin{align*} % [L:1253]
\hat{\eta}^{(t)} = \eta^{(t)}(\alpha^{(t)}+1) , \quad \quad \hat{\alpha}^{(t)} = \frac{\alpha^{(t)}}{\alpha^{(t)}+1} . % [L:1254]
```
