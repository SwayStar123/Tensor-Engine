# Weight Decay may matter more than μP for Learning Rate Transfer in Practice
arXiv 2510.19093v2 · Atli Kosson, Jeremy Welborn, Yang Liu, Martin Jaggi, Xi Chen (ICLR 2026 camera-ready) · source: references/papers/wd_vs_mup/iclr_camera_ready_version.tex (only `\documentclass` file; `\input`s `math_commands.tex`, `macros.tex` and two TikZ diagrams in `figures/`, no rules in them; plots are PDFs, so only captions and text are transcribed)

Anchor convention: `[tex:N]` = `iclr_camera_ready_version.tex:N`, relative to `references/papers/wd_vs_mup/`. There are no theorem environments.

## Fitted vs derived, at a glance

| Item | Status |
|---|---|
| $\|\mathbf W\|\propto\sqrt{KC\eta/\lambda}$, relative update $\propto\sqrt{\eta\lambda}$ in equilibrium | cited from Kosson et al. 2024; re-derived from a norm recurrence (orthogonal unit-RMS updates) |
| $\mu$P alignment assumptions and $\eta=\eta_{\text{base}}/m$ | restated prior theory |
| update alignment $\approx\sqrt{C^{-1}+B^{-1}+\varphi/(1+\varphi)}$ | derived for one neuron in a toy noise model, via a ratio-of-expectations approximation |
| alignment ratio $\to\approx1$; independent decay preserves relative representation change; LR transfer | measured (LLaMA, ResNet-50) |
| independent scaling $(\eta/m,m\lambda)$ | the variant prior work found empirically; replicated here |
| warmup factors, $(\eta/\sqrt m,\sqrt m\lambda)$ | heuristic; the latter is not tested |

## 1. Scope and setting

- Optimizer: AdamW, PyTorch variant (decay $\eta\lambda$) [tex:265, tex:915]; LionAR with fixed row norms as a second check [tex:1180-1212]. Matrix optimizers (Muon, Scion) are only conjectured to differ [tex:488-490].
- Scaling axis: width only, fan-in $C\mapsto mC$ [tex:247]. No depth, batch or duration rule.
- Layer model: $\mathbf Y=\mathbf W\mathbf X$, $\mathbf X\in\mathbb R^{C\times B}$, $\mathbf W\in\mathbb R^{K\times C}$ [tex:162-164]; only the layer's local $\Delta\mathbf Y$, not changes of its input [tex:166-168].
- Claim: $\mu$P's alignment assumptions hold only early; afterwards independent weight decay, not $\mu$P, keeps feature updates equal across widths, and $\mu$P acts as an implicit warmup [tex:105-107].

## 2. Notation and definitions

- $\|\cdot\|$ is Frobenius [tex:174]. **Update alignment** $\alpha_{\Delta\mathbf W}:=\|\Delta\mathbf Y\|/(\|\Delta\mathbf W\|\|\mathbf X\|)\in[0,1]$, a weighted RMS of $\cos\angle(\Delta\mathbf w_k,\mathbf x_b)$ [tex:182-184]. **Weight alignment** $\alpha_{\mathbf W}:=\|\mathbf Y\|/(\|\mathbf W\|\|\mathbf X\|)$ [tex:187]. **Alignment ratio** $\alpha_{\Delta\mathbf W}/\alpha_{\mathbf W}$ [tex:231].
- **Relative representation change** (RRC) [tex:228-230]: $\dfrac{\|\Delta\mathbf Y\|}{\|\mathbf Y\|}=\dfrac{\alpha_{\Delta\mathbf W}}{\alpha_{\mathbf W}}\dfrac{\|\Delta\mathbf W\|}{\|\mathbf W\|}$.
- **AdamW** (Alg. `alg:adamw`) [tex:911-915]: $\mathbf m_t=\beta_1\mathbf m_{t-1}+(1-\beta_1)\mathbf g_t$, $\mathbf v_t=\beta_2\mathbf v_{t-1}+(1-\beta_2)\mathbf g_t^2$, bias-corrected, $\boldsymbol\theta_t=(1-\eta_t\lambda)\boldsymbol\theta_{t-1}-\eta_t\hat m_t/(\sqrt{\hat v_t}+\epsilon)$ ($\epsilon$ outside the root).
- **Decay conventions**: PyTorch shrinks by $1-\eta\lambda$; the original (Loshchilov-Hutter, "independent") shrinks by $1-\lambda$ [tex:262-264], still following the LR schedule [tex:924]. The paper works in PyTorch's and defines, under $\mu$P width factor $m$ [tex:265-269]: **standard scaling** $(\eta,\lambda)\mapsto(\eta/m,\lambda)$; **independent scaling** $(\eta,\lambda)\mapsto(\eta/m,m\lambda)$.
- $\rho_t:=\|\mathbf W_t\|/\sqrt{KC}$, $a_t:=1-\eta_t\lambda$ [tex:744]; $\varphi:=\|\bar{\mathbf g}\|^2/\mathbb E_b\|\mathbf g_b-\bar{\mathbf g}\|^2$ (signal to noise) [tex:645].

## 3. Assumptions

- **$\mu$P alignment** (`eq:mup_alignment_assumptions`) [tex:243-245]: $\alpha_{\Delta\mathbf W}=\Theta(1)$, $\alpha_{\mathbf W}=\Theta(1/\sqrt C)$, ratio $\Theta(\sqrt C)$. Motivation: iid zero-mean weights independent of inputs [tex:236]; batch-size-1 SGD update is the input [tex:241].
- **Equal RRC as the transfer objective** is stated as "ultimately a heuristic without guarantees" [tex:225-226].
- **Norm model** [tex:737-747]: update (excluding decay) orthogonal to $\mathbf W$, elementwise RMS about 1, $\rho_{t+1}^2=a_t^2\rho_t^2+\eta_t^2$. The paper says momentum, temporal gradient correlation and $\beta_2$ lag break it and it "does not accurately predict" real norms [tex:750-754].
- **Toy noise model** [tex:650-668]: one neuron, $\mathbf x_b=(\tilde{\mathbf x}_b+\sqrt\varphi\,\mathbf s/y_b')/\sqrt{1+\varphi}$, $y_b'=\pm1$, Gaussian $\tilde{\mathbf x}_b,\mathbf s$, SGD.

## 4. Rules

All along width (fan-in ratio $m$); $\eta,\lambda$ are AdamW (PyTorch) hyperparameters.

| Rule | Cell | Status | Anchor |
|---|---|---|---|
| Equilibrium norm and relative update | $\|\mathbf W\|\propto\sqrt{KC\eta/\lambda}$, $\|\Delta\mathbf W\|/\|\mathbf W\|\propto\sqrt{\eta\lambda}$ (only the product matters) | standard variant | [tex:194-200] |
| Exact in the norm model | $\rho_\infty^2=\eta^2/(1-a^2)\approx\eta/(2\lambda)$; relative update $\to\sqrt{2\eta\lambda-\eta^2\lambda^2}\approx\sqrt{2\eta\lambda}$ | derived, constant $\eta$, $0<a<1$ | [tex:773, tex:795] |
| $\mu$P prescription | relative update $\propto1/\sqrt m$, so Adam $\eta=\eta_{\text{base}}/m$ (from $\|\Delta\mathbf W\|\propto\eta\sqrt{KC}$, $\|\mathbf W\|\approx\sqrt K$) | restated | [tex:248-251] |
| Standard decay scaling | $(\eta/m,\lambda)$: equilibrium follows $\mu$P's $1/\sqrt m$ | derived; transfers poorly (measured) | [tex:267, tex:273] |
| Independent decay scaling | $(\eta/m,m\lambda)$: $\eta\lambda$ constant, equilibrium relative update constant in width | contradicts $\mu$P late; transfers well (measured) | [tex:268, tex:271-272] |
| Late training, alignment ratio $\approx1$ | relative updates should be equal across widths | measured premise | [tex:303-304, tex:385] |
| Alternative | $(\eta,\lambda)\mapsto(\eta/\sqrt m,\sqrt m\,\lambda)$: scales $\rho_\infty$ like $\rho_0\propto1/\sqrt m$ | suggestion, untested | [tex:406-408] |
| Rotational (LionAR) | relative LR constant in width for long runs (no $\mu$P $1/\sqrt m$) | measured | [tex:1217-1229] |

**Warmup factor** of $(\eta/m,m\lambda)$ against $(\eta,\lambda)$ on the same network: $s_t=\sqrt{\dfrac{1+(\rho_0^2/\rho_\infty^2-1)a^{2t}}{1+(m^2\rho_0^2/\rho_\infty^2-1)a^{2t}}}$, $=1/\sqrt{1+(m^2-1)a^{2t}}$ at $\rho_0=\rho_\infty$ [tex:397-399]; from $1/m$ towards 1 [tex:393-394]. Replacements without $\mu$P [tex:442-445]: $\hat s_t=m^{\min(0,t/T_W-1)}$; $\hat s_t=(1+(m^2-1)\prod_{\tau<t}(1-\eta_\tau\lambda)^2)^{-1/2}$.

## 5. Theorems, lemmas, propositions

None. Besides the norm model (§6), the one extended derivation is the toy update alignment (Appendix `appx:simple_noise_model_analysis`), an approximation of $\mathbb E[\alpha_{\Delta\mathbf W}]$ by a root of a ratio of expectations [tex:671-674]:
$$\mathbb E[\alpha_{\Delta\mathbf W}]\approx\sqrt{\frac{(C+2)+(B-1)+(1+B)^2\varphi+\varphi(B-1)+B^2\varphi^2(C+2)+2B\varphi C}{(1+B\varphi)(1+\varphi)CB}}\ \text{[tex:717-719]}\ \approx\sqrt{C^{-1}+B^{-1}+\varphi/(1+\varphi)}\ \text{[tex:722-724]}.$$

## 6. Derivation logic / heuristics

1. Norm recurrence $\Rightarrow$ $\rho_t^2=\rho_\infty^2+(\rho_0^2-\rho_\infty^2)a^{2t}$ [tex:759-774]; relative update $\eta/\rho_t$ [tex:786-798]. Without decay $\eta/\rho_t=1/\sqrt{\rho_0^2/\eta^2+t}$: it falls as $t^{-1/2}$ and forgets the peak LR [tex:800-805, tex:311-314].
2. Update alignment: at $\varphi=0$, $\approx1/\sqrt B$ for $B\ll C$ and $1/\sqrt C$ for $B\gg C$; the latter breaks $\mu$P [tex:726-728]. A critical batch size small against $C$ (high SNR) "can" restore a width-free value [tex:729]. In Transformers and CNNs sequence/spatial positions "act similarly" to batch, so LLaMA's effective batch is $1{,}048{,}576$ tokens $\gg C\le 3\times2048$ (heuristic) [tex:351-352].
3. Weight alignment later in training: $\mathbf W_t$ is a decayed sum of past updates; if current and recent updates align similarly with the inputs, $\alpha_{\mathbf W}$ approaches $\alpha_{\Delta\mathbf W}$ (conjectural, "may") [tex:359-367].
4. $\mu$P's $\eta\propto1/m$ bundles the assumed alignment change and the relative-update size; without the former one would take $1/\sqrt m$ [tex:404-406]. Independent scaling adds a $1/\sqrt m$ warmup on top of that and shrinks $\rho_\infty\propto1/m$, which may hurt without gains or normalization [tex:409-410].
5. SGD: original $\mu$P does not scale hidden-layer LR, so standard decay "can" behave like independent decay there [tex:485-486].

## 7. Empirical claims

- **LLaMA** [tex:961-985]: Lingua, 20 blocks, $d_{\text{emb}}$ 128 to 2048, head dim 128 fixed, MLP $3\times$, init std $1/\sqrt C$; DCLM 10% subset; AdamW $\beta=(0.9,0.95)$, $\epsilon=10^{-8}$, $\lambda=0.1$ (all but gains); 20,000 steps of $2^{20}$ tokens; 10% linear warmup, linear decay to 0.
- **Parameterization used** [tex:928-949]: not full $\mu$P but standard parameterization with $\mu$P's LR scaling on hidden and output matrices; input layer, gains, biases keep a frozen LR; $\epsilon$ is a fixed hyperparameter [tex:975].
- **Teaser table** `tab:teaser` [tex:998-1010], min validation loss (best base LR):

| $d_{\text{emb}}$ | independent | standard | no decay |
|---|---|---|---|
| 128 | 4.030 (8e-3) | 4.032 (8e-3) | 4.037 (1.6e-2) |
| 256 | 3.607 (8e-3) | 3.597 (1.6e-2) | 3.634 (3.2e-2) |
| 512 | 3.263 (1.6e-2) | 3.258 (3.2e-2) | 3.283 (6.4e-2) |
| 1024 | 2.991 (8e-3) | 2.989 (3.2e-2) | 3.012 (6.4e-2) |
| 2048 | 2.801 (8e-3) | 2.798 (6.4e-2) | 2.815 (6.4e-2) |

  So from 256 up standard decay's swept best loss is no worse; what fails is that its best base LR drifts 8x.
- **RRC** (layer `layers.13.feed_forward.w1`, base $\eta=8\times10^{-3}$): preserved across widths by independent, not standard, scaling [tex:296-298, tex:1014]; the alignment ratio falls to about 1 at both widths [tex:303]. Same without decay, so decay is not the cause [tex:572-574].
- **No decay**: transfers "somewhat", between the two [tex:311-316, tex:555-556].
- **Warmup** [tex:424-455, tex:1047-1068]: 10% or 50% linear warmup without $\mu$P transfers worse (figure); the two extra factors, applied to all parameters, "can sometimes replace" $\mu$P; table minima at 16x are within 2.785-2.808 across all methods.
- **LionAR** [tex:1071-1079, tex:1218, tex:1223-1229]: optimal relative LR barely moves with width at 1,000 and 20,000 steps; shifts at 100 steps as $\mu$P predicts (100/1,000-step losses over 5 seeds).
- **$\eta$ vs $\lambda$ at fixed $\eta\lambda=8\times10^{-4}$** (width 2048): loss changes little; high $\lambda$ with low $\eta$ acts as warmup [tex:1116-1138].
- **ResNet-50 / ImageNet** (0.25x to 4x, $\beta_2=0.999$, batch 1024, 100 epochs) [tex:1087-1100]: independent decay transfers better, optima still shift, confounded by regularization; the warmup effect is not needed there [tex:848-855, tex:437].

## 8. Reference code pointers

None for the paper's own code. Training codebases are Meta Lingua and `timm` [tex:962, tex:1087].

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. VERIFIED. [tex:400] gives the equilibrium RMS as $\rho_\infty=\eta/(2\lambda)$; it is $\rho_\infty^2=\eta/(2\lambda)$ [tex:773]. The printed form would also contradict $\rho_\infty\propto1/\sqrt m$ for $(\eta/\sqrt m,\sqrt m\lambda)$ [tex:407] (it gives $1/m$).
2. VERIFIED. `eq:T_EQ` [tex:776-783] is stated for the RMS within a factor $\sqrt2$ of equilibrium, but its logarithms ($1-1/\sqrt2$, $\sqrt2-1$) solve for $\rho_t^2$ within $\sqrt2$, i.e. RMS within $2^{1/4}$, while the case boundaries are on the RMS. At $\rho_0=\rho_\infty/\sqrt2$ the first case gives $\ln(0.5/0.293)/(2\eta\lambda)\ne0$, the third gives 0.
3. VERIFIED. Off-by-one in the decay powers: [tex:766] sums $a^{2(t-\tau)}$, $\tau<t$ (the recurrence needs $a^{2(t-1-\tau)}$; the closed form on the same line is right); [tex:362] likewise decays the newest update by $a$, unlike [tex:741].
4. VERIFIED. [tex:722-724] can exceed the range $[0,1]$ of $\alpha_{\Delta\mathbf W}$ [tex:183]: at $B=1$, $\varphi=1$ it gives $\sqrt{1.5+1/C}$; the exact value at $B=1$ is 1 ($\Delta\mathbf w\parallel\mathbf x$). The unsimplified [tex:718] gives $1+2/C$ under the root there. The simplification is a large-$B$, large-$C$ form.
5. VERIFIED. [tex:1131] calls $(6.4\times10^{-2},0.1)$ the best standard-scaling pair in optimizer values ("actual values ... after any $\mu$P scaling" [tex:1118]) with a lower $\eta\lambda$ than $8\times10^{-4}$. $6.4\times10^{-2}$ is the base LR (table [tex:1007]); the optimizer value is $4\times10^{-3}$ [tex:1022-1023], and $6.4\times10^{-2}\times0.1$ is larger than $8\times10^{-4}$.
6. VERIFIED (minor). [tex:1145] quotes $\rho\to\sqrt{\eta/\lambda}$ (and [tex:194] $\|\mathbf W\|\approx\sqrt{KC\eta/\lambda}$); its own [tex:773] has $\sqrt{\eta/(2\lambda)}$.
7. SUSPECTED. [tex:430] says $\eta=0.004$ is the right-panel minimum for the extra warmup factors at $m=16$; the table puts both factors' 16x minima at $8\times10^{-3}$ [tex:1063-1064].

Checked and correct: the identity [tex:228-230]; $\eta\propto1/m$ from $1/\sqrt m$ [tex:248-251]; $\rho_\infty$, the relative-update limit and the no-decay form [tex:773, tex:795, tex:803]; $s_t$ [tex:828-831]; $\mathbb E\|\mathbf X\|^2$, $\mathbb E\|\Delta\mathbf w\|^2$, $\mathbb E\|\Delta\mathbf w\,\mathbf X\|^2$ and `eq:update_alignment_prediction` [tex:678-719].

### 9b. Discrepancies with our files

Compared: `CLAUDE.md`, `tensor_engine/calculus.py`, `tensor_engine/assumptions.py`, `tests/references.py`, `docs/findings.md`, `docs/findings_log.md`, `docs/papers/{rotational_equilibrium,adamw_wd,tp5}.md`.

Agreements (checked):
- The engine's default decay (`tensor_engine/calculus.py:315-317`, "update" radius: lr·wd has no width exponent) is independent scaling [tex:268]; with Adam hidden lr $\propto n^{-1}$ that is wd $\propto n$, the hidden-matrix record at `tests/references.py:70` (CompleteP). Its per-entry equilibrium radius is then $\propto n^{-1}$, the $\rho_\infty\propto1/m$ of [tex:409].
- The "init" radius reading (`tensor_engine/calculus.py:317-319, 326`; wd = 2 ratio − lr, ratio $n^{-1/2}$) is standard scaling [tex:267].
- `CLAUDE.md:26` ("decay the size of the update") fits the paper's late-training picture, weights as decayed sums of updates [tex:361-366].
- `docs/findings_log.md:10393-10395` reports that this paper's empirical result favours the fixed timescale: consistent with [tex:296-299].

Mismatches and open points:
1. Alignment. The engine reads aligned updates coherently (LLN) and states where that fails (`assumptions.py:1754-1764`, `UPDATE_INPUT_ALIGNMENT`; `assumptions.py:2638-2647`, first step: fails where $BT$ reaches a growing fan); at many tokens it calls the coefficient undetermined where the population pairing's limit is zero (`assumptions.py:1761-1764`). The paper measures that in LLM training the update alignment becomes width-dependent and the ratio $\approx1$ rather than $\sqrt C$ [tex:303, tex:356], and attributes it to $B\gg C$ at falling SNR [tex:727] (toy model). A differing regime of a stated assumption, not a contradiction of the rule under it. The paper's sign-update alignment $\alpha^2=1/C+\mu^2$ is the engine's sign law $P_{\rm sign}=\mu^{-2}$ (`tensor_engine/assumptions.py:1792-1798`, `tensor_engine/rules.py:405-408, 425-426`): the LLN branch is $C\gg P_{\rm sign}$, and late training ($P_{\rm sign}\to$ tokens per step $\gg C$) is the CLT branch.
2. Width law. The default engine gives a hidden Adam matrix lr $n^{-1}$, wd $n$. In the norm model that is $\mu$P's $n^{-1/2}$ relative update at init (standard parameterization) and a width-free one in equilibrium ($\eta\lambda$ constant), so the late-training width law agrees [tex:304]. With the compiled core, `derive(g, Assumptions(update_alignment="independent"), optimizer=ADAM)` gives hidden lr $n^{-1/2}$, wd $n^{1/2}$ (both decay radii; the paper's untested pair [tex:406]); aligned or sign alignment gives lr $n^{-1}$, wd $n$ ("update" radius) or $1$ ("init"). The paper's main rule $(\eta/m, m\lambda)$ is the engine default through the shared invariant $\eta\lambda$, so it is not evidence for alignment; a ratio $\approx1$ also follows once decay forgets init. The engine selects no alignment regime by training length. Open: the declared $P_{\rm eff}$ (`tensor_engine/assumptions.py:733-743`) should say that $P_{\rm sign}$ moves over training; report both branches with the crossover fan-in $=P_{\rm sign}$.
3. Momentum factor. [tex:741-795] takes the per-step update RMS to be $\eta$, giving $\sqrt{2\eta\lambda}$; Table 1 (`docs/papers/rotational_equilibrium.md:68`) has $\sqrt{2\eta\lambda(1-\beta_1)/(1+\beta_1)}$, and `docs/findings.md:488-490` has the radius² factor $K_a$. No width exponent changes at fixed $\beta_1$.

Resolution (independent derivation, 2026-12-24): differing assumption (which alignment branch holds); the toy alignment formula agrees (Monte Carlo, SGD); [tex:400]'s $\rho_\infty$ misses a square root (9a.1).

## Literal TeX excerpts

```tex
With independent weight decay, the weights are decayed by $1-\lambda$ which is not affected by $\mu$P's learning rate scaling. % [tex:132]
Equivalently, $\lambda$ can be scaled to keep the product $\eta\lambda$ constant as $\eta$ is scaled in the formulation above. % [tex:133]
\begin{equation}\textstyle % [tex:182]
\alpha_{\Delta \mW} := \frac{\|\Delta \mY\|}{\|\Delta \mW\| \|\mX\|} = \frac{\|\Delta \mW \mX\|}{\|\Delta \mW\| \|\mX\|} = \sqrt{\sum_{k,b} \frac{\|\Delta \vw_k \|^2}{\|\Delta \mW\|^2} \frac{\| \vx_b \|^2}{\|\mX\|^2} \cos^2\angle(\Delta \vw_k, \vx_b)} \in [0, 1] % [tex:183]
\end{equation} % [tex:184]
AdamW's normalization of the weight updates makes $\|\Delta \mW\| \propto \eta \sqrt{KC}$, which in turn gives relative updates $\|\Delta \mW\|/\|\mW\| \propto \sqrt{\eta \lambda}$. % [tex:196]
Crucially, note that the learning rate $\eta$ and weight decay $\lambda$ affect the relative updates in equilibrium the same way, only their product $\eta \lambda$ matters. In summary: % [tex:197]
\begin{flalign} % [tex:198]
&& \|\mW\| \propto \sqrt{KC\eta/\lambda}, && \textstyle \frac{\|\Delta\mW\|}{\|\mW\|} \propto \sqrt{\eta\lambda} \label{eq:equilibrium} && \ann{equilibrium effect of weight decay} % [tex:199]
\end{flalign} % [tex:200]
\begin{flalign}\label{eq:rrc_to_rwu} % [tex:228]
&& \frac{\|\Delta \mY\|}{\|\mY\|} = \frac{\alpha_{\Delta \mW}}{\alpha_{\mW}} \frac{\|\Delta \mW\|}{\|\mW\|} && % [tex:229]
\end{flalign} % [tex:230]
\begin{flalign}\label{eq:mup_alignment_assumptions} % [tex:243]
&& \alpha_{\Delta \mW} = \Theta(1), && \alpha_{\mW} = \Theta(1/\sqrt{C}), && \frac{\alpha_{\Delta \mW}}{\alpha_{\mW}} = \Theta(\sqrt{C}) && % [tex:244]
\end{flalign} % [tex:245]
When the network width is multiplied $C \mapsto mC$, we thus get the following \textbf{{\boldmath $\mu$}P-prescribed scaling}:% % [tex:247]
\begin{flalign}\label{eq:mup_prescribed_scaling} % [tex:248]
&& \textstyle \frac{\|\Delta \mW\|}{\|\mW\|} \propto \left(\frac{\alpha_{\Delta \mW}}{\alpha_{\mW}}\right)^{-1} \propto \frac{1}{\sqrt{m}}~~\ann{relative update size} && \implies && \eta = \eta_\text{base}/m~~\ann{Adam LR} && % [tex:249]
\end{flalign} % [tex:250]
The $\eta$ scaling follows from the relative one based on $\|\Delta \mW\| \propto \eta \sqrt{KC}$ for Adam and ${\|\mW\|\!\approx\!\sqrt{K}}$. % [tex:251]
However in the default implementation in PyTorch the weights are instead shrunk by $1 - \eta \lambda$. % [tex:263]
In this work we base all discussion on the PyTorch variant but consider the following two approaches for weight decay as $\mu$P scales the learning rate $\eta \mapsto \eta/m$: % [tex:265]
\begin{flalign} % [tex:266]
&& (\eta, \lambda) &\mapsto (\eta/m, \lambda) & \ann{standard scaling} \\ % [tex:267]
&& (\eta, \lambda) &\mapsto (\eta/m, m\lambda) &\ann{independent scaling} % [tex:268]
\end{flalign} % [tex:269]
Note that independent scaling keeps the product $\eta\lambda$ constant, meaning the relative updates in equilibrium are not scaled at all (see \Eqref{eq:equilibrium}). % [tex:271]
This fundamentally differs from $\mu$P's prescribed scaling in \Eqref{eq:mup_prescribed_scaling}, meaning that \textbf{independent weight decay scaling contradicts {\boldmath $\mu$}P by eventually overriding its update scaling.} % [tex:272]
On the other hand standard weight decay scaling results in equilibrium behavior that follows the relative update scaling prescribed by $\mu$P. % [tex:273]
Once this happens, \textbf{relative weight changes should be the same across both network widths in order to produce the same relative representation changes, which is exactly what independent weight decay achieves} in practice, matching theoretical models. % [tex:304]
\textbf{If the current update and recent updates are similarly aligned with the inputs, the overall weight alignment may approximate the update alignment.} % [tex:366]
Based on the order-one alignment ratios that we find to dominate practical training, the relative weight updates should be kept roughly constant across widths. % [tex:385]
Specifically, high weight decay pairs like those obtained from independent $\mu$P scaling via $(\eta, \lambda) \mapsto (\eta/m, m\lambda)$ have a warmup-like effect, where the relative updates at the start of training are comparatively smaller. Therefore, \textbf{{\boldmath $\mu$P} acts as a special form of additional learning rate warmup when used with independent WD scaling.} % [tex:388]
Note that since $\mu$P does not scale the updates appropriately for the later phases of training, {\boldmath\textbf{this warmup effect is the only practical benefit of $\mu$P's learning rate scaling for longer runs}}. % [tex:390]
The initial downscaling of the relative update is always $1/m$ where $m$ is width ratio used for $\mu$P's scaling. % [tex:393]
\begin{flalign}\label{eq:idealized_warmup_effect} % [tex:397]
&& s_t = \sqrt{\frac{1+(\rho_0^2/\rho_\infty^2-1)a^{2t}}{1+(m^2\rho_0^2/\rho_\infty^2-1)a^{2t}}} ~~\underset{\text{if } \rho_0=\rho_\infty}{=}~~ \frac{1}{\sqrt{1+(m^2-1)a^{2t}}} && \ann{simple warmup effect} % [tex:398]
\end{flalign} % [tex:399]
where $a := 1 - \eta\lambda$ is the decay multiplier at each step, $\rho_t$ is the weight RMS, $\rho_0$ is the initialization RMS value, and $\rho_\infty = \frac{\eta}{2 \lambda}$ is the predicted weight RMS in equilibrium. % [tex:400]
Recall that the learning rate is scaled $\eta \propto 1/m$ whereas the relative updates should only scale with $1/\sqrt{m}$. % [tex:405]
Even without any assumptions about the alignment ratio, it would make sense to scale the learning rate and weight decay $(\eta, \lambda) \mapsto (\eta/\sqrt{m}, \sqrt{m} \cdot \lambda)$. % [tex:406]
This scales $\rho_\infty \propto 1/\sqrt{m}$, matching how variance preserving initialization scales $\rho_0 \propto 1/\sqrt{m}$. % [tex:407]
In comparison independent $\mu$P scaling has an additional warmup effect of $1/\sqrt{m}$ in the relative updates (which is desirable), but also decreases $\rho_\infty \propto 1/m$. % [tex:409]
First, AdamW is still the most common optimizer for LLM training, a key application area for $\mu$P and learning rate transfer. % [tex:484]
Second, the original $\mu$P formulation for SGD does not scale the learning rate for hidden layers, using special multipliers instead. % [tex:485]
This can make standard weight decay behave like independent weight decay under $\mu$P's scaling, making it harder to show the discrepancy. % [tex:486]
\begin{equation}\label{eq:update_alignment_prediction} % [tex:717]
\E[\alpha_{\Delta\mW}] \approx \sqrt{\frac{(C+2) + (B-1) + (1+B)^2\varphi + \varphi (B-1) + B^2 \varphi^2 (C+2) + 2 B \varphi C }{(1 + B \varphi)(1 + \varphi) C B}} % [tex:718]
\end{equation} % [tex:719]
\begin{equation} % [tex:722]
\E[\alpha_{\Delta\mW}] \approx \sqrt{C^{-1} + B^{-1} + \varphi/(1 + \varphi)} % [tex:723]
\end{equation} % [tex:724]
In the practical training settings we often have $B \gg C$ which results in $\alpha_{\Delta \mW} \approx 1/\sqrt{C}$. % [tex:727]
\|\mathbf{W}_{t+1}\|^2 = (1 - \eta_t\lambda)^2 \|\mathbf{W}_t\|^2 + \|\Delta \mW_t\|^2 % [tex:741]
\begin{equation}\label{eq:weight_recurrence} % [tex:745]
\rho_{t+1}^2 = a_t^2 \rho_t^2 + \eta_t^2 % [tex:746]
\end{equation} % [tex:747]
\rho_t^2=\rho_{\infty}^2 + (\rho_0^2-\rho_\infty^2)a^{2t} & & \rho_{\infty}^2=\frac{\eta^2}{1-a^2}\approx \frac{\eta}{2\lambda} % [tex:773]
\frac{\|\Delta\mW_t\|}{\|\mW\|} = \sqrt{\frac{\eta^2}{\rho_t^2}} = \sqrt{\frac{\eta^2}{\rho_0^2 \cdot a^{2t} + \eta^2 \frac{1-a^{2t}}{1-a^2}}} \xrightarrow[t \to \infty]{} \sqrt{2 \eta\lambda - \eta^2\lambda^2} \approx \sqrt{2\eta\lambda} % [tex:795]
showing that the product $\eta\lambda$ determines the size of relative weight updates in the steady-state. % [tex:797]
\State $\vtheta_t \gets (1 - \textcolor{corange}{\eta_t}\lambda)\vtheta_{t-1} - \eta_t \hat{m}_t/(\sqrt{\hat{v}_t} + \epsilon)$ % [tex:915]
Note how the weight decay hyperparameter in line 9 is scaled by the learning rate. % [tex:922]
This variant only has $\lambda$ instead of $\eta\lambda$ in line 9, but the weight decay hyperparameter is still varied according to the same schedule as the learning rate. % [tex:924]
This second base learning rate is scaled via $\mu$P's rules before applying it in the optimizer, but the plots show the base rate before scaling (which is what transfers across scale). % [tex:931]
We vary the learning rate between runs but other hyperparameters are fixed at $\beta_1=0.9$, $\beta_2=0.95$, $\eps=10^{-8}$, and $\lambda=0.1$ (except when scaled through independent weight decay scaling). % [tex:975]
Weight decay is applied to all parameters except the gains. % [tex:976]
This experiment shows \verb|layers.13.feed_forward.w1| for a learning rate $\eta=4 \times 10^{-3}$ and weight decay $\lambda=0.1$. % [tex:1022]
Note that this is the LR-WD product that gives the best results for standard scaling of the $16 \times$ configuration in Figure~\ref{fig:teaser}, after applying the $\mu$P scaling to the LR. % [tex:1023]
The learning rate and weight decay values reported here are the actual values used in the optimizer, after any $\mu$P scaling or similar transformations. % [tex:1118]
In contrast the best value for standard weight decay scaling is $(\eta, \lambda)=(6.4 \cdot 10^{-2}, 0.1)$ which has a lower $\eta\lambda$ product and is thus not shown here, but note the significantly lower weight decay value and what this implies in light of the following observations. % [tex:1131]
For a scale-invariant weight, \citet{kosson2024weightdecay} predicts $\|\mW\|_\text{RMS} \to \sqrt{\eta/\lambda}$ for sufficiently long training with fixed hyperparameters. % [tex:1145]
Note that this makes the (relative) learning rate more sensitive than in AdamW (it should be scaled more like the square root of the AdamW learning rate with batch size or network width). % [tex:1187]
This directly contradicts $\mu$P's prediction for the scaling of the relative weight update size, see Equation~\ref{eq:mup_prescribed_scaling} (which we emphasize is consistent with multiple prior $\mu$P works). % [tex:1224]
```
