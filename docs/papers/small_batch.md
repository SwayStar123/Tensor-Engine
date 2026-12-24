# Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Accumulation Is Wasteful
arXiv 2507.07101v4 · Martin Marek, Sanae Lotfi, Aditya Somasundaram, Andrew Gordon Wilson, Micah Goldblum (NeurIPS 2025 style) · source: references/papers/small_batch/paper.tex (single file)

Anchor convention: `[P:N]` = `paper.tex:N`. $B$ batch size, $T$ sequence length, so one step sees $BT$ tokens [P:167]; the engine's $D$ is data tokens and its $T$ is not this one.

Fitted vs derived, at a glance:

| item | status |
|---|---|
| $\beta_2^*=\beta_2^{B^*/B}$ (`eq:scalingrule`) | heuristic (fix the half-life in tokens), tested by grid search; why it works is left open [P:377] |
| $\beta_1=0.9$ at every batch | empirical [P:282] |
| lr slower than $\sqrt B$ (factor about 3 from $B=1$ to $1024$) | empirical, no formula [P:270-271] |
| weight decay off at $B=1$; lr tuned for SGD and Adafactor | empirical choice [P:316] |

## 1. Scope and setting

- Optimizers: SGD without momentum, Adam/AdamW, Adafactor, Muon (hidden layers only; Adam on embedding and final layers) [P:136-174].
- Axis: batch size $B\in\{1,4,16,64,256,1024,4096\}$ [P:211]. No rule along width, depth or token budget.
- Pretraining (30M, 19M, GPT-2 124M, GPT-3 1.3B) at a fixed token count per model [P:421, 440], one epoch [P:501]; fine-tuning of Gemma 3 4B [P:361].
- Claims: small batches train stably, are more robust to hyperparameters, and give equal or better per-FLOP performance [P:78].

## 2. Notation and definitions

- SGD: $\theta_{t+1}=\theta_t-\eta g_t$, $g_t$ the mean gradient over $B$ samples [P:137].
- Adam: $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$, $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$ [P:146-147]; $\theta_{t+1}=\theta_t-\eta\,m_t/(\sqrt{v_t}+\epsilon)$ ($\epsilon$ outside the root; no bias correction written) [P:151].
- Half-life $t_{1/2}$ in tokens: $\beta^{t_{1/2}/(BT)}=\frac12$; $t_1$, $t_2$ are those of $\beta_1$, $\beta_2$ [P:168].
- Weight decay: the AdamW baseline has $w=0.1$ [P:316]; the paper writes no decay update, so coupled vs independent is not stated beyond the name AdamW.
- Gradient accumulation: effective batch = micro-batch × accumulation steps [P:176].

## 3. Assumptions

No formal assumptions. Stated hypothesis: language-model training is far from convergence, where small batches are compute-efficient [P:120].

## 4. Rules

| quantity | axis | rule | anchor |
|---|---|---|---|
| $\beta_2$ | batch $B\to B^*$ | $\beta_2^*=\beta_2^{(B^*/B)}$, i.e. $t_2$ fixed in tokens | [P:282, 287, 308] |
| $\beta_1$ | batch | fixed (0.9) | [P:282, 303] |
| lr | batch | grows more slowly than $\sqrt B$; no rule given | [P:270-271] |
| weight decay | $B=1$ | turned off | [P:100, 316] |
| lr schedule | batch | same warmup (first 5% of steps) and cosine shape at every batch | [P:450] |
| $\epsilon$ | — | no rule; no value given | [P:151] |
| batch | hardware | smallest batch that maximises throughput; avoid gradient accumulation unless several devices hold replicas | [P:374-375] |

Our arithmetic, not the paper's: at fixed $T$ the power rule keeps $t_2=BT\ln2/(-\ln\beta_2)$ exactly, so $-\ln\beta_2\propto B$ and $1-\beta_2\propto B$ to first order. The rule as written has $B^*/B$ only: at a changed $T$ a fixed half-life would need $B^*T^*/(BT)$.

## 5. Theorems

None.

## 6. Derivation logic / heuristics

- Gradients decay by $\beta$ per step and a step is $BT$ tokens; express the memory in tokens and hold it fixed [P:166-168, 282].
- Momentum is less needed at small $B$: small steps do not overshoot the high-curvature axes (toy $x+10y^2$ with multiplicative gradient noise; 10 large-batch vs 100 small-batch steps) [P:227, 497-512].
- Large batches need better optimizers and tuning because larger steps must predict the loss farther away: a hypothesis [P:225, 258].

## 7. Empirical claims (all measured; seed counts for the language-model runs are not stated)

- 30M decoder (FineWeb-Edu, 600M tokens, context 512): grid over SGD, Adam, Adafactor, Muon; lr, $\beta_1$, $\beta_2$ tuned jointly per batch [P:216-221]. All do best at the smallest batch; loss and the gap between optimizers grow with $B$ [P:223].
- Sensitivity (same model, Adam): small batches are flatter in lr, $\beta_1$, $\beta_2$; $B=1$ is nearly optimal over the whole searched range [P:251-252]. GPT-2 2-D lr × $\beta_1$ sweep, $B=1$ vs $512$, same best loss, $B=1$ broader; at $B=1$ decay off and $\beta_2=0.9999$ [P:100, 254-255].
- lr: $B=1\to1024$ wants a factor of about 3, not 32 [P:270-271] (our two-point reading: $B^{0.16}$; the paper gives no exponent).
- Fixed $\beta_2$ is suboptimal at small $B$; fixed $t_2$ (at its tuned value) gives good performance; $\beta_1=0.9$ is good at every $B$ [P:276-282].
- Reproduction of Xiao et al. (19M, C4; $\beta_1=0.9$, $\beta_2=0.95$, only lr tuned): after fixing $t_2$, batches 16 and 32 match 128 and 256 [P:293-305]. The reference batch for $t_2$ is not stated.
- GPT-3 1.3B (FineWeb, 10B tokens, $T=2048$): baseline AdamW, $B=512$, $\beta_1=0.9$, $\beta_2=0.95$, $w=0.1$; at $B=1$ Adam untuned (decay off), SGD and Adafactor over four lrs. SGD matches the baseline; Adam with fixed $t_2$ and Adafactor beat it [P:316, 324, 435].
- GPT-2 124M (2.5B tokens, $T=1024$), lr tuned per optimizer: Adam and Adafactor at $B=1$ match AdamW at 512; SGD slightly worse [P:318, 324].
- Gemma 3 4B on MATH, 5 epochs, constant lr, 8 lrs: Adafactor with fixed $t_2$ ($\beta_2=0.95$ at $B=16$, $0.997$ at $B=1$), against Adam and LoRA ($r=16$) [P:355, 450]. No significant difference between float32 weights and stochastically rounded bf16 for Adafactor there [P:466]; stochastic rounding brings bf16 pretraining close to float32 [P:466].

## 8. Reference code

https://github.com/martin-marek/batch-size [P:129].

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, wording.** $t_2$ is described as the tokens to halve a gradient's contribution "to the momentum" [P:268]; $t_2$ is the second moment's [P:168].
2. **SUSPECTED, $\beta_1$.** The paper says failures come from "not adjusting the decay parameters $\beta_1$ and $\beta_2$" [P:208], but its rule holds $\beta_1$ fixed [P:303, 308].
3. **SUSPECTED, omission.** Adam is written without bias correction [P:146-151], which matters at $\beta_2=0.9999$; presumably the runs used a standard implementation with it.
4. **SUSPECTED, under-specified.** The 1.3B Adam run "scale[s] the learning rate following our empirical results" [P:316], but there is no law; the one factor given (about 3 for $1\to1024$, 30M model) does not fix the value used for $512\to1$ [P:270-271].
5. **VERIFIED, table.** The cost table puts the 1.3B model's 11 runs under `fig1` and none under `fig_gpt` [P:480, 484], but `fig1` has only the 30M and GPT-2 models [P:99-100] and the 1.3B runs are `fig_gpt`'s [P:324]; 11 is that figure's AdamW + 2 Adam + 4 SGD + 4 Adafactor [P:316].

Checked and correct: the half-life is preserved exactly by $\beta^{B^*/B}$ at fixed $T$; $0.95^{1/512}=0.9999$ [P:100]; $0.95^{1/16}=0.9968$ [P:355]; $\sqrt{1024}=32$ [P:271]; active parameters of the model table [P:436-438] and run totals and chip hours of the cost table [P:480-487] to rounding.

### 9b. Discrepancies with our files

Read, not run: engine outputs below are those our tests and code state.

Agreements (checked)

- The paper's split ($\beta_1$ fixed, $1-\beta_2$ moving with $B$) is the engine's **hybrid** class: clocks $(1,B/D)$ (`tensor_engine/calculus.py:426`, `tests/test_batch_duration.py:467-472, 1271-1276`), so $1-\beta_2\propto B$ at fixed tokens [P:287]. Not the fixed class (both $O(1)$), not slow (both $B/D$).
- `tests/references.py:312-316` (`COMPLETE_D_P_SCHEDULE`) has the same batch exponent of $1-\beta_2$.

Mismatches

1. **Default memory class.** Damped `Elementwise` defaults to slow (`tensor_engine/calculus.py:1408`): $1-\beta_1\propto B/D$, against $\beta_1$ fixed [P:282]. A differing assumption: the class is declared (`CLAUDE.md:27`), and hybrid gives the paper's betas. `COMPLETE_D_P_SCHEDULE`'s $1-\beta_1\propto B/D$ differs the same way.
2. **Duration.** Hybrid has $1-\beta_2\propto B/D$: at fixed $B$ a longer run lengthens the half-life in tokens in proportion to $D$. The paper's $t_2$ has no $D$ dependence, but no experiment of it varies $D$ for one model, so this is untested, not contradicted [P:282, 421].
3. **Power vs linear rendering.** The engine renders $1-\beta'=(1-\beta)\,r'/r$ (`tensor_engine/torch_bridge.py:66-67, 142-144`; `tensor_engine/assumptions.py:3201-3209`, "beta clock kept"); the paper renders $\beta^{B^*/B}$ [P:287], the unverified alternative of `docs/findings_log.md:5876-5884`. Same to first order. From 0.95: $\times1/512$ gives 0.999902 vs 0.999900; $\times16$ gives 0.2 vs 0.44; above $\times20$ leaves $[0,1)$ and is refused (`torch_bridge.py:145-149`).
4. **lr along batch (empirical against derived).** At fixed tokens hybrid and slow Adam have lr $\propto B^{1/2}$ on the noise-dominated family and $\propto B$ mean-dominated (`tests/test_batch_duration.py:1297-1311`); the paper measures a factor of about 3 over $B=1\to1024$ [P:270-271] (our two-point reading: $B^{0.16}$). Neither regime gives it; which regime the paper's runs are in ($B_{\rm simple}$ not reported) and whether its grid-tuned optimum is the matched one are open. No engine regime gives a sub-square-root exponent: under the weak-force premise the engine's exponent is between $1/2$ and $1$ (`tensor_engine/sde.py:177, 344`). Differing assumption (a step-size-capped regime), open; not a target.
5. **$\epsilon$ and decay.** The hybrid noise-dominated rule in our research note has $\epsilon\propto B^{-1/2}$ and $\lambda\propto\sqrt{B/D}$ (`docs/research/adam_clock_rule.md:68`); the paper gives no $\epsilon$ rule and only switches decay off at $B=1$ [P:316].
6. **Records of fixed $\beta_2$.** `tests/references.py:515` (`LAMB_BATCH`) holds $1-\beta_2$ at $O(1)$ along batch; this paper finds that suboptimal for Adam at small $B$ [P:276] (LAMB's record is large-batch).
7. **Related notes.** `docs/papers/adaptive_sde.md:58-61` (Malladi et al.) scales both $1-\beta_1$ and $1-\beta_2$ linearly in $\kappa$ with lr $\sqrt\kappa$; this paper keeps $\beta_1$ and finds lr slower. `docs/papers/critical_batch.md:133` reports the same direction for $\beta_2$ (larger at small batch), without an exponent. `docs/findings_log.md:13284-13292` (one seed, both betas scaled, at the noise/signal crossover) found scaling hurt at $B=8$; it does not separate $\beta_1$ from $\beta_2$.

Resolution (independent derivation, 2026-12-24): the $\beta_2$ rule is the hybrid / slow second clock along $B$ at fixed $D$ (agrees to first order); fixed $\beta_1$ is hybrid against the slow default (declared class, differing assumption); the paper is silent on $D$; power vs linear rendering differs only beyond first order, already stated as "beta clock kept" (`tensor_engine/assumptions.py:3201-3207`); the lr factor of about 3 has no engine regime (differing assumption, step-size-capped regime; open).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and comment lines omitted); `% [prefix:N]` is the source line number, not TeX. `tests/references.py` points every sourced value here.

`paper.tex`:

```tex
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \quad \\ % [P:146]
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2. % [P:147]
The model parameters are then updated as follows: $\theta_{t+1} = \theta_t - \eta \frac{m_t}{\sqrt{v_t} + \epsilon}$, where $\epsilon$ is a small constant to prevent division by zero. % [P:151]
Since every update step corresponds to observing $(B \cdot T)$ tokens, where $B$ is the batch size and $T$ is the sequence length, we can convert the number of optimizer steps into a number of observed tokens. % [P:167]
As such, we can express the number of tokens it takes to decay a mini-batch gradient by a factor of $\frac{1}{2}$ as the \textit{half-life} of the decay rate, denoted by $t_{\sfrac{1}{2}}$, where $\beta^{\frac{t_{\sfrac{1}{2}}}{BT}} = \frac{1}{2}$. The half-life provides a measure of the ``typical'' timescale that gradients are averaged over. For example, if we use a half-life of $t_{\sfrac{1}{2}}=10\textrm{M}$ tokens, this means that the second moment is averaged over \textit{roughly} 10M tokens. Throughout this paper, we will refer to the half-life of the first moment as $t_1$ and the half-life of the second moment as $t_2$, analogously to the more conventional parameterization $\beta_1$ and $\beta_2$. % [P:168]
For the learning rate, we observe that the square root scaling recommended by several works and commonly used in practice does not hold \citep{mccandlish2018empirical, you2019large, granziol2022learning, malladi2022sdes, wang2024batch}. In fact, \Cref{fig_adam_hparams} (left) shows that the learning rate scales more slowly than a square root factor with the batch size. % [P:270]
For instance, as we scale the batch size from 1 to 1024, the square root rule would indicate that the corresponding learning rate should be scaled by a factor of 32, whereas we find that a factor of only about 3 empirically works better. % [P:271]
We also validate that the default value of the first moment decay $\beta_1=0.9$ used by practitioners for language model training does indeed achieve good performance across batch sizes. In contrast, keeping $\beta_2$ fixed to its default value, typically in the range $[0.95, 0.98]$ for language models, does not scale effectively to smaller batches, which require a significantly larger value of $\beta_2$. On the other hand, measuring the decay of the second moment in tokens through the half-life $t_2$ offers a strong scaling heuristic: keeping $t_2$ fixed to its optimal value as we scale up or down the batch size provides good performance without re-tuning this hyperparameter at new batch sizes. This finding translates to the following scaling heuristic: if we were to scale the batch size from $B$ to $B^*$, the new $\beta_2^*$ would depend on the old $\beta$ associated with $B$ as follows: % [P:282]
\beta_2^* = \beta_2^{(B^*/B)} % [P:287]
While our scaling heuristics imply that $\beta_1=0.9$ could work well across batch sizes, we recommend scaling $\beta_2$ such that $t_2$ is fixed. % [P:303]
\textbf{Summary}: While keeping $\beta_1$ fixed to the default value of $0.9$ scales well with the batch size, $\beta_2$ should be scaled such that the token half-life is fixed. With this prescription, small batch sizes can perform on par with or better than larger batch sizes. % [P:308]
For the larger 1.3B model, hyperparameter tuning of the learning rate for each optimizer was computationally prohibitive; therefore, we used AdamW with the default hyperparameter settings from Brown et al. \cite{gpt3} (batch size $512, \beta_1=0.9, \beta_2=0.95, w=0.1$) as our baseline. When using batch size 1 with Adam, we do not perform any hyperparameter tuning -- we turn off weight decay and scale the learning rate following our empirical results from \Cref{subsec:hypers-ggle}. We compare two scaling heuristics for $\beta_2$: keeping {\color{deep_purple} \( \beta_2 \) fixed} and keeping the half-life {\color{deep_green} \( t_2 \) fixed}. We do, however, sweep over four learning rates for Adafactor and SGD, since we have no reference values for these optimizers. Interestingly, we find that {\color{deep_orange}SGD} performs on par with the {\color{deep_blue}AdamW baseline}, and {\color{deep_green}Adam} and {\color{deep_red}Adafactor} with batch size 1 both outperform the {\color{deep_blue}AdamW baseline}. % [P:316]
For pretraining, we used a linear warmup for the first 5\% of the training steps (from zero to peak learning rate), followed by cosine decay (from peak learning rate to zero). We use the same schedule for all batch sizes. For fine-tuning, we used a constant learning rate. % [P:450]
```
