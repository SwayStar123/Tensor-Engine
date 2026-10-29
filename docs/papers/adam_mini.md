# Adam-mini: Use Fewer Learning Rates To Gain More
arXiv 2406.16793v7 · Yushun Zhang, Congliang Chen, Ziniu Li, Tian Ding, Chenwei Wu, Diederik P. Kingma, Yinyu Ye, Zhi-Quan Luo, Ruoyu Sun · source: references/papers/adam_mini/iclr2025_conference.tex (main file; `\include`s `appendix/appendix.tex`, which `\input`s the four appendix files below and `related_work`)

Anchor convention (relative to `references/papers/adam_mini/`): `[M:N]` = iclr2025_conference.tex, `[C:N]` = appendix/adam_mini_complete_form.tex, `[P:N]` = appendix/preliminaries.tex, `[X:N]` = appendix/additional_experiments.tex, `[E:N]` = appendix/experiment_details.tex, `[R:N]` = appendix/related_work.tex. Lines starting with `%` are comments and are not transcribed.

## 1. Scope and setting

- Memory-efficient Adam variant: Adam's per-parameter second moment $v$ is replaced by one scalar per parameter block, the mean of $g\odot g$ over the block; the first moment $m$ stays per-parameter [M:158, M:257-267, C:15-21]. "$\ge99.9\%$ of $v$" is removed, 50% of Adam's memory saved [M:276, M:714-716].
- Blocks come from "the smallest dense sub-block in Hessian" (Principle 1) [M:597]; realised for Transformers by Algorithm `algo:partition_trans` [C:41-69].
- Setting: LLM pre-training (GPT-2 125M-1.5B on OpenWebText; Llama 20M-13B on C4), SFT, RLHF (ReMax), and non-LLM tasks (ResNet18, Swin, DiT, DC-AE, DDPM, GCN, GAT) [M:831, M:955, X:147].
- Scaling axes studied empirically: model size (39M-1B scaling-law runs, ~$20$-$26$ tokens per parameter) [M:925, E:100-107]. No width/depth/batch/duration hyperparameter-transfer theory; the only transfer claim is "same hyperparameters as AdamW" (4.5).
- Proved vs empirical: no theorem. The motivating analysis is a restated informal argument [C:82-91] plus numerical case studies [M:375-383, M:424-439]; everything else is empirical.

## 2. Notation and definitions

- $g_b$, $b=1..B$: sub-vectors of the gradient, one per parameter block; $v_b=(1-\beta_2)\,\mathrm{mean}(g_b\odot g_b)+\beta_2v_b$; the block's learning rate is $\eta/\sqrt{v_b}$ [M:257-267].
- Adam as a diagonal preconditioner $w_{t+1}=w_t-\eta_tD_tm_t$, $D_t=\mathrm{Diag}(1/\sqrt{v_t})$ [M:408-413]; effectiveness measured by $r=\kappa(D_\mathrm{Adam}H_b)/\kappa(H_b)$ with $D_\mathrm{Adam}=\mathrm{Diag}(1/\sqrt v)$, $v=g\odot g$, $g=H_bx$, and the diagonal-over-off-diagonal ratio $\tau=\sum_i|H_{b,ii}|/\sum_{ij}|H_{b,ij}|$ [M:425-433].
- "neuron" refers to the "output neuron" [M:645] (weight layouts differ across codebases [E:178]); "dense sub-block" = a dense block of the near-block-diagonal Hessian [M:250, M:597].
- Adam-mini example with partition $(1,2,3),(4,5)$: $u_\mathrm{mini}$ repeats $\eta/\sqrt{(v_1+v_2+v_3)/3}$ on the first three and $\eta/\sqrt{(v_4+v_5)/2}$ on the last two [M:547-550].

## 3. Assumptions

- The Hessian of neural nets is near-block-diagonal with dense principal sub-blocks, "an old result" from Collobert (2004) [M:250, M:367]; the explanation (restated) is a one-hidden-layer network whose off-diagonal block entries contain a factor $p(x)(1-p(x))$ that shrinks as training maximises $p(x)$ [C:82-89]. The authors call the analysis "rather informal" [C:91].
- Hessian-block heterogeneity (different eigenvalue distributions across blocks) is cited from Zhang et al. 2024 and implies different blocks need different learning rates [M:327-328, P:73].
- The block mean of $v$ represents the block because, per sample, $G=ez^\top$ and entries in one row of $G$ share the BP error $e_i$, so a row has similar entries [C:98].
- For `value` the Hessian structure is "less clear", only "a hint of 16 diagonal blocks" [M:625].
- Algorithm `algo:partition_non_trans` has only been tested on CNNs, diffusion models and GNNs; new architectures need a Hessian study "like what we did for Transformers" [C:5].

## 4. Rules / parameterization tables

### 4.1 General form, Algorithm `algo:adam_mini_general` [M:490-506] and PyTorch-style form `algo:adam_mini` [C:8-24]
Inputs: weight-decay coefficient $\lambda$, step $t$; partition params into `param_blocks`. Per block: `g = param.grad` [C:15]; `param = param - eta_t * lambda * param` (decoupled decay) [C:16]; `m = (1-b1)*g + b1*m` [C:17]; `m_hat = m/(1-b1^t)` [C:18]; `v = (1-b2)*mean(g*g) + b2*v` (the one changed line) [C:19]; `v_hat = v/(1-b2^t)` [C:20]; `param = param - eta_t * m_hat/(sqrt(v_hat)+eps)` [C:21]. `mean` is over the entries of the block (one scalar `v` per block). "Adam-mini simply replaces $g\odot g$ in vanilla Adam by its mean value", with Adam's moving average on these means [M:520-521].

### 4.2 Partition per parameter kind, Algorithm `algo:partition_trans` [C:41-69]
Matching is by substring of the parameter name; `param[i]` is the $i$-th slice along the first axis.

| Parameter (name contains) | Block | Number of blocks | Anchor |
|---|---|---|---|
| `embed`, `output` | by tokens | one per token (row) | [C:48-52, M:626, M:656] |
| `query`, `key` | by heads | one per head | [C:53-57, M:623, M:656] |
| `value`, `attn.proj`, `mlp` | by output neurons | one per output neuron | [C:58-62, M:624, M:656] |
| anything else (no keyword matched) | the whole parameter | one | [C:63-65] |

- Default for `value` is by output neurons [M:656]; alternative (II) "treat `value` as a whole" is preferred "when the total number of training steps is small" (10k-step Llama runs) and (I) by output neurons when large (more than 50k steps; Llama 2-1B has more than 200k) [X:235-237]. Strategy (II) is obtained with `optimizer.wv_names = {}` [X:237].
- The paper's four Hessian classes (small Transformer, 1% of training) [M:623-626]: `query`/`key` near-block-diagonal, one block per head; `attn.proj`/MLPs block-diagonal, one block per output neuron; `value` unclear; `embed`/`output` near-block-diagonal, one block per token. `value` Hessian entries are "about $10^6$ larger than those of `query` and `key`" [M:625].
- Non-Transformers, Algorithm `algo:partition_non_trans` [C:26-36]: every named parameter is one block (`param_blocks[name]=param`) [C:30-34], i.e. the "PyTorch default partition" [M:590]. This default "encounters training instability on 1B models" for Transformers [M:591, M:843] and "naive or default partitions (e.g. partitioning by layers) would cause training instability on LLMs" [M:287].
- The paper states no rule for biases or norm gains beyond the catch-all row (a vector whose name matches no keyword is one block).

### 4.3 Learning rate, eps, betas, weight decay
- Adam-mini "performs well using the same hyperparameters as AdamW (including learning rate, $\beta_1,\beta_2,\epsilon$, etc.)" [M:1013]; the summary point "2. Adam-mini performs well using the same hyperparameters as AdamW" [M:1029]. "Unless mentioned otherwise, Adam-mini, Adafactor, CAME, SM3, and LAMB use the same learning rate as the recommended ones of AdamW" [E:13]; if none is public, the learning rate is tuned for all optimizers within the same budget [E:14].
- Defaults used (Adam-mini and AdamW):

| Setting | $\lambda$ | $\epsilon$ | $(\beta_1,\beta_2)$ | peak lr | schedule | Anchor |
|---|---|---|---|---|---|---|
| GPT-2 125M / 330M / 1.5B | 0.1 | 1e-8 | (0.9, 0.95) | 6e-4 / 3e-4 / 1e-4 (min 3e-5 / 6e-5 / 1e-5) | cosine, 2000 warmup steps; seq 1024, batch 480 | [E:22-24] |
| Llama 1B, 3-8B / 2-13B | 0.1 | 1e-8 | (0.9, 0.95) | 3e-4 / 1e-4 | 1% warmup, linear decay; seq 512 batch 128 (Fig. 1B, Adafactor, Lion) or seq 2048 batch 8 (8B, 13B) | [E:26] |
| Llama scaling laws 39M-271M / 1B | 0.1 | 1e-8 | (0.9, 0.95) | 6e-4 / 2e-4 | 1% warmup; seq 512, batch 256 sequences (0.13M tokens) | [E:26-27, E:100-107] |
| SFT (full / LoRA) | 0 | 1e-8 | (0.9, 0.95) | 2e-6 / 2e-5, same for AdamW and Adam-mini | cosine annealing | [E:43] |
| ReMax (RLHF) | 0 | 1e-8 | (0.9, 0.95) | AdamW 1e-6, Adam-mini 5e-7 | | [E:45] |
| ResNet18 / ViT-base | | 1e-8 | (0.9, 0.999) | 0.005 / 0.0001 | cosine, 90 epochs | [E:49-50] |
| Swin / DiT-XL-2 / DC-AE / DDPM / GCN / GAT | default | | default | 5e-4 / 1e-4 / 2e-4 / 5e-5 / 0.005 / 0.002 | | [E:57, E:60, E:65, E:53, E:68] |

- Model sizes of the scaling runs: $d_\mathrm{model}$ 384, 512, 640, 768, 1024, 2048 with 8, 10, 12, 16, 16, 18 layers and 6, 8, 10, 12, 16, 16 heads for 39M, 67M, 102M, 162M, 271M, 1B [E:80-85].
- The Adam-mini update is otherwise Adam's, including bias corrections and the decoupled weight decay [C:16-21]; no separate learning-rate scaling for blocks of different size, and no width, depth, batch or duration rule is stated.

### 4.4 Related-method definitions in the appendix
Adam (L2-style decay folded into the gradient) [P:16-28], AdamW [P:37-46], LAMB (layer-wise trust ratio $\phi(\|\mathrm{param}\|)/\|r+\lambda\,\mathrm{param}\|$) [P:55-64]. Adafactor and CAME: "nonnegative low-rank factorization over Adam's $v$"; SM3: minimum over a cover of maximal squared gradients [R:27-29]. BAGM / NovoGrad: block-wise or layer-wise adaptive rates using the PyTorch default partition [R:33-36].

## 5. Theorems, lemmas, propositions, corollaries

No formal statements. Stated principle and numerical findings:

- **Principle 1** [M:597]: "We should partition parameters into blocks, such that each parameter block is associated with the smallest dense sub-block in Hessian."
- Random quadratics (three-block random PD Hessian) [M:375-383]: (1) Adam beats the optimal single-learning-rate GD on the full problem; (2) on one dense sub-block the optimal single learning rate beats Adam; (3) blockwise GD with the optimal per-block rates beats Adam on the full problem. Summary: "for each dense sub-block, a single (but good) learning rate suffices to bring better performance" [M:400].
- $r$ decreases as $\tau\to1$ for most $d,\kappa(H_b)$: Adam's preconditioner is effective when $H_b$ is near diagonal and "not so effective when $H_b$ is dense" [M:436]; no lower bound on $\kappa(D_\mathrm{Adam}H_b)$ is proven [M:437-438].
- 1-layer Transformer dense Hessian blocks: $\kappa(H)$ vs $\kappa(D_\mathrm{Adam}H)$ increases for every listed block (e.g. 1st head in Query 103.80 -> 176.88; 1st neuron in MLP_fc1 22.04 -> 70.92) [X:22-27].
- Leave-one-out on a 4-layer Transformer under the PyTorch default partition: replacing the per-coordinate rate of one (up to three) randomly chosen block(s) by a grid-searched single rate matches or beats Adam [M:462].

## 6. Derivation logic / heuristics

1. Adam's $v$ gives each block its own learning rate, needed because of Hessian-block heterogeneity [M:327-328]; but it also gives each coordinate its own, which is redundant inside a dense block (5.) [M:341, M:400].
2. Choose blocks by Principle 1; at least one distinct rate per Hessian block is necessary [M:605]; too coarse a partition "might accidentally remove some crucial learning rates" [M:604].
3. Within a block take $\mathrm{mean}(v)$ (Adam's own statistic) because: (i) a grid search per block is too expensive; (ii) $\mathrm{mean}(v)$ "performs the best" among $2$-norm, $1$-norm, max, min of $v$ [C:96-97, X:59]; (iii) rows of $G=ez^\top$ share $e_i$ so the mean represents the row [C:98].
4. Keeping $m$ per-parameter and only $v$ per block keeps the trajectory "close to Adam" [C:98, M:911-913]; hence the same hyperparameters [M:1029].
5. Stated limitation: the block mean "might not be optimal"; using more block information (e.g. eigenvalues) would converge faster but be expensive [M:790-792].

## 7. Empirical claims

- Memory (float32 optimizer states): exactly 50% less than AdamW for GPT-2-1.5B (12.48 -> 6.24 GB), Llama 2-1B (8.80 -> 4.40), 2-7B (53.92 -> 26.96), 3-8B (64.24 -> 32.12), 2-13B (104.16 -> 52.08) [M:729-738].
- Throughput on 2 x A800-80GB, Llama 2-7B, total batch 256: Adam-mini (4 per GPU) 5572.19 (+49.6%), AdamW (1 per GPU) 3725.59, AdamW (2 per GPU) out of memory [M:757-759]; GPU hours 74.56 vs 49.85 for 1B tokens (-33.1%) [M:767-768]. Vs Adafactor, 40% higher throughput on Llama 2-1B [M:1005].
- Pre-training [M:840-875]: GPT-2 and Llama series, Adam-mini "on par" with AdamW, other memory-efficient methods (Adafactor, CAME, SM3 with $\beta_1=0.9$) worse [M:832, M:840]; Adam-mini with the PyTorch default partition unstable [M:842-843]. "We tune the learning rate for all methods, using the same tuning budget" [M:833].
- Scaling laws 39M-1B, about $26.2$ tokens per parameter [E:100-107, M:925]: final validation perplexity AdamW vs Adam-mini 40.795 / 40.407 (39M), 29.319 / 29.014 (67M), 24.670 / 24.192 (102M), 20.360 / 20.172 (162M), 17.178 / 17.035 (271M), 12.452 / 12.372 (1B) [X:104-109]. "Adam-mini can be scaled up to larger models (if the scaling law holds)" [M:945].
- SFT and RLHF on Llama 2-7B: Adam-mini on par or better; MT-Bench scores in Table `tab:mt_bench` [M:972, X:117-135]. Adam-mini inside LoRA improves over Adam [X:367].
- Non-LLM tasks (Table `tab:non_llm_task`): comparable or better than AdamW, with the same configurations [X:147-170, E:50]; FID / IS for DiT-XL-2 88.20 / 13.90 vs 91.83 / 12.38 [X:186-187].
- Adafactor comparison [M:986-994]: both Adafactor versions (original and Zhai's) worse than Adam-mini on Llama 2-20M; on 1B Zhai's version unstable, original better but still worse; sweeps of $\beta_2=0.95$, $\epsilon\in\{10^{-30},10^{-16},10^{-8},10^{-6}\}$, warmup 1-10% did not help [M:990, X:248-250, X:273]. "there are 9 tunable hyperparameters in Adafactor" [M:1013]. Lion: "not easy to tune", worse, loss spikes on GPT-2-125M [X:279-338].
- GPT-2-330M at lr 3e-4: AdamW loss spikes, Adam-mini does not; the AdamW spike is mitigated by $\epsilon=10^{-6}$ instead of $10^{-8}$ [X:349].
- Sensitivity analysis on GPT-2-125M (2.5B tokens): "not overly sensitive to hyperparameters" (Figure only; no values in the TeX) [M:917].
- Ablation: $2$-norm, $1$-norm, max, min of $v$ all worse than mean [X:59].
- Seeds: not stated in the TeX.

## 8. Reference code pointers

Implementation: https://github.com/zyushun/Adam-mini (abstract footnote [M:158]). Codebases used: nanoGPT (GPT-2) [E:21], Torchtitan (Llama, scaling laws) [E:26, E:72], ReMax (SFT, RLHF) [E:36], PyTorch ImageNet example (ResNet18) [E:49], DGL (GNNs) [E:68]. Pseudocode: Algorithms `algo:adam_mini_general`, `algo:adam_mini`, `algo:partition_non_trans`, `algo:partition_trans` (4.1-4.2, exact).

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

- VERIFIED (decoupled decay): Algorithm AdamW updates `param = param - eta_t * lambda * g` [P:40] and Adam `g = g + lambda*param` then `param - eta_t*lambda*g` [P:20-22], LAMB likewise [P:58]; decoupled decay multiplies the parameter, as the paper's own Adam-mini does `param = param - eta_t * lambda * param` [C:16, M:498]. As written the appendix baselines decay by the gradient.
- VERIFIED (token ratio): "about $20 * n_\mathrm{param}$ tokens" [M:925] vs the scaling-law table's Token/Params ratio 26.15-26.27 [E:102-107].
- VERIFIED (token count): the 1B run is "training on ~20B tokens" [X:77] vs 26.21B tokens [E:107, X:106] and "26B tokens" in the caption [X:84].
- VERIFIED (same hyperparameters): "In all our experiments, Adam-mini performs well using the same hyperparameters as AdamW" [M:1013, M:1029] vs ReMax, where AdamW uses peak lr 1e-6 and Adam-mini 5e-7 [E:45].
- SUSPECTED (tuning protocol): "We tune the learning rate for all methods" [M:833] vs the appendix rule "use the same learning rate as the recommended ones of AdamW", tuning only when no recommendation exists [E:13-14].
- SUSPECTED (line reference): "In Line 9 of Algorithm `algo:adam_mini_general`, we use the average of $v$" [C:94]; counting `\FOR` and `\STATE` lines, the `mean` update is line 8 and line 9 is the bias correction of $v$ [M:493-503].
- SUSPECTED (layout dependence): `param_blocks[name+i]=param[i]` [C:51, C:56, C:61] needs tokens, heads or output neurons to be the first axis; the appendix notes layouts differ across codebases and "some extra re-ordering is needed" [E:178]; no rule is given for how heads map to rows of a fused QKV projection, nor for GQA/MQA (fewer key/value heads than query heads).
- SUSPECTED (substring matching): `'mlp'` and `'value'` in name [C:58] also match bias vectors if they exist, for which `param[i]` is a single entry (a one-entry block, i.e. unreduced Adam); the paper does not say how biases are meant to be treated.
- SUSPECTED (ambiguity of what was run): the main text says `value` is partitioned by output neurons by default [M:656] while the 10k-step Llama experiments (Figure `fig:tinyllama`) are said to favour treating `value` as a whole [X:235-237]; the TeX does not say which variant the reported curves use.
- SUSPECTED (unsupported count): "Recall that there are 9 tunable hyperparameters in Adafactor" [M:1013]; the count is not given earlier in the TeX, and Adafactor's own default box lists five constants (`docs/papers/adafactor.md`, [main:484-488]).
- SUSPECTED (terminology): Principle 1 is contrasted with "partitioning by layers" [M:287] and "PyTorch default partition" [M:590]; the default realised in Algorithm `algo:partition_non_trans` is per named tensor [C:30-34], which is finer than a layer when a layer has several tensors.
- The boxed update in the introduction has no bias correction [M:261], the algorithm has [C:20]; consistent only if the box is read as the second-moment recursion before correction.

### 9b. Discrepancies with our files

- `docs/cloud_leads/24.md:19` (candidate 5) asks for Adam-mini blocks "from the engine's parameter structure, not names"; the paper's Algorithm `algo:partition_trans` selects blocks by name substring [C:48-65] (a design difference, not a paper error: our rule must reproduce the structural content, e.g. rows of an embedding or head, per-head slices of Q/K, per-output-row slices of V / O / MLP). No Adam-mini transform exists in `tensor_engine/calculus.py` (`grep -i "adam.mini" tensor_engine` is empty).
- `docs/papers/normuon.md:23,77` describe Adam-mini as "per-neuron"; this paper's blocks are per head for Q/K, per token for embed and output, per output neuron only for V, attn.proj and MLP, and whole tensors otherwise [C:48-65].
- `tests/references.py` has no Adam-mini entry (`grep -i "adam.mini\|adam_mini" tests/references.py` is empty). The paper's only transfer claim is "same hyperparameters as AdamW" [M:1013]; it is empirical, over the sizes in 4.3, and no width/depth/batch/duration exponent is stated, so it cannot be compared with the engine's `Elementwise` Adam rules (`tensor_engine/calculus.py:472-`), which assign per-entry second moments.

## Literal TeX excerpts

Verbatim lines of the TeX sources (runs of spaces collapsed, blank and rule lines omitted, trailing TeX comments dropped); `% [prefix:N]` is the source line number, not TeX. Prefixes as in the anchor convention.

`adam_mini/iclr2025_conference.tex`:

```tex
v_b = (1 - \beta_2) * \texttt{mean} (g_b \odot g_b) + \beta_2 * v_b, \quad b = 1, \cdots B. % [M:261]
We then use $\eta/\sqrt{v_b}$ as the learning rate for the parameters in the block associated with $g_b$. Such design changes almost all Adam's $v$ to a negligible amount of scalars and thus reduces the memory. % [M:267]
\item {\bf Hessian structure and partition principle of Transformers.} We empirically apply the above principle to Transformers. \yushun{We find that Transformer Hessian's smallest dense blocks are: (1) \texttt{query}, \texttt{key} by heads; (2) \texttt{value}, \texttt{attn.proj} and \texttt{mlp} by output neurons; (3) \texttt{embed} and \texttt{output} by tokens.} % [M:285]
We emphasize that our Hessian-based partition principle is crucial, as naive or default partitions (e.g. partitioning by layers) would cause training instability on LLMs. % [M:287]
\begin{algorithm}[H] % [M:490]
\caption{Adam-mini (General form)} % [M:491]
\label{algo:adam_mini_general} % [M:492]
\begin{algorithmic}[1] % [M:493]
\STATE{Input weight-decay coefficient $\lambda$ and \\ current step $t$} % [M:494]
\STATE{Partition params into \texttt{param\_blocks} by {\bf Principle 1} in Section \ref{sec_partition} } % [M:495]
\FOR{\texttt{param} in \texttt{param\_blocks}} % [M:496]
\STATE{\texttt{g} = \texttt{param.grad}} % [M:497]
\STATE{\texttt{param} = \texttt{param} - $\eta_t * \lambda *$ \texttt{param}} % [M:498]
\STATE{$\texttt{m} = (1-\beta_1) * \texttt{g} + \beta_1 * \texttt{m} $} % [M:499]
\STATE{$\hat{\texttt{m}} = \frac{\texttt{m}}{1-\beta_1^t}$ } % [M:500]
\STATE{\BLUE{$\texttt{v} = (1-\beta_2)*\texttt{mean}(\texttt{g} \odot \texttt{g}) + \beta_2*\texttt{v}$}} % [M:501]
\STATE{$\hat{\texttt{v}} =\frac{\texttt{v}}{1-\beta_2^t} $} % [M:502]
\STATE{\texttt{param} = \texttt{param} - $\eta_t$ * $\frac{\hat{\texttt{m}}}{\sqrt{\hat{\texttt{v}} } + \epsilon}$} % [M:503]
\ENDFOR % [M:504]
\end{algorithmic} % [M:505]
\end{algorithm} % [M:506]
{\bf Step 2.} For each parameter block, we use a single learning rate. To efficiently choose a suitable learning rate in each block, Adam-mini simply replaces $\texttt{g} \odot \texttt{g}$ in vanilla Adam by its mean value. % [M:520]
We adopt the moving average on these mean values as in Adam. % [M:521]
\item For Adam-mini: suppose the partition is \ORANGE{$(1,2,3)$} and \BLUE{$(4,5)$} then % [M:547]
\begin{small}\begin{equation*} % [M:548]
\resizebox{0.98\hsize}{!}{ % [M:549]
$u_{\text{mini}} = \big(\ORANGE{\frac{\eta}{\sqrt{(v_1 + v_2 +v_3)/3 }}, \frac{\eta}{\sqrt{(v_1 + v_2 +v_3)/3 }},\frac{\eta}{\sqrt{(v_1 + v_2 +v_3)/3 }}},\BLUE{\frac{\eta}{\sqrt{(v_4 + v_5 )/2 }},\frac{\eta}{\sqrt{(v_4 + v_5 )/2 }}}\big).$ % [M:550]
{\bf Principle 1:} We should partition parameters into blocks, such that each parameter block is associated with the smallest dense sub-block in Hessian. % [M:597]
\item {\bf Class 1: \texttt{query} and \texttt{key}.} The Hessian of \texttt{query} and \texttt{key} have near-block-diagonal structures. . The number of blocks equals the number of heads. % [M:623]
\item {\bf Class 2: \texttt{attn.proj} and MLPs.} The Hessian of \texttt{attn.proj} and MLPs have block-diagonal structures. The number of blocks equals the number of output neurons. % [M:624]
\item {\bf Class 3: \texttt{value}.} For \texttt{value}, the structure of Hessian seems less clear. It seems to have the hint of 16 diagonal blocks (16 is the number of output neurons), but the pattern is less obvious. This Hessian structure is significantly different from that of \texttt{query} and \texttt{key}, although they all consist of four heads. The Hessian entries of \texttt{value} are also about $10^6$ larger than those of \texttt{query} and \texttt{key} \footnote{This might be one source of the heterogeneity of Hessian eigenvalues as reported by \citep{zhang2024transformers}.}. One possible reason is that \texttt{value} is positioned outside the softmax operator in the self-attention design, while \texttt{query} and \texttt{key} are not. % [M:625]
\item {\bf Class 4: \texttt{embed} and \texttt{output}.} \yushun{For these two layers, the Hessian sub-block has a near-block-diagonal structure and the number of blocks equals the number of tokens.} % [M:626]
Based on the above findings, we find that the PyTorch default partition is indeed not the best fit for Transformers. By {\bf Principle 1}, \texttt{query} and \texttt{key} should be further partitioned by heads; \texttt{value}, \texttt{attn.proj}, and MLPs should be partitioned by output neurons; \yushun{\texttt{embed} and \texttt{output} should be partitioned by tokens.} As for \texttt{value}, the Hessian shows the hint of 16 diagonal blocks (where 16 is the number of output neurons), but the pattern is less clear. Our experiments show that ``partition \texttt{value} by output neurons'' works well in general, yet there are also some special cases where it is better to ``treat \texttt{value} as a whole'' (see discussions in Appendix \ref{appendix_value}). By default, we will partition \texttt{value} by output neurons. % [M:656]
\textbf{Memory cut down.} Adam-mini reduces the number of learning rates from the number of model parameters to % [M:714]
the number of total number of blocks by our partition strategies. As a result, % [M:715]
Adam-mini cuts down more than $99.9\%$ of Adam's $v$, which saves $50\%$ of Adam's memory. % [M:716]
We compare Adam-mini with AdamW \citep{loshchilov2017decoupled} as well as popular memory-efficient methods including Adafactor \citep{shazeer2018adafactor}, CAME \citep{luo2023came}, and SM3 \citep{anil2019memory}. For Adafactor and SM3, we incorporate momentum with $\beta_1 = 0.9$ to ensure a fair comparison with other methods. % [M:832]
We tune the learning rate for all methods, using the same tuning budget for each, and report the best performance. % [M:833]
On GPT-2-125M pre-training task, we test the sensitivity of Adam-mini to hyperparameters. We report the validation loss after training with 2.5B tokens (by Chinchilla's law). As shown in Figure \ref{fig:sft} (c), Adam-mini seems not overly sensitive to hyperparameters. % [M:917]
We now show the efficacy of Adam-mini through scaling law experiments. We use C4 dataset to pre-train the Llama 2 architecture from 39M to 1B. For the model with size $n_{\text{param}}$, we train the model with about $20 * n_{\text{param}}$ tokens, which is suggested to be the optimal amount by Chinchilla's law \citep{hoffmann2022training}. The largest-scaled experiment we conducted is Llama 2-1B pre-training with 26.2B tokens, which takes about 170 GPU hours on $4\times$ A800-80GB GPUs. The total running time for the scaling law experiments is about 300 GPU hours. % [M:925]
Besides the original Adafactor, we also consider a modified version in \citep{zhai2022scaling}, which we call ``Adafactor-Zhai-version''. For both versions, we use momentum with $\beta_1 = 0.9$. % [M:987]
{\bf About hyperparameter tuning.} We acknowledge that it might be possible to improve these methods if we spend more resources on grid search (as claimed by a recent work \citep{zhao2024deconstructing}). However, based on our experience so far, it is not easy to tune these methods, and to our knowledge, there is no much open-source guidance. Recall that {\bf there are 9 tunable hyperparameters in Adafactor}, so it is rather non-trivial to find the correct combination. In contrast, Adam-mini is much easier to use. In all our experiments, Adam-mini performs well using {\bf the same hyperparameters as AdamW} (including learning rate, $\beta_1, \beta_2, \epsilon$, etc.). % [M:1013]
{\bf Throughput comparison.} Besides the performance comparison, we further find that Adafactor has a higher latency than Adam-mini (Figure \ref{fig:adafactor} (c)). This is primarily due to two reasons. First, Adam-mini only requires computing the mean by rows of the weight matrix, whereas Adafactor needs to sum across both the rows and the columns. Second, the dimension of $v$ in Adam-mini equals the output dimension or the number of heads, which is significantly smaller than the dimension of $v$ in Adafactor, which equals the product of the input and output dimension. Note that similar latency issues also apply to other variants of Adafactors such as CAME. In contrast, Adam-mini saves computation when taking the square root of $v$. As such, Adam-mini reaches a higher throughput. % [M:1021]
2. Adam-mini performs well using {\bf the same hyperparameters} as AdamW. % [M:1029]
```

`adam_mini/appendix/adam_mini_complete_form.tex`:

```tex
\STATE{Input weight-decay coefficient $\lambda$ and \\ current step $t$} % [C:12]
\STATE{Choose \texttt{param\_blocks} from \\{\bf Algorithm \ref{algo:partition_non_trans} or \ref{algo:partition_trans}} } % [C:13]
\FOR{\texttt{param} in \texttt{param\_blocks}} % [C:14]
\STATE{\texttt{g} = \texttt{param.grad}} % [C:15]
\STATE{\texttt{param} = \texttt{param} - $\eta_t * \lambda *$ \texttt{param}} % [C:16]
\STATE{$\texttt{m} = (1-\beta_1) * \texttt{g} + \beta_1 * \texttt{m} $} % [C:17]
\STATE{$\hat{\texttt{m}} = \frac{\texttt{m}}{1-\beta_1^t}$ } % [C:18]
\STATE{\BLUE{$\texttt{v} = (1-\beta_2)*\texttt{mean}(\texttt{g} \odot \texttt{g}) + \beta_2*\texttt{v}$}} % [C:19]
\STATE{$\hat{\texttt{v}} =\frac{\texttt{v}}{1-\beta_2^t} $} % [C:20]
\STATE{\texttt{param} = \texttt{param} - $\eta_t$ * $\frac{\hat{\texttt{m}}}{\sqrt{\hat{\texttt{v}} } + \epsilon}$} % [C:21]
\STATE \texttt{param\_blocks = \{\}} % [C:30]
\FOR{\texttt{name, param} in parameters} % [C:31]
\STATE{\texttt{param\_blocks[name]=param} } % [C:32]
\ENDFOR % [C:33]
\RETURN {\texttt{param\_blocks}} % [C:34]
\STATE \texttt{param\_blocks = \{\}} % [C:46]
\FOR{\texttt{name, param} in parameters} % [C:47]
\IF{\texttt{'embed'} or \texttt{'output'} in name} % [C:48]
\STATE{Partition \texttt{param} by tokens} % [C:49]
\FOR{ \texttt{i = 0...tokens-1}} % [C:50]
\STATE{\texttt{param\_blocks[name+i]=param[i]}} % [C:51]
\ENDFOR % [C:52]
\ELSIF{\texttt{'query'} or \texttt{'key'} in name} % [C:53]
\STATE{Partition \texttt{param} by heads} % [C:54]
\FOR{ \texttt{i = 0...heads-1}} % [C:55]
\STATE{\texttt{param\_blocks[name+i]=param[i]}} % [C:56]
\ENDFOR % [C:57]
\ELSIF { \texttt{'value'}, \texttt{'attn.proj'}, or \texttt{'mlp'} in name} % [C:58]
\STATE {Partition \texttt{param} by output neurons} % [C:59]
\FOR{ \texttt{i = 0...output\_neurons-1}} % [C:60]
\STATE{\texttt{param\_blocks[name+i]=param[i]}} % [C:61]
\ENDFOR % [C:62]
\ELSE % [C:63]
\STATE {\texttt{param\_blocks[name]=param}} % [C:64]
\ENDIF % [C:65]
\ENDFOR % [C:66]
\RETURN {\texttt{param\_blocks}} % [C:67]
\textbf{Why using average $v$ as learning rates.} In Line 9 of {\bf Algorithm \ref{algo:adam_mini_general}}, we use the average of $v$ in a block as the learning rate for that block. We choose such a design due to the following reasons. % [C:94]
\begin{itemize}[topsep=1pt,parsep=1pt,partopsep=1pt, leftmargin=*] % [C:95]
\item {\bf First: grid-search is too expensive.} Optimal blockwise learning rates can be powerful (as evident in Figure \ref{fig:leave_one_out}), but they are too expensive to search. Such a searching procedure is not scalable. % [C:96]
\item {\bf Second: average of $v$ can be borrowed from Adam.} Compared to searching all the learning rates from scratch, it is much easier to "borrow" them from the current design of Adam. The average of $v$ is the most natural quantity to "borrow" and it performs the best among other candidates such as the maximum of $v$ (see the ablation studies in Appendix \ref{appendix:ablation}). We find that the average of $v$ helps Adam-mini to be as effective as Adam (though not significantly surpassing it). % [C:97]
\item {\bf Third: average of $v$ keeps us close to Adam.} For neural nets, we find that the average of $v$ is a good representative for the whole $v$ in the block, and can help Adam-mini keep close to Adam. The reason comes from backpropagation (BP) rule: for one data sample, the gradient of the weight matrix $W \in \mathbb{R}^{d\times d}$ can be expressed as $ G:=\frac{\partial \ell}{\partial W} =e z^\top \in \mathbb{R}^{d\times d}$, where $e$ is certain BP error vector and $z$ is the input feature to the current weight. For all entries in the $i$-th row of $G$, they all share the same BP error term $e_i$, which is usually non-negligible when $G \neq 0$. Therefore, $G$ usually has similar entries within a row (which associates with the same output neuron), and its mean value can be a good representative of the whole row. As a result, we find that Adam-mini's trajectory closely resembles that of Adam (see the curves in Figure \ref{fig:gpt} and Figure \ref{fig:tinyllama}). {\bf One resulting advantage is that Adam-mini can maintain the scaling laws of LLMs trained by Adam, while substantially saving the training cost (see evidence in Figure \ref{fig:scaling_law}).} % [C:98]
```

`adam_mini/appendix/preliminaries.tex`:

```tex
\STATE{Let $\lambda$ be the weight decay coefficient } % [P:16]
\FOR{\texttt{param} in \texttt{parameter\_blocks}} % [P:17]
\STATE{\texttt{g} = \texttt{param.grad}} % [P:18]
\IF{$\lambda>0$} % [P:19]
\STATE{$\texttt{g} = \texttt{g} + \lambda * \texttt{param}$ } % [P:20]
\ENDIF % [P:21]
\STATE{\texttt{param} = \texttt{param} - $\eta_t * \lambda * $ \texttt{g}} % [P:22]
\STATE{$\texttt{m} = (1-\beta_1) * \texttt{g} + \beta_1 * \texttt{m} $} % [P:23]
\STATE{$\hat{\texttt{m}} = \frac{\texttt{m}}{1-\beta_1^t}$ } % [P:24]
\STATE{$\texttt{v} = (1-\beta_2) * \texttt{g} \odot \texttt{g} + \beta_2 * \texttt{v} $} % [P:25]
\STATE{$\hat{\texttt{v}} =\frac{\texttt{v}}{1-\beta_2^t} $} % [P:26]
\STATE{\texttt{param} = \texttt{param} - $\eta_t$ * $\frac{\hat{\texttt{m}}}{\sqrt{\hat{\texttt{v}} } + \epsilon}$} % [P:27]
\STATE{Let $\lambda$ be the weight decay coefficient } % [P:37]
\FOR{\texttt{param} in \texttt{parameter\_blocks}} % [P:38]
\STATE{\texttt{g} = \texttt{param.grad}} % [P:39]
\STATE{\texttt{param} = \texttt{param} - $\eta_t * \lambda * $ \texttt{g}} % [P:40]
\STATE{$\texttt{m} = (1-\beta_1) * \texttt{g} + \beta_1 * \texttt{m} $} % [P:41]
\STATE{$\hat{\texttt{m}} = \frac{\texttt{m}}{1-\beta_1^t}$ } % [P:42]
\STATE{$\texttt{v} = (1-\beta_2) * \texttt{g} \odot \texttt{g} + \beta_2 * \texttt{v} $} % [P:43]
\STATE{$\hat{\texttt{v}} =\frac{\texttt{v}}{1-\beta_2^t} $} % [P:44]
\STATE{\texttt{param} = \texttt{param} - $\eta_t$ * $\frac{\hat{\texttt{m}}}{\sqrt{\hat{\texttt{v}} } + \epsilon}$} % [P:45]
\ENDFOR % [P:46]
\end{algorithmic} % [P:47]
\STATE{Let $\lambda$ be the weight decay coefficient, let $\phi$ be a scaling function. } % [P:55]
\FOR{\texttt{param} in \texttt{all\_layers}} % [P:56]
\STATE{\texttt{g} = \texttt{param.grad}} % [P:57]
\STATE{\texttt{param} = \texttt{param} - $\eta_t * \lambda * $ \texttt{g}} % [P:58]
\STATE{$\texttt{m} = (1-\beta_1) * \texttt{g} + \beta_1 * \texttt{m} $} % [P:59]
\STATE{$\hat{\texttt{m}} = \frac{\texttt{m}}{1-\beta_1^t}$ } % [P:60]
\STATE{$\texttt{v} = (1-\beta_2) * \texttt{g} \odot \texttt{g} + \beta_2 * \texttt{v} $} % [P:61]
\STATE{$\hat{\texttt{v}} =\frac{\texttt{v}}{1-\beta_2^t} $} % [P:62]
\STATE{$\texttt{r} = \frac{\hat{\texttt{m}}}{\sqrt{\hat{\texttt{v}} } + \epsilon}$} % [P:63]
\STATE{\texttt{param} = \texttt{param} - $\eta_t$ * $\frac{\phi\left(\left\|\texttt{param}\right\|\right)}{\left\|r+\lambda * \texttt{param}\right\|}$ * $\texttt{r}$} % [P:64]
```

`adam_mini/appendix/experiment_details.tex`:

```tex
Unless mentioned otherwise, Adam-mini, Adafactor, CAME, SM3, and LAMB use the same learning rate as the recommended ones of AdamW. % [E:13]
If there is no public recommended learning rate for AdamW, we tune the learning rate for all optimizers within the same computational budget and report the best performance. % [E:14]
and 1.5B (XL) on Openwebtext. For all models, we use \texttt{seq\_len} $ = $ 1024, batch size = 480, weight decay coefficient $\lambda = 0.1$, $\epsilon =$ 1e-8, $\beta_1 = 0.9, \beta_2 =0.95$. We use cosine-decay learning rate schedule with 2000 iterations of warm-up. % [E:22]
The chosen peak learning rates are 6e-4, 3e-4, 1e-4 for GPT2-small, medium, XL, respectively. The minimal learning rate is chosen as 3e-5, 6e-5, 1e-5 for these models. % [E:24]
\paragraph{Llama pre-training.} For all experiments on the Llama series (from 20M to 13B), we use the Torchtitan codebase\footnote{\url{https://github.com/pytorch/torchtitan}} and C4 dataset \citep{2020t5}. For all experiments, we use weight decay coefficient $\lambda = 0.1$, $\epsilon =$ 1e-8, $\beta_1 = 0.9, \beta_2 =0.95$. For Llama 2-1B, Llama 3-8B, we use learning rate = 3e-4. For Llama 2-13B, we use learning rate = 1e-4. As for the learning rate schedule, we use warm-up step = 1\% total step and use linear decay schedule after the warm-up (this is the default setting in the Torchtitan codebase). For Figure \ref{fig:tinyllama} (a) and all the experiments of Adafactor and Lion, we use \texttt{seq\_len} $ = $ 512 and batch size $ = $ 128. For Figure \ref{fig:tinyllama} (b), we use \texttt{seq\_len} $ = $ 2048 and batch size $ = $ 8. For Figure \ref{fig:tinyllama} (b), we shrink the batch size due to the limited hardware. % [E:26]
\qquad {\bf SFT.} We use 80 samples in a batch and train the model for 3 epochs. For the full parameter tuning, we search the learning rate from \{1e-6, 2e-6, 3e-6, 4e-6, 5e-6, 1e-5, 2e-5\} based on validation loss, and we use 2e-6 with cosine annealing for both AdamW and Adam-mini. For LoRA, We apply LoRA for all layers except the embedding layer. The rank of LoRA is set to 128. After selecting the learning rate from the same set as the full parameter tuning, we use 2e-5 for both AdamW and Adam-mini when LoRA is applied. The weight decay coefficient is set to 0 as recommended by LlamaFactory\footnote{\url{https://github.com/hiyouga/LLaMA-Factory}}. The rest of the hyperparameters of AdamW and Adam-mini are $\epsilon =$ 1e-8, $\beta_1 = 0.9,\ \beta_2 =0.95$. % [E:43]
\qquad {\bf ReMax.} We use 48 samples in a batch and train the model for 1 epoch. By searching the peak learning rate from \{5e-7, 1e-6, 2e-6\} based on validation reward, AdamW uses 1e-6 while Adam-mini selects 5e-7 as the peak learning rate. The weight decay coefficient is set to 0. The rest of the hyperparameters of AdamW and Adam-mini are $\epsilon =$ 1e-8, $\beta_1 = 0.9,\ \beta_2 =0.95$. % [E:45]
\paragraph{ResNet.} We use the PyTorch official implementation codebase\footnote{\url{https://github.com/pytorch/examples/blob/main/imagenet/main.py}} to train ResNet18 \citep{he2016deep} on ImageNet \citep{deng2009imagenet}. We use cosine-decay learning rate, epoch =90, $\beta_1 = 0.9, \beta_2 = 0.999, \epsilon =$1e-8. For ResNet18, we use batch size = 256, peak learning rate = 0.005. For ViT-base, we use batch size = 128, peak learning rate = 0.0001. % [E:49]
These configurations are used for both Adam-mini and AdamW. % [E:50]
\paragraph{DDPM.} We use the codebase\footnote{\url{https://github.com/lucidrains/denoising-diffusion-pytorch}} to train DDPM diffusion models \citep{ho2020denoising}. The image size is 64 and the training objective is to predict the noise as in \citep{ho2020denoising}. We use the default U-Net archiecture hyper-parameters and the dimension multiply in U-Net is (1, 2, 4, 8). We use the CelebA dataset\footnote{\url{https://cseweb.ucsd.edu/~weijian/static/datasets/celeba/}} and train the diffusion model with a learning rate $5\times 10^{-5}$ with cosine decay. The batch size is 128 and the training epoch is 50. % [E:53]
We use the official implementation\footnote{\url{https://github.com/microsoft/Swin-Transformer}} of Swin-Transformers \citep{liu2021swin} on ImageNet. All configurations as default. For both Adam-mini and AdamW, we use the default learning rate = 5e-4. % [E:57]
We use the official implementation\footnote{\url{hhttps://github.com/facebookresearch/DiT}} of DiT-XL-2 \citep{peebles2023scalable} on ImageNet. All configurations as default. For both Adam-mini and AdamW, we use the default learning rate = 1e-4. % [E:60]
For both Adam-mini and AdamW, we use the default learning rate = 2e-4. % [E:65]
We use the DGL implementation\footnote{\url{https://github.com/dmlc/dgl/tree/master/examples/pytorch/ogb/ogbn-arxiv}} of Graph Convolution Networks (GCN) \citep{kipf2016semi} and Graph Attention Networks (GAT) \citep{velickovic2017graph} for OGBN-arxiv\footnote{\url{https://ogb.stanford.edu/docs/nodeprop/}} dataset. All configurations as default. For both Adam-mini and AdamW, we use the default learning rate = 0.005 for GCN and the default learning rate = 0.002 for GAT. % [E:68]
\hline Model & LR & Batch size (\# tokens) & Steps & Tokens & Token/Params Ratio \\ % [E:100]
39M & 6e-4 & 0.13M & 7.8K & 1.02B & 26.15 \\ % [E:102]
67M & 6e-4 & 0.13M & 13.4K & 1.76B & 26.27 \\ % [E:103]
102M & 6e-4 & 0.13M & 20.4K & 2.67B & 26.17 \\ % [E:104]
162M & 6e-4 & 0.13M & 32.4K & 4.25B & 26.23 \\ % [E:105]
271M & 6e-4 & 0.13M & 54.2K & 7.10B & 26.21 \\ % [E:106]
1B & 2e-4 & 0.13M & 200K & 26.21B & 26.21 \\ % [E:107]
```

`adam_mini/appendix/additional_experiments.tex`:

```tex
We here provide more reasons why we choose $\texttt{mean}(v)$ as the blockwise learning rates. We conduct ablation studies on different choices of quantities that we can borrow from Adam, including $\texttt{2-norm}(v)$, $\texttt{1-norm}(v)$, $\texttt{max}(v)$, and $\texttt{min}(v)$. we found that all these candidates perform worse than $\texttt{mean}(v)$ in Adam-mini. % [X:59]
{\bf The complete loss curves of Llama 2-1B.} We here present the complete validation loss curve of Llama 2-1B, training on $~$20B tokens, which corresponds to the rightmost curve in the scaling law experiments in Figure \ref{fig:scaling_law} (a). We note that this is a complete pre-training run under the definition of Chinchila's law \citep{hoffmann2022training}. We find that Adam-mini's loss curves closely resemble those of AdamW. % [X:77]
Model size&39M&67M&102M&162M&271M&1B\\ % [X:104]
Total tokens& 1.02B&1.76B&2.67B&4.25B&7.10B&26.21B\\ % [X:106]
AdamW &40.795&29.319& 24.670 &20.360&17.178&12.452\\ % [X:108]
Adam-mini& {\bf 40.407}&{\bf 29.014}&{\bf 24.192}&{\bf 20.172}&{\bf 17.035}&{\bf 12.372}\\ % [X:109]
\subsection{More Discussions on the Partition Strategies of \texttt{Value}} % [X:233]
\label{appendix_value} % [X:234]
As shown in Figure \ref{fig:babygpt_hessian_plot}, the Hessian structure of \texttt{value} is less clear compared to other blocks: it shows the hint of 16 diagonal blocks (where 16 is the number of output neurons), but the pattern is not that clear. This gives rise to two potential partition strategies: (I) partition by output neuron; (II) treat as a whole. Numerically, we find that strategy (I) works well when the number of total training steps is large. This includes most of our experiments such as GPT-2 in Figure \ref{fig:gpt} (with more than 50k total steps) and the scaling law experiments of Llama models in Figure \ref{fig:scaling_law} (e.g., Llama 2-1B is trained with more than 200k total steps). On the other hand, we find that strategy (II) works better when the number of total training steps is small. This includes our Llama experiments with 10k total steps in Figure \ref{fig:tinyllama}. % [X:235]
Based on these findings, we recommend using strategy (I) when the total number of training steps is large, and using strategy (II) if otherwise. Note that strategy (II) can be used simply by adding one line of code after creating the optimizer: \texttt{optimizer.wv\_names = \{\}}. % [X:237]
In Figure \ref{fig:330M_spike}, we report some unexpected results on GPT-2-330M. When using the recommended learning rate 3e-4 by \citep{liu2023sophia}, we find that AdamW encounters loss spikes, while Adam-mini does not. The loss spike of AdamW can be mitigated by changing $\epsilon$ from 1e-8 to 1e-6. We have not fully understood the cause of the loss spike and how Adam-mini prevents it in this experiment. We are not sure whether such benefit of Adam-mini maintains on larger models. We leave more investigation as an interesting future direction. % [X:349]
```
