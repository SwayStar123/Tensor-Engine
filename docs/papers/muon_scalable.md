# Muon is Scalable for LLM Training
arXiv 2502.16982v1 · Jingyuan Liu, Jianlin Su, Xingcheng Yao, ... Xinyu Zhou, Zhilin Yang (Moonshot AI; one author at UCLA), per the second `\author` block at template.tex:98-107 (the first, `\author{Kimi Team}` at template.tex:87, is overridden) · source: references/papers/muon_scalable/template.tex (the arXiv main file: it `\input`s `1-introduction` ... `5-conclusion` at template.tex:126-130 and `6-appendix` at template.tex:135; `template.bbl`/`template.bib` are its bibliography)

Anchor convention: `[F:N]` = `[tex: F:N]` relative to `references/papers/muon_scalable/`, with F one of `1`=1-introduction.tex, `2`=2-analysis.tex, `3`=3-experiments.tex, `4`=4-discussion.tex, `5`=5-conclusion.tex, `6`=6-appendix.tex, `T`=template.tex. Equation numbers are the LaTeX counter values (first `align` has `\notag` on lines 1 and 3 so only the Newton-Schulz line is numbered there); the paper itself refers to equations only by label.
## 1. Scope and setting

- A technical report on scaling the Muon optimizer (orthogonalised momentum for matrix parameters) to LLM pretraining [1:21-25]. Contributions listed [1:27-32]: (i) analysis that weight decay is crucial for Muon's scalability, plus a per-matrix update-scale adjustment so that Muon works "out-of-the-box without hyper-parameter tuning" (reusing AdamW's learning rate and weight decay); (ii) a distributed Muon implementation with ZeRO-1-style state sharding; (iii) scaling-law comparison with a tuned AdamW baseline (Muon reaches comparable loss with about 52% of the training FLOPs, [1:32], [3:87]).
- Optimizer: Muon on matrix parameters, AdamW on non-matrix parameters ("RMSNorm, LM head, and embedding parameters", [2:73]).
- Scaling axes: model size, token count in the scaling-law study ([3:57-76], Table `tab:model-specs`) and a 3B/16B-activated/total-parameter MoE trained on 5.7T tokens (Moonlight, [3:107], [5:2]). No width/depth/batch hyperparameter-transfer theory.
- Proved vs empirical: one lemma (update RMS of an exactly orthogonalised full-rank update, Lemma `lemma:updaterms`, [2:54-57], proof [6:4-19]); everything else (weight decay, the 0.2 factor, NS step count, momentum) is empirical or a design choice.

## 2. Notation and definitions

Macros: `\ours` = Moonlight ([T:39]). `\citep` = biblatex `\parencite` ([T:38]). Theorem environment `lemma` is numbered `Lemma` ([T:67]).

- $\mathbf W_t$ weights at iteration $t$; $\eta_t$ learning rate; $\mu$ momentum; $\mathcal L_t$ objective; $\lambda$ weight decay ratio [2:7, 2:39]. $\mathbf M_t$ momentum of gradient, "set as a zero matrix when $t=0$" [2:13].
- Matrix parameter of shape $[A,B]$ [2:56]. $H$ = model hidden size [3:9].
- Newton-Schulz iterate $\mathbf X_k$, $k$ the iteration index, "$\mathbf X_N$ is the result of such process after $N$ iteration steps" [2:20]; $N$ is also the number of NS steps in the "Other Hyper-parameters" paragraph [2:86]. In Appendix `sec:appendix:scaling` $N,D,C,\eta,B$ denote model size, tokens, FLOPs, learning rate, batch size [6:49].
- $\mathrm{RMS}(\mathbf X)$: root mean square of the entries (used undefined in [3:15], [6:7-18]).
- Muon (Eq. `eq:Ot`, background) [2:7-12]:
$$\mathbf M_t=\mu\mathbf M_{t-1}+\nabla\mathcal L_t(\mathbf W_{t-1}),\qquad \mathbf O_t=\text{Newton-Schulz}(\mathbf M_t),\qquad \mathbf W_t=\mathbf W_{t-1}-\eta_t\mathbf O_t.$$
  Newton-Schulz approximately solves $(\mathbf M_t\mathbf M_t^{\mathrm T})^{-1/2}\mathbf M_t$ [2:13]. With the SVD $\mathbf U\mathbf\Sigma\mathbf V^{\mathrm T}=\mathbf M_t$: $(\mathbf M_t\mathbf M_t^{\mathrm T})^{-1/2}\mathbf M_t=\mathbf U\mathbf V^{\mathrm T}$ [2:13].
  Footnote 1 [2:13]: in practice the Nesterov-style momentum is used, feeding $\mu\mathbf M_t+\nabla\mathcal L_t(\mathbf W_{t-1})$ to Newton-Schulz instead of $\mathbf M_t$.
- Newton-Schulz iteration (Eq. `eq:iteration`) [2:16-20]: $\mathbf X_0=\mathbf M_t/\|\mathbf M_t\|_{\mathrm F}$, and
$$\mathbf X_k=a\mathbf X_{k-1}+b(\mathbf X_{k-1}\mathbf X_{k-1}^{\mathrm T})\mathbf X_{k-1}+c(\mathbf X_{k-1}\mathbf X_{k-1}^{\mathrm T})^2\mathbf X_{k-1}.$$
  Convergence requires that $f(x)=ax+bx^3+cx^5$ "has a fixed point near 1" [2:21].
- Weight-decayed Muon (Eq. `equation:weightdecay`) [2:34-37]: $\mathbf W_t=\mathbf W_{t-1}-\eta_t(\mathbf O_t+\lambda\mathbf W_{t-1})$.

## 3. Assumptions

- Lemma `lemma:updaterms` assumes a full-rank parameter and that the Muon update has the form $\mathbf U_{[:,:r]}\mathbf V_{[:r,:]}$, i.e. exact orthogonalisation (all non-zero singular values equal to 1) [6:7]. The paper says this in the proof; the main text says Newton-Schulz is approximate [2:13].
- "Adam and AdamW maintain a theoretical update RMS around 1" (footnote: actual is usually less than 1 because $\beta_1<\beta_2$ and $\epsilon>0$) [2:52]; "AdamW's update RMS is usually around 0.2 to 0.4" is an empirical observation [2:77].
- The "norm constraint" interpretation (Muon = steepest descent under spectral norm when Equation `eq:Ot` is accurately computed; Adam under a dynamically adjusted max-of-max norm) is attributed to Bernstein and Newhouse and others [2:24]; not derived here.

## 4. Rules / parameterization tables

No parameterization table. The rules the paper prescribes:

| Item | Rule | Anchor |
|---|---|---|
| Newton-Schulz coefficients | $a=3.4445$, $b=-4.7750$, $c=2.0315$ ("same setting" as Jordan's original design, chosen so the iteration converges faster for small initial singular values) | [2:21] |
| NS steps | $N=5$ (10 steps gives a more accurate orthogonalisation but no better performance) | [2:86] |
| Momentum | $\mu=0.95$ (no consistent gain from tuning), Nesterov style per footnote | [2:86], [2:13] |
| Weight decay | decoupled (AdamW-style) inside the update: $\mathbf W_t=\mathbf W_{t-1}-\eta_t(\mathbf O_t+\lambda\mathbf W_{t-1})$; $\lambda=0.1$ for all stages of the Moonlight run | [2:34-37], [3:113] |
| RMS-matched Muon update | $\mathbf W_t=\mathbf W_{t-1}-\eta_t\bigl(0.2\cdot\mathbf O_t\cdot\sqrt{\max(A,B)}+\lambda\mathbf W_{t-1}\bigr)$ for a matrix of shape $[A,B]$ | [2:79-81] |
| Update scale | each matrix's update scaled by $\sqrt{\max(A,B)}$ "to cancel the effect of Lemma"; the factor 0.2 matches AdamW's update RMS, so that Muon "can directly reuse the learning rate and weight decay tuned for AdamW" | [2:67-68], [2:77-84] |
| Jordan's original scaling | $\sqrt{\max(1,A/B)}$; equivalent to the paper's rule up to a global scale if all matrices have the same second dimension | footnote [2:68] |
| Non-matrix parameters | AdamW (RMSNorm, LM head, embedding), with the same $\eta,\lambda$ | [2:73-75] |
| RMSNorm gain | weight decay is applied to the RMSNorm $\gamma$; stated to be crucial for training stability | [6:175] |
| Hyperparameters for Muon in the scaling-law study | reused unchanged from the AdamW grid-searched optimum | [3:57] |

Ablated variants of the update scale (Section `sec:exp:rms`, [3:6-21]): (1) Baseline $\mathbf W_t=\mathbf W_{t-1}-\eta_t(0.2\cdot\mathbf O_t\cdot\sqrt H+\lambda\mathbf W_{t-1})$ [3:11]; (2) Update Norm $\mathbf W_t=\mathbf W_{t-1}-\eta_t(0.2\cdot\mathbf O_t/\mathrm{RMS}(\mathbf O_t)+\lambda\mathbf W_{t-1})$ [3:15]; (3) Adjusted LR $\mathbf W_t=\mathbf W_{t-1}-\eta_t(0.2\cdot\mathbf O_t\cdot\sqrt{\max(A,B)}+\lambda\mathbf W_{t-1})$ [3:19]. The paper chooses (3) "because it has lower cost" [3:52].

Pretraining schedule of Moonlight [3:113-118]: weight decay 0.1 all stages; auxfree bias update rate 1e-3 in stages 1-2, 0.0 in stage 3. Stage 1 (0 to 33B tokens): LR linearly increases to 4.2e-4 in 2k steps, batch 2048. Stage 2 (33B to 5.2T tokens): LR cosine-decays 4.2e-4 to 4.2e-5; batch 2048 until 200B tokens then 4096. Stage 3 (5.2T to 5.7T, cooldown): LR increases to 1e-4 in 100 steps then linearly decays to 0 over 500B tokens; batch 4096.

## 5. Theorems, lemmas, propositions, corollaries

**Lemma `lemma:updaterms`** [2:54-57]: "For a full-rank matrix parameter of shape $[A,B]$, its theoretical Muon update RMS is $\sqrt{1/\max(A,B)}$."

Proof (Appendix `sec:appendix:updaterms`, [6:6-19]). Proof idea: take orthogonal $U\in\mathbb R^{n\times n}$, $V\in\mathbb R^{m\times m}$ with $n\ge m\ge r$ and $X=U_{[:,:r]}V_{[:r,:]}$, $X_{ij}=\sum_{k=1}^rU_{ik}V_{kj}$. Then
$$\mathrm{RMS}(X)^2=\frac1{mn}\sum_{i=1}^n\sum_{j=1}^m\sum_{k=1}^rU_{ik}^2V_{kj}^2=\frac1{mn}\sum_{k=1}^r\Bigl(\sum_iU_{ik}^2\Bigr)\Bigl(\sum_jV_{kj}^2\Bigr)=\frac1{mn}\sum_{k=1}^r1=\frac r{mn}.$$
Hence $\mathrm{RMS}(X)=\sqrt{r/mn}$ and for full rank, $r=m$, $\mathrm{RMS}(X)=\sqrt{1/n}$ [6:18]. (The middle equality drops cross terms $k\ne k'$ in the square of the sum; the proof writes the squared sum as a sum of squares directly, see 9a.) The proof uses only orthonormal columns of $U$ and orthonormal rows of $V$.

No other formal statements.

## 6. Derivation logic / heuristics

1. Observation: the performance gain of Muon over AdamW diminished at larger scale with more tokens; weights and layer-output RMS "keep growing to a large scale, exceeding the high-precision range of bf16" [2:31]. Remedy: add AdamW-style decoupled weight decay (Eq. `equation:weightdecay`). Evidence: 800M-parameter model, 100B tokens (about 5x optimal), validation loss of AdamW vs vanilla Muon vs Muon with weight decay (Figure `fig_weight_decay`); vanilla Muon first converges faster, "some model weights grew too large", Muon with weight decay is best in the over-train regime [2:39].
2. Lemma: Muon's update RMS depends on the shape, $\sqrt{1/\max(A,B)}$; the paper says monitored update RMS during training is "typically close to the theoretical value" [2:59]. Consequences listed [2:61-65]: large $\max(A,B)$ (dense MLP) gives too-small updates and limits capacity; small $\max(A,B)$ (each KV head in GQA or MLA treated as a separate parameter) gives too-large updates and instability.
3. Fix: scale each matrix's update by $\sqrt{\max(A,B)}$ [2:67-68].
4. AdamW matching: shared $\eta,\lambda$ between Muon and AdamW parameter groups requires comparable update RMS; AdamW's empirical RMS is 0.2-0.4, so Muon's update RMS is set to 0.2 by the factor $0.2\sqrt{\max(A,B)}$ [2:73-81]. Validated empirically with Table `tab:muonrms` (Muon update RMS in $\{0.05,0.1,0.2,0.4,0.8\}$ at 2k steps) [6:23].
5. Distributed Muon (Section `sec:analysis:distrib`, [2:88-142]): ZeRO-1 shards optimizer state; Muon needs the full gradient matrix, so adds a DP gather and a full Newton-Schulz on the gathered matrix, then discards all but the local partition. Memory: one momentum buffer vs two for AdamW. Communication: $(1,1.25]$ of distributed AdamW; the upper bound is computed as 4 (fp32 $G$ reduce-scatter) + 2 (bf16 Muon gather) + 4 (fp32 $P$ all-gather) against 4+4 for AdamW [2:135]; an extra bf16 TP gather if TP is enabled. Latency: optimizer overhead about 1-3% of forward-backward time [2:137].

Algorithm `alg:distribmuon` (Distributed Muon) [2:106-126], in order: input full gradients $\mathbf G$, DP-partitioned momentum $\mathbf m$, DP-partitioned parameters $\mathbf p$, momentum $\mu$. (1) $\mathbf g=\text{reduce\_scatter}(\mathbf G,\text{dp\_group})$; (2) $\mathbf g'=\text{update\_with\_momentum}(\mathbf g,\mathbf m,\mu)$; (3) [blue] $\mathbf G=\text{gather}(\mathbf g',\text{dp\_group})$; (4) [blue] $\mathbf U=\text{Newton-Schulz}(\mathbf G)$; (5) [blue] discard the rest of $\mathbf U$, keep the local partition $\mathbf u$; $\mathbf p'=\text{apply\_update}(\mathbf p,\mathbf u)$; (6) $\mathbf P=\text{all\_gather}(\mathbf p',\text{dp\_group})$; return $\sqrt{\mathbf u^2.\texttt{mean}()}$ (update RMS for logging).

## 7. Empirical claims

- **Table `tab:muon-params-rms`** (Controlling Muon's update RMS) [3:28-42]. Setup: 800M-model setup of Section `sec:exp:moonscalinglaw` with the SwiGLU MLP replaced by a standard 2-layer MLP, so MLP matrices are $[H,4H]$ instead of $[H,2.6H]$; query matrix $[H,H]$; evaluated after 4B tokens of a 20B-token schedule [3:25]. Columns: Method | Training loss | Validation loss | query weight RMS | MLP weight RMS.

| Method | Train loss | Val loss | query weight RMS | MLP weight RMS |
|---|---|---|---|---|
| Baseline | 2.734 | 2.812 | 3.586e-2 | 2.52e-2 |
| Update Norm | 2.72 (bold) | 2.789 (bold) | 4.918e-2 | 5.01e-2 |
| Adjusted LR | 2.721 | 2.789 (bold) | 3.496e-2 | 4.89e-2 |

  Claims [3:44-50]: Update Norm and Adjusted LR both beat Baseline; for the $[H,4H]$ MLP both get roughly double the weight RMS of Baseline, "reasonable as $\sqrt{\max(H,4H)}/\sqrt H=2$"; for the $[H,H]$ query matrix Adjusted LR does not change the scale (factor $\sqrt{\max(H,H)}/\sqrt H=1$) so its weight RMS is similar to Baseline while Update Norm has a larger weight RMS similar to its MLP.
- **Table `tab:model-specs`** (scaling-law models, AdamW grid-searched hyperparameters reused for Muon) [3:59-76]: columns # Params w/o embedding | Head | Layer | Hidden | Tokens | LR | Batch size* (*examples of 8K context).

| Params | Head | Layer | Hidden | Tokens | LR | Batch |
|---|---|---|---|---|---|---|
| 399M | 12 | 12 | 1536 | 8.92B | 9.503e-4 | 96 |
| 545M | 14 | 14 | 1792 | 14.04B | 9.143e-4 | 128 |
| 822M | 16 | 16 | 2048 | 20.76B | 8.825e-4 | 160 |
| 1.1B | 18 | 18 | 2304 | 28.54B | 8.561e-4 | 192 |
| 1.5B | 20 | 20 | 2560 | 38.91B | 8.305e-4 | 256 |

  Llama-architecture dense models [3:57]. Muon needs about 52% of AdamW's FLOPs under compute-optimal training [3:87].
- **Table `tab:fit`** (fitted scaling laws, LM loss at seqlen 8K) [3:90-101]: Muon $2.506\times C^{-0.052}$; AdamW $2.608\times C^{-0.054}$.
- **Table `tab:1.33Tresults`** (about 1.2T tokens; DSV3-Small 1.33T tokens AdamW, Moonlight-A@1.2T AdamW, Moonlight@1.2T Muon; 2.24B activated / 15.29B total, excluding embeddings) [3:143-178]. Rows (DSV3-Small / Moonlight-A / Moonlight): MMLU 53.3 / 60.2 / 60.4; MMLU-pro - / 26.8 / 28.1; BBH 41.4 / 45.3 / 43.2; TriviaQA - / 57.4 / 58.1; HumanEval 26.8 / 29.3 / 37.2; MBPP 36.8 / 49.2 / 52.9; GSM8K 31.4 / 43.8 / 45.0; MATH 10.7 / 16.1 / 19.8; CMath - / 57.8 / 60.2; C-Eval - / 57.2 / 59.9; CMMLU - / 58.2 / 58.8. These are intermediate 1.2T checkpoints before LR decay to minimum and before cooldown [3:141].
- **Table `tab:5.7Tresults_full`** (Llama3.2-3B 9T AdamW / Qwen2.5-3B 18T unknown optimizer / DSV2-Lite 5.7T AdamW / Moonlight 5.7T Muon; activated params 2.81B / 2.77B / 2.24B / 2.24B, total 2.81B / 2.77B / 15.29B / 15.29B) [3:189-224]: MMLU 54.7 / 65.6 / 58.3 / 70.0; MMLU-pro 25.0 / 34.6 / 25.5 / 42.4; BBH 46.8 / 56.3 / 44.1 / 65.2; TriviaQA 59.6 / 51.1 / 65.1 / 66.3; HumanEval 28.0 / 42.1 / 29.9 / 48.1; MBPP 48.7 / 57.1 / 43.2 / 63.8; GSM8K 34.0 / 79.1 / 41.1 / 77.4; MATH 8.5 / 42.6 / 17.1 / 45.3; CMath - / 80.0 / 58.4 / 81.1; C-Eval - / 75.0 / 60.3 / 77.2; CMMLU - / 75.0 / 64.3 / 78.2.
- SVD entropy [3:233-239]: $H(\sigma)=-\frac1{\log n}\sum_{i=1}^n\frac{\sigma_i^2}{\sum_j\sigma_j^2}\log\frac{\sigma_i^2}{\sum_j\sigma_j^2}$; claim: across all checkpoints and weight groups the SVD entropy of Muon is higher than AdamW (largest gap for MoE router weights), and for over 90% of weight matrices [3:237-239]; singular-value distributions flatter for Muon [6:230].
- SFT [3:245-297]: pretrain/SFT optimizer interchangeability (Moonlight-1.2T, 2 epochs of tulu-3-sft-mixture, 4k sequences, linear decay from $5\times10^{-5}$ to 0): Muon-pretrained + Muon-SFT best (MMLU 55.7, HumanEval 57.3, MBPP 55.6, GSM8K 68.0); AdamW-pretrained + Muon-SFT 55.3 / 53.7 / 55.5 / 62.1; Muon-pretrained + AdamW-SFT 50.2 / 52.4 / 55.2 / 64.9; AdamW + AdamW 52.0 / 53.1 / 55.2 / 64.6 [3:252-272]. Qwen2.5-7B SFT (8k packing, cosine from $2\times10^{-5}$ to $2\times10^{-6}$): Adam-SFT vs Muon-SFT: MMLU 71.4 / 70.8, HumanEval 79.3 / 77.4, MBPP 71.9 / 71.6, GSM8K 89.8 / 85.8 [3:278-295]. Claim: Muon in SFT on an AdamW-pretrained model gives no clear advantage; best to use Muon in pretraining [3:248, 3:278].
- **Table `tab:muonrms`** (Muon update RMS sweep, 2k steps, about 2B tokens) [6:26-42]: columns AdamW | 0.05 | 0.1 | 0.2 | 0.4 | 0.8 (Muon with controlled update RMS except the first column).

| | AdamW | 0.05 | 0.1 | 0.2 | 0.4 | 0.8 |
|---|---|---|---|---|---|---|
| Train loss | 3.512 | 3.355 | 3.239 | 3.198 (bold) | 3.199 | 3.386 |
| Val loss | 3.679 | 3.503 | 3.374 | 3.325 | 3.314 (bold) | 3.543 |
| AttnQ weight RMS | 1.01e-2 | 5.74e-3 | 8.44e-3 | 1.57e-2 | 2.95e-2 | 7.23e-2 |
| MLP weight RMS | 1.25e-2 | 8.01e-3 | 1.27e-2 | 2.35e-2 | 4.51e-2 | 8.73e-2 |

  Claim [6:23]: 0.2 and 0.4 perform similarly and much better than the others; the paper chose 0.2.
- **Table `tab:dense_scaling_param`** (empirical AdamW compute-optimal fits, FLOPs $C$) [6:50-62; caption 6:53]: $N(C)=0.0483359\,C^{0.5112684}$; $D(C)=3.4480927\,C^{0.4887316}$; $\eta(C)=0.0127339\,C^{-0.0574752}$; $B(C)=0.0065202\,C^{0.4137915}$.
- Training stability [6:168-175]: no loss or grad-norm spikes; maximum attention logit exceeded 100 in specific layers early in training (AdamW "healthier" on this metric); the proportion of logits above 100 stays about $10^{-4}$ and the maximum decreases later.
- Table `tab:larger_compute` (Moonlight vs LLaMA3.1-8B, Gemma2-9B, Qwen2.5-7B) [6:184-216] and the comparison figures are benchmark numbers not transcribed here.
- Architecture modifications vs DeepSeek-V3-Small [6:81-87]: no MTP; aux-free bias update $b_i=b_i+u\times(\mathrm{sign}(e_i)-\mathrm{sign}(e).\mathrm{mean}())$ (original: $b_i=b_i+u\times\mathrm{sign}(e_i)$); gate scaling factor 2.446 (DeepSeek-V3 uses 2.5, DeepSeek-V2-Lite none) "to control a similar output rms like dense models".

## 8. Reference code pointers

- Jordan's original Muon and blog (`jordan2024muon`); the weight-decay commit URL is given at [2:31] footnote (github.com/KellerJordan/Muon, commit e0ffefd...). The paper says it will release a Megatron-LM pull request for Distributed Muon [2:142] and releases Moonlight with "our implementation and intermediate training checkpoints" [1:38]; no repo URL is in the TeX body.
- Code in the paper (Figure `fig:gate_scaling_code`, [6:107-141]), exact:

```python
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def calc_gate_scaling_factor(num_experts: int, topk: int, iter_times: int):
    """Calculate the gate scaling factor for MoE.

    Args:
        num_experts (int): The number of experts.
        topk (int): The number of experts to select.
        iter_timers (int): The number of iterations.

    Returns:
        float: The gate scaling factor.
    """
    factors = []
    for _ in range(iter_times):

        # mock gaussian logits
        logits = np.random.randn(num_experts)
        # select topk logits
        p = np.sort(sigmoid(logits))[::-1]
        p = p[:topk]
        # renormalize
        p = p / p.sum()
        # calculate the scaling factor
        factors.append( 1/ (p**2).sum()**0.5)
    return np.mean(factors)
```
- Algorithm `alg:distribmuon`: see Section 6. No Newton-Schulz code listing in the paper.

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

- VERIFIED (internal): "Adjusted LR" is described as scaling "its learning rate by a factor of $0.2\cdot\sqrt{\max(A,B)}$" [3:17], but the displayed equation [3:19] multiplies only $\mathbf O_t$ by that factor and leaves $\lambda\mathbf W_{t-1}$ inside $\eta_t(\cdot)$ unscaled. These differ (a true LR scaling would also scale the decay term), and the main-text rule [2:80] has the same form as [3:19].
- VERIFIED (internal): the lemma states RMS $\sqrt{1/\max(A,B)}$ for "a full-rank matrix" [2:56], but the proof [6:18] derives $\sqrt{1/n}$ with $n\ge m$ and $r=m$, i.e. "full-rank" must mean rank $\min(A,B)$ and the update must be exactly $UV^{\mathrm T}$. For a rank-deficient matrix the proof gives $\sqrt{r/(mn)}$ instead.
- SUSPECTED: the lemma is about exact orthogonalisation but the Newton-Schulz coefficients used ($a=3.4445,b=-4.7750,c=2.0315$ [2:21]) are chosen so the iteration converges quickly to a neighbourhood of 1, not exactly 1 (the paper says "fixed point near 1" [2:21] and "approximately" [2:13]); the paper's 0.2 rule therefore uses the exact-orthogonalisation RMS, and the actual update RMS of the shipped NS iteration differs from $1/\sqrt{\max(A,B)}$ by a factor. The paper only reports that measured RMS is "typically close" [2:59].
- Gap in the proof (not an error in the result): the first line of the RMS computation [6:12] keeps only the terms $U_{ik}^2V_{kj}^2$ of $(\sum_kU_{ik}V_{kj})^2$ and drops the cross terms $k\ne k'$ without comment. The equality is correct after summing over $i,j$, because the cross terms equal $\sum_{k\ne k'}(\sum_iU_{ik}U_{ik'})(\sum_jV_{kj}V_{k'j})=0$ by orthonormality, but the proof does not say so.
- Notation clash: $N$ is the number of Newton-Schulz steps ($\mathbf X_N$, [2:20]; "$N=5$", [2:86]) and also the model size in [6:49].
- Table `tab:muon-params-rms`: Update Norm training loss reported as 2.72 (three digits) next to 2.734/2.721, likely 2.720 [3:38].

### 9b. Discrepancies with our files

- `docs/research/frontier_kimi_k3.md:112` cites "[MS] Eq. 4, Lemma 1" for the RMS-matching step `W <- W - eta (0.2 * sqrt(max(A,B)) * NS(M) + lambda W)` and states "every matrix has update RMS ~ 0.2 = AdamW's typical RMS". The rule matches [2:79-81] (the paper's fourth numbered display; `\notag` on the first display's other lines at [2:9, 2:11] makes the counting consistent). No mismatch. The note's claim that the paper's lemma gives RMS $1/\sqrt{\max(A,B)}$ matches [2:56].
- `docs/research/preconditioned_transfer.md:134` writes "Muon-Kimi (0.2·√max(d_in,d_out) RMS matching)"; matches the paper's rule. The note's claim that it fails to transfer is another paper's (precond_transfer) finding and is not in this paper.
- `tests/references.py` records the hidden-matrix factor as `MOONLIGHT_MUON` ($n^{1/2}$ at fixed $\eta$), a `KNOWN_DISAGREEMENTS` entry against the engine's $n^0$: the rule matches AdamW's update RMS at one shared $\eta$ and claims no width transfer. Note also that this paper's $0.2\sqrt{\max(A,B)}$ rule differs from the spectral rule $\sqrt{\text{fan\_out}/\text{fan\_in}}$ in `tests/references.py:87-91` for non-square matrices (the paper's factor depends on $\max(A,B)$, not on the ratio).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`muon_scalable/2-analysis.tex`:

```tex
\mathbf{W}_t = \mathbf{W}_{t-1} - \eta_t (0.2\cdot\mathbf{O}_t\cdot\sqrt{\max(A,B)} + \lambda \mathbf{W}_{t-1}) % [2:80]
```

`muon_scalable/2-analysis.tex`:

```tex
propose to scale the Muon update for each matrix by its $\sqrt{\max(A, B)}$ to cancel the effect of Lemma~\ref{lemma:updaterms} \footnote{\cite{jordan2024muon}'s original implementation scales the updates by $\sqrt{\max(1, A/B)}$, which is equivalent to our proposal (up to a global scale) if all matrices have the same second dimension; \cite{pethick2025trainingdeeplearningmodels} and \cite{JiachengX} discussed a similar issue on update scaling factors concurrently to our work. } . % [2:68]
```
