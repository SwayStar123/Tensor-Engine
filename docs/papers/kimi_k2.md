# Kimi K2: Open Agentic Intelligence
arXiv 2507.20534 · Kimi Team · source: `references/papers/kimi_k2/main.tex` and its inputs at the pinned arXiv source

Anchor convention: paths and line numbers are relative to `references/papers/kimi_k2/`; `[pre:N]` means
`2-pretrain.tex:N`, `[app:N]` means `appendix.tex:N`.

## 1. Scope

- Kimi K2 is a 1.04T-total, 32B-active MoE Transformer trained on 15.5T tokens [pre:3, pre:208]. Its attention is
  MLA; it has hidden width 7168, expert hidden width 2048, 384 experts, eight active experts, and 64 attention heads
  [pre:208, pre:221-226].
- The engine-relevant contribution is MuonClip: Muon with weight decay, update-RMS matching, and post-update QK-Clip
  [pre:15, pre:110-112]. The report does not provide width-scaling exponents or a parameterization table.

## 2. Muon update

Algorithm 1 applies Newton--Schulz to the momentum matrix and multiplies the result by
$0.2\sqrt{\max(n,m)}$ to match Adam RMS, then updates
$$W_t=W_{t-1}-\eta(O_t+\lambda W_{t-1}).$$
[pre:61-70]. The report applies this loop to each matrix weight [pre:67].

## 3. QK-Clip

- For each head, $S^h_{\max}$ is the maximum signed scaled query-key dot product in the batch [pre:24-40]. QK-Clip is a
  post-update rescaling of query and key projection weights, not a change to the current forward/backward pass
  [pre:21-22, pre:44].
- The general MHA rule uses $\gamma_h=\min(1,\tau/S^h_{\max})$ and scales the two factors by
  $\gamma_h^\alpha$ and $\gamma_h^{1-\alpha}$; the stated typical value is $\alpha=0.5$ [pre:46-53].
- For MLA, only unshared components are clipped: $q^C$ and $k^C$ each receive $\sqrt{\gamma_h}$, $q^R$ receives
  $\gamma_h$, and the shared $k^R$ is unchanged [pre:53-59]. Algorithm 1 repeats precisely those three assignments
  after the Muon step [pre:72-82].
- Kimi K2 uses $\tau=100$ [pre:118]. The appendix reports that clipping was transient and per-head: during the first
  70,000 steps 12.7% of heads triggered at least once, and later every head's maximum fell below 100 [app:33-41].

## 4. Assumptions and evidence

The motivation is empirical logit growth under Muon [pre:17-18]. The appendix hypothesizes that Muon's full-rank
matrix-sign updates make singular-vector alignment, weight spectral-norm growth, and hence bilinear-logit growth more
likely [app:44-83]; it is not presented as a theorem. A 0.5B-active/3B-total comparison with $\tau=30$ found no
statistically significant downstream degradation [app:28-29].

## 5. What the source does not say

It does not derive Muon's $0.2\sqrt{\max(n,m)}$ factor (that is cited to Moonlight), state a width/depth scaling rule,
or claim that clipping is a continuously active multiplier. QK-Clip is conditional, measured from a batch, and applied
after each optimizer update [pre:44, pre:65-82].

## 9. Audit notes

### 9a. Source issues

No contradiction relevant to the engine audit was found. The prose calls QK-Clip a query/key projection-weight
rescaling [pre:22], while its MLA specialization intentionally leaves the shared rotary key unchanged [pre:53-59].

### 9b. Repository disagreements

`score_clip.py` uses the maximum absolute logit, while the report defines the maximum signed logit [pre:36-38]. This is
an engine generalization: for an all-negative batch whose magnitudes exceed the threshold, the engine clips although the
published statistic does not. Its split-factor and MLA shared-key cases are also algebraic generalizations of the two
published cases, and its repeated-clipping assumption differs from the report's transient, conditional operation.
