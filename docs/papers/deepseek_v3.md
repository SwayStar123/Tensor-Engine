# DeepSeek-V3 Technical Report
arXiv 2412.19437v2 · DeepSeek-AI · source: `references/papers/deepseek_v3/main.tex`

Anchor convention: `[N]` = `main.tex:N`.

## 1. Scope

Read here only for DeepSeekMoE's routing and its load balancing, which DeepSeek-V4 and V4.1 keep by reference
(`deepseek_v4.md` §4, `deepseek_v41_flash.md`). No width-, depth-, batch- or duration-scaling rule.

## 2. Routing

- Affinity $s_{i,t}=\operatorname{Sigmoid}(u_t^Te_i)$; the $K_r$ largest of the $N_r$ routed experts are selected and
  their affinities normalised over the selected set give the gates $g_{i,t}$ [340-357].

## 3. Auxiliary-loss-free load balancing

- A per-expert bias $b_i$ is added to the affinity for the top-$K_r$ selection only; the gate still uses the unbiased
  $s_{i,t}$ [363-371].
- The load is monitored over the whole batch of each training step. At the end of each step $b_i$ decreases by
  $\gamma$ (the bias update speed) for an overloaded expert and increases by $\gamma$ for an underloaded one [372-373].
  The report does not define overloaded; it cites the strategy's paper (`noaux_tc.md`: load against the mean load).
- $\gamma=0.001$ for the first 14.3T tokens and $0.0$ for the last 500B [740].

## 4. Sequence-wise balance loss

- $\mathcal L_{\mathrm{Bal}}=\alpha\sum_{i=1}^{N_r}f_iP_i$ with
  $f_i=\frac{N_r}{K_rT}\sum_{t=1}^{T}\mathbb 1\big(s_{i,t}\in\operatorname{Topk}(\{s_{j,t}\},K_r)\big)$,
  $s'_{i,t}=s_{i,t}/\sum_{j=1}^{N_r}s_{j,t}$ and $P_i=\frac1T\sum_{t=1}^{T}s'_{i,t}$; $T$ is the number of tokens in
  a sequence [377-387]. The indicator is written on the unbiased affinities.
- $\alpha=0.0001$ [741]. The report gives no reduction over the sequences of a batch.
- Its discussion separates the bias update's batch-wise balance from this loss's sequence-wise one [915-916].
