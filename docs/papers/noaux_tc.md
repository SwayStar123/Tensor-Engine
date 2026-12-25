# Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts
arXiv 2408.15664v1 · Wang, Chen, Pan, et al. · source: `references/papers/noaux_tc/iclr2024_conference.tex`

Anchor convention: `[N]` = `iclr2024_conference.tex:N`.

## 1. Scope

The bias update DeepSeek-V3 and later cite for MoE load balancing (`deepseek_v3.md` §3). No scaling rule.

## 2. The update

- Biases start at zero. Per training batch, after training on it: count each expert's assigned tokens $c_i$ and their
  average $\overline{c_i}$, set the load violation error $e_i=\overline{c_i}-c_i$, and update
  $b_i\leftarrow b_i+u\,\operatorname{sign}(e_i)$, $u$ the bias update rate [244-250].
- The update reads the batch already trained on, never the current sequence, which would leak future tokens [236].
- $u=0.001$ is the reported setting; $u=0.0001$ converges slowly [388, 429]. A proportional variant
  $b_i\leftarrow b_i+u\,e_i$ balances slightly better without better perplexity, so the sign rule is kept [417-418].
- Load balance is reported as $\mathrm{MaxVio}=(\max_i\mathrm{Load}_i-\overline{\mathrm{Load}})/\overline{\mathrm{Load}}$
  [336-340].
