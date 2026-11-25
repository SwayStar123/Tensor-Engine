# Attention Residuals
arXiv 2603.15031 · source: `references/papers/attnres/main.tex` and its inputs at the pinned arXiv source

Anchor convention: paths are relative to `references/papers/attnres/`; `[ar:N]` means `3-attnres.tex:N`, `[exp:N]`
means `5-exp.tex:N`, and `[infra:N]` means `4-infra.tex:N`.

## 1. Definition

Full AttnRes replaces accumulation over depth by softmax retrieval. Layer $l$ has a learned, input-independent
pseudo-query $q_l=w_l\in\mathbb R^d$; source keys equal source values, with the embedding as source zero and previous
layer outputs thereafter [ar:18-34]:
$$\alpha_{i\to l}=\frac{\exp(w_l^T\operatorname{RMSNorm}(v_i))}
 {\sum_{j<l}\exp(w_l^T\operatorname{RMSNorm}(v_j))},\qquad
h_l=\sum_{i<l}\alpha_{i\to l}v_i.$$
RMSNorm is applied to keys, not values, to prevent source magnitude from controlling the weights [ar:30].

“We initialize the pseudo-queries to zero,” so the initial weights are exactly uniform and the initial read is an
equal-weight average [exp:5-8]. The paper adds one RMSNorm and one $d$-vector per layer [exp:8].

## 2. Block AttnRes

- Divide $L$ layers into $N$ blocks of $S=L/N$ layers (with a partial final block when needed), and sum layer outputs
  within each block: $b_n=\sum_{j\in B_n}f_j(h_j)$ [ar:50-59].
- Set $b_0=h_1$, the token embedding. The first layer in block $n$ reads completed sources
  $[b_0,\ldots,b_{n-1}]$; later layers additionally read the current partial sum $b_n^{i-1}$ [ar:62-73]. The final
  output read aggregates all $N$ block representations [ar:73].
- $N=L$ recovers Full AttnRes. The paper says $N=1$ reduces to a standard residual connection with the embedding
  isolated [ar:77-80]. Empirically, $N\approx8$ recovers most of the benefit [ar:80].

## 3. Cost and implementation

Full AttnRes has $O(L^2d)$ arithmetic and retains $O(Ld)$ states [ar:40-46]. Block AttnRes reduces retained states and
cross-stage communication to $O(Nd)$ [ar:50]. Its two-phase exact implementation batches inter-block queries, computes
the changing intra-block source sequentially, and merges their softmax statistics online [infra:69-103].

## 4. Scope of claims

The paper specifies an architecture and reports scaling experiments; it gives no width/depth parameterization, optimizer
scaling rule, or theorem about gradient exponents. In particular, uniform initialization follows exactly from zero
pseudo-queries, while any claimed learning-rate exponent for those vectors is an engine derivation, not a paper rule.

## 9. Audit notes

### 9a. Source issues

The complexity statements use different quantities: Block AttnRes first says memory/communication fall from $O(Ld)$
to $O(Nd)$ [ar:50], then says computation falls “from $O(L^2)$ to $O(N^2)$” [ar:77]. **Internal inconsistency (the paper's §7 has the right count):**
each of the $L=SN$ layers has its own query over up to $N$ block sources [ar:65-73], so retrieval costs
$O(SN^2d)=O(LNd)$, not generally $O(N^2d)$; the related-work section states $O(L^2)$ to $O(LN)$ (`7-related.tex:28`).
$O(N^2)$ holds only per block-boundary query set. (Audit attnres-9a-1, arXiv 2603.15031v1.)

### 9b. Repository disagreements

None found in the checked architectural attributions. The engine's `depth_read` representation matches the equations:
RMS-normalized keys, raw values, zero pseudo-query, completed blocks plus a partial current block, and a final read.
