# DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence
arXiv 2606.19348v1 · DeepSeek-AI · source: `references/papers/deepseek_v4/main.tex`

Anchor convention: `[N]` = `main.tex:N`.

## 1. Scope

DeepSeek-V4 is an MoE Transformer with manifold-constrained Hyper-Connections (mHC), interleaved Compressed Sparse
Attention (CSA) and Heavily Compressed Attention (HCA), and a mixture of Muon and AdamW optimization [288-310, 365-372,
568-577]. It is an architecture and systems report, not a scaling-parameterization paper.

## 2. mHC residual mixing

- Hyper-Connections expand the residual stream to $X_l\in\mathbb R^{n_{hc}\times d}$ and update it as
  $X_{l+1}=B_lX_l+C_l\mathcal F_l(A_lX_l)$ [312-323].
- mHC constrains $B_l$ to the Birkhoff polytope: it is nonnegative with every row and column summing to one [326-332].
  $A_l$ and $C_l$ are bounded and nonnegative [333].
- Each raw map is a gated dynamic projection plus an ungated learned static bias: “decomposed into a dynamic
  (input-dependent) component and a static (input-independent) component” [335-347]. The gate is “initialized to small
  values” [347]. The constrained read/write maps are
  $A_l=\sigma(\tilde A_l)$ and $C_l=2\sigma(\tilde C_l)$ [349-355].
- $B_l$ is obtained by exponentiating $\tilde B_l$, then “iteratively performs column and row normalization” for 20 iterations
  [356-363]. The report identifies the constrained matrix with the 20th iterate, although its doubly stochastic wording
  describes the converged limit; it does not resolve this finite-versus-limit ambiguity.

## 3. Compressed attention

- CSA compresses every $m$ tokens to one entry, then uses the DSA indexer to retain Top-k compressed entries. HCA uses a
  much larger compression ratio and no sparse selector [365-371, 409-426, 461-479]. Both add recent uncompressed sliding-
  window entries [515-521].
- A CSA entry softmax-pools two adjacent $m$-token blocks, with the preceding half overlapping the preceding compressed
  entry; the first preceding half is masked with $-\infty$ weights and zero values [389-407]. HCA pools one non-overlapping
  $m'$-token block [465-479].
- Core attention is MQA: every selected compressed entry is both its shared key and value [429-440].
- Each attention head has a learned sink logit whose exponential is added only to the softmax denominator, so the returned
  attention weights may sum to less than one [523-531].

## 4. Routing

V4 changes its MoE affinity activation from sigmoid to $\sqrt{\operatorname{softplus}(x)}$ [290-299]. The report does not
give an asymptotic scaling rule for this activation.

Load balancing is DeepSeek-V3's auxiliary-loss-free strategy plus a slight sequence-wise balance loss [296]
(`deepseek_v3.md` §3-4): bias update speed 0.001 and balance loss weight 0.0001, for V4-Flash [971-972] and V4-Pro
[983-984].

## 5. Optimizer

- The report's Muon algorithm forms Nesterov momentum, approximately orthogonalizes it with hybrid Newton--Schulz,
  multiplies the result by $\gamma\sqrt{\max(n,m)}$, and applies decoupled weight decay [546-565].
- Embeddings, prediction head, mHC static biases and gates, and RMSNorm weights use AdamW; all other modules use Muon
  [568-576]. The report uses $\gamma=0.18$ [959-964].
- Query/KV head RMSNorm is used to prevent exploding logits, and V4 explicitly does not use QK-Clip [591-593].

## 6. Configuration facts used by replicas

Flash's first two layers use only sliding-window attention, whereas Pro's first two use HCA. CSA uses $m=4$, 64 indexer
heads of dimension 128, and HCA uses $m'=128$; the local window is 128; $n_{hc}=4$ and mHC uses 20 Sinkhorn iterations
[929-940, 943-956].

## 7. Not stated

The report gives no width/depth scaling exponents, parameter initialization, or general claim that every matrix should use
Muon. The optimizer assignment above is model-specific data, not an engine rule.

## 9b. Repository audit

The primitive descriptions for overlapping/non-overlapping pooling, causal Top-k selection, learned sink logits, mHC
mixing, $\sqrt{\operatorname{softplus}}$ routing, and RMS-matched Muon agree with the cited passages above.
