# DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression
arXiv 2609.19969v1 · DeepSeek-AI · source: `references/papers/deepseek_v41_flash/main.tex`

Anchor convention: `[N]` = `main.tex:N`.

## 1. Scope

DeepSeek-V4.1-Flash is a multimodal MoE Transformer with a 20-layer causal encoder and 20-layer decoder, CSA2 compressed
attention, Single-Pass mHC, Engram, and a mixed AdamW/Muon/Sinkhorn-balanced optimizer [211-224, 331-345, 367-391].
It is an architecture report, not a scaling-parameterization paper.

## 2. Cross-depth reads and CSA2

- Decoder global KV is projected from the final encoder state, while each layer's local sliding-window KV remains derived
  from that layer's own hidden state [224-248].
- CSA2 removes CSA's adjacent-block overlap and positional bias. It obtains indexer K by projecting main KV rather than by
  a separate compression path [262-269]. A ratio of one is the uncompressed case [269].
- Full mode computes main KV, indexer Q/K, and fresh Top-k indices. Reindex reuses main KV and indexer K but recomputes
  indexer Q and Top-k. Reuse reuses main KV and the latest Top-k indices and computes no index scores [273-285].
- Every mode still computes its own main query and sliding-window KV [276]. Thus cross-layer reads apply to the named
  global quantities, not to every activation in the layer.

## 3. Single-Pass mHC

V4.1 shifts the input mixer by one block:
$X_{l+1}=B_lX_l+C_l\mathcal F_l(A_{l-1}X_l)$, while $(A_l,B_l,C_l)=\mathcal H(X_l)$ [320-336]. The shift is used for
deployment; pre-training retains the existing multi-kernel mHC implementation [338-341].

## 4. Optimizer assignment and updates

- AdamW is retained for normalization weights and non-matrix parameters. Linear-transform matrices use Muon, with Query
  and Key matrices split by head before Muon. Muon has decoupled weight decay and Nesterov momentum [370-386].
- Engram tables, token embeddings, and the prediction head instead use Nesterov momentum followed by alternating row/column
  L2 normalization. After an odd number of steps the update is multiplied by $\sqrt n$, giving approximately unit RMS to
  rows and columns, then multiplied by a learning-rate correction $\gamma$ [377-380, 389-430]. This update has no weight
  decay [383-386].
- The near-zero-row mask uses a threshold relative to the mean row norm, and every normalization denominator includes a
  numerical $\epsilon$ [398-415]. These are part of the published algorithm and must not be silently omitted by a literal
  implementation.

## 4b. MoE load balancing

- Auxiliary-loss-free balancing (`deepseek_v3.md` §3, `noaux_tc.md`) with separate per-expert biases for text and image
  tokens: a token is routed with its modality's biases, the unbiased scores still weight the selected experts, and
  after each training step each set is updated from its own expert loads [236].
- Bias update speed 0.001 for both modalities; a sequence-level balance loss of weight 0.0001 is kept [606].

## 5. Not stated

The paper gives no general width/depth scaling rule. Its optimizer choices are assignments for this model, not claims that
architecture names or parameter names should determine optimizer behavior in other models.

## 9b. Repository audit

- The repository's cross-depth-read abstraction matches final-encoder global KV and CSA2 reuse [224-285].
- The repository's balanced-update transform captures the alternating normalization and unit-RMS conversion [398-430].
  It is an asymptotic transform, not a claim to reproduce the algorithm's finite epsilon and near-zero-row mask.
