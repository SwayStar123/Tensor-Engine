# Efficient Streaming Language Models with Attention Sinks
arXiv 2309.17453v4 · Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis · source: `references/papers/streamingllm/main.tex` (top-level file; inputs under `text/` and `figtab/`)

Anchor convention: `[method:N]` = `text/3_method.tex:N`; `[experiment:N]` = `text/4_experiment.tex:N`; `[appendix:N]` = `text/6_appendix.tex:N`; `[table:N]` = `figtab/pretrain_fix.tex:N`. All paths are relative to `references/papers/streamingllm/`.

## 1. Scope and setting

- StreamingLLM is an inference framework for decoder-only autoregressive language models: it retains a few initial-token KVs together with a rolling cache of recent-token KVs [method:32-34]. It requires relative positional encoding such as RoPE or ALiBi [method:34].
- The paper evaluates Llama-2, MPT, Pythia and Falcon and defaults to four retained initial tokens [experiment:3]. It separately pre-trains 160M-parameter models to study dedicated sink tokens [experiment:12].

## 2. Definitions

- An **attention sink** is an initial token to which a model assigns disproportionately high attention despite little semantic relevance [method:23-27]. In the deployed StreamingLLM method these are ordinary initial-token KV entries retained in the cache [method:32-34].
- The proposed **Sink Token** is a learnable placeholder token prepended to every training sample, not a learned scalar logit [method:29, method:40-52].
- **Zero Sink** replaces ordinary softmax by
  $$\operatorname{SoftMax}_1(x)_i=\frac{e^{x_i}}{1+\sum_{j=1}^N e^{x_j}},$$
  equivalent to prepending an all-zero key/value token [method:44-50]. Thus it is the fixed-zero-logit, discarded-zero-value special case of a denominator-only sink slot; its sink value is not learned.

## 3. Assumptions and explanation

- The paper argues that ordinary softmax forces attention weights over contextual tokens to sum to one, so unwanted attention must be allocated somewhere [method:25]. Initial tokens are visible to the most later tokens and can therefore be trained most readily as sinks [method:27]. These are explanations, not theorems.

## 4. Rules / architecture

- For an already-trained model, retain four initial-token KVs plus the most recent-token KVs; no model fine-tuning is required [method:32-34].
- For future pre-training, the paper recommends prepending one learnable sink token to every sample [method:40-52]. It compares vanilla attention, fixed Zero Sink, and a learnable placeholder Sink Token [method:44-52].
- Zero Sink helped only partly, whereas the learned placeholder token plus recent tokens stabilized streaming perplexity [method:52, table:6-15].

## 5. Theorems

None. The source has no theorem, lemma, proposition or corollary environment.

## 6. Empirical results

- Removing the initial KVs removes a substantial part of the softmax denominator and sharply changes attention [method:12-16]. Four initial tokens recover performance better than one or two [method:29, experiment:37].
- A model pre-trained with the placeholder sink token had similar convergence and benchmark performance to the vanilla model [experiment:12-16].

## 7. Limits

- The paper does not propose a learned per-head denominator bias. Its learnable object is a token; its denominator-only variant has the constant `1`, i.e. a fixed zero logit [method:44-52].
- No width, depth, batch, duration, initialization or optimizer scaling rule is given.

## 8. Source map

- Method and sink definitions: `text/3_method.tex:5-52`.
- Pre-training experiment: `text/4_experiment.tex:11-24`.
- Zero-vs-learnable-sink results: `figtab/pretrain_fix.tex:6-15`.
- Further discussion and ablations: `text/6_appendix.tex:21-23,41-60`.

## 9. Audit notes

### 9a. Paper issues

- The phrase “learnable sink” can denote the placeholder token, but the paper explicitly distinguishes that token from Zero Sink, whose denominator contribution is fixed at one [method:44-52].

### 9b. Discrepancies with our files

- `tensor_engine/primitives/sink_softmax.py` and `tensor_engine/claims/compression.py` formerly described their learned denominator logit as “StreamingLLM's sink.” That was too strong: the engine primitive generalizes only the paper's fixed Zero Sink formula; StreamingLLM itself normally retains ordinary initial-token KVs, and its trained variant learns a placeholder token rather than a scalar denominator bias [method:32-52].
