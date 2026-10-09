# DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models
arXiv 2512.02556v1 · DeepSeek-AI · source: `references/papers/deepseek_v32/main.tex`, which inputs `sections/01-method.tex` at [main:130]

Anchor convention: `[main:N]` = `main.tex:N`; `[method:N]` = `sections/01-method.tex:N`.

## 1. Scope

The architecture relevant to this engine is DeepSeek Sparse Attention (DSA), introduced by adapting a continued-pretraining
checkpoint of DeepSeek-V3.1-Terminus [method:3-6]. The paper describes the sparse selector and its training, but gives no
width-, depth-, batch-, or duration-scaling parameterization and no optimizer rule.

## 2. Lightning indexer and selection

- The indexer score between query token $h_t$ and an earlier token $h_s$ is a weighted sum over indexer heads,
  $I_{t,s}=\sum_j w^I_{t,j}\operatorname{ReLU}((q^I_{t,j})^Tk^I_s)$ [method:10-18].
- Fine-grained selection retains the KV entries whose index scores are in `Top-k(I[t, :])`; attention consumes exactly
  those selected entries [method:21-25].
- The paper calls the indexer quadratic in sequence length, but much cheaper than MLA because it has few heads and can be
  implemented in FP8 [method:19, method:88-89].

## 3. Indexer training and gradient boundary

- A 1,000-step warm-up keeps dense attention, freezes every model parameter except the indexer, sums the main-attention
  scores over heads, normalizes that distribution, and minimizes a KL-divergence objective from it to the normalized
  indexer scores [method:53-62].
- After warm-up, the model uses sparse selection and all model parameters are optimized. The KL alignment loss is then
  restricted to the selected set [method:65-69].
- The indexer's input is detached from the computational graph: the indexer receives only its KL-loss signal, while the
  main model receives only the language-modeling-loss signal [method:70-71].

## 4. Not stated

The source does not claim that the discrete Top-k selection is differentiable, nor does it propagate the language-model
loss through that selection into the indexer. It gives no rule for compressed blocks; that is a DeepSeek-V4 extension.

## 9b. Repository audit

- `tensor_engine/primitives/keymask.py` correctly represents the paper's causal Top-k selector and a separate selector
  objective [method:21-25, method:65-71].
- `tensor_engine/primitives/stop_gradient.py` correctly attributes detached indexer features and the separate KL loss
  [method:57-71].
