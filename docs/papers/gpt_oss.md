# gpt-oss-120b & gpt-oss-20b Model Card
arXiv 2508.10925v1 · OpenAI · source: `references/papers/gpt_oss/main.tex` (the top-level model-card TeX)

Anchor convention: `[tex:N]` = `main.tex:N`, relative to `references/papers/gpt_oss/`.

## 1. Scope and setting

- The report describes two decoder-only open-weight reasoning models, gpt-oss-120b and gpt-oss-20b [tex:186-207]. Both use a 2880-dimensional residual stream with pre-normalization by RMSNorm [tex:236-239].

## 2. Architecture definitions

- Each MoE block has 128 experts (120b) or 32 experts (20b), selects top 4, and softmax-weights only the selected experts [tex:246].
- Attention alternates banded-window and dense layers; the window width is 128. Every layer has 64 query heads of dimension 64 and 8 GQA key-value heads, applies RoPE, and extends dense-layer context to 131,072 with YaRN [tex:248].
- “Each attention head has a learned bias in the denominator of the softmax,” allowing the head to pay no attention to any token [tex:249]. This directly supports a learned per-head denominator-only sink slot. The report does not print an equation or state its initialization.

## 3. Assumptions

None stated for the learned attention bias. The report describes the implemented architecture rather than deriving it.

## 4. Training and optimization

- Pre-training uses trillions of text tokens on H100 GPUs; the 120b run required 2.1 million H100-hours and the 20b run almost ten times fewer [tex:260-265].
- MoE weights are post-trained to MXFP4, 4.25 bits per parameter [tex:233].
- No optimizer hyperparameters or width/depth/batch/duration transfer rules are reported.

## 5. Theorems

None. The source has no theorem, lemma, proposition or corollary environment.

## 6. Source map

- Model sizes: `main.tex:186-229`.
- Quantization: `main.tex:231-233`.
- Architecture, including the attention sink: `main.tex:235-249`.
- Pre-training: `main.tex:256-265`.

## 7. Audit notes

### 7a. Report limits

- The report specifies one learned denominator bias per attention head but gives neither its exact formula nor its initialization [tex:249]. Treating it as an additional softmax logit is the shortest mathematical reading of “bias in the denominator”; details beyond that wording are not sourced by the report.

### 7b. Discrepancies with our files

- The learned per-head sink attribution in `tensor_engine/primitives/sink_softmax.py` is supported [tex:249]. The engine's optional zero initialization is not attributed to gpt-oss and is not stated by the report.
