# F200-V23c: DiT adaLN-Zero block, blind vs engine width exponents

Files: `blind.md` (hand derivation, committed first), `dit.py` (model: patch embed, t-MLP + class embedding → SiLU →
adaLN-Zero shift/scale/gate, attention (2 fixed heads, SDPA 1/√d_head as in DiT), MLP, final adaLN + zero linear,
unpatchify), `engine.py` (trace + derive, verified core built: GMP 6.3), `coordcheck.py` / `rules.py` / `decide.py`
(3-seed check, widths 32–512, statistic rms(ΔW·x) per parameter and rms(Δ attention logits); slope 0 = width-stable),
`out/` (raw outputs).

## Table (init variance exponent; lr exponent SGD / AdamW / sign(Lion) / Muon; multipliers all n^0 in both)

| parameter | blind | engine | agree |
|---|---|---|---|
| patch W, t1 W, class emb (input) | 0; n, 1, 1, n^½ | same | yes |
| hidden biases, adaLN biases (zero) | 0; n, 1, 1, Adam-1 | same (Muon vectors = Adam) | yes |
| t2, fc1, fc2 (hidden) | -1; 1, n^-1, n^-1, 1 | same | yes |
| adaLN W, final adaLN W (zero) | zero; 1, n^-1, n^-1, 1 | same | yes |
| final linear W (zero) / b | zero; n^-1, n^-1, n^-1, n^-½ / 1 | same | yes |
| qkv W (fused) | -1; 1, n^-1, n^-1, 1 | -3/2; n^-½, n^-5/4, n^-5/4, n^-¼ | **no** |
| qkv b | 0; n, 1, 1, 1 | -½; n^½, n^-¼, n^-¼, n^-¼ | **no** |
| proj W | -1; 1, n^-1, n^-1, 1 | -½; n^½, n^-¾, n^-¾, n^¼ | **no** |

Cause: blind assumed μP's 1/d_head logit scale. The model keeps DiT's 1/√d_head, and the engine compensates through
the fused qkv (v shares q,k's init, so proj gets the compensation).

## Verdicts (logit-change slope, mean of 3 seeds; per-seed values in out/)

| optimizer | blind, 1/√d | blind, 1/d (μP premise) | engine, 1/√d | verdict |
|---|---|---|---|---|
| AdamW (T=4 / 12) | +0.37 / +0.36 | -0.17 | -0.17 / -0.18 | engine right for the model as written; blind table right only with 1/d |
| sign (T=4) | +0.37 | -0.16 | -0.16 | same as AdamW |
| Muon (T=4) | +0.35 | -0.20 | -0.20 | same as AdamW |
| SGD (T=12, lr 0.1 / 0.3) | -0.05 / -0.09 | -0.55 / -0.59 | -0.55 / -0.59 | blind (1/√d) flat; engine and μP-1/d logit change shrinks ~n^-½ |

Every other statistic is flat (|slope| ≤ 0.1 for Adam, sign and Muon). SGD at T=4 is pre-asymptotic: the branch trains only once the zero-init output and
gate have moved; at T=12 the branch weights are flat (|slope| ≤ 0.25, noisy).

SGD reading (hypothesis, not isolated): the measured logit change is dominated by the input change (adaLN shift/scale
moving a) through the *init* q,k weights, scale·√n·|q||k|: Θ(1) at 1/√d with q,k = Θ(1), n^-½ under the engine's
q,k = n^-¼ or under 1/d. Under the engine's SGD rule the q,k weight updates' own contribution is therefore also
below Θ(1). That makes the engine's SGD qkv rule non-maximal for the score update (a candidate finding: the SGD score
alignment it reads is not attained). Next check: split Δlogits into the weight-update and input-change terms.
