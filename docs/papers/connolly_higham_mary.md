# Stochastic Rounding and its Probabilistic Backward Error Analysis
Michael P. Connolly, Nicholas J. Higham, Theo Mary · SIAM J. Sci. Comput. 43(1), 2021 · MIMS EPrint 2020.12 (no arXiv version) · source: `references/papers/connolly_higham_mary/paper.pdf` (version of August 10, 2020), from `https://eprints.maths.manchester.ac.uk/2778/1/paper.pdf`.

Anchor convention: `[txt:N]` = line N of `references/papers/connolly_higham_mary/paper.txt`, made by `pdftotext -layout paper.pdf paper.txt`.

## Definitions

- Mode 1 stochastic rounding: $fl(x)=\lceil x\rceil$ with probability $p=(x-\lfloor x\rfloor)/(\lceil x\rceil-\lfloor x\rfloor)$, else $\lfloor x\rfloor$; mode 2 rounds either way with probability 1/2 [txt:72-102].
- Round to nearest: $fl(x)=x(1+\delta)$, $|\delta|\le u$; the spacing in $(1/2,1]$ is $u=2^{-t}$ [txt:171-181]. Stochastic rounding satisfies the same model with $u$ replaced by $2u$ (2.4a/b) [txt:182-188].

## Results

- **Model 4.7**: rounding errors $\delta_1,\delta_2,\dots$ generated in order are random variables of mean zero with $E(\delta_k\mid\delta_1,\dots,\delta_{k-1})=0$ (mean independence) [txt:482-489, 574-576].
- **Theorem 4.6**: Higham–Mary's Theorem 2.4 (here Lemma 4.2, rewritten with λ ← λ/(1−u) [txt:434-450]) holds under mean independence: $|\theta_n|\le\tilde\gamma_n(\lambda)$ with probability at least $1-2\exp(-\lambda^2/2)$; proof by Azuma–Hoeffding on the martingale $E_k=\sum_{i\le k}\rho_i\delta_i$ [txt:495-566]. The inner-product, matrix-product and linear-system bounds carry over (Theorems 4.8–4.10) [txt:567-613].
- **Lemma 5.1 / 5.2**: mode 1 stochastic rounding gives $E(\delta)=0$ and its errors satisfy Model 4.7, with data assumed deterministic; they are not independent [txt:614-672]. Mode 2 is not mean zero [txt:633-634].
- Hence for mode 1 the probabilistic bounds hold "unconditionally ... as long as we replace u by 2u" [txt:674-682].
- **Theorem 6.2**: under stochastic rounding a computed inner product (so a sum) has $E(\hat y)=y$ in any order of evaluation [txt:717-735].
- Stagnation: with nonnegative terms, once the terms are below half the spacing at the partial sum, round to nearest absorbs them and the error grows like $nu$, not $\sqrt n u$; stochastic rounding does not stagnate [txt:946-1001]. Constant vectors make round-to-nearest errors not mean independent; stochastic rounding still meets the bound [txt:893-945].
- Uniform [−1,1] data: neither rounding's backward error grows with n ("the elements of x and y have mean zero") [txt:1010-1017].

## 9b. Engine use

- `tensor_engine/precision/accumulation.py`: stochastic rounding needs no stated assumption (Lemma 5.2). The engine's rms bound uses $E[\delta^2\mid\text{past}]\le u^2$ for mode 1, which follows from (1.1) and the spacing (variance $p(1-p)$ spacing$^2$ ≤ spacing²/4, spacing ≤ $2u|x|$); this is the engine's step, not a statement of the paper. The worst-case bound uses $2u$ (2.4b).
