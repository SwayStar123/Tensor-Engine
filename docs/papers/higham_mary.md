# A New Approach to Probabilistic Rounding Error Analysis
Nicholas J. Higham, Theo Mary · SIAM J. Sci. Comput. 41(5), 2019 · MIMS EPrint 2018.33 (no arXiv version) · source: `references/papers/higham_mary/paper.pdf` (version of November 12, 2018), from `https://eprints.maths.manchester.ac.uk/2673/1/paper.pdf`.

Anchor convention: `[txt:N]` = line N of `references/papers/higham_mary/paper.txt`, made by `pdftotext -layout paper.pdf paper.txt` (poppler); `[raw:N]` = line N of `raw.txt`, made by `pdftotext -raw`, where -layout displaces a radical. No TeX source is published; formulas below are transcribed from the PDF text and checked against the rendered PDF layout.

## Model

- Floating-point model: $fl(a\ \mathrm{op}\ b)=(a\ \mathrm{op}\ b)(1+\delta)$, $|\delta|\le u$, for $+,-,\times,/,\sqrt{}$; it holds for IEEE arithmetic [txt:184-190].
- **Model 2.1**: "the quantities δ in the model (1.2) associated with every pair of operands are independent random variables of mean zero"; they need not be identically distributed [txt:194-198].
- The paper says Model 2.1 "is clearly not always realistic": δ can be exactly zero (integer operands, powers of two), repeated operand pairs give equal δ, and an operand from an earlier computation makes the new δ depend on the earlier one, violating independence [txt:200-208].

## Main theorem

- Deterministic baseline (Lemma 2.2): if $|\delta_i|\le u$, $\rho_i=\pm1$ and $nu<1$, then $\prod_{i=1}^n(1+\delta_i)^{\rho_i}=1+\theta_n$, $|\theta_n|\le\gamma_n=nu/(1-nu)$ [txt:164-166, 221-225].
- Definition (2.1): $\tilde\gamma_n(\lambda)=\exp\!\big(\lambda\sqrt n\,u+nu^2/(1-u)\big)-1$, and $\tilde\gamma_n(\lambda)=\lambda\sqrt n\,u+O(u^2)$ when $\lambda\sqrt n u+nu^2/(1-u)<1$ (2.2) [txt:250-271].
- **Theorem 2.4**: for $\delta_1,\dots,\delta_n$ independent, mean zero, $|\delta_i|\le u$, $\rho_i=\pm1$ and any $\lambda>0$, $\prod(1+\delta_i)^{\rho_i}=1+\tilde\theta_n$ with $|\tilde\theta_n|\le\tilde\gamma_n(\lambda)$ with probability at least $P(\lambda)=1-2\exp(-\lambda^2(1-u)^2/2)$ (2.3) [txt:272-286]. Proof: Hoeffding on $\sum\rho_i\log(1+\delta_i)$ with $|\log(1+\delta_i)|\le u/(1-u)$ and $|E\log(1+\delta_i)|\le u^2/(1-u)$ [txt:289-371].
- $P(\lambda)$ is independent of $n$ and essentially of $u$: 0.7288 / 0.9777 / 0.9993 / 1.0000 at λ = 2 / 3 / 4 / 5 for fp16 [txt:372-373, 388-395]. No restriction $nu<1$ [txt:229-232].

## Inner products and summation

- $Q(\lambda,n)=1-n(1-P(\lambda))$ [txt:401-403].
- **Theorem 3.1**: $y=a^Tb$ evaluated in floating point, under Model 2.1 and in any order of evaluation, satisfies $\hat y=(a+\Delta a)^Tb$, $|\Delta a|\le\tilde\gamma_n(\lambda)|a|$ (and the same with $\Delta b$), with probability at least $Q(\lambda,n)$ [txt:408-418]. The proof writes recursive summation as $\hat s_i=(\hat s_{i-1}+a_ib_i(1+\varepsilon_i))(1+\delta_i)$, $\hat s_n=\sum a_ib_i(1+\psi_i)$ [txt:419-441].
- Forward bound (3.6): $|y-\hat y|/|y|\le\tilde\gamma_n(\lambda)\,|a|^T|b|/|a^Tb|$, same probability [txt:442-449]: the condition number $|a|^T|b|/|a^Tb|$ multiplies the backward constant.
- Matrix–vector and matrix–matrix products inherit $\tilde\gamma_n(\lambda)$ with probability $Q(\lambda,mn)$, $Q(\lambda,mnp)$ (Theorems 3.3, 3.4) [txt:500-529].
- Keeping $Q(\lambda,cn^3)$ bounded below needs λ to grow only like $\sqrt{\log n}$ [txt:753-764; the radical is at raw:970-973].

## Experiments and where the model fails

- The experiments sum with an explicit loop, one rounding per operation; a BLAS kernel using fan-in (a binary tree) or extra-precision accumulation can make both the probabilistic and deterministic constants "pessimistic by a factor up to n" [txt:806-818].
- Uniform [0,1] data: the backward error follows $\sqrt n$, matching the bound's growth; uniform [−1,1] data: the error grows more slowly than the bound [txt:830-843, 871-873].
- The [0,1] experiment repeated in fp16 ($u=2^{-11}$) and fp8 ($u=2^{-4}$) leads to the same conclusions; in fp16 the deterministic bound guarantees no digit for $n\ge10^3$ while the error is of order $10^{-2}$ [txt:874-881].
- **Nonzero-mean errors (stagnation)**: summing $n=10^8$ nonnegative terms, once the partial sum is large an increment below half its spacing is rounded away ($\hat y_{i+1}=\hat y_i$, $\delta_i<0$), the errors' mean leaves zero and the error outgrows the bound; in half precision this arises "as soon as $n\approx10^4$" [txt:886-942].
- **Dependent errors**: constant vectors ($a_i=\alpha$, $b_i=\beta$) give the same rounding error for all partial sums within one binade; the error grows faster than the bound, unaffected by λ [txt:943-958, 982-987].

## 9b. Engine use

- `tensor_engine/precision/accumulation.py` uses Model 2.1 in the weaker mean-independence form of Connolly–Higham–Mary (`docs/papers/connolly_higham_mary.md`) as the stated assumption `MEAN_INDEPENDENT_ROUNDING` (`assumptions.py`) for round to nearest, and the two failure cases above as its stated limits.
- The engine does not use the backward form (3.6) times the condition number: for a CLT sum that bound grows like $K\,u$ relative to the result, while the [−1,1] experiment [txt:842-843] shows slower growth. The engine bounds the forward error through the partial sums instead (exact identity $\hat s_K-s_K=\sum_j\delta_jt_j$ under model (1.2), the engine's derivation, not the paper's), which gives $u\sqrt K$ relative to the result whenever no partial sum exceeds the result in rms (`BOUNDED_PARTIAL_SUMS`), for every coherence the engine models.
