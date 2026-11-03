# Matrix Concentration for Products
arXiv 2003.05437v1 · De Huang, Jonathan Niles-Weed, Joel A. Tropp, Rachel Ward · source:
references/papers/products_random_matrices/products_of_random_matrices.tex (single file, no `\input`s; the `.bbl`
is the bibliography)

Anchor convention: `[N]` = `products_of_random_matrices.tex:N`. Numbers follow the TeX's counters (theorem-like
environments share one counter per section; the appendix is section A). Notation: $\|\cdot\|$ spectral norm,
$\|\cdot\|_p$ Schatten $p$-norm, $|||X|||_{p,q} = (\mathbb E\|X\|_p^q)^{1/q}$ [797-800], $C_p = p - 1$ [841, 849].
Only the items this repo uses are transcribed.

## 4. Random matrix inequalities via uniform smoothness

- **Fact 4.1 (uniform smoothness for Schatten classes)** [835-842]. For matrices $A, B$ of the same size and
  $p \ge 2$: $\left[\tfrac12(\|A+B\|_p^p + \|A-B\|_p^p)\right]^{2/p} \le \|A\|_p^2 + C_p\|B\|_p^2$; the optimal
  constant is $C_p = p - 1$; reversed for $1 \le p \le 2$.
- **Corollary 4.2 (uniform smoothness for random matrices)** [857-863]. For random $X, Y$ of the same size and
  $2 \le q \le p$: $\left[\tfrac12(|||X+Y|||_{p,q}^q + |||X-Y|||_{p,q}^q)\right]^{2/q} \le |||X|||_{p,q}^2 +
  C_p|||Y|||_{p,q}^2$.
- **Proposition 4.3 (subquadratic averages)** [891-900]. For random $X, Y$ of the same size with
  $\mathbb E[Y \mid X] = 0$ and $2 \le q \le p$: $|||X+Y|||_{p,q}^2 \le |||X|||_{p,q}^2 + C_p|||Y|||_{p,q}^2$, and
  $C_p = p - 1$ is best possible. The proof in the text gives the constant $2C_p$ [927-930]; the sharp constant is
  Lemma A.1.

## 5. A product of independent random matrices

- **Theorem 5.1 (growth and concentration of products)** [1086-1111]. Fixed $Z_0 \in \mathbb C^{d\times r}$,
  independent $Y_1, \dots, Y_n \in \mathbb M_d$, $Z_n = Y_n \cdots Y_1 Z_0$. For $2 \le q \le p$ assume
  $\|\mathbb E Y_i\| \le m_i$ and $(\mathbb E\|Y_i - \mathbb E Y_i\|^q)^{1/q} \le \sigma_i m_i$. With
  $M = \prod_i m_i$ and $v = \sum_i \sigma_i^2$:
  $|||Z_n|||_{p,q} \le e^{C_p v/2}\|Z_0\|_p M$ and $|||Z_n - \mathbb E Z_n|||_{p,q} \le (e^{C_p v} - 1)^{1/2}
  \|Z_0\|_p M$. Proof: $Z_i = (\mathbb E Y_i)Z_{i-1} + (Y_i - \mathbb E Y_i)Z_{i-1}$, Proposition 4.3, and
  $1 + a \le e^a$ [1118-1141].
- **Corollary 5.4 (expectation bounds)** [1231-1251]. Independent $Y_i$ with $\|\mathbb E Y_i\| \le m_i$ and
  $(\mathbb E\|Y_i - \mathbb E Y_i\|^2)^{1/2} \le \sigma_i m_i$, $Z_n = Y_n \cdots Y_1$:
  $\mathbb E\|Z_n\| \le \exp\left(\sqrt{2v(2v \vee \log d)}\right) M$; if $v(1 + 2\log d) \le 1$, also
  $\mathbb E\|Z_n - \mathbb E Z_n\| \le \sqrt{e^2 v(1 + 2\log d)}\,M$. Proof: Theorem 5.1 with $Z_0 = I$, $q = 2$,
  $p = \sqrt{2(2v \vee \log d)/v}$ [1253-1284].

## 7. Improvements and extensions

- **Theorem 7.4 (products of adapted random matrices)** [1877-1902]. Filtration $\mathcal F_1 \subset \dots
  \subset \mathcal F_n$, $\mathbb E_i$ conditional on $\mathcal F_i$, $\mathbb E_0 = \mathbb E$; $Y_i$ is
  $\mathcal F_i$-measurable; fixed $Z_0$; $Z_n = Y_n \cdots Y_1 Z_0$,
  $F_n = (\mathbb E_{n-1}Y_n)\cdots(\mathbb E_0 Y_1)Z_0$. Assume **almost surely** $\|\mathbb E_{i-1}Y_i\| \le m_i$
  and $\|Y_i - \mathbb E_{i-1}Y_i\| \le \sigma_i m_i$. Then for $2 \le q \le p$ the two bounds of Theorem 5.1 hold,
  with $F_n$ in place of $\mathbb E Z_n$. Proof [1905-1949]: the decomposition
  $Z_i = (\mathbb E_{i-1}Y_i)Z_{i-1} + (Y_i - \mathbb E_{i-1}Y_i)Z_{i-1}$ and "the obvious variant" of
  Proposition 4.3.

## A. Supplementary proofs

- **Lemma A.1 (sharp subquadratic averages)** [2043-2051]. Proposition 4.3 with the constant $C_p = p - 1$,
  by an elementary telescoping argument [2053-2080].

## 9. Our notes

### 9a. Errors in the paper

- VERIFIED [1059]: the fluctuation bound ends with $|||Z_i|||_{p,q}$; the line before [1058] and the use in the
  proof of Theorem 5.1 [1128-1133] need $|||Z_{i-1}|||_{p,q}$.
- VERIFIED [1155]: the exponent reads $\sum_{k=1}^{i-1} C_p\sigma_i^2$; the growth bound it cites
  (`eqn:growth-i`, [1136-1138]) gives $\sum_{k=1}^{i-1} C_p\sigma_k^2$.
- VERIFIED [1927]: $m_i^2 |||Z_{i-1}|||_{p,q}$ lacks the square; the operator-ideal property [803-806] gives
  $m_i^2|||Z_{i-1}|||_{p,q}^2$, which is the recurrence the proof then cites.

### 9b. Our use: Theorem 7.4 with conditional moments

`docs/research/normalized_stream.md` ("Width-uniform constant", stream ε > 0) uses Theorem 7.4 with the almost-sure
hypotheses replaced by $\|\mathbb E_{i-1}Y_i\| \le m_i$ a.s. and $\mathbb E_{i-1}\|Y_i - \mathbb E_{i-1}Y_i\|^q
\le (\sigma_i m_i)^q$ a.s. (`experiments/normalized_stream_constants.py`, `width_factor`, uses $q = 2$). The growth
bound still holds, by the same recurrence:
- $X = (\mathbb E_{i-1}Y_i)Z_{i-1}$ is $\mathcal F_{i-1}$-measurable and $\mathbb E_{i-1}[(Y_i - \mathbb
  E_{i-1}Y_i)Z_{i-1}] = 0$, so by the tower property $\mathbb E[Y \mid X] = 0$ for $Y = (Y_i - \mathbb
  E_{i-1}Y_i)Z_{i-1}$, and Proposition 4.3 applies as stated;
- $\mathbb E\|(Y_i - \mathbb E_{i-1}Y_i)Z_{i-1}\|_p^q \le \mathbb E\left[\mathbb
  E_{i-1}\|Y_i - \mathbb E_{i-1}Y_i\|^q\,\|Z_{i-1}\|_p^q\right] \le (\sigma_i m_i)^q\,|||Z_{i-1}|||_{p,q}^q$
  (tower property; $Z_{i-1}$ is $\mathcal F_{i-1}$-measurable).

The recurrence $|||Z_i|||_{p,q}^2 \le m_i^2(1 + C_p\sigma_i^2)|||Z_{i-1}|||_{p,q}^2$ follows, and with it the
growth bound.
