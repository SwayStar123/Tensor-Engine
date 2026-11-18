**Proved.** There are two different answers depending on which information is retained.

- From the 15 numbers \(m_{ab}\), \(a+b\le4\), there is a univariate Gauss–Radau construction that uses **all 15 moments**. Its width is checkable before doing any further contractions. There is no uniform \(10^{-3}\) guarantee for this construction, or for any other construction using just those moments, over positive measures on the stated support.
- With the Gaussian structure in the question, there **is** a uniform guarantee. One- and two-vertex score moments already identify the law. Below I give a deterministic quadrature certificate with outward-rounded relative width **less than \(2.6\cdot10^{-4}\)** for \(T\le256\), including singular covariances. It requires no contraction with more than four position indices. Its drawback is cost exponential in score rank. Thus it meets the vertex limit, but the vertex limit alone does not imply a practical running time.

I would use the first certificate as the inexpensive width test when the mixed moments are already available. The second supplies a guaranteed fallback. No numerical value of \(K\) or of the query inner product is needed for its width guarantee. Both affect its cost.

## 1. A degree-four certificate that retains the mixed moments

**Proved.** Introduce an independent scalar \(\Lambda\) with density \(6\lambda(1-\lambda)\) on \([0,1]\), and put
\[
Y=\Lambda z+(1-\Lambda)w.
\]
Use the product of this probability law and the unnormalized measure \(\mu\). Then
\[
I=\int Y^{-4},\qquad Y\ge1.
\]
Indeed,
\[
\frac1{z^2w^2}=\int_{a,b>0}ab\,e^{-az-bw}\,da\,db.
\]
Setting \(a=r\lambda,\ b=r(1-\lambda)\) gives Jacobian \(r\), and integrating \(r^3e^{-rY}\) gives \(6Y^{-4}\).

Consequently, the moments of this scalar problem through degree four are
\[
M_j=\int Y^j
=\frac{6}{(j+1)(j+2)(j+3)}
  \sum_{a=0}^j(a+1)(j-a+1)m_{a,j-a},\qquad 0\le j\le4.
\]
This follows by the binomial expansion and integration of \(\lambda^{a+1}(1-\lambda)^{j-a+1}\). In particular, degree four uses \(m_{40},m_{31},m_{22},m_{13},m_{04}\), all within budget.

**Proved — explicit dual certificate.** Let \(f(y)=y^{-4}\). Pick any two distinct rational nodes \(a,b>1\) for the lower polynomial, and any two distinct rational nodes \(c,d>1\) for the upper polynomial.

- Let \(P_3\) interpolate \(f,f'\) at \(a,b\).
- Let \(P_4\) interpolate \(f\) at \(1\) and \(f,f'\) at \(c,d\).

These are rational linear systems of sizes four and five. The Hermite remainder for \(P_3\) has the sign of \(f^{(4)}(\xi)(y-a)^2(y-b)^2\). The remainder for \(P_4\) has the sign of \(f^{(5)}(\xi)(y-1)(y-c)^2(y-d)^2\). The remainder formula follows by subtracting a multiple of the displayed node product that makes the error vanish at \(y\), then applying Rolle's theorem with multiplicities. Since
\[
f^{(k)}(y)=(-1)^k\frac{(k+3)!}{3!}y^{-4-k},
\]
we have \(P_3\le f\le P_4\) throughout \([1,\infty)\). In the original variables the dual polynomials are explicitly
\[
L(z,w)=\int_0^1 6\lambda(1-\lambda)P_3(\lambda z+(1-\lambda)w)\,d\lambda,
\]
and the same expression with \(P_4\) gives \(U\). Both integrations are rational polynomial arithmetic.

Write \(\mathcal M(P)=\sum_j P_jM_j\). For \(M_0>0\), a certified bracket and its relative width are
\[
\ell=\max\left\{\mathcal M(P_3),\,M_0(M_0/M_1)^4\right\},\qquad
u=\min\{\mathcal M(P_4),\,M_0\},\qquad
W=\frac{u-\ell}{\ell}.
\]
The second lower bound is Jensen applied to the normalized measure. The second upper bound uses \(Y\ge1\). If \(M_0=0\), then \(I=0\).

For node selection, one can use rational approximations to the roots of the monic quadratic orthogonal to \(1,y\) under the \(Y\) measure for \(P_3\), and under \((Y-1)\) times that measure for \(P_4\). Each quadratic requires only a \(2\times2\) moment system. **Node accuracy affects width only.** Any distinct rational nodes above 1 give the stated signs, so even ill-conditioned node selection need not enter the verification. In a degenerate case one can use the following node-free certificate.

**Proved — a sufficient small-width condition.** Taking the degree-three and degree-four Taylor polynomials at 1 gives the same signs, with polynomial difference \(35(y-1)^4\). Intersecting this bracket with the preceding one gives
\[
W\ \le\
35\,\frac{M_4-4M_3+6M_2-4M_1+M_0}{M_0}
       \left(\frac{M_1}{M_0}\right)^4.
\]
This is a sufficient test. The actual Hermite width \((u-\ell)/\ell\) can be much smaller. The fourth moment here is under the **numerator-weighted** measure, which matters when large values of \(N\) select atypical rows.

**Proved — refinement at no additional contraction cost.** Partition \([0,1]\) into rational intervals. Compute \(M_0,\ldots,M_4\) separately on each interval by integrating the same binomial expansion over that interval. Choose nodes separately and sum the resulting lower and upper integrals. This still uses exactly the original 15 mixed moments. It preserves information about the direction \(\lambda z+(1-\lambda)w\) that a single set of scalar nodes discards. Keeping the previous bracket and taking the intersection makes refinement monotone. There is no numerical quadrature error in the \(\lambda\) integration.

## 2. Why a finite moment order cannot give a universal width

**Proved for positive measures.** The following example agrees even on every one-dimensional marginal observable and on all bivariate polynomial moments through total degree **nine**.

On the points \(1+16j\), \(0\le j\le5\), put probability weights \(\binom5j/16\) on the even indices to form \(E\), and the same weights on the odd indices to form \(O\). Both are probabilities. Their moments agree through degree four because the fifth forward difference of a polynomial of degree at most four vanishes. Form
\[
\mu_+=\tfrac12(E\otimes E+O\otimes O),\qquad
\mu_-=\tfrac12(E\otimes O+O\otimes E).
\]
The marginals coincide, and
\[
\mu_+-\mu_-=\tfrac12(E-O)\otimes(E-O).
\]
Thus a mixed moment difference vanishes whenever **either** exponent is at most four. This covers every monomial of total degree at most nine.

Set \(A=\int z^{-2}\,dE,\ B=\int z^{-2}\,dO\). The atom at 1 gives \(A\ge1/16\), and the support of \(O\) gives \(B\le1/289\). Therefore
\[
I_+=\tfrac12(A^2+B^2),\qquad I_-=AB,\qquad
\frac{I_+}{I_-}
=\tfrac12(A/B+B/A)>\frac{289}{32}>9.
\]
Even exact marginal inverse moments leave this ambiguity.

**Proved.** There is no universal “cheapest next polynomial contraction” that closes this gap for general positive measures. For any proposed finite total degree \(D\), replace 5 by an integer \(k>D/2\) in the construction. The first potentially nonzero bivariate difference has degree \(2k\). The even law has mass \(2^{1-k}\) at 1, and the odd law is supported above \(1+H\) when the spacing is \(H\). Choosing \(H\) large makes \(A/B\), hence the ratio of targets, arbitrarily large.

This counterexample concerns the moment problem on \([1,\infty)^2\). It does **not** establish that the particular Gaussian instance behind the quoted product-Radau widths fails the test in §1. Its moments were not supplied. It also does not give two Gaussian score laws agreeing on all allowed contractions. Such an identification counterexample is impossible here, for the following reason.

## 3. A uniform Gaussian certificate using low-order input information

**Proved — identification.** Index the scores on the two prefixes by \(i\), with positive weights \(a_i\). Then
\[
\Gamma_{ij}
=\log\frac{\mathbb E[x_ix_j]}{\mathbb E[x_i]\mathbb E[x_j]}.
\]
This follows immediately by dividing the Gaussian exponential moments, including when \(i=j\). Centered Gaussian laws are determined by their covariance. Thus two-vertex data suffice if \(\Gamma\) is unavailable, and **zero extra contractions** are needed when \(K,q_t,q_s\) are given as in the question.

Here is an integration algorithm with a deterministic relative-error proof. The relative guarantee holds even for a very small target entry.

### Representation and mesh

**Proved.** Subtract one reference score in each row. The probabilities are invariant under those subtractions. Factor the covariance of the remaining differences to write the row logits as \(g_i^\top G\), where \(G\) is standard normal in \(r\) dimensions and the two reference vectors \(g_i\) are zero. One may take \(r=t+s-2\), or use the rank if a smaller factor is available. For distinct rows at \(T=256\), \(r\le509\).

Let \(F(G)\) be the requested nonnegative contraction of the four probabilities, so \(I=\mathbb E F(G)\). For coordinate \(j\), put
\[
D_{tj}=\max_{i\le t}g_{ti,j}-\min_{i\le t}g_{ti,j},
\qquad D_{sj}\ \text{defined likewise}.
\]
Choose rational \(V_j\ge\max(1,D_{tj},D_{sj})\), and set
\[
h_j=\frac1{3V_j},\quad H_j=4V_j,\quad
k_j=\left\lceil\frac6{h_j}\right\rceil,\quad
M_j^*=\left\lceil\frac{H_j}{h_j}\right\rceil+k_j .
\]
With \(\varphi\) the standard normal density, compute the finite positive sum
\[
Q=\sum_{|n_j|\le M_j^*}
 F(n_1h_1,\ldots,n_rh_r)\prod_{j=1}^r h_j\varphi(n_jh_j).
\]
For \(\eta=10^{-7}\), the certificate is
\[
\boxed{\qquad
\frac{Q}{(1+\eta)^r}\ \le\ I\ \le\
\frac{Q}{(1-\eta)^{2r}} .
\qquad}
\]
For rank zero, evaluate \(F(0)\) directly.

### Proof of the mesh error

**Proved.** Fix all coordinates except \(j\) at arbitrary real values and write \(v\) for coordinate \(j\), \(b=1/V_j\), \(h=b/3\). In the complex strip \(|\operatorname{Im}v|\le b\), the terms of either row denominator have arguments in an interval of length at most \(bD_{tj}\le1\) or \(bD_{sj}\le1\). Rotating by the midpoint of that interval shows that the denominator modulus is at least \(\cos(1/2)\) times its value at \(\operatorname{Re}v\). The exponential numerators retain their real-axis moduli. Termwise nonnegativity on the real axis therefore gives
\[
|\varphi(v+iy)F(v+iy)|
\le e^{b^2/2}\cos(1/2)^{-4}\,\varphi(v)F(v)
\le 4\varphi(v)F(v),\quad |y|\le b,\ v\in\mathbb R.
\]
For the last inequality use \(b\le1\) and \(\cos(1/2)\ge7/8\).

Put \(g=\varphi F\) and \(J=\int_{\mathbb R} g\). Shifting the Fourier integral to height \(b\) or \(-b\) gives
\[
|\widehat g(\omega)|\le4e^{-b|\omega|}J
\]
with Fourier kernel \(e^{-i\omega v}\). The contour shift is valid because \(F\) is bounded on the real axis and the strip bound gives Gaussian decay on the vertical ends. Periodizing \(g\) with period \(h\) gives Fourier coefficients \(h^{-1}\widehat g(2\pi m/h)\). The periodization converges uniformly on a period by Gaussian decay, and its Fourier series converges absolutely by the displayed estimate. Evaluating at zero gives
\[
\left|h\sum_{n\in\mathbb Z}g(nh)-J\right|
\le \frac{8}{e^{2\pi b/h}-1}J
=\frac{8}{e^{6\pi}-1}J<\eta J.
\]

### Proof of the tail error

**Proved.** For one row, the derivative of a log probability in coordinate \(j\) is the corresponding \(g_{i,j}\) minus its row probability-weighted average. Its absolute value is bounded by that row's coordinate range. Thus each four-probability product, and hence their nonnegative sum, satisfies
\[
F(v+\lambda)\le e^{H_j|\lambda|}F(v)
\]
because \(2D_{tj}+2D_{sj}\le H_j\).

Write \(S=h\sum_n\varphi(nh)F(nh)\). For any positive grid multiple \(\lambda=kh\), completing the square and shifting the integer index gives
\[
h\sum_n\varphi(nh)F(nh)e^{\lambda nh}
\le e^{\lambda^2/2+H_j\lambda}S .
\]
The same bound holds with \(-\lambda\). Taking \(\lambda=k_jh\ge6\), the two tails with \(|nh|>H_j+\lambda\) therefore contribute at most
\[
2e^{-\lambda^2/2}S\le2e^{-18}S<\eta S.
\]
The retained grid includes all points with \(|nh|\le H_j+\lambda\). Together with the mesh estimate, this bounds the finite one-coordinate rule between \((1-\eta)^2J\) and \((1+\eta)J\).

The one-coordinate inequalities hold for **every real setting of the other coordinates**. Applying the other positive integration or summation operators preserves them. Replacing the \(r\) integrals one at a time proves the boxed certificate.

### Rational verification and width

**Proved.** Enclose \(Q\) by rational interval arithmetic until \(Q_+/Q_-\le1.0001\). Use \(Q_-\) in the lower endpoint and \(Q_+\) in the upper. For any nonzero nonnegative contraction, \(F>0\) everywhere, so the finite-sum enclosure reaches this criterion as precision increases. The zero contraction is exact. The resulting relative width is at most
\[
1.0001\left(\frac{1+\eta}{(1-\eta)^2}\right)^r-1
<2.6\cdot10^{-4}\qquad(r\le509).
\]
For example, the logarithm of the power is at most \(509[\eta+2\eta/(1-\eta)]\). This bound uses the lower endpoint as the relative denominator.

Singular covariance need not introduce a numerical rank decision. For an explicit interval implementation, let \(S\) be the covariance of the score differences and choose rational \(c>0\) with \(c^2\ge\|S\|_2\), for instance by a row-sum bound. Use the symmetric square root with all \(t+s-2\) coordinates. Truncating the binomial series for \(c[I-(I-S/c^2)]^{1/2}\) after degree \(n\) has operator-norm error at most
\[
c\,\binom{2n}{n}4^{-n}.
\]
Indeed \(I-S/c^2\) has spectrum in \([0,1]\), all nonconstant coefficients of \((1-x)^{1/2}\) are negative, and their absolute tail at \(x=1\) equals \(\binom{2n}{n}4^{-n}\) by the binomial recurrence. This tends to zero even at a zero eigenvalue of \(S\). This is one way to obtain arbitrarily tight factor enclosures using only rational matrix arithmetic. Ordinary certified factorizations can be used when faster. The exponential and Gaussian weights in the finite sum can likewise be enclosed to arbitrary precision. As usual, numerical certification of real-valued inputs presumes they are given exactly or by refinable enclosures.

## 4. Dependence on \(K,q\) and computational cost

**Proved.** For the moment certificate, the actual width is the function of \(m_{ab}\) in §1. The sufficient fourth-moment test quantifies one favorable case, concentration of the numerator-weighted row denominators near their floor. For the Gaussian certificate, the width is controlled by design, and dispersion enters the **number of nodes**. In particular,
\[
D_{tj}\le \max_{i,k\le t}\|g_{ti}-g_{tk}\|_2
=\frac{\|q_t\|}{8}
 \max_{i,k\le t}\sqrt{(e_i-e_k)^\top K(e_i-e_k)} .
\]
The same formula holds for row \(s\). Common key components cancel. Large key-difference variances increase the mesh cost. Shared keys and query alignment enter through the cross block of the score-difference covariance and can change its rank. If the cross block is zero, joint Gaussianity gives independence: for each term one can multiply the two certified single-row brackets and then sum. Relative marginal widths of \(10^{-5}\) give relative product width at most \((1+10^{-5})^2-1\). Knowing just the two query norms does not determine which of these cases holds.

**Proved — moment cost.** With raw Gaussian pair factors precomputed, direct summation of the 15 mixed moments for a general contracted numerator takes, up to a constant for graphs of at most eight vertices,
\[
C_{\rm mom}(t,s)=t^2s^2\sum_{a+b\le4}t^as^b
\]
summand evaluations per pair per query node. For a fixed four-index entry omit \(t^2s^2\). At \((7,6)\) these counts are \(18{,}128{,}628\) and \(10{,}277\), respectively. At \(T=256\) the total direct count per query node over unordered distinct pairs is
\[
\sum_{t=2}^{256}\sum_{s=1}^{t-1} C_{\rm mom}(t,s)
\ \le\ 32{,}640\cdot256^4
 (1+2\cdot256+3\cdot256^2+4\cdot256^3+5\cdot256^4).
\]
These are direct-summation costs; they do not assume a particular optimized contraction engine. Each rational \(\lambda\) subinterval adds constant-size moment and interpolation arithmetic.

**Proved — Gaussian cost.** Put \(G_{ts}=\prod_j(2M_j^*+1)\). With a supplied score factor, the grid work per pair per query node is
\[
O\!\left(G_{ts}\big[(t+s)r+C_F(t,s)\big]\right),
\]
where \(C_F=O(1)\) for a fixed entry after evaluating the row probabilities, \(O(t^2+s^2)\) for a product of two dense row quadratic forms, and \(O(t^2s^2)\) for a general four-index coefficient array. Grid points can be streamed. Add the covariance-factor cost once per pair and query node. These counts are arithmetic operations at the working precision; the final rational enclosure is the precision stopping test.

For a common rational \(V\ge\max_j V_j\), each coordinate has at most
\[
B(V)=2\lceil12V^2\rceil+2\lceil18V\rceil+1
\]
nodes when the common bound \(V\) is used. Thus the grid work at \((7,6)\) is bounded using \(B(V)^{11}\), and the total at \(T=256\) is the sum of the pair costs over \(32{,}640\) pairs, bounded coarsely by
\[
O\!\left(32{,}640\,B(V)^{509}
       [512\cdot509+C_F(256,256)]\right)
\]
for a bound \(V\) valid across pairs. Multiply by the number of query nodes if costs across nodes are wanted. Even \(V=1\) gives a direct grid bound of \(61^{11}\) at \((7,6)\). The uniform guarantee is consequently a mathematical closure of the information gap, not evidence of affordable full-rank quadrature at scale.

The practical conclusion supported by the supplied data is narrower. The scalar-mixture certificate gives a concrete eight-vertex test on the actual query nodes, including a refinement that costs no more contractions. The Gaussian certificate proves that no higher-vertex **information** is required for the target accuracy. Whether the inexpensive test itself passes at the quoted nodes requires their mixed moments or their \(K,q_t,q_s\); the two reported product-Radau widths do not determine its width.