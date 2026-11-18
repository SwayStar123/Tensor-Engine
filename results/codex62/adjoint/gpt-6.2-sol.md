**Proved.** There is a bracket with relative width at most \(5/8192<0.000611\) for every positive entry in the stated Gaussian model. It uses no contractions above eight vertices. The inexpensive part uses the 15 mixed moments of total degree at most four. When those moments give a wider interval, a certified Gaussian cubature closes the gap using only one-vertex pure moments and evaluations of the four-index numerator. The cubature has exponential worst-case cost in the rank of the joint score covariance, so the vertex guarantee does not imply a practical runtime over all \(32{,}640\) row pairs.

**Proved.** The distinction between Gaussian structure and moment data is essential. There are two positive measures with the same moments for **every polynomial contraction in the \(x\)'s**, including all the pure and same-row contractions, whose target values differ by a factor greater than \(20/17\). Their moments are also the moments of a valid Gaussian model at \((t,s)=(7,6)\). Thus no higher polynomial contraction, at any finite vertex count, universally closes the gap in the unrestricted positive-measure problem.

## 1. An eight-vertex polynomial bracket

**Proved.** Let \(f(z,w)=z^{-2}w^{-2}\). For rational anchors \(c,d\ge 1\), define
\[
T_3(z,w;c,d)=
\sum_{a+b\le3}
\frac{(-1)^{a+b}(a+1)(b+1)}{c^{a+2}d^{b+2}}
(z-c)^a(w-d)^b.
\]
Writing \(x=z-c\) and \(y=w-d\), we have the pointwise bounds
\[
0\le f-T_3\le
5x^4+8|x^3y|+9x^2y^2+8|xy^3|+5y^4. \tag{1}
\]
For any positive rational \(\lambda,\eta\), a polynomial upper bound for the right side is
\[
Q_{\lambda,\eta}(x,y)
=(5+4\lambda)x^4+
 (9+4/\lambda+4/\eta)x^2y^2+
 (5+4\eta)y^4. \tag{2}
\]
At \(c=d=1\), the absolute values in (1) can simply be dropped, giving another polynomial upper bound that is often cheaper to evaluate accurately.

To prove (1), use
\[
f(z,w)=\int_0^\infty\!\!\int_0^\infty
uv\,e^{-uz-vw}\,du\,dv.
\]
Along the line from \((c,d)\) to \((z,w)\) the fourth directional derivative is the integral of
\[
uv(ux+vy)^4 e^{-u(c+\xi x)-v(d+\xi y)}.
\]
It is nonnegative. The coordinates along the segment are at least one. Taylor's integral remainder is therefore at most
\[
\frac1{4!}\int_0^\infty\!\!\int_0^\infty
uv(u|x|+v|y|)^4 e^{-u-v}\,du\,dv
=\sum_{a+b=4}(a+1)(b+1)|x|^a|y|^b.
\]
This also gives the coefficients of \(T_3\) by differentiation at the anchor. Applying \(2|AB|\le A^2+B^2\) to each of the two odd mixed terms gives (2).

**Proved.** Each choice of anchors gives a computable interval
\[
L_m=\max\left\{\int T_3\,d\mu,\,
  \frac{m_{00}}{(m_{10}/m_{00})^2(m_{01}/m_{00})^2}\right\},
\qquad
U_m=\int(T_3+Q_{\lambda,\eta})\,d\mu. \tag{3}
\]
For the floor certificate, use the polynomial from (1) in place of \(Q_{\lambda,\eta}\). The second lower bound follows from Jensen under \(\mu/m_{00}\). The Laplace representation proves joint convexity because its integrand is a positive multiple of the exponential of an affine function. If \(m_{00}=0\), the answer is zero. All integrals in (3) are linear combinations of the allowed moments.

For a width formula, set \(M_{ab}=\int(z-c)^a(w-d)^b\,d\mu\). The certified relative width \((U_m-L_m)/L_m\) is at most
\[
\frac{(5+4\lambda)M_{40}+
 (9+4/\lambda+4/\eta)M_{22}+
 (5+4\eta)M_{04}}{L_m}. \tag{4}
\]
At the floor the numerator can be replaced by \(5M_{40}+8M_{31}+9M_{22}+8M_{13}+5M_{04}\). A finite algorithm can try the floor and rational approximations to the two means under \(\mu/m_{00}\), then intersect the intervals. In (4), the real minimizers for nonzero moments are \(\lambda=\sqrt{M_{22}/M_{40}}\) and \(\eta=\sqrt{M_{22}/M_{04}}\). Any positive rational approximations preserve the certificate. Values \(\lambda=\eta=1\) work in degenerate cases too.

**Proved.** The quantities controlling (4) are the two marginal fourth moments around the anchors and the mixed second moment of the squared deviations. In particular,
\[
\frac{M_{22}}{m_{00}}
=\frac{M_{20}M_{02}}{m_{00}^2}
+\operatorname{Cov}_{\mu/m_{00}}\big((Z_t-c)^2,(Z_s-d)^2\big).
\]
This is a different statistic from \(\operatorname{Cov}(Z_t,Z_s)\). For a single numerator monomial with score multiplicities \(n\), the normalized measure is the score law tilted by \(e^{n^\top X}\). Completing the Gaussian square gives mean \(\Gamma n\) and covariance \(\Gamma\) under this tilt. If \(b_{ri}=a_{ri}\exp((\Gamma n)_{ri}+\Gamma_{ri,ri}/2)\), the tilted row covariance is exactly
\[
\operatorname{Cov}_{n}(Z_t,Z_s)
=\sum_{i,j} b_{ti}b_{sj}\big(e^{\Gamma_{ti,sj}}-1\big).
\]
This follows by taking the expectations of each exponential and each pair of exponentials and subtracting their products.

There is also an explicit small-score guarantee. Put \(\sigma^2=\max_i\Gamma_{ii}\), with \(i\) running over both rows. The floor certificate has relative width at most
\[
560\,\sigma^8 e^{50\sigma^2}\sqrt{15!!+(4\sigma)^{16}}. \tag{5}
\]
Indeed, row centering and the scalar exponential remainder give
\[
0\le Z_r-1\le\tfrac12\sum_i a_{ri}X_{ri}^2e^{|X_{ri}|}.
\]
Under any of the four-factor tilts, \(|(\Gamma n)_i|\le4\sigma^2\) by covariance Cauchy–Schwarz. For a standard normal \(G\), each tilted \(|X_i|\) is bounded in distribution by \(\sigma(|G|+4\sigma)\). Convexity of the fourth power, then Cauchy–Schwarz, give
\[
\mathbb E_n[(Z_r-1)^4]
\le \frac{\sigma^8 e^{16\sigma^2}}{16}
\sqrt{2^{15}(15!!+(4\sigma)^{16})}
\sqrt{2e^{32\sigma^2}}.
\]
Here the Gaussian even moment follows by integration by parts, and \(\mathbb E e^{8\sigma |G|}\le 2e^{32\sigma^2}\) follows by bounding it by the sum of the two signed exponentials. The bounds apply to mixtures of the tilts as well. Hölder bounds each normalized mixed fourth moment at the floor by the larger of the two marginal fourth moments. The five coefficients sum to \(35\). Finally, \(\mathbb E_n Z_r\le e^{(9/2)\sigma^2}\), so the Jensen lower bound in (3) is at least \(m_{00}e^{-18\sigma^2}\). These estimates yield (5). For a particular covariance, (4) uses the actual moments and can be much sharper.

## 2. A certified bracket that closes the gap

**Proved.** Factor the joint score covariance as \(\Gamma=AA^\top\) with \(r=\operatorname{rank}\Gamma\) columns, and write \(X_i=\alpha_i\cdot y\), where \(\alpha_i\) is the corresponding row of \(A\) and \(y\sim N(0,I_r)\). The row-centering identities imply \(\sum_i a_{ti}\alpha_{ti}=\sum_i a_{si}\alpha_{si}=0\), so \(r\le t+s-2\).

Write the positive contraction as
\[
H(y)=\sum_{u,v,w,x}\beta_{uvwx}\,p_{tu}(y)p_{tv}(y)p_{sw}(y)p_{sx}(y),
\qquad \beta_{uvwx}\ge0.
\]
A single term uses one coefficient equal to one. Let \(C=\max\beta_{uvwx}\) and \(\bar\beta=\sum\beta_{uvwx}/(t^2s^2)\). On the real domain, \(0\le H\le C\) because the products of the four probability factors sum to one. If \(C=0\) or \(r=0\), the answer is available directly. Otherwise define
\[
M_t=\sum_i a_{ti}e^{\|\alpha_{ti}\|_2^2/2},
\qquad
M_s=\sum_j a_{sj}e^{\|\alpha_{sj}\|_2^2/2}.
\]
Choose a positive rational \(\ell\) between \(\bar\beta/[2(M_tM_s)^2]\) and \(\bar\beta/(M_tM_s)^2\). Then \(\ell\le I\). In fact, for each monomial, Jensen applied to its logarithm bounds its mean below by
\[
\frac{\exp(-2\mathbb E\log Z_t-2\mathbb E\log Z_s)}{t^2s^2}
\ \ge\ \frac{1}{t^2s^2(M_tM_s)^2}.
\]
The linear scores have mean zero, and the last inequality is Jensen for \(\log\). Summing with the coefficients gives the claim.

Set the following constants, using upward bounds in their defining inequalities:
\[
\begin{aligned}
\delta&=1/8192,\qquad
\kappa\in\mathbb N,\quad
\kappa\ge\max\{\sqrt r,\ 2\max_i\|\alpha_i\|_1\},\\
L&=\left\lceil\log_2(24r/\delta)\right\rceil,\qquad
h=\frac{8}{\kappa L},\\
D&=\left\lceil
\log_2\!\left(\frac{2r(1+h)^{r-1}C}{\delta\ell}\right)
\right\rceil,\qquad
R=\left\lceil\sqrt{2D}\right\rceil,\qquad
J=\lceil R/h\rceil.
\end{aligned} \tag{6}
\]
Compute an outward interval \([S^-,S^+]\) for the finite sum
\[
S=h^r\!\!\sum_{\|k\|_\infty\le J}
    (2\pi)^{-r/2}e^{-h^2\|k\|_2^2/2} H(hk),
\qquad S^+\le(1+\delta)S^-.
\]
The certificate is
\[
\boxed{\qquad \frac{S^-}{1+\delta}\ \le I\le\
                    \frac{S^+}{1-2\delta}.\qquad} \tag{7}
\]

**Proved.** To verify (7), let \(g(y)=(2\pi)^{-r/2}e^{-\|y\|_2^2/2}H(y)\) and set \(\tau=1/\kappa\). For a complex argument \(y+i b\) with \(\|b\|_\infty\le\tau\), each score phase satisfies \(|\alpha_i\cdot b|\le1/2\). Thus the real part of a row denominator is at least \((7/8)Z_r(y)\), using \(\cos v\ge1-v^2/2\). The numerator exponentials retain their real-argument moduli. Consequently \(g\) is holomorphic on a neighborhood of this strip and
\[
|g(y+ib)|\le e^{r\tau^2/2}(8/7)^4 g(y)\le 4g(y). \tag{8}
\]
The first exponential accounts for the Gaussian density, and the power four accounts for the two squared denominators.

Use the Fourier convention \(\widehat g(\omega)=\int e^{-i\omega\cdot y}g(y)\,dy\). Shift coordinate \(j\) by \(-i\tau\operatorname{sgn}(\omega_j)\) in this integral. The vertical contour integrals vanish by Gaussian decay and \(H(y)\le C\) in (8). The shifted integral gives
\[
|\widehat g(\omega)|\le 4I e^{-\tau\|\omega\|_1}.
\]
The periodization \(h^r\sum_{k\in\mathbb Z^r}g(y+hk)\) converges uniformly on a period cube by the real Gaussian bound. Its Fourier coefficients are \(\widehat g(2\pi k/h)\), by integrating on the cube and unfolding the sum. These coefficients are absolutely summable by the last inequality. Their Fourier series equals the periodization, for example by uniqueness of Fourier coefficients for continuous periodic functions, which follows by convolution with the product Fejér kernels. At zero this proves, with \(S_\infty=h^r\sum_k g(hk)\),
\[
|S_\infty-I|\le
4 I\left[\left(\frac{1+u}{1-u}\right)^r-1\right],
\qquad u=e^{-2\pi\tau/h}.
\]
By (6), \(u=e^{-\pi L/4}\le2^{-L}\le\delta/(24r)\). For \(0\le u\le1/2\), \(\log((1+u)/(1-u))\le3u\), by integrating \(2/(1-u^2)\). Also \(e^v-1\le2v\) for \(0\le v\le1\), by convexity and \(e<3\). Hence the whole Fourier error is at most \(\delta I\).

For the truncation error, let \(\varphi\) be the one-dimensional standard normal density. Monotone integral comparison gives
\[
h\sum_{k\in\mathbb Z}\varphi(hk)\le1+h,
\qquad
h\sum_{|k|>J}\varphi(hk)\le2e^{-R^2/2}.
\]
For the second bound, compare the sum to the two integrals beyond \(Jh\ge R\), then apply the Gaussian exponential tail bound obtained by Markov's inequality. A union bound over the coordinates and \(H\le C\) give
\[
0\le S_\infty-S
\le 2r(1+h)^{r-1}C e^{-R^2/2}
\le \delta\ell
\le \delta I.
\]
The penultimate inequality follows from \(R^2/2\ge D\) and \(e>2\). Together the two errors give \((1-2\delta)I\le S\le(1+\delta)I\), proving (7). Its relative width, measured against the lower endpoint, is at most
\[
\frac{(1+\delta)^2}{1-2\delta}-1
=\frac{4\delta+\delta^2}{1-2\delta}\le5\delta.
\]
Intersecting (7) with (3) preserves this guarantee.

**Proved.** The calculation admits outward-rounded rational verification. For rational inputs, use exact PSD \(LDL^\top\) factorization and enclose the square roots of the positive pivots by rational intervals. For real parameters the arithmetic requires refinable enclosures for the supplied score factor, or exact input from which to construct it. The dyadic logarithm ceilings in (6) can be found by comparison with powers of two. At every grid point it suffices to enclose each positive exponential and the Gaussian normalization with upper-to-lower ratio at most \(1+\delta/32\). The four numerator factors, four denominator factors, density exponential and normalization then give ratio at most \((1+\delta/32)^{10}\le1+\delta\). Sums with nonnegative weights preserve the ratio. For example, evaluate an exponential by scaling its rational argument to magnitude at most \(1/2\), using a Taylor series with absolute remainder bounded by \(2(1/2)^{m+1}/(m+1)!\) at degree \(m\), and squaring back with directed bounds. Refining the score-factor intervals controls the argument uncertainty. All interval stopping tests involve strictly positive quantities.

## 3. When dependence can be handled without cubature

**Proved.** There is a second inexpensive test that uses the certified same-row brackets. Let \(B_{ij}=\Gamma_{ti,sj}\), and define
\[
b=4\max_{i,k,j,l}|B_{ij}-B_{il}-B_{kj}+B_{kl}|.
\]
Let \([L_0,U_0]\) be the interval obtained by multiplying the same-row brackets term by term and summing with the positive coefficients. Then
\[
e^{-b}L_0\le I\le e^b U_0. \tag{9}
\]
Thus its width relative to the lower endpoint is at most \(e^{2b}U_0/L_0-1\).

For the proof, multiply the cross block by \(\rho\in[0,1]\), keeping the marginal blocks fixed. This stays PSD by convexity. For a monomial write \(F(\rho)=\mathbb E_\rho[f_t f_s]\), with \(f_t=p_{tu}p_{tv}\) and \(f_s=p_{sw}p_{sx}\). Gaussian differentiation gives
\[
F'(\rho)=\sum_{ij} B_{ij}\,\mathbb E_\rho[\partial_i f_t\,\partial_j f_s].
\]
For a positive definite covariance this identity follows by differentiating the Gaussian density. Its covariance derivative is \(\frac12\sum_{ij}\dot\Gamma_{ij}\partial_{ij}\) applied to the density, so two integrations by parts yield the identity. Adding a positive diagonal regularizer and taking it to zero gives the same integrated bound for singular covariances, by bounded convergence. For each row, \(\nabla\log f_t=2(a-p_t)\), with \(a=(e_u+e_v)/2\), and the other row has the same form. The bilinear expression \((a-p_t)^\top B(a'-p_s)\) is an average of four-entry differences of \(B\), by taking independent draws from the four probability vectors. Therefore \(|F'(\rho)|\le b F(\rho)\). Integration and positivity give (9).

In particular, orthogonal queries make the cross block zero and give exact conditional row independence. Shared keys affect this bound through the centered cross-covariance, including its dependence on query alignment. They affect the cubature cost through the rank and geometry of the joint score factor. The marginal score scale satisfies
\[
\sigma^2=\max_{r'\in\{t,s\},\,i\le r'}
\frac{\|q_{r'}\|^2}{64}K^{r'r'}_{ii}.
\]
Query norms alone therefore give no uniform small-variance bound for the polynomial certificate when \(K\) is arbitrary.

## 4. What the moment data cannot certify

**Proved.** Take \(t=7,s=6\) and the centered scores
\[
X_{t1}=\cdots=X_{t6}=-U,\qquad X_{t7}=6U,\qquad X_{sj}=0.
\]
For \(\alpha=0\) and \(\alpha=1/2\), define a law for \(U\) by assigning mass proportional to \(e^{-4(k+\alpha)^2}\) at \(8(k+\alpha)\) for every \(k\in\mathbb Z\). For every integer \(n\), both laws satisfy
\[
\mathbb E_\alpha e^{nU}
=\frac{\sum_k e^{-4(k+\alpha)^2+8n(k+\alpha)}}{\sum_k e^{-4(k+\alpha)^2}}
=e^{4n^2}.
\]
Completing the square reindexes the numerator by the integer \(n\). This is also the exponential moment of \(U\sim N(0,8)\). That Gaussian score law is admissible in the question. Take \(K\) zero off its \(77\) entry and set \(K_{77}=8\cdot64\cdot49/\|q_t\|^2\). Row \(s\) then has zero scores, and \(q_t^\top k_7/(8\cdot7)\) has variance eight.

Every polynomial in the \(x\)'s is a Laurent polynomial in \(e^U\). Thus the two discrete laws agree on all polynomial contractions, and their \(N\)-weighted pushforwards to \((Z_t,Z_s)\) are positive measures on \([1,\infty)^2\) that agree on every \(m_{ab}\).

Select \(u,v\le6\). For either law the normalized target is
\[
(7\cdot6)^2 I=\mathbb E_\alpha\frac{49}{(6+e^{7U})^2}.
\]
At \(\alpha=0\), the atom at zero alone gives a lower bound greater than \(15/17\), because \(\sum_{k\ge1}e^{-4k^2}<1/15\). At \(\alpha=1/2\), the law is symmetric and \(|U|\ge4\). The normalized target is at most
\[
\frac12\left(\frac{49}{36}+49e^{-56}\right)<\frac34.
\]
This proves the ratio \(>20/17\).

**Proved.** For unrestricted positive measures, there is no cheapest higher polynomial contraction that resolves this ambiguity. Even the full polynomial moment sequence has the ambiguity just exhibited. For the stated conditional Gaussian model, the supplied \(\Gamma\) already resolves it, so the extra contraction count is zero. Even if \(\Gamma\) were withheld, in the Gaussian class the indexed one- and two-factor means identify it through
\[
\Gamma_{ij}=\log\!\left(\frac{\mathbb E[x_i x_j]}{\mathbb E[x_i]\,\mathbb E[x_j]}\right).
\]
The discrete witnesses establish the limitation of a certificate based only on positivity and polynomial moments. They share the Gaussian polynomial moments while having different score laws.

## 5. Algorithm and cost

**Proved.** For each pair and query node, compute (3) and use (9) when the same-row intervals are available. Intersect the resulting brackets and stop if the outward-rounded relative width is already at most \(10^{-3}\). Otherwise compute (7) and intersect again. The resulting interval has relative width at most \(10^{-3}\), with the stronger \(5/8192\) bound whenever cubature is used.

The following counts are arithmetic operation and exponential-evaluation counts. They use direct summation and a dense coefficient array.

| Step | Cost per pair and query node |
|---|---:|
| All 15 mixed moments | \(O\!\left(\sum_{a+b\le4}t^{2+a}s^{2+b}\right)\) |
| Same-row interval combination, once the row intervals are known | \(O(t^2s^2)\) |
| Joint score factorization | \(O((t+s)^3)\) |
| Cubature | \(O\!\left((2J+1)^r[(t+s)r+t^2s^2]\right)\) |

For one numerator monomial, the mixed-moment cost drops to \(O(\sum_{a+b\le4}t^a s^b)\), and the grid cost per point drops to \(O((t+s)r)\). The cross-block maximum in (9) can be obtained in \(O(t^2s)\) by taking the range over \(j\) of \(B_{ij}-B_{kj}\) for every \(i,k\). The same-row intervals can be reused across pairs. The cubature needs only real-score evaluation, row sums, and the original four-index contraction at each grid point. Its node count is separate from the number of position indices in a contraction.

For \(T=256\), sum these costs over \(1\le s<t\le256\), giving \(32{,}640\) unordered pairs per query node. In particular, with \(J_*=\max J\) over pairs requiring cubature, the total fallback cost has the upper bound
\[
O\!\left(
32640\left[512^3+(2J_*+1)^{509}(512\cdot509+256^4)\right]\right).
\]
The actual sum with each pair's \(r\) and \(J\) is more informative. At distinct short prefixes of length at most eight, \(r\le13\). In (6) one can take \(\kappa=\lceil\sqrt r\max(1,2\sigma)\rceil\) or use the actual row norms of \(A\). Also \(C/\ell\le 2t^2s^2e^{2\sigma^2}\), which follows from \(M_t,M_s\le e^{\sigma^2/2}\) and \(\bar\beta\ge C/(t^2s^2)\).

**Numerical illustration.** Even at \(K=I\), \(t=7,s=6\), \(r=11\), and query squared norms at most \(26\), the conservative choices \(\kappa=5\), \(\ell=\bar\beta/8\), and \(R=9\) are valid and give \(h=4/55\). That grid contains \(249^{11}\) points. The guaranteed fallback is therefore a mathematical certificate rather than a practical all-pairs computation at those settings. The low-order tests provide the inexpensive certificates, and their actual success rate at the quoted query nodes requires the corresponding \(K\) and query vectors.