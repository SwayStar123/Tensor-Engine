**proved.** Adam’s stationary mean response can be computed exactly for Gaussian noise. That response gives a local drift, but the finite-horizon risk also depends on the variance and temporal dependence of the updates. In particular, there is no universal factor-of-two guarantee for an initialization-frozen preconditioner under the assumptions in the question. This fails even on a noiseless diagonal quadratic when the preconditioner is calibrated to the initial gradient magnitudes.

I use \(s=1,\ldots,S\), with \(x_s=\theta_s-\theta^*\) denoting the error **after** update \(s\), so that \(g_s=Hx_{s-1}+\xi_s\). Set \(p=\beta_1\), \(q=\beta_2\), and \(\Gamma=\Sigma/B\). Unless stated otherwise, the moments start at zero. When \(\epsilon=0\), I use the convention \(0/0=0\) for a coordinate whose two moments vanish.

## 1. The stationary response and the coordinate bound

### Exact Gaussian response

**proved.** Consider one coordinate with a fixed mean \(\mu\), independent Gaussian noise of variance \(\sigma^2>0\), and an infinite stationary history. Write
\[
r=\mu/\sigma,\qquad
a_k=(1-p)p^k,\qquad b_k=(1-q)q^k,\qquad X_k=r+Z_k,
\]
where the \(Z_k\) are independent standard normals. Then \(M=\sum_{k\ge0}a_kX_k\) and \(V=\sum_{k\ge0}b_kX_k^2\) are the stationary moments in units of \(\sigma\) and \(\sigma^2\). For \(0<q<1\), define
\[
 L(t)=\prod_{k\ge0}(1+2tb_k)^{-1/2},\qquad
 D(t)=\sum_{k\ge0}\frac{tb_k}{1+2tb_k},\qquad
 A(t)=\sum_{k\ge0}\frac{a_k}{1+2tb_k}.
\]
The response at \(\epsilon=0\) is
\[
\boxed{\displaystyle
 F(r)=\mathbb E\frac{M}{\sqrt V}
 =\frac{r}{\sqrt\pi}\int_0^\infty
 t^{-1/2}L(t)A(t)e^{-r^2D(t)}\,dt .}
\tag{1}
\]

To derive it, completing the square gives
\[
 \mathbb E e^{-tbX^2}
 =\frac{e^{-tbr^2/(1+2tb)}}{\sqrt{1+2tb}},
 \qquad
 \mathbb E[Xe^{-tbX^2}]
 =\frac{r}{1+2tb}\mathbb E e^{-tbX^2}.
\]
Multiply over the independent coordinates of the history, then use
\(v^{-1/2}=\pi^{-1/2}\int_0^\infty t^{-1/2}e^{-tv}\,dt\).
For absolute integrability, the following bound also serves for the estimates below. For \(N>2j\),
\[
 \mathbb E V^{-j}\le I_j(N,q)
 :=\frac{\Gamma_{\!E}(N/2-j)}
 {2^j\,\Gamma_{\!E}(N/2)\,b_{N-1}^{\,j}},
\tag{2}
\]
where \(\Gamma_{\!E}\) is the gamma function. Indeed, \(V\ge b_{N-1}\sum_{k<N}X_k^2\). The Laplace transform of that sum is at most \((1+2t)^{-N/2}\), and integrating it against \(t^{j-1}/\Gamma_{\!E}(j)\) gives (2). Cauchy–Schwarz now gives \(\mathbb E|M|/\sqrt V<\infty\).

For \(\epsilon>0\), replace \(t^{-1/2}/\sqrt\pi\) in (1) by
\[
 W_\delta(t)=\frac{1}{\sqrt{\pi t}}
       -\delta e^{\delta^2t}\operatorname{erfc}(\delta\sqrt t),
 \qquad \delta=\epsilon/\sigma.
\]
In fact, \(1/(\sqrt v+\delta)=\int_0^\infty e^{-tv}W_\delta(t)\,dt\). To see this, integrate \(e^{-u\sqrt v}\) against \(e^{-\delta u}\,du\), use the Gaussian integral representation of \(e^{-u\sqrt v}\) with density \(u e^{-u^2/(4t)}/(2\sqrt\pi\,t^{3/2})\), and integrate by parts in \(u\). In particular \(0\le W_\delta(t)\le 1/\sqrt{\pi t}\). At a fixed \(r\) the change from \(\epsilon=0\) is at most
\[
 \delta\sqrt{r^2+\sum_k a_k^2}\,\sqrt{I_2(6,q)}.
\]
This follows from \(|1/\sqrt V-1/(\sqrt V+\delta)|\le\delta/V\) and Cauchy–Schwarz.

### The two limits and the transition

**proved.** The noise-dominated slope is
\[
 c(p,q)=\frac1{\sqrt\pi}\int_0^\infty t^{-1/2}L(t)A(t)\,dt>0 .
\]
For every real \(r\),
\[
 |F(r)-c(p,q)r|
 \le \tfrac12 I_{3/2}(4,q)|r|^3 .
\tag{3}
\]
Indeed, \(D(t)\le t\), \(A(t)\le1\), and \(1-e^{-z}\le z\). The integral bounding the cubic remainder is at most \(\tfrac12\mathbb E[V^{-3/2}]\) at \(r=0\). The same bound holds with \(\epsilon>0\) and the slope computed using \(W_\delta\). Equation (1) gives the whole transition. In particular \(F\) is odd, and \(F(r)/r\) is positive and decreasing for \(r>0\), by the nonnegative integrand and the factor \(e^{-r^2D(t)}\).

**proved.** For \(r\ge1\), let
\[
 \kappa=\sum_kb_k^2=\frac{1-q}{1+q},\qquad
 \tau=\sum_ka_kb_k=\frac{(1-p)(1-q)}{1-pq}.
\]
At \(\epsilon=0\),
\[
 \left|F(r)-1-\frac{-1/2+3\kappa/2-\tau}{r^2}\right|
 \le \frac{K(q)}{r^3},\qquad
 K(q)=900+4^4\sqrt{105}\,[9+(1+3^{1/4})I_2(6,q)^{1/4}].
\tag{4}
\]
Oddness gives the negative-signal limit. The coefficient in (4) can be positive. For example, \(p=0.9,\ q=0.1\) gives a positive coefficient, so the mean response can approach \(1\) from above.

For the derivation, write \(Z_a=\sum a_kZ_k\), \(Z_b=\sum b_kZ_k\), and \(W=\sum b_kZ_k^2\). Expand \((r+Z_a)/\sqrt{r^2+2rZ_b+W}\) on \(G=\{\sqrt W\le r/4\}\). With \(u=2Z_b/r+W/r^2\) and \(|u|\le9/16\), Taylor’s formula gives the polynomial
\[
 P=1+\frac{Z_a-Z_b}{r}+
 \frac{-W/2+3Z_b^2/2-Z_aZ_b}{r^2}.
\]
The third-order remainder in \((1+u)^{-1/2}\) is at most \(16|u|^3\). Using \(|Z_b|\le\sqrt W\), the error after multiplication by \(1+Z_a/r\) is at most \((200W^{3/2}+52|Z_a|W)/r^3\) on \(G\). Its expectation is below \(900/r^3\), since \(\mathbb EW^3\le15\), \(\mathbb EW^2\le3\), and \(\mathbb EZ_a^2\le1\). On \(G^c\), Markov’s inequality gives \(\mathbb P(G^c)\le105\,4^8/r^8\). Also \(\|P\|_2<9\) and
\(\|M/\sqrt V\|_2\le(r+3^{1/4})I_2(6,q)^{1/4}\).
Cauchy–Schwarz gives the remaining term in (4). Taking expectations of \(P\) gives the coefficient, since \(\mathbb EW=1\), \(\mathbb EZ_b^2=\kappa\), and \(\mathbb EZ_aZ_b=\tau\).

**proved.** The slow-\(v\) approximation has a uniform absolute error in \(r\):
\[
 \left|F(r)-\frac{r}{\sqrt{1+r^2}}\right|
 \le 120^{1/4}\left(\frac{36}{8q^{10}}\right)^{1/4}
 \sqrt{\frac{1-q}{1+q}} .
\tag{5}
\]
The same error bound applies to the approximation \(r/(\sqrt{1+r^2}+\delta)\) when \(\epsilon>0\). For the proof, put \(d_0=1+r^2\). Then
\[
 \left|V^{-1/2}-d_0^{-1/2}\right|
 \le \frac{|V-d_0|}{d_0\sqrt V}.
\]
Adding \(\delta\) to both square-root denominators only reduces their difference. Hölder’s inequality with exponents \(2,4,4\) bounds the response error by
\(\|M\|_2\|V-d_0\|_4(\mathbb EV^{-2})^{1/4}/d_0\).
A centered squared \(N(r,1)\) variable has variance \(2+4r^2\) and fourth moment \(48r^4+240r^2+60\). The latter is at least three times the variance squared. Expanding the fourth moment of the independent weighted sum gives
\(\|V-d_0\|_4^4\le120\kappa^2d_0^2\). For the inverse moment, group the history into blocks of six with block weights \(w_j\). Every weight within a block is at least \(q^5w_j/6\). Apply convexity of \(v\mapsto v^{-2}\) to the resulting weighted sum of six-term block averages. Each block sum has inverse second moment at most \(1/8\), by the same Laplace calculation as in (2). Thus \(\mathbb EV^{-2}\le36/(8q^{10})\), which proves (5).

The noise-dominated slope itself converges to \(1\) as \(q\uparrow1\). More explicitly, with \(J=36/(8q^{10})\),
\[
 |c(p,q)-1|\le \sqrt{2\kappa}\,J^{1/4}+\tau J^{3/4}.
\]
Use \(1-A(t)\le 2t\tau\) in the slope integral. The resulting error from replacing \(A\) by \(1\) is at most \(\tau\mathbb EV^{-3/2}\) at \(r=0\). The error from replacing \(\mathbb EV^{-1/2}\) by \(1\) is at most \(\sqrt{2\kappa}(\mathbb EV^{-1})^{1/2}\).

### When the mean moves

**proved.** For a deterministic history of standardized means \(r_k\), the same integral gives the exact response after replacing \(rA(t)\) and \(r^2D(t)\) by
\[
 \sum_k\frac{a_kr_k}{1+2tb_k},
 \qquad
 \sum_k\frac{tb_kr_k^2}{1+2tb_k},
\tag{6}
\]
respectively. This gives separate memory kernels for the mean and the second moment. At the all-zero mean history, the linear coefficient of \(r_k\) is the integral of \(a_k t^{-1/2}L(t)/( \sqrt\pi(1+2tb_k))\). The coefficients sum to \(c(p,q)\).

Suppose \(p^2<q\) and \(|r_k-r_0|\le \ell k\). The change in response when the history in (6) is replaced by the constant \(r_0\) is at most
\[
 \ell\, I_1(3,q)^{1/2}
 \left[\frac p{1-p}+C\frac{\sqrt{q(1+q)}}{1-q}\right],
 \qquad
 C=\frac{1-p}{\sqrt{(1-q)(1-p^2/q)}}.
\tag{7}
\]
Couple the two histories using the same noise. Their first moments differ by at most \(\sum a_k\ell k\), and their square-root second moments differ by at most \((\sum b_k\ell^2k^2)^{1/2}\), by the reverse triangle inequality. Subtract the normalized updates using the constant-history denominator and bound the moving-history normalized update by \(C\). Taking expectations and applying (2) proves (7). Formula (6) assumes a prescribed history. In Adam, \(Hx_{s-1}\) depends on earlier noises, so conditioning on the realized mean history generally changes the law of those noises.

### When steps really are bounded

**proved.** For \(q>0\), define the bias-corrected finite-history weights
\[
 a_{s,k}=\frac{(1-p)p^k}{1-p^s},\qquad
 b_{s,k}=\frac{(1-q)q^k}{1-q^s},\qquad 0\le k<s.
\]
The sharp uniform bound at step \(s\) for \(\epsilon=0\) is
\[
 \frac{|\widehat m_{s,i}|}{\sqrt{\widehat v_{s,i}}}
 \le C_s,\qquad C_s^2=\sum_{k<s}\frac{a_{s,k}^2}{b_{s,k}} .
\tag{8}
\]
It follows by weighted Cauchy–Schwarz, with equality for a history proportional to \(a_{s,k}/b_{s,k}\). Adding \(\epsilon\) preserves the bound and leaves the supremum unchanged by scaling that history. If \(p^2<q\), then \(C_s\le C\) from (7). With \(u=p^2/q\), the ratio \(C_s^2/C^2\) is \((1-q^s)(1-u^s)/(1-p^s)^2\le1\) because \(q^s+u^s\ge2p^s\). At \(p^2=q>0\), the sharp bound grows as \(\sqrt{s}\), and at \(p^2>q>0\) it grows geometrically. These statements follow directly by summing the geometric series in (8).

If \(p=q=0\), the step bound is \(1\) in units of \(\eta_s\). For Gaussian noise and \(\epsilon=0\), \(F(r)=2\Phi(r)-1\). Its cubic error about zero is at most \(\sqrt{2/\pi}|r|^3/6\), by integrating \(0\le1-e^{-t^2/2}\le t^2/2\). For \(r>0\), \(1-F(r)\le\sqrt{2/\pi}\,e^{-r^2/2}/r\), by integrating the Gaussian tail. If \(q=0<p\), the lagged numerator can remain nonzero while the current gradient approaches zero. There is no uniform step bound from step two onward, even with positive \(\epsilon\) and unrestricted gradients. For \(\epsilon=0\), the Gaussian stationary ratio has infinite positive and negative parts. The lagged numerator is an independent nondegenerate Gaussian, and \(\mathbb E|r+Z|^{-1}=\infty\). For \(\sigma=0\) and a fixed nonzero gradient, the stationary direction is simply \(\mu/(|\mu|+\epsilon)\).

## 2. Finite-horizon risk and the learning rate

### What the drift identifies

**proved.** Put \(U_s=\widehat m_s/(\sqrt{\widehat v_s}+\epsilon)\). The exact one-step risk identity is
\[
 \mathbb E R(x_s)-\mathbb E R(x_{s-1})
 =-\eta_s\mathbb E[(Hx_{s-1})^\top U_s]
   +\frac{\eta_s^2}{2}\mathbb E[U_s^\top H U_s].
\tag{9}
\]
This follows by expansion of the quadratic. Even a correct conditional mean for \(U_s\) leaves the second term to be computed. Its covariance across time also affects subsequent steps. With a specified full noise law, iterating Adam on \((x,m,v)\) and integrating \(\tfrac12x_S^\top Hx_S\) over the product law of the innovations is an exact finite-horizon formula. Covariance alone cannot identify that risk. The one-step example below gives different optimal rates for the same covariance and initial signal-to-noise ratio.

### A state-carrying formula with a finite-horizon error bound

**proved.** The following linear comparison covers noise-dominated coordinates, signal-dominated coordinates whose gradient has moved little during the window, and mixtures of the two. It works in Adam’s coordinate system for any positive definite \(H\). The linear part can then be analyzed in its own eigenbasis. Classifying the eigenvectors of \(H\) alone generally leaves out Adam’s coordinate dependence.

Write \(\mu_i^0=(Hx_0)_i\), \(\sigma_i^2=\Gamma_{ii}\). On noise-dominated coordinates put \(D_{ii}=1/(\sigma_i+\epsilon)\) and \(u_i=0\), taking \(\sigma_i>0\). On signal-dominated coordinates put \(D_{ii}=0\) and \(u_i=\mu_i^0/(|\mu_i^0|+\epsilon)\), taking \(\mu_i^0\ne0\). The comparison update uses direction \(D\widehat m_s+u\), with the momentum state carried forward. Define \(k_s=\eta_s/(1-p^s)\), and let \(J_x=(I\ \ 0)\). The update matrix and noise input matrix on the state \((x,m)\) are
\[
 T_s=
 \begin{pmatrix}
 I-k_s(1-p)DH & -k_spD\\
 (1-p)H & pI
 \end{pmatrix},
 \qquad
 B_s=(1-p)\binom{-k_sD}{I}.
\]
There is also a deterministic input \(-\eta_s\binom u0\). Write \(\Phi_{S,s}=T_S\cdots T_{s+1}\), with the empty product equal to the identity. Then the comparison risk is
\[
\begin{aligned}
 \bar x_S
 &=J_x\Phi_{S,0}\binom{x_0}{0}
   -\sum_{s=1}^S\eta_s J_x\Phi_{S,s}\binom u0,\\
 G_s&=J_x\Phi_{S,s}B_s,\\
 \bar R_S
 &=\tfrac12\bar x_S^\top H\bar x_S
   +\tfrac12\sum_{s=1}^S\operatorname{tr}(H G_s\Gamma G_s^\top).
\end{aligned}
\tag{10}
\]
Substituting the momentum recursion gives \(T_s,B_s\). Iterating the resulting affine system and using the independence and mean zero of the innovations gives (10). Thus the variance term includes momentum and any warmup or cosine multipliers. For a fixed schedule shape \(\eta_s=w_s\eta\), \(\bar R_S\) is a polynomial of degree at most \(2S\). Its minimizers over \(\eta\ge0\) are obtained by comparing zero and the positive real roots of \(\bar R_S'(\eta)\). A constant polynomial gives a tie at every rate. A nonconstant polynomial bounded below on \([0,\infty)\) tends to \(+\infty\) there, which justifies this procedure.

Here is an explicit bound on the error in using (10) for Adam. Use any valid \(C_s\) from (8), and suppose the coordinate noises are Gaussian for the noise-dominated estimate. Put
\[
 L_{i,s}=\left(\sum_j|H_{ij}|\right)\sum_{t<s}\eta_t C_t,\qquad
 \kappa_s=\sum_{k<s}b_{s,k}^2
 =\frac{1-q}{1+q}\frac{1+q^s}{1-q^s}.
\]
For \(q=0=p\), use \(a_{s,0}=b_{s,0}=C_s=1\), with all other weights zero. The normalized-direction error \(e_s=U_s-D\widehat m_s-u\) satisfies \(\|e_{s,i}\|_{L^2}\le E_{i,s}\), where
\[
 E_{i,s}=
 \begin{cases}
 \displaystyle
 C_s\frac{|\mu_i^0|+L_{i,s}+\sigma_i\sqrt{2\kappa_s}}
 {\sigma_i+\epsilon},
 & i\text{ noise-dominated},\\[6pt]
 \displaystyle
 \frac{L_{i,s}+\sigma_i(\sum_{k<s}a_{s,k}^2)^{1/2}
                  +C_s(L_{i,s}+\sigma_i)}
 {|\mu_i^0|+\epsilon},
 & i\text{ signal-dominated}.
 \end{cases}
\tag{11}
\]
In fact, (8) bounds the change in the true mean gradient at every time through \(s\) by \(L_{i,s}\). For the first line, subtract \(m/(\sigma_i+\epsilon)\) from \(U\) and use
\(U-m/(\sigma_i+\epsilon)=U(\sigma_i-\sqrt{\widehat v})/(\sigma_i+\epsilon)\).
The reverse triangle inequality bounds the difference between \(\sqrt{\widehat v}\) and the square root of the weighted noise squares by \(|\mu_i^0|+L_{i,s}\). The weighted noise squares have variance \(2\sigma_i^4\kappa_s\), and \(|\sqrt z-\sigma_i|\le |z-\sigma_i^2|/\sigma_i\). For the second line, the numerator of the direction difference over \(|\mu_i^0|+\epsilon\) is
\[
 (\widehat m-\mu_i^0)+U(|\mu_i^0|-\sqrt{\widehat v}).
\]
The \(L^2\) bounds for the two parenthesized terms are \(L_{i,s}+\sigma_i(\sum a_{s,k}^2)^{1/2}\) and \(L_{i,s}+\sigma_i\). The first uses independence of the innovations and the second uses the reverse triangle inequality in the weighted norm. This line needs only the specified covariance.

Couple the two runs with the same innovations. In the recursion for their state difference the sole extra input is \(-\eta_s\binom{e_s}{0}\). Therefore, putting
\[
 \mathcal E_S=\sum_{s=1}^S
 \eta_s\,\|H^{1/2}J_x\Phi_{S,s}J_x^\top\|_{\rm op}
       \left(\sum_i E_{i,s}^2\right)^{1/2},
\]
gives
\[
 \boxed{\quad
 |R_S(\eta)-\bar R_S(\eta)|
 \le \sqrt{2\bar R_S(\eta)}\,\mathcal E_S+\tfrac12\mathcal E_S^2 .
 \quad}
\tag{12}
\]
This follows by expanding the squared risk norm and applying Cauchy–Schwarz. The bound makes the required horizon conditions explicit. In particular \(\kappa_1=1\), however close \(q\) is to \(1\). Slow \(v\) with a zero initial moment leaves a noisy denominator at the first update.

**proved.** In the all-noise comparison with \(p=0\) and constant \(\eta\), set \(A=D^{1/2}HD^{1/2}\), let its eigenvalues be \(\lambda_j\), and let \(y_0=D^{-1/2}x_0\) and \(D^{1/2}\Gamma D^{1/2}\) be expressed in that eigenbasis. Denote the latter matrix’s diagonal entries by \(\gamma_j\). Equation (10) becomes
\[
 \bar R_S(\eta)=\frac12\sum_j\lambda_j
 \left[(1-\eta\lambda_j)^{2S}y_{0,j}^2
 +\eta^2\gamma_j\sum_{k=0}^{S-1}(1-\eta\lambda_j)^{2k}\right].
\tag{13}
\]
The eigenbasis recursion is \(y_{s,j}=(1-\eta\lambda_j)y_{s-1,j}-\eta\zeta_{s,j}\) with noise variance \(\gamma_j\). This yields the two terms. For one update the minimizer is
\[
 \bar\eta_*=
 \frac{\sum_j\lambda_j^2y_{0,j}^2}
 {\sum_j\lambda_j^3y_{0,j}^2+\sum_j\lambda_j\gamma_j},
\]
when the denominator is positive. In the all-signal comparison, with \(W=\sum_s w_s>0\), (10) instead reduces to
\[
 \bar R_S(\eta)=\tfrac12\|x_0-\eta W u\|_H^2,\qquad
 \bar\eta_*=\frac{x_0^\top Hu}{W u^\top H u}.
\tag{14}
\]
The numerator is positive when \(u\ne0\), since it is \(\sum_i \mu_i^0u_i\). If (11) controls the comparison only on an interval, minimize (14) on that interval by clipping its displayed minimizer. Crossing a sign boundary can take the run outside the interval on which this approximation is accurate.

**heuristic.** A quasistatic drift model at \(\epsilon=0\) gives the coordinate preconditioner
\[
 P_{ii}(x)=
 \begin{cases}
 F((Hx)_i/\sigma_i)/(Hx)_i,&(Hx)_i\ne0,\\
 c(p,q)/\sigma_i,&(Hx)_i=0.
 \end{cases}
\]
Its predicted local mean drift is \(-P(x)Hx\). The matrix from the noise-dominated linearization is \(\operatorname{diag}(c/\sigma_i)H\). This uses the stationary slope from (3). Equation (10) uses the second-moment approximation from (5) and keeps the momentum and noise state. A risk calculation that uses the quasistatic drift alone drops the second moment in (9), even if it uses the exact integral (1).

### Which stability limits are real?

**proved.** Under (8), for any noise realization,
\[
 R(x_S)\le\frac{\lambda_{\max}(H)}2
 \left(\|x_0\|_2+\sqrt d\sum_{s=1}^S\eta_s C_s\right)^2 .
\tag{15}
\]
Sum the bounded increments and apply the largest-eigenvalue bound for \(H\). This finite-horizon bound has no inverse power of an initial second moment. At the first step, the exact direction is \(g_1/(|g_1|+\epsilon)\) coordinatewise, with both bias corrections canceling. An arbitrarily small nonzero first gradient at \(\epsilon=0\) gives a unit normalized step in that coordinate.

**proved.** For the constant-rate linear comparison with \(D\succ0\), the late-time momentum matrix in a direction of \(D^{1/2}HD^{1/2}\) with eigenvalue \(\lambda\) has characteristic polynomial
\[
 z^2-\bigl[1+p-(1-p)\eta\lambda\bigr]z+p.
\tag{16}
\]
Its roots are strictly inside the unit circle exactly when
\[
 0<(1-p)\eta\lambda<2(1+p).
\tag{17}
\]
The determinant is \(p\) and the trace is the bracket in (16). Complex roots have modulus \(\sqrt p\). For real roots, their product is \(p<1\), and positivity of the polynomial at \(1\) and \(-1\) is precisely the condition that neither root is on or beyond those endpoints. For the instantaneous quasistatic mean map, the corresponding strict linear stability interval is \(0<\eta<2/\lambda_{\max}(D_c^{1/2}HD_c^{1/2})\), with \(D_c=\operatorname{diag}(c/\sigma_i)\). This is the eigenvalue test on \(I-\eta D_cH\).

**proved.** For deterministic Adam with \(\epsilon>0\), the autonomous late-time state map has a genuine local linear stability interval at the optimum:
\[
 0<\eta<
 \frac{2\epsilon(1+p)}{(1-p)\lambda_{\max}(H)}.
\tag{18}
\]
Near the zero state, the update in \(x\) has linear part \(-\eta m_s/\epsilon\). The error is bounded in norm by \(\eta\|m_s\|_2\|\sqrt{v_s}\|_\infty/\epsilon^2\), which is of higher order in the state. The \(v\) block has linear part \(qI\). Apply (16) with \(\lambda=\lambda_j(H)/\epsilon\). Strictly inside the interval a norm can be chosen in which the linear map contracts, and the higher-order remainder preserves contraction sufficiently near zero. Strictly above it the linearization has an unstable eigenvalue. The root test alone leaves the equality case open. In one dimension with curvature \(h\), an autonomous two-cycle exists strictly above the threshold. Its \(x\) values are \(\pm a\) with
\[
 a=\frac{\eta(1-p)}{2(1+p)}-\frac{\epsilon}{h}>0.
\]
Indeed, \(v=h^2a^2\) is constant, the alternating momentum has magnitude \(ha(1-p)/(1+p)\), and the resulting step has length \(2a\). For \(p=0\) this is also an exact cycle with bias corrections and zero initial moments, since every squared gradient is the same.

**proved.** At \(\epsilon=0\), a finite nonzero constant rate need not yield convergence even on the simplest deterministic quadratic. For \(p=q=0\) in one dimension, the map is \(x\mapsto x-\eta\operatorname{sign}(x)\). It reaches zero if \(|x_0|\) is an integer multiple of \(\eta\); otherwise it reaches a two-cycle. With Gaussian noise of variance \(\sigma^2>0\), the same algorithm has uniformly bounded expected risk for **every** finite \(\eta>0\). To see this, put \(t=\log(\sqrt3)/\eta\) and \(a_0=\max(\eta,2\sigma/h)\). For \(|x|\ge a_0\), the step moves toward zero with probability at least \(3/4\), by the variance bound on the noise tail. Thus
\[
 \mathbb E[e^{t|x'|}\mid x]\le(\sqrt3/2)e^{t|x|}.
\]
For \(|x|<a_0\), the next exponential is at most \(e^{t(a_0+\eta)}\). Iteration and \(x^2\le 2e^{t|x|}/t^2\) give
\[
 \sup_s\mathbb E R(x_s)
 \le \frac h{t^2}
 \left(e^{t|x_0|}+\frac{e^{t(a_0+\eta)}}{1-\sqrt3/2}\right).
\]
The local linear drift test, bounded stochastic risk, and convergence to the exact minimizer are distinct stability questions.

## 3. When initialization freezing predicts the optimum

**proved.** With arbitrary calibration \(v_0\), a guarantee based only on the initial signal-to-noise ratios, \(S\), and \(q\) is impossible. Multiplying the calibrated \(v_0\) by \(a^2\), with \(a>0\), divides \(P_0\) by \(a\), so it multiplies every positive optimal rate in the frozen model by \(a\). None of the proposed criterion’s inputs changes. Under zero initialization the literal \(P_0=\operatorname{diag}(1/\sqrt{v_0})\) is undefined.

**proved.** A factor-of-two criterion is available with specified calibration and additional hypotheses. Take \(S=1\), diagonal \(H\), \(\epsilon=0\), Gaussian noise, and \(P_{0,ii}=(|\mu_i^0|^2+\sigma_i^2)^{-1/2}\). Coordinates with both quantities zero can be omitted. For every \(p,q\), and every initial signal-to-noise ratio, the optimal frozen rate \(\eta_F\) and the optimal Adam rate \(\eta_A\) satisfy
\[
 \frac{\eta_A}{\sqrt2}\le\eta_F\le
 \frac{6}{5}\sqrt{\frac{\pi}{2}}\ \eta_A<2\eta_A
 \qquad(\eta_A>0).
\tag{19}
\]
For one update the two direction distributions have coordinatewise second moment \(1\). Because \(H\) is diagonal, the rate minimizers have the same denominator \(\sum_i H_{ii}\) over active coordinates. Their numerators are weighted sums with weights \(|\mu_i^0|\) and factors \(f(r)=r/\sqrt{1+r^2}\) and \(g(r)=2\Phi(r)-1\), respectively, where \(r=|\mu_i^0|/\sigma_i\). For \(r\ge0\),
\[
 \tfrac56\sqrt{2/\pi}\min(r,1)\le g(r)\le\min(r,1),\qquad
 \min(r,1)/\sqrt2\le f(r)\le\min(r,1).
\]
The lower bound on \(g\) follows by integrating \(e^{-t^2/2}\ge1-t^2/2\) on \([0,1]\) and using concavity before \(1\) and monotonicity after \(1\). These inequalities imply (19). Deterministic coordinates follow by taking the infinite-ratio limit.

**proved.** Even population calibration gives no such one-step guarantee under the original covariance-only hypothesis. Take \(H=x_0=1\), \(\sigma=1\), and let the gradient be
\[
 G=\begin{cases}
 1+\sqrt{(1-a)/a},&\text{with probability }a,\\
 1-\sqrt{a/(1-a)},&\text{with probability }1-a,
 \end{cases}
 \qquad a>1/2.
\]
It has mean \(1\) and variance \(1\). With \(S=1,\epsilon=0\), Adam uses \(\operatorname{sign}(G)\), so (9) gives \(\eta_A=2a-1\). Population-calibrated SGD uses \(G/\sqrt2\), so \(\eta_F=1/\sqrt2\). Their ratio diverges as \(a\downarrow1/2\), at the fixed initial signal-to-noise ratio \(1\).

**proved.** Freezing can also underestimate the rate by an arbitrarily large factor at **infinite** initial signal-to-noise ratio. Take \(H=I_2\), \(x_0=(1,\delta)\) with \(0<\delta<1/2\), no noise, \(p=q=\epsilon=0\), constant rate, and fixed \(S\ge2\). Population calibration gives \(P_0=\operatorname{diag}(1,1/\delta)\). The frozen risk is
\[
 \tfrac12\bigl[(1-\eta)^{2S}+\delta^2(1-\eta/\delta)^{2S}\bigr].
\]
It is strictly convex, with its minimizer between \(\delta\) and \(1\). Setting its derivative to zero gives
\[
 \eta_F=\frac{1+\delta^{1/(2S-1)}}{1+\delta^{1/(2S-1)-1}}
 \longrightarrow0 .
\]
For Adam, any \(\eta\le1/(2S)\) leaves the first coordinate at least \(1/2\), so the risk is at least \(1/8\). At \(\eta=1/S\) the first coordinate reaches zero, and the second finishes with magnitude at most \(1/S\). For \(S=2\) it finishes at \(\delta<1/2\). In both cases the risk is strictly below \(1/8\). A minimizer exists because away from finitely many exact-hit rates the coordinates are affine in \(\eta\), and at an exact hit the associated coordinate has risk zero, making the total risk lower semicontinuous. At sufficiently large rates the even-\(S\) run returns to \(x_0\), while the odd-\(S\) risk grows without bound. Consequently \(\eta_A>1/(2S)\) and \(\eta_F/\eta_A\to0\). The small coordinate sets the frozen-model rate, although its actual Adam step has the same bound as the large coordinate’s.

**proved.** A general finite-window certificate can use gradient movement and the risk gap at the frozen optimum. For Gaussian noise, calibrate \(d_i=\sqrt{|\mu_i^0|^2+\sigma_i^2}>0\) and use \(D_{ii}=1/(d_i+\epsilon)\), \(u=0\) in (10). The error bounds (11)–(12) hold with
\[
 E_{i,s}= \frac{C_s}{d_i+\epsilon}
 \left[L_{i,s}+
 \frac{\sqrt{\kappa_s(2\sigma_i^4+4|\mu_i^0|^2\sigma_i^2)}}{d_i}\right].
\tag{20}
\]
Use the reverse triangle inequality to remove the gradient movement, then bound the square-root error of the weighted \((\mu_i^0+\xi_{s-k,i})^2\) by the squared-moment error divided by \(d_i\). The displayed variance follows by expanding the square of a Gaussian. If \(\Delta(\eta)\) is the right side of (12) and \(\eta_F>0\) minimizes the frozen risk, a sufficient factor-of-two condition on a search interval is
\[
 \bar R_S(\eta)-\bar R_S(\eta_F)>\Delta(\eta)+\Delta(\eta_F)
 \quad\text{for every }\eta\text{ in the interval outside }
 [\eta_F/2,2\eta_F].
\tag{21}
\]
Compare the lower bound on true risk at \(\eta\) with the upper bound at \(\eta_F\). The certificate is global if the comparison covers the entire rate domain, or if the omitted rates have separately been excluded. It shows why a small denominator error alone is insufficient for a rate guarantee when the risk curve is flat.

## 4. Frozen-feature softmax cross-entropy

**proved.** For logits \(z_n=X_n\theta\), probabilities \(p_n=\operatorname{softmax}(z_n)\), and empirical mean cross-entropy, the curvature is
\[
 H(\theta)=\frac1n\sum_{\ell=1}^n
 X_\ell^\top\bigl[\operatorname{diag}(p_\ell)-p_\ell p_\ell^\top\bigr]X_\ell .
\tag{22}
\]
Differentiate the per-example gradient \(X_\ell^\top(p_\ell-y_\ell)\). The logit Hessian \(C(p)=\operatorname{diag}(p)-pp^\top\) is positive semidefinite by the variance identity. Its operator norm is at most \(1/2\): the absolute row sum is \(2p_i(1-p_i)\le1/2\). In particular
\[
 0\preceq H(\theta)\preceq\frac1{2n}\sum_\ell X_\ell^\top X_\ell,\qquad
 \|H(\theta)-H(\theta')\|_{\rm op}
 \le L_H\|\theta-\theta'\|_2,\qquad
 L_H=\frac{3}{2n}\sum_\ell\|X_\ell\|_{\rm op}^3.
\]
Integrating the logit Hessian bounds the softmax Lipschitz constant by \(1/2\). The diagonal difference and the two terms in \(pp^\top-p'p'^\top\) give \(\|C(p)-C(p')\|_{\rm op}\le3\|p-p'\|_2\). Applying these inequalities to (22) gives \(L_H\). Taylor integration therefore bounds the error of a quadratic expansion with displacement \(h\) by \(L_H\|h\|_2^3/6\).

**proved.** The pathwise Adam bound (8) is independent of the loss. The Gaussian response calculation applies at a parameter held fixed if the sampled coordinate gradients there are Gaussian. With ordinary finite-data minibatch sampling, the centered noise law generally varies with \(\theta\), and its covariance is the minibatch covariance of the per-example gradients \(X_\ell^\top(p_\ell-y_\ell)\). The exact second-order loss term along a step uses the integrated Hessian along that step. In fact, for \(\Delta=-\eta_sU_s\),
\[
 R(\theta+\Delta)=R(\theta)+\nabla R(\theta)^\top\Delta
    +\int_0^1(1-t)\Delta^\top H(\theta+t\Delta)\Delta\,dt .
\]
This is Taylor’s formula with integral remainder.

**heuristic.** Near a finite minimizer, on identifiable directions and over a window with little change in curvature and in the minibatch gradient law, the quadratic calculation uses the local Hessian (22), the local gradient covariance, and the coordinate response slopes or the slow-\(v\) comparison. In that regime the finite-horizon rate trades off the decaying initial-error term and the accumulated noise term in (10). A frozen initialization rule additionally needs control of how far the run moves and a gap such as (21).

**proved.** Globally there need be no finite optimal rate or bias–noise balance. For a single separable binary example with loss \(R(\theta)=\log(1+e^{-\theta})\), take \(p=q=\epsilon=0\) and no sampling noise. The gradient is strictly negative at every finite \(\theta\), so \(\theta_S=\theta_0+\eta\sum_s w_s\). If the sum of the schedule weights is positive, the risk decreases strictly to zero as \(\eta\to\infty\). The finite-horizon infimum is attained at no finite rate.