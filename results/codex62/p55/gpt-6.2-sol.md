**Proved.** The data-restricted certificate holds with prefactor \(1\). The trained width bound is false under the stated output-loss condition. A single Adam step with a smooth bounded output loss gives \(S^{\rm data}_L\) of order \(\sqrt n\), \(V^{\rm data}_L\) of order \(n\), and \(Z^{\rm data}_{n,L}\) at least of order \(\sqrt n\), with probability tending to one at any sufficiently large fixed depth. The construction selects an affine readout from the initialization and freezes it before training. Independence of the readout and loss from initialization would be an additional hypothesis.

**Proved.** The quadratic term \(V^{\rm data}_L\) remains tight uniformly in width and depth for ReLU at each fixed \(\rho>0\). Uniformity as \(\rho\downarrow0\) fails even at ReLU initialization, at fixed width, when the bound is required uniformly in depth. It fails for both the quadratic certificate and the realized average in the question.

## 1. Data-restricted certificate

**Proved — Lemma 1 (data-restricted certificate).** Assume \(D_a\ge0\), \(\|a^u_j-\mathbf1\|_\infty\le D_a c\), and \(c\le 1/[4(1+D_a)]\). In \(V^{\rm data}_L\), use any \(M_j\ge\|J_{B_j}\|_{\rm op}\), for example the \(M_j\) in the question. Then
\[
 Z^{\rm data}_{n,L}\le
 \exp\!\left(S^{\rm data}_L+8(1+D_a)^2V^{\rm data}_L\right).
\]
For ReLU this bounds all allowable Jacobian products and all one-sided directional transports. It bounds the norm of the classical tangent derivative wherever that derivative exists.

**Proof.** The vector before normalization differs from \(h\) by at most \(2c(1+D_a c)r<r\). Here \(\|B(h)\|\le r\) follows from the branch formula. Thus the normalization is defined. Its derivative takes values in the tangent space at the next stream point.

Fix \(i,u,\ell,m\) and a unit initial tangent. If a Jacobian kills the transported vector, the product on that vector is zero. For every surviving vector the chain rule and homogeneity give
\[
 \log\|T_{m\leftarrow\ell}v_\ell\|
 =\sum_{j=\ell}^{m-1}\log\|J_{G_j}v_j\|,
 \qquad
 v_{j+1}=\frac{J_{G_j}v_j}{\|J_{G_j}v_j\|}.
\]
Apply the given one-block stretch lemma, sum, and take the suprema. The two sums for any surviving path are each bounded by their respective supremum. If every product is zero, the transport bound is trivial. This proof uses no comparison between chordal and intrinsic distances.

For a one-sided direction at a ReLU kink, use diagonal entry \(1\) when the incoming preactivation direction is positive and \(0\) when it is negative. Either entry gives the same directional derivative when that direction is zero. Indeed, if a scalar input is \(s d+o(s)\) with \(s\downarrow0\), its ReLU is \(s\max(d,0)+o(s)\). Applying this expansion successively gives the allowable product for the chosen direction, including the zero-vector case. A classical derivative, when it exists, agrees with these directional derivatives. \(\square\)

## 2. An output loss that steers the next stream

**Proved — Theorem 2 (one-step counterexample).** Fix \(\rho>0\) and \(\kappa_a>0\). Set
\[
 \begin{gathered}
 \phi(x)=\sin(x^2),\qquad b=\min(\kappa_a,1),\qquad
 p=\mathbb P(|G|\ge1),\quad G\sim N(0,1),\\
 \gamma=p/24,\qquad
 m_\rho=\frac{\rho^2}{(\rho^2+64)^{3/2}},\qquad
 d_0=8-2\log 9.
 \end{gathered}
\]
Take any fixed \(L\) with
\[
 c=L^{-1/2}\le
 \min\left\{\frac1{4(1+\kappa_a)},\frac{m_\rho\rho}{544}\right\},
 \qquad \delta=\frac{b c^2\gamma}{16}.
\]
There is a frozen affine readout and a smooth bounded scalar loss for the single deterministic input \(h_0=\mathbf1\) with the following property. Use one bias-corrected Adam step, \(\varepsilon_A=1\), \(\eta_a=bc\), and \(\eta_W=0\). Any of the allowed \(\beta_1,\beta_2\) work. Put
\[
 H_n=\sqrt{2\log n},\qquad R_n=\frac{128}{\rho}\sqrt{6\log n}.
\]
For \(n\ge4\) satisfying
\[
 H_n\le\delta\sqrt n/2,\qquad 3\delta^2 n\ge2\pi,\qquad
 R_n+1\le m_\rho\delta\sqrt n/16,\qquad
 2+2cR_n\le c m_\rho\delta\sqrt n/8,
\]
one has
\[
 \begin{aligned}
 S_L^{\rm data}&\ge \frac{c m_\rho\delta}{16}\sqrt n,\\
 V_L^{\rm data}&\ge \frac{c^2m_\rho^2\delta^2}{256}n,\\
 Z_{n,L}^{\rm data}&\ge \frac{c m_\rho\delta}{16}\sqrt n
 \end{aligned} \tag{1}
\]
with probability at least
\[
 1-\frac{30+12/p+16/(m_\rho^2\rho^2)}{n}
   -\frac{24\sqrt{32}}{p\sqrt n}
   -\frac{2}{n^2}-4e^{-d_0 n}. \tag{2}
\]
All four width conditions hold eventually at each such fixed depth.

### The output adjoint

**Proved — Lemma 2a (assigning the first-stream adjoint).** Let \(w\) be the first row of \(W^0_{a,1}\), viewed as a vector. Write
\[
 Q=B^0_0(h_0)-h_0,\qquad
 X=h_0+cQ,\qquad h_*=N_r(X),\qquad \sigma_0=r/\|X\|.
\]
Let \(P_*\) denote orthogonal projection onto \(T_{h_*}S_r\). There is an output loss for which the gate gradient at layer \(0\) equals
\[
 \frac{\partial\,\ell(f(h_L))}{\partial a_{0,i}}
 =-r Q_i(P_*w)_i. \tag{3}
\]

**Proof.** The initial tangent derivative
\[
 A=T^0_{L\leftarrow1}(h_*)\colon T_{h_*}S_r\longrightarrow T_{h_L^0}S_r
\]
is invertible almost surely. Conditional on layer \(0\), the determinant of its extension to the ambient space that sends \(h_*/r\) to \(h_L^0/r\) is real analytic in the suffix weights. Every normalization is defined on the entire real weight space since the initial gates are \(\mathbf1\) and \(c<1/2\). When the suffix weights are zero, every suffix map on the sphere is the identity, so the determinant is \(1\). For completeness, a nonzero real analytic function on \(\mathbb R^d\) has a null zero set by induction on \(d\). Choose a slice at a last coordinate where the restriction to the first \(d-1\) coordinates is nonzero at some point. Outside the null zero set of that restriction, the one-dimensional sections are nonzero analytic functions and have isolated zeros. Fubini gives the conclusion. The Gaussian weight law has a density.

Write \(e_1\) for the first coordinate vector and choose
\[
 g=-\frac{r}{c\sigma_0}(A^*)^{-1}P_*(W^0_{a,1})^*e_1,\qquad
 f(y)=\langle g,y-h_L^0\rangle,\qquad
 \ell(s)=2+\arctan s .
\]
Freeze \(f\) before taking the gradient. On the null event of a singular \(A\), set \(g=0\). Since \(\ell'(0)=1\), backpropagation through the suffix, including block \(1\), gives exactly
\[
 A^*g=-\frac{r}{c\sigma_0}P_*(W^0_{a,1})^*e_1.
\]
The derivative of \(h_1\) with respect to \(a_0\) is \(c\sigma_0 P_*\operatorname{diag}(Q)\). This proves (3). \(\square\)

**Proved — Scope of the output-loss property.** The chain rule for an output loss requires the adjoint at \(h_1\) to be a pullback by \(A^*\). Here that pullback is onto. The frozen readout selects a terminal adjoint whose pullback exposes the first row of \(W^0_{a,1}\) at layer \(0\). The residual and normalization terms of block \(1\) are included in \(A^*\). There is no derivative through the initialization used to choose \(g\), and the objective during training is a smooth function of \(h_L\) alone. This argument establishes the counterexample for a readout allowed to depend on initialization. It gives no counterexample under an additional independence requirement on the readout and loss.

### The interpolated path

**Proved — Lemma 2b (steering with the tangent projection).** Let \(F_A(s)=s/(1+|s|)\) and put
\[
 d_i=Q_i F_A\big(r Q_i(P_*w)_i\big).
\]
The interpolated stream is \(h_1(u)=N_r(X+ubc^2d)\), and
\[
 \mathbb P(w\cdot d<\gamma r)
 \le \frac{9+12/p}{n}+\frac{24\sqrt{32}}{p\sqrt n}. \tag{4}
\]

**Proof.** At the first bias-corrected Adam step the coordinate update uses \(F_A\) of the gradient. Equation (3) and the oddness of \(F_A\) yield the displayed path. In particular \(\|d\|\le\|Q\|\le2r\).

Conditional on layer \(0\), write \(\xi=rw\), \(q_*=h_*/r\), and \(z=w\cdot h_*=\xi\cdot q_*\). The entries of \(\xi\) are independent standard normals. Define \(\tilde d_i=Q_iF_A(Q_i\xi_i)\). Then
\[
 \frac{w\cdot\tilde d}{r}
 =\frac1n\sum_i\frac{(Q_i\xi_i)^2}{1+|Q_i\xi_i|}.
\]
Conditional on \(W^0_{a,0}\), the coordinates of the unnormalized layer \(0\) branch are centered independent Gaussians of a common variance. If that variance is zero, all \(Q_i=-1\). Otherwise Chebyshev's inequality for the count of negative coordinates gives at least \(n/3\) indices with \(Q_i\le-1\) except with probability \(9/n\). Conditional on those indices, the count with \(|\xi_i|\ge1\) is at least \(pn/6\) except with probability \(12/(pn)\), again by Chebyshev's inequality. Each counted term in the sum is at least \(1/2\), giving \(w\cdot\tilde d/r\ge p/12\).

The function \(F_A\) is \(1\)-Lipschitz. Conditional on layer \(0\), Cauchy–Schwarz gives \(\mathbb E|\xi_i z|\le1\). Hence
\[
 \mathbb E\frac{|w\cdot(d-\tilde d)|}{r}
 \le\frac1n\mathbb E\sum_i Q_i^2 |(q_*)_i|
 \le\frac1n\sqrt{\mathbb E\sum_i Q_i^4}.
\]
The direction of any nonzero initial layer \(0\) branch before normalization is uniform on the unit sphere. A uniform unit vector \(s\) has \(\mathbb E s_i^4=3/[n(n+2)]\). To see this, sign symmetry and rotation by \(45^\circ\) give \(\mathbb E s_i^4=3\mathbb E s_i^2s_j^2\) for \(i\ne j\), and expanding \((\sum_i s_i^2)^2=1\) gives the value. Since \(\|B_0\|\le r\), it follows that \(\mathbb E B_{0,i}^4\le3\) and \(\mathbb E Q_i^4\le32\). Markov's inequality at \(p/24\) proves (4). \(\square\)

### A large signed stretch on the executed path

**Proved — Lemma 2c (large stretch and derivative at layer \(1\)).** Under the conditions of Theorem 2, there is an interpolation value \(u\) on the event of probability (2) at which the interval \([1,2]\) gives all three bounds in (1).

**Proof.** The event \(|z|\le H_n\) fails with probability at most \(2/n\) by the standard Gaussian exponential moment bound. On this event and the steering event in (4), \(\|X\|\le r\), \(\|X+bc^2d\|\le2r\), and
\[
 w\cdot h_1(1)\ge \frac{-H_n+bc^2\gamma r}{2}
                 \ge bc^2\gamma r/4.
\]
The numerator in this lower bound is positive. The initial preactivation is at most \(\delta r/2\). The interval \([\delta^2n,4\delta^2n]\) contains a multiple of \(2\pi\). By continuity the executed stream therefore reaches
\[
 w\cdot h_1(u)=z_n,\qquad
 z_n=\sqrt{2\pi\left\lceil\delta^2 n/(2\pi)\right\rceil}\in[\delta r,2\delta r].
\]
Use the first hitting time and write \(h=h_1(u)\). This choice of \(h\) uses only layer \(0\) and \(w\). Hence the other layer \(1\) preactivations at \(h\), conditional on that choice, are standard normals. Their maximum absolute value is at most \(\sqrt{6\log n}\) except with probability \(2/n^2\).

Write \(W=W^0_{a,1}\), \(U=W^0_{b,1}\), let \(U_1\) denote column \(1\) of \(U\), and let \(P\) project onto \(T_hS_r\). We use the event \(\|W\|,\|U\|\le8\), which fails with probability at most \(4e^{-d_0 n}\). In detail, a \(1/4\)-net of the unit sphere of cardinality at most \(9^n\) exists by taking a maximal separated subset and comparing volumes of balls. Approximating both unit vectors in a bilinear form loses at most \(\|W\|/2\). Each net bilinear form is \(N(0,1/n)\), so the union bound gives
\[
 \mathbb P(\|W\|>x)\le 2\exp[-n(x^2/8-2\log9)]\qquad(x\ge8).
 \tag{5}
\]
The same holds for \(U\). Also \(\|w\|\ge3/4\) except with probability at most \(11/n\), by applying Chebyshev's inequality to \(n\|w\|^2\), of mean \(n\) and variance \(2n\). Thus \(w_T=Pw\) has norm at least \(1/2\) since \(z_n/r\le2\delta\le1/4\).

Let \(F=U\phi(Wh)\) and \(H\) be the derivative at \(F\) of the branch normalization. Differentiation gives
\[
 H=\lambda I-\lambda^3 FF^*/n,\qquad
 \lambda=(\rho^2+\|F\|^2/n)^{-1/2}.
\]
Its norm is at most \(1/\rho\). Its least eigenvalue is \(\rho^2\lambda^3\), at least \(m_\rho\) on \(\|F\|\le8r\). The latter event follows from \(\|U\|\le8\). Since \(\phi(z_n)=0\), the vector \(F\) and matrix \(H\) are independent of \(U_1\) conditional on \(W,h\) and the other columns of \(U\). Put \(B_T=PHU_1\). On \(\|F\|\le8r\) its conditional covariance on the tangent space is at least \(m_\rho^2 I/n\). Diagonalizing that covariance and using the mean and variance of a chi-square with \(n-1\) degrees of freedom gives
\[
 \mathbb P\big(\|B_T\|<m_\rho/2,\ \|F\|\le8r\big)\le 8/n.
\]
Indeed, the chi-square mean exceeds \(n/4\) by at least \(n/2\). The conditional variance of \(\langle w_T,B_T\rangle\) is at most \(\|w_T\|^2/(n\rho^2)\). The bound
\[
 |\langle w_T,B_T\rangle|\le m_\rho\|w_T\|/4
\]
therefore fails with probability at most \(16/(m_\rho^2\rho^2 n)\). These conditional estimates do not require conditioning on the full operator norm event for \(U\).

The branch Jacobian is
\[
 J_B=2z_n HU_1 w^*+E,\qquad
 \|E\|\le R_n.
\]
Here \(\phi'(z_n)=2z_n\), and the remainder bound follows from \(|\phi'(s)|\le2|s|\) for the other preactivations and the two matrix norm bounds. The cosine between \(w_T\) and \(B_T\) is at least \(-1/2\). For the unit tangent \(v\) in the direction of the sum of their unit vectors this gives
\[
 \langle v, J_Bv\rangle
 \ge 2z_n\,\frac{\|w_T\|\|B_T\|}{4}-R_n
 \ge m_\rho z_n/8-R_n.
\]
Since \(|\langle h/r,B(h)/r\rangle|\le1\), both the signed stretch \(\xi\) and the bound \(M\ge\|J_B\|\) are at least \(m_\rho\delta r/16\). The one-block versions of the suprema prove the first two bounds in (1).

For the actual block derivative, write \(a=a_1^u\), \(y=h+c\,a\odot(B(h)-h)\), and let \(P_+\) project onto \(y^\perp\). The step gives \(\|a-\mathbf1\|_\infty\le bc\). Consequently \(\|y-h\|\le4cr\), \(r/\|y\|\ge1/2\), and \(\|P_+-P\|\le16c\). The projection estimate follows by bounding the difference of the two unit directions by \(2\|y-h\|/r\) and expanding the two rank-one projectors. Since \(\|HU_1\|\le8/\rho\),
\[
 \big\|P_+\operatorname{diag}(a)HU_1-B_T\big\|
 \le 136 c/\rho\le m_\rho/4.
\]
Use the unit input tangent \(w_T/\|w_T\|\) in
\[
 J_G=\frac{r}{\|y\|}P_+
 \big[I-c\operatorname{diag}(a)+c\operatorname{diag}(a)J_B\big].
\]
The leading term inside the projected derivative has norm at least \(c z_n m_\rho/4\). The other terms have combined norm at most \(2+2cR_n\). The last width condition in Theorem 2 gives \(\|J_G\|\ge c m_\rho\delta r/16\). Adding the failure probabilities proves (2) and completes Theorem 2. \(\square\)

## 3. Uniform bounds that survive at a fixed floor

**Proved — Lemma 3 (movement-cap bounds).** Assume the given movement cap, \(c\le1\), and fixed \(\rho>0\). Put \(D=\kappa_W\Gamma_t\), and for \(s>0\) define
\[
 K_s=(8+D)^s+
 2s\int_8^\infty (x+D)^{s-1}e^{-x^2/8+2\log9}\,dx .
\]
For ReLU,
\[
 \sup_{n\ge4,L}\mathbb E V_L^{\rm data}
 \le 2+2\rho^{-2}K_4 .
 \tag{6}
\]
The same bound holds for the sphere version of \(V_L\). For a smooth activation with \(|\phi'(x)|\le A(1+|x|^d)\), \(A\ge0\), \(d\ge0\), one has
\[
 \mathbb E V_L^{\rm data}
 \le 2+4 A^2\rho^{-2}
       \left(K_4+n^d\sqrt{K_4K_{4+4d}}\right).
 \tag{7}
\]
This also holds for the sphere version. In particular, for the counterexample activation, the powers \(n^{1/2}\) for \(S_L^{\rm data}\) and \(n\) for \(V_L^{\rm data}\) are sharp at fixed depth.

**Proof.** For a layer set \(U_a=\|W^0_a\|+D\) and \(U_b=\|W^0_b\|+D\). The movement cap and (5), integrated against the derivative of \((x+D)^s\), give \(\mathbb E U_a^s,\mathbb E U_b^s\le K_s\). For ReLU every allowable diagonal has norm at most \(1\). Thus \(M\le\rho^{-1}U_b U_a\) everywhere. For the smooth activation, \(\|h\|=r\) gives \(M\le\rho^{-1} A U_bU_a(1+r^dU_a^d)\). In either case, bound the interval sum by the full-depth average of the layer envelopes. Apply \((1+x)^2\le2+2x^2\) and Cauchy–Schwarz to obtain (6) and (7).

For any path, \(|\xi_j|\le1+M_j\). Cauchy–Schwarz thus bounds the absolute value of its signed sum by \(\sqrt{L V_L^{\rm data}}\). For \(\phi(x)=\sin(x^2)\), use \(A=2\), \(d=1\) in (7) and Markov's inequality. At fixed depth the upper powers agree with (1). Equation (6) and Markov's inequality give both uniform tightness and subpolynomial growth of the ReLU quadratic term. \(\square\)

## 4. Removing the branch floor

**Proved — Lemma 4 (failure of floor uniformity on executed ReLU streams).** Fix \(n\ge4\) and work at initialization with one deterministic input. Let
\[
 A_L(\rho)=\frac1L\sum_{j=0}^{L-1}
  \|W_{b,j}D_jW_{a,j}\|
  \min\{1/\rho,2/\operatorname{RMS}(F_j)\}
\]
on that executed stream, with \(2/0=+\infty\). As \(\rho\downarrow0\), neither \(V_L^{\rm data}\), \(A_L(\rho)\), nor \(Z_{n,L}^{\rm data}\) is tight uniformly over \(L\).

**Proof.** Conditional on the incoming stream \(h\) at a layer, write \(q=h/r\), \(w\) for the first incoming row, \(z=w\cdot h\), and \(b_1\) for the first outgoing column. Define the event that all other preactivations are negative and
\[
 \|P_h w\|\ge\tfrac12,\qquad
 1\le\|P_h b_1\|\le\tfrac32,\qquad
 |q\cdot b_1|\le\tfrac14.
\]
It is independent of \(z\sim N(0,1)\) conditional on \(h\) and has conditional probability
\[
 \theta_n=2^{-(n-1)}
 \mathbb P\{\chi_{n-1}\ge\sqrt n/2\}
 \mathbb P\{\sqrt n\le\chi_{n-1}\le3\sqrt n/2\}
 \mathbb P\{|G|\le\sqrt n/4\}>0.
\]
Here \(\chi_{n-1}\) is the norm of a standard Gaussian in dimension \(n-1\). The formula follows from independent normal and tangent components of the Gaussian row and column. In particular \(\|b_1\|\in[1,2]\) on the event.

First add the condition \(z\in[\rho,2\rho]\), with \(0<\rho\le1\). Write \(\varphi_G\) for the standard normal density. The resulting conditional event probability is at least \(\theta_n\varphi_G(2)\rho\). On it \(F=z b_1\), \(D_j=e_1e_1^*\), and
\[
 \lambda\ge\frac1{\sqrt5\,\rho},\qquad
 J_B=\rho^2\lambda^3 b_1w^*,\qquad
 M\ge\frac1{2\sqrt5\,\rho}.
\]
The Jacobian formula follows from the radial eigenvalue \(\rho^2\lambda^3\) of the branch normalization. Set \(L=\lceil1/\rho\rceil\). The conditional event probability bound implies that at least one layer has this event with probability at least \(1-e^{-\theta_n\varphi_G(2)}\). A single such layer gives \(V_L^{\rm data}\ge1/(40\rho)\).

For the actual block derivative, the new direction differs from \(h/r\) by at most \(4c\). Hence \(\|P_+b_1\|\ge1-16c\ge1/2\) when \(c\le1/32\). The vector before normalization is a convex combination of \(h\) and \(B\), so its norm is at most \(r\). On the unit tangent in the direction of \(P_h w\), the reverse triangle inequality gives, whenever the lower bound is positive,
\[
 \|J_G\|\ge\frac{c}{4\,5^{3/2}\rho}-1
          \ge\frac{1}{4\sqrt2\,5^{3/2}\sqrt{\rho}}-1 .
\]
This proves the claimed failure for actual transport.

For the realized average, instead intersect the original event with \(z\in[\rho,1]\). On that event \(\min\{1/\rho,2/\operatorname{RMS}(F)\}\ge1/z\), and \(\|W_bDW_a\|\ge1/2\). Thus each summand dominates the random variable equal to \(1/(2z)\) on this event and zero elsewhere. Its conditional law is the same at every incoming \(h\). These lower variables are therefore independent with a common law across the executed layers, by iterated conditioning on the past. They are bounded by \(1/(2\rho)\) and have mean at least
\[
 \mu_\rho=\frac{\theta_n\varphi_G(1)}2\log(1/\rho).
\]
For \(L\ge \max\{16,\lceil4/(\rho^2\mu_\rho^2)\rceil\}\), Chebyshev's inequality gives \(A_L(\rho)\ge\mu_\rho/2\) with probability at least \(3/4\). This proves the failure for the linear average. \(\square\)

**Proved — Lemma 5 (fixed-depth distinction).** At initialization and fixed \(n,L\), the two realized averages in Lemma 4 are tight uniformly over \(\rho>0\). The sphere supremum \(V_L\) can diverge as \(\rho\downarrow0\) even at fixed \(n,L\).

**Proof.** For the realized averages, the conditional law of \((\|W_b D W_a\|,\operatorname{RMS}(F))\) given the incoming stream is independent of its direction, by right orthogonal invariance of \(W_a\). With positive preactivations, \(F\ne0\) almost surely because \(W_b\) is invertible almost surely. With all preactivations negative, \(D=0\) and the summand is zero. Hence on each fresh layer the ratio \(\|W_bDW_a\|/\operatorname{RMS}(F)\), set to zero on the inactive event, has a finite law independent of \(\rho\). This ratio bounds \(M\), and twice the ratio bounds the linear summand. A union bound over the fixed number of layers yields uniform tightness.

For the sphere supremum, take an invertible \(W_a\) in one layer and choose \(h_*\) on the sphere proportional to \(W_a^{-1}(0,-1,\ldots,-1)^*\) with a positive proportionality factor. The first row \(w\) is nonzero and tangent at \(h_*\). Moving along the sphere arc toward \(w/\|w\|\) gives a point with first preactivation \(\rho\) and all others negative for sufficiently small \(\rho>0\). At that point,
\[
 M=\frac{\|b_1\|\|w\|}{\rho\sqrt{1+\|b_1\|^2/n}},
\]
so the one-block interval forces \(V_L\to\infty\) at fixed depth whenever \(b_1\ne0\). Both matrix conditions hold almost surely. \(\square\)

**Proved — Replacement for the trained claim.** The data certificate remains valid, and the ReLU quadratic term has the uniform fixed-floor estimate (6). For the permitted smooth class, (7) gives a fixed-width, depth-uniform quadratic bound, but already \(\sin(x^2)\) attains polynomial width growth in both terms at fixed depth. Output-only dependence without an initialization-independence hypothesis cannot supply the signed-sum estimate needed by the scaling engine.