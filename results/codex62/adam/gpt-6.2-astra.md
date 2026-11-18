**Proved.** Three distinctions matter here. A bound on Adam’s *step* is different from a bound on its *derivative* with respect to the gradient. The stationary mean step at a fixed signal is different from the conditional mean step along a training trajectory. And a preconditioner that predicts steps accurately need not predict the minimizer of a nearly flat finite-horizon risk accurately. Each distinction affects one of the proposed targets.

I use \(x=\theta-\theta^*\), count the initial point as \(x_0\), and write \(\sigma_i^2=\Sigma_{ii}/B\). Unless stated otherwise, Adam starts with zero accumulators. All results below are **proved** except for the explicitly labeled use of a stationary response as a training-dynamics approximation.

## 1. The stationary response

### The exact step bound

**Proved.** Write \(p=\beta_1,\ q=\beta_2\). After \(s\) observations, the bias-corrected weights on the gradient \(j\) steps in the past are
\[
 a_{sj}=\frac{(1-p)p^j}{1-p^s},\qquad
 b_{sj}=\frac{(1-q)q^j}{1-q^s},\qquad 0\le j<s.
\]
For \(q>0\), the sharp deterministic coordinate bound is
\[
 \frac{|\widehat m_s|}{\sqrt{\widehat v_s}+\epsilon}
 \le C_s,\qquad
 C_s^2=\sum_{j=0}^{s-1}\frac{a_{sj}^2}{b_{sj}}
 =\frac{(1-p)^2(1-q^s)}{(1-q)(1-p^s)^2}
   \sum_{j=0}^{s-1}(p^2/q)^j .
\]
Indeed, apply Cauchy–Schwarz to \(\sum_j(a_{sj}/\sqrt{b_{sj}})(\sqrt{b_{sj}}g_{s-j})\). At \(\epsilon=0\), equality holds for histories proportional to \(a_{sj}/b_{sj}\). Scaling such histories shows sharpness also as a supremum for \(\epsilon>0\).

**Proved.** A horizon-independent bound exists for \(q>0\) exactly when \(p^2<q\). The sharp stationary constant is then
\[
 C_\infty=\frac{1-p}{\sqrt{(1-q)(1-p^2/q)}}.
\]
The finite-horizon formula above gives the bound during bias correction. For \(p=q=0\), the bound is \(1\), with the convention \(0/0=0\) for a zero-gradient sign step. For \(q=0<p\), there is no uniform bound over histories even at step two. The numerator remembers the previous gradient while the denominator uses only the current one. Thus the proposed bound requires a qualification on the Adam parameters.

### Exact Gaussian response and its transition

**Proved.** Assume a fixed scalar signal \(\mu\), iid \(N(0,\sigma^2)\) noise with \(\sigma>0\), \(0<q<1\), and initially take \(\epsilon=0\). Let \(r=\mu/\sigma\), \(a_j=(1-p)p^j,\ b_j=(1-q)q^j\), and define
\[
 \begin{split}
 D(t)&=\prod_{j\ge0}(1+2tb_j)^{-1/2},\\
 A(t)&=\sum_{j\ge0}\frac{a_j}{1+2tb_j},\qquad
 L(t)=\sum_{j\ge0}\frac{b_j}{1+2tb_j}.
 \end{split}
\]
The stationary mean normalized step is the following one-dimensional integral, valid for **every** \(p<1\), including \(p^2\ge q\):
\[
 \boxed{\displaystyle
 F_{p,q}(r)=\frac{r}{\sqrt\pi}\int_0^\infty
  t^{-1/2}D(t)A(t)e^{-r^2tL(t)}\,dt .}
 \tag{1}
\]
In particular, the full transition depends on both decay rates. At finite \(s\) the same formula with the finite bias-corrected weights gives the exact response to a signal held fixed since initialization.

**Proof.** In noise units put \(X_j=r+Z_j\) for independent standard normals, \(M=\sum a_jX_j,\ V=\sum b_jX_j^2\). Completing the square gives
\[
 \mathbb E e^{-tb_j X_j^2}
 =(1+2tb_j)^{-1/2}e^{-r^2tb_j/(1+2tb_j)},\qquad
 \frac{\mathbb E[X_j e^{-tb_j X_j^2}]}
      {\mathbb E[e^{-tb_j X_j^2}]}=\frac r{1+2tb_j}.
\]
Multiply the factors and use \(V^{-1/2}=\pi^{-1/2}\int_0^\infty t^{-1/2}e^{-tV}dt\). For integrability in the stationary case, retain any \(n\) factors in \(D\) to get \(D(t)=O(t^{-n/2})\) at infinity. This gives every fixed inverse moment of \(V\) by Laplace integration. Cauchy–Schwarz then justifies the exchange for the signed numerator. In the finite case the deterministic bound \(C_s\) justifies it directly. ∎

**Proved, noise-dominated limit.** Define the explicit constants
\[
 c_{p,q}=\frac1{\sqrt\pi}\int_0^\infty t^{-1/2}D(t)A(t)\,dt,\qquad
 k_{p,q}=\frac1{\sqrt\pi}\int_0^\infty t^{1/2}D(t)A(t)L(t)\,dt .
\]
Then \(0<c_{p,q}<\infty\) and
\[
 |F_{p,q}(r)-c_{p,q}r|\le k_{p,q}|r|^3.
 \tag{2}
\]
This follows from \(0\le1-e^{-z}\le z\) in (1). The local response in physical units has slope \(c_{p,q}/\sigma\). Equation (1) also shows that \(F(r)/r\) decreases strictly with \(|r|>0\).

**Proved, signal-dominated limit.** Put \(b_*=(1-q)q^5\). A conservative explicit bound, uniform in \(p\), is
\[
 |F_{p,q}(r)-\operatorname{sign}r|
 \le \frac{4+2(6/b_*^2)^{1/4}}{|r|},\qquad r\ne0 .
 \tag{3}
\]
To see this, put \(U=\sum a_jZ_j,\ Q=\sum b_jZ_j^2\). The reverse triangle inequality gives \(|\sqrt V-|r||\le\sqrt Q\). On \(Q\le r^2/4\) the samplewise ratio error is bounded by \(2(|U|+\sqrt Q)/|r|\), with expectation at most \(4/|r|\). Everywhere the error is bounded by \((|U|+\sqrt Q)/\sqrt V\). Its squared expectation in the sense of its second moment is at most \(\sqrt{48/(8b_*^2)}\). Indeed, \(\mathbb E(|U|+\sqrt Q)^4\le48\) by Jensen’s inequality and the Gaussian fourth moment, and
\[
 \mathbb E V^{-2}\le\int_0^\infty t(1+2tb_*)^{-3}\,dt
 =1/(8b_*^2)
\]
by retaining the first six Gaussian factors. Finally \(\mathbb P(Q>r^2/4)\le4/r^2\). Cauchy–Schwarz on that event proves (3). The integral (1) is preferable to (3) for evaluating the transition.

**Proved, slow-\(v\) approximation.** There is a simpler transition with a controlled limit. Write \(h=1-q,\ \kappa=(1-q)/(1+q),\ T=1+r^2\). For \(h<1/4\),
\[
 \left|F_{p,q}(r)-\frac{r}{\sqrt{1+r^2}}\right|
 \le \sqrt{2\kappa}
 \left(\frac{3T^2}{(1-2h)(1-4h)}\right)^{1/4}.
 \tag{4}
\]
Thus replacing the denominator by the current root second moment is asymptotically correct at each fixed SNR as \(q\uparrow1\). To prove the bound, write the difference as \(\mathbb E[(M/\sqrt V)(1-\sqrt{V/T})]\). The second factor has second moment at most \(\operatorname{Var}(V)/T^2=\kappa(2+4r^2)/T^2\le2\kappa\). Also \(\mathbb EM^4\le3T^2\). Concavity of \(b\mapsto\log(1+2tb)\) on \([0,h]\) gives \(D(t)\le(1+2th)^{-1/(2h)}\), hence \(\mathbb EV^{-2}\le[(1-2h)(1-4h)]^{-1}\) by integration. Two applications of Cauchy–Schwarz yield (4).

**Proved, \(\epsilon\) and the endpoints.** For \(\epsilon>0\) the answer depends also on \(e=\epsilon/\sigma\). In (1) replace \(1/\sqrt{\pi t}\) by
\[
 K_e(t)=\int_0^\infty e^{-ey}\frac{y}{2\sqrt\pi\,t^{3/2}}
                e^{-y^2/(4t)}\,dy .
\]
Indeed its Laplace transform in \(t\) is \(\int_0^\infty e^{-ey-y\sqrt V}dy=(e+\sqrt V)^{-1}\), by the Gaussian integral. This also gives (2) with the replaced kernel. In the large-signal bound (3) one can add \(e\,\mathbb E[1/(\sqrt V+e)]\) to the proof’s error bound by writing the ratio error directly over \(\sqrt V+e\). This added term is at most \(2e/|r|+4/r^2\) by the same event split. For \(p=q=0,\ \epsilon=0\), the exact Gaussian answer is \(2\Phi(r)-1\), with slope \(\sqrt{2/\pi}\) at zero. For \(q=0<p,\ \epsilon=0\), even the absolute first moment is infinite under Gaussian noise. Conditional on a nonzero past momentum, integration over the current gradient near zero contains \(\int_0^\delta du/u\).

**Proved, what “slowly moving” can mean.** Suppose the means are exogenous, \(|\mu_{s-j}-\mu_s|\le j\delta\), with stationary weights, \(p^2<q\), and constant \(\sigma>0\). The error in replacing the expected response by (1) at \(r_s=\mu_s/\sigma\) is at most
\[
 \frac{\delta}{2\sigma\sqrt{b_*}}
 \left(\frac{p}{1-p}
       + C_\infty\,\frac{\sqrt{q(1+q)}}{1-q}\right).
 \tag{5}
\]
Couple the histories with the same noises. Their numerators differ by at most \(\delta\sum a_jj\), and their denominator norms by at most \(\delta(\sum b_jj^2)^{1/2}\). Multiply the difference of ratios by the frozen-signal denominator and use the step bound \(C_\infty\) on the moving-history ratio. The expected reciprocal frozen denominator is at most \(1/(2\sigma\sqrt{b_*})\), since retaining six Gaussian factors gives \(\mathbb EV^{-1}\le1/(4b_*)\). Summing the two geometric series proves (5). It quantifies a cost of very slow adaptation that (4), a stationary result, does not measure.

**Proved, failure under just the stated moment assumptions.** With \(p=q=0,\epsilon=0,\mu=0\), take noise \(+1\) with probability \(2/3\) and \(-2\) otherwise. Its mean is zero and its normalized mean step is \(1/3\). Reflecting the noise reverses the step and preserves the covariance. Thus even the *intercept* of a covariance-only response is unidentified.

## 2. Finite-horizon risk and the optimum

**Proved.** Let \(u_s=\widehat m_s/(\sqrt{\widehat v_s}+\epsilon)\), use step size \(\eta_s=\eta w_s\), and let \(x_{s-1}\) denote the error immediately before update \(s\). The exact risk identity is
\[
 \boxed{\displaystyle
 \mathbb ER(x_S)=R(x_0)
 -\sum_{s=1}^S\eta w_s\,\mathbb E[x_{s-1}^{T}H u_s]
 +\frac12\sum_{s=1}^S\eta^2w_s^2\,\mathbb E[u_s^THu_s].}
 \tag{6}
\]
This follows by expanding each quadratic increment and telescoping. In particular, the mean response alone omits a term even at \(S=1\). For general \(S\), (5) cannot be applied by conditioning on \(x_{s-1}\). That state contains information about exactly the past noises being averaged.

**Proved, exact state-carrying solution for a specified noise law.** Start with \(J_{S+1}(x,m,v)=x^THx/2\). For \(s=S,\ldots,1\) compute
\[
 \begin{split}
 g&=Hx+z,\quad m'=pm+(1-p)g,\quad v'=qv+(1-q)g^2,\\
 u&=\frac{m'/(1-p^s)}{\sqrt{v'/(1-q^s)}+\epsilon},\\
 J_s(x,m,v)&=\int J_{s+1}(x-\eta w_su,m',v')\,d\nu_s(z).
 \end{split}
 \tag{7}
\]
Here \(\nu_s\) is the actual joint noise law across coordinates. Then \(R_S(\eta)=J_1(x_0,0,0)\) by backward conditioning, whenever the updates are defined and the expectation exists. This formula handles warmup and cosine decay directly. Diagonalizing an arbitrary \(H\) does not decouple Adam, because coordinatewise squaring does not commute with a rotation.

**Proved, one-step optimum for general \(H\).** Set \(w_1=1\). If \(\mathbb E[u_1^THu_1]>0\), the exact optimum over \(\eta\ge0\) is
\[
 \eta_*=\frac{[(Hx_0)^T\mathbb E u_1]_+}{\mathbb E[u_1^THu_1]},
 \qquad u_{1i}=\frac{g_{1i}}{|g_{1i}|+\epsilon}.
 \tag{8}
\]
This is the vertex of (6). Both Adam decay rates cancel at the first step. Even a perfect stationary response for different decay rates can therefore predict the wrong first-step optimum.

### An all-horizon solution with both noise- and signal-dominated directions

**Proved.** Here is an example where one can derive the risk *and find the global optimal learning rate* for every finite \(S\), including trajectories that cross from one regime to the other. Assume \(H=\operatorname{diag}(\lambda_i)\) in Adam’s coordinates, \(p=q=\epsilon=0\), constant \(\eta\), and iid-in-time marginal noises \(\xi_{si}\sim\mathrm{Unif}[-d_i,d_i]\), \(d_i>0\). Their per-coordinate standard deviations are \(d_i/\sqrt3\). Write \(k_i=\lambda_i/d_i\). The exact response is
\[
 f_i(x)=\mathbb E[\operatorname{sign}(\lambda_i x+\xi_{si})]
       =\operatorname{clip}(k_i x,-1,1).
\]
This follows by measuring the fraction of the noise interval above \(-\lambda_i x\). The conditional second moment of the step direction is one.

If \(k_i(|x_{0i}|+(S-1)\eta)\le1\), every pre-update state of direction \(i\) lies in the linear-response region. Squaring the update and conditioning gives
\[
 \mathbb E[x_{si}^2\mid x_{s-1,i}=x]=(1-2k_i\eta)x^2+\eta^2.
\]
If instead \(|x_{0i}|-(S-1)\eta\ge1/k_i\), every update has the initial signal’s sign. Thus for a mixture of coordinates obeying the respective conditions, the exact risk is
\[
 \boxed{\displaystyle
 R_S(\eta)=\frac12\sum_{i\in N}\lambda_i
 \left[t_i^S x_{0i}^2+\eta^2\sum_{j=0}^{S-1}t_i^j\right]
 +\frac12\sum_{i\in D}\lambda_i(|x_{0i}|-S\eta)^2,\quad
 t_i=1-2k_i\eta .}
 \tag{9}
\]
The first term follows by iterating the conditional recurrence, and the second by adding the \(S\) equal signed steps. In particular, if all directions remain signal-dominated, the minimizer on the regime interval is the projection onto that interval of
\[
 \frac{\sum_i\lambda_i|x_{0i}|}{S\sum_i\lambda_i}.
\]
For mixed directions (9) is a polynomial. Its interval optimum is attained at an endpoint or a real root of its derivative in the interval. For a schedule replace the noise-region recurrence by \(y_s=(1-2k_i\eta w_s)y_{s-1}+\eta^2w_s^2\) and replace \(S\eta\) in the signal update by \(\eta\sum_s w_s\).

**Proved, global optimizer including regime crossings.** For constant \(\eta\), the following finite root prescription removes the regime restrictions of (9). Work one coordinate at a time, suppressing \(i\). After \(s\) steps the state is \(x_0-\eta j\), where \(j\) is the sum of the previous signs. Start with \(P_{0,0}=1\), all other probabilities zero. Send mass \(P_{s,j}\) to \(j+1\) and \(j-1\) in proportions
\[
 \tfrac12[1+f(x_0-\eta j)],\qquad \tfrac12[1-f(x_0-\eta j)].
\]
Then
\[
 R_S(\eta)=\tfrac12\sum_i\lambda_i\sum_j P^{(i)}_{S,j}(\eta)
                                     (x_{0i}-\eta j)^2 .
\]
Split \([0,\infty)\) at the positive solutions of \(k_i(x_{0i}-\eta j)=\pm1\) for integers \(0<|j|\le S-1\). On each resulting interval the transitions are affine in \(\eta\), so the displayed risk is a polynomial of degree at most \(S+2\). Evaluate it at zero, all breakpoints, and all interior real derivative roots of each nonconstant piece. Include one point from each constant piece. **Any candidate with lowest value is a global \(\eta_*\).** This follows from continuity and polynomial minimization. On the final unbounded interval the polynomial is either constant or tends to \(+\infty\), since it is nonnegative there. This example also explains why a single closed-form bias–variance optimum is too much to expect even for diagonal quadratics and memoryless Adam.

### Which stability edge is real?

**Proved.** A tiny initial accumulator does not impose the frozen-\(P_0\) spectral edge on actual Adam. In one dimension with no noise, \(p=q=\epsilon=0\) and curvature \(\lambda>0\), the recursion is \(x'=x-\eta\operatorname{sign}x\). For **every** \(\eta>0\), \(|x|\) decreases by \(\eta\) whenever \(|x|\ge\eta\), and \([-\eta,\eta]\) is invariant. Except for hitting zero exactly, the eventual orbit has period two. A frozen multiplier \(P_0\) would instead give \(x'=(1-\eta P_0\lambda)x\), divergent when \(\eta P_0\lambda>2\). Boundedness, convergence to the minimizer, and minimum risk at a specified horizon yield different answers even in this one-dimensional problem.

**Proved.** There *is* a genuine local linear stability edge for deterministic Adam with \(\epsilon>0\). For the limiting bias-corrected dynamics after the correction factors tend to one, linearization at \(x=m=v=0\) uses denominator \(\epsilon\). The denominator replacement error is higher order because it multiplies \(m'\) and is bounded by \(|m'|\sqrt{v'}/\epsilon^2\) coordinatewise. The \(v\)-block has multiplier \(q\). In an \(H\)-eigenmode of curvature \(\lambda\), the \(x,m\) block has characteristic polynomial
\[
 z^2-\big[1+p-(1-p)\eta\lambda/\epsilon\big]z+p .
\]
Indeed \(m'=pm+(1-p)\lambda x,\ x'=x-\eta m'/\epsilon\), giving the displayed trace and determinant. For a real quadratic \(z^2-Tz+p\), \(0\le p<1\), both roots lie inside the unit circle exactly when \(|T|<1+p\): complex roots have modulus \(\sqrt p\), and real roots cross the boundary at \(T=\pm(1+p)\). Hence the exact strict linear stability condition is
\[
 0<\eta<\frac{2\epsilon(1+p)}{(1-p)\lambda_{\max}(H)} .
 \tag{10}
\]
At the upper edge a multiplier is \(-1\). This is an equilibrium result for constant learning rate. It does not locate the finite-horizon stochastic optimum.

**Heuristic for actual Adam, proved for the stated mean map.** If one substitutes (1) as a memoryless drift, the zero-signal Jacobian of the update is \(I-\eta D H\), where \(D_{ii}=c_{p,q}/\sigma_i\) for positive noise scales and \(\epsilon=0\). Its strict linear stability edge is \(2/\lambda_{\max}(D^{1/2}HD^{1/2})\), by similarity to a symmetric matrix. This curvature comes from the slope of the *current* response. The effective multiplier \(F(\mu/\sigma)/\mu\) is finite at zero for fixed \(\sigma>0\), but its value there grows as \(1/\sigma\). Saturation bounds the step without imposing a noise-independent slope bound. Applying this mean-map edge to the full stochastic algorithm would additionally discard momentum memory, fluctuations, and the state correlations in (6).

## 3. When freezing predicts the optimum

**Proved, identification problem.** With conventional zero accumulators, \(\operatorname{diag}(1/\sqrt{v_0})\) is undefined. A frozen model must specify its initialization estimate and its momentum bias correction. If the estimate may be arbitrarily miscalibrated, no criterion using only initial SNRs, \(S\), and \(\beta_2\) can control its optimum. Multiplying the frozen \(P_0\) by \(K>0\) divides all its optimal base learning rates by \(K\), by equality of the entire trajectories after that rescaling. Actual zero-initialized Adam is unaffected.

**Proved, counterexample even with oracle calibration.** Take one step in one dimension with \(x_0>0,\ \mu=\lambda x_0,\ \mu/\sigma=1/2,\ \epsilon=0\). Give the frozen model the oracle \(P_0=1/\sqrt{\mu^2+\sigma^2}\) and use bias-corrected momentum in both models. For probability \(a>1/2\) close to \(1/2\), take the gradient to be
\[
 \mu+\sigma\sqrt{(1-a)/a}\quad\text{with probability }a,\qquad
 \mu-\sigma\sqrt{a/(1-a)}\quad\text{otherwise}.
\]
Its mean and variance are \(\mu,\sigma^2\) by substitution, and its two values have opposite signs. Equation (8) gives
\[
 \eta_{\rm Adam}=x_0(2a-1),\qquad
 \eta_{\rm frozen}=x_0\frac{\mu}{\sqrt{\mu^2+\sigma^2}} .
\]
Their ratio tends to zero with all requested criterion inputs fixed. The denominator estimate is exact as a population root second moment. It is the correlation of the sample numerator and denominator that defeats freezing here.

**Proved, a positive SNR-only criterion in a calibrated case.** Suppose \(S=1\), \(H\) is diagonal in Adam’s coordinates, \(\epsilon=0\), every nonzero signal satisfies \(|\mu_i|/\sigma_i\ge2\), and there are no gradient ties at zero. Use the oracle root second moments for freezing, with the same first-moment bias correction. For **any** \(\beta_2\) and any noise distribution obeying these conditions, the optima are within a factor of two when \(x_0\ne0\). In (8) both denominators are \(\sum_i\lambda_i\), since the normalized steps have second moment one in each model. For each nonzero signal the true sign agrees with it except on an event of probability at most \(\sigma_i^2/\mu_i^2\le1/4\) by Chebyshev. Its expected signed alignment is therefore between \(1/2\) and \(1\). The frozen alignment is \(|\mu_i|/\sqrt{\mu_i^2+\sigma_i^2}\in[2/\sqrt5,1]\). Summing with weights \(|\mu_i|\) gives
\[
 \tfrac12\le \eta_{\rm Adam}/\eta_{\rm frozen}\le\sqrt5/2 .
\]

**Proved, a multi-step sufficient criterion.** For longer horizons a usable replacement checks both denominator tracking and the separation of the frozen optimum. Here is an explicit version. Compare on a candidate learning-rate domain \(I\), with nonnegative schedule weights and the same noises and bias-corrected momentum in both runs. Suppose along every actual trajectory in this comparison
\[
 \left\|\left(\operatorname{diag}
 ((\sqrt{\widehat v_s}+\epsilon)^{-1})-P_0\right)\widehat m_s\right\|_2
 \le\delta_s(\eta).
\]
Define
\[
 E(\eta)=\sqrt{\|H\|_2}\sum_{s=1}^S\eta w_s\delta_s(\eta)
       \prod_{\ell=s+1}^S(1+\eta w_\ell\|P_0\|_2\|H\|_2).
\]
Let \(F(\eta)=\sqrt{2\mathbb ER_{\rm frozen}(x_S)}\), with minimizer \(\eta_F>0\) on \(I\). A factor-two certificate is
\[
 \inf_{\eta\in I\setminus[\eta_F/2,\,2\eta_F]}
       [F(\eta)-E(\eta)]>F(\eta_F)+E(\eta_F).
 \tag{11}
\]
To prove it, let \(d_s\) be the maximum distance between coupled iterates through step \(s\). The difference of their corrected momenta is bounded by \(\|H\|_2d_{s-1}\), since it is a convex average of gradient differences with the shared noise canceled. Thus \(d_s\le(1+\eta w_s\|P_0\|_2\|H\|_2)d_{s-1}+\eta w_s\delta_s\). Iteration and the triangle inequality in \(L^2\) show that the actual root risk differs from \(F\) by at most \(E\). Inequality (11) then excludes every outside candidate. The guarantee is global if \(I\) covers the global search. This criterion exposes the missing inputs for multiple steps: how far the gradients move on the proposed schedule, how momentum propagates the discrepancy, and how much worse competing learning rates actually are.

## 4. Frozen-feature softmax cross-entropy

**Proved.** For logits \(z=A\theta+b\), probabilities \(\pi=\operatorname{softmax}(z)\), and one-hot label \(y\), differentiation of \(\log\sum_j e^{z_j}-y^Tz\) gives
\[
 \nabla\ell=A^T(\pi-y),\qquad
 \nabla^2\ell=A^T[\operatorname{diag}\pi-\pi\pi^T]A .
\]
The risk Hessian is the example average of this matrix. Its middle factor is the categorical covariance. For a unit vector \(u\), its quadratic form is the variance of a random entry of \(u\), at most \((\max u-\min u)^2/4\le1/2\). The variance bound follows by centering at the midpoint of the range, and the range bound follows from Cauchy–Schwarz. Thus, for example, \(\|\nabla^2R\|_2\le\mathbb E\|A\|_2^2/2\). Curvature varies with the probabilities and can vanish along directions of logit-shift invariance.

**Proved.** For an actual update \(\Delta=-\eta_s u_s\), the exact replacement for the quadratic increment in (6) is
\[
 R(\theta+\Delta)-R(\theta)
 =\nabla R(\theta)^T\Delta+
 \int_0^1(1-t)\Delta^T\nabla^2R(\theta+t\Delta)\Delta\,dt .
\]
This is the fundamental theorem of calculus applied twice. Minibatch noise now generally changes its law with \(\theta\), since each sampled residual \(\pi-y\) does. The state recursion (7) still holds with the conditional minibatch law at the current parameter. The step bound and the coupling certificate survive, using a gradient Lipschitz constant in the trajectory comparison. For the *risk* part of the certificate one may work directly with \(R\): if \(\|\nabla R\|\le G\) on the coupled segments, the absolute expected risk discrepancy is at most \(Gd_S\), by one integration along each segment.

**Heuristic.** Near a finite minimizer, if the Hessian and the local noise law change little over the visited region, their local values give a quadratic finite-horizon approximation. Formula (1) further requires an approximately Gaussian frozen-coordinate noise law. A bias–noise balance can then emerge through the two terms of the increment formula. Changes in predicted probabilities affect both terms, even though the features are frozen.

**Proved, failure of a universal balance.** For a single positive binary example with logit \(\theta\), \(R(\theta)=\log(1+e^{-\theta})\). Its gradient is strictly negative at every finite \(\theta\). One bias-corrected Adam step with \(\epsilon=0\) gives \(\theta_1=\theta_0+\eta\), so \(R(\theta_1)\) decreases strictly to zero as \(\eta\to\infty\). There is no finite optimal learning rate in this example. Even in a frozen-feature model, existence of a finite optimum requires assumptions beyond the form of the loss.