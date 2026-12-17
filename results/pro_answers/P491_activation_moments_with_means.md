# P491 — Signed Mehler certificates with means and unequal scales

**Verdict.** The proposed Parseval-remainder bound works, including at both singular correlations, with no bivariate quadrature. Use the two *marginal* nonnegative energies, not a nonnegativity test on the cross coefficients. For the twelve examples the first sufficient prefix lengths for this bound, in the order of the question, are
$$
 (8,21,8),\quad (7,17,7),\quad (6,14,6),\quad (5,11,5).
$$
Section 6 gives the enclosures and a reproducible rational certificate. For interval arguments there is a qualification: numerical overestimation can tend to zero on a fixed box, but in general the width of the **range** cannot.

## 1. The series and its identification

Write $\gamma(dz)=\phi(z)\,dz$, $\phi(z)=(2\pi)^{-1/2}e^{-z^2/2}$, and $\Phi(x)=\gamma((-\infty,x])$. Let $H_k=\mathrm{He}_k$ be probabilists' Hermites:
$$
 e^{tx-t^2/2}=\sum_{k\ge0} H_k(x)t^k/k!,\qquad h_k=H_k/\sqrt{k!}.
$$
Put
$$
 g_i(z)=f(\mu_i+\sigma_i z),\quad
 \alpha_{ik}=\int g_iH_k\,d\gamma,\quad u_{ik}=\alpha_{ik}/\sqrt{k!},
 \quad M_i=\int g_i^2\,d\gamma.
$$
Thus $\alpha_{1k}=\alpha_k,\ \alpha_{2k}=\beta_k$. The one-point answers are $\alpha_{i0}$ and $M_i$. All four functions are continuous with $|f(x)|\le |x|$ (for tanh use its derivative bound), so $M_i\le\mu_i^2+\sigma_i^2$.

**Theorem.** For every real pair of means, all positive finite scales, and every $-1\le\rho\le1$,
$$
 \boxed{\displaystyle K_f=\sum_{k=0}^\infty u_{1k}u_{2k}\rho^k
              =\sum_{k=0}^\infty \frac{\alpha_k\beta_k}{k!}\rho^k.} \tag{1}
$$
The series is absolutely and uniformly convergent in $\rho$ on this whole interval for fixed marginals. The same assertion holds with any two real $L^2(\gamma)$ functions of the standardized coordinates. No pair with positive variances can have a correlation outside this interval, by Cauchy–Schwarz on the centered variables. If convergence is asked about also as a **real power series** independently of that interpretation, the exact sets for the four activations are:

* ReLU, tanh, SiLU: $[-1,1]$;
* GELU: $(-1/(q_1q_2),1/(q_1q_2))$, where $q_i=\sigma_i/\sqrt{1+\sigma_i^2}$.

Convergence on those sets is absolute. Section 4 proves the extra power-series assertions and rates; they are not prerequisites for the checker.

### Proof of (1)

Let $U=(X-\mu_1)/\sigma_1,\ V=(Y-\mu_2)/\sigma_2$. Their marginals are standard normal. For real $s,t$, $sU+tV$ is centered normal of variance $s^2+2\rho st+t^2$, including the possible constant zero. By the Gaussian exponential integral (complete the square),
$$
 E[e^{sU-s^2/2}e^{tV-t^2/2}]=e^{\rho st}.
$$
Indeed the law of $(U,V)$ is also that of $(Z,\rho Z+\sqrt{1-\rho^2}\,W)$ for independent standard normals: all linear combinations have the same normal laws, hence the joint characteristic functions agree. This needs no division by $1-\rho^2$.

Expanding the two exponentials defining $H_k$ gives
$$
 H_k(x)=k!\sum_{j=0}^{\lfloor k/2\rfloor}
 \frac{(-1)^j x^{k-2j}}{2^j j!(k-2j)!}.
$$
Consequently the absolute generating series for $|s|\le T$ is bounded by $e^{T|x|+T^2/2}$. Products of the bounds are integrable by Cauchy–Schwarz and Gaussian exponential moments ($e^{a|x|}\le e^{ax}+e^{-ax}$ for $a\ge0$). Termwise integration and coefficient comparison give
$$
 E[H_k(U)H_l(V)]=\mathbf 1_{k=l}\,k!\rho^k. \tag{2}
$$
In particular $U=V$ gives orthonormality of $h_k$.

For completeness, if a real $v\in L^2(\gamma)$ is orthogonal to every $h_k$, it annihilates all polynomials since the $H_k$ are monic of degree $k$. Then $\int v(x)e^{itx}\,d\gamma(x)=0$ for every real $t$, by the exponential series dominated after multiplication by $|v|e^{|t||x|}\in L^1$. The finite positive measures $v^+\gamma,v^-\gamma$ have identical characteristic functions, so are equal by uniqueness of characteristic functions of finite measures. Thus $v=0$ a.e. This proves completeness. In particular
$$
 P_{in}=\sum_{k<n}u_{ik}h_k\longrightarrow g_i\quad\text{in }L^2,\qquad
 M_i=\sum_{k\ge0}u_{ik}^2. \tag{3}
$$
Indeed Pythagoras bounds the partial squared norms by $M_i$, hence the projections are Cauchy, and the difference of $g_i$ from their limit is orthogonal to every basis vector.

The bilinear form $\mathcal B(g,h)=E[g(U)h(V)]$ is well defined on the $L^2$ classes and bounded by $\|g\|_2\|h\|_2$, using the marginals and Cauchy–Schwarz. Replacing both functions by the projections incurs error at most
$\|g_1-P_{1n}\|_2\|g_2\|_2+\|P_{1n}\|_2\|g_2-P_{2n}\|_2$, tending to zero. Equation (2) evaluates the finite pairing. Finally $\sum |u_{1k}u_{2k}|\le\sqrt{M_1M_2}$ by finite Cauchy–Schwarz and passage to the limit. This proves (1) and the uniform absolute majorization.

**Endpoint and sign checks.** At $\rho=\epsilon=\pm1$, $E[(V-\epsilon U)^2]=2-2\epsilon\rho=0$, so the answer is always the one-dimensional integral $\int g_1(z)g_2(\epsilon z)\,d\gamma(z)$. This product need not be a supplied input. Even with identical marginals, only the plus case automatically gives $M_1$: centered unit ReLU gives $0$ at $-1$ and $1/2$ at $+1$. The squared coefficients in (3) are nonnegative, but the cross coefficients need not be. For ReLU, with $b=-\mu/\sigma$,
$$
 \alpha_3=\sigma b\phi(b)
$$
(by the formula proved in §4), so opposite nonzero means give a negative $k=3$ coefficient. For tanh, opposite nonzero means with equal scales give a negative constant coefficient by oddness and strict increase. For GELU and SiLU take means $1,-1$ with equal sufficiently small positive scales: the constant coefficient tends to $f(1)f(-1)<0$ as the scales decrease to zero, by dominated convergence using $1+|Z|$ for each marginal.

Joint Gaussianity matters. If $U=Z,\ V=S Z$ with $S$ an independent fair sign, both marginals are standard normal and correlation is zero. For ReLU the product mean is $1/4$, not the series value $1/(2\pi)$.

## 2. Tail and rational point algorithm

Use the prefix $0\le k<n$, including $k=0$ if $n>0$. Put
$$
 S_n=\sum_{k<n}\alpha_k\beta_k\rho^k/k!,\qquad
 R_{in}=M_i-\sum_{k<n}\alpha_{ik}^2/k! = \sum_{k\ge n}u_{ik}^2.
$$
For $r=|\rho|\le1$, with $0^0=1$,
$$
 \boxed{\displaystyle |K_f-S_n|\le \sum_{k\ge n}|u_{1k}u_{2k}|r^k
 \le B_n:=r^n\sqrt{R_{1n}R_{2n}}.} \tag{4}
$$
Pull out $r^n$ and apply Cauchy–Schwarz to finite tails, then take limits using (3). At $r=1$ the remainders still go to zero; in fact (4) closes uniformly for all correlations. For equal functions at $+1$ the bound is exact. There is no need to evaluate a singular density or use a geometric bound with a denominator $1-r$.

### A useful fully explicit fallback

All four functions are Lipschitz, with $L=1$ for ReLU and tanh and $L=2$ sufficient for GELU and SiLU. Indeed $|x|\phi(x)\le1$ by maximizing on $x\ge0$; for $p(x)=(1+e^{-x})^{-1}$, $p'(x)\le e^{-|x|}$ and $|x|e^{-|x|}\le1$. Apply the product rule. Each $g_i$ is locally absolutely continuous with a.e. derivative bounded by $L\sigma_i$. The generating function gives $H'_k=kH_{k-1}$, $H_{k+1}=xH_k-kH_{k-1}$ (start with $H_0=1,H_1=x$), so $(\phi H_k)'=-\phi H_{k+1}$. Integration by parts gives
$$
 \int g_i' h_k\,d\gamma=\sqrt{k+1}\,u_{i,k+1}.
$$
The boundary terms vanish by polynomial times Gaussian decay, and at a ReLU breakpoint the two boundary terms cancel by continuity. Parseval for $g_i'$ now gives
$$
 \sum_k k u_{ik}^2=\int |g_i'|^2\,d\gamma\le L^2\sigma_i^2,\qquad
 R_{in}\le L^2\sigma_i^2/n\quad(n\ge1). \tag{5}
$$
Thus $B_n\le r^n L^2\sigma_1\sigma_2/n$. This weaker rate suffices for an explicit termination proof even without the sharper rates below.

I take the $M_i$ enclosures as separately promised. They are not in general integrals of the indicated form by just taking a polynomial $p=g_i$: e.g. tanh of a nonconstant affine function is bounded and nonconstant, not a polynomial, and $g_i^2=g_i p$ a.e. would force equality off its zero and hence everywhere by continuity. Even if only the polynomial probes were supplied, (5) encloses $M_i$ by a prefix of squares plus $[0,L^2\sigma_i^2/n]$.

### Rational operations and termination

For rational point arguments, query intervals $A_{ik}\ni\alpha_{ik}$ and $D_i\ni M_i$. Return $A_{i0},D_i$ for the marginal questions. For the cross question:

1. Form the interval $P=\sum_{k<n}A_{1k}A_{2k}\rho^k/k!$, doing signed interval multiplication (min/max of all four corner products). Compute
   $$
   U_i=\max\left(0,\ \sup D_i-\sum_{k<n}\mathrm{dist}(0,A_{ik})^2/k!\right).
   $$
   Then $U_i\ge R_{in}$; the distance is zero when the interval straddles zero. One may cap $U_i$ by (5) for $n>0$.
2. Choose a rational $T\ge0$ with $T^2\ge r^{2n} U_1 U_2$, and return
   $$
     [\inf P-T,\ \sup P+T]. \tag{6}
   $$
   This is sound by (4). For instance on the grid $1/H$ use the least nonnegative integer $j$ with $j^2\ge H^2 r^{2n} U_1U_2$ and take $T=j/H$; search by integer comparisons after clearing denominators. No irrational arithmetic is required. A checker can also just verify the squared inequality for a submitted $T$.

For a width request $\eta>0$ rational, one option is to take $n\ge1$ so large that $2L^2\sigma_1\sigma_2/n<\eta/2$, use the rational fallback radius $L^2\sigma_1\sigma_2/n$, and refine the finite prefix until its width is $<\eta/2$. More efficiently, try the actual remainder test. For a fixed $n$, as input widths and grid spacing tend to zero, $P$ converges to the singleton $S_n$, $U_i$ (uncapped) to $R_{in}$, and $T$ to $B_n$. This follows by continuity of the finitely many endpoint operations, including the square root at zero, and grid excess at most $1/H$. At stage $j$ one can try all $1\le n\le j$ with inputs of width $\le 2^{-j}$ and $H=2^j$, stopping when the width passes. Some fixed $n$ has $2B_n<\eta$, hence this terminates. This schedule avoids waiting forever on an insufficient prefix or relying on a fixed quadrature accuracy as $n$ grows. Taking $\eta=2^{-m}$ gives the claimed precision family.

## 3. Rational interval arguments

Clip correlation to $[-1,1]$ and the scale boxes to the positive domain; reject an empty intersection. A lower scale endpoint of zero may be used for bounds with the endpoint excluded. The continuous extension there just uses a constant marginal, not a claim about a correlation of a zero-variance variable.

For each bounded box use rational centers (midpoints suffice), and let $d_{\mu_i},d_{\sigma_i},d_\rho$ be maximum deviations from the centers. Use
$$
 s_i=\sup \sigma_i,\qquad F_i=\sup|\mu_i|+s_i,\qquad
 e_i=L(d_{\mu_i}+d_{\sigma_i}).
$$
Enclose at the center by §2 and enlarge both ends outwards by the following respective amounts:
$$
 \begin{array}{c|c}
 \text{quantity}&\text{radius to add}\\ \hline
 E g_i &e_i\\
 M_i &2F_i e_i\\
 K_f &F_2e_1+F_1e_2+L^2s_1s_2 d_\rho .
 \end{array} \tag{7}
$$

**Proof.** Throughout the box $\|g_i\|_2\le F_i$; by using the same standard normal for the center and the trial marginal, their $L^2$ distance is at most $e_i$ by Lipschitz continuity and the triangle inequality. Apply Cauchy–Schwarz to the change in mean, the difference of squares, and the two terms in the difference of products at fixed correlation. For the remaining change in correlation at fixed marginals, $|x^k-y^k|\le k|x-y|$ on $[-1,1]$ by factoring for $k\ge1$; the constant term cancels. Equations (1) and (5) yield
$$
 |K_f(x)-K_f(y)|
 \le |x-y|\sum_{k\ge1} k|u_{1k}u_{2k}|
 \le L^2\sigma_1\sigma_2 |x-y|.
$$
This proves (7), with no endpoint loss.

Thus shrinking input boxes in a bounded region and vanishing center tolerances give vanishing output widths. For a fixed box one can instead subdivide into rational boxes of mesh tending to zero, apply (7) with center tolerances tending uniformly to zero, and take the interval hull. Each local endpoint is within the center tolerance plus the local added radius of an attained value (the center's). These errors vanish uniformly, so the hull endpoints converge to the true infimum and supremum. A zero-width limit for arbitrary fixed boxes is **false**: take centered unit ReLUs with $\rho\in[0,1]$. The range contains both $1/(2\pi)$ and $1/2$. Likewise the one-point second moment is $\sigma^2/2$ for centered ReLU and varies on $\sigma\in[1,2]$.

## 4. Rates, including the effect of the ReLU kink

Here $\asymp$ means upper and lower bounds by positive constants for all sufficiently large $n$, at fixed marginal parameters. The following are rates of the **computable bound** (4) with exact inputs, not lower bounds on every signed error. Write $q_i=\sigma_i/\sqrt{1+\sigma_i^2}$ in the GELU row only.

$$
\begin{array}{c|c|c}
 f & R_{in}\ \asymp & \sqrt{R_{1n}R_{2n}}\ \asymp\\ \hline
 \mathrm{ReLU} & n^{-3/2} & n^{-3/2}\\
 \tanh & \exp(-\pi\sqrt n/\sigma_i) &
 \exp[-(\pi/2)(1/\sigma_1+1/\sigma_2)\sqrt n]\\
 \mathrm{GELU} & n^{-1/2}q_i^{2n} & n^{-1/2}(q_1q_2)^n\\
 \mathrm{SiLU} & \exp(-2\pi\sqrt n/\sigma_i) &
 \exp[-\pi(1/\sigma_1+1/\sigma_2)\sqrt n]
\end{array} \tag{8}
$$

Multiply the last column by $r^n$ for $B_n$. In particular the two meromorphic smooth activations do **not** generally give exponential-in-$n$ decay at $+1$: take identical marginals, when the error is the remainder itself. At fixed $0<r<1$ there is an extra improvement for the actual tail: the powers of $n$ multiplying $r^n$ in the ReLU, tanh, SiLU rows can respectively be taken as $n^{-5/2},n^{-1/2},n^{-1/2}$ in an upper bound, retaining the displayed exponentials. At $r=0$ the error vanishes for $n\ge1$.

Here is a derivation including the oscillations for nonzero means. It uses no numerical asymptotic formula as a certificate.

### 4.1. Fourier representation of the coefficients

Temporarily suppress the marginal index. For ReLU, let $b=-\mu/\sigma$, $p=\Phi(-b)$, $d_0=\phi(b)$. Directly,
$$
 \alpha_0=\mu p+\sigma d_0,\quad
 M=(\mu^2+\sigma^2)p+\mu\sigma d_0,\quad
 \alpha_1=\sigma p,\quad
 \alpha_k=\sigma d_0 H_{k-2}(b)\quad(k\ge2). \tag{9}
$$
Indeed on $z>b$ the function is $\mu+\sigma z$, and the first two unnormalized truncated moments of $z$ are $d_0,p+b d_0$ by $\phi'=-z\phi$. For $k\ge1$ integrate by parts once as in (5), using $g'=\sigma\mathbf 1_{(b,\infty)}$ a.e.; for $k\ge2$ integrate $\phi H_{k-1}=-(\phi H_{k-2})'$ on that half-line.

Use $\widehat h(t)=\int e^{-itx}h(x)\,dx$, also for finite measures. Take $d=1$ for tanh and $d=2$ otherwise. For the smooth cases put $\nu(dx)=g^{(d)}(x)\,dx$, and for ReLU put $\nu=\sigma\delta_b$. For $k\ge d$,
$$
 \alpha_k=\int H_{k-d}\phi\,d\nu
 =\frac{1}{2\pi}\int_{\mathbb R}(it)^{k-d}e^{-t^2/2}\widehat\nu(t)\,dt. \tag{10}
$$
The first equality is (9) or repeated integration by parts; the smooth derivatives used in the boundary terms are polynomially bounded. The measures are finite as also seen below. For the second equality differentiate the Gaussian Fourier integral $\phi(x)=(2\pi)^{-1}\int e^{-itx}e^{-t^2/2}\,dt$ and use $\phi H_j=(-1)^j\phi^{(j)}$. All interchanges follow from integrability of powers times the Gaussian and finiteness of $|\nu|$.

Put $\xi=\mu/\sigma$. For the smooth cases the transform is $\sigma^{d-1} e^{i\xi t}\widehat{f^{(d)}}(t/\sigma)$ by substitution; for ReLU it is $\sigma e^{i\xi t}$. The other transforms at frequency $v$ are
$$
 \widehat{\tanh'}(v)=\frac{\pi v}{\sinh(\pi v/2)},\qquad
 \widehat{\mathrm{GELU}''}(v)=(1+v^2)e^{-v^2/2},\qquad
 \widehat{\mathrm{SiLU}''}(v)=
  \frac{(\pi v)^2\cosh(\pi v)}{\sinh^2(\pi v)}, \tag{11}
$$
with continuous values at zero. To verify the first, integrate $e^{-ivz}/\cosh^2 z$ counterclockwise on the rectangle with bottom $[-R,R]$ and height $\pi$. The vertical sides vanish in the limit since $|\cosh(x+iy)|^2=\sinh^2 x+\cos^2 y$. The horizontal sum tends to $(1-e^{\pi v})\widehat{\tanh'}(v)$. At $i\pi/2$ the Laurent principal part of $\cosh^{-2}z$ is $-(z-i\pi/2)^{-2}$, so the residue of the integrand is $iv e^{\pi v/2}$. The residue theorem gives the formula for $v\ne0$, then use continuity. GELU has second derivative $(2-x^2)\phi(x)$, giving the second formula by differentiation of the Gaussian transform. For the sigmoid $p(x)$, $p'(x)=\tfrac14\cosh^{-2}(x/2)$ has transform $J(v)=\pi v/\sinh(\pi v)$. The transform of $2p'+xp''$ is $2J-(vJ)'$, giving the last formula. Here $p'$ and $p''$ decay exponentially, justifying the differentiation and integration by parts.

The negative half of (10) is the conjugate of the positive half. Define constants by the following table, using $q=1$ except for GELU:
$$
\begin{array}{c|ccccc|l}
 &d&m&q&a&\kappa&W(t),\ t>0\\ \hline
 \mathrm{ReLU}&2&2&1&0&\sigma&1\\
 \tanh&1&0&1&\pi/(2\sigma)&2\pi/\sigma&(1-e^{-\pi t/\sigma})^{-1}\\
 \mathrm{GELU}&2&0&\sigma/\sqrt{1+\sigma^2}&0&1/\sigma&1+\sigma^2/t^2\\
 \mathrm{SiLU}&2&0&1&\pi/\sigma&2\pi^2/\sigma&
 (1+e^{-2\pi t/\sigma})/(1-e^{-2\pi t/\sigma})^2
\end{array}
$$
Substitution in (10) gives
$$
 u_k=\frac{\kappa}{\pi\sqrt{k!}}\operatorname{Re}\left[
 i^{k-d}\int_0^\infty t^{k-m}e^{-t^2/(2q^2)+(-a+i\xi)t}W(t)\,dt\right]. \tag{12}
$$
In all rows $|W(t)-1|\le C/t^2$: multiply by $t^2$ and check the finite limits at zero and infinity.

### 4.2. A local Gaussian estimate with error

Let $\lambda=q(-a+i\xi)=-A+iB$, and $\theta_k=(k-d)\pi/2+B\sqrt{k}-AB/2$. For a positive constant $C_0$ and a complex constant $D_0$ depending on the marginal,
$$
 u_k=C_0 q^k k^{-m/2-1/4} e^{-A\sqrt k}
 \left(\cos\theta_k+k^{-1/2}\operatorname{Re}(D_0e^{i\theta_k})+O(k^{-1})\right). \tag{13}
$$
The error inside the parentheses is **additive**, including at zeros. Only the leading term with $o(1)$ error is needed for (8).

To prove this, set $t=qs$, $s=\sqrt k+y$ in (12). Factor out
$q^{k-m+1} k^{(k-m)/2} e^{-k/2+\lambda\sqrt k}$
from the integral. The remaining integrand, on $y>-\sqrt k$, is
$$
 e^{\lambda y} W(qs)\exp\left((k-m)\log(1+y/\sqrt k)-\sqrt k\,y-y^2/2\right).
$$
For $j=m,m+2$ the exponent with $m$ replaced by $j$ has value zero and derivative $-j/\sqrt k$ at zero, and second derivative $\le-1$ for $k\ge j$. Thus by the bound on $W$ the absolute integrand is at most a constant times $e^{-y^2/2+(|\lambda|+m+2)|y|}$: the extra $s^{-2}$ term uses $j=m+2$ with factor $1/k$. Outside $|y|\le k^{1/12}$ the integral is smaller than every inverse power of $k$ by Gaussian decay. On that window the exponent is
$$
 -y^2+(y^3/3-my)/\sqrt k+O((y^2+y^4)/k).
$$
This follows by Taylor expansion of $\log(1+x)$ through degree three for $|x|\le1/2$. The correction to $-y^2$ is uniformly small, so Taylor expansion of its exponential and $W(qs)=1+O(k^{-1})$ give the integrand
$$
 e^{-y^2+\lambda y}\left(1+(y^3/3-my)/\sqrt k+
 O((1+|y|^6)/k)\right).
$$
The error integrates to $O(k^{-1})$ and the two main integrals can be extended to the line with negligible error. The first is $J_0=\sqrt\pi e^{\lambda^2/4}$ (complete the square for the real part and use the Gaussian characteristic function), the second is a fixed complex constant $J_1$ multiplying $1/\sqrt k$. In particular $J_0\ne0$ and its phase is $-AB/2$ modulo $2\pi$.

For the factorial normalization, $\log(k!)-(k+1/2)\log k+k$ has successive differences $1-(k+1/2)\log(1+1/k)=O(k^{-2})$, hence equals a constant plus $O(k^{-1})$. Thus $\sqrt{k!}=c\, k^{k/2+1/4}e^{-k/2}(1+O(k^{-1}))$ for $c>0$. Combining factors gives (13) with $C_0=\kappa q^{1-m}|J_0|/(\pi c)$ and $D_0=J_1/J_0$.

### 4.3. Summing energies; exact domain of convergence

Successive phases in (13) differ by $\pi/2+O(k^{-1/2})$. Consequently the sum of the squares of the two parenthetical factors for $k,k+1$ is $1+O(k^{-1/2})$. Their squared prefactors have ratio tending to $q^2>0$. Therefore
$$
 u_k^2+u_{k+1}^2\asymp q^{2k} k^{-m-1/2}e^{-2A\sqrt k}.
$$
Summing disjoint pairs from $n$ proves (8): for ReLU compare the sum of $k^{-5/2}$ to its integral, for GELU use the first pair and a geometric majorant, and for tanh and SiLU compare the decreasing summand to the integral
$\int_n^\infty x^{-1/2}e^{-2A\sqrt x}\,dx=e^{-2A\sqrt n}/A$. Passing from every other index to all indices changes these estimates by at most a constant factor.

Restore marginal indices, and set $Q=q_1q_2$, $A_*=A_1+A_2$, $p_*=m+1/2$, $C_*=C_{01}C_{02}>0$ (product of the two constants $C_0$). Write $\psi_i(x)=B_i\sqrt x-A_iB_i/2$. Multiplication of (13) yields
$$
 u_{1k}u_{2k}=C_* Q^k k^{-p_*} e^{-A_*\sqrt k}
 [P_0(k)+k^{-1/2}P_1(k)+O(k^{-1})], \tag{14}
$$
where
$$
 P_0(k)=\tfrac12\left[\cos(\psi_1(k)-\psi_2(k))
       +(-1)^{k-d}\cos(\psi_1(k)+\psi_2(k))\right],
$$
and $P_1$ is a fixed real linear combination of cosines and sines with those same arguments and respective parity factors $1,(-1)^{k-d}$. This follows by the product-to-sum identities, including the two first-order terms in (13).

Allowing $r=|\rho|$ also outside the correlation domain for the power-series question, for $0<rQ<1$ summing the decreasing nongeometric factors against a geometric series gives
$$
 |K_f-S_n|=O\left((rQ)^n n^{-p_*} e^{-A_*\sqrt n}/(1-rQ)\right) \tag{15}
$$
in the correlation domain, and absolute convergence throughout $rQ<1$. For infinitely many $k$ the absolute leading factor $|P_0(k)|$ is bounded below by a positive constant. Indeed for $k\equiv d\bmod 2$ it is the absolute product of two cosines in $x=\sqrt k$ with phases $B_i x-A_iB_i/2$. Neither cosine vanishes identically (a zero frequency gives $1$), so the product is a nonzero trigonometric polynomial. Its mean square on $[0,T]$ tends to a strictly positive number: group the distinct real frequencies and integrate each exponential, leaving the sum of squared coefficient moduli. Hence the product stays away from zero along an unbounded sequence, and its bounded derivative and the vanishing mesh of the specified $\sqrt k$ transfer this to that parity. Thus for $rQ>1$ terms do not tend to zero. Also for fixed $0<rQ<1$ the order in (15) cannot be replaced by little-oh in $n$: two successive tails differ by the term at $n$, whose magnitude along that subsequence is bounded below by a positive constant times $(rQ)^n n^{-p_*} e^{-A_*\sqrt n}$.

The only real boundary not already settled by (1) is GELU at $\rho=\epsilon/Q$, $\epsilon=\pm1$. Here $A_*=0,\ p_*=1/2,\ d=2$. Pair indices $k,k+1$ starting at even $k$. Their combined term by (14) is
$$
 C_* k^{-1/2}\cos((B_1-\epsilon B_2)\sqrt k)+O(k^{-1}),
$$
since the alternating part cancels to leading order and the change of each phase is $O(k^{-1/2})$. There are arbitrarily far intervals of fixed positive length in $\sqrt k$ on which the cosine is at least $1/2$ (also for frequency zero). In such a block starting at $\sqrt k$ near $T$ there are order $T$ consecutive even indices, each pair contributing at least a constant times $1/T$ for large $T$. This violates the Cauchy criterion for the original series, proving the real-domain statements.

### 4.4. More precisely, the signed tail at the endpoints

These refinements illustrate why (8) describes the bound rather than necessarily the signed error. GELU is already covered by (15) since $Q<1$. For the other three rows let $\rho=\epsilon=\pm1$,
$$
 \Delta=B_1-\epsilon B_2,\qquad
 \delta=(A_1B_1-\epsilon A_2B_2)/2,\qquad
 \tau=\begin{cases}1&\epsilon=1,\\(-1)^d&\epsilon=-1.\end{cases}
$$
The nonalternating part of $\epsilon^k P_0(k)$ is $\tau\cos(\Delta\sqrt k-\delta)/2$; the other part carries $(-1)^k$.

For ReLU,
$$
 K_f-S_n=
 \begin{cases}
 (C_*/3)n^{-3/2}+O(n^{-2}), &\Delta=0,\\
 -(C_*/\Delta)n^{-2}\sin(\Delta\sqrt n)+O(n^{-5/2}), &\Delta\ne0 .
 \end{cases} \tag{16}
$$
For tanh and SiLU,
$$
 K_f-S_n=C_*\tau e^{-A_*\sqrt n}\operatorname{Re}
 \frac{e^{i(\Delta\sqrt n-\delta)}}{A_*-i\Delta}
 +O(n^{-1/2}e^{-A_*\sqrt n}). \tag{17}
$$

To see (16), use $F(x)=x^{-p}e^{i\omega\sqrt x}$ for $p=5/2,3$ and fixed real $\omega$. The ordinary sum from $n$ differs from its integral from $n$ by $O(n^{-p})$: the trapezoid rule contributes the half-endpoint and an error bounded by a constant times $\int_n^\infty |F''|=O(n^{-p})$. Indeed on each unit interval the trapezoid error is obtained by integrating $F''$ against the translated kernel $t(1-t)/2$, by two integrations by parts. The alternating sum is $O(n^{-p})$ by subtracting the full sum from twice the even-index sum (same estimate with step two, moving the lower endpoint by at most one). For $\omega\ne0$, putting $y=\sqrt x$ and integrating $2y^{1-2p}e^{i\omega y}$ twice by parts gives leading term $-2n^{1/2-p}e^{i\omega\sqrt n}/(i\omega)$ and error $O(n^{-p})$; the integral of the absolute second derivative of $2y^{1-2p}$ is of that order. For $\omega=0$ the integral is $n^{1-p}/(p-1)$. Apply these facts to (14): the nonalternating first correction has the same frequency $\Delta$ as the leading term, and the absolute remainder sums to $O(n^{-5/2})$. This gives (16).

For (17) take $F(x)=x^{-1/2}e^{(-A_*+i\omega)\sqrt x}$. Now $A_*>0$ and $\int_n^\infty |F'|=O(n^{-1/2}e^{-A_*\sqrt n})$ by differentiation and $y=\sqrt x$. This controls both the sum-minus-integral (compare on each unit interval) and the alternating sum (pair consecutive terms). The integral is $2e^{(-A_*+i\omega)\sqrt n}/(A_*-i\omega)$; the remaining terms of (14) are bounded in sum by a constant times $\sum_{k\ge n}k^{-1}e^{-A_*\sqrt k}=O(n^{-1/2}e^{-A_*\sqrt n})$. This proves (17). In particular there can be phase cancellation. When $\Delta\ne0$, the leading oscillations in (16) and (17) attain a fixed fraction of their amplitude infinitely often by the vanishing mesh of $\sqrt n$. If $\Delta=0$ and the leading real part in (17) vanishes, its error order is still attained up to a constant along a subsequence by taking the difference of successive tails along the subsequence where $|P_0(k)|$ is bounded below in (14).

## 5. Lean / Mathlib proof order

I inspected the local sources (Mathlib checkout `d13f23b723b8a846827a245b89c10fc7d3f11612`). Below, **library** means Mathlib, **local** means the separate Tensor-Engine sources under `formal/TensorEngine/Proofs/Core/`, primarily namespace `TensorEngine.Core.HermiteGauss`. **New** denotes a lemma to prove or assemble, not a claim that no equivalent result exists anywhere. This is a proof plan, not a claim of a new Lean build.

1. **Gaussian laws and integrability.** Use `gaussianReal 0 1` (variance parameter), `HasGaussianLaw`, mapping under continuous linear maps, `HasGaussianLaw.map_eq_gaussianReal`, `mgf_gaussianReal`, `integrable_exp_mul_gaussianReal`, `memLp_id_gaussianReal`, `Measure.ext_of_charFun` / `Measure.ext_of_charFunDual` (**library**). Prove the standardization and equality in law with the product-space construction in §1 (**new** bridge); linear combinations or dual characteristic functions avoid invertibility hypotheses. Prove the activation growth, measurability and `MemLp` for the affine compositions; **local** `polyBounded_memLp` in `HermiteDeriv.lean` is useful.
2. **Hermite algebra, orthogonality and pair diagonalization.** **Library** `Polynomial.hermite` over the integers, `hermite_succ`, `hermite_monic`, explicit coefficients and `Polynomial.deriv_gaussian_eq_hermite_mul_gaussian` in `RingTheory/Polynomial/Hermite/`. Cast to the reals. I did not find the Gaussian orthogonality and OU diagonal theorem as such in Mathlib. **Local** `HermiteGauss.lean` already has `hermiteR`, `hermite_orthogonal` and `ou_diag` (the inner integral over the independent noise). These allow a polynomial/Stein route instead of formalizing bivariate power-series comparison.
3. **Completeness and Parseval.** From zero moments prove a.e. vanishing by positive and negative densities as in §1 (finite measures, exponential integrability, dominated convergence, characteristic-function uniqueness and uniqueness of densities). **Library** tools include `withDensity_eq_iff_of_sigmaFinite`, `MeasureTheory.L2.inner_def`, `HilbertBasis.mkOfOrthogonalEqBot`, `HilbertBasis.hasSum_repr` and `HilbertBasis.hasSum_inner_mul_inner`. Gaussian Hermite completeness is not a library fact I found; **local** `HermiteDensity.lean` supplies `ae_zero_of_orthogonal_monomials`, `basisVec_complete`, `hermiteBasis`, `inner_basisVec` and `hasSum_coef_sq`. For the checker keep the unnormalized `coef` and factorials.
4. **Bilinear Mehler.** **Local** `MehlerFormula.lean` has `measurePreserving_corr`, `pairForm_toLp` for two functions and `pairForm_basisVec`. These use measure-preserving pullbacks, integrability of products of two $L^2$ functions and Fubini. Its `continuous_pairForm` and `hasSum_mehler` are diagonal statements. **New:** prove continuity on the product by taking the inner product of the two continuous linear isometries applied to the two projections; use two `hasSum_repr` limits and `pairForm_basisVec` to obtain `HasSum` with the two different coefficients. Alternatively, after proving swap symmetry by joint law, subtract the diagonal formulas for $g+h$ and $g-h$ and divide by four. This is a proof shortcut, not a request for quadrature of $(g\pm h)^2$.
5. **Absolute summability, residual identity, tail square inequality.** **Library** inner product Cauchy–Schwarz and $\ell^2$ infrastructure (`lp.summable_inner`, `Analysis/InnerProductSpace/l2Space`); or use `Finset.sum_mul_sq_le_sq_mul_sq` on finite segments of absolute values. **New:** (3) minus the prefix gives the shifted nonnegative series; pass finite Cauchy–Schwarz to limits, obtaining $(K_f-S_n)^2\le r^{2n}R_{1n}R_{2n}$. Summability can first be discharged with $2|uv|\le u^2+v^2$. Connect `HasSum` to ordinary prefix limits, including $n=0,\rho=0$.
6. **Signed interval certificate.** **New:** give a real containment predicate for rational endpoint pairs, prove the signed product, square lower bound and finite fold rules, then the nonnegative rational radius test and (6) by casting and comparing squares. Prove refinement/termination separately from soundness. A direct use of a nonnegative-coefficient fit predicate for the cross sequence is invalid.
7. **Weighted energy and box extension.** **Local** `HermiteDeriv.lean` has `coef_deriv` and `SmoothPoly.hasSum_descFactorial` for suitable smooth functions. **New:** affine bounds for the activations, a split half-line proof at the ReLU kink (do not assume everywhere differentiability), then (5), power differences, (7) and the finite hull/convergence lemmas.
8. **Separate analytic and example layers.** For the sharper rates prove (9)–(14), the paired comparison, and the oscillatory sum estimates separately. **Library** Gaussian Fourier integrals, calculus under an integral, complex integration, asymptotics and Stirling tools are available; the particular transform/contour evaluations, local Laplace estimates and tail classifications here should be treated as **new**. Similarly, Mathlib has Poisson summation (e.g. `Real.tsum_eq_tsum_fourier`), but the explicit strip, grid and interval bounds in §6 would need to be assembled if reproducing that input generator in Lean. Neither layer is needed for soundness of the checker given the question's one-dimensional oracle.

## 6. Certified examples

The argument tuples below are in the order $(\mu_1,\sigma_1,\mu_2,\sigma_2,\rho)$:
$$
 \mathrm A=(1/2,1,1/2,1,3/10),\quad
 \mathrm B=(1/2,1,-1,2,7/10),\quad
 \mathrm C=(1,1/2,0,3/2,-2/5).
$$
The main intervals use (6) at the displayed $n$, rounded **out** to 12 places. All have width below $10^{-6}$. The $n$ is minimal for the symmetric bound (4) with exact prefix and exact remainders, not necessarily minimal for other certificates. As a separate check, at $n=128$ the interval is $[l,l+10^{-19}]$ with $l$ in the last column. Thus all twelve targets agree when rounded to 15 places after the decimal point.

| $f$ | tuple | $n$ | enclosure at $n$ | $l$ at 128 |
|---|---|---:|---|---:|
| ReLU | A | 8 | [0.636101998016, 0.636102251567] | 0.6361021406182936296 |
| ReLU | B | 21 | [0.632537455988, 0.632538416561] | 0.6325379050169588714 |
| ReLU | C | 8 | [0.455605262104, 0.455606137029] | 0.4556057566163200450 |
| tanh | A | 7 | [0.183710964296, 0.183711366299] | 0.1837112437237205843 |
| tanh | B | 17 | [0.148012685931, 0.148013193591] | 0.1480128714080433009 |
| tanh | C | 7 | [-0.063702493509, -0.063701815340] | -0.0637019154688419821 |
| GELU | A | 6 | [0.496688387184, 0.496689265796] | 0.4966890946906719066 |
| GELU | B | 14 | [0.544255628430, 0.544255998816] | 0.5442557245392330295 |
| GELU | C | 6 | [0.288034049735, 0.288034800418] | 0.2880341545079289113 |
| SiLU | A | 5 | [0.390220799121, 0.390221724337] | 0.3902215904352818892 |
| SiLU | B | 11 | [0.442871838317, 0.442872375931] | 0.4428719049226787526 |
| SiLU | C | 5 | [0.175241323178, 0.175242280668] | 0.1752417851359716415 |

### 6.1. Certifying the one-dimensional values for this table

Here are details and executable integer/rational code so the numbers do not depend on assuming that some floating-point quadrature was accurate. This is just one way to instantiate the allowed inputs, specialized to these rows and $0\le k<128$. For ReLU use (9). For the smooth rows use the finite trapezoidal sum of step $h=1/32$ at $x=j/32,\ |j|\le1280$, including both outer nodes with full weight. Apply it to
$$
 F(z)=\phi(z)g(z)H_k(z)\qquad\text{or}\qquad F(z)=\phi(z)g(z)^2.
$$
The respective absolute quadrature errors are bounded by $10^{-30}\sqrt{k!}$ and $10^{-30}$.

**Strip error proof.** All rows here have $|\mu|\le1,\ \sigma\le2$. On $z=x+iy,\ |y|\le1/2$, the input to the activation has imaginary part of modulus at most 1. In that input strip tanh has modulus at most 2 (use the formula for $|\cosh|^2$ in §4 and $\cos 1\ge1/2$), the sigmoid at most 1 (the exponential in its denominator has nonnegative real part), and $\Phi$ at most $1+e^{1/2}/\sqrt{2\pi}<2$ by integrating $\phi$ vertically from the real axis. There are no poles there, and $|g(x+iy)|\le4(1+|x|)$. Also $|\phi(x+iy)|\le2\phi(x)$. By multiplying generating functions,
$$
 H_k(x+iy)=\sum_{j=0}^k \binom{k}{j}(iy)^j H_{k-j}(x).
$$
The $L^2(\gamma)$ norm as a function of $x$ is at most $\sqrt{k!}\exp(|y|\sqrt k)$, by the triangle inequality and
$\binom{k}{j}\sqrt{(k-j)!/k!}\le k^{j/2}/j!$. Since $\|4(1+|x|)\|_2\le8$, Cauchy–Schwarz bounds the horizontal $L^1(dx)$ norm of $F$ by $10^4\sqrt{k!}$ in the first case ($16e^6<10^4$), $10^4$ in the second.

If this norm bound is $M$, shifting the Fourier integral to $y=-\operatorname{sgn}(t)/2$ gives $|\widehat F(t)|\le M e^{-|t|/2}$ by Cauchy's theorem; the sides vanish by Gaussian decay times polynomial growth uniformly in the strip. To see the grid error directly, the continuous $h$-periodic function $h\sum_{j\in\mathbb Z}F(x+jh)$ has Fourier coefficients $\widehat F(2\pi m/h)$, by integrating over one period (uniform absolute convergence there). These coefficients are absolutely summable, so its Fourier series equals the function: the continuous difference has all coefficients zero, hence is zero by density of trigonometric polynomials. At zero, subtracting the constant coefficient gives absolute error at most $2M/(e^{32\pi}-1)$.

For the omitted samples, $x\ge40$ implies $|H_k(\pm x)|\le x^k e^{k^2/(2x^2)}\le x^k e^6$ by the explicit polynomial formula. Thus both integrands at $\pm x$ have modulus at most $64e^6 x^{130}e^{-x^2/2}$. The latter has logarithmic derivative $\le-36$ there. Comparing the positive grid tail on either side to the integral starting at 40 gives total error at most $128e^6\,40^{130}e^{-800}/36<10^{-50}$. These bounds imply the advertised errors (even $\pi>3,\ 27/10<e<11/4$ suffice for the comparisons).

### 6.2. Arithmetic and reproduction

Pairs are integer lower/upper numerators. The elementary functions and raw inputs use denominator $D=10^{200}$. `sc` multiplies by a signed rational with positive denominator and rounds outward; `mul` multiplies numerators, `fm` rescales a product to denominator $D$. `inv` is only applied to positive intervals. Dependency in a square may make a lower bound negative, which is harmless for an upper bound on the remainder.

* For $1/\sqrt{2\pi}$ use $\pi=16\arctan(1/5)-4\arctan(1/239)$. Indeed twice and four times the first angle have tangents $5/12$ and $120/119$, and subtracting the second angle from four times the first gives tangent 1 in $(0,\pi/2)$. The alternating arctan series through 160 terms in each gives total error below $1/D$ by the first omitted terms. Integer square root after division then brackets $D/\sqrt{2\pi}$.
* `series` uses terms $(-r)^i/i!$ with $r=a/b$, optionally divided by $2i+1$ to integrate $e^{-rs^2}$ over $0\le s\le1$. Taylor's theorem on the negative real axis bounds either error by $r^{n+1}/(n+1)!<1/D$ for the asserted ranges and degrees. `E` uses argument reduction and ten squarings. `Phi` uses $\Phi(x)=1/2+x\phi(0)\int_0^1e^{-x^2s^2/2}\,ds$; at $|x|\ge16$ the smaller tail is $\le\phi(16)/16<10^{-56}$, by inserting $z/16$ in the positive tail integral.
* `H` yields the exact integers $32^k H_k(j/32)$ by the Hermite recurrence. Thus the raw-sum scaling includes both $32^{-k}$ and the grid weight $1/32$. The intervals include both the quadrature error and all arithmetic rounding. The parameters `m,s` encode $2\mu,2\sigma$.
* Prefix and residual endpoints are then computed on the $1/G$ grid, $G=10^{50}$. If the two residual upper numerators are $u,v$, the code uses `isqrt(u*v)+1` as an upper numerator for their geometric mean before multiplying by $|\rho|^n$ and rounding up again. At each smaller $n$ the assertion checks positive residual lower bounds $a/G,b/G$ and $4\cdot10^{12}|\rho|^{2n}ab>G^2$, proving $2B_n>10^{-6}$. Thus the displayed minimality is certified rather than inferred from a failed refinement.

The following is standalone Python 3.9+ (standard library only). It prints the first successful result and the refined result separately.

```python
from fractions import Fraction as Q
from math import factorial as fac, isqrt
from functools import cache

D = 10**200
N = 128
def pt(x): return x,x
def add(I,J): return I[0]+J[0], I[1]+J[1]
def mul(I,J):
    P = [x*y for x in I for y in J]
    return min(P),max(P)
def sc(I,m,d=1):
    a,b = sorted([I[0]*m,I[1]*m])
    return a//d, -((-b)//d)
def fm(I,J): return sc(mul(I,J),1,D)
def inv(I):
    a,b = I
    assert a>0
    return D*D//b, -((-D*D)//a)
def err(I,e): return add(I,(-e,e))
def ac(b):
    return sum(Q((-1)**k,(2*k+1)*b**(2*k+1)) for k in range(160))
P = 16*ac(5)-4*ac(239)
def cf(p):
    t = D*D/(2*p)
    return isqrt(t.numerator//t.denominator)
C = cf(P+Q(1,D)), cf(P-Q(1,D))+1
one = pt(D)
def series(a,b,h):  # exp(-a/b), or its integral with a/b multiplied by s^2, 0<=s<=1
    n = 140 if not h else 800
    assert 0<=a<=(128 if h else 1)*b
    assert (128 if h else 1)**(n+1)*D < fac(n+1)
    u = v = one
    for i in range(1,n+1):
        u = sc(u,-a,b*i)
        v = add(v,sc(u,1,2*i+1) if h else u)
    return err(v,1)
@cache
def E(a,b):
    v = series(a,1024*b,False)
    for _ in range(10): v = fm(v,v)
    return v
@cache
def Phi(j):   # at j/64
    if abs(j)>=16*64: return err(pt(D if j>0 else 0),D//10**56)
    return add(pt(D//2),sc(fm(C,series(j*j,8192,True)),j,64))
def H(j):
    u,v = 0,1
    for k in range(N):
        yield v
        u,v = v,j*v-1024*k*u
def relu(m,s): # twice mean and twice sd
    j = -32*m//s
    assert j*s == -32*m
    p,d = Phi(-2*j),fm(C,E(j*j,2048))
    a = [sc(add(sc(p,m),sc(d,s)),1,2),sc(p,s,2)]
    for k,h in enumerate(H(j)):
        if k+2<N: a.append(sc(d,h*s,2*32**k))
    return a,sc(add(sc(p,m*m+s*s),sc(d,m*s)),1,4)
def F(f,j):
    if f=='gelu': return sc(Phi(j),j,64)
    if f=='tanh':
        t = inv(add(one,E(2*abs(j),64)))
        return sc(add(sc(t,2),pt(-D)),1 if j>=0 else -1)
    u = E(abs(j),64)
    v = inv(add(one,u))
    return sc(v if j>=0 else fm(u,v),j,64)
def raw(f,m,s):
    if f=='relu': return relu(m,s)
    a = [pt(0)]*N
    b = pt(0)
    for j in range(-1280,1281):
        t = F(f,32*m+s*j)
        w = fm(fm(C,E(j*j,2048)),t)
        b = add(b,fm(w,t))
        for k,h in enumerate(H(j)):
            a[k] = add(a[k],sc(w,h))
    e = D//10**30
    return [err(sc(v,1,32**(k+1)),e*(isqrt(fac(k))+1))
            for k,v in enumerate(a)],err(sc(b,1,32),e)

# Convert raw intervals to grid 1/G for all sums.
G = 10**50
def prod(x,y,k,r):
    t = r**k*G/(D*D*fac(k))
    return sc(mul(x,y),t.numerator,t.denominator)
@cache
def inp(f,m,s):
    a,b = raw(f,m,s)
    R = [sc(b,G,D)]
    for k,x in enumerate(a):
        R.append(add(R[-1],sc(prod(x,x,k,Q(1)),-1)))
    return a,R
def dec(x,p):
    return ('-' if x<0 else '')+str(abs(x)//10**p)+'.'+str(abs(x)%10**p).zfill(p)
def show(I,p):
    u,v = sc(I,10**p,G)
    return dec(u,p),dec(v,p)
def run(f,A,B,r):
    a,U = inp(f,*A)
    b,V = inp(f,*B)
    S = pt(0)
    first = None
    for n in range(N+1):
        z = abs(r)**n
        t = isqrt(U[n][1]*V[n][1])
        T = ((t+1)*z.numerator)//z.denominator+1
        I = err(S,T)
        if first is None:
            if I[1]-I[0]<=G//10**6:
                first = n,show(I,12)
            else:
                assert min(U[n]+V[n])>0 and 4*10**12*z*z*U[n][0]*V[n][0]>G**2
        if n<N: S = add(S,prod(a[n],b[n],n,r))
    assert first is not None
    print(f,r,first,show(I,19),flush=True)
for f in ['relu','tanh','gelu','silu']:
    run(f,(1,2),(1,2),Q(3,10))
    run(f,(1,2),(-2,4),Q(7,10))
    run(f,(2,1),(0,3),Q(-2,5))
```
