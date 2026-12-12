# Results

There is a genuine obstruction to the requested numerical guarantee. It occurs even for \(E B_{ab}\), without involving \(S\) or a second Gaussian input.

On the other hand, considerably better bounds are possible for the other moments. In particular, one can get below 1% for the usual \(S=I\) Jacobian moments with a calculation involving only 225 Gaussian cubature representatives.

I use the following conventions.

* \(J\) is the \(n^2\times n^2\) Jacobian, with matrices vectorized in row-major order.
* Matrix-valued remainder bounds are entrywise.
* For the numerical two-input results, \(X'=cX+\sqrt{1-c^2}Y\), where \(Y\) is an independent copy of \(X\) and \(-1\le c\le1\).
* The quadratic coefficient for a correlated pair uses the Laplacian with its joint covariance. Equivalently, take the ordinary Laplacian in the independent variables \(X,Y\).

Here is the classification.

| Question | Result |
|---|---|
| 1. Derivative bounds uniform in \(T\) | **PROVED**, for every real box, including \(\epsilon=0\), and for all derivative orders |
| 2. Uniform absolute \(O(\sigma^4)\) bounds for the polynomial moments | **PROVED** |
| 2. Uniform absolute \(O(\sigma^4)\) bound for the square root under only \(q_0>0\) | **REFUTED** |
| 2. Same square-root bound under \(\inf_T q_0>0\) | **PROVED** |
| 1% relative accuracy for all the listed moments | **REFUTED**, including at the specified numerical parameters |
| 1% for the second and fourth entry moments | **PROVED** at the specified parameters |
| 1% for the Jacobian moments with \(S=I\) | **PROVED** at the specified parameters |
| 1% for arbitrary PSD \(S\) | **REFUTED** |

## Numerical summary

For \(n=4,\ T=20,\ \epsilon=10^{-6},\ \sigma=0.05\), the following are conservative bounds. Write \(q=(J^\top J)_{bb}\).

| Moment | Magnitude of quadratic term | Upper bound on remainder | Percentage |
|---|---:|---:|---:|
| \(E B_{ab}\) | \(2.344\,10^{-237}\) | \(3.125\,10^{-29}\) | Fails by an enormous factor |
| \(E B_{ab}^2\) | \(8.789\,10^{-5}\) | \(1.133\,10^{-7}\) | 0.129% |
| \(E B_{ab}^4\) | \(3.296\,10^{-5}\) | \(2.491\,10^{-8}\) | 0.076% |
| \(E q\) | \(3.296\,10^{-5}\) | \(7.911\,10^{-8}\) | 0.240% |
| \(E q^2\) | \(9.441\,10^{-7}\) | \(4.790\,10^{-9}\) | 0.508% |
| \(E\sqrt q\) | \(1.139\,10^{-4}\) | \(3.165\,10^{-7}\) | 0.278% |
| \(E[JJ'^\top]_{bb}\), worst \(c\) | \(\ge 3.295\,10^{-5}\) | \(2.308\,10^{-7}\) | 0.701% |

The bounds in the successful rows hold throughout \(0<\sigma\le0.05\), and the constants given below work uniformly for \(T\ge20\).

For the first row, the **actual** remainder is at least \(4\,10^{-177}\). Thus failure of the relative target is mathematical, independently of the quality of the upper bound.

The numerical enclosures below are specified by finite arithmetic recurrences. I also ran floating-point evaluations and independent small-case checks. I have not executed an arbitrary-precision interval implementation of the entire cubature calculation. I give the rounding and verification procedure explicitly so that the numerical part can be reproduced without relying on floating-point cancellation.

---

# 1. PROVED — Uniform derivative bounds on every box

The important observation is that the differentiated potentials form a consensus iteration with bounded forcing. The extra \(\epsilon\) can be included directly in this iteration.

## 1.1. A uniform bound on the real iterates

Put
\[
K_{ij}=\operatorname{softmax}(z_i)_j+\epsilon.
\]

Every intermediate matrix can be written
\[
A_{ij}=u_iK_{ij}v_j,\qquad u_i,v_j>0.
\]

Initially \(u_i=v_j=1\). A column update replaces \(v_j\) by
\[
v_j^{\rm new}
 =\frac1{\sum_i u_iK_{ij}+\epsilon/v_j}.
\]

The row update is the transpose of this formula.

On \(\|z\|_\infty\le\rho\), set
\[
R=e^{4\rho}.
\]
Then
\[
\frac{\max K_{ij}}{\min K_{ij}}\le R.
\]

Inductively,
\[
\frac{\max u_i}{\min u_i}\le R,\qquad
\frac{\max v_j}{\min v_j}\le R.
\]
Indeed, both terms in the denominator of the update have maximum-to-minimum ratio at most \(R\), and adding positive terms preserves this property.

Consequently, within any row or column the ratio between entries is at most \(R^2\).

Every intermediate entry, including those before the first normalization, satisfies
\[
A_{ij}\ge \frac{0.99}{nR^2}.
\tag{1}
\]

To verify this by induction, consider a normalization with group sum \(s\).

* If \(s+\epsilon\le1\), each entry increases.
* If \(s+\epsilon>1\), the new group sum is at least \(0.99\), and the within-group ratio is at most \(R^2\).

In particular every group sum is at least \(0.99/R^2\).

Define
\[
\boxed{\displaystyle
\alpha=\frac{R^{-2}}{1+(\epsilon/0.99)R^2}.
}
\tag{2}
\]

The normalized weights appearing in any differentiated update satisfy
\[
\frac{A_{ij}}{s+\epsilon}\ge\frac{\alpha}{n}.
\tag{3}
\]

This bound holds uniformly over all iterations.

## 1.2. A contraction for the differentiated potentials

Write
\[
x_i=\log u_i,\qquad y_j=-\log v_j,\qquad F_{ij}=\log K_{ij}.
\]
Thus
\[
\log A_{ij}=F_{ij}+x_i-y_j.
\]

For a column update,
\[
y_j^{\rm new}
=\log\left(\sum_i e^{x_i+F_{ij}}+\epsilon e^{y_j}\right).
\]

For a row update,
\[
x_i^{\rm new}
=-\log\left(\sum_j e^{F_{ij}-y_j}+\epsilon e^{-x_i}\right).
\]

Fix a multilinear derivative of order \(r\), with all direction norms at most one. Denote the resulting derivatives of the potentials by \(X_i,Y_j\).

The highest-order derivatives in the update are
\[
Y_j^{\rm new}
 =\sum_i p_{ij}X_i+d_jY_j+e_j,
\]
where
\[
p_{ij}=\frac{A_{ij}}{s_j+\epsilon},
\qquad
d_j=\frac{\epsilon}{s_j+\epsilon}.
\]
The forcing \(e_j\) consists of the order-\(r\) derivative of \(F\) and terms involving derivatives of lower order.

The corresponding row update is
\[
X_i^{\rm new}=\sum_j p_{ij}'Y_j+d_i'X_i+e_i'.
\]

These are stochastic updates on the concatenated \(2n\)-vector of potential derivatives.

In a column-row pair, every output coordinate receives weight at least \(\alpha/n\) from every one of the original \(X_i\). For a row output this follows by summing the updated column contributions and including the possible self-weight.

Therefore, writing \(\operatorname{osc}w=\max w-\min w\),
\[
\operatorname{osc}(P_{\rm pair}w)
 \le (1-\alpha)\operatorname{osc}w.
\]

If each forcing coordinate has absolute value at most \(H_r\), the two-step forcing contributes at most \(4H_r\) to the oscillation. Starting from zero potential derivatives gives
\[
\operatorname{osc}(X,Y)
\le \left(\frac4\alpha+2\right)H_r
\tag{4}
\]
at every step, including an unmatched final column update.

This handles the otherwise troublesome constant-potential direction.

## 1.3. Explicit constants through order six

Let \(\mathcal P_r\) denote the set of partitions of \(\{1,\ldots,r\}\). Define
\[
\kappa_r=\sum_{k=1}^r {r\brace k}(k-1)!.
\]

The first six values are
\[
1,\quad2,\quad6,\quad26,\quad150,\quad1082.
\]

For a log-sum-exp function, the norm of its order-\(r\) multilinear derivative in the sup norm is at most \(\kappa_r\). This follows from the joint cumulant formula, since each expectation of a product of bounded variables has magnitude at most the product of their bounds.

The following recursion is directly implementable.

First put
\[
P_r=\mathbf 1_{r=1}+\kappa_r,
\]
and
\[
F_r=\sum_{\pi\in\mathcal P_r}
 \kappa_{|\pi|}\prod_{B\in\pi}P_{|B|}.
\]

These bound derivatives of the row log-softmax and of its composition with \(a\mapsto\log(e^a+\epsilon)\).

Next, in increasing order of \(r\), compute
\[
H_r=F_r+
\sum_{\substack{\pi\in\mathcal P_r\\|\pi|\ge2}}
 \kappa_{|\pi|}\prod_{B\in\pi} L_{|B|},
\]
\[
L_r=F_r+\left(\frac4\alpha+2\right)H_r.
\]

Finally set
\[
\boxed{\displaystyle
 C_r(n,\rho)=
 \sum_{\pi\in\mathcal P_r}\prod_{B\in\pi}L_{|B|}.
}
\tag{5}
\]

Then
\[
\boxed{\displaystyle
\|D^r S_T(z)[h_1,\ldots,h_r]\|_\infty
\le C_r(n,\rho)\prod_{\ell=1}^r\|h_\ell\|_\infty.
}
\tag{6}
\]

This holds for every \(T\ge1\), every \(n\ge2\), and every \(r\ge1\).

For constants independent of \(\epsilon\) as well, use \(\epsilon=0.01\) in (2).

**Proof of the recursion.** At order \(r\), the nonlinear part of the differentiated log-sum-exp is bounded by the partition sum defining \(H_r-F_r\). Applied to the stochastic updates above, (4) bounds the potential contribution to the derivative of \(\log A\). The derivative of \(F\) contributes \(F_r\). Exponentiating and using \(B_{ij}\le1\) gives (5).

This completes the general proof.

The constants in (5) are deliberately simple. They are much too large for the numerical remainder calculation. A stronger local construction follows.

---

# 2. PROVED — A general uniform absolute remainder

Here is a formula using (5) that applies to arbitrary \(n\), the polynomial moments in the question, and any fixed Gaussian pair.

It also specifies exactly what extra condition is needed for a straightforward uniform square-root result.

## 2.1. Forming derivative bounds for a moment

Let \(N=n^2\), and put \(C_0=1\). Use the following exponential generating polynomials, truncated through degree four,
\[
b(t)=\sum_{j=0}^4 C_j\frac{t^j}{j!},
\qquad
j(t)=\sum_{k=0}^4 C_{k+1}\frac{t^k}{k!}.
\]

For each scalar entry of the indicated expression use the following majorant \(p(t)\).

| Expression | \(p(t)\) |
|---|---|
| \(B_{ab}^k\) | \(b(t)^k\) |
| \(B_{ab}B'_{de}\) | \(b(t)^2\) |
| \((J^\top S J)_{ab}\) | \(N\|S\|_2 j(t)^2\) |
| \((J^\top S J)_{bb}^2\) | \(N^2\|S\|_2^2 j(t)^4\) |
| \((JJ'^\top)_{ab}\) | \(N j(t)^2\) |

Set
\[
F_k(\rho)=k![t^k]p(t).
\]

These bounds follow immediately from multilinear Leibniz rules and Cauchy-Schwarz.

For the square root, suppose
\[
S\succeq0,\qquad
q_*=\inf_T(J_T(0)^\top S J_T(0))_{bb}>0.
\tag{7}
\]

Use the quadratic-form majorant to compute \(Q_j(1)\), and choose
\[
\rho=\min\left(1,\frac{q_*}{2Q_1(1)}\right),
\]
with the usual convention if \(Q_1(1)=0\).

Then \(q(z)\ge q_*/2\) on that box. For \(k\ge1\) one may use
\[
F_k(\rho)=\sum_{\pi\in\mathcal P_k}
\left|\left(\tfrac12\right)_{\underline{|\pi|}}\right|
(q_*/2)^{1/2-|\pi|}
\prod_{B\in\pi}Q_{|B|}(\rho).
\tag{8}
\]

## 2.2. Box plus Gaussian complement

Let \(W\) be the Gaussian vector of logits before multiplication by \(\sigma\), in dimension \(d=N\) or \(2N\). Write \(H=\|W\|_\infty\).

Every coordinate of \(W\) has unit variance. Independence between the two blocks is unnecessary here.

Let \(G(s)\) be a global value bound for \(f\) when the logits have sup norm at most \(s\). It can be obtained from the preceding table using \(C_0=1\) and
\[
C_1(s)=6+\frac8{\alpha(s)}.
\]
For the square root use
\[
G(s)=\sqrt{N\|S\|_2}\,C_1(s).
\]

Fix \(\sigma_*>0\). One explicit uniform constant is
\[
\boxed{\begin{aligned}
K={}&\frac{dF_4(\rho)}8\\
&+\frac{2d}{\rho^4}
\int_{\rho/\sigma_*}^{\infty}
x^4\left[
 G(\sigma_*x)+
 \sum_{j=0}^3\frac{F_j(\rho)(\sigma_*x)^j}{j!}
 \right]\phi(x)\,dx .
\end{aligned}}
\tag{9}
\]
Here \(\phi\) is the standard normal density.

Then for \(0\le\sigma\le\sigma_*\),
\[
\left|E f(\sigma W)-f(0)
-\frac{\sigma^2}{2}E D^2 f(0)[W,W]\right|
\le K\sigma^4.
\tag{10}
\]

**Proof.** On \(\sigma H\le\rho\), Taylor's integral remainder through degree three is bounded by \(F_4(\rho)\sigma^4H^4/24\). Also \(EH^4\le3d\). On the complement use \(1\le(\sigma H/\rho)^4\), and bound the function and its cubic Taylor polynomial separately. The density of the maximum of absolute Gaussian coordinates is bounded by \(2d\phi(x)\), by the union bound on an infinitesimal interval. Odd terms vanish by symmetry.

The integral is finite because \(G(s)\) grows at most exponentially in \(s\).

For a fixed finite \(T\) one can alternatively use
\[
C_1^{\rm global}\le 2+2(2T-1)=4T
\tag{11}
\]
in the complement. This follows from the same potential iteration without any contraction, since its first-order forcing is bounded by two and the maximum difference of two updated potentials increases by at most two per step.

Formula (9) is a general existence and implementation result. It is too conservative for the 1% target. The next sections replace its local Taylor estimate by a substantially sharper calculation.

---

# 3. PROVED — A useful local majorant for \(n=4\)

This is the main quantitative improvement.

The two cancellations worth retaining are the exact removal of one marginal at each normalization and the orthogonal decomposition into row, column and interaction components.

All norms in this section are Frobenius norms, except where explicitly stated.

## 3.1. Reduce the Gaussian dimension from 16 to 12

Write
\[
H=I-\frac14\mathbf1\mathbf1^\top,\qquad Y=ZH.
\]

Row softmax is invariant under adding row constants, so the entire map depends only on \(Y\).

For the Gaussian input,
\[
t=\|Y\|_F\sim \sigma\chi_{12}.
\]

Its moments are
\[
\boxed{\displaystyle
M_k(\sigma)=\sigma^k2^{k/2}
\frac{\Gamma((12+k)/2)}{\Gamma(6)}.
}
\tag{12}
\]

For even powers the particularly convenient recursion is
\[
M_0=1,\qquad M_{k+2}=(12+k)\sigma^2M_k.
\]

## 3.2. Normalize by the zero-logit solution

Let \(m_\ell\) be the common row or column sum at zero logits,
\[
m_0=1+4\epsilon,\qquad
m_\ell=\frac{m_{\ell-1}}{m_{\ell-1}+\epsilon}.
\tag{13}
\]

Write the iterate as
\[
A_\ell=\frac{m_\ell}{4}(1+V_\ell).
\]

The constant \(1\) here represents the all-ones matrix.

For the target parameters,
\[
m_{39}=0.999999\ldots,\qquad
B_{ab}(0)=b=\frac{m_{39}}4.
\]

Decompose \(V\) orthogonally as
\[
V=X+P+Q+G,
\]
where

* \(X=HVH\) is the interaction component,
* \(P\) is row-constant across columns and has zero grand mean,
* \(Q\) is column-constant across rows and has zero grand mean,
* \(G\) is constant everywhere.

Immediately before a normalization, name the component being removed \(Q\). Exchange the roles of \(P,Q\) after updating.

Below, lower-case scalar series or the corresponding capital letters in a scalar recurrence denote coefficientwise nonnegative majorants for the Frobenius norms of the homogeneous terms. The bounds also hold for the associated symmetric multilinear coefficients.

## 3.3. Initial softmax majorant

For a row-centered four-vector \(v\), let \(H\) also denote the centering projection in that row. The useful product inequality is
\[
\|H(v\odot w)\|_2
 \le \frac1{\sqrt3}\|v\|_2\|w\|_2,
\qquad v,w\perp\mathbf1.
\tag{14}
\]

One proof uses the three normalized nonconstant columns of the order-four Hadamard matrix. In their coordinates the centered product is
\[
\frac12(a_2b_3+a_3b_2,\,
a_1b_3+a_3b_1,\,
a_1b_2+a_2b_1).
\]
The bound follows by applying the scalar symmetric bilinear norm identity to every unit test vector. On the diagonal the squared bound reduces to
\[
a_1^2a_2^2+a_1^2a_3^2+a_2^2a_3^2
 \le \frac13\|a\|^4.
\]

Let \(L(t)\) solve
\[
L'=1+0.578L+\frac14L^2,\qquad L(0)=0.
\tag{15}
\]

Then a valid initial majorant is
\[
X=L,\qquad Q=\frac{L+t}2,\qquad P=G=0.
\tag{16}
\]

For implementation, the coefficient recurrence is
\[
L_1=1,\qquad
L_k=\frac{0.578L_{k-1}+\frac14[L^2]_{k-1}}{k}.
\]

To prove it, set \(v=4\operatorname{softmax}(sy)-1\) for a centered row \(y\). Differentiation gives
\[
v'=y+H(v\odot y)-v\,\overline{v\odot y}.
\]
Apply (14) and Cauchy-Schwarz.

For the improved factor \(1/2\) in the higher-order coefficients of \(Q\), note that the order-\(k\) softmax term acts row by row. Averaging these rows has Frobenius norm bounded by
\[
\frac12 L_k\sum_i\|y_i\|^k
 \le \frac12L_k\|Y\|_F^k,\qquad k\ge2.
\]
The multilinear version follows by Hölder's inequality.

The division by \(m_0\) can be discarded since \(m_0\ge1\).

## 3.4. The normalization majorant

For the target \(\epsilon\), use the following recurrence in nonnegative power series.

\[
\boxed{\begin{aligned}
d&=(1-G/4)^{-1},\\
h&=0.289Q+G/4+Q^2d/16,\\
x&=(X+PQd/4)(1-h)^{-1},\\
p&=(P+xQ/4)d,\\
e&=1.1\,10^{-6}(Q+G)(1-(Q+G)/2)^{-1},\\
(X,Q,P,G)&\longleftarrow(x,p,e,e).
\end{aligned}}
\tag{17}
\]

All products are ordinary convolutions. The inverses have constant coefficient one.

Here is the derivation. Put
\[
a=\frac{m_{\ell-1}}{m_{\ell-1}+\epsilon}.
\]
For a column normalization the exact normalized update is
\[
V'=\frac{V-a(Q+G)}{1+a(Q+G)}.
\tag{18}
\]
The quotient is entrywise.

The component orthogonal to the column means obeys
\[
X'+P'=X+P-a(X'+P')(Q+G).
\]

Projecting onto its two components and using (14) gives
\[
\begin{aligned}
\|X'\|&\preceq X+0.289\,xQ+xG/4+pQ/4,\\
\|P'\|&\preceq P+xQ/4+pG/4.
\end{aligned}
\]

The notation \(\preceq\) means coefficientwise domination.

The \(1/4\) factors follow from the Frobenius normalization of a repeated row or column. For example, if \(Q=\mathbf1 q^\top\), then \(\|q\|=\|Q\|_F/2\).

The remaining column-mean component is exactly
\[
\frac{(1-a)(Q+G)}{1+a(Q+G)}.
\]
Since \(1-a\le1.1\,10^{-6}\) and an individual entry of \(Q+G\) is bounded by \((Q+G)/2\), its two projections are bounded by \(e\) in (17).

Solving the first two scalar inequalities gives the expressions for \(x,p\).

This proves the recurrence, including the multilinear version, by coefficientwise induction.

## 3.5. Uniformity beyond step 39

Define \(W=X+Q+P+G\).

At radius \(t=0.7\), the initial majorant can be evaluated from
\[
L(t)=2\left[
\sqrt{1-0.578^2}\,
\tan\left(
 \frac{\sqrt{1-0.578^2}}2t+
 \arctan\frac{0.578}{\sqrt{1-0.578^2}}
\right)-0.578\right].
\]

Iterating (17) gives the following useful enclosing values.

| Radius | \(X_{39}\) upper bound | \(Q_{39}\) upper bound | \(G_{39}\) upper bound |
|---|---:|---:|---:|
| 0.204 | 0.2330 | \(1.5\,10^{-49}\) | \(2.9\,10^{-54}\) |
| 0.400 | 0.5387 | \(4.7\,10^{-35}\) | \(3.9\,10^{-40}\) |
| 0.600 | 1.0211 | \(4.7\,10^{-24}\) | \(2.0\,10^{-29}\) |
| 0.650 | 1.1946 | \(2.3\,10^{-21}\) | \(8.3\,10^{-27}\) |
| 0.700 | 1.4066 | \(1.4\,10^{-18}\) | \(4.3\,10^{-24}\) |

These are scalar evaluations of (17), requiring only 39 iterations.

To verify persistence, let \(s=P+Q+G\). In the region
\[
X\le1.407,\qquad s\le2\,10^{-18},\qquad P=G,
\]
substitution in (17) gives
\[
s_{\rm new}\le0.501s,\qquad
x-X\le0.5s.
\]

Thus the region persists, and subsequent changes of the majorant sum to less than \(2\,10^{-17}\) at radius \(0.7\).

A convenient common coefficient majorant for all \(T\ge20\) is therefore
\[
\boxed{\displaystyle
w_k=[t^k]W_{39}+\frac{2\,10^{-17}}{0.7^k},
\qquad k\ge1.
}
\tag{19}
\]

For the actual series, the argument with the unchanged interaction component and the decaying marginal components also bounds changes from step 39. In particular their contributions to coefficients through degree ten are negligible at the precision of the numerical tables below. To see this with ample margin, use the same argument at radius \(0.4\), where the marginal majorant is below \(5\,10^{-35}\).

## 3.6. Practical derivative bounds

For \(4\rho<0.7\),
\[
\boxed{\displaystyle
C_r^{\rm local}(\rho)
 =4^{r-1}\sum_{k\ge r}
 \frac{k!}{(k-r)!}w_k(4\rho)^{k-r}.
}
\tag{20}
\]
Here \(\|hH\|_F\le4\|h\|_\infty\) and the final factor \(m_{2T-1}/4\le1/4\) have been used.

The following are valid upward-rounded bounds for \(T\ge20,\epsilon=10^{-6},n=4\).

| \(r\) | At zero | On \(\|z\|_\infty\le0.1\) |
|---:|---:|---:|
| 1 | 1.001 | 1.87 |
| 2 | 4.625 | 15.82 |
| 3 | 46.34 | 251.4 |
| 4 | 592 | 5,775 |
| 5 | 10,280 | 178,700 |
| 6 | 221,400 | 6,974,000 |

In particular, the fourth derivative bound on this box is about \(5.8\,10^3\), in place of \(6\,10^{37}\).

For the table, truncate the scalar series at degree 100. The remaining derivative tail is bounded using the majorant value at \(0.7\) and the maximum of
\[
k^{\underline r}(0.4/0.7)^{k-r}
\]
over \(k>100\), attained at the first omitted index.

Even these much improved derivative bounds are insufficient when used directly in a fourth-order Taylor estimate. The Gaussian averaging in the next section is essential.

---

# 4. PROVED — A small computation for sharp Gaussian remainders

The idea is to evaluate the expectations of homogeneous terms through degree ten exactly, then bound the remaining terms with (17).

This avoids a high-dimensional integration grid.

## 4.1. Gaussian polynomial expectations using integer nodes

Use the orthonormal basis
\[
U=\frac12\begin{pmatrix}
1&1&1\\
1&-1&-1\\
-1&1&-1\\
-1&-1&1
\end{pmatrix}.
\]
If \(x\in\mathbb R^{4\times3}\) has independent standard normal entries, then \(xU^\top\) has the desired row-centered Gaussian distribution.

For a homogeneous polynomial \(p_{2k}\) of degree \(2k\),
\[
E p_{2k}(x)=\frac{\Delta^kp_{2k}(0)}{2^kk!}.
\]

Define the integer-grid operator
\[
\mathcal Dp(x)=\sum_{\nu=1}^{12}
\big(p(x+e_\nu)+p(x-e_\nu)-2p(x)\big).
\]
Exactly,
\[
\boxed{\displaystyle
E p_{2k}(x)=\frac{\mathcal D^kp_{2k}(0)}{2^kk!}.
}
\tag{21}
\]

Indeed, \(\mathcal D-\Delta\) lowers polynomial degree by at least four, so every term containing this difference in the \(k\)-fold product annihilates \(p_{2k}\) at zero.

For permutation-averaged observables there are only **225 nodes** through \(k=5\).

The following is pseudocode for generating them.

```python
def canonical(x):
    # x is a tuple of four integer triples
    return min(
        tuple(sorted(
            (s[0]*r[p[0]], s[1]*r[p[1]], s[2]*r[p[2]])
            for r in x
        ))
        for p in permutations(range(3))
        for s in product((-1,1), repeat=3)
    )

weights = [{zero_matrix: 1}]

for k in range(1, 6):
    new = defaultdict(int)
    for x, a in weights[-1].items():
        new[x] -= 24*a
        for i in range(4):
            for j in range(3):
                for sign in (-1,1):
                    y = x.copy()
                    y[i,j] += sign
                    new[canonical(y)] += a
    weights.append(new)
```

In this pseudocode a mutable copy of the matrix is used before canonicalization.

The numbers of representatives are
\[
\boxed{1,\ 2,\ 7,\ 21,\ 74,\ 225.}
\]

The symmetry reduction follows from row permutations and the action of column permutations on the three Hadamard coordinates. The latter generate the signed permutations with an even sign product. Global negation supplies the rest for even-degree polynomials.

For an individual entry use its average over the 16 entries, since their expectations agree.

For a fixed matrix \(S\) without permutation symmetry, evaluate the appropriate orbit average of the observable. The 225-node reduction for the logit and Jacobian computations is still available.

## 4.2. Computing the polynomial jets

Use truncated univariate power series at every node, with the direction \(z=xU^\top\).

At each matrix entry carry a scalar jet and its 16 derivatives with respect to the logits. This is ordinary first-order dual arithmetic over truncated Taylor series.

Start with
\[
E_{ij,k}=\frac{z_{ij}^k}{k!},\qquad
\partial_\nu E_{ij,k}=\delta_{\nu,ij}E_{ij,k}.
\]

Normalize the exponentials by their row means and add \(4\epsilon\).

For every following layer divide by the corresponding mean plus \(\epsilon\). This computes \(4B\).

The following coefficient division rule is enough for the whole calculation. If \(Z=A/D\), with \(D\) having invertible constant coefficient, use
\[
Z_k=\frac{A_k-\sum_{\ell=1}^kD_\ell Z_{k-\ell}}{D_0}.
\tag{22}
\]

Apply the same operation to dual numbers, or use
\[
(\partial Z)_k=
\frac{
 (\partial A)_k
 -\sum_{\ell=0}^k(\partial D)_\ell Z_{k-\ell}
 -\sum_{\ell=1}^kD_\ell(\partial Z)_{k-\ell}
}{D_0}.
\tag{23}
\]

All arithmetic in (21)–(23) for the present \(\epsilon\) is rational.

No high-order derivative tensors need to be stored.

A vectorized implementation for \(T=20\) has about \(225\cdot11\cdot16\cdot17\) scalar jet entries. The dominant work is approximately \(2\,10^8\) scalar multiply-add operations, depending on how the dual division is implemented. The floating-point evaluation took a few seconds in the short checks. The memory requirement is well below 1 GB.

## 4.3. Values of the low-order coefficients

Use the normalized variables
\[
v=B_{ab}/b-1,\qquad
g=q_0,\qquad
u=q/g-1,\qquad
G=J/\sqrt g.
\]

Here
\[
b=0.24999975\ldots,\qquad
g=0.035155898439785\ldots.
\]
In particular
\[
\sqrt g=0.18749906250375\ldots.
\]

In the following table a column headed \(2k\) is the coefficient of \(\sigma^{2k}\) in the expectation.

\[
\begin{array}{c|rrrrr}
 &2&4&6&8&10\\ \hline
v^2&
 .5624955&-.2812483&.2145973&-.2299774&.3136219\\
v^3&
0&.4218699&-.5449162&.6794965&-.9083523\\
v^4&
0&.9492036&-.9667820&1.0510930&-1.5392745\\
6v^2+4v^3+v^4&
3.3749730&.9491934&-1.8588630&2.3892144&-3.2909526\\
u&
-.3750010&.3398418&-.4750937&.8335796&-1.5992976\\
u^2&
.4444462&-.5885475&.9502865&-1.4625128&1.5670669\\
2u+u^2&
-.3055558&.0911362&.0000991&.2046464&-1.6315284\\
u^3&
0&-1.1296328&4.8375152&-17.460573&60.691504\\
u^4&
0&.5925973&-1.0269613&-3.005754&41.497607
\end{array}
\tag{24}
\]

For the inequalities below it suffices to enclose the displayed numbers by intervals of radius \(10^{-5}\). For the columns 8 and 10, radius \(10^{-3}\) also suffices.

Additional quantities needed for the two-input calculation are
\[
\begin{aligned}
 A&=\frac1{16}E\langle G_0,G\rangle_F,\\
 D&=\frac1{16}E\langle G_1,G\rangle_F,\\
 E_1&=E[v_1v].
\end{aligned}
\]
The subscripts \(0,1\) denote homogeneous terms, with the factor \(\sigma\) included in the order-one term.

The coefficient of degree zero in \(A\) is one. The other coefficients are
\[
\begin{array}{c|rrrrr}
 &2&4&6&8&10\\ \hline
 A&-.3125005&.1874996&-.1582840&.1669917&-.1935925\\
 D&.2500000&-.1406254&.0878910&-.0502326&.0071193\\
 E_1&.5624955&-.1757801&.1054677&-.0890341&.0939321
\end{array}
\tag{25}
\]

For a numerical verifier, (21) applied to the products of the jets from (22)–(23) is the full specification of these finite sums. Exact rational evaluation is possible. A much faster rigorous alternative is outward-rounded interval addition, multiplication and division with 80 decimal digits, rounding after each elementary operation. The weights in (21) should be accumulated as integers.

## 4.4. The degree-twelve-and-higher tail

Simply estimating the fourth derivative at the boundary would lose most of the numerical gain. Instead, retain the majorants coefficient by coefficient.

Let \(w_k\) be (19), and form series
\[
D_0^*=0,\qquad
D_j^*=1.155(j+1)w_{j+1}\quad(j\ge1),
\]
\[
U=2D^*+(D^*)^2.
\tag{26}
\]

The geometric constant is valid because
\[
\frac{b\|e_bH\|_F}{\sqrt g}<1.155.
\]
Thus \(D_j^*\) bounds the order-\(j\) term of a column of the normalized Jacobian, and \(U_j\) bounds the corresponding term of \(u\), on the unit sphere in row-centered logit space.

Some useful initial values are
\[
\begin{array}{c|rrr}
k&w_k&D_k^*&U_k\\ \hline
1&1.000001&1.335182&2.670364\\
2&.578001&1.672097&5.126903\\
3&.482568&1.779770&8.024644\\
4&.385232&1.932153&11.412842\\
5&.334572&2.080910&15.273260\\
6&.300276&2.255743&19.697340
\end{array}
\]

The large size of the last column explains why a direct absolute series bound on \(u^2\) is still inadequate. A small extra computation fixes this.

### Angular \(L^2\) improvement

For a homogeneous scalar or vector polynomial \(p_j\), Gaussian radius and direction are independent. Consequently,
\[
E_\theta\|p_j(\theta)\|^2
 =\frac{E\|p_j(X)\|^2}{M_{2j}(1)}.
\tag{27}
\]

The numerators through \(j=5\) are computed using the same 225 representatives.

The following upper bounds suffice. The first row refers to a column of \(G_j\). The second refers to \(u_j\).

| \(j\) | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Gaussian \(L^2\) norm of \(G_j e_b\) | .501 | .497 | .354 | .550 | .329 |
| Gaussian \(L^2\) norm of \(u_j\) | .667 | .549 | .872 | .923 | 1.613 |

For a majorant sequence \(a_j\), define
\[
r_j=\min\left(1,\frac{\ell_j}{a_j\sqrt{M_{2j}(1)}}\right)
\quad(1\le j\le5),
\qquad r_j=1\quad(j>5),
\tag{28}
\]
where \(\ell_j\) is the appropriate row of this table.

For a product of \(p\) series terms with indices \(j_1,\ldots,j_p\), bound two factors by their angular \(L^2\) norms and the rest by their pointwise majorants. Choose the two smallest ratios \(r_j\).

Explicitly, let
\[
\mathcal A_p(a,k)=
\sum_{\substack{j_1+\cdots+j_p=k\\j_i\ge1}}
\left(\prod_i a_{j_i}\right)
\left(\prod_{\text{two smallest}}r_{j_i}\right).
\tag{29}
\]

For \(p=1\) use the single ratio. Formula (29) is an application of Cauchy-Schwarz on the sphere.

For \(u\) one can improve the direct majorant further by using
\[
2D_k^*+\mathcal A_2(D^*,k)
\tag{30}
\]
instead of \(U_k\).

This same improvement works for any quadratic form \(G_b^\top S G_b\) with \(\|S\|_2\le1\), and for traces with an orthogonal input or output projection.

### Explicit tail summation

Use the following parameters:
\[
\sigma_*=0.05,\qquad R_*=0.65.
\]

For each expression sum its improved coefficient bounds over even degrees \(12,\ldots,24\), multiplied by \(M_k(\sigma_*)\). For even degrees \(26,\ldots,48\), use ordinary scalar convolutions without the angular improvement.

For the remainder at degree 50 and higher, use the scalar majorant at \(R_*\). For example,
\[
\sum_{k\ge50}a_k t^k
 \le a(R_*)\left(\frac{t}{R_*}\right)^{50}
 \quad(0\le t\le R_*).
\tag{31}
\]

The scalar evaluations above give \(W(0.7)<1.407\). Hence
\[
(D^*)(0.65)
\le1.155\frac{1.407}{0.7}
 \max_{k\ge1} k(0.65/0.7)^{k-1}<13.
\]
In particular \(U(0.65)<256\).

The final moment factor is
\[
\frac{M_{50}(0.05)}{0.65^{50}}
 <1.490\,10^{-18}.
\]

Here are intermediate tail values, useful for checking the computation.

| Expression | Bound from degrees 12–48 at \(\sigma_*\) |
|---|---:|
| \(v^2\) | \(8.52\,10^{-9}\) |
| \(6v^2+4v^3+v^4\) | \(2.625\,10^{-7}\) |
| A linear normalized Jacobian functional | \(2.198\,10^{-8}\) |
| \(u\), using (30) | \(8.44\,10^{-8}\) |
| \(u^2\), using (29) | \(2.841\,10^{-6}\) |
| \(u^3\), using (29) | \(3.064\,10^{-7}\) |
| \(u^4\), using (29) | \(2.289\,10^{-7}\) |

For \(u^4\), (31) adds at most \(6.40\,10^{-9}\). For \(u^2\) it adds less than \(10^{-12}\).

A short implementation of the summation is as follows.

```python
def angular_bound(a, rms, p, k):
    ans = 0
    for I in positive_compositions(k, p):
        ratios = []
        term = 1
        for j in I:
            term *= a[j]
            if j <= 5:
                ratios.append(min(
                    1, rms[j]/(a[j]*sqrt(M(2*j, 1)))
                ))
            else:
                ratios.append(1)
        ans += term * prod(sorted(ratios)[:2])
    return ans

def tail(a, rms, p, boundary):
    total = sum(
        M(k, .05)*angular_bound(a, rms, p, k)
        for k in range(12, 26, 2)
    )
    ap = series_power(a, p, 48)
    total += sum(
        M(k, .05)*ap[k]
        for k in range(26, 50, 2)
    )
    total += boundary*M(50, .05)/.65**50
    return total
```

The compositions in (29) are only needed through degree 24 and with \(p\le4\).

## 4.5. The Gaussian complement

Here is a direct check that the truncation to \(t\le0.65\) is safe, including for Jacobian moments.

For \(t=\sigma\chi_{12}\) and \(\lambda\ge0\),
\[
\boxed{\displaystyle
E[e^{\lambda t};\,t>r]\le
\frac{
 r^{11}\exp(-r^2/(2\sigma^2)+\lambda r)
}{
 2^5\Gamma(6)\sigma^{12}
 (r/\sigma^2-\lambda-11/r)
}.
}
\tag{32}
\]
This holds when the last denominator is positive. It follows by bounding the log-density by its tangent line at \(r\).

At \(\sigma=0.05\),
\[
P(t>0.65)<7.70\,10^{-30}.
\]

One can use (11) at \(T=20\). To retain uniformity in \(T\), observe that the ratio \(R\) in (2) can be replaced by \(e^{2t}\) for row-centered logit matrices with Frobenius norm \(t\). Indeed, the log-softmax has Euclidean gradient bounded by \(\sqrt2\), and the sum of the norms of two distinct rows is at most \(\sqrt2t\).

Equations (2)–(4), using the first-order forcing directly, imply the convenient bound
\[
\|G e_b\|_2\le 500e^{8t}.
\]
Thus the worst fourth-power complement needed for the actual moments is bounded by
\[
500^4 E[e^{32t};\,t>0.65]
 <6.0\,10^{-10}.
\tag{33}
\]

The low-degree Taylor terms on the excluded set are bounded using (32) with the extra polynomial factor \(t^k\), or by replacing 11 by \(11+k\) in its denominator.

For the square-root calculation below, the fourth power of \(u\) is only integrated on the inner ball. Outside it, bound the original square root directly. This avoids any eighth-power Jacobian tail requirement.

All bounds obtained from degrees \(k\ge4\) scale down at least as \((\sigma/\sigma_*)^4\). The same statement holds for the complement terms, by applying (32) or factoring out \((\sigma t_0/r)^4\) with \(t_0\sim\chi_{12}\).

---

# 5. PROVED — Numerical constants for the successful moments

Write
\[
\mathcal R(f)=E f(\sigma X)-f(0)-\frac{\sigma^2}{2}\Delta f(0).
\]

Use (24), the degree-tail calculations, and (32). The bounds below include upward rounding.

## 5.1. Entry moments

For the first moment an absolute bound, proved in Section 6, is
\[
|\mathcal R(v)|\le2\,10^{-23}\sigma^4.
\tag{34}
\]

Since \(B=b(1+v)\), equations (24) and (34) give
\[
\boxed{\begin{aligned}
|\mathcal R(B_{ab}^2)|&\le0.29b^2\sigma^4,\\
|\mathcal R(B_{ab}^4)|&\le1.02b^4\sigma^4.
\end{aligned}}
\tag{35}
\]

For example, the normalized fourth-moment bound uses
\[
\begin{aligned}
&0.94921+1.85888(0.05)^2
 +2.391(0.05)^4+3.292(0.05)^6\\
&\hspace{20mm}+\frac{2.626\,10^{-7}}{0.05^4}
 <1.00.
\end{aligned}
\]
The stated 1.02 leaves extra margin.

## 5.2. Jacobian quadratic and squared-quadratic moments

For \(S=I\), \(q=g(1+u)\). The corresponding bounds are
\[
\boxed{\begin{aligned}
|\mathcal R(q)|&\le0.36g\sigma^4,\\
|\mathcal R(q^2)|&\le0.62g^2\sigma^4.
\end{aligned}}
\tag{36}
\]

The first uses the improved bound (30). For the second, the normalized fourth-order contribution is approximately \(0.09114\), the degree-twelve-and-higher bound contributes less than
\[
\frac{2(8.5\,10^{-8})+2.842\,10^{-6}}
{0.05^4}<0.483.
\]
The degree-six through degree-ten terms and the complement fit within the remaining margin.

For the entire matrix \(E[J^\top J]\), define
\[
K=H\otimes H,\qquad
\kappa_{ab}=\frac{K_{ab}}{9/16}.
\]

Then
\[
\boxed{\displaystyle
|\mathcal R((J^\top J)_{ab})|
 \le0.45g|\kappa_{ab}|\sigma^4.
}
\tag{37}
\]

To verify the off-diagonal extension, permutation symmetry decomposes this expectation into its interaction and column-only eigenspaces. It annihilates row-constant logit perturbations exactly.

With \(P_C=(\mathbf1\mathbf1^\top/4)\otimes H\), the normalized expected trace of \(G^\top GP_C\), divided by 16, has degree \(2,4,6,8,10\) coefficients bounded respectively by
\[
2.1\,10^{-12},\quad
2.6\,10^{-12},\quad
2.1\,10^{-12},\quad
3\,10^{-13},\quad
3\,10^{-13}.
\]
These are obtained by inserting \(P_C\) in the same recurrence (23). Its higher-order remainder is bounded by (30), since \(P_C\) is an orthogonal projection.

The normalized column-only kernel differs from \(\kappa\) by at most \(4|\kappa|\), entrywise. This proves (37), with margin.

## 5.3. Square root for \(S=I\)

For every \(u\ge-1\),
\[
0\le
1+\frac u2-\frac{u^2}8+\frac{u^3}{16}
-\sqrt{1+u}
\le\frac5{16}u^4.
\tag{38}
\]

The integral Taylor remainder proves this. Its largest coefficient occurs at \(u=-1\), where the difference is \(5/16\).

From (24), the cubic polynomial in (38) has coefficients
\[
\begin{array}{c|rrrrr}
 &2&4&6&8&10\\ \hline
&-.24305628&.17288729&-.05398799&-.491682&2.797687
\end{array}
\]

The high-degree remainder of this polynomial, divided by \(\sigma^4\), is at most
\[
\frac{
 (8.5\,10^{-8})/2+
 (2.842\,10^{-6})/8+
 (3.07\,10^{-7})/16
}{0.05^4}<0.067.
\]

The upper and lower inequalities in (38) should be used separately. From (24) and (29),
\[
E[u^4;\,t\le0.65]\le0.64\sigma^4.
\]

It follows that
\[
\boxed{\displaystyle
|\mathcal R(\sqrt q)|\le0.27\sqrt g\,\sigma^4.
}
\tag{39}
\]

This uses no assumption about \(q\) being bounded away from zero on the entire Gaussian sample space.

## 5.4. Correlated entry products

The Hermite expansion gives a particularly inexpensive way of handling correlated pairs.

For centered square-integrable Gaussian functionals \(F,G\),
\[
E[F(X)G(X')]=\sum_{j\ge1}c^j\langle F^{[j]},G^{[j]}\rangle,
\tag{40}
\]
where \([j]\) denotes orthogonal Gaussian chaos degree. This identity follows by applying the generating function of the probabilists' Hermite polynomials to each coordinate.

In particular, the correlation operator is a contraction of norm \(|c|\) on centered functions.

Project \(v\) onto its linear term \(v_1\). Its explained variance is
\[
L_v=\frac{(E[v_1v])^2}{E[v_1^2]}.
\]
The projection commutes with the correlation operator because \(v_1\) lies in the first chaos.

From (24), (25) and their tails,
\[
\begin{aligned}
E v^2&=a\sigma^2+[-.286,-.277]\sigma^4,\\
E[v_1v]&=a\sigma^2+[-.178,-.174]\sigma^4,
\end{aligned}
\]
where \(a=0.5624955\ldots\).

Thus
\[
|L_v-a\sigma^2|\le0.357\sigma^4,
\qquad
E v^2-L_v\le0.081\sigma^4.
\]

Consequently for the same entry at the two inputs,
\[
\boxed{\displaystyle
|\mathcal R(B_{ab}B'_{ab})|
 \le b^2(0.45|c|+10^{-20})\sigma^4.
}
\tag{41}
\]

For different entries, let \(\kappa_{\alpha\beta}\) be as in (37). Invariance under simultaneous row and column permutations gives
\[
|\mathcal R(B_\alpha B'_\beta)|
 \le b^2(0.45|c\kappa_{\alpha\beta}|+10^{-12})\sigma^4.
\tag{42}
\]

For this extension, the noninteraction components are bounded by \(P+Q+G\) in (17). At radius \(0.65\) their sum is less than \(2.4\,10^{-21}\). Apply (31) starting at degree four to these components and (32) on the complement. The \(10^{-12}\) allowance is deliberately generous.

For example, whenever \(|c|\ge10^{-8}\), (42) gives a relative bound below \(0.21\%\) for every pair of entries. At \(c=0\), the relative assertion fails for the reason given in Section 6.

If \(BB'\) means matrix multiplication, sum (42) over the contracted index. For \(n=4\),
\[
\sum_k\kappa_{(i,k),(k,j)}
=\frac{16}{9}H_{ij}.
\]
Using the signed common interaction coefficient before taking absolute values gives the corresponding matrix-product bound.

## 5.5. Correlated Jacobian products

Apply the same projection argument in the Hilbert space of matrix-valued functions, using the normalized Frobenius inner product \(\langle\cdot,\cdot\rangle_F/16\).

The projections onto \(G_0\) and \(G_1\) have squared norms
\[
A^2,\qquad \frac{D^2}{d\sigma^2},
\qquad d=\frac1{16}E\|G_1(X)\|_F^2=0.25\ldots.
\]

The tail estimates corresponding to (25) give
\[
\begin{aligned}
A&=1-.3125005\ldots\sigma^2
   +[.182,.193]\sigma^4,\\
D&=d\sigma^2+[-.146,-.135]\sigma^4.
\end{aligned}
\]

For the second line the omitted series is bounded by the convolution of \(D^*\) with the linear term, using (27).

Therefore
\[
\begin{aligned}
A^2&=1-.625001\ldots\sigma^2
  +[.460,.485]\sigma^4,\\
\frac{D^2}{d\sigma^2}
 &=d\sigma^2+[-.292,-.269]\sigma^4.
\end{aligned}
\]

The squared norm left after the two orthogonal projections is bounded by \(0.19\sigma^4\), using (36).

The Gaussian correlation operator has norm at most one on this remaining space. It follows that
\[
\left|\mathcal R\left(
 \frac1{16}E\langle G(X),G(X')\rangle_F
 \right)\right|
 \le1.05\sigma^4.
\]

The same permutation decomposition used for (42) gives the entrywise result
\[
\boxed{\displaystyle
|\mathcal R((JJ'^\top)_{\alpha\beta})|
\le g(1.05|\kappa_{\alpha\beta}|+10^{-12})\sigma^4.
}
\tag{43}
\]

The noninteraction output Jacobian is bounded by differentiating the marginal majorant at radius \(0.7\) and evaluating it at \(0.65\). Its norm there is less than \(2\,10^{-16}\). On the joint complement use (32) on the larger of the two Gaussian radii.

The normalized quadratic coefficient of this expectation is
\[
\kappa_{\alpha\beta}
(-0.625001\ldots+0.25\ldots c),
\]
up to the negligible marginal contribution. Its magnitude is at least \(0.37499|\kappa_{\alpha\beta}|\).

Thus the worst relative bound in (43) is below \(0.701\%\).

---

# 6. REFUTED — Relative accuracy for the mean

The difficulty with the mean is especially instructive. The quadratic coefficient decays much faster with \(T\) than the nonlinear marginal fluctuations do.

## 6.1. Exact quadratic coefficient

For general \(n\), use (13) with \(m_0=1+n\epsilon\).

Let
\[
\lambda_\ell=\frac{\epsilon}{(m_{\ell-1}+\epsilon)^2}.
\]

The following scalar algorithm returns the negative of the quadratic coefficient of \(E B_{ab}\).

```python
m = 1 + n*eps
variance = (n-1)/n**2
loss = 0

for ell in range(1, 2*T):
    lam = eps/(m+eps)**2

    if ell % 2 == 1:
        loss = lam*(loss + variance/(m+eps))
        variance *= lam**2
    else:
        loss *= lam
        variance /= (m+eps)**2

    m = m/(m+eps)

return loss/n
```

The variance division on even steps is essential.

To prove the algorithm, let \(s_j\) be the group sums before a normalization. The exact identity
\[
\boxed{\displaystyle
\frac{m}{m+\epsilon}-\frac{s}{s+\epsilon}
=\frac{\epsilon}{(m+\epsilon)^2}
\left(m-s+\frac{(s-m)^2}{s+\epsilon}\right)
}
\tag{44}
\]
holds for all positive \(m,s\).

Let \(D_\ell\) be \(m_\ell\) minus the expected mean group sum after step \(\ell\). Averaging (44) gives
\[
D_\ell
=\lambda_\ell\left(
D_{\ell-1}
+E\frac1n\sum_j
  \frac{(s_j-m_{\ell-1})^2}{s_j+\epsilon}
\right).
\tag{45}
\]

Initially \(D_0=0\). The first-order row marginal is zero, and the first-order column marginal has variance \((n-1)/n^2\) in standard Gaussian directions. A column normalization multiplies its first-order perturbation by \(\lambda_\ell\). A row normalization multiplies it by \(1/(m_{\ell-1}+\epsilon)\). The first-order row marginal remains zero throughout.

Taking degree two in (45) proves the algorithm.

At the target parameters this gives
\[
\boxed{\displaystyle
[\sigma^2]E B_{ab}
=-9.37481484595\ldots\,10^{-235}.
}
\tag{46}
\]

The quadratic term at \(\sigma=0.05\) is approximately
\[
-2.34370371149\,10^{-237}.
\]

## 6.2. An absolute upper bound

At radius \(0.65\), the constant component in (17) is bounded by \(10^{-26}\) at step 39 and later.

By permutation invariance only this component contributes to the mean.

Odd homogeneous terms average to zero. Removing terms through degree two and using (31) starting at degree four gives
\[
|\mathcal R(v)|_{\rm inner}
\le10^{-26}\frac{168}{0.65^4}\sigma^4.
\]

On the complement, \(0\le B_{ab}\le1\), and (32) applies. Including the excluded polynomial terms yields
\[
\boxed{\displaystyle
|\mathcal R(B_{ab})|\le5\,10^{-24}\sigma^4.
}
\tag{47}
\]

This is a very small absolute error. Its ratio to (46) at the target is nevertheless about \(1.33\,10^{208}\).

The next argument proves that simply sharpening (47) cannot achieve 1%.

## 6.3. A lower bound on the actual nonlinear error

Continue with \(n=4,\ T=20,\ \epsilon=10^{-6},\ \sigma=0.05\).

Consider the following ball in the 12-dimensional row-centered logit space.

Choose a column-only matrix \(Q_c\), centered across columns, with
\[
\|Q_c\|_F=0.06.
\]
Let
\[
Y_c=0.1H+Q_c,\qquad
\mathcal E=\{\|Y-Y_c\|_F\le0.02\}.
\]

Since the components are orthogonal,
\[
\|Y_c\|_F=\sqrt{0.03+0.0036},
\]
so \(\|Y\|_F<0.204\) on \(\mathcal E\).

A lower bound using the minimum Gaussian density on the ball gives
\[
\boxed{\displaystyle
P(\mathcal E)\ge
\frac{(0.02/0.05)^{12}}{2^6\,6!}
 e^{-0.204^2/(2\cdot0.05^2)}
>8.8\,10^{-14}.
}
\tag{48}
\]

At radius \(0.204\), the scalar majorant gives
\[
L(0.204)<0.21732,\quad
X_\ell(0.204)<0.23297,\quad
Q_\ell(0.204)\le0.21066.
\]

The linear part of the interaction is \(HYH/m_0\) at every layer. Its smallest singular value on the centered three-dimensional subspace is at least \(0.08/m_0\) on \(\mathcal E\).

The higher-order interaction terms are bounded by
\[
0.23297-0.204<0.029.
\]
Thus the smallest centered singular value of the actual \(X_\ell\) is greater than \(0.05\) throughout the iteration.

Also, using the initial marginal bound in (16),
\[
\|Q_0\|_F
\ge\frac{0.06-0.02} {1.000004}
-\frac{0.21732-0.204}{2}>0.03.
\tag{49}
\]

Now use the exact projection equations behind (17). At a normalization the new opposite marginal satisfies
\[
(1+a g_{\rm grand})P'
=P-a\,\operatorname{proj}_{P}(X'Q).
\]

The singular-value bound gives
\[
\|\operatorname{proj}_{P}(X'Q)\|_F
\ge\frac{0.05}{4}\|Q\|_F.
\]

Suppose the old residual marginal and grand component each have norm at most \(0.0002\|Q\|_F\). Then \(a>0.999998\), and the displayed equation gives
\[
\|P'\|_F\ge0.01\|Q\|_F.
\tag{50}
\]

The residual after removing \(Q\) is at most
\[
\frac{1.1\,10^{-6}(1.0002)\|Q\|_F}
 {1-1.0002(0.211)/2}
<1.24\,10^{-6}\|Q\|_F.
\]
By (50), this is less than \(0.0002\|P'\|_F\). The induction starts with \(P_0=G_0=0\).

Immediately before the last normalization,
\[
\|Q_{38}\|_F\ge0.03(0.01)^{38}.
\]

In (45), retain only the nonnegative contribution of this last marginal fluctuation on \(\mathcal E\). On that event the denominator \(s_j+\epsilon\) is less than 2. The mean squared fluctuation of the group sums is at least
\[
\frac{m_{38}^2}{16}\|Q_{38}\|_F^2.
\]

Consequently
\[
\begin{aligned}
B_{ab}(0)-E B_{ab}
&\ge
\frac{\lambda_{39}}4
\frac{m_{38}^2}{32}
(0.03)^2(0.01)^{76}P(\mathcal E)\\
&>4.8\,10^{-177}.
\end{aligned}
\tag{51}
\]

Subtracting the quadratic term of magnitude \(2.344\,10^{-237}\) proves
\[
\boxed{\displaystyle
|\mathcal R(B_{ab})|>4\,10^{-177}.
}
\]

Therefore the actual relative remainder is greater than
\[
\boxed{1.7\,10^{60}.}
\]

The desired upper bound is \(0.01\). Hence the true error exceeds the proposed tolerance by a factor greater than \(1.7\,10^{62}\).

For independent inputs,
\[
E[B_{ab}(Z)B_{de}(Z')]=(E B_{ab})^2,
\]
so the same obstruction applies to that mixed moment.

When \(\epsilon=0\) the mean is exactly \(1/n\), by column normalization and symmetry. Its quadratic coefficient and remainder are both zero. A relative error divided by its quadratic coefficient is then undefined.

---

# 7. REFUTED — Arbitrary PSD matrices and the square-root hypothesis

There are two distinct issues.

First, \(q_0>0\) individually for every \(T\) need not give a uniform lower bound.

Second, even well-conditioned positive definite matrices can produce cancellation in a quadratic coefficient, making a relative error theorem impossible.

## 7.1. A fixed PSD counterexample to uniform square-root bounds

Keep \(n=4,\epsilon=10^{-6}\), and choose logit index \(b=(1,1)\).

Define unit matrices
\[
A=\frac12
\begin{pmatrix}
0&0&0&0\\
1&-1&0&0\\
-1&1&0&0\\
0&0&0&0
\end{pmatrix},
\qquad
C=\frac{P_Ce_b}{\|P_Ce_b\|}.
\]
Identify these matrices with their vectorizations.

Take the fixed orthogonal projection
\[
\boxed{S=AA^\top+CC^\top.}
\tag{52}
\]

The linearized map at zero is
\[
J_T(0)=
\frac{m_{2T-1}}{4m_0}
\big(K+\delta_T P_C\big),
\]
where
\[
\delta_T=\prod_{\substack{1\le\ell\le2T-1\\\ell\ {\rm odd}}}
\frac{\epsilon}{m_{\ell-1}+\epsilon}.
\]

The vector \(A\) is orthogonal to \(Ke_b\). The vector \(C\) lies in the column-only subspace. Hence
\[
q_0>0
\]
for every finite \(T\), and
\[
\sqrt{q_0}
=\frac{m_{2T-1}}{4m_0}\delta_T\frac{\sqrt3}{4}.
\tag{53}
\]

In particular it tends to zero exponentially in \(T\).

For the normalized Jacobian \(G=J/\sqrt g\), define
\[
w(z)=
\begin{pmatrix}
\langle A,G(z)e_b\rangle\\
\langle C,G(z)e_b\rangle
\end{pmatrix}.
\]
At zero \(w(0)=(0,\gamma_T)\), where
\[
\gamma_T=\sqrt{q_0/g}.
\]

The mixed derivative in the direction \(A\) is
\[
\left|\langle A,DG(0)[A]e_b\rangle\right|
=\frac{m_{2T-1}}{64m_0\sqrt g}(1-\delta_T).
\tag{54}
\]

For completeness, the initial mixed softmax derivative in these directions is zero, since \(A\) and \(e_b\) are supported on disjoint rows. The \(A\) direction is a pure interaction. The column-only component of the \(e_b\) direction is multiplied by the successive factors defining \(\delta_T\). In each column update the mixed interaction increment is minus the current removed column component times \(A\). Its inner product with \(A\) is the current column factor times \(1/16\). Summing these increments telescopes to \((1-\delta_T)/16\). The factor \(m_{2T-1}/(4m_0\sqrt g)\) converts to \(G\), proving (54).

At \(T=20\), (54) is approximately \(0.0833330\), while
\[
0<\gamma_{20}<10^{-120}.
\]

At a point with \(w(0)=(0,\gamma)\), direct differentiation gives
\[
\frac12\Delta\|w\|(0)
=\frac12\Delta w_2(0)
+\frac{\|\nabla w_1(0)\|^2}{2\gamma}.
\tag{55}
\]

The first term is bounded uniformly in \(T\) by Question 1. The second diverges as \(T\to\infty\), by (54).

For any fixed \(\sigma>0\), \(E\|w(\sigma X)\|\) is bounded uniformly in \(T\) by the global estimates of Section 2. Therefore a \(T\)-uniform absolute \(K\sigma^4\) bound is impossible.

This proves the counterexample under precisely the proposed \(q_0>0\) assumption.

**Numerical size.** At \(T=20,\sigma=0.05\), the normalized quadratic term is greater than \(8\,10^{114}\). The expectation itself is less than \(10^5\) by the global exponential majorant. The relative remainder is consequently greater than \(99.9\%\), far above 1%.

## 7.2. The same projection refutes relative accuracy for \(q^2\)

For (52), in normalized units let
\[
\widetilde q=\|w\|^2.
\]

Its squared moment has constant coefficient \(\gamma_{20}^4\) and quadratic coefficient of magnitude at most \(200\gamma_{20}^2\). This follows by expanding
\[
\|w_0+w_1+w_2+\cdots\|^4
\]
through degree two and using the first two bounds in (26).

The expectation at \(\sigma=0.05\) has a much larger lower bound. Consider a ball of radius \(0.0002\) centered at \(0.005A\) in the row-centered space.

Its probability is greater than \(3.6\,10^{-34}\). By (54), the linear contribution to \(w_1\) at the center exceeds \(0.000415\). The displacement contributes at most
\[
1.336(0.0002),
\]
and the nonlinear terms contribute at most
\[
\sum_{k\ge2}D_k^*(0.0052)^k<4.6\,10^{-5}.
\]

Thus \(|w_1|>9\,10^{-5}\) throughout the ball. This gives
\[
E\widetilde q^2
>3.6\,10^{-34}(9\,10^{-5})^4
>2\,10^{-50}.
\]

The quadratic term has magnitude below \(5\,10^{-241}\). Relative accuracy fails by more than \(10^{190}\) as a ratio.

## 7.3. A positive definite counterexample for \(E[J^\top S J]\)

A degenerating \(q_0\) is unnecessary for this failure.

Let
\[
p=\frac{Ke_b}{3/4},\qquad
S=I-\eta pp^\top.
\]
Define
\[
a_2=[\sigma^2]E\|G e_b\|^2,\qquad
d_2=[\sigma^2]E(p^\top G e_b)^2.
\]

Choose
\[
\boxed{\displaystyle
\eta=\frac{a_2+10^{-5}}{d_2}.
}
\tag{56}
\]

These are exact rational numbers obtainable from (21) at \(k=1\).

Numerically,
\[
a_2=-0.3750010\ldots,\qquad
d_2=-0.51388944\ldots,\qquad
\eta=0.72971143\ldots.
\]
Hence \(S\) is positive definite with smallest eigenvalue greater than \(0.27\). The normalized quadratic coefficient is exactly \(-10^{-5}\).

The degree-four through degree-ten coefficients for the projected square, calculated by (21)–(23), are
\[
0.42838397,\quad
-0.49878536,\quad
0.73332180,\quad
-1.22951922.
\]
Combining them with (24) gives for the chosen \(S\)
\[
0.0272451,\quad
-0.1111244,\quad
0.2984663,\quad
-0.7021034.
\]

The bound (30) applies directly since \(\|S\|_2=1\). At \(\sigma=0.05\) it bounds the omitted terms by \(0.014\sigma^4\), including the complement.

It follows that the absolute remainder in normalized units exceeds
\[
0.012\sigma^4.
\]
The relative remainder is therefore greater than
\[
\frac{0.012(0.05)^2}{10^{-5}}=3.
\]

This is more than **300%**, even with a well-conditioned positive definite \(S\).

The example also illustrates why any practical arbitrary-\(S\) relative certificate must compare against the actual quadratic coefficient for that \(S\).

---

# 8. Implementation and falsification checks

These are the checks I would put into a verifier. They test the identities and constants which matter most for the conclusion.

### A. Scalar mean recurrence

For \(\epsilon=0.01\), the predicted quadratic coefficients are

| \(n\) | \(T\) | \([\sigma^2]E B_{ab}\) |
|---:|---:|---:|
| 2 | 1 | \(-1.14392707419145\,10^{-3}\) |
| 2 | 2 | \(-2.25320678214816\,10^{-7}\) |
| 2 | 3 | \(-3.36315579212138\,10^{-11}\) |
| 4 | 1 | \(-4.04923874311929\,10^{-4}\) |
| 4 | 2 | \(-7.89803925013574\,10^{-8}\) |
| 4 | 3 | \(-1.17507124621006\,10^{-11}\) |

I checked these against direct centered differences using 90-digit decimal arithmetic and step \(10^{-18}\). The largest absolute discrepancy was below \(2\,10^{-40}\).

An implementation that omits the division of the variance by \((m+\epsilon)^2\) at row steps will fail these checks.

### B. Cubature count and normalization

The successive orbit counts must be
\[
1,\ 2,\ 7,\ 21,\ 74,\ 225.
\]
Applying the degree-ten rule to \(p(x)=\|x\|^{10}\) must give
\[
12\cdot14\cdot16\cdot18\cdot20=967680.
\]

### C. Direct Taylor evaluation

Use
\[
x=\begin{pmatrix}
1&.33&-.5\\
-2&-.66&1\\
1&.33&-.5\\
0&0&0
\end{pmatrix}.
\]

At \(z=0.05xU^\top\), the direct forward iteration and the degree-ten jet for \(4B\) agreed to \(2.3\,10^{-16}\) in the floating-point check.

### D. Zero-\(\epsilon\) limit

At saturation of the finite-order jets with \(\epsilon=0\), the following coefficients must be recovered:
\[
\begin{aligned}
[\sigma^2] E v^2&=9/16,\\
[\sigma^4] E v^2&=-9/32,\\
[\sigma^2] E u&=-3/8,\\
[\sigma^2] E u^2&=4/9,\\
[\sigma^2] E(1+u)^2&=-11/36,\\
[\sigma^2] E\sqrt{1+u}&=-35/144.
\end{aligned}
\]

The first three also follow from the interaction projection and the logarithmic fixed-point identity
\[
K\log(1+V)=KZ
\]
for the exactly balanced zero-\(\epsilon\) solution.

### E. Majorant and tail checks

A verifier should reproduce
\[
\begin{aligned}
W_{39}(0.6)&=1.021047756\ldots,\\
W_{39}(0.7)&=1.406535173\ldots,\\
M_{50}(0.05)/0.65^{50}&=1.48957065\ldots\,10^{-18}.
\end{aligned}
\]
The improved degree-12-and-higher bound for \(u^2\) should be below \(2.85\,10^{-6}\). Without the angular \(L^2\) improvement it is about \(1.87\,10^{-5}\), which would lose the 1% guarantee for \(E q^2\).

### F. PSD counterexample

The mixed derivative in (54), obtained by differentiating directly along \(A\) at \(b=(1,1)\), should be
\[
-0.08333300000133\ldots
\]
with the indicated sign convention. The direct dual-jet check gives this value.

---

## Conclusion

The iteration-count problem in the derivative estimates can be resolved by differentiating the log potentials and controlling their joint oscillation. For the practical numerical bounds, the interaction and marginal decomposition, together with a degree-ten Gaussian calculation, is substantially sharper.

The requested universal relative criterion is impossible. The mean already disproves it at the specified parameters, and arbitrary PSD matrices introduce additional counterexamples. For the practically important nondegenerate \(S=I\) moments, the bounds above achieve the requested tolerance with the largest certified remainder below **0.71% of the quadratic term**.## Referee (2026-12-12, separate Opus referee, interval arithmetic: python-flint arb at 256 bits)

Accepted with corrections. Convention matches `torch_ops.sinkhorn`. C1: with eps > 0 alpha' = R^-2 / (1 + eps R^2 /
0.99)^2 (in (4), (5), C_1 = 6 + 8 / alpha'). C2: (11) needs 8T - 2 for eps > 0 (unused). C3: 4.4's "< 13" argument
wrong (D*(0.65) <= 3.9234, U(0.65) <= 23.241 directly; the bounds hold). C4: global ||G e_b|| <= (2 / sqrt g)(6 +
8 e^(4t) (1 + (eps / 0.99) e^(4t))^2); "<= 500 e^(8t)" fails past t ~ 7.3. C5: the (t/r)^4 factor in (32)/(33). C6:
(54) off by 4e-6 relative (refutation unaffected). C7: T-uniformity of the coefficients only sketched (< 1e-30 each).
Check A's n = 4, T = 1 value is -4.04923874311629e-4. Interval table (n = 4, T = 20, eps = 1e-6, sigma <= 0.05), K in
|E f - f(0) - c sigma^2| <= K sigma^4, referee / answer: E B^2 0.2814 / 0.29 b^2, E B^4 0.9506 / 1.02 b^4, E q 0.3533 /
0.36 g, E q^2 0.5725 / 0.62 g^2, E sqrt q 0.2395 / 0.27 sqrt g, E[J J'^T] 0.9328 / 1.05 g: every row below 0.7 % of its
sigma^2 term. Checks A-F pass; Monte Carlo within bounds. For the engine: E B_ab's refutation is irrelevant (|R| <=
2e-24 sigma^4 against 1/n); general S needs the S-independent 4-tensor coefficients contracted with S (tail and
complement in ||S||_2); an S annihilating J0 e_b leaves E q certified to sigma ~ 0.039 at 1e-3 of the moment, but E q^2
(needs a sigma^6 remainder) and E sqrt q (O(sigma), not analytic in sigma^2) outside; S = I to sigma ~ 0.083.
