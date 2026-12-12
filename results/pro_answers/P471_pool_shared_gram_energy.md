# Exact reduction and certified enclosure

The reduction **does iterate**, including through rank-deficient layers. Five scalar statistics suffice, independently of the number of layers and their widths. The resulting softmax polynomials have degree at most eight.

There are two qualifications to the proposed one-factor reduction. The first concerns the dimension of the Gaussian vector in a Bartlett representation. The second concerns the powers of the random logit scale introduced by Stein's identity.

| Part | Status | Result |
|---|---|---|
| 1. Gaussian rotation and Wishart reduction | **PROVED**, with a representation correction | An exact formula involving three softmax polynomials |
| 1. Finite sum of unweighted moments under the original chi law | **REFUTED** under the usual interpretation of the coefficients | Already impossible for \(m=2\). Three shifted chi laws suffice instead |
| 2. Certified quadrature | **PROVED** | Explicit truncation and exponentially convergent quadrature error bounds |
| 3. Arbitrary Gaussian chains | **PROVED** | An exact five-dimensional matrix recursion, plus two-sided comparisons with the one-factor answer |
| Block layout | **PROVED** | A reduction using a reversed chain with only two auxiliary slots beyond the number of groups |

All results below allow arbitrary positive integer widths, including width one. No nonsingularity assumption on \(C\) is needed.

---

# 1. One factor

## 1.1. The Gaussian representation

**PROVED in distribution. REFUTED if interpreted as conditioning on the original Bartlett-coordinate \(g\).**

Write \(w=w_1\). Introduce a fresh matrix and vector
\[
X\in\mathbb R^{m\times w},\qquad \gamma\in\mathbb R^w,
\]
with mutually independent standard Gaussian entries. Then
\[
\boxed{
(C,z)\ \stackrel d=\ 
\left(\frac{XX^\top}{w},\frac{\sigma}{\sqrt w}X\gamma\right).
}
\]

Indeed, the Gram matrices have the same Wishart law, and in either representation the conditional logit distribution given the Gram matrix is \(N(0,\sigma^2 C)\).

This equality in joint distribution is all that is needed.

The distinction matters because the original \(g\) has dimension \(\min(m,w)\). For example, when \(m=1,w=2\), its norm has law \(\chi_1\), whereas the claimed norm has law \(\chi_2\). Even for a square Bartlett factor, conditioning on the vector \(g\) itself need not give Gaussian logits.

In the fresh rectangular representation, condition on \(\gamma\) and rotate the columns of \(X\) using an orthogonal matrix whose first column is \(\gamma/\|\gamma\|\). By Gaussian invariance, the rotated matrix is
\[
[\,a\ \ Y\,],
\]
where \(a\sim N(0,I_m)\), \(Y\) is an independent \(m\times(w-1)\) standard Gaussian matrix, and both are independent of \(\|\gamma\|\).

Consequently,
\[
\boxed{
z=\tau a,\qquad
\tau=\frac{\sigma\chi_w}{\sqrt w},\qquad
C=\frac{aa^\top+B}{w},\qquad
B=YY^\top\sim W_m(w-1,I).
}
\tag{1}
\]
Here \(a,B,\tau\) are mutually independent. A Wishart matrix with zero degrees of freedom means the zero matrix.

## 1.2. Integrating the Wishart residual

Put
\[
n=w-1,\qquad
T=\operatorname{tr}J,\qquad
U=\operatorname{tr}J^2,\qquad
A=a^\top Ja,\qquad R=a^\top J^2a.
\]

For \(B\sim W_m(n,I)\), its first and second moments are
\[
\mathbb E B_{ij}=n\delta_{ij},
\]
\[
\mathbb E B_{ij}B_{kl}
=n^2\delta_{ij}\delta_{kl}
+n(\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk}).
\tag{2}
\]

These follow by expanding \(B\) as a sum of \(n\) independent Gaussian outer products and using the three pairings of a fourth Gaussian moment.

Equivalently, for any deterministic matrix \(M\),
\[
\mathbb E[BMB]=n^2M+nM^\top+n\operatorname{tr}(M)I.
\]

In particular,
\[
\mathbb E_B\operatorname{tr}(JBJB)=n(n+1)U+nT^2.
\]

Expanding the Gram matrix in (1) now gives
\[
\boxed{
E_1(\sigma)
=\frac1{w^2}\mathbb E_{\tau,a}
\left[A^2+2nR+n(n+1)U+nT^2\right].
}
\tag{3}
\]

This is already an exact reduction with no Wishart variables remaining.

## 1.3. Eliminating every explicit Gaussian coordinate

The following polynomial differential operators make the formula directly implementable.

For a polynomial \(P(p_1,\ldots,p_m)\), define
\[
\mathcal D_i P
=\sum_{j=1}^m p_j(\delta_{ij}-p_i)
                 \frac{\partial P}{\partial p_j}.
\]
These operators differentiate with respect to logits. In particular, for a multi-index \(\alpha\in\mathbb N_0^m\),
\[
\boxed{
\mathcal D_i p^\alpha
=\alpha_i p^\alpha-|\alpha|p^{\alpha+e_i}.
}
\tag{4}
\]

Thus one can implement all differentiations using sparse dictionaries of monomial coefficients.

Use
\[
J_{ij}=p_i\delta_{ij}-p_ip_j,
\]
and define three polynomials
\[
\begin{aligned}
\mathcal A&=\sum_{i,j}\mathcal D_i\mathcal D_j(J^2)_{ij},\\
\mathcal B&=\sum_{i,j}\mathcal D_i\mathcal D_j(TJ_{ij}),\\
\mathcal Q&=\sum_{i,j,k,l}
\mathcal D_i\mathcal D_j\mathcal D_k\mathcal D_l
(J_{ij}J_{kl}).
\end{aligned}
\tag{5}
\]

Two useful starting polynomials are
\[
T=1-\sum_i p_i^2,\qquad
U=\sum_i p_i^2-2\sum_i p_i^3+
                       \left(\sum_i p_i^2\right)^2.
\]

For any polynomial \(P\), write
\[
\langle P\rangle_t=
\mathbb E_{a\sim N(0,I_m)}P(\operatorname{softmax}(ta)).
\]

**The Stein identities needed here are**
\[
\begin{aligned}
\mathbb E_a R
 &=\langle U+t^2\mathcal A\rangle_t,\\
\mathbb E_a AT
 &=\langle T^2+t^2\mathcal B\rangle_t,\\
\mathbb E_a A^2
 &=\left\langle
 T^2+2U+t^2(2\mathcal B+4\mathcal A)+t^4\mathcal Q
 \right\rangle_t.
\end{aligned}
\tag{6}
\]

To prove them, the second-order Gaussian integration-by-parts formula is
\[
\mathbb E[a_i a_j f]
=\delta_{ij}\mathbb E f+\mathbb E\partial_{ij}f.
\]
At fourth order there are three double pairings, six single pairings with two remaining derivatives, and the term with four derivatives. Apply this to \(f=J_{ij}J_{kl}\).

The double pairings give \(T^2+2U\). Of the six single pairings, the two internal pairings give \(2\mathcal B\), and the four cross pairings give \(4\mathcal A\). Each derivative with respect to \(a_i\) contributes \(t\mathcal D_i\).

All integrations by parts are justified because softmax polynomials and their logit derivatives are bounded on the probability simplex.

## 1.4. The explicit finite sum

Define
\[
\begin{aligned}
H_0&=w(w+1)U+wT^2,\\
H_1&=2(w+1)\mathcal A+2\mathcal B,\\
H_2&=\mathcal Q.
\end{aligned}
\tag{7}
\]

Substitution into (3) yields the first main formula.
\[
\boxed{
E_1(\sigma)=
\frac1{w^2}\mathbb E_{\tau}
\left[
\langle H_0\rangle_\tau+
\tau^2\langle H_1\rangle_\tau+
\tau^4\langle H_2\rangle_\tau
\right].
}
\tag{8}
\]

The maximum degrees of these three polynomials are \(4,6,8\), respectively.

To express the answer entirely in terms of ordinary softmax monomial moments, let
\[
M_\alpha(t)=\langle p^\alpha\rangle_t,\qquad
I_\alpha(d;w,\sigma)
=\mathbb E_{\chi_d}
 M_\alpha\left(\frac{\sigma\chi_d}{\sqrt w}\right),
\]
and write \(H_q=\sum_\alpha h_{q,\alpha}p^\alpha\).

Chi size biasing gives
\[
\mathbb E_{\chi_d}\left[\chi_d^{2q}f(\chi_d)\right]
=\left(\prod_{j=0}^{q-1}(d+2j)\right)
  \mathbb E_{\chi_{d+2q}} f(\chi_{d+2q}).
\tag{9}
\]
This follows immediately by multiplying the chi density by \(x^{2q}\).

Therefore
\[
\boxed{
\begin{aligned}
E_1(\sigma)=\frac1{w^2}\sum_\alpha\Big[
 &h_{0,\alpha}I_\alpha(w;w,\sigma)\\
 &+\sigma^2 h_{1,\alpha}I_\alpha(w+2;w,\sigma)\\
 &+\sigma^4\frac{w+2}{w}
                 h_{2,\alpha}I_\alpha(w+4;w,\sigma)
 \Big].
\end{aligned}
}
\tag{10}
\]

The denominator in the logit scale stays \(\sqrt w\) in all three terms.

Equation (10) is the requested finite-sum reduction with the necessary chi-law correction. Section 5 below proves why the correction cannot generally be removed.

---

# 2. Certified evaluation of the softmax moments

**PROVED.** The following construction gives explicit error bounds, including for the mixtures arising from arbitrary chain lengths.

Consider the more general integral
\[
\mathcal I_\alpha(\mathbf d)=
\mathbb E M_\alpha\left(
\sigma\prod_{\ell=1}^K\frac{\chi_{d_\ell}}{\sqrt{w_\ell}}
\right),
\tag{11}
\]
with independent chi variables. The one-factor answer is its \(K=1\) specialization.

Let \(k=|\alpha|\). For \(k=0\), the answer is exactly one.

## 2.1. Gamma factorization

For \(k\ge1\), put
\[
\phi_b(s,t)=
\mathbb E_{G\sim N(0,1)}
 \exp\left(b(s+tG)-\exp(s+tG)\right).
\]

The Gamma identity and the substitution \(u=e^s\) give
\[
\boxed{
M_\alpha(t)=
\frac1{\Gamma(k)}
\int_{-\infty}^{\infty}
\prod_{i=1}^m\phi_{\alpha_i}(s,t)\,ds.
}
\tag{12}
\]

Indeed, with \(y_i=tG_i\) and \(Z=\sum_i e^{y_i}\), the integrand before taking expectations is
\[
\frac{e^{ks+\alpha\cdot y-e^sZ}}{\Gamma(k)}.
\]
Its integral over \(s\) is precisely \(p^\alpha\), and independence gives the product in (12). Tonelli's theorem applies because the real integrand is nonnegative.

Thus the Gaussian expectations are scalar integrals too. No \(m\)-dimensional normal quadrature is necessary.

## 2.2. An explicit certified quadrature

Here is one construction with entirely specified constants. Its main advantage is exponential convergence in the local quadrature orders.

Choose positive truncation parameters \(A,H_1,\ldots,H_K\). Restrict each normal variable to \([-A,A]\) and each chi variable to \([0,H_\ell]\). Use the original, unnormalized restricted probability measures.

Define
\[
t_{\max}=\sigma\prod_{\ell=1}^K\frac{H_\ell}{\sqrt{w_\ell}},
\qquad Y=A t_{\max}.
\]

### Error 1. Probability truncation

Since \(0\le p^\alpha\le1\), the truncation error is bounded by
\[
\boxed{
\epsilon_{\rm tail}=
2m e^{-A^2/2}
+\sum_{\ell=1}^K 2^{d_\ell/2}e^{-H_\ell^2/4}.
}
\tag{13}
\]

For the chi tail, use Markov's inequality with
\(\mathbb E e^{\chi_d^2/4}=2^{d/2}\). The normal term follows from the standard Gaussian Chernoff inequality.

One may replace these bounds by exact Gaussian and chi tail probabilities.

### Error 2. Gaussian and chi quadrature

For normal coordinates, set
\[
\rho_a=\frac1{2t_{\max}}.
\]
For chi coordinate \(\ell\), set
\[
\rho_\ell=\frac{H_\ell}{2Y}.
\]

Partition the respective intervals into panels of length at most \(\rho_a\) and \(\rho_\ell\).

On each panel use an \(N_a\)-point or \(N_\ell\)-point Gaussian quadrature rule with respect to the restricted normal or chi density.

Then the error in integrating the truncated softmax moment is at most
\[
\boxed{
\epsilon_{\rm quad}
=4\,2^k
\left(m\,2^{-2N_a}+\sum_{\ell=1}^K2^{-2N_\ell}\right).
}
\tag{14}
\]

**Proof.** Hold all coordinates except one fixed at real values. Extend the remaining coordinate into the complex disk of radius \(\rho_a\) or \(\rho_\ell\) about a real panel midpoint.

Every logit then has imaginary part of absolute value at most \(1/2\). Consequently,
\[
\left|\sum_i e^{y_i}\right|
\ge \cos(1/2)\sum_i e^{\operatorname{Re}y_i}.
\]
It follows that \(p^\alpha\) is analytic on the disk and bounded there by \(2^k\).

In general, a function analytic and bounded by \(B\) in a disk of radius \(\rho\) differs from its Taylor polynomial of degree \(2N-1\) by at most
\[
2B\,2^{-2N}
\]
within half that radius, by Cauchy's coefficient estimate and a geometric series.

An \(N\)-point Gaussian rule integrates that polynomial exactly and has positive weights of total mass equal to the measure of the panel. Bounding the error of both the integral and the quadrature on the Taylor remainder gives
\[
4B\,2^{-2N}
\]
times the panel mass.

Sum over panels, then telescope over coordinates. Each intervening integration or quadrature has total mass at most one. This proves (14). \(\square\)

### Error 3. Truncating the Gamma integral

The preceding quadrature formally defines a tensor rule. Evaluate its normal-coordinate sums using the factorization (12), replacing each \(\phi_b\) by the corresponding scalar normal quadrature sum.

Choose real numbers \(s_-<s_+\), and define
\[
u_-=m e^{Y+s_-},\qquad u_+=m e^{-Y+s_+}.
\]

A uniform bound on the discarded Gamma tails is
\[
\boxed{
\epsilon_{\rm Gamma}=
\frac{u_-^k}{k!}
+e^{-u_+}\sum_{j=0}^{k-1}\frac{u_+^j}{j!}.
}
\tag{15}
\]

To see this, for each fixed vector of real logits the omitted fractions of the integral are \(p^\alpha\) times lower and upper Gamma tail probabilities with shape \(k\). The bounds on \(Z\) are
\[
m e^{-Y}\le Z\le m e^Y.
\]
The lower Gamma tail is bounded by \(u^k/k!\), and the upper Gamma tail for integer shape is the finite sum in (15).

### Error 4. Quadrature of the Gamma integral

Divide \([s_-,s_+]\) into panels of length at most \(1/2\). Use \(N_s\)-point Gauss–Legendre quadrature on each panel.

The error is at most
\[
\boxed{
\epsilon_s=
4(s_+-s_-)\frac{(2k/e)^k}{\Gamma(k)}
                      2^{-2N_s}.
}
\tag{16}
\]

For the proof, complexify \(s\) in a disk of radius \(1/2\). The absolute value of the integrand for fixed real logits is bounded by
\[
\frac{v^k e^{-v/2}}{\Gamma(k)}
\le \frac{(2k/e)^k}{\Gamma(k)},
\qquad v=e^{\operatorname{Re}s}Z.
\]
Here we used \(e^{\alpha\cdot y}\le Z^k\) and \(\cos(\operatorname{Im}s)\ge1/2\).

The Taylor argument proving (14) now applies to Lebesgue measure on the \(s\)-panels. Averaging over the quadrature nodes preserves the bound.

## 2.3. The resulting certificate

Let \(\widehat{\mathcal I}_\alpha\) be the computed quadrature. Then
\[
\boxed{
\left|\mathcal I_\alpha-\widehat{\mathcal I}_\alpha\right|
\le
\epsilon_{\rm tail}
+\epsilon_{\rm quad}
+\epsilon_{\rm Gamma}
+\epsilon_s.
}
\tag{17}
\]

Every term on the right is explicit.

For an implementation, first increase the truncation parameters until (13) is sufficiently small, then choose \(s_-,s_+\) using (15), and finally increase the quadrature orders using (14) and (16).

The rule uses positive weights throughout. The weighted Gaussian rules can be constructed from the moments of the truncated densities, which only require integrals of \(x^j e^{-x^2/2}\). These satisfy the recurrence
\[
\int_a^b x^j e^{-x^2/2}\,dx
=
a^{j-1}e^{-a^2/2}-b^{j-1}e^{-b^2/2}
+(j-1)\int_a^b x^{j-2}e^{-x^2/2}\,dx
\]
for \(j\ge2\).

For literal machine certification, use outward-rounded interval arithmetic for nodes, weights and function evaluations, adding that interval width to (17). The analytic error bound itself assumes exact arithmetic.

Finally, for a signed sum \(E=\sum_\nu c_\nu \mathcal I_\nu\), the enclosure is
\[
\boxed{
E\in
\left[
\sum_\nu c_\nu\widehat{\mathcal I}_\nu-
\sum_\nu |c_\nu|\epsilon_\nu,\quad
\sum_\nu c_\nu\widehat{\mathcal I}_\nu+
\sum_\nu |c_\nu|\epsilon_\nu
\right].
}
\tag{18}
\]

The absolute values matter because the Stein polynomials have signed coefficients.

---

# 3. Arbitrarily many factors

## 3.1. Rectangular realization of the entire chain

**PROVED.**

Set \(w_0=m\) and take independent standard Gaussian matrices
\[
X_\ell\in\mathbb R^{w_{\ell-1}\times w_\ell}.
\]
Define
\[
P=\frac{X_1X_2\cdots X_K}{\sqrt{\prod_\ell w_\ell}}.
\]

Then
\[
(C,z)\stackrel d=(PP^\top,\sigma P\gamma),
\qquad \gamma\sim N(0,I_{w_K}).
\tag{19}
\]

To prove this, given the Gram matrix \(C_{\ell-1}=LL^\top\), the columns produced by the next Gaussian map are independent \(N(0,C_{\ell-1}/w_\ell)\) vectors. They can be represented by \(L\) times a standard rectangular Gaussian matrix divided by \(\sqrt{w_\ell}\). Applying the rectangular Bartlett decomposition to its Gram gives exactly the stipulated transition. Induction proves equality of the Gram laws. The logit assertion again follows from the conditional Gaussian distribution.

This argument also explains why a decrease in rank causes no difficulty.

## 3.2. Rotate backwards, propagate forwards

Begin with the direction of \(\gamma\) and work backwards through the chain.

Let \(h_K=\|\gamma\|\), \(u_K=\gamma/h_K\). For \(\ell=K,\ldots,2\), write
\[
X_\ell u_\ell=h_{\ell-1}u_{\ell-1}.
\]

By independence and rotational invariance,
\[
h_j\sim\chi_{w_j},\qquad j=1,\ldots,K,
\]
independently.

In the corresponding orthonormal bases the matrices take the form
\[
X_1=[\,a\ \ Z_1\,],\qquad
X_\ell=[\,h_{\ell-1}e_1\ \ Z_\ell\,],\quad \ell\ge2,
\tag{20}
\]
with all residual \(Z_\ell\) standard Gaussian and independent of one another, \(a\), and the lengths \(h_j\).

For completeness, after rotating the right basis of \(X_\ell\), its first column is a standard Gaussian vector independent of its remaining columns. Rotate its left basis to align that first column with \(e_1\). Conditional on the first column, this rotation preserves the standard Gaussian law of the remaining columns. Repeating the argument proves the asserted independence.

The logits are now
\[
\boxed{
z=ta,\qquad
t=\sigma\prod_{\ell=1}^K\frac{h_\ell}{\sqrt{w_\ell}}.
}
\tag{21}
\]

The important remaining issue is that the columns in (20) are distinguished columns in the Gram calculation. A scalar recursion for the energy alone would lose this distinction.

## 3.3. The five-statistic recursion

For a symmetric matrix \(M\), define
\[
v(M)=
\begin{pmatrix}
M_{11}^2\\
(M^2)_{11}\\
M_{11}\operatorname{tr}M\\
\operatorname{tr}M^2\\
(\operatorname{tr}M)^2
\end{pmatrix}.
\]

For a width \(w\), put \(n=w-1\). Define the explicit matrix
\[
\boxed{
\mathsf M_w(x)=\frac1{w^2}
\begin{pmatrix}
x^2&0&0&0&0\\
x^2&nx&0&0&0\\
x^2&0&nx&0&0\\
x^2&2nx&0&n(n+1)&n\\
x^2&0&2nx&2n&n^2
\end{pmatrix}.
}
\tag{22}
\]

**Transition lemma.** If \(Y=[\,h e_1\ \ Z\,]\), where \(Z\) is a standard Gaussian matrix with \(n\) columns independent of \(M\), then
\[
\mathbb E_Z v(Y^\top M Y/w)
=\mathsf M_w(h^2)v(M).
\tag{23}
\]

**Proof.** Temporarily omit the normalization by \(w\), and set
\[
s=M_{11},\quad r=(M^2)_{11},\quad
T_M=\operatorname{tr}M,\quad U_M=\operatorname{tr}M^2.
\]
Write \(B=Y^\top MY\) and \(x=h^2\).

The first three statistics have expectations
\[
\begin{aligned}
\mathbb E B_{11}^2&=x^2s^2,\\
\mathbb E(B^2)_{11}&=x^2s^2+nxr,\\
\mathbb E B_{11}\operatorname{tr}B
&=x^2s^2+nxsT_M.
\end{aligned}
\]
For the remaining two, the Gaussian quadratic-form identities give
\[
\begin{aligned}
\mathbb E\operatorname{tr}B^2
&=x^2s^2+2nxr+n(n+1)U_M+nT_M^2,\\
\mathbb E(\operatorname{tr}B)^2
&=x^2s^2+2nxsT_M+2nU_M+n^2 T_M^2.
\end{aligned}
\]
Every statistic is homogeneous of degree two in the matrix, so normalization contributes \(w^{-2}\). These are exactly the rows in (22). \(\square\)

For the first factor, the distinguished column is \(a\) instead of \(he_1\). The identical calculation uses the input vector
\[
V(a,J)=
\begin{pmatrix}
A^2\\ R\\ AT\\ U\\ T^2
\end{pmatrix}
\]
and the matrix \(\mathsf M_{w_1}(1)\).

Let \(e_4=(0,0,0,1,0)^\top\). The exact answer is therefore
\[
\boxed{
E_K(\sigma)=
\mathbb E\left[
e_4^\top
\mathsf M_{w_K}(h_{K-1}^2)\cdots
\mathsf M_{w_2}(h_1^2)
\mathsf M_{w_1}(1)
V(a,J)
\right].
}
\tag{24}
\]

This proves the iteration.

The residual Wishart matrices cannot simply be replaced by independent scalar variance multipliers. Their interaction with the distinguished column creates the statistics \((M^2)_{11}\) and \(M_{11}\operatorname{tr}M\). Tracking them closes the recursion exactly.

## 3.4. Reduction to ordinary softmax moments

By (6), inside the expectation over \(a\), replace \(V\) by the polynomial vector
\[
\boxed{
\mathcal V(t,p)=
\begin{pmatrix}
T^2+2U+t^2(2\mathcal B+4\mathcal A)+t^4\mathcal Q\\
U+t^2\mathcal A\\
T^2+t^2\mathcal B\\
U\\
T^2
\end{pmatrix}.
}
\tag{25}
\]

Here and below this is an equality after taking the conditional Gaussian expectation.

For a direct implementation let \(x_j=h_j^2\), and perform the following formal expansion, keeping \(t\) temporarily independent of the \(x_j\):
\[
\begin{aligned}
&e_4^\top\mathsf M_{w_K}(x_{K-1})\cdots
 \mathsf M_{w_2}(x_1)\mathsf M_{w_1}(1)\mathcal V(t,p)\\
&\hspace{15mm}
=\sum_{\mathbf b,q,\alpha}
c_{\mathbf b,q,\alpha}
\left(\prod_{j=1}^K x_j^{b_j}\right)t^{2q}p^\alpha.
\end{aligned}
\tag{26}
\]
Here \(b_K=0,\ b_j\in\{0,1,2\}\), and \(q\in\{0,1,2\}\).

Define
\[
\mu(d,r)=\prod_{i=0}^{r-1}(d+2i),\qquad \mu(d,0)=1.
\]

Applying chi size biasing independently at each layer gives the final finite sum
\[
\boxed{
E_K(\sigma)=
\sum_{\mathbf b,q,\alpha}
c_{\mathbf b,q,\alpha}\,
\sigma^{2q}
\left[\prod_{j=1}^K
\frac{\mu(w_j,b_j+q)}{w_j^q}\right]
\mathcal I_\alpha\big((w_j+2b_j+2q)_{j=1}^K\big).
}
\tag{27}
\]

Every \(\mathcal I_\alpha\) in (27) is exactly the integral covered by the certificate in Section 2.

**The maximum degree of the softmax monomials remains eight for every \(K\).** The matrices (22) introduce no additional dependence on \(p\).

### Optional compression of the number of mixtures

The expansion (26) can be compressed if \(K\) is large.

Let \(\Theta=\sigma\,d/d\sigma\). Gaussian radial integration by parts gives
\[
\mathbb E\!\left[h_j^{2r}f(t)\right]
=\prod_{i=0}^{r-1}(w_j+2i+\Theta)\,
                  \mathbb Ef(t).
\tag{28}
\]
For \(r=1\), this is integration by parts against the chi density using \(h_j\partial_{h_j}f(t)=\Theta f(t)\). Iteration proves the formula.

After substituting \(t^{2q}=\sigma^{2q}\prod x_j^q/w_j^q\), each term in (26) consequently yields a polynomial in \(\Theta\) acting on \(\mathcal I_\alpha(\mathbf w)\), with \(\sigma^{2q}\) outside the operator.

These polynomials have degree at most \(4K-2\). Expand them in the monic polynomial basis
\[
1,\quad
(w_1+\Theta),\quad
(w_1+\Theta)(w_1+2+\Theta),\quad\ldots
\]
and apply (28) in reverse.

This expresses the entire answer using only the degree-of-freedom vectors
\[
\boxed{
(w_1+2r,w_2,\ldots,w_K),
\qquad 0\le r\le4K-2.
}
\tag{29}
\]

Thus an exponential enumeration of the chi-law combinations is avoidable. The operator calculation can be performed using ordinary polynomial arithmetic and the five-by-five matrices.

---

# 4. Two-sided bounds in terms of the one-factor energy

The exact recursion already solves the chain problem. Two additional comparisons are useful for independent verification and for cheaper estimates.

## 4.1. A spectral comparison

**PROVED.**

Write \(w=w_1\) and
\[
H=\frac{X_2\cdots X_K}{\sqrt{w_2\cdots w_K}},
\qquad S=HH^\top.
\]
Let \(e\) be an independent uniform unit vector in \(\mathbb R^w\), and put
\[
r=\sqrt{e^\top S e}.
\]

Then
\[
\boxed{
\begin{aligned}
\mathbb E_{S,e}\!\left[
\lambda_{\min}(S)^2 E_1(\sigma r;w)
\right]
&\le E_K(\sigma)\\
&\le
\mathbb E_{S,e}\!\left[
\lambda_{\max}(S)^2 E_1(\sigma r;w)
\right].
\end{aligned}
}
\tag{30}
\]
The number of slots \(m\) is unchanged on the right and left.

**Proof.** Generate the logits conditionally using
\[
z=\frac{\sigma}{\sqrt w}X_1 S^{1/2}g',
\qquad g'\sim N(0,I_w).
\]
Write \(g'=\rho e\), where \(\rho\sim\chi_w\) independently of \(e\). Conditional on \(S,e\), the logit direction in the first Gaussian matrix is fixed, with scale \(\sigma r\).

Set \(C_0=X_1X_1^\top/w\). Then
\[
\lambda_{\min}(S)C_0\preceq C\preceq\lambda_{\max}(S)C_0.
\]

For fixed \(J\succeq0\), the function
\[
C\longmapsto \operatorname{tr}(JCJC)
=\operatorname{tr}\big((J^{1/2}CJ^{1/2})^2\big)
\]
is increasing in the positive-semidefinite order on \(C\succeq0\). Indeed, if \(B=A+D\) with \(A,D\succeq0\), then
\[
\operatorname{tr}B^2-\operatorname{tr}A^2
=2\operatorname{tr}(AD)+\operatorname{tr}D^2\ge0.
\]

Apply this pointwise, keeping the realized logits fixed. Taking expectations over \(X_1,\rho\) gives the one-factor energy at scale \(\sigma r\). \(\square\)

If \(S\) is singular, the lower bound can be zero. One can avoid this by placing a minimum width first.

In fact, **the law of the Gram matrix is invariant under permutations of the widths**. To see this, interchange adjacent widths by transposing the Gaussian matrix between them. Conditional on this middle matrix, its preceding and following independent Gaussian matrices absorb its left and right singular-vector matrices. Only the singular values remain relevant, and transposition preserves them. At the final layer the same argument uses the outer Gram product. The normalization is symmetric in the widths.

With a smallest width first, \(S\) is positive definite almost surely.

## 4.2. A sharp same-scale comparison for two slots

**PROVED.**

For \(m=2\), define
\[
q(x)=\frac1{4\cosh^2(x/2)},\qquad
f(x)=q(x)^2.
\]
Let
\[
Y=\prod_{\ell=1}^K\frac{\chi_{w_\ell}^2}{w_\ell},
\]
with independent factors. There is an especially simple exact formula
\[
\boxed{
E_{2,K}(\sigma)=
4\mathbb E\left[Y^2 f(\sqrt{2Y}\,\sigma G)\right],
\qquad G\sim N(0,1)
}
\tag{31}
\]
with \(G\) independent of \(Y\).

Indeed, for \(d=(1,-1)^\top\),
\[
J=q(z_1-z_2)dd^\top,\qquad
\operatorname{tr}(JCJC)=q(z_1-z_2)^2(d^\top Cd)^2.
\]
The squared length of the vector \(d\) is multiplied by an independent normalized chi-square variable at each Gaussian map. Thus \(d^\top Cd=2Y\) in distribution, and the conditional logit difference is Gaussian with variance \(2\sigma^2Y\).

Now define
\[
B=\prod_{\ell=2}^K
\frac{2^{3/2}\Gamma((w_\ell+3)/2)}
     {w_\ell^{3/2}\Gamma(w_\ell/2)},
\qquad
A=\prod_{\ell=2}^K(1+2/w_\ell).
\]

Then for every \(\sigma>0\),
\[
\boxed{
B E_{2,1}(\sigma;w_1)
\le E_{2,K}(\sigma)
\le A E_{2,1}(\sigma;w_1).
}
\tag{32}
\]

Both constants are sharp uniformly in \(\sigma\). In particular, adding Gaussian factors increases the two-slot energy, since \(B\ge1\).

**Proof.** Let
\[
R=\prod_{\ell=2}^K\chi_{w_\ell}^2/w_\ell.
\]
Then \(\mathbb ER=1\), \(B=\mathbb ER^{3/2}\), \(A=\mathbb ER^2\).

For a fixed \(s>0\), change variables in the inner Gaussian integral to obtain
\[
\mathbb E_{R,G}R^2 f(s\sqrt R\,G)
=\mathbb E_G f(sG)\,b(G^2/2),
\]
where
\[
b(t)=\mathbb E_R R^{3/2}e^{t(1-1/R)}.
\]

The function \(b\) is convex, with
\[
b(0)=B,\qquad
b'(0)=\mathbb ER^{3/2}-\mathbb ER^{1/2}\ge0
\]
by Jensen's inequality. Hence \(b\) is increasing on the nonnegative half-line.

This gives the lower bound because \(b(t)\ge B\).

For the upper bound, \(f(sG)\) is decreasing in \(G^2\), whereas \(b(G^2/2)\) is increasing. Their covariance is nonpositive. This follows by expanding the product of differences on two independent copies of \(G^2\). Also,
\[
\mathbb E_G b(G^2/2)=\mathbb ER^2=A.
\]
The upper bound follows.

Finally, dominated convergence gives
\[
E_{2,K}(0)=\frac14\mathbb EY^2,
\qquad
\lim_{\sigma\to\infty}\sigma E_{2,K}(\sigma)
=\frac{\mathbb EY^{3/2}}{3\sqrt\pi}.
\tag{33}
\]
For the second identity, substitute \(x=\sqrt{2Y}\sigma G\) in the Gaussian integral and use
\(\int_{\mathbb R}q(x)^2dx=1/6\).
The resulting integrand is dominated by a constant times \(Y^{3/2}\).

The ratios at the two endpoints are \(A\) and \(B\), proving sharpness. \(\square\)

## 4.3. A fully explicit same-scale comparison for every \(m\)

**PROVED.** The following bound is coarser, but it involves no random scale or random eigenvalues.

For \(m\ge2\), define
\[
N=\binom m2,\qquad
l_m=N(2/m)^4\,2^{-(m-2)},\qquad u_m=N^2.
\]

With \(A,B\) as in Section 4.2,
\[
\boxed{
\frac{l_m}{u_m}B\,E_{m,1}(\sigma;w_1)
\le E_{m,K}(\sigma)
\le
\frac{u_m}{l_m}A\,E_{m,1}(\sigma;w_1).
}
\tag{34}
\]

This includes singular and width-one chains.

To prove it, write \(d_{ij}=e_i-e_j\). The Laplacian decomposition
\[
J=\sum_{i<j}p_ip_jd_{ij}d_{ij}^\top
\]
gives
\[
\operatorname{tr}(JCJC)
=\sum_{e,f}p_ep_f(d_e^\top Cd_f)^2,
\]
where \(p_e=p_ip_j\) for the edge \(e=(i,j)\).

Set \(c_e=d_e^\top Cd_e\). Positivity of the individual summands and Cauchy–Schwarz in the \(C\)-inner product imply
\[
\sum_e p_e^2c_e^2
\le\operatorname{tr}(JCJC)
\le N\sum_e p_e^2c_e^2.
\tag{35}
\]

For each pair,
\[
p_ip_j\le q(z_i-z_j).
\]
On the event that every other logit is at most \((z_i+z_j)/2\), one also has
\[
p_ip_j\ge(2/m)^2q(z_i-z_j).
\]

In the reverse-rotation representation, this event depends on the midpoint \((a_i+a_j)/2\) and the other projected rows. It is independent of the row difference, the chain lengths, and the Gaussian residuals that determine \(c_e\) and \(z_i-z_j\).

Its probability is
\[
\mathbb E_{M\sim N(0,1/2)}\Phi(M)^{m-2}
\ge 2^{-(m-2)},
\]
by symmetry and Jensen's inequality.

Consequently (35) implies
\[
l_m E_{2,K}(\sigma)
\le E_{m,K}(\sigma)
\le u_m E_{2,K}(\sigma).
\]
Apply this inequality to both the full chain and the first factor, with (32) in between, to obtain (34).

The factor \(2^{-(m-2)}\) may be replaced by the exact scalar probability above for a sharper bound.

**Scope of the monotonicity conclusion.** The proof establishes unconditional monotonicity under adding factors for \(m=2\), conditional spectral monotonicity for all \(m\), and unconditional two-sided comparisons for all \(m\). I have not established unconditional monotonicity for arbitrary \(m\ge3\). The exact recursion and enclosure do not rely on that stronger assertion.

---

# 5. Why an unweighted fixed-chi-law formula fails

**REFUTED for finite linear combinations with scale-independent coefficients, even allowing coefficients rational in \(\sigma^2\).**

This addresses the literal requirement in Question 1 that every term use the original law \(\tau=\sigma\chi_w/\sqrt w\), with no scale weights in the integrand.

There is an elementary counterexample at \(m=2\), valid for every finite \(w\).

For two slots, all expectations of polynomials in \(p\) equal expectations of polynomials in \(q(z_1-z_2)\). Indeed, symmetrize the polynomial under exchange of the two coordinates and use \(p_1+p_2=1\), \(p_1p_2=q\).

Put
\[
s=\sigma\sqrt{2/w},\qquad X=\chi_wG.
\]
Formula (31) gives
\[
E_{2,1}=\frac4{w^2}\mathbb E\left[\chi_w^4q(sX)^2\right].
\tag{36}
\]

Suppose this were a finite linear combination of unweighted quantities \(\mathbb EP(q(sX))\) with rational coefficients in \(s^2\). Clear denominators. This would give an identity
\[
c(s^2) E_{2,1}
=\sum_{r=0}^R s^{2r}\mathbb E P_r(q(sX))
\tag{37}
\]
for polynomials \(P_r\) and a nonzero polynomial \(c\).

We prove that (37) is impossible.

### Step 1. The derivatives of \(q\) form a useful basis

Direct differentiation gives
\[
(q^j)''=j^2q^j-2j(2j+1)q^{j+1}.
\tag{38}
\]
In particular \(q^2=(q-q'')/6\). Induction in (38) expresses every polynomial in \(q\) as a linear combination of \(1,q,q'',q^{(4)},\ldots\).

### Step 2. Compare derivatives at zero

Define
\[
b_n=\frac{(w/2)_n}{n!}.
\]
Since
\[
\frac{\mathbb EX^{2n}}{(2n)!}=b_n,
\]
the normalized derivative of order \(2n\) at zero of \(\mathbb E F(sX)\) is \(b_n F^{(2n)}(0)\).

For the left-hand energy in (36), the normalized derivative is
\[
\frac4{w^2}b_n(w+2n)(w+2n+2)
\frac{q^{(2n)}(0)-q^{(2n+2)}(0)}6.
\tag{39}
\]

These derivative computations require only smoothness and finite Gaussian moments. Convergence of a Taylor series for the mixture is unnecessary.

For each fixed \(r\), the ratio \(b_{n-r}/b_n\) is rational in \(n\) and tends to one.

### Step 3. Independence of the derivative sequences

The sequences
\[
q^{(2(n+j))}(0)
\]
for finitely many distinct integer shifts \(j\) are linearly independent over rational functions of \(n\), for all sufficiently large \(n\).

Here is a proof. Suppose a relation exists. Shift \(n\) and clear denominators so that the shifts are nonnegative and the coefficients are polynomials \(P_j(n)\).

Write \(\theta=x\,d/dx\). The even meromorphic function
\[
F(x)=\sum_j P_j(\theta/2)q^{(2j)}(x)
\]
would have every sufficiently high Taylor coefficient zero, so it would agree with a polynomial.

But \(q(x)=1/(4\cosh^2(x/2))\) has double poles at every \(x_0=(2k+1)\pi i\). Put
\[
D=\max_j(2j+\deg P_j).
\]
The coefficient of the pole of order \(D+2\) at \(x_0\) is a common nonzero constant times
\[
\sum_{2j+\deg P_j=D}
\operatorname{lead}(P_j)(x_0/2)^{\deg P_j}.
\]
The powers in this polynomial in \(x_0\) are distinct. It cannot vanish at infinitely many poles unless every leading coefficient in the sum vanishes. This contradicts the definition of \(D\).

The independence is proved.

### Step 4. Contradiction

Let \(r_0\) be the smallest index with nonzero coefficient in \(c(s^2)\).

Divide the normalized \(2n\)-derivative identity from (37) by \(b_n\). By (39), the coefficient of the shift \(q^{(2(n+1-r_0))}(0)\) on the left grows quadratically in \(n\). On the right, every shift has a bounded coefficient, since it is a fixed linear combination of \(b_{n-r}/b_n\).

The independence just proved precludes this identity. This is the contradiction. \(\square\)

Thus the factors \(\tau^2,\tau^4\) in (8), or equivalently the shifted chi laws in (10), are mathematically substantive.

If completely arbitrary functions of \(\sigma\) are permitted as coefficients, the fixed-law requirement loses its content, since one can always multiply the constant monomial moment by the unknown answer itself.

---

# 6. Block layout with a shared chain

**PROVED**, under the natural interpretation that the conditional logit covariance is \(\sigma^2 C_{\rm block}\).

Let there be \(b\) groups, and let \(g(i)\) denote the group of slot \(i\). The layout covariance retains \(C_{ij}\) precisely when \(g(i)=g(j)\).

There is a useful exact reduction that preserves dependence between blocks. In particular, it does not replace the shared chain by independent chains.

## 6.1. Conditional representation

As in Section 4, write \(w=w_1\) and
\[
S=HH^\top,\qquad
H=\frac{X_2\cdots X_K}{\sqrt{w_2\cdots w_K}}.
\]
For \(K=1\), use \(S=I_w\).

Let \(x_i\) be the independent standard Gaussian rows of \(X_1\). Given \(S\), introduce \(b\) independent vectors
\[
v_d\sim N(0,S),\qquad 1\le d\le b.
\]
Then the desired joint law is realized by
\[
C^{\rm block}_{ij}
=\frac{\mathbf1_{\{g(i)=g(j)\}}}{w}x_i^\top Sx_j,
\qquad
z_i=c\,x_i^\top v_{g(i)},\qquad
c=\frac{\sigma}{\sqrt w}.
\tag{40}
\]

Conditional on the chain, different groups here use independent output Gaussians. The matrix \(S\) remains shared.

Introduce two further, conditionally independent vectors \(v_e,v_f\sim N(0,S)\), and form the \((b+2)\times(b+2)\) matrix
\[
Q_{uv}=v_u^\top v_v.
\]

## 6.2. An explicit polynomial contraction

For each ordered quadruple of slots \((i,j,k,l)\) satisfying
\[
g(i)=g(j)=d,\qquad g(k)=g(l)=a,
\]
put
\[
(r_1,r_2,r_3,r_4)=(i,j,k,l),\qquad
\delta_{st}=\mathbf1_{\{r_s=r_t\}},\qquad
\partial_s=\mathcal D_{r_s}.
\]

Define the operator
\[
\begin{aligned}
\mathcal L_{ijkl}
={}&\delta_{12}\delta_{34}Q_{ee}Q_{ff}
+(\delta_{13}\delta_{24}+\delta_{14}\delta_{23})Q_{ef}^2\\
&+c^2\bigg[
 \delta_{12}Q_{ee}Q_{af}^{\,2}\partial_3\partial_4
+\delta_{34}Q_{ee}Q_{df}^{\,2}\partial_1\partial_2\\
&\qquad\quad+
 Q_{de}Q_{ef}Q_{fd}
 \sum_{\substack{s\in\{1,2\}\\t\in\{3,4\}}}
 \delta_{st}\prod_{u\notin\{s,t\}}\partial_u
 \bigg]\\
&+c^4Q_{de}^{\,2}Q_{af}^{\,2}
        \partial_1\partial_2\partial_3\partial_4.
\end{aligned}
\tag{41}
\]

The answer is
\[
\boxed{
E_{\rm block}
=\frac1{w^2}\mathbb E_Q
\sum_{\substack{i,j,k,l\\g(i)=g(j),\ g(k)=g(l)}}
\mathbb E_{z\mid Q}
\left[\mathcal L_{ijkl}(J_{jk}J_{li})\right],
}
\tag{42}
\]
where the inner logits are independent, with
\[
z_i\mid Q\sim N(0,c^2Q_{g(i),g(i)}).
\tag{43}
\]

The operator acts on the softmax polynomial before the inner expectation is taken.

**Proof.** Expand the target as a sum of terms
\[
w^{-2}(x_i^\top Sx_j)(x_k^\top Sx_l)J_{jk}J_{li}
\]
with the group restrictions shown in (42).

Apply fourth-order Gaussian integration by parts to the four row-coordinate factors. A derivative with respect to coordinate \(u\) of \(x_i\) contributes \(c(v_{g(i)})_u\mathcal D_i\).

The three double pairings produce the coefficients
\[
\delta_{12}\delta_{34}(\operatorname{tr}S)^2,\qquad
(\delta_{13}\delta_{24}+\delta_{14}\delta_{23})
\operatorname{tr}S^2.
\]

The two internal single pairings produce
\(\operatorname{tr}S\,v_a^\top Sv_a\) and
\(\operatorname{tr}S\,v_d^\top Sv_d\).
The four cross pairings produce \(v_d^\top S^2v_d\), since a cross row equality forces the two groups to coincide. The unpaired term produces
\((v_d^\top Sv_d)(v_a^\top Sv_a)\).

Conditional expectation over the two auxiliary vectors implements precisely the substitutions
\[
\begin{array}{c|c}
\text{Coefficient}&\text{Auxiliary representation}\\ \hline
(\operatorname{tr}S)^2&Q_{ee}Q_{ff}\\
\operatorname{tr}S^2&Q_{ef}^2\\
\operatorname{tr}S\,v_a^\top Sv_a&Q_{ee}Q_{af}^2\\
v_d^\top S^2v_d&Q_{de}Q_{ef}Q_{fd}\\
(v_d^\top Sv_d)(v_a^\top Sv_a)&Q_{de}^2Q_{af}^2
\end{array}
\]
For example, integrating \(v_e\) and then \(v_f\) in the fourth row gives \(v_d^\top S^2v_d\).

These are all Gaussian pairings, proving (41)–(42). Finally, conditional on the original \(v_d\), the remaining row projections in the differentiated expectation are independent centered Gaussians of variances (43). Their distributions depend only on the displayed diagonal entries of \(Q\). \(\square\)

## 6.3. The small reversed chain

The matrix \(Q\) itself has a particularly simple law:
\[
\boxed{
Q\stackrel d=w_1 C_{\rm rev},
}
\tag{44}
\]
where \(C_{\rm rev}\) is the normalized Gram matrix of a Gaussian chain with \(b+2\) initial slots and widths
\[
w_K,w_{K-1},\ldots,w_1.
\]

To verify this, arrange the \(b+2\) underlying independent output Gaussian vectors as columns of a standard Gaussian matrix \(G\). The matrix of projected vectors is \(HG\), so
\[
Q=G^\top H^\top HG.
\]
Reading the product from the left gives the reversed Gaussian chain. Its prescribed normalization has one additional factor \(w_1\), yielding (44).

This reduces the shared-chain dependence to a Bartlett chain whose rank never exceeds \(b+2\), independent of the original number of slots.

## 6.4. Certification for the layout

For each real \(Q\), the Gamma identity (12) remains valid with slot-specific scales
\[
t_i=c\sqrt{Q_{g(i),g(i)}}.
\]
The polynomial prefactors in (41) require a small extension of the earlier certificate. Here are explicit bounds for that extension.

Represent \(C_{\rm rev}=RR^\top\) by the Bartlett factors of the reversed chain. Then \(Q=w_1 RR^\top\). Use independent standard normal vectors \(a_i\) and generate the logits in (43) by
\[
z_i=\sigma R_{g(i),:}a_i.
\]

Every resulting term is of the form
\[
\mathbb E\left[P(\eta)p(z(\eta))^\alpha\right],
\tag{45}
\]
where all coordinates of \(\eta\) are independent normal or chi variables, and \(P,z_i\) are explicit polynomials in those variables.

For a polynomial \(F=\sum_\beta F_\beta\eta^\beta\), define
\[
\|F\|_D=\sum_\beta |F_\beta|D^{|\beta|}.
\]

Truncate every normal coordinate to \([-D,D]\) and every chi coordinate to \([0,D]\). Denote their degrees by \(d_j\), taking \(d_j=1\) for a normal coordinate. A bound for the discarded contribution to (45) is
\[
\boxed{
\sqrt{\mathbb EP^2}
\sqrt{\min\left(1,\ e^{-D^2/4}\sum_j2^{d_j/2}\right)}.
}
\tag{46}
\]

This is Cauchy–Schwarz followed by the chi tail bound. The moment \(\mathbb EP^2\) is computed exactly by finite polynomial expansion, Gaussian moments, and
\[
\mathbb E\chi_d^r=
2^{r/2}\frac{\Gamma((d+r)/2)}{\Gamma(d/2)}.
\]

For coordinate \(j\), set
\[
L_j=\max_i\|\partial_j z_i\|_{D+1},
\qquad
\rho_j=\min(1,1/(2L_j)),
\]
taking \(\rho_j=1\) if \(L_j=0\).

On panels of length at most \(\rho_j\), the same complex-disk proof as in Section 2 bounds the quadrature error by
\[
\boxed{
4\,2^{|\alpha|}\|P\|_{D+1}\sum_j2^{-2N_j}.
}
\tag{47}
\]

The logit bound \(Y=\max_i\|z_i\|_D\) can be used in (15)–(16), multiplying those errors by \(\|P\|_{D+1}\) if the Gamma factorization is used.

Equations (46)–(47) tend to zero by first increasing \(D\) and then the quadrature orders. Hence they give a finite certified enclosure to any prescribed absolute accuracy for the layout as well.

If the intended layout instead uses the same output Gaussian vector for every group, the conditional logit covariance is the original full Gram covariance. Formula (42) adapts by using a single common \(v_d\) for all groups while retaining the restrictions on the two covariance factors.

---

# 7. Exact checks that would falsify the formulas

The following checks cover degeneracies, normalization, the Stein coefficients, the chain recursion, and the block dependence. Values at \(\sigma=0\) are understood as continuous limits.

## Check 1. A single slot

For every chain and every scale,
\[
\boxed{E_{1,K}(\sigma)=0.}
\]

Indeed \(J=0\). This also forces all of the contracted polynomials in (25) to vanish at \(p_1=1\).

## Check 2. Uniform logits for arbitrary widths

At \(\sigma=0\),
\[
T=\frac{m-1}{m},\qquad U=\frac{m-1}{m^2}.
\]

The exact general formula is
\[
\boxed{
E_{m,K}(0)=
\frac{(m-1)(m+1)}{3m^2}
 \prod_{\ell=1}^K(1+2/w_\ell)
-
\frac{(m-1)(m-2)}{3m^2}
 \prod_{\ell=1}^K(1-1/w_\ell).
}
\tag{48}
\]

To derive it independently, with fixed initial \(J\), an unconditional Gaussian layer updates the expectations of
\((\operatorname{tr}M^2,(\operatorname{tr}M)^2)^\top\) by
\[
\begin{pmatrix}
1+1/w&1/w\\
2/w&1
\end{pmatrix}.
\]
Its eigenvectors are \((1,1)^\top,(1,-2)^\top\) with eigenvalues \(1+2/w,1-1/w\). Decomposing the initial vector gives (48).

Particular values are

| \(m\) | Widths | Exact \(E(0)\) |
|---:|---|---:|
| 2 | \(1\) | \(3/4\) |
| 2 | \(2\) | \(1/2\) |
| 2 | \(1,1\) | \(9/4\) |
| 3 | \(2\) | \(5/9\) |
| 3 | \(2,3\) | \(26/27\) |
| 3 | \(3,2\) | \(26/27\) |

For one factor, (48) reduces to
\[
E_{m,1}(0)=\frac{m-1}{m^2}(1+m/w),
\]
in agreement with (8).

## Check 3. Two-slot polynomial derivatives

For \(m=2\), writing \(x=z_1-z_2\) and \(f=q^2\), direct evaluation of the differentiated polynomials gives
\[
U=T^2=4f(x),\qquad
\mathcal A=\mathcal B=8f''(x),\qquad
\mathcal Q=16f^{(4)}(x).
\]

At equal logits these become
\[
\boxed{
U=T^2=\frac14,\qquad
\mathcal A=\mathcal B=-\frac12,\qquad
\mathcal Q=\frac72.
}
\tag{49}
\]

These test all three coefficient groups in (7).

## Check 4. Two-slot small-scale expansion

Using
\[
q(x)^2=\frac1{16}\left(1-\frac{x^2}{2}
+\frac{7x^4}{48}+O(x^6)\right)
\]
in (31) gives
\[
\boxed{
E_{2,K}(\sigma)
=\frac14\mathbb EY^2
-\frac14\sigma^2\mathbb EY^3
+\frac7{16}\sigma^4\mathbb EY^4
+O(\sigma^6),
}
\tag{50}
\]
where
\[
\mathbb EY^j=
\prod_{\ell=1}^K\prod_{r=0}^{j-1}(1+2r/w_\ell).
\]

In particular,
\[
E_{2,1}(\sigma;2)
=\frac12-\frac32\sigma^2+\frac{21}{2}\sigma^4
+O(\sigma^6),
\]
and
\[
E_{2,2}(\sigma;1,1)
=\frac94-\frac{225}{4}\sigma^2+O(\sigma^4).
\]

## Check 5. An exact nonzero-scale value

A useful stringent test for the quadrature is
\[
\boxed{
m=2,\quad K=1,\quad w=2,\quad \sigma=1
\quad\Longrightarrow\quad
E=\frac{\pi^2}{18}-\frac13
\approx0.2149780223.
}
\tag{51}
\]

Here is an independent evaluation. For \(w=2\), \(Y\) in (31) is an exponential variable of mean one. Weighting its law by \(Y^2\) and normalizing gives a Gamma law of shape three. The resulting Gaussian variance mixture has characteristic function \((1+t^2)^{-3}\), with density
\[
\frac{e^{-|x|}}{16}(x^2+3|x|+3).
\]
The density can be verified by integrating its elementary cosine transform.

Consequently (31) becomes
\[
E=\int_0^1\frac{u^2}{(1+u)^4}
\left((\log u)^2-3\log u+3\right)\,du.
\]
Writing \(A_j=\int_0^1 u^2(1+u)^{-4}(-\log u)^j\,du\), integration by parts gives
\[
A_0=\frac1{24},\qquad
A_1=\frac{\log2-5/8}{3},\qquad
A_2=\frac{\pi^2}{18}-\log2+\frac16.
\]
For \(A_2\), the only nonelementary scalar series needed is
\(\int_0^1-\log u/(1+u)\,du=\sum_{n\ge1}(-1)^{n-1}/n^2=\pi^2/12\).
Combining \(A_2+3A_1+3A_0\) proves (51).

## Check 6. Two-slot large-scale limits

Equation (33) gives, for example,
\[
\boxed{
\begin{aligned}
\lim_{\sigma\to\infty}\sigma E_{2,1}(\sigma;1)
&=\frac{2\sqrt2}{3\pi},\\
\lim_{\sigma\to\infty}\sigma E_{2,1}(\sigma;2)
&=\frac14,\\
\lim_{\sigma\to\infty}\sigma E_{2,2}(\sigma;1,1)
&=\frac8{3\pi^{3/2}}.
\end{aligned}
}
\]

These check the chi powers and the sharp lower comparison in (32).

## Check 7. Two singleton blocks

With two slots in separate singleton blocks and one factor of width \(w\),
\[
C^{\rm block}_{11}+C^{\rm block}_{22}
\sim\frac{\chi_{2w}^2}{w}.
\]
Thus the entire energy, at every scale, equals the ordinary two-slot single-block energy of width \(2w\).

In particular,
\[
\boxed{
E_{\rm block}(m=2,w=1,\sigma=1)
=\frac{\pi^2}{18}-\frac13.
}
\]

For a shared two-factor chain with widths \(1,1\), the zero-scale value instead is
\[
\boxed{E_{\rm block}(0)=\frac32.}
\]
Indeed the relevant normalized squared difference variance is the product of independent \(\chi_2^2/2\) and \(\chi_1^2\) variables, whose second moment is \(2\cdot3=6\).

This last check is particularly sensitive to accidentally discarding the shared-chain dependence.

---

**In summary**, equations (22), (25), and (27) give an exact finite reduction for every single-block chain. Equations (13)–(18) turn it into a certified numerical enclosure. The only necessary correction to the proposed one-factor moment reduction is the use of scale-weighted moments or shifted chi degrees of freedom. The chain length increases the number of scalar mixture terms, while the softmax polynomial degree and the dimension of the matrix recursion stay fixed.
## Referee (2026-12-12, separate Opus referee, numerical checks by MC calibrated against its null)

The K = 1 formula, recursion (22)-(27), block layout (40)-(44) and Section 4 confirmed. Section 2's certificate is
valid but impractical at the engine's sizes (~1e15 operations; coefficient sums up to 9e6 cancel). Not implemented;
the shared-Gram pool stream stays refused (P475 asks for a practical certificate).
