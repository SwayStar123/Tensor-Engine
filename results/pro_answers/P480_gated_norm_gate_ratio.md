# Results

| Part | Verdict | Main result |
|---|---|---|
| 1. Exact copies | **REFUTED as stated. Corrected version PROVED.** | The positive \(e\) breaks exact gate independence. The requested identities hold at \(e=0\). The gate-ratio moments admit certified enclosures. |
| 2. Near-copies | **PROVED** | A second-order expansion with an explicit remainder, retaining the full stream geometry and the finite \(e\). |
| 3. At-mean reading | **PROVED** | The inverse-moment error is generally second order in \(\alpha\). For exact copies, cancellation makes the stream-gradient moment error fourth order. |
| 4. Numerical target | **PROVED** | A degree-10 calculation achieves considerably better than \(10^{-3}\) relative error throughout the specified range, with an absolute bound for exceptionally small signed moments. |
| 5. General gates | **REFUTED in full generality. Restricted version PROVED.** | The constants \(\phi(0),L\) suffice for useful ratio bounds, but do not determine all the requested moments to the stated accuracy. I give an explicit counterexample and a general certification rule. |

The most useful numerical distinction is this one. At \(\alpha=0.01\), for exact copies of unit RMS, the relative error from moving the inverse outside the expectation is approximately \(2.5\times10^{-5}\). The relative error for the diagonal stream-gradient moment is approximately \(4.69\times10^{-10}\). These are substantially different because the numerator and denominator are correlated.

## Assumptions and conventions

I assume \(x\ne0\), \(\kappa<1\), and the conditional Gaussian law in the question. In particular, conditioning on the streams must preserve that law. This last assumption matters if the streams themselves were constructed using the same \(W\).

All gradient moments below average over both \(g\) and \(W\), conditional on the streams, unless stated otherwise.

I use the backward in the question. Thus \(dX_j\) denotes the contribution through the value input of the mix. If one wants the **total** derivative through the gate-generation network as well, there is an additional chain-rule term.

All results below hold for every \(d\ge16\). Most hold for \(d\ge2\).

Write
\[
q_x=\frac{\|x\|^2}{d},\qquad
c=\frac12+\delta,\qquad
\xi_j=\frac{a_j-c}{c}
     =\frac{\tanh(\alpha z_j/2)}{2c},
\qquad \beta=\frac{\alpha}{4c}.
\]

The \(\xi_j\) are independent within a use, symmetric, and satisfy
\[
|\xi_j|\le \beta |z_j|,\qquad |\xi_j|<1.
\]

Define
\[
h=\mathbb E\xi_j^2,\qquad h_4=\mathbb E\xi_j^4,
\qquad h_\rho=\mathbb E[\xi_j\xi'_j].
\]

Useful elementary bounds are
\[
0\le \beta^2-h\le 2\beta^2(\alpha/2)^2,
\qquad
|h_\rho-\beta^2\rho|\le 2\beta^2(\alpha/2)^2.
\tag{1}
\]
They follow from \(|t-\tanh t|\le |t|^3/3\), the Gaussian fourth moment, and Hölder's inequality.

At the requested gate parameters, the moments are

| Quantity | \(\alpha=0.01\) | \(\alpha=0.05\) |
|---|---:|---:|
| \(h\) | \(2.49986500938332\,10^{-5}\) | \(6.24217633445786\,10^{-4}\) |
| \(h_4\) | \(1.87467255178506\,10^{-9}\) | \(1.16700199702863\,10^{-6}\) |

A certification method for these numbers and all the polynomial expectations used below is given in Part 4.

---

# 1. Exact copies

## 1.1 Gate independence and backward — REFUTED for \(e>0\), PROVED for \(e=0\)

Put \(X_j=x\), \(S=\sum_j a_j\), and \(p_j=a_j/S\). Then
\[
v=Sx,\qquad m=S^2q_x.
\]

The exact finite-\(e\) identities are
\[
\boxed{
y=\frac{x}{\sqrt{q_x+e/S^2}},
\qquad
dX_j=p_j\frac{Pg}{\sqrt{q_x+e/S^2}},
\qquad
P=I-\frac{yy^T}{d}.
}
\tag{2}
\]

Moreover,
\[
\boxed{
da_j=\frac{e\langle x,g\rangle}
             {(S^2q_x+e)^{3/2}}.
}
\tag{3}
\]

Indeed, \(Px=e x/(S^2q_x+e)\), which proves (3) by substitution.

**Counterexample to exact independence.** Choose \(q_x=e/(nc)^2\) and any \(\alpha>0\). Then
\[
\frac{\|y\|^2}{d}
=\frac{(S/(nc))^2}{1+(S/(nc))^2}.
\]
This is a strictly increasing function of the nonconstant random variable \(S\). Hence \(y\) depends on the gates.

There is no uniform justification for dropping \(e\) without a lower bound on stream scale.

For fixed nonzero \(x\), however, (3) proves the requested order estimate,
\[
|da_j|
\le
\frac{e\|x\|\|g\|}{(n\delta)^3q_x^{3/2}},
\quad
\mathbb E(da_j)^2
\le \frac{d e^2}{(n\delta)^6q_x^2}.
\tag{4}
\]

The latter bound is intentionally conservative. A much sharper numerical evaluation follows below.

When \(e=0\), positivity of the gates gives exactly
\[
\boxed{
y=\frac{x}{\sqrt{q_x}},\qquad
P=I-\frac{xx^T}{\|x\|^2},\qquad
dX_j=p_j\frac{Pg}{\sqrt{q_x}},\qquad da_j=0.
}
\]

Thus the proposed identities are correct for the homogeneous RMS norm.

## 1.2 Gate-ratio moments — PROVED

Let
\[
\bar\xi=\frac1n\sum_j\xi_j.
\]
We have the exact representation
\[
p_j=\frac{1+\xi_j}{n(1+\bar\xi)}.
\]

Define
\[
D=\mathbb E p_j^2,\qquad
C=\mathbb E p_jp_k\quad(j\ne k),\qquad
R(\rho)=\mathbb E p_jp'_j.
\]

Exchangeability and \(\sum_j p_j=1\) imply
\[
\boxed{
\mathbb E p_j=\frac1n,\qquad
C=\frac{1/n-D}{n-1}.
}
\tag{5}
\]

An exact expression that exposes the small correction to \(1/n^2\) is
\[
D=\frac1{n^2}
\left(1+\mathbb E\frac{(\xi_j-\bar\xi)^2}{(1+\bar\xi)^2}\right).
\tag{6}
\]

For two uses,
\[
\boxed{
R(\rho)=\frac1{n^2}
\left(
1+
\mathbb E
\frac{(\xi_j-\bar\xi)(\xi'_j-\bar\xi')}
{(1+\bar\xi)(1+\bar\xi')}
\right).
}
\tag{7}
\]

The expectation in (7) uses independent Gaussian pairs across gate indices, with correlation \(\rho\) within each pair. This incorporates the shared \(W\).

### Leading formulas with certified errors

The following formulas are useful even without implementing the higher-order calculation:
\[
\begin{aligned}
D&=\frac1{n^2}\left[1+(1-1/n)h+r_D\right],\\
C&=\frac1{n^2}\left[1-h/n-\frac{r_D}{n-1}\right],\\
R(\rho)&=\frac1{n^2}\left[1+(1-1/n)h_\rho+r_\rho\right].
\end{aligned}
\tag{8}
\]

For \(n=4\), uniformly in \(-1\le\rho\le1\),

| Range | \(|r_D|\) | \(|r_\rho|\) |
|---|---:|---:|
| \(\alpha\le0.01\) | \(1.87\,10^{-7}\) | \(3.74\,10^{-7}\) |
| \(\alpha\le0.05\) | \(1.17\,10^{-4}\) | \(2.34\,10^{-4}\) |

These are bounds on the **bracketed** expressions. The proof follows from the coefficient bound in Part 2, with \(p=1\), \(K=1\), and respectively four and eight Gaussian coordinates.

In particular, at \(\alpha=0.01\), the very simple formula
\[
\boxed{
R(\rho)\simeq \frac1{16}\left(1+\frac34\beta^2\rho\right)
}
\tag{9}
\]
has relative error below \(3.8\,10^{-7}\) for every \(\rho\). This uses (1) and (8).

### Higher-accuracy numerical values

Using the certified degree-10 method,

| Moment | \(\alpha=0.01\) |
|---|---:|
| \(D\) | \(0.062501171833693020\) |
| \(C\) | \(0.062499609388768993\) |
| \(R(-1)\) | \(0.062498828180953653\) |
| \(R(0)\) | \(0.062500000000000000\) |
| \(R(0.5)\) | \(0.062500585915015527\) |
| \(R(1)\) | \(0.062501171833693020\) |

The absolute error of each displayed value is below \(10^{-18}\), including decimal rounding.

At the upper end of the requested interval, \(\alpha=0.05\),
\[
D=0.06252927389373,\qquad
C=0.06249024203542,
\]
with absolute errors below \(3\times10^{-14}\).

Two useful exact checks are \(R(0)=1/n^2\) and \(R(1)=D\).

## 1.3 Exact-copy backward moments

At \(e=0\),
\[
\boxed{
\mathbb E\|dX_j\|^2=\frac{d-1}{q_x}D,\qquad
\mathbb E\langle dX_j,dX_k\rangle=\frac{d-1}{q_x}C.
}
\tag{10}
\]

This uses \(\mathbb E\|Pg\|^2=\operatorname{tr}P=d-1\).

For finite \(e\), all gate-gradient covariances coincide,
\[
\boxed{
\mathbb E[da_jda_k]
=dq_xe^2\,\mathbb E(S^2q_x+e)^{-3}.
}
\tag{11}
\]

For \(d=64,\ q_x=1,\ \alpha=0.01\), retaining \(e\),

| Quantity | Value |
|---|---:|
| \(\mathbb E\|dX_j\|^2\) | \(3.93757382552266\) |
| \(\mathbb E\langle dX_j,dX_k\rangle,\ j\ne k\) | \(3.93747539149245\) |
| \(\mathbb E[da_jda_k]\) | \(4.84058\,10^{-32}\) |
| \(\sqrt{\mathbb E(da_j)^2}\) | \(2.20013\,10^{-16}\) |

The inverse moment itself is
\[
\boxed{\mathbb E\frac1{m+e}=0.250003687377616}
\]
at this stream scale.

---

# 2. Near-copies — PROVED

I give an expansion in the gate perturbations that retains the **exact dependence on the streams**. This avoids losing accuracy when first-order or second-order geometric contributions vanish.

## 2.1 Exact reduction after averaging over \(g\)

Use the notation
\[
T=m+e,\qquad \lambda_v=\frac eT,\qquad
P_v=I-\frac{vv^T}{dT}.
\]

The eigenvalues of \(P_v\) are \(1\) on \(v^\perp\) and \(\lambda_v\) along \(v\). Consequently,
\[
\operatorname{tr}P_v^2=d-1+\lambda_v^2.
\]

Write
\[
A_{ik}=\mathbb E\langle dX_i,dX_k\rangle,\qquad
B_{ik}=\mathbb E[da_i da_k].
\]
The diagonal entries are the requested squared norms and variances.

Conditionally on the gates,
\[
\begin{aligned}
\mathbb E_g\langle dX_i,dX_k\rangle
 &=\frac{a_i a_k}{T}(d-1+\lambda_v^2),\\
\mathbb E_g[da_i da_k]
 &=\frac{X_i^TP_v^2X_k}{T}.
\end{aligned}
\tag{12}
\]

For numerical stability, define
\[
(U\wedge V)\cdot(R\wedge S)
=(U\cdot R)(V\cdot S)-(U\cdot S)(V\cdot R).
\]
Only ordinary inner products are needed to evaluate this expression.

Since
\[
P_v^2=I-(1+\lambda_v)\frac{vv^T}{dT},
\]
we have
\[
X_i^TP_v^2X_k
=\lambda_v^2 X_i\cdot X_k+
\frac{1+\lambda_v}{dT}
(X_i\wedge v)\cdot(X_k\wedge v).
\tag{13}
\]

This identity separates the finite-\(e\) radial contribution from the contribution due to stream disagreement.

## 2.2 Quantities to precompute

Define
\[
\begin{gathered}
b=\frac1n\sum_\ell X_\ell,\qquad
q=\frac1n\sum_\ell \xi_\ell X_\ell,\qquad
f=b+q,\\
\tau=\frac{de}{(nc)^2},\qquad
H=\|b\|^2+\tau,\qquad
T_0=\frac{(nc)^2H}{d},\qquad
\lambda=\frac{\tau}{H},\\
s=\frac{2b\cdot q+\|q\|^2}{H}.
\end{gathered}
\tag{14}
\]
Thus \(v=nc f\), \(T=T_0(1+s)\).

Introduce the functional
\[
\mathcal F_p(N)=\mathbb E[N(\xi)(1+s)^{-p}],
\tag{15}
\]
where the numerator \(N\) will be a polynomial of degree at most two.

The necessary numerators are
\[
\begin{aligned}
N_{ik}&=(1+\xi_i)(1+\xi_k),\\
C_{ik}&=X_i\cdot X_k,\\
G_{ik}&=(X_i\wedge f)\cdot(X_k\wedge f).
\end{aligned}
\]

The **exact answers** are
\[
\boxed{
\begin{aligned}
\mathbb E\frac1{m+e}
 &=\frac{\mathcal F_1(1)}{T_0},\\[2mm]
A_{ik}
 &=\frac{c^2}{T_0}
 \left[(d-1)\mathcal F_1(N_{ik})
          +\lambda^2\mathcal F_3(N_{ik})\right],\\[2mm]
B_{ik}
 &=\frac1{T_0}
 \left[
 \lambda^2 C_{ik}\mathcal F_3(1)
 +\frac{\mathcal F_2(G_{ik})+\lambda\mathcal F_3(G_{ik})}{H}
 \right].
\end{aligned}
}
\tag{16}
\]

Equations (12)–(14) prove these formulas directly.

The rest of the calculation evaluates (15) with a certificate.

## 2.3 Explicit leading expansion

Set
\[
t_\ell=\frac{b\cdot X_\ell}{nH},\qquad
V=\frac{\sum_\ell\|X_\ell\|^2}{n^2H},
\qquad U=\sum_\ell t_\ell^2.
\]

For any quadratic numerator, write
\[
N=N_0+\sum_\ell N_\ell\xi_\ell+
             \sum_{\ell,r}N_{\ell r}\xi_\ell\xi_r.
\]

Then the second-order polynomial expectation is
\[
\boxed{
\mathcal F_p^{[2]}(N)
=N_0+h\left[
\sum_\ell N_{\ell\ell}
-2p\sum_\ell t_\ell N_\ell
+\bigl(2p(p+1)U-pV\bigr)N_0
\right].
}
\tag{17}
\]

To prove this, insert
\[
s=L_1+Q_2,\qquad
L_1=2\sum_\ell t_\ell\xi_\ell,\qquad Q_2=\|q\|^2/H
\]
into
\[
(1+s)^{-p}
=1-pL_1-pQ_2+\frac{p(p+1)}2L_1^2+\text{higher degrees}.
\]
Independence and symmetry give
\[
\mathbb E Q_2=hV,\qquad
\mathbb E L_1^2=4hU.
\]
Multiplication by \(N\) proves (17).

Since \(h=\beta^2+O(\alpha^4)\), this is also a second-order expansion in \(\alpha\). Retaining \(h\) is more accurate.

### Stream-gradient moments

For \(N=N_{ik}\), formula (17) reduces to
\[
\boxed{
\mathcal F_p^{[2]}(N_{ik})
=1+h\left[
\mathbf1_{i=k}-2p(t_i+t_k)+2p(p+1)U-pV
\right].
}
\tag{18}
\]

Use \(p=1,3\) in (16).

In particular, at \(e=0\),
\[
\boxed{
A_{ik}^{[2]}
=\frac{d(d-1)}{n^2\|b\|^2}
\left\{1+h\left[
\mathbf1_{i=k}-2(t_i+t_k)+4U-V
\right]\right\}.
}
\tag{19}
\]

When all streams coincide, \(t_i=1/n,\ U=V=1/n\), recovering (8) and (10).

### Gate-gradient moments

For the quadratic numerator \(G_{ik}\), precompute
\[
J_i=X_i\wedge b,\qquad
J_{i\ell}=\frac{X_i\wedge X_\ell}{n}.
\]

Then the coefficients needed in (17) are
\[
\begin{aligned}
G_0&=J_i\cdot J_k,\\
G_\ell&=J_{i\ell}\cdot J_k+J_i\cdot J_{k\ell},\\
G_{\ell\ell}&=J_{i\ell}\cdot J_{k\ell}.
\end{aligned}
\tag{20}
\]

Together, (16), (17), and (20) are an explicit expansion for every \(B_{ik}\), including the contributions of order \(\kappa^2\alpha^2\).

For clarity, at \(e=0\) put \(P_b=I-bb^T/\|b\|^2\). Then
\[
\boxed{
\begin{aligned}
B_{ik}^{[2]}
=\frac{d}{(nc)^2\|b\|^4}
\bigg\{G_0+h\bigg[
&\sum_\ell G_{\ell\ell}
-4\sum_\ell t_\ell G_\ell\\
&+(12U-2V)G_0
\bigg]\bigg\}.
\end{aligned}
}
\tag{21}
\]

The leading geometric term is particularly simple:
\[
\boxed{
B_{ik}^{[0]}
=\frac{d}{(nc)^2\|b\|^2}
\langle P_b(u_i-\bar u),P_b(u_k-\bar u)\rangle,
\qquad
\bar u=\frac1n\sum_j u_j .
}
\tag{22}
\]

At finite \(e\) the corresponding exact zero-gate-variation term is
\[
B_{ik}^{[0]}
=\frac1{T_0}\left[
\lambda^2 C_{ik}
+(1-\lambda^2)
\langle P_b(u_i-\bar u),P_b(u_k-\bar u)\rangle
\right].
\tag{23}
\]

This follows because \(P_bX_i=P_b(u_i-\bar u)\).

In particular:

* The leading disagreement contribution to \(B_{ik}\) is quadratic in \(\kappa\).
* Its first gate-distribution correction is generally of order \(\kappa^2\alpha^2\).
* Parallel stream perturbations give zero disagreement contribution.
* A particular \(B_{ii}\) can start at order \(\kappa^2\alpha^2\) even when some other \(B_{kk}\) starts at order \(\kappa^2\).

An approximation retaining only (22) will miss that last case.

The expressions above retain all powers of \(\kappa\) in the coefficients. For the joint leading-order interpretation, one can replace \(P_b\) by \(P_x\) in the inner product of (22) with absolute error at most \(4\kappa^3\|x\|^2\) in that inner product. Indeed,
\[
\|P_b-P_x\|_{\rm op}
=\sin\angle(b,x)\le\kappa,\qquad
\|u_i-\bar u\|\le2\kappa\|x\|.
\]

## 2.4 Explicit remainder for the entire requested range

The following bound supports both the second-order expansion and a higher-accuracy implementation.

Define
\[
K=\frac{1+\kappa}{1-\kappa},\qquad
M=\max_\ell|\xi_\ell|,\qquad
R_i=\frac1n\sum_\ell\|X_i\wedge X_\ell\|.
\]

For the three types of numerators \(1,N_{ik},G_{ik}\), use numerator scales
\[
L_N=1,\quad 1,\quad R_iR_k,
\]
respectively.

For even \(N_{\rm deg}\), let
\[
\mathcal F_p^{[N_{\rm deg}]}(N)
=
\mathbb E\left[
\operatorname{trunc}_{\le N_{\rm deg}}
\left\{
N\sum_{r=0}^{N_{\rm deg}}
(-1)^r {p+r-1\choose r}s^r
\right\}
\right].
\tag{24}
\]

Truncation is by total degree in the \(\xi\)'s.

Here and below, use \(J=N_{\rm deg}\) for brevity. Define
\[
\begin{aligned}
c_{p,j}
&=[t^j]\frac{(1+t)^2}{(1-t)^{2p}},\\
D_{p,J}
&=\sum_{\substack{j\ge J+2\\j\ {\rm even}}}
 c_{p,j}\,2^{-(j-J-2)}.
\end{aligned}
\tag{25}
\]

These constants require only elementary arithmetic. For example, \(D_{3,2}=1000.175583\) and \(D_{3,10}=33348.949246\), rounded upwards.

Let \(m_z\) denote the number of Gaussian coordinates, ordinarily \(n\), and define
\[
P_*=
m_z\operatorname{erfc}\left(\frac1{2\sqrt2 K\beta}\right).
\]

At \(\beta=0\), all errors below are zero. Otherwise set
\[
\boxed{
\begin{aligned}
E_{p,J}={}&
D_{p,J}\,m_z(J+1)!!(K\beta)^{J+2}\\
&+P_*\left[
4(Kc/\delta)^{2p}
+\sum_{\substack{0\le j\le J\\j\ {\rm even}}}c_{p,j}K^j
\right].
\end{aligned}
}
\tag{26}
\]

Then
\[
\boxed{
|\mathcal F_p(N)-\mathcal F_p^{[J]}(N)|
\le L_N E_{p,J}.
}
\tag{27}
\]

### Proof of the remainder

First,
\[
\frac{\|q\|}{\sqrt H}
\le\frac{\max_\ell\|X_\ell\|}{\|b\|}M
\le KM.
\]

Introduce an auxiliary scalar \(t\) multiplying all the \(\xi_\ell\). The denominator becomes
\[
1+2t\frac{b\cdot q}{H}+t^2\frac{\|q\|^2}{H}.
\]

It factors as \((1-tw)(1-t\bar w)\), with
\[
|w|=\|q\|/\sqrt H.
\]
The factors can coincide. The discriminant is nonpositive by Cauchy–Schwarz and \(H\ge\|b\|^2\).

The coefficient of degree \(j\) in the inverse \(p\)-th power therefore has absolute value bounded by
\[
{2p+j-1\choose j}(KM)^j.
\]

For \(N_{ik}\), the numerator polynomial is bounded coefficientwise by \((1+tM)^2\).

For \(G_{ik}\), use
\[
\|X_i\wedge b\|\le R_i,\qquad
\|X_i\wedge q\|\le MR_i.
\]
This gives the same coefficientwise bound, multiplied by \(R_iR_k\).

Thus the full degree-\(j\) coefficient is bounded by \(L_N c_{p,j}(KM)^j\).

On the event \(KM\le1/2\), symmetry eliminates odd degrees after expectation. Summing the remaining tail gives the first term of (26), since
\[
\mathbb E M^{J+2}
\le m_z\beta^{J+2}(J+1)!!.
\]

On the complement, the Gaussian union bound gives \(P_*\). The component of \(f\) in the \(x\) direction is at least
\[
(1-\kappa)\|x\|\delta/c.
\]
Consequently \(1+s\ge(\delta/(Kc))^2\). Bounding both the actual rational expression and its even truncated polynomial proves the second term of (26).

The two-use ratio has two linear denominators, each bounded coefficientwise by a geometric series. Their product has the same bound as \(p=1\) in (25), with \(K=1,\ m_z=2n\). This completes the proof of the errors used in Part 1.

### Numerical remainder constants

For \(n=4\), the following are outward-rounded upper bounds, including the Gaussian tail in (26).

| Range | Degree | \(E_{1,J}\) | \(E_{3,J}\) |
|---|---:|---:|---:|
| \(\kappa\le0.1,\ \alpha\le0.05\) | 2 | \(2.61\,10^{-4}\) | \(1.047\,10^{-2}\) |
| Same | 10 | \(1.87\,10^{-12}\) | \(9.20\,10^{-10}\) |
| \(\kappa\le0.05,\ \alpha\le0.01\) | 2 | \(2.79\,10^{-7}\) | \(1.12\,10^{-5}\) |
| Same | 10 | \(2.28\,10^{-21}\) | \(1.13\,10^{-18}\) |

One can use \(E_{2,J}\le E_{3,J}\).

For example, even at \(\kappa=0.1,\alpha=0.05\), the probability term satisfies \(P_*<1.4\times10^{-59}\). Its contribution for \(p=3\) is below \(3\times10^{-24}\), despite the conservative power of \(c/\delta\).

### Remainders for the actual requested quantities

Define
\[
S_A=\frac{c^2}{T_0}(d-1+\lambda^2),
\qquad
S_{B,ik}
=\frac1{T_0}\left[
\lambda^2|C_{ik}|+
\frac{1+\lambda}{H}R_iR_k
\right].
\tag{28}
\]

Using (16) and (27) gives
\[
\boxed{
\begin{aligned}
|A_{ik}-A_{ik}^{[J]}|&\le S_A E_{3,J},\\
|B_{ik}-B_{ik}^{[J]}|&\le S_{B,ik} E_{3,J},\\
\left|\mathbb E T^{-1}-(T^{-1})^{[J]}\right|
&\le T_0^{-1}E_{1,J}.
\end{aligned}
}
\tag{29}
\]

The following stream-independent upper bound makes the \(\kappa\) dependence explicit:
\[
\boxed{
S_{B,ik}
\le\frac{dK^2}{(nc)^2}
\left[\lambda^2+\frac{4\kappa^2}{(1-\kappa)^2}\right].
}
\tag{30}
\]

To prove it, observe that
\[
\|X_i\wedge X_\ell\|
=\|X_i\wedge(X_\ell-X_i)\|
\le 2\kappa \|X_i\|\|x\|
\]
and \((1+\lambda)/H\le1/\|b\|^2\).

In particular, for \(d=64,\kappa\le0.05\),
\[
S_{B,ik}\le19.55\lambda^2+86.64\kappa^2.
\tag{31}
\]

This finishes the requested expansion with explicit remainders.

---

# 3. What the at-mean reading gets wrong — PROVED

There are several distinct mean substitutions. It is important to separate them.

## 3.1 Exact Jensen gap

For any positive random variable \(T\), with \(\mu_T=\mathbb ET\),
\[
\boxed{
\mathbb E\frac1T-\frac1{\mu_T}
=\frac{\mathbb E[(T-\mu_T)^2/T]}{\mu_T^2}\ge0.
}
\tag{32}
\]

The identity follows by taking expectations in
\[
\frac1T
=\frac1{\mu_T}-\frac{T-\mu_T}{\mu_T^2}
+\frac{(T-\mu_T)^2}{T\mu_T^2}.
\]

With a random numerator \(F\), the corresponding exact gap is
\[
\boxed{
\mathbb E\frac F T-\frac{\mathbb EF}{\mu_T}
=
\frac{\mathbb E[F(T-\mu_T)^2/T]
-\operatorname{Cov}(F,T)}
{\mu_T^2}.
}
\tag{33}
\]

The covariance term can reverse the sign or cancel the leading Jensen correction.

For the present streams, the mean is exactly
\[
\boxed{
\mathbb ET=T_0(1+hV).
}
\tag{34}
\]

Thus the inverse gap has the leading expansion
\[
\boxed{
\mathbb E\frac1T-\frac1{\mathbb ET}
=\frac1{T_0}
\left[4hU-\frac{(hV)^2}{1+hV}+r\right],
\quad |r|\le E_{1,2}.
}
\tag{35}
\]

This formula retains the finite \(e\).

More generally, for any numerator in Part 2 and any \(p=1,2,3\), its exact normalized at-mean gap is
\[
\boxed{
\Delta_p(N)
=\mathcal F_p(N)
-\frac{N_0+h\sum_\ell N_{\ell\ell}}{(1+hV)^p}.
}
\tag{36}
\]

Equations (24)–(27) evaluate this gap to arbitrary requested practical precision. Its leading term is
\[
\Delta_p(N)
=h\left[
2p(p+1)U N_0-2p\sum_\ell t_\ell N_\ell
\right]+O(\alpha^4).
\tag{37}
\]

An explicit remainder for (37) is obtained by subtracting its right-hand leading term from
\[
\mathcal F_p^{[2]}(N)
-\frac{N_0+h\sum_\ell N_{\ell\ell}}{(1+hV)^p}
\]
and adding an interval of radius \(L_NE_{p,2}\).

For completeness, there is also an exact globally convergent series for these gaps. Take
\[
T_+=e+n^2(1+\delta)^2(1+\kappa)^2 q_x.
\]
Then
\[
\mathbb E\frac{F}{T^p}
-\frac{\mathbb EF}{(\mathbb ET)^p}
=
\frac1{T_+^p}\sum_{j=1}^\infty {p+j-1\choose j}
\left[
\mathbb E F(1-T/T_+)^j
-\mathbb EF(1-\mathbb ET/T_+)^j
\right].
\tag{38}
\]
Every term involves polynomial gate moments. Uniform convergence follows from the positive lower bound on \(T\). Formula (24) is much faster numerically.

## 3.2 Stream gradients

At \(e=0\), the at-mean approximation for stream gradients is
\[
A^{\rm mean}_{ik}=(d-1)\frac{\mathbb E[a_i a_k]}{\mathbb Em}.
\]

Its normalized second-order error from (37) is
\[
\boxed{
\Delta_1(N_{ik})=h[4U-2(t_i+t_k)]+O(\alpha^4).
}
\tag{39}
\]

This is generally nonzero for near-copies. Different streams can have errors of opposite signs.

For exact copies \(U=t_i=t_k=1/n\), so the entire second-order error cancels.

### Exact-copy fourth-order gap

For \(e=0\), the at-mean predictions for the two ratios in Part 1 are
\[
D_{\rm mean}=\frac{1+h}{n^2(1+h/n)},\qquad
C_{\rm mean}=\frac1{n^2(1+h/n)}.
\]

Expansion through fourth order gives
\[
\boxed{
\begin{aligned}
D-D_{\rm mean}
={}&\frac1{n^2}\left[
\frac{3(n-1)}{n^3}\bigl(h_4+(n-3)h^2\bigr)
+\frac{n-1}{n^2}h^2
\right]+O(\alpha^6)\\
={}&\frac{4(n-1)}{n^4}\beta^4+O(\alpha^6),\\
C-C_{\rm mean}
={}&-\frac{D-D_{\rm mean}}{n-1}.
\end{aligned}
}
\tag{40}
\]

To verify the fourth-order coefficient, the degree-four part of \(n^2D\) has expectation
\[
5\mathbb E\bar\xi^4
-8\mathbb E\xi_j\bar\xi^3
+3\mathbb E\xi_j^2\bar\xi^2.
\]
Exchangeability gives \(\mathbb E\xi_j\bar\xi^3=\mathbb E\bar\xi^4\), and independence gives
\[
\mathbb E\bar\xi^4=\frac{h_4+3(n-1)h^2}{n^3},\qquad
\mathbb E\xi_j^2\bar\xi^2
=\frac{h_4+(n-1)h^2}{n^2}.
\]
Substitution proves (40).

Here are numerical results for \(n=4,\alpha=0.01,\ q_x=1\). The difference shown is actual minus at-mean.

| Quantity | Actual | At mean | Difference |
|---|---:|---:|---:|
| \(\mathbb E T^{-1}\) | \(0.250003687377616\) | \(0.249997437603383\) | \(+6.24977423\,10^{-6}\) |
| \(D\) | \(0.0625011718336930\) | \(0.0625011718043998\) | \(+2.92932536\,10^{-11}\) |
| \(C\) | \(0.0624996093887690\) | \(0.0624996093985334\) | \(-9.76441787\,10^{-12}\) |

The corresponding relative errors in magnitude are approximately
\[
2.4999\,10^{-5},\qquad
4.6868\,10^{-10},\qquad
1.5623\,10^{-10}.
\]

For the two-use moment, freezing both RMS denominators at their second moments gives
\[
R_{\rm mean}(\rho)=\frac{1+h_\rho}{n^2(1+h/n)}
\]
in the homogeneous case. Its leading error is
\[
R(\rho)-R_{\rm mean}(\rho)
=\frac{h-h_\rho}{n^3}+O(\alpha^4).
\]
For instance, at \(\rho=0\), the actual answer is exactly \(1/16\), while the at-mean answer is \(0.0624996093985334\).

## 3.3 Gate gradients

The expression \(\mathbb E a_j^2/\mathbb Em\) alone does not specify an approximation to \(B_{ik}\). The projection must also be handled.

If the engine freezes the scalar inverse powers **after** the cancellation in (13), then its gate-gradient error is exactly
\[
\boxed{
B_{ik}-B_{ik}^{\rm mean}
=\frac1{T_0}
\left[
\lambda^2 C_{ik}\Delta_3(1)
+\frac{\Delta_2(G_{ik})+\lambda\Delta_3(G_{ik})}{H}
\right].
}
\tag{41}
\]

There is a much more serious failure if it freezes the denominator inside the projection itself, using
\[
\widetilde P=I-\frac{vv^T}{d\,\mathbb ET}.
\]

For exact copies this predicts
\[
\boxed{
\widetilde B_{ik}
=\frac{dq_x}{(\mathbb ET)^3}
\left[\operatorname{Var}(m)+e^2\right].
}
\tag{42}
\]

Indeed, the radial eigenvalue of \(\widetilde P\) is \(1-m/\mathbb ET\).

For \(d=64,\alpha=0.01,q_x=1\), the exact variance here follows from
\[
\frac{\operatorname{Var}(m)}{(nc)^4 q_x^2}
=\frac{4h}{n}+\frac{h_4+3(n-1)h^2}{n^3}-\frac{h^2}{n^2}.
\]

The resulting numbers are
\[
\begin{aligned}
\mathbb E(da_j)^2&\approx4.84058\,10^{-32},\\
\widetilde B_{jj}&\approx3.99971\,10^{-4}.
\end{aligned}
\]

That substitution creates a spurious gate gradient even for exact copies.

**Implementation consequence.** Preserve the radial cancellation in (13) before approximating any remaining inverse moments.

---

# 4. Numerical target — PROVED

## 4.1 A directly implementable certified evaluator

For the target parameters, use degree \(J=10\) in (24).

The following pseudocode uses ordinary multivariate polynomial arithmetic.

```python
# Polynomial variables xi[0], ..., xi[n-1]
# Discard terms of total degree above J after each operation.

q = sum(xi[l] * X[l] for l in range(n)) / n
s = (2 * dot(b, q) + dot(q, q)) / H

def F(p, numerator, J=10):
    power = 1
    poly = 0

    for r in range(J + 1):
        coeff = (-1)**r * binom(p + r - 1, r)
        poly += coeff * truncate(numerator * power, J)
        power = truncate(power * s, J)

    result = 0
    for exponent, coefficient in poly.items():
        if all(k % 2 == 0 for k in exponent):
            result += coefficient * prod(
                gate_moment[k] for k in exponent
            )

    return result
```

Use \(F\) in (16). The interval radii are given by (29).

For two uses, construct the polynomial
\[
\operatorname{trunc}_{\le10}
\left[
\frac{(1+\xi_j)(1+\xi'_j)}{n^2}
\sum_{a=0}^{10}(-\bar\xi)^a
\sum_{b=0}^{10}(-\bar\xi')^b
\right].
\tag{43}
\]
Replace each monomial by
\[
\mathbb E\prod_{\ell=1}^n\xi_\ell^{r_\ell}
                         (\xi'_\ell)^{s_\ell}
=
\prod_{\ell=1}^n M_{r_\ell,s_\ell}(\rho),
\]
where
\[
M_{r,s}(\rho)=\mathbb E[\xi(Z)^r\xi(Z')^s].
\]

For \(n=4\), a single-use polynomial of total degree at most 10 has only
\[
{14\choose4}=1001
\]
possible monomials before parity pruning. The Gram matrix of the streams suffices for all calculations. None of this requires an integration over dimension \(d\).

## 4.2 Certifying the univariate and two-use moments

Here is one way to avoid relying on an unverified Gaussian quadrature tolerance.

Let \(D_T=140\). Generate integers
\[
d_{j,k}=\left.\frac{d^k}{dt^k}\tanh^j(t)\right|_{t=0}
\]
using
\[
d_{j,0}=\mathbf1_{j=0},\qquad
d_{j,k+1}=j(d_{j-1,k}-d_{j+1,k}).
\tag{44}
\]
Compute the triangular array far enough that \(j+k\le150\) is available.

Form the polynomial
\[
P_j(Z)=\frac1{(2c)^j}
\sum_{k=0}^{140}
\frac{d_{j,k}}{k!}(\alpha Z/2)^k,
\qquad 0\le j\le10.
\]

The certified univariate moments follow by replacing \(Z^{2r}\) by \((2r-1)!!\) and odd powers by zero.

For the correlated moments, define the Hermite coefficients
\[
b_{j,\ell}
=\sum_{\substack{k\ge\ell\\k-\ell\ {\rm even}}}^{140}
[Z^k]P_j(Z)
{k\choose\ell}(k-\ell-1)!!.
\]

Then
\[
\boxed{
M_{r,s}(\rho)
\simeq
\sum_{\ell=0}^{140}
\ell!\,b_{r,\ell}b_{s,\ell}\rho^\ell.
}
\tag{45}
\]

The identity used here is
\[
\mathbb E[\operatorname{He}_j(Z)\operatorname{He}_k(Z')]
=\mathbf1_{j=k}j!\rho^j,
\]
which follows immediately by comparing coefficients in
\[
\mathbb E e^{tZ-t^2/2}e^{uZ'-u^2/2}=e^{\rho tu}.
\]

### Error proof for the moment calculation

On the complex unit disk, \(|\tanh z|\le2\). For example,
\[
|\tanh(x+iy)|^2
=\frac{\sinh^2x+\sin^2y}{\sinh^2x+\cos^2y}
\le \max(1,\tan^2 1)<4.
\]

Cauchy's coefficient bound therefore bounds every Taylor coefficient of \(\tanh^j(t)/(2c)^j\) by \(2^j\).

For \(|Z|\le20,\ \alpha\le0.05\), we have \(|\alpha Z/2|\le1/2\), so the pointwise polynomial error is at most
\[
2^{10}2^{-140}<7.35\times10^{-40}.
\]

On the complement, use
\[
|P_j(Z)|
\le141\,2^{10}\max(1,(0.025|Z|)^{140}).
\]
The Gaussian tail probability and the 280th Gaussian moment then give
\[
\|\xi^j-P_j\|_2<3\times10^{-39}.
\]
For example,
\[
0.025^{140}\sqrt{279!!}<4.87\times10^{-84}.
\]

Cauchy–Schwarz now bounds the error of every moment in (45) by \(10^{-38}\), uniformly over \(\rho\).

For the geometry range here, an upper bound on the sum of absolute polynomial coefficients in (24), divided by \(L_N\), is
\[
4\sum_{r=0}^{10}{r+2\choose2}(2K+K^2)^r
<3.01\times10^8.
\]
Thus the induced moment-calculation error is below \(10^{-28} L_N\).

I used outward-rounded interval arithmetic with 55 decimal digits for the numerical polynomial evaluations. A production implementation can use lower precision, provided its interval radius or separately proved rounding bound is added to (29).

## 4.3 Uniform relative-error guarantee

For \(\alpha=0.01,\ \kappa\le0.05\), reserve the following total mathematical truncation and gate-moment budget:
\[
\epsilon_*=1.2\times10^{-18}.
\]
Thus
\[
|A-\widehat A|\le\epsilon_* S_A,\qquad
|B-\widehat B|\le\epsilon_* S_B.
\tag{46}
\]

Here the hats denote degree-10 evaluations with sufficiently accurate polynomial arithmetic.

### Positive stream moments

On \(KM\le1/2\), every \(1+\xi_i\ge1/2\) and
\((1+s)^{-p}\ge(3/2)^{-6}\) for \(p\le3\).

Hence every \(A_{ik}\), including the off-diagonal entries, satisfies
\[
A_{ik}\ge S_A\frac{1-P_*}{4(3/2)^6}.
\]

Together with (46), this proves a relative error below
\[
\boxed{6\times10^{-17}}
\]
before any additional implementation rounding error.

The same argument bounds the ratio moments, and the inverse moment has an even smaller truncation error.

### Gate-gradient variances

Put \(J_i=X_i\wedge b\), as in Part 2.

Independence gives
\[
\mathbb E\|X_i\wedge f\|^2
=\|J_i\|^2+h\sum_\ell\|J_{i\ell}\|^2
\ge \frac hnR_i^2.
\]

Removing the exceptional event costs at most \(4P_*R_i^2\). The radial contribution is positive as well.

Thus every nonzero diagonal \(B_{ii}\) satisfies
\[
B_{ii}\ge
(3/2)^{-6}
\min(1-P_*,h/n-4P_*)S_{B,ii}.
\]

At the target parameters this yields relative error below
\[
\boxed{2.3\times10^{-12}}.
\]

This includes the case where the entire leading geometric term in (22) vanishes.

### Signed gate-gradient covariances

A relative error requirement at an exact zero is undefined. Also, signed \(B_{ik}\) can undergo cancellation.

Use the following certified decision rule. Let \(r_{ik}\) be the computed absolute error radius, including arithmetic uncertainty.

* If \(|\widehat B_{ik}|>1002r_{ik}\), return the estimate with relative error below \(10^{-3}\).
* Otherwise return the enclosure
  \[
  |B_{ik}|\le1003r_{ik}.
  \]

For the mathematical error in (46), the second case implies
\[
|B_{ik}|\le 2.36\times10^{-14}\lambda^2
                   +1.05\times10^{-13}\kappa^2.
\tag{47}
\]

There is a stronger bound that removes the radial term. To see this, write \(S_B=a+w\), where
\[
a=\lambda^2|C_{ik}|/T_0,\qquad
w=(1+\lambda)R_iR_k/(HT_0).
\]
Here \(C_{ik}>0\) for the specified \(\kappa\).

The degree-two coefficient bound from (25) gives
\[
|B_{ik}-B_{ik}^{[0]}|
\le (34n(K\beta)^2+E_{3,2})S_B
<0.005S_B.
\]

In the second case of the decision rule,
\[
a\le w+0.006S_B,\quad\text{hence}\quad S_B<2.013w.
\]
By (31), \(w\le86.64\kappa^2\).

Consequently the signed moments for which relative certification is unnecessary satisfy
\[
\boxed{
|B_{ik}|<2.11\times10^{-13}\kappa^2
\le 2.12\times10^{-9}\kappa^2\alpha^2
\quad(\alpha=0.01).
}
\tag{48}
\]

At \(\kappa=0.05\), this is below \(5.3\times10^{-16}\).

This meets the question's absolute-error exception for small quantities.

## 4.4 Numerical examples that test the geometry

Because \(\kappa\) alone does not determine the stream geometry, there cannot be a single numerical answer for Part 2. Here are two explicit cases.

Take \(d=64,\ x=8e_1,\ \alpha=0.01,\ \kappa=0.05\).

### Example A: perpendicular disagreement

Let
\[
u_1=0.4e_2,\qquad u_2=-0.4e_2,\qquad u_3=u_4=0.
\]

Then \(b=x\). The following values include the specified finite \(e\).

| Quantity | Degree-2 expansion | Certified degree-10 value |
|---|---:|---:|
| \(\mathbb E T^{-1}\) | \(0.250003685278132\) | \(0.250003685424482\) |
| \(A_{11}\) | \(3.93757379337850\) | \(3.93757379476068\) |
| \(A_{12}\) | \(3.93747536119376\) | \(3.93747536073277\) |
| \(B_{11}\) | \(0.0400007143248\) | \(0.0400007143560\) |
| \(B_{12}\) | \(-0.0400004643393\) | \(-0.0400004643549\) |
| \(B_{33}\) | \(1.24992750498\,10^{-7}\) | \(1.25000556386\,10^{-7}\) |
| \(B_{13}\) | \(1.24992750498\,10^{-7}\) | \(1.25000556386\,10^{-7}\) |

The displayed precision is limited by decimal rounding.

In this example \(P_bX_3=0\), so the nominal order-\(\kappa^2\) prediction for \(B_{33}\) is zero.

Its leading nonzero term at \(e=0\) is instead
\[
B_{33}^{[2]}=
\frac{2d\kappa^2 h}{n^4c^2}.
\]

This is a concrete reason to keep the gate-dependent disagreement term.

For the at-mean gate-gradient approximation (41), the corresponding values are
\[
\begin{aligned}
B_{11}^{\rm mean}&=0.0399997143828,\\
B_{12}^{\rm mean}&=-0.0399994644004,\\
B_{33}^{\rm mean}&=1.24991186234\,10^{-7}.
\end{aligned}
\]

### Example B: parallel disagreement

Keep the same \(x,\kappa\), but take
\[
u_1=0.05x,\qquad u_2=-0.05x,\qquad u_3=u_4=0.
\]

All disagreement wedge products vanish. Thus all gate-gradient covariances are purely finite-\(e\) effects.

The stream-gradient results are

| Quantity | Certified value | At mean | Actual minus at mean |
|---|---:|---:|---:|
| \(A_{11}\) | \(3.93756899610686\) | \(3.93757379291674\) | \(-4.79681\,10^{-6}\) |
| \(A_{22}\) | \(3.93757883951035\) | \(3.93757379291674\) | \(+5.04659\,10^{-6}\) |
| \(A_{12}\) | \(3.93747548377147\) | \(3.93747536134793\) | \(+1.22424\,10^{-7}\) |

The asymmetric errors in the diagonal entries are predicted by (39).

## 4.5 Independent numerical checks

I checked the formulas against a direct Monte Carlo implementation using the original backward, with independent Gaussian cotangents. The checks used \(10^6\) samples generated in batches, with no files written.

To make the finite-\(e\) terms observable, I used
\[
d=16,\quad \alpha=0.05,\quad \kappa=0.1,\quad
q_x=e/(nc)^2,
\]
with the perpendicular-disagreement geometry of Example A and \(\rho=0.5\).

| Quantity | Formula | Monte Carlo | MC standard error |
|---|---:|---:|---:|
| \(D\) | \(0.062529274\) | \(0.062533701\) | \(2.71\,10^{-6}\) |
| \(C\) | \(0.062490242\) | \(0.062491034\) | \(1.56\,10^{-6}\) |
| \(R(0.5)\) | \(0.062514636\) | \(0.062517623\) | \(2.34\,10^{-6}\) |
| \(e\,\mathbb E T^{-1}\) | \(0.500038809\) | \(0.500027346\) | \(6.25\,10^{-6}\) |
| \(e A_{11}\) | \(1.90700066\) | \(1.90741212\) | \(6.93\,10^{-4}\) |
| \(e A_{12}\) | \(1.90581064\) | \(1.90610120\) | \(6.89\,10^{-4}\) |
| \(B_{11}\) | \(0.52035122\) | \(0.51985640\) | \(7.36\,10^{-4}\) |
| \(B_{12}\) | \(0.48034830\) | \(0.47986103\) | \(7.09\,10^{-4}\) |
| \(B_{33}\) | \(0.50034976\) | \(0.49987225\) | \(7.08\,10^{-4}\) |

Every entry is within 1.84 standard errors.

A separate variance-reduced check of the tiny fourth-order diagonal gap in (40) gave
\[
2.9342\times10^{-11}
\ \pm\ 4.66\times10^{-14}
\]
with the uncertainty denoting one Monte Carlo standard error. The certified value is \(2.92933\times10^{-11}\).

I also tested (16) directly against dense multiplication of \(P_v^2\) for random nonsymmetric perturbations and three stream scales, including the regime \(m\ll e\). The largest discrepancies divided by the largest entry were \(8.2\times10^{-16}\) for \(A\) and \(2.3\times10^{-13}\) for \(B\). The latter reflects cancellation in the ordinary inner-product evaluation of wedge products.

The Monte Carlo checks are falsification tests. The numerical guarantees come from the interval and remainder calculations.

---

# 5. General gates

## 5.1 What follows from positivity and a derivative bound — PROVED

Let
\[
a_j=\phi(\alpha z_j),\qquad
c=\phi(0)>0,\qquad
\eta=\frac{L|\alpha|}{c},\qquad
\xi_j=\frac{a_j-c}{c}.
\]

The mean value theorem gives
\[
|\xi_j|\le\eta|z_j|,\qquad \xi_j>-1.
\tag{49}
\]

The exact-copy identities (2) and (3), the homogeneous limit, the projection identity (13), and the exact reduction (16) hold without any symmetry assumption on \(\phi\).

### Normalized gate ratios

For every positive gate law with independent identically distributed coordinates,
\[
\mathbb E p_j=\frac1n,\qquad
\mathbb E p_jp_k=\frac{1/n-\mathbb E p_j^2}{n-1}.
\]

Define \(v_p=\mathbb E(np_j-1)^2\). Since on \(\max|\xi|\le1/2\),
\[
|np_j-1|\le2|\xi_j-\bar\xi|,
\]
and everywhere \(|np_j-1|\le n-1\), we obtain
\[
\boxed{
0\le v_p\le
4(1-1/n)\eta^2+
(n-1)^2 n\operatorname{erfc}
\left(\frac1{2\sqrt2\eta}\right).
}
\tag{50}
\]

Here I used
\[
\mathbb E(\xi_j-\bar\xi)^2
=(1-1/n)\operatorname{Var}\xi_j\le(1-1/n)\eta^2.
\]

Consequently,
\[
\boxed{
\begin{aligned}
\mathbb Ep_j^2&=\frac{1+v_p}{n^2},\\
\mathbb Ep_jp_k&=\frac{1-v_p/(n-1)}{n^2},\\
\left|\mathbb Ep_jp'_j-\frac1{n^2}\right|
&\le \frac{v_p}{n^2}.
\end{aligned}
}
\tag{51}
\]

The last inequality is Cauchy–Schwarz applied to the two centered ratios. It holds for every \(\rho\).

At \(n=4,\ c=0.500001,\ L=0.25,\ \alpha=0.01\), we have \(\eta<0.005\), so
\[
v_p<7.501\times10^{-5}.
\]

Thus **even with no further information about \(\phi\)**, using \(1/16\) for all three ratio moments has relative error below \(7.51\times10^{-5}\).

The ratio portion of the numerical target generalizes successfully.

## 5.2 General leading expansion when the gate moments are available — PROVED

Symmetry was used in Part 2 to remove odd degrees. For general gates define
\[
\mu_\xi=\mathbb E\xi_j,\qquad
\sigma_\xi^2=\operatorname{Var}\xi_j.
\]

For the second-order polynomial before expectation, use
\[
\boxed{
N_0+N_1+N_2
-pL_1(N_0+N_1)
-pQ_2N_0+\frac{p(p+1)}2L_1^2N_0.
}
\tag{52}
\]

Here \(N_i\) is the homogeneous degree-\(i\) part of the numerator.

Evaluate (52) using
\[
\mathbb E\xi_i=\mu_\xi,\qquad
\mathbb E\xi_i\xi_j=\mu_\xi^2+\mathbf1_{i=j}\sigma_\xi^2.
\]

This is the general version of (17). The higher-order polynomial algorithm (24) also works, retaining odd powers.

For a fixed smooth \(\phi\),
\[
\mu_\xi=\frac{\phi''(0)}{2c}\alpha^2+o(\alpha^2),
\qquad
\sigma_\xi^2=\frac{\phi'(0)^2}{c^2}\alpha^2+o(\alpha^2).
\tag{53}
\]

These follow by local Taylor expansion, splitting off the Gaussian tail outside a fixed neighborhood of zero and using (49) there.

The derivative bound alone gives \(|\mu_\xi|\le\eta\sqrt{2/\pi}\). It does not provide a uniform bound on the coefficient involving \(\phi''(0)\) in (53).

## 5.3 Uniform numerical accuracy from \(c,L\) alone — REFUTED

Here is a counterexample at precisely the requested sigmoid-scale constants.

Take
\[
c=0.500001,\quad L=0.25,\quad\alpha=0.01,\quad
\varepsilon=10^{-6}
\]
and the two smooth positive functions
\[
\phi_0(t)=c,\qquad
\phi_+(t)=c+L(\sqrt{t^2+\varepsilon^2}-\varepsilon).
\]

Both have the same value at zero and satisfy \(|\phi'|\le L\).

For exact copies of unit RMS, put
\[
Q=\frac1{nc}\sum_j(\phi_+(\alpha z_j)-c).
\]
Then
\[
Q\ge0,\qquad
\mathbb EQ\ge\frac Lc(\alpha\sqrt{2/\pi}-\varepsilon)
>0.00398891,
\qquad \mathbb EQ^2\le\eta^2.
\]

For \(q\ge0\), the elementary inequality
\[
(1+q)^{-2}\le 1-2q+3q^2
\]
gives
\[
\mathbb E(1+Q)^{-2}
\le1-2\mathbb EQ+3\eta^2
<0.992098.
\]

It follows at the stated finite \(e\) that
\[
\frac{\mathbb E_{\phi_+}(m+e)^{-1}}
     {\mathbb E_{\phi_0}(m+e)^{-1}}
<0.992099.
\tag{54}
\]

So two gates indistinguishable from the supplied constants have inverse moments differing by more than \(0.7901\%\).

Any single positive estimate used for both must incur worst-case relative error at least
\[
\frac{1-0.992099}{1+0.992099}
>0.00396.
\]

**The \(10^{-3}\) target is missed by a factor of at least 3.96.**

This obstruction also affects the disagreement gate gradients. In Example A of Part 4, write \(A=1+Q\) and \(D=(\xi_1-\xi_2)/n\). At \(e=0\),
\[
\frac{B_{11}^{\phi_+}}{B_{11}^{\phi_0}}
=\mathbb E\frac{(A-D)^2}{(A^2+\kappa^2D^2)^2}.
\]

Swapping gate indices 1 and 2 eliminates the term odd in \(D\). Hence
\[
\frac{B_{11}^{\phi_+}}{B_{11}^{\phi_0}}
\le\mathbb EA^{-2}+\mathbb ED^2
\le0.992098+\frac{2\eta^2}{n^2}
<0.992102.
\]

Restoring \(e=2.2\times10^{-16}\) changes this bound by less than \(10^{-14}\) for this example.

A direct simulation of these two ratios gave approximately \(0.9920704\) and \(0.9920689\), respectively.

The counterexample shows why a gate rule needs information about the actual gate law even at small \(\alpha\).

### Another obstruction when dropping \(e\)

Strict positivity and bounded derivative do not imply finite negative gate moments.

For example,
\[
\phi(t)=c\exp(-b t^4)
\]
is smooth, positive, and has bounded derivative. Choosing \(b>0\) sufficiently small makes its derivative bound at most any prescribed \(L>0\).

On the event \(Z_j\in[R,R+1]\) for all \(j\),
\[
S\le nc\,e^{-b\alpha^4R^4}.
\]

The probability of that event decays at most Gaussian-exponentially in \(R\), whereas \(S^{-2}\) grows exponentially in \(R^4\). Therefore
\[
\mathbb E S^{-2}=\infty
\qquad (\alpha>0).
\]

The finite \(e\) prevents divergence of the inverse \(1/(m+e)\). It does not make the homogeneous approximation uniformly valid for this family.

## 5.4 A general rule the engine can use — PROVED

The following extra hypotheses suffice for a practical rule.

1. The engine can evaluate \(\phi\), or is given certified enclosures of its univariate moments through the desired polynomial degree.
2. It retains finite \(e\), or, for an \(e=0\) implementation, it is supplied a positive gate floor or suitable negative-moment bounds.
3. It uses interval arithmetic or accounts for its own rounding error.

For a symmetric centered perturbation with a gate floor and bounded \(|\xi|\), the proof of (26) applies directly, replacing \(\beta\) by \(\eta\), and replacing the sigmoid-specific floor and upper bound by the supplied ones.

For completely general Lipschitz gates with finite \(e\), the following modified certificate works without a gate floor.

Set
\[
u_*=\frac1{2K\eta},\qquad
g_j(u)=\mathbb E\{|Z|^j\mathbf1_{|Z|>u}\},\quad Z\sim N(0,1).
\]

These quantities are elementary to compute using integration by parts:
\[
g_0(u)=\operatorname{erfc}(u/\sqrt2),\quad
g_1(u)=\sqrt{2/\pi}e^{-u^2/2},
\]
\[
g_j(u)=\sqrt{2/\pi}u^{j-1}e^{-u^2/2}
 +(j-1)g_{j-2}(u).
\]

Define the full, including odd degrees, coefficient tail
\[
D^*_{p,J}=\sum_{j\ge J+1}c_{p,j}2^{-(j-J-1)}.
\]

The core polynomial error for a numerator of scale \(L_N\) is bounded by
\[
\boxed{
L_N D^*_{p,J}m_z(K\eta)^{J+1}
\mathbb E|Z|^{J+1}.
}
\tag{55}
\]

The discarded polynomial contribution on the exceptional event is bounded by
\[
\boxed{
L_N m_z\sum_{j=0}^{J}c_{p,j}(K\eta)^j g_j(u_*).
}
\tag{56}
\]

Both follow from exactly the coefficient proof of (27), now retaining odd terms.

For the actual rational functions on the exceptional event, use the following extra absolute radii:

| Quantity | Additional tail radius |
|---|---:|
| \(\mathbb E T^{-1}\) | \(m_z g_0(u_*)/e\) |
| \(A_{ik}\) | \(\displaystyle \frac{dc^2m_z}{e}[g_0(u_*)+2\eta g_1(u_*)+\eta^2 g_2(u_*)]\) |
| \(B_{ik}\) | \(\displaystyle \frac{\|X_i\|\|X_k\|m_z}{e}g_0(u_*)\) |
| Ratio product | \(m_z g_0(u_*)\) |

For the stream moments, this uses \(a_i a_k\le c^2(1+\eta\max|Z|)^2\), and for the gate moments it uses \(\|P_v\|_{\rm op}\le1\).

For instance, at \(n=4,\kappa=0.05,\eta=0.005,\ J=10\), one has
\[
D^*_{3,10}=40492,
\]
and the degree-10 core error in (55), divided by \(L_N\), is below
\[
7.29\times10^{-17}.
\]

The exceptional Gaussian threshold exceeds 90 standard deviations. Even multiplication by \(1/e\) leaves its contribution negligible at ordinary stream scales.

If only a callable Lipschitz gate is available, its needed univariate moments can be enclosed by partitioning a finite Gaussian interval, bounding \(\phi\) on each subinterval by its midpoint value plus or minus \(L|\alpha|\) times the half-width, and using the Gaussian tail recurrence above. The correlated moments are enclosed analogously using \(Z'= \rho Z+\sqrt{1-\rho^2}U\) and independent \(Z,U\). This converges as the partition is refined.

The actual precision check uses the interval decision rule from Part 4.

---

# Averaging across uses and final implementation recommendation

For uses indexed by \(a\), with fixed averaging weights \(w_a\ge0,\ \sum_a w_a=1\), compute each conditional interval \([\ell_a,u_a]\) by the formulas above. Then
\[
\boxed{
\sum_a w_a\ell_a
\le
\mathbb E_W\sum_a w_a F_a
\le
\sum_a w_a u_a.
}
\]

This requires no independence between uses. Sharing \(W\) affects two-use products through the correlation \(\rho\) in (7) and (45), but does not invalidate linearity of expectation.

No distribution of stream geometries or stream scales was specified, so a further unconditional numerical average over uses cannot be uniquely determined. The conditional formulas and weighted enclosure are sufficient to evaluate it for any supplied collection of uses.

**For the sigmoid engine, I recommend implementing (16), (24), and (29), with precomputed gate moments.** Use the inexpensive degree-two calculation first, accept it when the interval satisfies the required tolerance, and otherwise use degree ten. Preserve the cancellation in (13), especially for nearly parallel streams.

At the stated numerical target, this gives a certified answer for every requested moment, including the cases where the gate-gradient variance only appears at order \(\kappa^2\alpha^2\).