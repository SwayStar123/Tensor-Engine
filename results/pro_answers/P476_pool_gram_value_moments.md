**Parts 1–4 are PROVED**, with two corrections to the interpretation of the moments in the question.

* The actual logits-only gradient energy of \(X_K\) involves \(C_{K-1}\), \(C_K\), and \(\|u\|^2\). In general it is different from the stated \(Q\).
* The fourth moment of the output is \(3\,\mathbb E(p^\top Cp)^2\).

All the requested reductions have softmax degree at most eight and chi-degree shifts at most eight. The exact reductions hold for arbitrary positive integer widths, including width one.

I give numerical results, an independent quadrature and operation bound, and Monte Carlo checks below. The numerical error bounds concern the requested **total** energies and moments. They are absolute bounds for individual signed summands.

# 1. Notation and the common rotation

Write
\[
 x_i=h_i^2,\qquad \rho_i=\frac{x_i}{w_i},\qquad
 \lambda_i=1-\frac1{w_i},\qquad
 t=\sigma\prod_{i=1}^K\sqrt{\rho_i},
\]
where initially \(x_i\) are independent \(\chi^2_{w_i}\) variables. Let \(a\sim N(0,I_m)\) be independent of them.

In all the formulas below, unless otherwise indicated,
\[
 p=\operatorname{softmax}(ta).
\]

The following scalar quantities suffice:
\[
\begin{array}{lll}
 P=p^\top p,& b=a^\top p,& Z=p^\top Ja,\\
 A=a^\top Ja,&R=a^\top J^2a,&T=\operatorname{tr}J,\\
 U=\operatorname{tr}J^2.&&
\end{array}
\]
We use the given five-dimensional transition matrix \(M_w(x)\), and define its first-moment counterpart
\[
 N_w(x)=\frac1w
 \begin{pmatrix}x&0\\x&w-1\end{pmatrix}.
 \tag{1}
\]

Products of transition matrices below act on column vectors, with the earliest transition on the right. Empty products are identities.

## Rotation argument

Rotate the final coordinate system so that \(u=h_K e_1\). Working backwards, rotate each intermediate coordinate system so that the distinguished column of the next matrix is along \(e_1\).

The resulting matrices have the form
\[
 Y_1=[a\ \ Z_1],\qquad
 Y_j=[h_{j-1}e_1\ \ Z_j]\quad(2\le j\le K).
 \tag{2}
\]
Here \(Z_j\) has \(w_j-1\) independent standard Gaussian columns of the appropriate dimension.

All the displayed Gaussian columns, \(a\), and the \(h_i\)'s are independent.

To justify the independence, at each backwards step the rotation on the right depends only on the already exposed downstream matrices and \(u\). Conditional on those variables, multiplying a fresh standard Gaussian matrix by that rotation preserves its distribution. Its first column is independent of the others. Rotating its first column to the coordinate axis preserves the conditional standard Gaussian distribution of its remaining columns. Induction gives (2).

The intermediate rotations cancel in the matrix products, and the remaining final rotation preserves all the Euclidean energies in question.

In particular,
\[
 Lu=\left(\prod_{i=1}^K\sqrt{\rho_i}\right)a.
 \tag{3}
\]

This rotation will also allow us to handle the dependence between the two parts of the backward pass.

# 2. Part 1 — PROVED

## 2.1 First-moment transition

Let \(M\) be symmetric, \(Y=[h e_1\ Z]\), \(x=h^2\), and \(B=Y^\top MY/w\). Then
\[
 B_{11}=\frac{x}{w}M_{11},\qquad
 \mathbb E_Z\operatorname{tr}B
 =\frac{xM_{11}+(w-1)\operatorname{tr}M}{w}.
\]
This proves closure under (1).

For \(0\le l\le K\), define
\[
 \boxed{
 \begin{aligned}
 \beta_l&=\prod_{i=1}^l\lambda_i,\\
 \alpha_l&=\sum_{j=1}^l
 \frac1{w_j}
 \left(\prod_{i<j}\rho_i\right)
 \left(\prod_{j<i\le l}\lambda_i\right).
 \end{aligned}}
 \tag{4}
\]
Thus \(\alpha_0=0,\ \beta_0=1\).

The prefix transition gives the following useful matrix identity:
\[
 \boxed{\mathbb E_Z[C_l\mid a,x]=\beta_l I+\alpha_l aa^\top.}
 \tag{5}
\]

Indeed, apply (1) with input \((a^\top M a,\operatorname{tr}M)\) and first transition \(N_{w_1}(1)\), followed by \(N_{w_j}(x_{j-1})\). The coefficient of the trace is \(\beta_l\). The coefficient of \(a^\top Ma\) is \(\alpha_l\), obtained by expanding the triangular product. Since this holds for every symmetric test matrix, it proves (5).

Consequently, writing \(V_l=\mathbb E p^\top C_l p\),
\[
 \boxed{V_l=\mathbb E[\beta_lP+\alpha_l b^2].}
 \tag{6}
\]
In particular \(V_0=\mathbb EP\).

Conditional on \(L,u\), the output is a centered Gaussian with variance \(p^\top Cp\). Also \(\mathbb E\gamma^2=1\). Therefore
\[
 \mathbb E\operatorname{out}^2
 =\mathbb E\left\|\sum_jdv_j L_j\right\|^2=V_K.
\]

## 2.2 Explicit Stein reduction

Use the softmax differential operator
\[
 D_i f=\sum_j p_j(\delta_{ij}-p_i)\partial_{p_j}f.
 \tag{7}
\]
It satisfies
\[
 \partial_{a_i}f(p)=tD_if(p).
\]

Twice applying Gaussian integration by parts gives
\[
 \mathbb E_a b^2
 =\left\langle P+t^2\sum_{ij}D_iD_j(p_i p_j)\right\rangle_t.
\]

Put \(P_r=\sum_i p_i^r\), so \(P=P_2\). Direct differentiation yields
\[
 \sum_j D_j(p_i p_j)=p_i(1+p_i-2P),
\]
and hence
\[
 \boxed{B(p)=\sum_{ij}D_iD_j(p_i p_j)
       =1-P-6P_3+6P^2.}
 \tag{8}
\]

It follows that
\[
 V_l=\mathbb E_x\left[
 (\beta_l+\alpha_l)\langle P\rangle_t
 +\alpha_l t^2\langle B\rangle_t\right].
 \tag{9}
\]

For an explicit shifted-law version, define
\[
 \mathcal I_{\mathbf c,q}(H)=
 \mathbb E_{\substack{h_i\sim\chi_{w_i+2c_i}\\\text{independently}}}
 \left[t^{2q}\langle H\rangle_t\right],
 \qquad
 t=\sigma\prod_i h_i/\sqrt{w_i}.
\]
Let \(\mathbf e^{<j}_i=\mathbf1_{\{i<j\}}\), and put
\[
 k_{jl}=\frac1{w_j}\prod_{j<i\le l}\lambda_i.
\]
Then the requested sum is
\[
 \boxed{
 V_l=\beta_l\mathcal I_{\mathbf0,0}(P)
 +\sum_{j=1}^l k_{jl}
 \left[
 \mathcal I_{\mathbf e^{<j},0}(P)
 +\mathcal I_{\mathbf e^{<j},1}(B)
 \right].}
 \tag{10}
\]

There are at most \(1+2l\) terms. The maximum softmax degree is four.

For completeness, the size-bias rule used here and throughout is
\[
 \begin{aligned}
 \mu_w(c)&=\prod_{r=0}^{c-1}(1+2r/w),\\
 \mathbb E\left[\rho^{\mathbf c}t^{2q}f(t)\right]
 &=\left(\prod_i\mu_{w_i}(c_i)\right)
    \mathcal I_{\mathbf c,q}(f)\\
 &=\sigma^{2q}\left(\prod_i\mu_{w_i}(c_i+q)\right)
    \mathcal I_{\mathbf c+q\mathbf1,0}(f).
 \end{aligned}
 \tag{11}
\]
Here \(\rho^{\mathbf c}=\prod_i\rho_i^{c_i}\), and in (11) \(f\) can already include the softmax average.

Equation (11) follows immediately from the chi-square density. In particular, **absorbing \(t^{2q}\) into the chi laws removes that power of \(t\)**. Retaining it as well would size-bias twice.

The largest shift in (10) is two before absorbing \(t^2\), and four afterwards.

# 3. Part 2 — PROVED

Define the energy requested in the question by
\[
 \mathcal E_l=\mathbb E\operatorname{tr}
       (\Delta_l^\top C_{l-1}\Delta_l).
\]
The actual normalized matrix-gradient energy is
\[
 \boxed{\mathbb E\|G_l\|_F^2=\mathcal E_l/w_l.}
 \tag{12}
\]

We first give the reduction before applying Stein. This is useful in its own right for numerical evaluation.

## 3.1 Prefix second moments

For \(j\ge1\) define
\[
 \mathcal M_j=
 M_{w_j}(x_{j-1})\cdots M_{w_2}(x_1)M_{w_1}(1).
 \tag{13}
\]
Let \(q_j=(q_{j1},\ldots,q_{j5})\) be its fourth row, and set
\[
 q_0=(0,0,0,1,0).
\]
Define
\[
 F_j=q_{j1}A^2+q_{j2}R+q_{j3}AT+q_{j4}U+q_{j5}T^2.
 \tag{14}
\]
The supplied transition lemma proves that
\[
 \boxed{F_j=\mathbb E_Z[\operatorname{tr}(JC_jJC_j)\mid a,x].}
 \tag{15}
\]
For \(j=0\), (15) is just \(F_0=U\).

All coefficients in (4), (13) and (14) are polynomials in the \(\rho_i\), with nonnegative coefficients.

## 3.2 Suffix first moments

Let
\[
 B_l=\frac{Y_{l+1}\cdots Y_K}
             {\sqrt{w_{l+1}\cdots w_K}},\qquad
 r_l^2=\prod_{i=l}^K\rho_i.
\]
For \(l=K\), \(B_K=I\).

The rotated suffix satisfies
\[
 B_lu=\sqrt{w_l}\,r_l e_1.
 \tag{16}
\]

Write
\[
 c=B_l\nu,\qquad c=(c_1,c_\perp).
\]
We need its conditional expected energies in the distinguished direction and its complement:
\[
 d_l=\mathbb E[c_1^2\mid x],\qquad
 e_l=\mathbb E[\|c_\perp\|^2\mid x].
\]

The explicit answers are
\[
 \boxed{
 \begin{aligned}
 e_l&=(w_l-1)\prod_{i=l+1}^K\lambda_i,\\
 d_l&=\prod_{i=l+1}^K\lambda_i+
 \sum_{j=l+1}^K
 \frac{w_l}{w_j}
 \left(\prod_{i=l}^{j-1}\rho_i\right)
 \left(\prod_{i=j+1}^K\lambda_i\right).
 \end{aligned}}
 \tag{17}
\]

To verify this, use (1) on the suffix with test matrices \(e_1e_1^\top\) and \(I-e_1e_1^\top\). Their input statistic vectors are \((1,1)\) and \((0,w_l-1)\). The trace row of the suffix transition product gives (17).

In particular,
\[
 d_K=1,\quad e_K=w_K-1,\qquad
 \mathbb E(d_l+e_l)=w_l.
 \tag{18}
\]

## 3.3 The shared-value cross term

Put \(k=w_l,\ D=C_{l-1}\), and let
\[
 H=L_{l-1}Y_l/\sqrt{k}
\]
in the rotated coordinates, using \(L_0=I\).

Its distinguished column is
\[
 H e_1=\frac{\prod_{i<l}\sqrt{\rho_i}}{\sqrt{k}}a.
 \tag{19}
\]
Its remaining columns, conditional on the prefix, are independent \(N(0,D/k)\) vectors.

The suffix variables \(c\) are independent of these remaining columns given the scales and prefix. We have \(v=Hc\). Dropping the independent factor \(\gamma\) after taking its second moment, (16) gives
\[
 \Delta_l=p c^\top+\sigma\sqrt{k}r_l Jv e_1^\top.
\]

The first column therefore equals
\[
 c_1(p+tJa)+\sigma\sqrt{k}r_l J H_\perp c_\perp.
 \tag{20}
\]
The other columns are \(p c_\perp^\top\).

Conditional on \(D,a,x,c\), the last term of (20) is centered and
\[
 \mathbb E[H_\perp c_\perp c_\perp^\top H_\perp^\top]
 =\frac{\|c_\perp\|^2}{k}D.
\]

Consequently the conditional energy, after integrating these fresh columns, is
\[
 c_1^2(p+tJa)^\top D(p+tJa)
 +\|c_\perp\|^2
 \left[p^\top Dp+\sigma^2r_l^2\operatorname{tr}(JDJD)\right].
 \tag{21}
\]

The first square in (21) is essential. Replacing the shared value vector by an independent copy in the logits part would eliminate its cross term.

Now integrate the suffix, then apply (5) and (15) to the prefix.

## 3.4 Final energy formula

With \(\alpha=\alpha_{l-1},\ \beta=\beta_{l-1}\), the answer is
\[
 \boxed{
 \begin{aligned}
 \mathcal E_l=\mathbb E_{x,a}\big[&
 (d_l+e_l)(\beta P+\alpha b^2)\\
 &+2t d_l(\beta Z+\alpha bA)\\
 &+t^2d_l(\beta R+\alpha A^2)\\
 &+\sigma^2 r_l^2 e_l F_{l-1}
 \big].
 \end{aligned}}
 \tag{22}
\]

In order, the four lines are the values energy, the complete cross term, the parallel logits energy, and the perpendicular logits energy.

This formula requires only the two transition matrices and a fixed set of scalar softmax statistics. It applies to every \(l\), including both endpoints and width-one cases.

An equivalent positive form is
\[
 \begin{aligned}
 \mathcal E_l=\mathbb E\big[&
 d_l\{\beta\|p+tJa\|^2+\alpha(b+tA)^2\}\\
 &+e_l\{\beta P+\alpha b^2+\sigma^2r_l^2F_{l-1}\}
 \big].
 \end{aligned}
 \tag{23}
\]

### Correction concerning the stated top-map interpretation of \(Q\)

**REFUTED** for the gradient defined in the question.

Directly from \(\Delta_K=dL\), its logits-only contribution is
\[
 \boxed{\sigma^2\mathbb E\big[
 \|u\|^2\operatorname{tr}(JC_{K-1}JC_K)\big].}
 \tag{24}
\]
In contrast, \(Q=\mathbb E\operatorname{tr}(JC_KJC_K)\).

For a counterexample, take \(K=1,m=2,w_1=4\) and let \(\sigma\downarrow0\). Then \(U=1/4,\ T=1/2\), so
\[
 Q\longrightarrow (1+1/4)U+T^2/4=3/8.
\]
The limit of (24) divided by \(\sigma^2\) is \(w_1U=1\), or \(1/4\) after the normalization (12).

Even with that normalization it differs from \(3/8\). Continuity gives counterexamples at positive \(\sigma\) as well.

The supplied transition lemma and the reduction of the mathematical quantity \(Q\) remain valid.

# 4. Explicit finite Stein sums for all the map energies

The following polynomial recursion specifies every \(H_q\) without requiring a long expansion in power sums.

For a list of indices \(I=(i_1,\ldots,i_s)\), and a polynomial \(f(p)\), define \(\mathscr S(I,f)\) recursively by
\[
 \begin{aligned}
 \mathscr S(\varnothing,f)&=f,\\
 \mathscr S((i,I),f)
 &=t\mathscr S(I,D_if)
   +\sum_{\substack{j\text{ a position in }I\\I_j=i}}
       \mathscr S(I\setminus j,f).
 \end{aligned}
 \tag{25}
\]
The output is a polynomial in \(t\) and \(p\). Equal index occurrences are counted separately.

Extend this linearly to polynomials in \(a,p\), replacing \(a_{i_1}\cdots a_{i_s}f(p)\) by \(\mathscr S(I,f)\).

For implementation, on a monomial \(p^\eta\),
\[
 \boxed{D_i p^\eta=\eta_i p^\eta-|\eta|p_i p^\eta.}
 \tag{26}
\]

Integration by parts in \(a_i\) proves (25) by induction. All differentiations are justified because the softmax and its derivatives in the logits are bounded polynomials in \(p\), multiplied here by finite-degree Gaussian polynomials.

For clarity, the inputs to this recursion can all be built using
\[
 S_{k,j}=\sum_i p_i^k a_i^j.
\]
Specifically,
\[
 \begin{array}{ll}
 P=S_{2,0},& b=S_{1,1},\\
 A=S_{1,2}-b^2,&Z=S_{2,1}-Pb,\\
 R=S_{2,2}-2bS_{2,1}+Pb^2,&
 T=1-P,\\
 U=P-2S_{3,0}+P^2.&
 \end{array}
 \tag{27}
\]

Here is a finite-sum prescription for (22). Set
\[
 \begin{array}{ll}
 f_0=P,& f_1=b^2,\\
 f_2=Z,& f_3=bA,\\
 f_4=R,& f_5=A^2,\\
 f_6=AT,& f_7=U,\qquad f_8=T^2.
 \end{array}
\]

For any polynomial \(c(\rho)\), integer \(s\ge0\), and one of these \(f\)'s, define
\[
 \boxed{
 \mathcal R(c,s,f)=
 \sum_{\mathbf b,q}
 [\rho^{\mathbf b}]c\
 \left(\prod_i\mu_{w_i}(b_i)\right)
 \mathcal I_{\mathbf b,q}
 \left([t^{2q}]\,t^s\mathscr S(f)\right).
 }
 \tag{28}
\]
Zero coefficients are omitted. In every application here the recursion produces only even total powers of \(t\).

Using \(q_i=q_{l-1,i}\), the completely reduced energy is
\[
 \boxed{
 \begin{aligned}
 \mathcal E_l={}&
 \mathcal R((d_l+e_l)\beta,0,P)
 +\mathcal R((d_l+e_l)\alpha,0,b^2)\\
 &+2\mathcal R(d_l\beta,1,Z)
 +2\mathcal R(d_l\alpha,1,bA)\\
 &+\mathcal R(d_l\beta,2,R)
 +\mathcal R(d_l\alpha,2,A^2)\\
 &+\sigma^2 e_l\sum_{i=1}^5
 \mathcal R(r_l^2q_i,0,(A^2,R,AT,U,T^2)_i).
 \end{aligned}}
 \tag{29}
\]

Equations (4), (13), (17), and (25)–(29) constitute an explicit polynomial-generation algorithm using additions, multiplications and coefficient extraction. There are no residual Gaussian matrix expectations.

For example, one of the cross terms has the particularly short reduction
\[
 \mathscr S(Z)=t(P-4P_3+3P^2).
 \tag{30}
\]
This follows by applying (26) to \(Z=\sum_i a_i(p_i^2-Pp_i)\).

# 5. Part 3 — PROVED

## 5.1 Degree bounds

If a monomial has \(a\)-degree \(s\) and \(p\)-degree \(d\), (25) produces softmax polynomials of degree at most \(d+s\). A contraction removes two Gaussian factors, and a differentiation removes one Gaussian factor while increasing the softmax degree by at most one.

The following bounds include the explicit powers of \(t\) in (22).

| Input | Maximum softmax degree after Stein | Maximum \(q\) |
|---|---:|---:|
| \(P\) | 2 | 0 |
| \(b^2\) | 4 | 1 |
| \(tZ\) | 4 | 1 |
| \(tbA\) | 6 | 2 |
| \(t^2 R\) | 6 | 2 |
| \(t^2 A^2\) | 8 | 3 |
| \(A^2,R,AT,U,T^2\) without an external \(t^2\) | 8 | 2 |
| \(b^4,Pb^2,P^2\) | 8 | 2 |

## 5.2 Chi-degree bounds

* In (4) and (17), every \(\rho_i\) has exponent at most one. The prefix and suffix indices in their products in (22) are disjoint.
* Each \(M_{w_j}(x_{j-1})\) has degree at most two in its own scale variable. Thus every \(q_i\) has individual exponents at most two.
* The factors \(r_l^2\) and \(q_{l-1,i}\) also have disjoint scale indices.

It follows from (11) that the largest shift after optionally absorbing the explicit powers of \(t\) is as follows.

| Quantity | Maximum \(p\)-degree | Maximum shift |
|---|---:|---:|
| \(V_l\) | 4 | 4 |
| Values part of \(\mathcal E_l\) | 4 | 4 |
| Cross part | 6 | 6 |
| Parallel logits part | 8 | 8 |
| Perpendicular logits part | 8 | 8 |
| \(Q\) | 8 | 8 |
| Fourth-moment reduction below | 8 | 8 |

For example, the parallel term has \(b_i\le1,\ q\le3\), giving \(2(b_i+q)\le8\). The perpendicular term has \(b_i\le2,\ q\le2\), giving the same bound.

Thus **no extension of the certified evaluator's stated degree or shift limits is needed**.

The width, slot count, map count, common-scale and \(\sigma\) hypotheses remain exactly those in the question for use of that evaluator.

# 6. Part 4 — PROVED

Let \(s=(s_1,\ldots,s_5)\) be the fifth row of \(\mathcal M_K\).

Apply the second-moment transition with the rank-one test matrix \(M=pp^\top\). Its input statistics are
\[
 (b^4,Pb^2,Pb^2,P^2,P^2).
\]
Indeed, \(M^2=PM\) and \(\operatorname{tr}M=P\).

The fifth output statistic is the square of the trace. Therefore
\[
 \boxed{
 W:=\mathbb E(p^\top Cp)^2
 =\mathbb E\left[
 s_1b^4+(s_2+s_3)Pb^2+(s_4+s_5)P^2\right].
 }
 \tag{31}
\]
Its explicit Stein sum is
\[
 \boxed{
 W=\mathcal R(s_1,0,b^4)
 +\mathcal R(s_2+s_3,0,Pb^2)
 +\mathcal R(s_4+s_5,0,P^2).
 }
 \tag{32}
\]

Finally,
\[
 \boxed{\mathbb E\operatorname{out}^4=3W.}
 \tag{33}
\]
This is the conditional Gaussian fourth-moment identity.

# 7. Zero-scale checks

At \(\sigma=0\),
\[
 p=\mathbf1/m,\qquad
 T=\frac{m-1}{m},\qquad
 U=\frac{m-1}{m^2}.
\]
The following limits hold:
\[
 \boxed{
 \begin{aligned}
 V_l&=\frac1m,\\
 \mathcal E_l&=\frac{w_l}{m},\\
 \mathbb E\|G_l\|_F^2&=\frac1m,\\
 W&=\frac1{m^2}\prod_{j=1}^K(1+2/w_j),\\
 \mathbb E\operatorname{out}^4
 &=\frac3{m^2}\prod_{j=1}^K(1+2/w_j).
 \end{aligned}}
 \tag{34}
\]

The first two follow from \(\mathbb E(\alpha_l+\beta_l)=1\), \(\mathbb Eb^2=1/m\) at uniform \(p\), and (18). The prefix and suffix variables in the values term are independent.

For the fourth moment, at each fresh Gaussian map the squared norm of the image of a fixed vector is multiplied by an independent \(\chi^2_w/w\). Its second moment is \(1+2/w\), proving (34).

For \(Q\), the ordinary two-statistic Wishart recursion gives
\[
 \boxed{
 Q(0)=(1,0)
 \prod_{j=K,\ldots,1}
 \begin{pmatrix}
 1+1/w_j&1/w_j\\
 2/w_j&1
 \end{pmatrix}
 \binom{(m-1)/m^2}{(m-1)^2/m^2}.
 }
 \tag{35}
\]
The recursion follows by summing the diagonal and off-diagonal Gaussian-column contractions in \(\operatorname{tr}B^2\) and \((\operatorname{tr}B)^2\).

For \(m=3,\ (w_1,w_2,w_3)=(4,5,6)\), the numerical values are
\[
 V_l=0.3333333333,\qquad
 (\mathcal E_1,\mathcal E_2,\mathcal E_3)
 =(1.3333333333,1.6666666667,2),
\]
\[
 Q=0.7925925926,\qquad W=0.3111111111,\qquad
 \mathbb E\operatorname{out}^4=0.9333333333.
\]

The nonzero-scale formulas converge to these values by dominated convergence. A dominating function can be obtained by replacing entries of \(p,J\) by constants and bounding the remaining factors by Gaussian polynomials.

# 8. Numerical results at the requested sizes

I evaluated (6), (14), (22), and (31) using the independent quadrature described in Section 9. It evaluates the pre-Stein representation, which avoids cancellation introduced by applying several derivatives.

The values below are rounded numerical evaluations. The error guarantees are given separately in Section 9.

## 8.1 Values and fourth moments

All rows in this table use \(\sigma=4\).

| \(m\) | Widths | \(V_1\) | \(V_2\) | \(V_3\) | \(W\) | \(\mathbb E\operatorname{out}^4\) |
|---:|---|---:|---:|---:|---:|---:|
| 16 | 4,4,4 | 0.941964 | 1.385440 | 1.776093 | 9.371988 | 28.115964 |
| 16 | 4,16,64 | 1.086287 | 1.208620 | 1.237969 | 2.660557 | 7.981671 |
| 16 | 64,64,64 | 0.614355 | 0.652541 | 0.690308 | 0.618747 | 1.856242 |
| 16 | 4,64 | 1.107919 | 1.138786 | — | 1.998615 | 5.995845 |
| 16 | 64 | 0.621641 | — | — | 0.469549 | 1.408647 |
| 2 | 4,4,4 | 0.831279 | 0.863074 | 0.891286 | 2.924502 | 8.773505 |

The output power is the last applicable \(V_l\) in each row.

## 8.2 Map energies

Here the entries are the unnormalized \(\mathcal E_l\) of the question. Divide each by its corresponding width to obtain (12).

Again \(\sigma=4\).

| \(m\) | Widths | \(\mathcal E_1\) | \(\mathcal E_2\) | \(\mathcal E_3\) | \(Q\) |
|---:|---|---:|---:|---:|---:|
| 16 | 4,4,4 | 5.048289 | 9.290776 | 14.373934 | 0.225476 |
| 16 | 4,16,64 | 6.545412 | 49.957241 | 227.020037 | 0.151301 |
| 16 | 64,64,64 | 131.637119 | 138.191131 | 144.848699 | 0.104917 |
| 16 | 4,64 | 6.836669 | 209.645699 | — | 0.140378 |
| 16 | 64 | 135.135999 | — | — | 0.099690 |
| 2 | 4,4,4 | 4.654385 | 5.332489 | 6.476344 | 0.075527 |

For an example near the uniform-pooling limit, with \(m=16,\ w=(4,16,64),\ \sigma=0.01\), I obtained
\[
 \begin{aligned}
 (V_1,V_2,V_3)&=(0.06252930,0.06253680,0.06253886),\\
 (\mathcal E_1,\mathcal E_2,\mathcal E_3)
 &=(0.25006520,1.00101350,4.00478455),\\
 W&=0.00680719.
 \end{aligned}
\]

## 8.3 Size of the cross terms

For \(m=16,\ w=(4,4,4),\ \sigma=4\), the four lines of (22) evaluate to

| Map | Values | Cross | Parallel logits | Perpendicular logits | Total |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.980547 | 0.702774 | 0.268504 | 2.096464 | 5.048289 |
| 2 | 3.893957 | 0.842932 | 0.256991 | 4.296896 | 9.290776 |
| 3 | 5.541758 | 0.610489 | 0.166948 | 8.054739 | 14.373934 |

Omitting the cross term would underestimate these energies by approximately \(13.92\%\), \(9.07\%\), and \(4.25\%\), respectively.

For \(m=16,\ w=(4,16,64),\ \sigma=4\), the three cross terms are \(0.416723,\ 0.614272,\ 0.513872\).

# 9. Independent numerical evaluation and complexity certificate

The supplied certified evaluator already applies to (10), (29), and (32). Its stated enclosure width is sufficient for the requested accuracy. Its stated elapsed time alone does not certify a floating-point operation count.

Here I describe a separate evaluation of the same moments. It uses the rotation formulas directly and has a scalar operation bound. The arithmetic model is specified below.

## 9.1 Reducing the slot expectation to independent one-dimensional integrals

Only these twelve expectations at a given \(t\) are needed:
\[
 \boxed{
 P,\ b^2,\ Z,\ bA,\ R,\ A^2,\ AT,\ U,\ T^2,\
 Pb^2,\ b^4,\ P^2.
 }
 \tag{36}
\]
In this list and the rest of Section 9, evaluating an expression means taking its expectation in \(a\).

Expand them with (27). Every nonconstant monomial is a product
\[
 \prod_{\nu=1}^r S_{k_\nu,j_\nu},
 \qquad D=\sum_\nu k_\nu\le4,\quad
 \sum_\nu j_\nu\le4.
\]
For the term \(S_{1,2}\) occurring by itself, multiply by \(S_{1,0}=1\), so that \(2\le D\le4\) throughout.

The complete list of products needed, before taking linear combinations, is
\[
\begin{gathered}
 P,\ b^2,\ S_{2,2},\ S_{2,1},\ Pb,\ bS_{2,1},\
 Pb^2,\ bS_{1,2},\ b^3,\\
 S_{1,2}^2,\ S_{1,2}b^2,\ b^4,\ S_{3,0},\
 P^2,\ S_{1,2}S_{1,0},\ S_{1,2}P.
\end{gathered}
 \tag{37}
\]

Define, for \(u=\exp(c+ta)\),
\[
 g_{k,j}(c,t)=
 \int_{\mathbb R}\frac{e^{-a^2/2}}{\sqrt{2\pi}}
        a^j u^k e^{-u}\,da,
 \qquad g_0=g_{0,0}.
\]
For a partition \(\pi\) of the \(r\) factors, let \(k_B,j_B\) be the sums of their indices in block \(B\). With \((m)_b=m!/(m-b)!\), one has
\[
 \boxed{
 \mathbb E_a\prod_{\nu=1}^r S_{k_\nu,j_\nu}
 =
 \frac1{\Gamma(D)}
 \int_{\mathbb R}
 \sum_{\pi}(m)_{|\pi|}g_0^{m-|\pi|}
       \prod_{B\in\pi}g_{k_B,j_B}\,dc.
 }
 \tag{38}
\]
Omit partitions with more than \(m\) blocks.

**Proof.** Expand the products over slot-index assignments. Their common denominator is \(S^D\), where \(S=\sum_i e^{ta_i}\). Use
\[
 S^{-D}=\frac1{\Gamma(D)}\int_0^\infty v^{D-1}e^{-vS}\,dv
\]
and substitute \(v=e^c\). Group the assignments according to their equality partitions. There are \((m)_{|\pi|}\) injective assignments of the blocks, and the Gaussian integrals now factor. This proves (38).

There are only 16 nonzero \((k,j)\) pairs needed, plus \(g_0\):
\[
\begin{array}{c|l}
 k&j\\\hline
 1&0,1,2\\
 2&0,1,2,3,4\\
 3&0,1,2,3,4\\
 4&0,2,4 .
\end{array}
\]
Combining identical partition contributions in (37) leaves 36 terms.

## 9.2 Integration over the common log-scale

Use the variable \(y_i=\log(h_i/\sqrt{w_i})\). The quadrature weight for a factor \(\rho_i^b\) on the lattice \(y=hn\) is
\[
 \boxed{
 \omega_{w,b}(n)=
 \frac{2h(w/2)^{w/2}}{\Gamma(w/2)}
 \exp\left((w+2b)hn-\frac w2e^{2hn}\right).
 }
 \tag{39}
\]

Use
\[
 h=0.06,\qquad -167\le n_i\le33.
\]
Expand the coefficients in (6), (14), (22) and (31) as polynomials in the \(\rho_i\), **keeping the explicit \(t,t^2\) outside these coefficients**.

For each exponent tuple \(\mathbf b\in\{0,1,2\}^K\), convolve the corresponding arrays (39). The resulting index is \(n=\sum_i n_i\).

Retain \(-166\le n\le54\) and evaluate (36) only at
\[
 t_n=\sigma e^{0.06n}.
 \tag{40}
\]
There are at most 221 different slot evaluations.

This works because the only dependence of the slot functions on the scale vector is through the sum of its logarithms. No approximation of the scale distribution by a lognormal distribution is involved.

## 9.3 Slot quadrature grids

Use trapezoidal quadrature in \(c\) and \(a\), with steps \(H\) and \(\eta\) respectively.

| Range of \(t\) | \(H\) | \(\eta\) |
|---|---:|---:|
| \(0\le t\le0.25\) | \(0.30\) | \(0.58\) |
| \(0.25<t\le0.5\) | \(0.30\) | \(0.40\) |
| \(0.5<t<1\) | \(0.30\) | \(0.20/t\) |
| \(t\ge1\) | \(0.23\max(1,\lfloor0.75t/(0.23\sqrt m)\rfloor)\) | \(0.23/t\) |

Retain
\[
 -19-9t\le c\le4+9t/\sqrt m,\qquad |a|\le9.
 \tag{41}
\]
Use the grid points that are integer multiples of the indicated steps.

For \(t\ge1\), the argument \(x=c+ta\) is always on the grid \(0.23\mathbb Z\). Reuse arrays of \(u^k e^{-u}\) on this grid, with \(u=e^x\). The following truncations reduce the work:

* For \(g_0\), replace \(e^{-u}\) by 1 below \(x=-34\), using a prefix sum of Gaussian weights.
* For \(k=1,2\), drop \(x<-34\).
* For \(k=3,4\), drop \(x<-34/(k-1)\).
* For every \(k\), drop \(x>4\).

The same upper cutoff can be used for \(t<1\). There, precompute \(e^c\) and \(e^{ta}\), multiply them to obtain \(u\), and evaluate \(e^{-u}\) once per retained pair.

## 9.4 Error bound

I give details of the bounds because empirical agreement under mesh refinement would not itself certify the accuracy.

Use the envelope
\[
 B_a=1+\sum_{i=1}^m a_i^4,\qquad \mathbb EB_a=1+3m\le49.
\]
The absolute sum of the monomials in each expanded product in (37) is bounded by \(B_a\). This follows by summing the nonnegative \(p\)-weights and using total \(a\)-degree at most four.

For an expression assembled from (37), let its envelope constant be the sum of its absolute scalar coefficients, averaged over the positive scale weights, with a factor 49. We may use
\[
 \begin{array}{c|r}
 \text{Expression}&\text{Envelope constant}\\\hline
 V_j&49\\
 W&49(1.5)^3=165.375\\
 \mathcal E_l/w_l&
 49(1+4\sqrt{54}+4\cdot54+4\cdot54)<22658.
 \end{array}
 \tag{42}
\]

Here is why the scale bounds in (42) suffice. For a first-moment coefficient, the sum of its coefficient weights has expectation one after normalization. Size-biasing once by every \(\rho_i\) increases these expectations by at most \(\prod_i(1+2/w_i)\le3.375\). For the second-moment transition, the sum of each relevant row's coefficient weights is bounded in expectation by the rank-one Wishart second moment \(\prod(1+2/w_i)\). One can see this by using the input vector \((3,1,1,1,1)\) for a fixed unit rank-one test matrix, which dominates the all-ones input componentwise. The prefix and suffix indices are disjoint. Multiplication by \(\sigma^2\le16\) gives 54, and Cauchy–Schwarz gives \(\sqrt{54}\) for the linear-in-\(t\) term. Finally the expansions of \(Z,bA,R,A^2,AT,U,T^2\) have absolute coefficient sums at most four.

The following are error bounds **as multiples of the envelope constants**.

### A. Log-scale discretization

Use Poisson summation on the \(K\)-dimensional \(y\)-lattice.

For a nonzero Fourier index, choose a coordinate with largest absolute index and move that coordinate by imaginary distance \(\delta=0.43\), with the sign giving Fourier decay. Rotate the \(a\) contours by the opposite phase so that \(ta\) stays real.

A direct justification of this contour bound is to first substitute the real logits \(z=ta\) in the slot integral. Its continuation then has the factor
\[
 t^{-m-j}\exp(-\|z\|^2/(2t^2))
\]
for a monomial of Gaussian degree \(j\le4\). It is analytic for \(|\arg t|<\pi/4\). All the remaining softmax factors are evaluated at real \(z\).

The shifted Gaussian and chi integrals increase the envelope by at most
\[
 (\cos(2\delta))^{-(w_i+4+m+4)/2}
 \le(\cos(0.86))^{-44}.
\]
The \(4\) added to \(w_i\) covers every scale exponent, including explicit powers of \(t\).

Thus the relative-to-envelope aliasing bound is
\[
 (\cos(0.86))^{-44}
 \sum_{n\ge1}\big[(2n+1)^3-(2n-1)^3\big]
 e^{-2\pi n(0.43)/0.06}
 <1.06\,10^{-10}.
 \tag{43}
\]

The contour integrals decay at both ends since all the real parts of the relevant Gaussian and gamma exponents are positive.

### B. Log-scale truncation

Under any normalized size-biased law needed here, the chi degrees are between \(w_i\) and \(w_i+4\), allowing half-integer size-bias exponents for the explicit \(t\) term.

For \(R_i=h_i/\sqrt{w_i}\),
\[
 \mathbb ER_i^{-3}\le2^{3/2}\sqrt\pi,\qquad
 \mathbb ER_i^{28}\le\prod_{j=0}^{13}\frac{4+j}{2}.
\]
The maxima follow from the gamma moment formula; for the negative moment one can also use convex ordering of normalized chi-square averages.

These bounds apply to the full discrete lattices with an additional multiplicative error below \(10^{-9}\), by the one-dimensional contour argument for (39), using \(\delta=0.4\) and maximum gamma shape 48.

Apply Markov's inequality to the product at the lower and upper cutoffs \(e^{-10}\) and 26. The bounds are less than \(1.2\,10^{-11}\) and \(1.14\,10^{-11}\). Apply the same inequalities separately at the individual-coordinate cutoffs. Summing all these errors gives less than
\[
 3\,10^{-11}.
 \tag{44}
\]

### C. Auxiliary \(c\)-integral discretization

At fixed real Gaussian vector, the normalized \(c\)-integrand for each assignment is a translated log-gamma density of shape \(D\).

Its Fourier transform in absolute value is
\[
 \frac{|\Gamma(D+i\omega)|}{\Gamma(D)}.
\]
For \(H\le0.30,\ D\le4\), its nonzero lattice Fourier sum is bounded by
\[
 2\sum_{n\ge1}
 \sqrt{\frac{\pi\omega_n}{\sinh(\pi\omega_n)}
 \frac{\prod_{j=1}^3(j^2+\omega_n^2)}{36}}
 <1.85\,10^{-10},
 \quad \omega_n=2\pi n/0.30.
 \tag{45}
\]

For \(H>0.30\), use the independent Gaussian sample mean \(\bar a\) and centered deviations. Every softmax weight is invariant under a common shift of the \(a_i\). The translation of the log-gamma density by \(t\bar a\) contributes a Gaussian Fourier factor
\[
 e^{-\omega^2t^2/(2m)}.
\]
The degree-four Gaussian polynomial contributes an envelope multiplier bounded by \((1+(\omega t/m)^2)^2\), by shifting the sample-mean Gaussian contour. Since \(H\le0.75t/\sqrt m\), the total nonzero Fourier sum is below \(2\,10^{-12}\).

This is the reason the \(c\)-step can grow with \(t\).

### D. Gaussian slot discretization

Apply Poisson summation to all the \(a\) coordinates at fixed lattice \(c\). For each nonzero Fourier coordinate, move its Gaussian contour by imaginary distance \(s\), in the appropriate direction.

Use
\[
 s=5\quad(t\le0.25),\qquad s=1.4/t\quad(t>0.25).
\]
In both cases \(ts<\pi/2\). The modulus of the shifted Laplace factor is controlled by replacing \(u\) in its negative exponential by \(u\cos(ts)\).

The previously used log-gamma density has integral one and maximum below one, so the sum of its values times any lattice step \(H\) is at most \(1+H\). This follows by bounding the sum on each side of its mode by the corresponding integral plus the mode contribution.

Summing over all Fourier indices gives the relative-to-envelope bound
\[
 \boxed{
 (1+H)(1+s^2)^2\sec^4(ts)
 \left[
 \left(1+\frac{2e^{s^2/2}}{e^{2\pi s/\eta}-1}\right)^m-1
 \right].
 }
 \tag{46}
\]
The factor \((1+s^2)^2\) controls the degree-four Gaussian polynomial.

Substituting the four ranges of the grid, with \(m\le16\) and \(t\le4e^{3.24}<103\), bounds (46) by \(9\,10^{-11}\). For the last range one can split at \(t=3\), using \(H<1.6\) on the first interval and \(H<55\) on the second.

### E. Slot truncation

Here are conservative bounds for the remaining tails. They can be obtained on the discrete Gaussian grid by exponential tilting. The mass of a shifted Gaussian lattice of step at most \(0.58\) differs from one by at most \(2\sum_{n\ge1}e^{-2\pi^2 n^2/0.58^2}\); its first four tilted moments follow by differentiating that series.

* For \(|a_i|>9\), tilt coordinate \(i\) by \(9\) or \(-9\). The union bound with \(B_a\) gives at most \(32\cdot7200\cdot56 e^{-40.5}/49<7\,10^{-13}\).
* Below the lower \(c\) cutoff, \(S e^c\le m e^{-19}\) on the retained Gaussian grid. Since \(D\ge2\), the omitted geometric tail is bounded by \(56m^2e^{-38}<5\,10^{-13}\).
* Above the upper \(c\) cutoff, either all coordinates are below \(-9/\sqrt m\), or \(Se^c>e^4\). The first event is bounded by tilting all \(m\) Gaussians by \(-9/\sqrt m\), giving \(e^{-40.5}\) times a degree-four moment. For the second use \(e^{-v}\le e^{-0.9e^4}e^{-0.1v}\) for \(v>e^4\). The same bound handles dropping \(x>4\).
* In the negative \(x\) truncations, the error in \(g_0\) is bounded by \(e^{-34}\). For a dropped positive-\(k\) factor remove one power of \(u\) when \(k=1\), and \(k-1\) powers when \(k\ge2\), retaining at least one total power in the log-gamma integral. The removed factor is at most \(e^{-34}\). Summing the choices of removed labels and slots bounds the error by \(16m(1+H)e^{-34}\), with an immaterial multiplier \(e^{m e^{-34}}\) for the \(g_0\) replacements.

Together these contributions are below \(4\,10^{-11}\) times the envelope.

### F. Combined accuracy

Adding (43)–(46) and the truncation estimates, allowing for their products, gives a mathematical quadrature error below \(6\,10^{-10}\) times the envelope.

For floating-point evaluation, my additional arithmetic hypotheses are round-to-nearest precision of at least 53 significand bits, elementary-function relative error at most \(25\cdot2^{-53}\) on the retained arguments, and sufficient exponent range or scaling to suppress underflow error. A scaled representation can be used for arbitrarily small positive \(\sigma\). The grids can be defined with exact integer cutoffs.

One conservative roundoff allowance is \(3\,10^{-10}\) times the envelope. Here are details for reproducing that allowance.

* Form (39) directly from its exponent and gamma prefactor, with the latter precomputed for each width. With \(|y|\le10.02,\ e^{2y}<55\), the relative error per weight is bounded by \(10^5\) units of roundoff, including the error propagated through the outer exponential.
* In the slot quadrature the retained \(u\) is below 55. Forming \(e^c e^{ta}\) and then \(e^{-u}\) costs at most \(4\cdot10^4\) units of relative roundoff per factor, including the grid error. The \(t\ge1\) branch uses the exact integer index of \(x/0.23\). Gaussian and polynomial factors cost less than \(10^4\) additional units per slot.
* A product contains at most 16 slot factors. Positive Gaussian sums have at most 8100 entries and the scale convolutions at most 401 entries per inner sum. Expanding signed combinations before applying the roundoff bound, and adding the remaining polynomial, prefactor and summation operations, gives fewer than \(2\cdot10^6\) accumulated units of roundoff along a term. The usual product bound \(nu/(1-nu)\), \(u=2^{-53}\), is below \(2.23\,10^{-10}\).

The absolute sum used for this last estimate is bounded with \(B_a\) by the same positive quadrature estimates, applied to the polynomial envelope itself. This avoids assuming relative accuracy for a cancellation such as the one in \(A^2=S_{1,2}^2-2S_{1,2}b^2+b^4\).

Allowing extra margin, use \(1.3\,10^{-9}\) times (42) as the absolute error bound.

For conversion to relative error, \(P\ge1/m\). Also, conditional on the centered Gaussian deviations, \(b=\bar a+\text{constant}\) and \(A\) is independent of \(\bar a\). Hence
\[
 \mathbb E_a b^2\ge1/m,\quad
 \mathbb E_a(b+tA)^2\ge1/m,\quad
 \|p+tJa\|^2\ge1/m.
\]
Equations (6), (18), (23) and Jensen's inequality give
\[
 V_j\ge1/m,\qquad
 \mathcal E_l/w_l\ge1/m,\qquad W\ge1/m^2.
\]

The resulting worst-case bounds are

| Quantity | Absolute error bound | Relative error bound |
|---|---:|---:|
| \(V_j\) | \(6.37\,10^{-8}\) | \(1.02\,10^{-6}\) |
| \(\mathcal E_l/w_l\) | \(2.95\,10^{-5}\) | \(4.72\,10^{-4}\) |
| \(W\) | \(2.15\,10^{-7}\) | \(5.51\,10^{-5}\) |
| \(\mathbb E\operatorname{out}^4\) | \(6.45\,10^{-7}\) | \(5.51\,10^{-5}\) |

In particular the largest relative-error bound is less than half the requested \(10^{-3}\). A symmetric enclosure using that error bound also has relative width below \(10^{-3}\).

## 9.5 Operation count

I count scalar additions, multiplications, divisions and fused multiply-adds at their ordinary scalar costs, counting a fused multiply-add as two operations. This is an algorithmic count, excluding indexing, memory traffic and interpreter overhead.

Exponentials can be costed at 24 scalar operations using range reduction by multiples of \(\log(2)/16\), a 16-entry table, a split range-reduction constant and a degree-eight Taylor polynomial on \(|r|\le\log(2)/32\). The Taylor remainder is below \(3.1\,10^{-21}\). The exponent reconstruction is a binary scaling. This construction is also sufficient for the elementary-function precision allowance above.

The following is a bound for computing **all requested moments together** for one set of parameters.

There are at most 221 log-scale nodes. Of these let \(d\) have \(t\ge1\); then \(d\le78\). At most 12 nodes lie in each of the two ranges \(0.25<t\le0.5\) and \(0.5<t<1\).

For the \(t<1\) branch, the maximum counts of \(c\) nodes and \(a\) nodes in its three ranges are respectively
\[
 (90,31),\quad(103,45),\quad(128,91).
\]
Thus the number of scalar pairs is bounded by
\[
 N_s=(197-d)90\cdot31+12(103\cdot45+128\cdot91).
\]

For \(t\ge1\), the number of \(c\) nodes is bounded by
\[
 N_c\le\min(222d,8006).
\]
For reproducibility, the latter bound follows by taking the maximum over the fifteen integer values of \(m=2,\ldots,16\) of the sum, for \(j=0,\ldots,77\), of
\[
 1+\left\lfloor
 \frac{23+9(1+1/\sqrt m)e^{0.06(j+1)}}
 {0.23\max(1,\lfloor0.75 e^{0.06j}/(0.23\sqrt m)\rfloor)}
 \right\rfloor .
\]
Each such log interval contains at most one node.

In the high-\(t\) branch, the three retained \(x\)-array lengths for groups \(k=0,1,2\), \(k=3\), and \(k=4\) are at most 166, 92 and 68. They have respectively 9, 5 and 3 moment arrays.

The main operation bound is therefore
\[
 \begin{aligned}
 &64N_s+2N_c(9\cdot166+5\cdot92+3\cdot68)\\
 &\quad+240\{(197-d)90+12(103+128)+N_c\}\\
 &\hspace{15mm}\le81{,}807{,}936 .
 \end{aligned}
 \tag{47}
\]
The 64 covers the exponential, powers, and 17 moment accumulations at a small-\(t\) pair. The 240 covers assembling (37)–(38) at a \(c\) node, including powers of \(g_0\).

The remaining operations can be bounded as follows.

| Work | Upper bound, millions of scalar operations |
|---|---:|
| Main quadrature (47) | 81.81 |
| Precomputed Gaussian and \(a^j\) arrays, prefix sums | 5.90 |
| Small-\(t\) exponential arrays and large-\(t\) shared kernels | 1.20 |
| Scale weights, gamma prefactors and grids | 0.25 |
| All scale convolutions | 5.15 |
| Transition coefficients and final combinations | 1.60 |
| **Total** | **95.91** |

For the convolution line, form at most nine first-pair convolutions of length 201 against 201, and at most 27 final convolutions of length 401 against 201, using direct summation. Even this unpruned count is sufficient.

For the Gaussian-array line, \(\sum_{t\ge1}9t/0.23<68{,}630\), so fewer than 158,000 Gaussian grid entries are needed across both branches.

The operation budget is met with approximately **4.09 million operations of margin** under the stated model. The bound is for the specified compact implementation with shared tables. A literal expansion of all slot indices in (25), or a general-purpose symbolic implementation, need not meet it. The numerical experiments used vectorized Python for checking the formulas, without measuring hardware instruction counts.

# 10. Independent checks and falsification tests

I made the following checks using short, in-memory numerical calculations.

## 10.1 Plain Monte Carlo on the original matrices

Parameters were
\[
 m=3,\quad w=(4,5,6),\quad \sigma=1.25.
\]
I generated \(1{,}800{,}000\) independent chains in 300 batches of 6000, using NumPy's `default_rng(98401)`.

The simulation generated the original \(X_l,u,\nu\) directly. It used the original backward formulas and integrated the independent factor \(\gamma^2\) exactly. It did not use the rotation to generate the samples.

Standard errors below are estimated from the batch means.

| Quantity | Reduction | Direct MC | MC standard error |
|---|---:|---:|---:|
| \(V_0\) | 0.486677 | 0.486973 | 0.000125 |
| \(V_1\) | 0.557282 | 0.558054 | 0.000371 |
| \(V_2\) | 0.618241 | 0.619616 | 0.000613 |
| \(V_3\) | 0.671544 | 0.673463 | 0.000883 |
| \(Q\) | 0.292421 | 0.292499 | 0.000920 |
| \(W\) | 1.705471 | 1.724075 | 0.008897 |
| \(\operatorname{out}^2\) | 0.671544 | 0.673943 | 0.001585 |
| \(\operatorname{out}^4\) | 5.116412 | 5.175031 | 0.071564 |
| \(\mathcal E_1\) | 2.947142 | 2.945436 | 0.003647 |
| \(\mathcal E_2\) | 4.285886 | 4.289282 | 0.006091 |
| \(\mathcal E_3\) | 5.903416 | 5.901588 | 0.011350 |

The cross terms were checked separately.

| Map | Reduction | Direct MC | MC standard error |
|---:|---:|---:|---:|
| 1 | 0.386614 | 0.386684 | 0.000846 |
| 2 | 0.383104 | 0.384369 | 0.001399 |
| 3 | 0.253220 | 0.252346 | 0.001608 |

The largest discrepancy across all 20 quantities checked, including the separate values and logits contributions, was 2.38 estimated standard errors.

The Monte Carlo check is a falsification test. Its sampling precision is substantially lower than the deterministic quadrature's error target.

## 10.2 Independent Stein check

At \(m=3,\ t=0.72\), I separately generated the polynomials using (25)–(26) and compared their Monte Carlo means with the pre-Stein quadrature, using 800,000 independent Gaussian vectors.

For all twelve statistics in (36), the largest standardized discrepancy of the Stein-reduced Monte Carlo means was 1.29 standard errors. The maximum generated degree was eight.

Some reproducible targets at these parameters are
\[
 \begin{array}{c|r}
 P&0.424558019\\
 b^2&0.646896650\\
 Z&0.100673402\\
 bA&0.295102362\\
 R&0.118765869\\
 A^2&0.294767684\\
 AT&0.220961233\\
 U&0.188673509\\
 T^2&0.337919134\\
 Pb^2&0.317850490\\
 b^4&1.411770990\\
 P^2&0.187035171
 \end{array}
\]

## 10.3 Direct differentiation check

I compared every entry of \(G_l\) with centered finite differences of \(\gamma\,\operatorname{out}\), using step \(10^{-5}\), \(m=3\), \(\sigma=1.25\), and four width configurations.

| Widths | Maximum absolute gradient discrepancy |
|---|---:|
| \(4,5,6\) | \(1.94\,10^{-12}\) |
| \(1\) | \(2.97\,10^{-12}\) |
| \(1,3,1\) | \(1.42\,10^{-12}\) |
| \(3,1,2\) | \(4.67\,10^{-11}\) |

These checks include the \(1/w_l\) conversion in (12) through the underlying matrix-gradient formula.

## 10.4 Quadrature refinement

I halved the log-scale, auxiliary-integral and Gaussian-slot mesh sizes and recomputed the results for the width configurations in Section 8, the small Monte Carlo example, and the \(\sigma=0.01\) example. The maximum absolute change among the evaluated outputs and gradient components was below \(10^{-11}\).

Useful additional tests for an implementation are:

1. Set every width to one. All the \(e_l\)'s must vanish, leaving only the first square of (23).
2. Set \(K=1\). Then \(d_1=1,\ e_1=w_1-1,\ F_0=U\), and
   \[
   \mathcal E_1=w_1\mathbb EP+
       2\mathbb E[tZ]+\mathbb E[t^2R]
       +\sigma^2(w_1-1)\mathbb E[\rho_1 U].
   \]
3. At \(m=2\) verify \(R=AT\) and \(U=T^2\) sample by sample, using the rank-one structure of \(J\).
4. Check (34)–(35) as \(\sigma\) decreases.
5. Compare the two versions of size-biasing in (11). Applying both the increased degrees and the original explicit \(t^{2q}\) is a detectable normalization error.
6. Compare a direct calculation with the cross term removed against Section 8.3. The resulting discrepancy is much larger than numerical error.

These checks exercise the shared-\(\nu\) dependence, the prefix and suffix indexing, the transition-matrix orientation, the fourth-moment factor, and the Gaussian size-bias constants independently.

## Referee (2026-12-13)

Separate Opus referee: Stein tables generated by code and evaluated with the certified evaluator, against direct Monte
Carlo of the executed pool op (float64 autograd).

| Claim | Verdict |
|---|---|
| Part 1: (1), (5), (6), Stein sums (8)-(10); E out² = E‖Σ dv_j L_j‖² = V_K | ACCEPT |
| Part 2: d_l, e_l (17), cross term (20)-(21), energies (22)/(23), E‖G_l‖² = E_l / w_l (12) | ACCEPT |
| Stein recursion and finite sums (25)-(30) | ACCEPT |
| Correction 1: Q is not the logits' part of the top map's gradient, which is (24) | ACCEPT (Q is W_z's column energy, as 4e00843 uses it) |
| Correction 2: E out⁴ = 3 E (pᵀCp)² (33) | ACCEPT |
| Part 3: softmax degree ≤ 8, chi shifts ≤ 8, within P475's hypotheses | ACCEPT WITH FIX F1 |
| Part 4: W = E (pᵀCp)² (31)-(32); zero-scale limits (34)-(35) | ACCEPT |
| Section 9 (own quadrature) | not refereed (not needed) |

**F1.** P475's enclosure is absolute (per law 7e-12 max|b| + 2^-52 max|b| + 2^-500); "relative width ≤ 2e-4" was an
outcome for Q, not a guarantee, and single lines can be wide (the parallel-logits line alone: 2.2e-3 at m = 2, widths
(4, 4, 4), σ = 4). Sum each total into one collected polynomial per chi law before the Bernstein step, and check the
enclosure's width wherever it is used. With it, totals' relative widths ≤ 1.4e-5 (E_l), 2.5e-5 (Q) in every case run.
Still uncovered: the overlap (P475 C4).

MC falsification at m = 4, widths (16, 32), K = 2 (e.g. σ = 1: V_2 0.42580(27) vs 0.425679; E_2 19.355(13) vs
19.366818; Q 0.20245(15) vs 0.202647; W 0.25308(43) vs 0.252810): ~300 comparisons over 14 cases, |z| ≤ 2.4 after
reruns.

**Surviving formulas** (x_j ~ χ²_{w_j}, ρ_j = x_j / w_j, λ_j = 1 − 1/w_j, t = σ ∏ √ρ_j, p = softmax(t a); a term
(c(x), s, e, f) is c · t^s · σ^{2e} · f):
- β_l = ∏_{i≤l} λ_i; α_l = Σ_{j≤l} (1/w_j) ∏_{i<j} ρ_i ∏_{j<i≤l} λ_i. d_l = ∏_{i>l} λ_i + Σ_{j>l} (w_l / w_j)
  ∏_{i=l}^{j−1} ρ_i ∏_{i>j} λ_i; e_l = (w_l − 1) ∏_{i>l} λ_i; r_l² = ∏_{i=l}^{K} ρ_i; q_j row 4 of
  M_{w_j}(x_{j−1})…M_{w_1}(1), q_0 = (0, 0, 0, 1, 0); s row 5 of the full product.
- V_K: (β_K, 0, 0, P), (α_K, 0, 0, b²). E out² and the value map's energy are V_K.
- E_l (α, β at l − 1): ((d+e)β, 0, 0, P), ((d+e)α, 0, 0, b²), (2dβ, 1, 0, Z), (2dα, 1, 0, bA), (dβ, 2, 0, R),
  (dα, 2, 0, A²), (r_l² e_l q_{l−1,i}, 0, 1, F_i), F = (A², R, AT, U, T²).
- Q: (q_{K,i}, 0, 0, F_i). W: (s₁, 0, 0, b⁴), (s₂ + s₃, 0, 0, Pb²), (s₄ + s₅, 0, 0, P²); kurtosis 3W / V_K².
- Stein tables ⟨S(f)⟩ (P_k = Σ p_i^k): b² → P2 + t²(1 − P2 − 6P3 + 6P2²); Z → t(P2 − 4P3 + 3P2²); bA → t(1 − 10P3 +
  9P2²) + t³(78P4 − 14P3 − P2 + 9P2² − 132P2P3 + 60P2³); Pb² → P2² + t²(P2 + 4P3 + 8P4 − 5P2² − 28P2P3 + 20P2³);
  b⁴ → 3P2² + t²(6P2 + 24P3 + 48P4 − 30P2² − 168P2P3 + 120P2³) + t⁴(1 + 2P2 − 4P3 − 114P4 − 500P5 + 3P2² + 232P2P3
  + 1280P2P4 + 540P3² − 120P2³ − 2160P2²P3 + 840P2⁴); P → P2; P² → P2²; A², R, AT, U, T² as P471's.
- Checks: σ → 0: V_l = 1/m, E_l = w_l/m, W = ∏(1 + 2/w_j)/m², Q = (35); m = 2: R = AT, U = T²; K = 1: E_1 = w₁E[P] +
  2E[tZ] + E[t²R] + σ²(w₁ − 1)E[ρ₁U].

Engine relevance (indicative): at m = 4, (16, 32) the i.i.d.-logit reading ⟨P⟩_σ is V_K × 0.953, 0.921, 0.923, 0.936 at
σ = 0.5, 1, 2, 4.
