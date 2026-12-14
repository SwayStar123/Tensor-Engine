# P482 — Smooth scalar feedback on the Dyck region

## 0. Verdict and statements

| Part | Verdict | Statement |
|---|---|---|
| A | **PROVED** | The parametrised transition, backward and cancellation invariants hold. Derivative weights must include the weights of lower derivatives. |
| B | **REFUTED as literally stated, PROVED with closed centres** | Positivity at every attained finite-profile centre does not imply a uniform pivot floor. Positivity at every point of the closure of the centres does. |
| C | **PROVED with the corrected hypotheses** | A uniform induction is obtained by adjoining the Gaussian transition parameters to the parameter cube. The empirical Stein invariant needs an additive sampling weight. |
| D | **REFUTED under the literal hypotheses, PROVED with the corrections below** | The corrected theorem has an explicit every-order bound. Local boundedness of scalar maps alone also requires a measurability qualification. |

I use the simple-usage convention in which a matrix is used at most once in each orientation. Thus a returning use has at most one earlier opposite use. This is the convention under which the scalar pivot, scalar Stein coefficient and the support criterion in the question are valid. Section 2.4 explains the problem with allowing repeated uses in the same orientation.

The proof below gives an alternative to differentiating the random empirical recursion. Its main intermediate object is a population law with **independently specified transition parameters**. This permits the use of ordinary differentiation of Gaussian densities even when the scalar maps are merely continuous.

### 0.1 Corrected hypotheses

Let \(I=D_R\), assumed nonempty. For an instruction \(j\), write

\[
\mathcal C_j
 =
 \overline{\{\theta^*_{<j}(n):n\in I\}}.
\]

Only the scalar coordinates available at instruction \(j\) occur in this definition.

For a class prefix, delete the coordinates whose population pivots are identically zero, and insert zero in those positions when evaluating a gate. Write \(\lambda_{\mathrm{act}}\) for Lebesgue measure on the remaining coordinates. In dimension zero it is the unit mass on the empty tuple.

Use the following version of (Z).

* **Inactive case.** There is an open neighbourhood \(U_j\) of \(\mathcal C_j\) on which
  \[
  \phi_j(\,\cdot\,;\eta)=0
  \quad\lambda_{\mathrm{act}}\text{-a.e.}
  \]
  for every \(\eta\in U_j\).
* **Active case, (F3′).** For every \(\eta\in\mathcal C_j\),
  \[
  \lambda_{\mathrm{act}}\{u:\phi_j(u;\eta)\ne0\}>0.
  \]

The active coordinates in this definition are determined inductively by the earlier instructions.

For each scalar map, let \(\mathcal C^\Phi_\ell\) be the closure of its population input tuples. Require continuity on an open neighbourhood \(U^\Phi_\ell\) of this compact set. Require Borel measurability of the scalar maps for the ordinary-probability formulation. Without global Borel measurability the result below holds in outer probability.

These are the only corrections to (F0)–(F2) and (Z) used in the proof.

### 0.2 Corrected Lemma 3.1

**PROVED.** Suppose the earlier active pivots have uniform positive floors, the earlier inactive coordinates are zero, the earlier transition coefficients are bounded, and the earlier scalar centres are bounded. Then

\[
\boxed{
\inf_{n\in I}q_j^*(n)>0
\quad\Longleftrightarrow\quad
\forall\eta\in\mathcal C_j,\quad
\lambda_{\mathrm{act}}\{\phi_j(\cdot;\eta)\ne0\}>0.
}
\tag{1}
\]

The proof, including an explicit choice of the floor, is in Sections 5 and 6.

### 0.3 Corrected Theorem 3

**PROVED.** Assume the corrected hypotheses above. For every admissible test \(f\), every \(\varepsilon>0\), and every real \(s\ge0\), there is an explicitly defined finite number \(B\), given in (68), such that

\[
\boxed{
\begin{aligned}
\mathbb P_n\Big(
&\left|\operatorname{Ave}_c f(u_i;\widehat\theta)
   -\int f(u;\theta^*(n))\,d\mu^*_{c,n}(u)\right|
      \ge\varepsilon\\
&\quad\text{or}\quad
\max_{\ell\le L}|\widehat\theta_\ell-\theta^*_\ell(n)|
      \ge\varepsilon
\Big)
\le B\nu(n)^{-s}
\end{aligned}
}
\tag{2}
\]

for every \(n\in D_R\).

The constant is uniform in the profile. Its functional inputs are the polynomial envelopes of the gates and tests, compact scalar-map bounds, compact continuity moduli, zero-neighbourhood radii, and the positive support integrals in (32). No quantitative regularity of the scalar maps beyond their compact continuity moduli is needed.

The more general uniform test statements are (51)–(54).

---

## 1. Notation and the exact transition

Use \(K\) for the number of vector instructions. The execution order contains \(K+L\) instructions after including the scalars.

For a vector instruction \(j\), write \(b(j)\) for its source class, \(c(j)\) for its output class, and \(\operatorname{in}(j)\) for the set of earlier coordinates read by its gate. Write \(t(j)\) for its earlier opposite use when one exists.

All row norms below are \(\ell^1\) norms. Put

\[
r(u)=1+\|u\|_1,\qquad
r(u,v)=1+\|u\|_1+\|v\|_1.
\]

Parameter distances are \(\ell^\infty\) distances.

### 1.1 The ratio convention

Suppose the first use \(t\) is from \(c\) to \(b\), and the returning use \(j\) is from \(b\) to \(c\). Define

\[
\gamma_t=\sqrt{n_b/n_c}.
\]

This is the ratio on the earlier edge whose output is being used in the Stein contraction.

With fan-in normalisation, the returning coefficient is

\[
a_j^*
 =\gamma_t
   \frac{\int z_t\phi_j(u;\theta^*)\,d\mu_b^*}
        {q_t^*}.
\tag{3}
\]

The corresponding conditional mean on class \(c\) is

\[
m_j^*(u)=a_j^*\phi_t(u;\theta^*).
\]

Formula (3) fixes the orientation of all path and tree products below. If an edge is named by its returning use instead, its ratio in (3) must be the reciprocal of that use's target/source ratio.

For a fresh use the mean is zero. If the earlier opposite gate is inactive, the mean is zero. If the current gate is inactive, the new coordinate is zero.

In simple usage,

\[
q_j^*=\int\phi_j(u;\theta^*)^2\,d\mu_{b(j)}^*(u).
\tag{4}
\]

There is no earlier same-orientation input subspace to regress out.

### 1.2 Conditional Gaussian calculation

Let \(A\) have independent \(N(0,1)\) entries, let \(x\in\mathbb R^{n_c}\) be the first input, and write

\[
z_t=Ax/\sqrt{n_c}.
\]

When \(x\ne0\), conditioning on this observation gives

\[
A=\sqrt{n_c}\frac{z_tx^\top}{\|x\|_2^2}
      +\widetilde A(I-P_x),
\qquad
P_x=\frac{xx^\top}{\|x\|_2^2}.
\]

Here \(\widetilde A\) is an independent standard Gaussian matrix in the conditional representation. Consequently, for the returning input \(y\),

\[
\frac{A^\top y}{\sqrt{n_b}}
 =
 \gamma_t
 \frac{\operatorname{Ave}_b(z_ty)}
      {\operatorname{Ave}_c(x^2)}x
 +\sqrt{\operatorname{Ave}_b(y^2)}(I-P_x)g.
\tag{5}
\]

The vector \(g\) is conditionally standard Gaussian.

For \(x=0\), the earlier observation imposes no restriction and the coefficient and projection are zero.

This calculation remains valid for adaptive inputs. At the first use, condition on the preceding transcript. The input is then fixed. Orthogonal Gaussian decomposition separates the observed component and the residual component. Subsequent instructions before the returning use are measurable functions of the observed component, the preceding transcript and other independent matrices. Conditioning on their outputs preserves the conditional residual distribution. This proves (5) by induction over the intervening transcript.

The empirical quantities in (5) will be denoted by \(\widehat q_j,\widehat a_j\).

---

## 2. Counterexamples to the uncorrected assertions

### 2.1 Finite-centre positivity does not imply Lemma 3.1

**REFUTED.**

Take independent-width classes \(c,b,d\). Execute

\[
z= A\mathbf1/\sqrt{n_c},
\qquad
x= A^\top z/\sqrt{n_b}.
\]

Introduce the two moments

\[
\widehat\theta_1=\operatorname{Ave}_b z,
\qquad
\widehat\theta_2=\operatorname{Ave}_c(x+\widehat\theta_1).
\]

Writing \(r_n=\sqrt{n_b/n_c}\), the population centres are

\[
\theta_1^*=0,\qquad \theta_2^*=r_n.
\]

Use a fresh matrix with constant gate

\[
\phi(u;\eta)=(\eta_2)_+^6.
\]

There are two scalars. The gate is \(C^3\), satisfies the required local polynomial bounds and has positive support at every finite-profile centre. Its pivot is

\[
q^*(n)=r_n^{12}.
\]

Take

\[
n_b=N,\qquad n_c=N^3,\qquad n_d=N.
\]

The only nontrivial returning ratio is \(1/N\), so these profiles belong to \(D_1\). Nevertheless,

\[
q^*(n)=N^{-12}\longrightarrow0.
\]

The missing centre is \(\eta_2=0\).

### 2.2 The same example disproves the tracking conclusion

**REFUTED.**

The exact identity

\[
\widehat\theta_2
 =
 \operatorname{Ave}_b z+
 \frac1N\operatorname{Ave}_b z^2
\]

follows from the definition of \(x\).

The entries of \(z\) are independent standard Gaussians. Therefore

\[
\mathbb P\{\widehat\theta_2<0\}
 \ge
 \mathbb P\{G<-1\}-N^{-1/2},
\qquad G\sim N(0,1).
\tag{6}
\]

Indeed, intersect the event
\(\operatorname{Ave}_b z<-N^{-1/2}\) with
\(\operatorname{Ave}_b z^2<\sqrt N\), and use Markov's inequality on the complement of the second event.

On this event the final empirical output vanishes identically. Its population law is a nondegenerate Gaussian at every finite profile.

The test \(f(y)=\mathbf1_{\{y=0\}}\) has empirical average one on this event and population expectation zero. It satisfies (F1).

The probability in (6) stays bounded away from zero. This disproves (2) under finite-centre positivity alone.

Adding the moment \(\operatorname{Ave}_d\mathbf1_{\{y=0\}}\) also disproves the scalar conclusion. With three scalars the chosen gate is still \(C^{L+1}\).

The inactive alternative also needs a neighbourhood of the closed centre set. Replacing the gate by \((-\eta_2)_+^6\) makes it zero in a neighbourhood of every attained centre. On the event in (6) the empirical output is nondegenerate, while the population output is zero.

### 2.3 Measurability

**REFUTED for ordinary probability without a measurability convention.**

Let the first scalar be a Gaussian sample mean with centre zero. Let \(V\subset[2,3]\) be a set that is not Lebesgue measurable, and set \(\Phi=\mathbf1_V\).

This map is locally bounded and continuous near its population input zero. Its evaluation on a nondegenerate Gaussian sample mean need not be measurable, even for the completed probability space.

For the outer-probability formulation, replace each scalar map outside its continuity neighbourhood by zero. The resulting Borel program agrees with the original program on the good event constructed below. The failure set of the original program is contained in the measurable failure set of the modified one.

### 2.4 Why simple usage and active support matter

**REFUTED under a broader usage convention.**

If the same matrix can be used twice in the same orientation, use the gates \(1\) and \(1+\theta\), where \(\theta\) is the sample mean of the first output. The second population gate is identically one at its centre. Its residual pivot after regression on the first input is zero.

The empirical outputs satisfy

\[
z_2=(1+\widehat\theta)z_1.
\]

Population equality \(z_2=z_1\) holds almost surely, while empirical equality has probability zero for each row. The equality indicator disproves tracking.

There is a separate support issue even without matrix reuse. If an earlier coordinate is identically zero, the gate \(\phi(u)=u_1\) may have positive support in the ambient Euclidean space and zero pivot. This explains the active-coordinate convention.

---

## 3. Explicit path weights

The following definitions give a recursive implementation of the refocusing sums. They also specify the additive empirical weight used later.

For a vector \(b=(b_1,\ldots,b_K)\) of nonnegative numbers define the strictly upper triangular matrix

\[
E^b_{vi}
 =
 b_i\mathbf1_{\{t(i)\text{ exists},\ v\in\operatorname{in}(t(i))\}}.
\]

Entries joining different row classes are zero. Define

\[
D^b=I+E^b+(E^b)^2+\cdots+(E^b)^K.
\tag{7}
\]

Use the appropriate principal prefix for a shorter program. Thus \(D^b_{tv}\) is the sum of weights of directed paths from \(t\) to \(v\), including the empty path.

Define the population refocusing weights \(P_i\) recursively by

\[
P_i=
\begin{cases}
0,&t(i)\text{ absent},\\[2mm]
\displaystyle
\gamma_{t(i)}
\sum_{v\in\operatorname{in}(i)}D^P_{t(i),v},
 &t(i)\text{ present}.
\end{cases}
\tag{8}
\]

All entries on the right use earlier instructions. Keeping a zero gate's formal edges in (8) is harmless.

Expanding (8) distributively gives the refocusing-tree monomials with multiplicity. Let \(N_i\) be the integer obtained from this expansion by replacing every ratio by one. Put

\[
W=1+R\max_{i\le K}N_i,\qquad
D=(1+KW)^{K+1}.
\tag{9}
\]

An empty maximum is zero. Then \(P_i\le W-1\) on \(D_R\).

Define

\[
\rho_c=\sqrt{\nu/n_c},\qquad
b_i=P_i+\rho_{c(i)}.
\tag{10}
\]

Consequently \(0< b_i\le W\).

For a row weight vector \(w\) define

\[
\mathcal W_t^b(w)=\sum_vD^b_{tv}w_v.
\]

### Lemma 3.1a — Path comparison

For \(0\le w_v\le2\),

\[
\mathcal W_t^b(w)
\le \mathcal W_t^P(w)+2KD^2\rho_{c(t)}.
\tag{11}
\]

For a returning use \(i\) with \(t=t(i)\),

\[
\gamma_t\mathcal W_t^b(2\mathbf1_{\operatorname{in}(i)})
\le 2P_i+2KD^2\rho_{c(i)}.
\tag{12}
\]

**Proof.** For \(a=P,b\), each row sum of \(E^a\) is at most \(KW\). The geometric sum in (7) has row sums at most \(D\).

Since \((I-E^a)^{-1}=D^a\), multiplication gives the exact identity

\[
D^b-D^P=D^b(E^b-E^P)D^P.
\]

On a class \(c\), the row sums of \(E^b-E^P\) are at most \(K\rho_c\). Taking row sums and using \(w_v\le2\) proves (11).

Multiply (11) by \(\gamma_t\), use (8), and use the identity

\[
\gamma_t\rho_{c(t)}=\rho_{c(i)}.
\tag{13}
\]

This proves (12). ∎

The additive \(\rho_c\) is essential. A centred unread Gaussian coordinate has a sample mean of order \(n_c^{-1/2}\) even when its population path weight for the constant test is zero.

---

## 4. Part A — Parametrised analytic invariants

### 4.1 The family predicate

Let \(X\) be a compact rectangle of parameters. All differentiability assertions on \(X\) mean restrictions of differentiable functions on an open neighbourhood of \(X\).

Let \(\mathcal J\) be a finite downward-closed set of multi-indices containing zero. Write

\[
\operatorname{POsc}_{X,\mathcal J}(A,p,w,F)
\]

when all the following hold.

1. \(F(u,x)\) is jointly Borel.
2. For every \(u\), the parameter function has continuous derivatives indexed by \(\mathcal J\).
3. For every \(\alpha\in\mathcal J\),
   \[
   |\partial_x^\alpha F(u,x)|\le A r(u)^p.
   \tag{14}
   \]
4. If \(u,v\) differ only at row coordinate \(j\), then
   \[
   |\partial_x^\alpha F(u,x)-\partial_x^\alpha F(v,x)|
   \le A w_j^\alpha r(u,v)^p.
   \tag{15}
   \]

Use the downward envelope

\[
\bar w_j^\alpha=\max_{\beta\le\alpha}w_j^\beta.
\tag{16}
\]

One may replace every weight by its minimum with two, using (14), before forming (16).

For the basic scalar family take
\(\mathcal J=\{\alpha:|\alpha|\le L+1\}\).

Two parameter tuples will be useful in the empirical proof.

* \(\theta\) specifies the gates inside the Gaussian transitions.
* \(\eta\) specifies the final test being integrated.

The transition coefficients and variances are additional real parameters. Use the index set

\[
|\alpha_\theta|\le L+1,\qquad
|\alpha_\eta|\le L+1,\qquad
|\alpha_{\rm aux}|\le 2K+L+1.
\tag{17}
\]

A gate depends only on \(\theta\). An external test depends only on \(\eta\). Thus (F1) supplies all the derivatives used in (17). The auxiliary derivatives are derivatives of positive-variance Gaussian kernels.

When \(L=0\), discard the parameter tuple and take \(\mathcal J=\{0\}\). Equations (14)–(15) are exactly `Osc`.

### 4.2 Parametrised Transition

An active transition has the form

\[
K_i^xF(u)
 =
 \int_{\mathbb R}F(u,y;x)\,
       p_{m_i(u;x),q_i}(y)\,dy,
\tag{18}
\]

where

\[
m_i(u;x)=b_i\lambda_i\phi_{t(i)}(u;\theta),
\quad
|\lambda_i|\le U_i,\quad
\ell_i/2\le q_i\le 2S_i.
\tag{19}
\]

Here \(U_i,S_i\ge1\) and \(0<\ell_i\le1\).

For a fresh transition or an inactive opposite input, use \(m_i=0\), omitting its coefficient parameter. For an inactive transition use

\[
K_i^xF(u)=F(u,0;x).
\tag{20}
\]

On other classes the operator is the identity.

In the population-only argument one can take \(b_i=P_i\). For the enlarged empirical family take (10).

The transition predicate consists of (18)–(20), the parameter bounds, and the gate envelopes below. Its law assertion is

\[
\int F\,d\mu_{i,x}=\int K_i^xF\,d\mu_{i-1,x}.
\tag{21}
\]

For fixed \(x\) this is the ordinary Gaussian extension. At zero variance the extension is the zero coordinate. No continuity in the row variable is assumed.

### 4.3 Explicit analytic constants

Choose integer gate degrees \(d_j\ge1\), and \(A_j\ge1\), such that every available parameter derivative through order \(L+1\) is bounded by \(A_jr^{d_j}\) on the relevant scalar rectangle. Their precise selection is in Section 6.

For a transition \(i\), set

\[
A_i'=A_{t(i)},\qquad d_i'=d_{t(i)}
\]

when a nonzero mean is allowed. Set both to one otherwise.

Define

\[
\begin{aligned}
N&=3(L+1)+2K+2,\\
G(p)&=2^p(1+(2p)!),\\
C_i&=1+WU_iA_i'+2S_i,\\
I_i&=2/\ell_i,\\
T_i(p)&=
2^N(2N)^N
(2WU_iA_i'I_i)^N(2N)!\,
C_i^pG(p+2N).
\end{aligned}
\tag{22}
\]

All degrees in this proof are nonnegative integers. The elementary moment estimate used throughout is

\[
\mathbb E(1+|G_0|)^p\le G(p),
\quad G_0\sim N(0,1).
\tag{23}
\]

Indeed \((1+x)^p\le2^p(1+x^p)\) for \(x\ge0\), and
\(\mathbb E|G_0|^p\le1+\mathbb E|G_0|^{2p}\) can be sharpened to
\(\mathbb E|G_0|^p\le\sqrt{\mathbb E|G_0|^{2p}}\le(2p)!\).
The bound also holds at \(p=0\).

Define the amplitude-degree transformation

\[
\mathscr T_i(A,p)
      =(AT_i(p),\ d_i'(p+N)).
\tag{24}
\]

For inactive and identity transitions the identity transformation is permissible. Using (24) for those transitions is a valid enlargement.

### Lemma 4.1 — Backward, one transition

**PROVED.** If \(F\) satisfies `POsc` on the extended row and \((A',p')=\mathscr T_i(A,p)\), then \(K_i^xF\) satisfies `POsc` with amplitude \(A'\), degree \(p'\), and weights

\[
v_j^\alpha
 =
 \bar w_j^\alpha+
 b_i\mathbf1_{\{j\in\operatorname{in}(t(i))\}}\bar w_i^\alpha.
\tag{25}
\]

Use zero for the second summand when the mean is zero.

**Proof.**

Write

\[
p_{m,q}(y)=(2\pi q)^{-1/2}
       \exp(-(y-m)^2/(2q)).
\]

For integers \(a,c\ge0\),

\[
\partial_m^a\partial_q^c p_{m,q}(y)
 =
 2^{-c}q^{-a/2-c}
 \operatorname{He}_{a+2c}((y-m)/\sqrt q)\,p_{m,q}(y).
\tag{26}
\]

This follows from the ordinary derivative of the Gaussian density and the heat equation
\(\partial_q p=\frac12\partial_m^2p\).

The sum of absolute coefficients of \(\operatorname{He}_h\) is at most \(h!\). For \(h=0,1\) the bound is one. The recurrence
\(\operatorname{He}_{h+1}=x\operatorname{He}_h-h\operatorname{He}_{h-1}\)
bounds the next coefficient sum by
\(h!+h(h-1)!=2h!\le(h+1)!\).

Every nonzero parameter derivative of the mean in (19) has absolute value bounded by

\[
WU_iA_i'r(u)^{d_i'}.
\]

For the interpolation
\(m_\tau=(1-\tau)m(u)+\tau m(v)\),
a derivative containing one \(\tau\)-derivative is bounded by

\[
2b_iU_iA_i'
\mathbf1_{\{j\in\operatorname{in}(t(i))\}}
r(u,v)^{d_i'}
\tag{27}
\]

when \(u,v\) differ only at \(j\). A derivative containing two \(\tau\)-derivatives of the mean vanishes.

The multivariate chain rule for an ordered list of at most \(N\) differentiations has at most \((2N)^N\) terms after assigning each partition block to \(m\) or \(q\). To see this, encode each block by its least element and assign a binary label to each block. The product rule with \(F\) adds at most \(2^N\) choices.

In each resulting density term, (26) gives a factor at most

\[
I_i^N(2N)!(1+|\xi|)^{2N},
\qquad y=m_\tau+\sqrt{q_i}\xi.
\]

The remaining product of mean derivatives is bounded by

\[
(2WU_iA_i')^N r(u,v)^{Nd_i'}.
\]

If one interpolation derivative is prescribed, retain the factor
\(b_i\mathbf1_{\{j\in\operatorname{in}(t(i))\}}\)
from (27) outside this estimate.

Further,

\[
1+\|u\|_1+\|v\|_1+|y|
\le C_i r(u,v)^{d_i'}(1+|\xi|).
\]

Combining these bounds with (23) proves the amplitude and degree in (24). It also supplies an integrable bound for every differentiated integrand. For differentiation in the original \(y\) variable, a local dominating function is obtained from
\[
(y-m)^2\ge y^2/2-m^2
\]
and the positive lower and upper bounds on \(q\). For fixed rows this gives a polynomial in \(|y|\) times \(e^{-y^2/(8S_i)}\), multiplied by a finite row-dependent constant. Dominated differentiation applies.

For the coordinate oscillation split the difference into

\[
\begin{aligned}
&\int [F(u,y)-F(v,y)]p_{m(u),q}(y)\,dy\\
&+\int F(v,y)[p_{m(u),q}(y)-p_{m(v),q}(y)]\,dy.
\end{aligned}
\tag{28}
\]

In the first line every derivative of the square bracket contributes a weight bounded by \(\bar w_j^\alpha\).

In the second line replace \(F(v,y)\) by \(F(v,y)-F(v,0)\). The deleted term integrates to zero for every parameter. Its derivatives also integrate to zero. Apply the fundamental theorem of calculus to the interpolated density. The test difference supplies \(\bar w_i^\alpha\), and (27) supplies the other factor in (25).

Both lines have the common amplitude bound in (24) after factoring out their respective weights. Their sum proves (25).

Joint Borel measurability follows from Borel integration against Lebesgue measure. Derivatives of the original Borel families are Borel as limits of difference quotients. The Gaussian density and its derivatives are Borel functions of their arguments.

For (20) the assertion follows by evaluation at zero, with weights \(\bar w_j^\alpha\). For an identity operator it follows by retaining \(F\). ∎

### Lemma 4.2 — Backward, arbitrary prefix

**PROVED.** Suppose \(F\) is a test on prefix \(k\). Apply (24) in decreasing instruction order from \(k\) through \(t+1\), skipping other classes. The resulting amplitude and degree are valid for

\[
F_t=K_{t+1}^x\cdots K_k^xF.
\]

For every \(\alpha\) the weight at coordinate \(t\) is bounded by

\[
\sum_{v\le k}D^b_{tv}\bar w_v^\alpha.
\tag{29}
\]

Moreover,

\[
\int F\,d\mu_{k,x}=\int F_t\,d\mu_{t,x}.
\]

**Proof.** Equation (21) gives the equality at each elimination. Equation (25) transfers a weight at \(i\) to each predecessor \(j\) along the edge \(j\to i\), multiplied by \(b_i\). The existing weight at \(j\) is retained. Induction over the eliminated suffix therefore sums each directed path exactly once. The empty path supplies the original weight. This gives (29) by (7). Downward envelopes remain downward closed under addition and multiplication by nonnegative scalars. ∎

### 4.4 A common explicit bound for backward and cancellation

For a prefix of length \(k\) define

\[
d^{[k]}=\max(\{1\}\cup\{d_i':i\le k\}),
\quad
T^{[k]}(p)=\max(\{1\}\cup\{T_i(p):i\le k\}).
\]

Let

\[
\mathscr F_k(A,p)=
 (AT^{[k]}(p),\,d^{[k]}(p+N)),
 \qquad
\mathscr J(A,p)=(2A,p+1).
\]

Define the pair

\[
(\mathcal B_k(A,p),\mathcal P_k(A,p))
 =
 \mathscr F_k^{\,k}
 \left(\mathscr J\left(\mathscr F_k^{\,k}(A,p)\right)\right).
\tag{30}
\]

The superscript denotes finite iteration. Formula (30) is an explicit polynomial construction in the amplitude and transition bounds for fixed degrees and program. It bounds all intermediate backward amplitudes and degrees, including those obtained after multiplication by a row coordinate.

### Lemma 4.3 — Parametrised Cancellation

**PROVED.** Suppose \(t\) is a first use, so its conditional mean is zero. For all \(\alpha\in\mathcal J\),

\[
\left|
\partial_x^\alpha\int z_tF(u;x)\,d\mu_{k,x}(u)
\right|
\le
\mathcal B_k(A,p)\mathcal W_t^b(\bar w^\alpha).
\tag{31}
\]

The derivative acts on the test and the parametrised law.

**Proof.** Apply Lemma 4.2 down to \(t\). The factor \(z_t\) passes through these integrations unchanged. Call the remaining test \(F_t\).

Conditional on the rows before \(t\), the coordinate \(z_t\) is centred Gaussian. Consequently

\[
\int z_tF_t(u,z_t;x)\,d\mu_{t,x}
 =
 \int z_t\big(F_t(u,z_t;x)-F_t(u,0;x)\big)\,d\mu_{t,x}.
\]

This identity holds as a function of \(x\). Every derivative of the bracket is bounded by its oscillation bound in coordinate \(t\). Equation (29) supplies its weight. Multiplication by \(z_t\) increases the degree by one. The remaining transition integrations are bounded by the amplitude part of Lemma 4.1.

The two blocks of at most \(k\) integrations and the intervening multiplication are bounded by (30). For an inactive \(t\) the integral is zero. ∎

### 4.5 Recovery of Theorem 1

Set \(L=0\), fix all transition parameters, and take the multi-index zero. The family predicate becomes `Osc`, (21) is `Transition`, (29) is `Backward`, and (31) is `Cancellation`. Their statements have the original weight form.

The parameter-dependent extensions of the laws are auxiliary to the proof. The original invariants do not have to store derivatives of a scalar map \(\Phi_\ell\).

---

## 5. Part B — The compactness lemma

### Lemma 5.1 — Convergence of triangular Gaussian laws

Fix an active coordinate set of size \(m\). Suppose a sequence of prefix laws on these coordinates has transitions

\[
z_i=m_{i,h}(z_{<i})+\sqrt{q_{i,h}}\,\xi_i,
\]

with

\[
\ell_i\le q_{i,h}\le S_i,\qquad
m_{i,h}(u)=a_{i,h}\phi_{t(i)}(u;\theta_h)
\]

or zero mean. Suppose that

\[
q_{i,h}\to q_{i,\infty},\qquad
a_{i,h}\to a_{i,\infty},\qquad
\theta_h\to\theta_\infty.
\]

Then the joint densities converge pointwise and in \(L^1\) to the density given by the limiting transitions.

**Proof.**

For every fixed \(u\), continuity in \(\theta\) gives

\[
m_{i,h}(u)\to
a_{i,\infty}\phi_{t(i)}(u;\theta_\infty).
\]

The limiting variance belongs to \([\ell_i,S_i]\). The joint density is

\[
p_h(u)=
\prod_{i=1}^m
(2\pi q_{i,h})^{-1/2}
\exp\left(
-\frac{(u_i-m_{i,h}(u_{<i}))^2}{2q_{i,h}}
\right).
\]

Each factor is Borel, strictly positive and pointwise convergent. The finite product has these properties.

For the limiting product, iterated integration in reverse coordinate order gives integral one. Each last conditional factor integrates to one, and Tonelli's theorem applies to the nonnegative product.

For the \(L^1\) conclusion, \(\min(p_h,p_\infty)\) converges pointwise to \(p_\infty\) and is bounded by the integrable function \(p_\infty\). Dominated convergence gives

\[
\int |p_h-p_\infty|
 =
 2-2\int\min(p_h,p_\infty)\longrightarrow0.
\]

This is Scheffé's argument. In dimension zero all the densities are one on the singleton. ∎

### Lemma 5.2 — Varying polynomial integrands

Suppose \(p_h,p_\infty\) are as in Lemma 5.1, and for some \(d\in\mathbb N\),

\[
\sup_h\int r(u)^{d+1}p_h(u)\,du\le M.
\]

Suppose \(g_h(u)\to g_\infty(u)\) pointwise and

\[
|g_h(u)|,\ |g_\infty(u)|\le A r(u)^d.
\]

Then

\[
\int g_hp_h\longrightarrow\int g_\infty p_\infty.
\]

**Proof.** Fatou gives the same moment bound \(M\) for the limiting density. For every \(T\ge1\), each tail integral of the absolute integrand over \(\{r>T\}\) is at most \(AM/T\).

On \(\{r\le T\}\) the difference of integrals has absolute value at most

\[
AT^d\|p_h-p_\infty\|_1
+
\int_{\{r\le T\}}|g_h-g_\infty|p_\infty.
\]

The first summand converges to zero by Lemma 5.1. The second converges to zero by dominated convergence with majorant \(2AT^dp_\infty\).

The resulting upper limit for the full difference is at most \(2AM/T\). Given \(e>0\), choosing \(T=1+4AM/e\) makes this upper limit less than \(e\). ∎

### Lemma 5.3 — Proof of corrected Lemma 3.1

**PROVED.**

Assume (F3′) on the closed centre set. If the infimum of the pivot were zero, choose \(n_h\in I\) with \(q_j^*(n_h)<1/(h+1)\).

The scalar centres and all preceding transition coefficients and variances belong to bounded finite-dimensional rectangles. Extract a simultaneous convergent subsequence. Its limiting scalar tuple belongs to \(\mathcal C_j\). Earlier active variances retain their positive lower bounds.

Delete all inactive coordinates. Lemma 5.1 gives pointwise and \(L^1\) density convergence on this fixed space. Apply Lemma 5.2 to

\[
g_h(u)=\phi_j(u;\theta^*_{<j}(n_h))^2.
\]

The envelope is \(A_j^2r^{2d_j}\). Uniform moments of degree \(2d_j+1\) suffice.

The limiting integral is zero because the chosen pivots converge to zero. The limiting density is strictly positive everywhere. A nonnegative Borel function with zero integral against this density is zero Lebesgue-a.e. This contradicts (F3′) at the limiting centre.

Conversely, suppose \(\inf_I q_j^*=\delta>0\). Fix \(\eta\in\mathcal C_j\). For each \(h\) choose \(n_h\in I\) with

\[
\|\theta^*_{<j}(n_h)-\eta\|_\infty<1/(h+1).
\]

Extract a convergent subsequence of the remaining bounded transition parameters. Lemmas 5.1 and 5.2 give

\[
\int\phi_j(u;\eta)^2p_\infty(u)\,du
 =
 \lim_hq_j^*(n_h)\ge\delta.
\]

The set on which the integrand is positive has positive Lebesgue measure. This proves the other implication. ∎

This argument uses continuity only in the scalar parameter. It never uses almost-everywhere continuity of the gates in the Gaussian row coordinates.

---

## 6. Explicit construction of the population constants

The following forward recursion removes the existential constants from the analytic invariants.

### 6.1 Envelopes and scalar rectangles

For a primitive \(g\) on a scalar rectangle \(Q\), define \(d_g\) to be the least integer \(d\ge1\) such that

\[
\sup_{\substack{\eta\in Q,\ u\\ |\alpha|\le L+1}}
 r(u)^{-d}|\partial_\eta^\alpha g(u;\eta)|
\]

is finite. Define \(A_g\) to be one plus this supremum. These quantities are finite by (F1) and compactness of \(Q\).

Start with \(M_0(p)=1\). Proceed through the execution order.

For a moment instruction \(\ell\) following vector prefix \(k\), set

\[
V_\ell=1+A_{\psi_\ell}M_k(d_{\psi_\ell}).
\]

For a scalar-map instruction set

\[
V_\ell=1+
\sup_{\eta\in\prod_{h<\ell}[-V_h,V_h]}|\Phi_\ell(\eta)|.
\]

The latter is finite by local boundedness and a finite subcover of the compact rectangle.

Write \(Q=\prod_{\ell=1}^L[-V_\ell,V_\ell]\). At each forward step use only its already constructed factors. Every scalar centre lies at distance at least one from the corresponding boundary.

### 6.2 Explicit lower integrals

Suppose constants for the preceding active transitions have been constructed. On the active coordinates of the source class of \(j\), form the strictly positive Borel function

\[
h_{<j}(u)=
\prod_{\substack{i<j\\i\ {\rm active\ in\ the\ class}}}
\frac{1}{\sqrt{2\pi S_i}}
\exp\left(
-\frac{(|u_i|+WU_iA_i'r(u_{<i})^{d_i'})^2}
       {2\ell_i}
\right).
\]

Empty products are one.

The function is integrable. Each factor is bounded above by
\((2\pi S_i)^{-1/2}\exp(-u_i^2/(2\ell_i))\).
Every actual prefix density is pointwise at least \(h_{<j}\), by the variance and mean bounds.

For an active \(j\) define

\[
\boxed{
\ell_j=
\min\left\{1,\
\min_{\eta\in\mathcal C_j}
\int \min(1,\phi_j(u;\eta)^2)h_{<j}(u)\,du
\right\}.
}
\tag{32}
\]

The inner integral is continuous in \(\eta\) by dominated convergence with majorant \(h_{<j}\). It is positive at every \(\eta\) by (F3′). Compactness therefore makes (32) strictly positive.

For an inactive gate use the bookkeeping value \(\ell_j=1\) and record \(q_j^*=0\) separately.

Formula (32) is also a direct quantitative version of the floor used in Lemma 5.3.

### 6.3 Upper pivots, Stein coefficients and moments

Set

\[
S_j=1+A_j^2M_{j-1}(2d_j).
\tag{33}
\]

Here and below vector-prefix subscripts ignore intervening scalar instructions.

For an active returning use \(j\) whose opposite use \(t\) is active, set

\[
U_j=1+\frac{2\mathcal B_{j-1}(A_j,d_j)}{\ell_t}.
\tag{34}
\]

Set \(U_j=1\) in all other cases.

Finally form (22) and put

\[
M_j(p)=C_j^pG(p)M_{j-1}(d_j'p).
\tag{35}
\]

These definitions are acyclic. Equation (34) uses strictly earlier transition constants.

### Lemma 6.1 — Population invariants

For every profile in \(D_R\),

\[
\begin{aligned}
\int r(u)^p\,d\mu_{j}^*(u)&\le M_j(p),\\
\ell_j\le q_j^*<S_j&\quad\text{for active }j,\\
q_j^*&=0\quad\text{for inactive }j,\\
|a_j^*|&\le (U_j-1)P_j.
\end{aligned}
\tag{36}
\]

The moment assertion also holds for the full independent-parameter family (19) with the bounds in (22).

**Proof.** The empty prefix has norm one and unit mass.

At an active step the density minorant and (32) give the lower pivot bound. Equation (4), the gate envelope and the previous moment bound give (33).

At an inactive step the gate is zero almost everywhere under the absolutely continuous active law. Its pivot is zero.

At a returning use apply Lemma 4.3 with \(b=P\) and weights \(2\mathbf1_{\operatorname{in}(j)}\). Equations (3), (8) and (34) give

\[
|a_j^*|
\le
\frac{2\mathcal B_{j-1}(A_j,d_j)}{\ell_t}P_j.
\]

If \(P_j=0\), this proves exact vanishing of \(a_j^*\).

For the moment assertion use

\[
r(u,m_j(u)+\sqrt{q_j}\xi)
\le C_jr(u)^{d_j'}(1+|\xi|).
\]

Raise to \(p\), integrate the Gaussian first, apply (23), and then the previous moment bound. This gives (35). Appending zero does not increase the norm. The class prefixes not updated retain their bounds because \(M_j(p)\ge M_{j-1}(p)\).

The scalar centre bounds follow from their defining equations and Section 6.1. This closes the forward induction. ∎

### 6.4 `RegularLaws`

For a fixed nonnegative polynomially bounded Borel function \(g\) on an active prefix, the explicit lower bound is

\[
\delta_g=\int g(u)h_{\le k}(u)\,du.
\tag{37}
\]

If \(g\) has positive integral at one profile, strict positivity of the active density implies that its positive set has positive Lebesgue measure. Equation (37) is therefore positive and lower-bounds its expectation at every profile.

For a varying nonnegative family \(g(u;\eta)\), the correct replacement is

\[
\min_{\eta\in Q'}\int g(u;\eta)h_{\le k}(u)\,du>0
\]

provided \(Q'\) is compact, the integral is continuous in \(\eta\), and the positive set has positive measure at every \(\eta\in Q'\).

Positivity at a single parameter cannot imply this family assertion. The family \(g(u;\eta)=\eta^2\) on \([0,1]\) is a counterexample.

---

## 7. The derivative-weight estimate

### Lemma 7.1 — The mean-shift difference

**PROVED.** Let \(g=\phi_{t'}\), \(q\in[\ell_i/2,2S_i]\), and \(|a|\le WU_i\). Define

\[
H(u;\theta)=
\int F(u,y;\theta)
\left[p_{ag(u;\theta),q}(y)-p_{0,q}(y)\right]\,dy.
\tag{38}
\]

Suppose \(F\) satisfies the family bound with amplitude \(A\), degree \(p\), and common derivative weights \(w\) through the required order. For a scalar coordinate \(\theta_h\), a valid oscillation coefficient of \(\partial_{\theta_h}H\) at row coordinate \(v\) is

\[
\boxed{
2AT_i(p)|a|
\left(
w_v+w_i(1+|a|)
\mathbf1_{\{v\in\operatorname{in}(t')\}}
\right)
}
\tag{39}
\]

with degree \(d_i'(p+N)\).

For non-common derivative weights replace \(w\) by the downward envelope through the differentiated order.

**Proof.** Write \(u,u'\) for rows differing at coordinate \(v\). Suppress the parameter in the notation and put \(g_1=g(u)\), \(g_2=g(u')\).

There is an exact decomposition

\[
\begin{aligned}
H(u)-H(u')={}&
\int [F(u,y)-F(u',y)]
       [p_{ag_1,q}-p_{0,q}](y)\,dy\\
&+\int [F(u',y)-F(u',0)]
       [p_{ag_1,q}-p_{ag_2,q}](y)\,dy.
\end{aligned}
\tag{40}
\]

Differentiate this identity in \(\theta_h\).

For the first line use

\[
p_{ag_1,q}-p_{0,q}
 =
 \int_0^1 ag_1\,\partial_m p_{\tau ag_1,q}\,d\tau.
\]

The differentiated integrand is the sum of the following three products, writing \(\Delta F=F(u,y)-F(u',y)\),

\[
\begin{aligned}
&(\partial_h\Delta F)ag_1\partial_mp,\\
&\Delta F\,a(\partial_hg_1)\partial_mp,\\
&\Delta F\,ag_1\,\tau a(\partial_hg_1)\partial_m^2p.
\end{aligned}
\]

Every term retains the factor \(|a|w_v\). The additional power of \(|a|\) in the third product is bounded by \(WU_i\), which already occurs in (22). The differentiated interpolation estimate in Lemma 4.1 bounds their sum after integration by

\[
AT_i(p)|a|w_v r(u,u')^{d_i'(p+N)}.
\]

For the second line of (40), put \(D_g=g_1-g_2\) and use the interpolation \(m_\tau=a(g_2+\tau D_g)\). The density difference equals

\[
\int_0^1 aD_g\partial_m p_{m_\tau,q}\,d\tau.
\]

Its derivative, including the test bracket \(F_0=F(u',y)-F(u',0)\), consists of

\[
\begin{aligned}
&(\partial_h F_0)aD_g\partial_mp,\\
&F_0a(\partial_hD_g)\partial_mp,\\
&F_0aD_g\,a(\partial_hg_2+\tau\partial_hD_g)\partial_m^2p.
\end{aligned}
\]

Both \(D_g\) and \(\partial_hD_g\) vanish outside \(\operatorname{in}(t')\). Their absolute values are bounded by \(2A_i'r(u,u')^{d_i'}\) on that set. Both \(F_0\) and \(\partial_hF_0\) carry weight \(w_i\).

Using (26) and the integration estimate from Lemma 4.1 gives the bound

\[
2AT_i(p)|a|(1+|a|)
w_i\mathbf1_{\{v\in\operatorname{in}(t')\}}
r(u,u')^{d_i'(p+N)}.
\]

Adding the estimates proves (39). ∎

### 7.2 Qualifications on the claimed bound

The factor \(|a|\) belongs to the **mean-shift difference** (38). If \(H\) denotes the full integral against \(p_{ag,q}\), the assertion with this factor is false for a parameter-dependent test. For \(a=0\) and \(F(u,y;\theta)=\theta u_v\), the derivative is \(u_v\).

It is also necessary to control the oscillations of the test derivatives. The family

\[
F_\delta(u;\theta)=
\delta\sin(\theta/\delta)\mathbf1_{\{u_v>0\}}
\]

has undifferentiated coordinate oscillation at most \(\delta\), while its derivative at zero has oscillation one.

Finally \(a\) in (39) is an independent coefficient parameter. If \(a=a(\theta)\), differentiation introduces a term proportional to \(|\partial_\theta a|\). Taking \(a(\theta)=\theta\) at zero shows that this term cannot be absorbed into \(|a|\) without another hypothesis.

The independent-parameter formulation avoids that issue.

---

## 8. Transition parameter stability

This section identifies the invariant that replaces a direct differentiation of the feedback recursion.

### 8.1 The enlarged rectangle

For a profile \(n\), let \(X_n\) consist of

\[
x=(\theta,\lambda,q)
\]

with \(\theta\in Q\), \(|\lambda_i|\le U_i\), and \(q_i\in[\ell_i/2,2S_i]\) for active \(i\). The inactive transitions are fixed at zero. A coefficient with identically zero mean can be omitted.

Use \(b_i\) from (10) and coefficient \(a_i=b_i\lambda_i\).

The centre \(x^*\) is defined by the population quantities, including

\[
\lambda_i^*=a_i^*/b_i.
\]

Equation (36) implies \(|\lambda_i^*|\le U_i-1\).

The empirical parameter tuple on a good prefix is

\[
\widehat x_k=(\widehat\theta,\widehat \lambda,\widehat q)_{\le k},
\qquad
\widehat\lambda_i=\widehat a_i/b_i.
\]

Unexecuted entries may be filled by their centre values. Define

\[
\Delta_k=\|\widehat x_k-x^*\|_\infty.
\tag{41}
\]

The scalar coordinates in this maximum are precisely the already executed scalars.

### 8.2 A common finite test family

Take as base tests

* the requested test \(f\);
* every moment function \(\psi_\ell\);
* every gate \(\phi_i\);
* every squared gate \(\phi_i^2\).

Extend each test to later prefixes of the same class by ignoring the extra coordinates. The scalar argument is the free tuple \(\eta\in Q\), with unused entries ignored.

Let

\[
\begin{aligned}
A&=\max\left(
 \{1\}\cup\{A_f,A_{\psi_\ell},A_i,2^{L+1}A_i^2\}
 \right),\\
p&=\max\left(
 \{1\}\cup\{d_f,d_{\psi_\ell},d_i,2d_i\}
 \right),\\
(H,P)&=(\mathcal B_K(A,p),\mathcal P_K(A,p)),\\
J&=1+2L+2K.
\end{aligned}
\tag{42}
\]

In (42) the maxima range over all relevant instructions.

The squared gate envelope follows from the product rule. The sum of the multi-index binomial coefficients of order \(\alpha\) is \(2^{|\alpha|}\).

All base test derivatives have growth \(Ar^p\) and weight at most \(2\mathbf1_{\operatorname{in}(F)}\). Include the first \(\eta\)-derivatives of the base tests when constructing the empirical event. Their mixed derivatives in the distinct \(\eta\) coordinates use at most \(L+1\) differentiations.

### Lemma 8.1 — Stability of population integrals

For two parameter tuples \(x,x'\in X_n\) and free test parameters \(\eta,\eta'\in Q\), let

\[
d=\max(\|x-x'\|_\infty,\|\eta-\eta'\|_\infty).
\]

Then

\[
\left|
\int F_\eta\,d\mu_{k,x}-
\int F_{\eta'}\,d\mu_{k,x'}
\right|\le JHd,
\tag{43}
\]

and for an unread coordinate \(t\),

\[
\left|
\int z_tF_\eta\,d\mu_{k,x}-
\int z_tF_{\eta'}\,d\mu_{k,x'}
\right|
 \le JHd\,\mathcal W_t^b(w).
\tag{44}
\]

Here \(w\) bounds the weights of the test and its relevant derivatives.

**Proof.** The segment joining the two tuples stays in the rectangle. Apply the fundamental theorem of calculus to the segment. There are at most \(2L+2K\) parameter coordinates. Lemma 4.2 and (30) bound each ordinary derivative by \(H\). Lemma 4.3 bounds each derivative of the second integral by \(H\mathcal W_t^b(w)\). Taking the sum proves both inequalities. ∎

The law \(\mu_{k,\widehat x_k}\) in this lemma is a deterministic function evaluated at random parameters. It is not asserted to be the conditional law of the empirical rows given the estimated parameters.

---

## 9. An explicit sampling lemma

The following proof supplies a quantitative replacement for the fluctuation constant in the cube lemma. It is convenient because it gives the full \(n^{-1/2}\) sampling scale for the bounded-rank projection in simple usage.

### Lemma 9.1 — Independent sums

Let \(m\ge1\) be an integer, \(Y_i\) independent centred real random variables, and \(S\subseteq\{1,\ldots,n\}\). Then

\[
\mathbb E\left|n^{-1}\sum_{i\in S}Y_i\right|^{2m}
\le
m^{2m}n^{-m}\frac1n\sum_{i=1}^n\mathbb E|Y_i|^{2m}.
\tag{45}
\]

**Proof.** Expand the even power. A term with an index occurring once has expectation zero by independence. Each remaining tuple has at most \(m\) distinct indices.

Encode such a tuple by a list of \(m\) indices and a map from its \(2m\) positions to that list. Padding the list with repeated indices is allowed. This overcounts the nonzero terms and gives at most \(m^{2m}\) choices of map.

For a fixed map and list, Hölder followed by the weighted arithmetic-geometric mean inequality bounds the absolute expected product by the average of the \(2m\) corresponding \(2m\)-th moments. Summing each position over all \(n^m\) lists gives \(n^{m-1}\sum_i\mathbb E|Y_i|^{2m}\).

Divide by \(n^{2m}\) and sum over the maps. ∎

### Lemma 9.2 — Projected Gaussian sums on a rectangle

Let \(g\) be a standard Gaussian vector in \(\mathbb R^n\). Let \(P=0\) or \(P=vv^\top\), where \(\|v\|_2=1\) and \(\max_i v_i^2\le1/2\). Let \(Y=(I-P)g\).

For a rectangle \(\mathcal X=\prod_{j=1}^d[l_j,u_j]\), define

\[
V_{\mathcal X}=\prod_{j=1}^d(1+u_j-l_j).
\]

Suppose \(F_i(y,x)\) have continuous mixed derivatives, each parameter differentiated at most once. Suppose numbers \(B_i\) bound

\[
\mathbb E|\partial_S F_i(G_0,x)|^{2m}\le B_i
\]

for every subset \(S\) and \(x\in\mathcal X\). Assume differentiation of these Gaussian expectations is justified by integrable local majorants.

Then

\[
\begin{aligned}
\mathbb E\sup_{x\in\mathcal X}
\left|
\frac1n\sum_i
\left(F_i(Y_i,x)-\mathbb EF_i(G_0,x)\right)
\right|^{2m}
\le
2(8mV_{\mathcal X})^{2m}n^{-m}\frac1n\sum_iB_i.
\end{aligned}
\tag{46}
\]

**Proof.**

Partition the indices into at most four sets \(S_a\) with \(\sum_{i\in S_a}v_i^2\le1/2\). A greedy construction starts a new set when adding the next entry would exceed \(1/2\). Two successive completed sets have combined mass greater than \(1/2\), since the first entry of the second set did not fit in the first. Five nonempty sets would force total mass greater than one from the first two pairs. For \(P=0\) take one set.

The covariance on \(S_a\) is \(I-v_{S_a}v_{S_a}^\top\). Its eigenvalues are one except for \(1-\|v_{S_a}\|_2^2\in[1/2,1]\). Relative to independent standard Gaussians the density ratio is at most

\[
(1-\|v_{S_a}\|_2^2)^{-1/2}\le\sqrt2\le2.
\]

Thus the expectation of any nonnegative function of this group is at most twice its expectation for independent Gaussians.

For a fixed parameter and derivative subset, centre the independent variables using the scalar Gaussian expectation. The bound

\[
\mathbb E|X-\mathbb EX|^{2m}\le 2^{2m}\mathbb E|X|^{2m}
\]

follows from convexity and Jensen's inequality. Apply (45) to each group, transfer by the density bound, and use
\(|\sum_{a=1}^4 z_a|^{2m}\le4^{2m-1}\sum_a|z_a|^{2m}\).
The resulting bound is at most
\(2(8m)^{2m}n^{-m}n^{-1}\sum_iB_i\).

For a continuously mixed-differentiable scalar function \(h\) on the rectangle, repeated one-dimensional fundamental theorems of calculus give

\[
\sup_x|h(x)|
\le
\sum_{S\subseteq[d]}
\int_{\mathcal X_S}|\partial_Sh(y_S,l_{S^c})|\,dy_S.
\]

The disjoint union of the integration faces has total measure \(V_{\mathcal X}\), including mass one for the empty face. Jensen or Hölder bounds the \(2m\)-th power by \(V_{\mathcal X}^{2m-1}\) times the sum of the integrated \(2m\)-th powers.

Apply the fixed-parameter estimate on each face and integrate. This proves (46). The supremum is measurable because a continuous function on a rectangle has the same supremum on a fixed countable dense subset. ∎

The conditional form follows by fixing the preceding transcript. The proof requires no uniform density bound for the entire projected vector, which can be singular.

---

## 10. Part C — The induction and the uniform event

### 10.1 Numerical constants for the induction

Set

\[
\begin{aligned}
\ell&=\min(\{1\}\cup\{\ell_i:i\text{ active}\}),\\
U&=\max(\{1\}\cup\{U_i:i\le K\}),\\
C_{\rm path}&=2+2KD^2,\\
C_{\rm tr}&=1+K+JH+
       \frac2\ell\big(C_{\rm path}(K+JH)+U\big),\\
V&=\prod_{\ell'=1}^{L}(1+2V_{\ell'})^2
     \prod_{i=1}^K(1+2U_i)(1+2S_i).
\end{aligned}
\tag{47}
\]

The last quantity bounds \(V_{\mathcal X}\) for every suffix parameter rectangle used in the sampling lemma.

Let \(\tau\in(0,1]\) be a sampling tolerance, to be fixed explicitly in Section 12.

### 10.2 The local errors

Let \(\widehat\mu_{k,c}\) denote the empirical row measure on class \(c\) after vector prefix \(k\). Regard it as unchanged by instructions on other classes.

For every terminal prefix \(h\), every eligible base test or first scalar derivative \(F\), and every eligible test \(z_tF\) with \(t\) unread at \(h\), form the backward suffix test

\[
G_{i,h}^{x,\eta}
  =K_{i+1}^x\cdots K_h^xF_\eta
\]

or the expression with terminal function \(z_tF_\eta\). In this formula the suffix includes only updates to the relevant class.

The local sampling condition at instruction \(i\) is

\[
\sup_{x,\eta}
\left|
\widehat\mu_{i,c(i)}G_{i,h}^{x,\eta}
-
\widehat\mu_{i-1,c(i)}
 K_i^{\widehat x_i}G_{i,h}^{x,\eta}
\right|
\le\tau\rho_{c(i)}.
\tag{48}
\]

The supremum is over the full independent-parameter rectangle, even for entries representing future instructions.

In the local conditional expectation, \(K_i^{\widehat x_i}\) uses the quantities determined by the preceding transcript and the current input gate. A fresh Gaussian row is used in this operator. It is precisely the scalar Gaussian reference expectation in (46).

For inactive steps (48) is an identity.

### 10.3 Leverage condition

At an active first use \(t\), include the event

\[
\max_{a\le n_{b(t)}}|\phi_t(u_a;\widehat\theta)|^2
\le A^2\sqrt{n_{b(t)}}.
\tag{49}
\]

If the empirical pivot is at least \(\ell/2\), the projection in the returning use satisfies

\[
\max_a(P_x)_{aa}
\le \frac{2A^2}{\ell\sqrt{n_{b(t)}}}.
\]

Thus it suffices to impose

\[
\nu\ge N_0,\qquad
N_0=\left\lceil(4A^2/\ell)^2\right\rceil.
\tag{50}
\]

At equality the upper bound is \(1/2\), which is permitted in Lemma 9.2.

### 10.4 The three induction assertions

Use a good event \(E_r\) after execution position \(r\), with \(k\) vector instructions already executed. The event includes all local conditions (48), all relevant conditions (49), and the almost-sure inactive-coordinate statements proved below.

The uniform assertions are as follows.

**\((A_k)\)** For every eligible base test and included derivative,

\[
\boxed{
\sup_{\eta\in Q}
|(\widehat\mu_{k,c}-\mu_{k,x^*})F_\eta|
\le k\tau\rho_c+JH\Delta_k.
}
\tag{51}
\]

**\((R_k)\)** For every eligible unread \(t\) and test,

\[
\boxed{
\sup_{\eta\in Q}
|(\widehat\mu_{k,c}-\mu_{k,x^*})(z_tF_\eta)|
\le
k\tau\rho_c+
JH\Delta_k
\big(\mathcal W_t^P(w)+2KD^2\rho_c\big).
}
\tag{52}
\]

For weights \(w\) take the common bound for the test and its derivatives.

For clarity, the stronger intermediate assertions used to prove these are

\[
\sup_{\eta\in Q}
|(\widehat\mu_{k,c}-\mu_{k,\widehat x_k})F_\eta|
\le k\tau\rho_c,
\tag{53}
\]

and

\[
\sup_{\eta\in Q}
|(\widehat\mu_{k,c}-\mu_{k,\widehat x_k})(z_tF_\eta)|
\le k\tau\rho_c.
\tag{54}
\]

**\((T_r)\)** Every already available scalar and every already executed transition parameter lies in its prescribed rectangle, the inactive outputs are zero, and

\[
\boxed{\Delta_k\le e_r,}
\tag{55}
\]

where the deterministic tolerances \(e_r\) are specified in (64).

Equations (51)–(54) are uniform on the entire scalar rectangle for the **test parameter**. In particular they hold on every ball

\[
\{\eta:\|\eta-\theta^*\|_\infty\le e_r\}\subset Q.
\]

They do not assert convergence to every population law obtained by recomputing the entire population at a fixed, non-shrinking parameter displacement. That stronger statement is false already for a single fresh Gaussian output of variance \((1+\theta)^2\).

### Lemma 10.1 — Telescoping with random parameters

On the event of all the local conditions through prefix \(k\), assuming the parameter bounds in \((T_r)\), equations (53) and (54) hold.

**Proof.** Fix a terminal test, an \(\eta\), and a sample point of the good event. Substitute \(x=\widehat x_k\) into every applicable local condition (48).

The substitution is legal because the event was defined by a supremum over the entire deterministic rectangle. The vector \(\widehat x_k\) need not be measurable with respect to the earlier transcript used to prove a particular local condition.

For each update the actual coefficient and variance in its transition agree with the corresponding entries of \(\widehat x_k\). Thus the right empirical integral in the local error at instruction \(i\) is the preceding empirical integral of the suffix test beginning at \(i\).

Summing the signed local errors telescopes. The terminal integral is the empirical average of the original test, and the initial integral is its expectation under the composed population law \(\mu_{k,\widehat x_k}\). The number of relevant updates is at most \(k\).

This proves (53). The argument with terminal test \(z_tF_\eta\) uses the same identity of suffix functions and gives (54). ∎

By (43), (53) implies (51). By (44), (54), and (11), one obtains (52).

---

## 11. The three feedback errors and the proof of \((T_r)\)

Write \(\Delta\) for the maximum error just before the next instruction. Assume \(\Delta\le1\) and that the earlier rectangle and pivot conditions hold.

### 11.1 Extra error 1 — Gate inputs at \(\widehat\theta\)

For an active vector instruction \(i\),

\[
\widehat q_i=
\widehat\mu_{i-1,b(i)}\phi_i(\cdot;\widehat\theta)^2.
\]

Use (53) for the squared gate and (43) for the two parameter tuples \((\widehat x,\widehat\theta)\) and \((x^*,\theta^*)\). This gives

\[
\boxed{
|\widehat q_i-q_i^*|
\le K\tau+JH\Delta.
}
\tag{56}
\]

An explicit separation of the evaluation error is

\[
\begin{aligned}
&\widehat\mu\big(\phi_i(\widehat\theta)^2-
                          \phi_i(\theta^*)^2\big)\\
&\qquad =
 \int_0^1\sum_h(\widehat\theta_h-\theta_h^*)
 \widehat\mu\,
 \partial_h(\phi_i^2)(\theta^*+v(\widehat\theta-\theta^*))\,dv .
\end{aligned}
\]

Equation (53) for the differentiated tests bounds the absolute value by

\[
L\Delta(K\tau+H).
\tag{57}
\]

The bound in (56) uses a single comparison of the full parameter tuples and avoids paying twice for (57).

If \(K\tau+JH\Delta\le\ell/2\), then

\[
\ell_i/2\le\widehat q_i\le2S_i.
\]

The upper inequality follows from \(q_i^*<S_i\), \(\ell\le1\) and \(S_i\ge1\).

### 11.2 Extra error 2 — Stein input at \(\widehat\theta\)

Let \(t=t(i)\) be an active opposite use. Define

\[
\widehat I_i=\widehat\mu_{i-1,b(i)}
                  (z_t\phi_i(\widehat\theta)),
\qquad
I_i^*=\mu^*_{i-1,b(i)}(z_t\phi_i(\theta^*)).
\]

Use (54), then (44), then (12)–(13). The result is

\[
\begin{aligned}
\gamma_t|\widehat I_i-I_i^*|
&\le K\tau\rho_{c(i)}
 +JH\Delta(2P_i+2KD^2\rho_{c(i)})\\
&\le C_{\rm path}(K\tau+JH\Delta)b_i.
\end{aligned}
\tag{58}
\]

In particular, the parameter-evaluation contribution alone obeys

\[
\begin{aligned}
\gamma_t\left|
\widehat\mu\big(z_t[\phi_i(\widehat\theta)-\phi_i(\theta^*)]\big)
\right|
\le
L\Delta\left(
K\tau\rho_{c(i)}
+H[2P_i+2KD^2\rho_{c(i)}]
\right).
\end{aligned}
\tag{59}
\]

To prove (59), apply the fundamental theorem of calculus along the segment of gate parameters. For each derivative use (54) and the cancellation bound (31), then multiply by \(\gamma_t\). This is the point at which an unweighted derivative estimate would lose uniformity on the Dyck region.

Now the exact quotient identity is

\[
\widehat a_i-a_i^*
 =
 \frac{\gamma_t(\widehat I_i-I_i^*)}{\widehat q_t}
 +
 a_i^*\frac{q_t^*-\widehat q_t}{\widehat q_t}.
\]

Using \(\widehat q_t\ge\ell/2\), (36), and \(P_i\le b_i\), obtain

\[
\boxed{
\frac{|\widehat a_i-a_i^*|}{b_i}
\le
\frac2\ell
\left[
C_{\rm path}(K\tau+JH\Delta)+U\Delta
\right].
}
\tag{60}
\]

A fresh use has both coefficients zero. An inactive opposite gate has both coefficients zero by the zero-input case of (5). A current inactive gate has zero output and requires no quotient.

The normalization \(b_i=P_i+\rho_{c(i)}\) makes (60) meaningful when \(P_i=0\).

### 11.3 Extra error 3 — Tests and gates at \(\widehat\theta\)

For every base test,

\[
\boxed{
\left|
\widehat\mu_{k,c} F_{\widehat\theta}
-\mu_{k,x^*}F_{\theta^*}
\right|
\le K\tau+JH\Delta.
}
\tag{61}
\]

Indeed (53) applies at \(\eta=\widehat\theta\) on the good event. Apply (43) to the population remainder.

The evaluation error alone satisfies

\[
\left|\widehat\mu_{k,c}(F_{\widehat\theta}-F_{\theta^*})\right|
\le L\Delta(K\tau+H).
\]

This follows from (53) for the first derivatives and the segment integral. It applies to tests, gates, and moment functions.

At a moment instruction \(\ell\), equation (61) with \(F=\psi_\ell\) proves

\[
|\widehat\theta_\ell-\theta_\ell^*|\le K\tau+JH\Delta.
\tag{62}
\]

At a scalar-map instruction the error is controlled by its own continuity modulus, defined below. No derivative of that map is taken.

### 11.4 Inactive inputs and common null sets

For an inactive gate \(i\), choose a countable dense subset \(D_i\) of \(U_i\) in the available scalar-coordinate space. In this paragraph \(U_i\) denotes its zero neighbourhood, not its numerical coefficient bound.

The union

\[
Z_i=\bigcup_{\eta\in D_i}
        \{u:\phi_i(u;\eta)\ne0\}
\]

is Borel and has active Lebesgue measure zero. For \(u\notin Z_i\), the continuous function \(\eta\mapsto\phi_i(u;\eta)\) vanishes on \(D_i\), hence on the full neighbourhood. This is a single null set valid simultaneously for all admissible scalar substitutions.

It remains to justify that an empirical row avoids \(Z_i\) on the good prefix.

Induct on the active row coordinates. The initial zero-dimensional law is absolutely continuous with respect to the singleton measure. At an active update on the good preceding event, conditional on the transcript each new row coordinate has Gaussian variance

\[
\widehat q_i(1-P_{aa})\ge \ell/4.
\]

For a fresh use \(P=0\). For a returning use the bound follows from (49)–(50). Thus the conditional distribution has a density.

For a Lebesgue-null set in the extended active row space, Fubini gives a null set of earlier rows outside which every relevant one-dimensional section is null. The induction hypothesis discards the exceptional earlier rows. Conditional absolute continuity discards the remaining sections.

Restricting to a smaller good event preserves this zero-probability property. A finite union over rows preserves it as well.

Therefore on the good prefix, outside a measurable null event, every inactive gate input is zero **at the random scalar value** whenever that scalar value lies in its zero neighbourhood. The observed output is exactly zero. This proves the inactive part of \((T_r)\).

---

## 12. Explicit tolerances and completion of the induction

### 12.1 Neighbourhood radii

For a compact set \(C\subset U\) with \(U\) open, define

\[
r(C,U)=\frac12\inf\left(
\{1\}\cup\{\|x-y\|_\infty:x\in C,\ y\notin U\}
\right).
\]

This is positive by compactness. It is \(1/2\) when \(U\) is the full space.

Define \(r_{\rm safe}\) as the minimum of \(1/2\) and all the numbers \(r(\mathcal C_i,U_i)\) for inactive gates and \(r(\mathcal C^\Phi_\ell,U^\Phi_\ell)\) for scalar maps.

For a scalar map \(\Phi_\ell\) define its inverse continuity modulus at \(e>0\) by

\[
\begin{aligned}
\delta_\ell(e)=\frac12\inf\big(
\{1\}\cup\{
 &\|x-y\|_\infty:
 x\in\mathcal C^\Phi_\ell,\quad
 y\in Q_{<\ell},\\
 &|\Phi_\ell(x)-\Phi_\ell(y)|\ge e
\}\big).
\end{aligned}
\tag{63}
\]

Here \(Q_{<\ell}\) is the previously constructed scalar rectangle.

This is positive. Otherwise there would be pairs \(x_h,y_h\) with distances tending to zero and output difference at least \(e\). Compactness gives a subsequence of \(x_h\) tending to a point of \(\mathcal C^\Phi_\ell\). The corresponding \(y_h\) tends to the same point. Continuity there contradicts the output separation.

When \(\|x-y\|_\infty\le\delta_\ell(e)\) and \(x\in\mathcal C^\Phi_\ell\), the output difference is strictly less than \(e\).

### 12.2 Backward construction of the tolerances

Put \(M=K+L\). Define

\[
e_M=
\min\left\{
r_{\rm safe},\ \ell/2,\ \frac{\varepsilon}{4C_{\rm tr}}
\right\}.
\]

For instruction positions \(r=M,M-1,\ldots,1\) set

\[
e_{r-1}=
\begin{cases}
\displaystyle
\min\left\{\frac{e_r}{2C_{\rm tr}},\
                  \delta_\ell(e_r)\right\},
&\text{if instruction }r\text{ is }\Phi_\ell,\\[3mm]
\displaystyle\frac{e_r}{2C_{\rm tr}},
&\text{otherwise}.
\end{cases}
\qquad
\boxed{\tau=e_0.}
\tag{64}
\]

All these numbers are strictly positive, and

\[
0<\tau\le e_{r-1}\le e_r\le e_M\le1/2.
\]

### Lemma 12.1 — The full \((T_r)\) induction

**PROVED.** On the event of local conditions and leverage conditions accumulated through position \(r\), with the inactive null events removed, (55) holds at every position. Equations (51)–(54) hold for every available terminal test.

**Proof.**

At \(r=0\) the empirical and population empty-prefix laws coincide. There are no executed parameters, so take \(\Delta_0=0\).

Assume the assertion at \(r-1\). In particular \(\Delta\le e_{r-1}\).

For an active vector instruction the pivot error (56) and normalized coefficient error (60) are each bounded by

\[
C_{\rm tr}(\tau+\Delta)
\le 2C_{\rm tr}e_{r-1}\le e_r.
\tag{65}
\]

The right side is at most \(\ell/2\). The empirical pivot therefore lies in its rectangle. Since \(|\lambda_i^*|\le U_i-1\), the coefficient lies in its rectangle. The earlier errors stay bounded by \(e_r\).

For an inactive vector instruction the scalar tuple is within \(r_{\rm safe}\) of its actual centre. Section 11.4 proves that the input and output vanish. Its recorded transition is the deterministic zero transition.

Having established the new parameters, impose the applicable local events (48). Lemma 10.1 proves (53)–(54) on the new prefix. Lemma 8.1 and Lemma 3.1a give (51)–(52).

At a moment instruction, (62) is at most the right side of (65). The new scalar belongs to its rectangle because its centre has margin one and the error is at most \(1/2\). There is no change to the row laws.

At a scalar-map instruction, the preceding scalar tuple has distance at most \(e_{r-1}\le\delta_\ell(e_r)\) from its centre. Equation (63) gives output error strictly less than \(e_r\). The new scalar lies in its rectangle by the same margin-one argument. The row laws again do not change.

These four cases exhaust the execution order and prove the induction. ∎

The proof pays for the scalar-map moduli by choosing the input tolerances backwards. A continuous scalar map can have an arbitrarily poor modulus, so a fixed power-law conversion of scalar errors is unavailable under (F2).

---

## 13. Part D — Explicit probability bound

### 13.1 Integrated empirical moments on the stopped event

Let \(E_r\) be the decreasing good events in Section 10. For any fixed class row \(a\), any integer \(h\ge0\), and any execution prefix with \(k\) vector instructions,

\[
\mathbb E[\mathbf1_{E_r}r(u_a)^h]\le M_k(h).
\tag{66}
\]

**Proof.** At the empty prefix the bound is one.

At an active step, the preceding good-event conditions guarantee the rectangle bounds by Lemma 12.1. Conditional on the preceding transcript the new coordinate has mean \(m_i\) and variance at most \(2S_i\), since a projection reduces marginal variance.

The Gaussian moment estimate used in (35) bounds the conditional expectation of the new \(h\)-th row moment by

\[
C_i^hG(h)r(u_a)^{d_i'h}.
\]

The new good event is a subset of the old one. Dropping its additional indicator and integrating proves the next instance of (66).

An inactive input appends zero. A scalar instruction appends no row coordinate. An update of another class leaves this row unchanged. In all three cases the old bound is retained or enlarged by (35). ∎

There is no conditional-independence assertion about empirical rows in (66).

### 13.2 Cost of the leverage events

Put

\[
m=\max(1,\lceil s\rceil).
\]

For an input of width \(n_c\), the gate envelope implies that failure of (49) entails \(r(u_a)^{4p(m+1)}>n_c^{m+1}\) for at least one row.

Using (66) at the preceding prefix, Markov's inequality, and the union over rows, the probability of that failure on the preceding good event is at most

\[
M_K(4p(m+1))n_c^{-m}
\le M_K(4p(m+1))\nu^{-m}.
\]

There are at most \(K\) such events.

### 13.3 Cost of a local sampling event

Fix \(i,h\) and one suffix test in (48). All its mixed derivatives, with each cube parameter differentiated at most once, have growth at most

\[
H r(u,y)^P
\]

by (24) and (30). This includes terminal derivatives of the base tests, because the external parameter order needed is at most \(L+1\).

Condition on the preceding transcript on its good event. In Lemma 9.2 use the functions

\[
F_a(\xi,x,\eta)
 =
 G_{i,h}^{x,\eta}
 \big(u_a,\widehat m_i(u_a)+\sqrt{\widehat q_i}\xi\big).
\]

The observed parameters in this display are held fixed during the cube differentiation. The suffix parameters remain free.

Their scalar Gaussian derivative moments are bounded by

\[
B_a=H^{2m}C_i^{2mP}G(2mP)r(u_a)^{d_i'2mP}.
\]

All the density differentiations needed for the majorants were established in Lemma 4.1.

Apply (46), then integrate over the preceding good event using (66). The expected \(2m\)-th power of the local supremum, with this preceding indicator, is bounded by

\[
2(8mVH)^{2m} n_{c(i)}^{-m}M_K(2mP).
\]

Markov's inequality at \(\tau\rho_{c(i)}\) gives the local failure probability at most

\[
\boxed{
2(8mVH/\tau)^{2m}M_K(2mP)\nu^{-m}.
}
\tag{67}
\]

The identity used here is \(n_c^{-m}\rho_c^{-2m}=\nu^{-m}\).

This is precisely why a fixed-width absolute tolerance would be insufficient for the Stein part of the induction.

### 13.4 Counting the events

The base test list has size at most \(2K+L+1\). Including a test and its \(L\) first scalar derivatives multiplies this by at most \(L+1\). Including the possible factor \(z_t\) multiplies by at most \(K+1\).

There are at most \(K+1\) terminal prefixes and at most \(K\) local vector updates. A valid upper bound on the total number of local conditions is

\[
N_{\rm loc}=K(K+1)^2(L+1)(2K+L+1).
\]

Extra unused tests in this counting bound have no cost.

### Theorem 13.1 — The final constant

Define

\[
\boxed{
\begin{aligned}
B={}&N_0^m
 +K M_K(4p(m+1))\\
 &+2N_{\rm loc}(8mVH/\tau)^{2m}M_K(2mP).
\end{aligned}
}
\tag{68}
\]

All symbols on the right have been defined in (9), (22), (30), (32)–(35), (42), (47), (50), and (63)–(64).

**Proof.**

For \(\nu\ge N_0\), the failure probability of the final good event is bounded by the sum of the preceding-good-event failure probabilities at each instruction. The null events concerning inactive gates have probability zero. Sections 13.2–13.4 bound the remaining sum by

\[
\left[
 K M_K(4p(m+1))
 +2N_{\rm loc}(8mVH/\tau)^{2m}M_K(2mP)
\right]\nu^{-m}.
\]

On the final good event Lemma 12.1 gives

\[
\max_\ell|\widehat\theta_\ell-\theta_\ell^*|
\le e_M\le\frac{\varepsilon}{4C_{\rm tr}}<\varepsilon.
\]

Equation (61) gives final test error bounded by

\[
K\tau+JHe_M
\le C_{\rm tr}(\tau+e_M)
\le 2C_{\rm tr}e_M
\le\varepsilon/2.
\]

Thus the failure event in (2) is contained in the complement of the good event.

For \(1\le\nu<N_0\), the trivial probability bound one is at most \(N_0^m\nu^{-m}\).

Finally \(m\ge s\) and \(\nu\ge1\) imply \(\nu^{-m}\le\nu^{-s}\). Equation (68) proves (2). ∎

In the absence of global Borel measurability of \(\Phi_\ell\), apply this proof to the Borel modifications described in Section 2.3. Every good trajectory remains in the original continuity neighbourhoods. The original failure set is contained in the modified program's measurable bad event. This gives the same bound for outer probability.

---

## 14. Dependence of the constants and scope of the result

### 14.1 Which constants are quantitative

The following are finite expressions in previously specified numerical inputs.

* Tree and path bounds \(W,D,C_{\rm path}\).
* Gaussian moment and derivative bounds \(G,C_i,I_i,T_i\).
* Finite backward iterations \(\mathcal B_k,\mathcal P_k\).
* Pivot upper bounds, Stein coefficient bounds and row moments \(S_i,U_i,M_i\).
* The leverage threshold \(N_0\).
* The sample-event count and every-order constant \(N_{\rm loc},B\).

For fixed program degrees and fixed \(s\), the arithmetic bounds are polynomials in the envelope bounds, reciprocal floors, rectangle sizes and \(1/\tau\), allowing the displayed integer ceiling in \(N_0\).

Three kinds of functional data must be supplied by the qualitative hypotheses.

1. Gate and test envelopes, defined by the suprema in Section 6.1.
2. Positive support integrals and zero-neighbourhood separations, defined in (32) and Section 12.1.
3. Scalar continuity moduli, defined by (63).

They cannot in general be removed in favour of a polynomial in just \(K,L,R\), degrees and local scalar-map amplitude bounds.

For example, the maps

\[
\Phi_M(x)=\min(1,M|x|)
\]

are continuous and uniformly bounded by one. At a Gaussian sample mean with population centre zero, the event \(\Phi_M(\widehat\theta)\ge1/2\) has probability bounded below by \(\mathbb P(|G_0|\ge1/2)\) at width \(M^2\), for integer \(M\ge1\). An every-order constant uniform in \(M\) is impossible.

A fixed positive support condition also has no universal numerical floor. The constant gates \(\phi_\delta=\delta\), \(0<\delta\le1\), have uniformly bounded degree and growth envelopes and pivots \(\delta^2\).

Consequently a requirement for purely numerical closed-form constants independent of the actual support and continuity data would be false. Equations (32) and (63) specify exactly which functional extrema are needed.

### 14.2 What is reused from Theorem 1

| Existing component | Treatment in this proof |
|---|---|
| Adaptive Gaussian conditioning | Reused unchanged, with the ratio fixed by (5). |
| Refocusing-tree expansion | Reused unchanged for \(P_i\). |
| Path summation | Reused for the population. Equation (11) supplies the empirical enlargement. |
| Polynomial moment propagation | Reused with the compact parameter envelopes and explicit recursion (35). |
| Positivity of active densities | Reused. Lemmas 5.1–5.3 supply the varying-integrand compactness argument. |
| `PivotBounds` | Positive branch obtained from (32), zero branch from a common null set. |
| `SteinBound` | The population calculation is unchanged after parametrised cancellation. |
| `Osc`, `Transition`, `Backward`, `Cancellation` | Extended by the downward-closed derivative family in Section 4. |
| Cube fluctuation lemma | Its uniform-parameter role is unchanged. Section 9 gives a separate explicit proof for the simple-usage projection. |
| Leverage condition | Reused with \(J_0=2A^2/\ell\) and the explicit cutoff (50). |
| Instruction induction | Replaced by (51)–(55), normalized transition coefficients, and the backward tolerance recursion (64). |

---

## 15. Referee checks and formalisation priorities

### 15.1 Boundary checks

* **No scalar instructions.** The scalar rectangles are singletons, their volume factors are one, and no continuity modulus appears. All scalar derivative assertions reduce to the zero multi-index.
* **No vector instructions.** The base row is the singleton. \(M_0(p)=1\), \(N_{\rm loc}=0\), and the scalar recursion is deterministic.
* **No refocusing path.** \(P_i=0\) forces \(a_i^*=0\). Equation (60) still controls the empirical coefficient because \(b_i=\rho_{c(i)}>0\).
* **Zero pivot.** There is no division by a zero pivot. The zero-input and inactive-output branches precede the quotient calculation.
* **Zero mean shift.** Both sides of (39) vanish at \(a=0\).
* **A coordinate outside the gate input.** In (40) the second density difference is exactly zero, including all its scalar derivatives.
* **Leverage equality.** For \(A=1\) and \(\ell=1,1/2,1/10\), the cutoffs in (50) are \(16,64,1600\), respectively. In each case the leverage bound at the cutoff is exactly \(1/2\).
* **Small Gaussian exponents.** The first four values of \(G(p)\) are \(2,6,100,5768\). Each dominates its required absolute Gaussian moment, including the degree-zero case.
* **Unbounded width ratio.** The only ratio multiplying a sampling error is handled by (13). The resulting expression is bounded in the output class without any upper bound on the bare ratio.
* **Substitution of random parameters.** The event in (48) is defined before substitution, with a supremum over a deterministic compact rectangle. No conditioning on the unknown future scalar values occurs.
* **Every-order quantifiers.** The profile-independent analytic constants are selected before \(s\) and \(\varepsilon\). The scalar tolerances depend on \(\varepsilon\) and the primitive continuity data. The final sampling constant depends on \(s\) through \(m\) and the stated moment orders.

### 15.2 Hardest Lean lemmas

In recommended dependency order:

1. **Active-coordinate representation.** Introduce the insertion-of-zero map and prove that all active prefix laws have strictly positive triangular densities.
2. **Adaptive Gaussian disintegration.** Formalise (5) with measurable inputs and the special branch for a zero input.
3. **Compact varying-density convergence.** Separate pointwise convergence of triangular products, reverse-order normalization, Scheffé's identity and the explicit tail truncation of Lemma 5.2.
4. **Differentiated Gaussian integration.** Prove (26), a finite chain-rule bound, and the interchange of all indexed parameter derivatives with Gaussian integration.
5. **Weighted backward elimination.** Implement the downward closure of derivative weights and the path recursion (25)–(29).
6. **Cancellation with parameter-dependent laws.** Perform the exact subtraction at the unread centred coordinate before differentiating the full expectation.
7. **Projection sampling.** Formalise the four-group partition, the Gaussian density comparison on a group and the anchored mixed-derivative cube inequality.
8. **Uniform-event substitution.** Construct the measurable local suprema from countable dense subsets and prove the pointwise telescoping identity after substitution.
9. **Common null sets for inactive gates.** Combine scalar continuity, countable density and the stopped-event absolute-continuity induction.
10. **Interleaved execution.** Use a dependent prefix record containing the executed scalar coordinates, normalized coefficients, pivots, earlier leverage events and the deterministic tolerance index.

The central correction is the combination of **closed-centre support**, **independent transition parameters**, and the empirical weight \(P_i+\sqrt{\nu/n_{c(i)}}\). With these changes, the scalar feedback proof closes at every order without differentiability of the scalar maps and without any additional restriction on width ratios inside \(D_R\).