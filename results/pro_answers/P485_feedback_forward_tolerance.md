# P485 — Forward tolerances for scalar feedback on the quantitative Dyck record

## 0. Verdicts

| Question | Verdict |
|---|---|
| G1, forward induction | **PROVED with two corrections.** Process dependent scalars in program order, and retain the numerical coefficients in the smallness condition. |
| G1(a), homogeneity | **PROVED.** The step constants can be chosen before the tolerance. |
| G1(b), weakening | **PROVED for the earlier error records.** The other hypotheses of the step claim must also be supplied. |
| G1(c), parameter displacement | **PROVED for the joint fitted-law comparison.** The slope retains its full span weight. Mixed derivatives through order \(L\) suffice. |
| G1(d), local thresholds and gaps | **PROVED with a qualification.** Their numerical definitions are independent of the induction tolerance. The hypotheses that justify the gaps contain a smallness check. |
| Theorem 3 on \(D_R\) | **PROVED** under the closed-centre dichotomy, with an existential width threshold. |
| Theorem \(3'\) | **PROVED** under polynomial jet and scalar-map bounds, with size \(\rho/\min(1,r_\theta)\). In general \(\rho\) alone is insufficient. |
| G2, one parameter block | **PROVED for the theorem.** The separate empirical differentiation estimates use off-diagonal parameters and should be deleted from this proof. |
| G3, short necessity proof | **PROVED.** The density bound is valid without any bound on the means. One additional uniform-integrability argument finishes the proof. |
| G4, active set | **PROVED** under the closed-centre dichotomy. The weaker assertion that each pivot is positive everywhere or zero everywhere does not by itself give a uniform floor. |

I checked the quantitative record and the parametrised chain lemmas in the current [DyckTracking formalisation](https://github.com/SwayStar123/Tensor-Engine/tree/master/formal/TensorEngine/Proofs/DyckTracking). The standalone P484 manuscript was unavailable. For G2 I use the corresponding numbered argument in the available [smooth-feedback manuscript](./P482_smooth_feedback_dyck_tracking.answer.md) and the P484-linked Lean lemmas. The proof below establishes independently which parameter substitutions are necessary.

---

## 1. Notation and hypotheses

Use vector indices \(0,\ldots,K-1\). Write \(b(k)\) and \(c(k)\) for the input and output classes of instruction \(k\).

For a returning use \(k\), let \(t=t(k)\) be its unique earlier opposite use. Put

\[
\gamma_k=\sqrt{\frac{n_{b(k)}}{n_{c(k)}}},
\qquad
\beta_a=\sqrt{\frac{\nu}{n_a}},
\qquad
P_k=\operatorname{refocusSum}(n,k,t),
\qquad
W_k=P_k+\beta_{c(k)}.
\]

For a fresh use put \(P_k=0\). In particular,

\[
0<\beta_a\le1,\qquad
\gamma_k\beta_{b(k)}=\beta_{c(k)},\qquad
0<W_k\le 2\rho.
\tag{1}
\]

The middle identity is the relevant Convention II identity.

Write \(q_k\) for the population pivot and \(a_k\) for the population slope. Put hats on empirical quantities. In simple usage,

\[
q_k=\mu^*_{k,b(k)}\phi_k(\theta^*)^2,
\qquad
\widehat q_k=\widehat\mu_{k,b(k)}\phi_k(\widehat\theta)^2.
\tag{2}
\]

For a return, let \(H_k\) be the earlier opposite input feature, evaluated on the appropriate restricted row and earlier scalar tuple. Thus

\[
D_k=\mu^*_{k,c(k)}H_k(\theta^*)^2=q_t,
\qquad
\widehat D_k=\widehat\mu_{k,c(k)}H_k(\widehat\theta)^2.
\]

When the respective denominators are positive,

\[
a_k=\frac{\gamma_k I_k}{D_k},
\qquad
\widehat a_k=\frac{\gamma_k\widehat I_k}{\widehat D_k},
\tag{3}
\]

where

\[
I_k=\mu^*_{k,b(k)}(z_t\phi_k(\theta^*)),
\qquad
\widehat I_k=\widehat\mu_{k,b(k)}(z_t\phi_k(\widehat\theta)).
\]

The zero-input convention makes the slope zero when its denominator vanishes. Fresh slopes are zero. The transition standard deviations are \(\sqrt{q_k}\) and \(\sqrt{\widehat q_k}\).

### 1.1 The precise record

One qualification to the question's summary is important. In the actual [StepRecord definition](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/Record.lean), the error fields at tolerance \(e\), with \(A_k=B_k\rho^{c_k}\), are

\[
\begin{aligned}
|\widehat a_k-a_k|&\le A_keW_k,\\
|\widehat q_k-q_k|&\le A_ke,\\
|\widehat D_k-D_k|&\le A_ke.
\end{aligned}
\tag{4}
\]

The remaining fields are

\[
\begin{aligned}
\widehat q_k>0&\iff q_k>0,\\
|\widehat a_k|&\le A_k,\\
\sqrt{\widehat q_k}&\le A_k,\\
\widehat q_k>0&\Longrightarrow A_k^{-1}\le\sqrt{\widehat q_k},\\
\widehat\mu_{k,c(k)}H_k(\widehat\theta)^4&\le A_k.
\end{aligned}
\tag{5}
\]

The span multiplies the slope error only. I prove this record, including all of (5).

### 1.2 Scalar hypotheses

Use the following hypotheses for Theorem 3.

* Gates, moments and the requested test are jointly Borel. On the scalar boxes used below they have continuous mixed parameter derivatives, each coordinate differentiated at most once, with polynomial envelopes in the row. Read restrictions hold for the entire family.
* Scalar maps are Borel, locally bounded, and continuous on neighbourhoods of the compact closures of their population input tuples.
* At each gate, on the previously determined active row space, one of the following alternatives holds. The gate is a.e. zero throughout a neighbourhood of the closed set of population scalar inputs, or it has support of positive Lebesgue measure at every point of that closed set.

All scalar distances are sup distances. Write

\[
0<r_\theta\le1
\]

for a common safe radius. It is chosen so that the closed boxes of this radius about the population inputs lie in the prescribed scalar neighbourhoods, including the zero neighbourhoods of inactive gates. A finite minimum of half-distances from compact sets to the complements of the corresponding open sets gives such a radius on \(D_R\).

For the version outside \(D_R\), this radius can depend on the profile. Section 9 specifies the additional polynomial bounds.

If scalar maps are only locally bounded and continuous near the required inputs, the ordinary probability statement requires measurability or a measurable modification. The same proof with modifications and outer probability works without global measurability.

### 1.3 Convention for polynomial constants

A controlled quantity in \(X\ge1\) means a nonnegative quantity bounded by \(BX^c\), with \(B<\infty\) and \(c\in\mathbb N\) independent of the profile, sample, tolerance and probability order.

Finite sums, products, maxima and fixed natural powers of controlled quantities are controlled. For example, for \(B_i\ge0\),

\[
\sum_{i=1}^m B_i X^{c_i}
\le
\left(\sum_iB_i\right)X^{\max_i c_i}.
\tag{6}
\]

In the proof on \(D_R\), one may take \(X=\rho\), with constants depending on the uniform scalar boxes and radii. Alternatively, including the radius in the size, take

\[
X=\frac{\rho}{r_\theta}.
\tag{7}
\]

The latter convention will be useful for Theorem \(3'\).

---

## 2. G3 and G4 — The active space and the short compactness argument

These questions can be settled before the empirical induction.

### Lemma 2.1 — Upper density bound

**PROVED.** Suppose the earlier active pivots satisfy \(q_j(n)\ge\ell_j>0\) on an index set \(I\), and the inactive coordinates are zero. Then the active row law has a density \(p_n\) satisfying

\[
0<p_n(u)\le
C_{\mathrm{den}}
:=
\prod_{j\in\mathrm{act}}(2\pi\ell_j)^{-1/2}.
\tag{8}
\]

No upper bound on the means is needed.

**Proof.** Order the active coordinates chronologically. Their conditional laws are

\[
N(m_{j,n}(u_{<j}),q_j(n)).
\]

Successive integration of these probability kernels gives the density

\[
p_n(u)=
\prod_{j\in\mathrm{act}}
\frac{1}{\sqrt{2\pi q_j(n)}}
\exp\left(
-\frac{(u_j-m_{j,n}(u_{<j}))^2}{2q_j(n)}
\right).
\]

The exponential lies in \((0,1]\) for every finite mean. The normalising factor is at most \((2\pi\ell_j)^{-1/2}\). Multiplication proves (8).

The empty product is one, with the zero-dimensional Lebesgue measure understood as unit mass on the empty tuple. ∎

### Lemma 2.2 — Necessity in Lemma 3.1

**PROVED.** Suppose the hypotheses of Lemma 2.1 hold and

\[
\sup_n\int \|u\|\,d\mu_n\le M,
\qquad
\sup_n\int|\phi(u;\theta^*(n))|^4\,d\mu_n\le M_4.
\tag{9}
\]

Let \(\theta^*(n_h)\to\eta\), and suppose

\[
\lambda_{\rm act}\{u:\phi(u;\eta)\ne0\}=0.
\]

Then \(q(n_h)\to0\).

**Proof.** Write \(f_h(u)=\phi(u;\theta^*(n_h))\). Fix \(\delta>0\) and \(T>0\).

By Markov's inequality and (8),

\[
\mu_{n_h}\{|f_h|>\delta\}
\le
\frac MT+
C_{\rm den}\int_{\|u\|\le T}
\mathbf1_{\{|f_h(u)|>\delta\}}\,du.
\tag{10}
\]

For almost every \(u\), continuity in \(\theta\) gives \(f_h(u)\to0\). The indicator in (10) therefore converges to zero almost everywhere on a set of finite Lebesgue measure. Dominated convergence gives

\[
\limsup_h\mu_{n_h}\{|f_h|>\delta\}\le M/T.
\]

Let \(T\to\infty\). This proves

\[
\mu_{n_h}\{|f_h|>\delta\}\longrightarrow0.
\tag{11}
\]

Finally,

\[
\begin{aligned}
q(n_h)
&=\int |f_h|^2\,d\mu_{n_h}\\
&\le \delta^2+
\left(\int |f_h|^4\,d\mu_{n_h}\right)^{1/2}
\mu_{n_h}\{|f_h|>\delta\}^{1/2}\\
&\le \delta^2+\sqrt{M_4}\,
\mu_{n_h}\{|f_h|>\delta\}^{1/2}.
\end{aligned}
\]

Take the limsup and then let \(\delta\downarrow0\). ∎

The two small additions to the proposed argument are the order of limits \(h\to\infty\), then \(T\to\infty\), and the last uniform-integrability estimate.

On \(D_R\), if the gate satisfies

\[
|\phi(u;\theta)|\le A(1+\|u\|)^d
\]

on the uniform scalar box, one may take

\[
M=M_{\rm row}(1),\qquad
M_4=A^4M_{\rm row}(4d),
\]

where \(M_{\rm row}(h)\) bounds the \(h\)-th moment of \(1+\|u\|\) for the preceding population laws.

The floors alone do not imply tightness. For example, \(N(h,1)\) has a common variance floor and escapes every fixed ball. The population moment hypothesis supplies exactly the additional information required here.

### Lemma 2.3 — Sufficiency in Lemma 3.1

**PROVED.** Suppose the earlier active pivots satisfy

\[
\ell_i\le q_i(n)\le S_i
\]

and their conditional means satisfy, for fixed \(C_i,d_i\),

\[
|m_{i,n}(u_{<i})|
\le C_i(1+\|u_{<i}\|)^{d_i}.
\]

Let \(\mathcal C\) be the compact closure of the current population scalar inputs. If

\[
\lambda_{\rm act}\{u:\phi(u;\eta)\ne0\}>0
\quad\text{for every }\eta\in\mathcal C,
\tag{12}
\]

then the current pivot has a uniform positive floor.

**Proof.** A common density minorant is

\[
h(u)=
\prod_{i\in\mathrm{act}}
\frac{1}{\sqrt{2\pi S_i}}
\exp\left(
-\frac{(|u_i|+C_i(1+\|u_{<i}\|)^{d_i})^2}
{2\ell_i}
\right).
\tag{13}
\]

It is strictly positive and integrable. Integrability follows by bounding each exponential above by \(\exp(-u_i^2/(2\ell_i))\).

The population densities dominate \(h\). Define

\[
J(\eta)=\int \min(1,\phi(u;\eta)^2)h(u)\,du.
\]

Dominated convergence gives continuity of \(J\). Condition (12) and strict positivity of \(h\) give \(J(\eta)>0\) everywhere on \(\mathcal C\). Hence

\[
\boxed{\ell=\min\{1,\min_{\eta\in\mathcal C}J(\eta)\}>0.}
\tag{14}
\]

For every profile, \(q(n)\ge J(\theta^*(n))\ge\ell\). ∎

Combining Lemmas 2.2 and 2.3 proves the corrected equivalence in Lemma 3.1. The subsequence convergence of entire triangular laws and Scheffé's lemma are unnecessary.

### Proposition 2.4 — Equality of the two active sets

**PROVED.** Assume \(D_R\ne\varnothing\) and the closed-centre dichotomy of §1.2. Then the inductively constructed active set equals

\[
\boxed{
\mathrm{act}=
\{j<K:\exists n\in D_R,\ q_j(n)>0\}.
}
\tag{15}
\]

Every \(j\) is either identically zero on \(D_R\), or has a positive uniform floor there.

**Proof.** Induct over instructions, retaining the following assertions for every preceding prefix.

1. Inactive coordinates are zero.
2. Active coordinates have positive uniform variance floors and finite upper bounds.
3. The active row law has a strictly positive density.
4. Every polynomial row moment is uniformly bounded.
5. Population scalar inputs are uniformly bounded.

The empty prefix satisfies all five assertions.

A moment instruction preserves boundedness by its polynomial envelope and assertion 4. A scalar map preserves boundedness by local boundedness on the compact closure of its inputs.

For a vector instruction \(j\), previously inactive coordinates can be replaced by zero. By assertion 3 the active law is equivalent to active Lebesgue measure.

In the inactive branch, the gate is zero almost everywhere for every population input, giving \(q_j(n)=0\) for all \(n\). Its output is zero.

In the active branch, Lemma 2.3 gives \(q_j(n)\ge\ell_j>0\). Since \(D_R\) is nonempty this is equivalent to membership in (15).

For completeness, the required upper and moment bounds close without using a floor for a later instruction. The gate envelope gives

\[
q_j(n)\le A_j^2M_{j-1}(2d_j).
\]

Population cancellation, with the already established earlier floors, gives

\[
|a_j(n)|\le U_j P_j(n)
\tag{16}
\]

for a finite constant \(U_j\) depending on the preceding transition bounds, gate envelope, graph and earlier opposite pivot floor. Every refocusing monomial is bounded by \(R\) on \(D_R\), and their number is finite. This gives a uniform polynomial growth bound for the new conditional mean.

If that bound is \(C(1+\|u\|)^d\) and the standard deviation is at most \(S^{1/2}\), then for \(G\sim N(0,1)\),

\[
1+\|(u,m(u)+\sqrt qG)\|
\le (2+C+\sqrt S)(1+\|u\|)^{\max(1,d)}(1+|G|).
\]

Taking powers and expectations supplies the next moment bound. The new active Gaussian kernel has strictly positive density.

All induction assertions close. ∎

In particular, with \(N_{\rm tree}\) the total number of refocusing monomials counted with multiplicity,

\[
\boxed{
\rho(n)\le
\rho_R:=
\frac{1+N_{\rm tree}\max(R,0)}
{\min(\{1\}\cup\{\ell_j:j\in\mathrm{act}\})}.
}
\tag{17}
\]

### Qualification concerning the dichotomy

The weaker `Branched` conclusion in the [population formalisation](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/Bounds.lean), namely that a pivot is identically zero or everywhere positive, does not imply a floor.

For a counterexample, take

\[
z=A\mathbf1/\sqrt{n_c},\qquad
x=A^\top z/\sqrt{n_b},\qquad
\theta=\operatorname{Ave}_c x.
\]

The population scalar is \(\theta^*=\sqrt{n_b/n_c}\). Add a fresh use with constant gate \(\phi(u;\theta)=\theta\). Along \(n_b=N,\ n_c=N^3\), the profiles belong to \(D_1\), yet the new pivot is \(N^{-2}\).

It is everywhere positive and has infimum zero. The missing support condition is precisely the one at the limiting centre \(\theta=0\).

---

## 3. G2 — A single scalar parameter block

### 3.1 The fitted cube

The fitted parameters consist of one slope and one standard-deviation coordinate per vector step, the two existing spare coordinates, and one scalar coordinate per scalar. Thus

\[
\boxed{p=2K+2+L.}
\tag{18}
\]

Let \(z^\circ\) denote the centre of the unit cube, all coordinates equal to \(1/2\).

For scalar coordinates use

\[
\Theta_\ell(z)=\theta_\ell^*+
r_\theta(2z_{\theta,\ell}-1).
\tag{19}
\]

At a live vector instruction \(j\), use the affine slope and standard-deviation coordinates

\[
\begin{aligned}
a_j(z)&=a_j+A_jW_j(2z_{a,j}-1),\\
s_j(z)&=\sqrt{q_j}\left(\frac12+z_{s,j}\right).
\end{aligned}
\tag{20}
\]

Here \(A_j=B_jX^{c_j}\), with constants constructed chronologically below. At a dead instruction fix the transition to zero for every parameter.

The nominal fitted kernel of a return is

\[
K_j^zF(u)
=
\int F\big(u,a_j(z)H_j(u;\Theta(z))+s_j(z)y\big)
\,d\gamma(y),
\tag{21}
\]

where \(\gamma\) is the standard normal law. For a fresh instruction its mean is zero.

Each feature uses only the scalar coordinates available at its original instruction. Earlier gates must retain those restrictions when pulled into a later prefix.

The chain law obtained by composing these kernels is denoted \(\mu_{h,z}\). At the centre,

\[
\mu_{h,z^\circ}=\mu_h^*.
\tag{22}
\]

This follows directly from the population recursion.

### 3.2 Terminal tests and the sampling event

For every terminal test \(F\), define its parameterised terminal value by

\[
G_h^z(u)=F(u;\Theta(z)).
\]

For a tagged cross moment use \(G_h^z(u)=z_t(u)F(u;\Theta(z))\), where \(z_t(u)\) denotes the row coordinate.

Descend through the fitted kernels,

\[
G_j^z=K_j^zG_{j+1}^z.
\tag{23}
\]

At a local step \(j\), the cube fluctuation lemma is applied to the random row extension at the **actual**, history-measurable mean, projection and scale. The suffix function \(G_{j+1}^z\) is free over the whole deterministic cube.

Let \(L_{j,F}\) denote the sum of the local sampling floor and leverage gap for this chain. On the local good event,

\[
\sup_z
\left|
\widehat\mu_{j+1}G_{j+1}^z
-\widehat\mu_j K_j^{\rm fit}G_{j+1}^z
\right|
\le L_{j,F}.
\tag{24}
\]

Here \(K_j^{\rm fit}\) uses the actual empirical mean and common empirical standard deviation. The projection correction is already included in \(L_{j,F}\).

The fitted parameter \(\widehat z_h\) is selected after observing the prefix. It reproduces all its empirical slopes and scales and satisfies

\[
\Theta_\ell(\widehat z_h)=\widehat\theta_\ell
\]

for every executed scalar. Fill unused scalar coordinates by their centre values.

At that parameter,

\[
K_j^{\rm fit}G_{j+1}^{\widehat z_h}
=K_j^{\widehat z_h}G_{j+1}^{\widehat z_h}
=G_j^{\widehat z_h}.
\]

Summing the signed errors in (24) telescopes, giving

\[
\boxed{
\left|\widehat\mu_hF_{\widehat\theta}
-\mu_{h,\widehat z_h}F_{\Theta(\widehat z_h)}\right|
\le\sum_{j<h}L_{j,F}.
}
\tag{25}
\]

The same identity holds for the tagged test.

The substitution is legitimate because (24) holds simultaneously over the cube. It imposes no predictability requirement on \(\widehat z_h\).

This is the parameter dependence already exposed by [test_close](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/FitTest.lean) and [test_cross](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/FitCross.lean).

### 3.3 Which uses require a free test parameter?

The joint comparisons corresponding to (56), (58), (60), (61) and (62) require only

\[
(\text{empirical fitted parameters},\widehat\theta)
\quad\text{and}\quad
(\text{population parameters},\theta^*).
\]

The assertion that **every** evaluation in the longer argument is of this form is too strong.

The separate empirical evaluation estimates corresponding to (57) and (59) write, for example,

\[
\widehat\mu\big(z_t[\phi(\widehat\theta)-\phi(\theta^*)]\big)
=
\int_0^1\sum_\ell
(\widehat\theta_\ell-\theta_\ell^*)
\widehat\mu\big(z_t\partial_\ell\phi(\eta_v)\big)\,dv,
\]

where

\[
\eta_v=\theta^*+v(\widehat\theta-\theta^*).
\]

The empirical transition parameters remain fitted at \(\widehat\theta\), while the terminal test uses \(\eta_v\). This is the off-diagonal use. The analogous separate estimate after (61) has the same property.

The full free-\(\eta\) statements of (51)–(54) are also stronger than the joint comparison needed in the induction.

**Correction.** Delete the separate empirical differentiation estimates and replace (51)–(54) by (25) and its tagged version, followed by the joint stability estimates in §4. None of the ensuing induction or probability estimates requires the deleted bounds.

This establishes (18) for Theorem 3.

### 3.4 Derivative order

For a primitive \(g\) with scalar jet \(\Gamma\), its pullback to the scalar cube satisfies

\[
\partial_S g(u;\Theta(z))
=(2r_\theta)^{|S|}\,
\partial_Sg(u;\Theta(z)),
\tag{26}
\]

where the left derivative is in cube coordinates and the right derivative is in physical scalar coordinates.

Each scalar axis is differentiated at most once. In a product, the Leibniz rule partitions a mask among the factors. Consequently no individual factor is differentiated twice in a scalar coordinate.

The auxiliary slope and scale axes enter the Gaussian kernels affinely and require only Gaussian density derivatives. A scalar derivative of an integrated kernel differentiates the terminal family, the conditional mean, or both according to the partition of its mask.

Thus \(C^L\) mixed regularity, with polynomial derivative envelopes, is sufficient. The additional derivative required in the separated proof comes from applying the cube lemma to a first derivative as a new terminal test.

The corresponding formal interfaces are [ThetaJet](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/ThetaJet.lean) and [POsc](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/POsc.lean).

---

## 4. G1(c) — Weighted displacement estimates

### Lemma 4.1 — Closure of the fitted transition family

Suppose that the earlier \(A_j\) are controlled in \(X\), that \(\rho\le X\), and that the population moment, slope and primitive jet envelopes are controlled in \(X\). Then the family (21) satisfies the parametrised transition hypotheses with controlled constants and the same floor-span weights as in the quantitative proof.

**Proof.**

For a return, the population slope bound has the form

\[
|a_j|\le U_j(X)P_j
\]

with controlled \(U_j\). For the entire cube,

\[
|a_j(z)|\le (U_j(X)+A_j)W_j.
\]

Its only nonzero positive-order derivative is its slope-axis derivative, of magnitude \(2A_jW_j\).

Let \(S_j\) be the read set of the feature \(H_j\). Every scalar mask derivative of \(H_j(u;\Theta(z))\) has a controlled polynomial envelope by (26). When \(u,v\) differ only in coordinate \(i\), the difference of each such derivative is zero for \(i\notin S_j\), and is bounded by twice its polynomial envelope otherwise.

Applying the product rule to

\[
m_j(u;z)=a_j(z)H_j(u;\Theta(z))
\]

therefore gives, for every mask \(\alpha\),

\[
\begin{aligned}
|\partial^\alpha m_j(u;z)|
&\le V_j(X)(1+\|u\|)^{d_j},\\
|\partial^\alpha m_j(u;z)-\partial^\alpha m_j(v;z)|
&\le V_j(X)W_j\mathbf1_{\{i\in S_j\}}
(1+\|(u,v)\|)^{d_j},
\end{aligned}
\tag{27}
\]

after enlarging a controlled \(V_j\) to dominate the growth bound using \(W_j\le2X\).

For the standard-deviation coordinate,

\[
\frac{\sqrt{q_j}}2\le s_j(z)\le\frac32\sqrt{q_j},
\qquad
s_j(z)^{-1}\le2\sqrt X.
\]

The scale jet is controlled. A dead transition is constant zero.

These are the required transition hypotheses. The finite induction over earlier kernels gives controlled row moments, since the growth estimate in the proof of Proposition 2.4 applies uniformly on the cube. ∎

### Lemma 4.2 — The joint stability comparisons

For every terminal primitive \(F\) under the preceding hypotheses there are controlled constants \(J_F(X)\) and \(J_F^\times(X)\) such that, for \(z,z'\) in the cube,

\[
\left|\mu_{h,z}F_{\Theta(z)}
-\mu_{h,z'}F_{\Theta(z')}\right|
\le J_F(X)\|z-z'\|_\infty,
\tag{28}
\]

and, for an earlier first use \(t\),

\[
\begin{split}
\big|\mu_{h,z}(z_tF_{\Theta(z)})
-\mu_{h,z'}(z_tF_{\Theta(z')})\big|
\le J_F^\times(X)\mathcal W_t(w_F)\|z-z'\|_\infty.
\end{split}
\tag{29}
\]

Here \(w_F\) bounds the coordinate weights of every mask derivative of \(F\), and \(\mathcal W_t\) is the read-path budget for the floor-span transition weights.

**Proof.** The base test jet satisfies `POsc` with common weights \(2\mathbf1_{\operatorname{reads}(F)}\) and controlled amplitude. For products of at most four primitives, the derivative envelope is bounded using the mask product rule, which has at most \(4^p\) terms. Its degree is at most the sum of the four degrees.

Lemma 4.1 supplies the parametrised transitions. Apply the accepted backward lemma to descend the family to the empty prefix. Its descended jet is regular and all masks have bounds \(H_F(X)\).

For the tagged family, descend first to \(t\). The factor \(z_t\) is passed through later kernels unchanged. At the first-use kernel the conditional mean vanishes. Consequently its integral against the remaining test is unchanged on replacing the remaining test \(G\) by

\[
G(u,z_t;z)-G(u,0;z).
\]

This identity holds at every cube parameter. The oscillation estimate of the descended family supplies the weight \(\mathcal W_t(w_F)\) for every mask. Descending through the remaining kernels preserves this bound up to a controlled factor. This is the parametrised cancellation lemma.

Change the coordinates of \(z\) to those of \(z'\) one at a time. Absolute continuity on each parameter section, with the first mask bound, gives

\[
|J(z)-J(z')|\le p H\|z-z'\|_\infty.
\]

Apply this first to the ordinary descended jet and then to the tagged descended jet. One can take \(J_F=pH_F\) and \(J_F^\times=pH_F^\times\). ∎

In particular, these estimates differentiate neither the scalar maps nor the empirical recursion. They apply to independent fitted parameters. They are the ordinary and cross conclusions of [Stability.lean](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/Stability.lean).

### Lemma 4.3 — The return weight

For the current gate \(\phi_k\), its common derivative read weight can be taken as \(2\mathbf1_{\mathrm{in}(k)}\). There is a controlled \(C_{\rm path}(X)\) such that

\[
\boxed{
\gamma_k\mathcal W_t(w_{\phi_k})
\le C_{\rm path}(X)W_k.
}
\tag{30}
\]

**Proof.** For a fixed row class form the strictly upper triangular transfer matrices \(E^P,E^W\) using the population refocusing weights and the enlarged floor-span weights. Write

\[
D^a=\sum_{j=0}^K(E^a)^j,\qquad a=P,W.
\]

Every row sum of either transfer matrix is bounded by \(2KX\). Thus the row sums of either path matrix are at most

\[
D=(1+2KX)^{K+1}.
\]

On class \(b(k)\), the row sums of \(E^W-E^P\) are at most \(K\beta_{b(k)}\).

The finite inverse identity gives

\[
D^W-D^P=D^W(E^W-E^P)D^P.
\]

Multiplying by weights bounded by two gives a row-wise difference bounded by \(2KD^2\beta_{b(k)}\).

The refocusing identity and (1) now give

\[
\gamma_k\mathcal W_t(w_{\phi_k})
\le 2P_k+2KD^2\beta_{c(k)}
\le (2+2KD^2)W_k.
\]

This proves (30). ∎

### Corollary 4.4 — The displacement contribution

Suppose a fitted parameter reproduces the empirical transition parameters, and suppose the scalar displacement is

\[
\Delta=\|\widehat\theta-\theta^*\|_\infty\le r_\theta.
\]

Holding the fitted slope and scale coordinates fixed, its scalar-coordinate displacement in the unit cube is at most \(\Delta/(2r_\theta)\).

Consequently the scalar contribution to each ordinary population comparison is bounded by

\[
J_F(X)\frac{\Delta}{2r_\theta}.
\tag{31}
\]

For the tagged gate comparison, after the Stein factor, it is bounded by

\[
J_{\phi_k}^\times(X)C_{\rm path}(X)
\frac{\Delta}{2r_\theta}W_k.
\tag{32}
\]

For the slope quotient, on \(\widehat D_k\ge1/(2\rho)\), the identity

\[
\widehat a_k-a_k
=\frac{\gamma_k(\widehat I_k-I_k)}{\widehat D_k}
+a_k\frac{D_k-\widehat D_k}{\widehat D_k}
\tag{33}
\]

retains the same \(W_k\) factor since \(|a_k|\le U_k(X)P_k\le U_k(X)W_k\).

This proves G1(c).

The assertion concerns the contribution in the joint fitted-law error decomposition. It does not require a separate Lipschitz bound for arbitrary empirical terminal-test substitutions.

If the physical derivative envelopes are controlled uniformly, one can improve (31)–(32) by keeping the \(2r_\theta\) from the differentiated scalar axis in (26), cancelling the coordinate rescaling. The weaker displayed bounds already suffice for both requested theorems.

---

## 5. G1(a), (b), (d) — The homogeneous step claim

Set

\[
\epsilon_0=\nu^{-3/8}.
\]

Throughout this section the local events are chosen once at this sampling scale.

### 5.1 The four tests and the observable slot

For step \(k\), use the four terminal tests

\[
H_k^2,\qquad H_k^4,\qquad \phi_k^2,\qquad z_t\phi_k.
\tag{34}
\]

The last is the zero test at a fresh use. Read the first two on the output class and the other two on the input class.

The fifth slot is available for a requested observable. Include a fitted chain for each scalar moment and for the final observable. Multiple moments at the same prefix can be handled by separate copies of the extra slot or a finite family of slots.

All constants for the first four tests are fixed independently of the values of the extra observables. Constants for extra slots are fixed from their common envelopes.

This finite enlargement of the event is essential. A successful event constructed for four gate tests and an unrelated fixed terminal observable does not automatically include the required moment tests.

### 5.2 Matching the fitted parameter

Assume the earlier records satisfy (4)–(5) at a common tolerance \(e\ge\epsilon_0\) and all earlier inactive fits vanish exactly.

For every earlier live instruction \(j\), use

\[
\widehat z_{a,j}-\tfrac12
=\frac{\widehat a_j-a_j}{2A_jW_j}.
\]

Its absolute value is at most \(e/2\).

For the scale coordinate,

\[
\begin{aligned}
|\widehat z_{s,j}-\tfrac12|
&=\frac{|\sqrt{\widehat q_j}-\sqrt{q_j}|}{\sqrt{q_j}}\\
&\le\frac{|\widehat q_j-q_j|}{q_j}\\
&\le \rho A_je.
\end{aligned}
\]

For a dead instruction choose the centre coordinates. For executed scalars use (19).

Hence, writing

\[
D_k^{\rm fit}(X)=1+X\sum_{j<k}A_j,
\]

one obtains

\[
\boxed{
\|\widehat z_k-z^\circ\|_\infty
\le
\max\left\{D_k^{\rm fit}(X)e,\frac{\Delta}{2r_\theta}\right\}.
}
\tag{35}
\]

The right side must be at most \(1/2\).

For \(X=\rho/r_\theta\) and \(\Delta\le e\), define

\[
D_k'(X)=D_k^{\rm fit}(X)+X.
\]

Then the right side of (35) is at most \(D_k'(X)e\). For \(X=\rho\) on \(D_R\), one can instead use \(D_k^{\rm fit}(\rho)+1/r_\theta\).

The constants in this construction depend exclusively on the earlier step constants, the graph and the chosen scalar boxes.

### 5.3 The four test errors

Suppose the local error sums satisfy

\[
\begin{aligned}
\sum_{j<k}L_{j,F}&\le\epsilon_0
&&\text{for each ordinary test},\\
\gamma_k\sum_{j<k}L_{j,\times}
&\le\epsilon_0\beta_{c(k)}
&&\text{for the tagged gate test}.
\end{aligned}
\tag{36}
\]

Let \(J_k\) dominate the ordinary constants of Lemma 4.2 and the tagged constant multiplied by \(C_{\rm path}\).

Define

\[
T_k(X)=1+J_k(X)D_k'(X).
\tag{37}
\]

By (25), followed by (28) and (29), the four test bounds are

\[
\begin{aligned}
|\widehat D_k-D_k|&\le T_ke,\\
|\widehat\mu H_k(\widehat\theta)^4-\mu^*H_k(\theta^*)^4|
&\le T_ke,\\
|\widehat q_k-q_k|&\le T_ke,\\
\gamma_k|\widehat I_k-I_k|&\le T_keW_k.
\end{aligned}
\tag{38}
\]

For the fourth line specifically,

\[
\begin{aligned}
\gamma_k|\widehat I_k-I_k|
&\le \epsilon_0\beta_{c(k)}
+J_{\phi_k}^{\times}(X)
C_{\rm path}(X)D_k'(X)eW_k\\
&\le T_k(X)eW_k.
\end{aligned}
\]

This explains why the additive floor in \(W_k\) is necessary even when \(P_k=0\).

### 5.4 Constructing the new record

Let controlled \(Q_k,E_k,U_k\ge1\) satisfy

\[
q_k\le Q_k,\qquad
\mu^*H_k^4\le E_k,\qquad
|a_k|\le U_kP_k.
\tag{39}
\]

They come from the population record and the primitive envelopes.

Impose

\[
XT_ke\le \tfrac12.
\tag{40}
\]

If \(q_k>0\), then \(q_k\ge1/\rho\ge1/X\), so

\[
\widehat q_k\ge q_k-T_ke\ge\frac1{2X}.
\tag{41}
\]

If the opposite use is live, the same argument gives

\[
\widehat D_k\ge\frac1{2X}.
\tag{42}
\]

The dead cases are established in §6.

Using (33), (38), (39) and (42),

\[
|\widehat a_k-a_k|
\le
2XT_k(1+U_k)eW_k.
\tag{43}
\]

The remaining bounds follow as

\[
\begin{aligned}
\sqrt{\widehat q_k}&\le \sqrt{Q_k+1},\\
\widehat q_k>0&\Longrightarrow
(\sqrt{\widehat q_k})^{-1}\le\sqrt{2X},\\
\widehat\mu H_k(\widehat\theta)^4&\le E_k+1,\\
|\widehat a_k|&\le U_kX+2X(1+U_k).
\end{aligned}
\tag{44}
\]

The last line follows from (43), (40) and \(W_k\le2X\).

A valid choice of \(A_k\) is any monomial \(B_kX^{c_k}\) dominating

\[
\boxed{
1+T_k+2XT_k(1+U_k)
+Q_k+2+2X+E_k+1+U_kX+2X(1+U_k).
}
\tag{45}
\]

Such a monomial is obtained by (6).

Equations (38), (41)–(45) give every error and control field of (4)–(5).

There is no circular dependence. The test constants at terminal prefix \(k\) use only the transition cubes of earlier steps. The current \(A_k\) is selected after these test constants, and is then available in constructing later chains.

This proves **G1(a)**.

It is also the quantifier order of the existing [step claim](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/FitPackage.lean) and [step_record_close](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/FitAssemble.lean).

### 5.5 Weakening earlier records

**Lemma 5.1.** If \(0\le e\le e'\), \(A\ge0\), \(W\ge0\), then

\[
\operatorname{StepRecord}(B,c,e,X,t,y)
\Longrightarrow
\operatorname{StepRecord}(B,c,e',X,t,y).
\tag{46}
\]

**Proof.** Multiply \(e\le e'\) by \(A W\) in the slope field and by \(A\) in the scale and Gram fields. The other fields do not mention \(e\). ∎

Induction on the definition of `Record` therefore gives

\[
\big(\forall j<k,\ \operatorname{StepRecord}_j(e_j)\big)
\land \big(\forall j<k,\ e_j\le e\big)
\Longrightarrow
\operatorname{Record}_k(e).
\tag{47}
\]

This proves the weakening assertion in **G1(b)**.

There are additional inputs to the step claim. In particular, its statements concerning `DeadFit`, the local good events, the sums of local errors and the numerical smallness conditions must be retained. None follows from (47) alone.

### 5.6 Local thresholds and leverage gaps

The formal [floorThr and gapErr definitions](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/ChkRate.lean) have the following form on an eligible class of width \(n_a\).

\[
\operatorname{thr}_{j,F}
=\eta\sqrt{\frac{m_L}{n_a}},
\qquad
\operatorname{gap}_{j,F}
=\frac{G_{j,F}(X)T}{\sqrt{n_a}}.
\tag{48}
\]

They vanish off the eligible class. One may take

\[
\eta=\frac1{2K+2},\qquad
m_L=\lfloor\nu^{1/4}\rfloor,\qquad
T=\nu^{1/16}.
\tag{49}
\]

The controlled coefficient \(G_{j,F}\) depends on the chain amplitude and degree, the feature envelope, the record coefficient \(A_j\), and the size bound. These are fixed before selecting an induction tolerance.

To see the leverage dependence explicitly, let \(D\) be the empirical feature Gram and let \(\widehat E\) be its empirical fourth moment. When \(D>0\),

\[
P_{ii}=\frac{H_i^2}{n_aD}
\le\frac{\sqrt{\widehat E}}{D\sqrt{n_a}}.
\]

On the record, provided \(A_je\le1/(2X)\), a live feature has \(D\ge1/(2X)\). Hence

\[
\boxed{
P_{ii}\le \frac{2X\sqrt{A_j}}{\sqrt{n_a}}.
}
\tag{50}
\]

The projection is zero for a dead feature. The width condition giving leverage at most \(1/2\) is

\[
4X\sqrt{A_j}\le\sqrt{\nu}.
\tag{51}
\]

Once these hypotheses hold, the difference between the projected marginal expectation and the common fitted-kernel expectation is bounded by the gap in (48). Indeed,

\[
0\le 1-\sqrt{1-P_{ii}}\le P_{ii},
\]

so the marginal scale changes by at most \(\sqrt{\widehat q_j}P_{ii}\). The positive-scale Gaussian smoothing estimate, the control fields of the record and the empirical energy bound \(T\) give (48). At a dead step the two expectations agree exactly.

Thus the thresholds and gap values do not change when the induction tolerance is enlarged. The proof of their validity requires the Gram-floor check

\[
A_je\le1/(2X).
\tag{52}
\]

This is precisely the qualification in **G1(d)**. It is visible in [gap_of_record](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/Gap.lean) and [ChkSetup](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/Good.lean).

If

\[
2K\max_{j,F}G_{j,F}(X)\le\nu^{1/16},
\tag{53}
\]

then each eligible floor plus gap is at most \(\nu^{1/8}/(K\sqrt{n_a})\), for \(K>0\). Summing over at most \(K\) steps gives

\[
\sum_j L_{j,F}
\le \frac{\nu^{1/8}}{\sqrt{n_a}}
=\epsilon_0\beta_a.
\tag{54}
\]

The tagged inequality in (36) follows by (1). For \(K=0\) every such sum is zero.

### 5.7 The corrected smallness condition

There are finitely many controlled quantities \(D_k'\), \(XT_k\), \(XA_k\), and the corresponding smallness coefficients of the chain packages. Choose \(C_{\rm sm}\ge1\) and \(c_{\rm sm}\in\mathbb N\) so that

\[
C_{\rm sm}X^{c_{\rm sm}}
\]

dominates all of them, and also dominates half of every coefficient multiplying the tolerance in a `small` field of `ChkSetup`.

The sufficient check is

\[
\boxed{
e_{\rm end}\le
\min\left\{
r_\theta,\frac1{2C_{\rm sm}X^{c_{\rm sm}}}
\right\}.
}
\tag{55}
\]

The factor \(C_{\rm sm}\) matters with the size convention in the question. It cannot always be absorbed by increasing the exponent of \(\rho\), since \(\rho\) can equal one.

For example, a gate \(1-4\theta\) at centre zero has pivot one. A displacement \(1/4\) can make its empirical pivot zero, although \(1/4\le1/(2\rho^c)\) for every \(c\) when \(\rho=1\). A scalar map such as

\[
\Phi(x)=\min(1/4,M|x|)
\]

applied to an empirical Gaussian mean can produce exactly this displacement. For widths large compared with the fixed gate and sampling constants but small compared with \(M^2\), the displacement occurs with high probability. The production of a zero pivot is compatible with successful sampling at the input Gaussian step.

This illustrates why the coefficient-free cap is insufficient as a deterministic step hypothesis.

Equivalent repairs are to use (55), replace the size by \(2X\) and increase its exponent, or impose all the actual smallness inequalities individually. An existential width threshold on \(D_R\) can also enforce (55).

---

## 6. Exact treatment of inactive instructions

This part is needed when scalar feedback affects arbitrary Borel gates.

### Lemma 6.1 — A common null set

Let \(U\) be an open zero neighbourhood for an inactive gate. Assume

\[
\phi(\cdot;\eta)=0\quad\lambda_{\rm act}\text{-a.e.}
\qquad(\eta\in U).
\]

Then there is one Borel Lebesgue-null set \(Z\) such that

\[
u\notin Z,\ \eta\in U\quad\Longrightarrow\quad \phi(u;\eta)=0.
\tag{56}
\]

**Proof.** Choose a countable dense \(D\subset U\), and put

\[
Z=\bigcup_{\eta\in D}\{u:\phi(u;\eta)\ne0\}.
\]

The set is Borel and null. Outside \(Z\) the continuous scalar section vanishes on \(D\), hence throughout \(U\). ∎

### Lemma 6.2 — Restricted row absolute continuity

For each fixed profile and each successful execution prefix, the law of an individual empirical active row, restricted to the event that this prefix has succeeded, is absolutely continuous with respect to active Lebesgue measure.

**Proof.** Induct over the execution order.

At the empty prefix, the row lies in the zero-dimensional space.

A scalar instruction changes no rows. A dead vector instruction appends zero and adds no active coordinate. Restricting the event further preserves absolute continuity.

At a live vector instruction, condition on the preceding transcript. On the successful preceding event, the new coordinate of a fixed row has a Gaussian conditional marginal with variance

\[
\widehat q_j(1-P_{ii})\ge\frac1{4X}>0,
\tag{57}
\]

by (41) and (50)–(51).

For any null set in the extended active space, Fubini gives a null exceptional set of preceding rows outside which its one-dimensional sections are null. The induction hypothesis discards the exceptional preceding rows. Conditional absolute continuity discards the remaining sections. Any subsequent restriction preserves the conclusion. ∎

By a finite union over the rows and instructions, the empirical evaluations avoid all the null sets of Lemma 6.1 on successful prefixes, outside a single probability-zero event for the given profile.

Consequently an inactive gate has exactly zero empirical input and output whenever the earlier scalar errors lie within the safe radius. An inactive earlier opposite gate gives exactly zero empirical Gram at a return.

These assertions supply the dead fields in the induction. Approximating a zero Gram by a small Gram would not suffice.

---

## 7. G1 — The forward tolerance recursion

### 7.1 Why the proposed block maximum can fail

The formula in the question is correct when its time groups contain no internal scalar dependencies. It fails for general interleaving with multiple dependent scalars at one vector time.

**Counterexample.** Take one fresh Gaussian vector \(Z_1,\ldots,Z_\nu\) with i.i.d. standard normal entries. Immediately after it execute

\[
\widehat\theta_1=\frac1\nu\sum_i Z_i,\qquad
\widehat\theta_2=|\widehat\theta_1|^{1/2},\qquad
\widehat\theta_3=|\widehat\theta_2|^{1/2}.
\]

All population scalar centres are zero. The maps are continuous with the valid modulus \(\omega(t)=\sqrt t\). The vector gate is constant, there is no refocusing, and \(\rho=1\).

The single block maximum in the question gives, for fixed constants,

\[
e_1=O(\epsilon_0^{1/2})=O(\nu^{-3/16}).
\]

But

\[
\widehat\theta_3
=\nu^{-1/8}|G|^{1/4},
\qquad G\sim N(0,1).
\]

Therefore

\[
\Pr\{|\widehat\theta_3|\le e_1\}
\le
\Pr\{|G|\le C\nu^{-1/4}\}\longrightarrow0.
\tag{58}
\]

The proposed bound fails with probability tending to one, whereas the quantitative sampling event has probability tending to one. Also \(e_1\to0\), so any fixed positive smallness cap is eventually satisfied.

The problem is the missing composition of the two moduli.

### 7.2 Corrected recursion

There are two equivalent implementations.

**Execution-position implementation.** Index all vector and scalar instructions by \(r=1,\ldots,K+L\). Start at \(e_0=\epsilon_0\). Define

\[
\boxed{
e_{r+1}=
\begin{cases}
e_r,&\text{vector instruction},\\[2mm]
\max\{e_r,M_\ell(X)e_r\},&\text{moment }\ell,\\[2mm]
\max\{e_r,\omega_\ell(e_r)\},&\text{scalar map }\ell.
\end{cases}
}
\tag{59}
\]

The moment coefficients \(M_\ell(X)\) are given below.

One can use \(\omega_\ell(C_\theta X^{c_\theta}e_r)\) if the scalar input tuple has a corresponding controlled conversion factor. For the direct tuple of earlier scalars in the sup norm, the factor is exactly one.

**Vector-prefix implementation.** Let the scalar instructions at time \(k\) be \(\ell_1,\ldots,\ell_m\) in program order. Define

\[
F_\ell(u)=
\begin{cases}
\max\{u,M_\ell(X)u\},&\ell\text{ a moment},\\
\max\{u,\omega_\ell(u)\},&\ell\text{ a map}.
\end{cases}
\]

Use

\[
\boxed{
e_{k+1}=F_{\ell_m}\circ\cdots\circ F_{\ell_1}(e_k)
}
\tag{60}
\]

for the scalar block after vector instruction \(k\). An empty composition is the identity. Scalars at time zero, if present, are handled before the first vector instruction. In this setting they are deterministic and exact.

For a family of scalars having no internal dependencies, one can use the maximum over their individual output bounds applied to the incoming tolerance.

The execution-position implementation makes the proof simplest. Equation (60) recovers one stored tolerance per vector prefix.

### 7.3 Moment coefficients

Consider a moment \(\ell\) evaluated after vector prefix \(k\). For its fitted terminal family apply (25) and (28).

With preceding errors bounded by \(e\),

\[
\begin{aligned}
|\widehat\theta_\ell-\theta_\ell^*|
&\le \epsilon_0+
J_{\psi_\ell}(X)D_k'(X)e\\
&\le\big(1+J_{\psi_\ell}(X)D_k'(X)\big)e.
\end{aligned}
\tag{61}
\]

Choose \(M_\ell(X)=C_\ell X^{c_\ell}\) dominating the coefficient in parentheses.

This coefficient depends on the earlier record constants, the graph, the terminal moment's class and polynomial jet envelope, the scalar boxes and the population certificates. It is independent of \(e\), \(\epsilon_0\) and the probability order.

The final observable has an analogous coefficient \(M_f(X)\).

There is no dependence on constants of later instructions. Thus the moment constants may be constructed in the same forward pass that constructs the vector constants.

### 7.4 Scalar-map modulus

Let \(\mathcal C_\ell^\Phi\) be the compact closure of the population inputs of \(\Phi_\ell\). On the fixed safe neighbourhood define, for \(0\le t\le r_\theta\),

\[
\omega_\ell(t)=
\sup\left\{
|\Phi_\ell(y)-\Phi_\ell(x)|:
x\in\mathcal C_\ell^\Phi,\
\|y-x\|_\infty\le t
\right\}.
\tag{62}
\]

The supremum is finite by compactness and continuity. This function is nondecreasing, satisfies \(\omega_\ell(0)=0\), and obeys

\[
\lim_{t\downarrow0}\omega_\ell(t)=0.
\tag{63}
\]

For the last assertion, otherwise there are \(x_h\in\mathcal C_\ell^\Phi\) and \(y_h\) with \(\|x_h-y_h\|\to0\) and output differences bounded below by a fixed positive number. Pass to a convergent subsequence of \(x_h\). The corresponding \(y_h\) have the same limit. Continuity there contradicts the lower bound.

For a total recursion one may extend \(\omega_\ell\) constantly beyond \(r_\theta\). The proof uses the modulus only at inputs inside its safe range.

### Theorem 7.1 — Forward induction on the quantitative record

**PROVED.** Construct the fitted chains and record coefficients as above. Assume the fixed sampling, energy and numerical width conditions of §5.6, and the smallness condition (55) for the final tolerance of (59).

On the resulting simultaneous good event, with the null exceptions of §6 removed, the following hold.

1. Every vector instruction \(j\) satisfies (4)–(5) at its incoming tolerance.
2. Every scalar \(\ell\) satisfies
   \[
   |\widehat\theta_\ell-\theta_\ell^*|\le e_{r(\ell)},
   \tag{64}
   \]
   where \(r(\ell)\) is its execution position after updating the tolerance.
3. Every fitted parameter is in its prescribed cube.
4. Every inactive step is exactly zero.
5. Every required projection satisfies \(\operatorname{diag}P\le1/2\).
6. The final observable satisfies
   \[
   \left|\widehat\mu_{K,c}f_{\widehat\theta}
   -\mu^*_{K,c}f_{\theta^*}\right|
   \le M_f(X)e_{\rm end}.
   \tag{65}
   \]

**Proof.** Induct on execution position.

At the empty prefix the records are empty and the scalar errors are zero.

Suppose the assertions hold before the next instruction. Write \(e\) for its incoming tolerance. By construction,

\[
\epsilon_0\le e\le e_{\rm end}.
\tag{66}
\]

Every earlier vector record can be weakened to tolerance \(e\) using Lemma 5.1. Every earlier scalar has error at most \(e\) by monotonicity.

The terminal cap (55) gives

\[
D_k'(X)e\le\tfrac12,\quad
XT_ke\le\tfrac12,\quad
XA_je\le\tfrac12
\]

for every relevant step. All preceding matched parameters remain in their cubes. The exact dead conditions persist.

There are three cases.

**Vector instruction.** Apply the fitted parameter construction of §5.2. The earlier local sampling and leverage estimates give (36) because \(\epsilon_0\le e\). If the current gate or opposite feature is inactive, use Lemmas 6.1–6.2 and the safe scalar radius to obtain the required exact zero conditions.

The four comparisons (38) now hold. Equations (41)–(45) give the new step record at tolerance \(e\). Equations (50)–(51) give the leverage bound. The new local sampling checks and energy checks are included in the simultaneous event for subsequent chains.

The scalar tuple is unchanged and the tolerance remains \(e\).

**Moment instruction.** The preceding vector record, the matched parameter and the moment's fitted local events give (61). Its right side is at most the outgoing tolerance in (59). The new scalar belongs to its prescribed box by (55). Rows do not change. All previous bounds persist.

**Scalar-map instruction.** Its earlier input tuple is within \(e\) of its population input. Equations (55) and (62) imply

\[
|\widehat\theta_\ell-\theta_\ell^*|
\le\omega_\ell(e)\le e_{r+1}.
\]

The rows do not change, and the new scalar is in its box.

This exhausts the execution order and proves assertions 1–5. Applying (61) to the final fitted observable instead of a new moment gives (65). ∎

Notice that the transition parameters are allowed errors \(A_je\), while the physical scalars have errors \(e\). There is no need for the combined parameter error of the earlier P484 induction to be at most \(e\) without a coefficient.

---

## 8. The good-event probability and the \(D_R\) conclusion

### 8.1 A point about the fifth chain

There is a genuine distinction between the existing fifth-slot conclusion and the fitted comparison needed here.

The current [good_error proof](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/PopRate.lean) for the extra population ladder has a bound of the form

\[
\epsilon_0+\epsilon_0\nu^{1/16}P(X).
\tag{67}
\]

That is sufficient for the original quantitative theorem. Directly replacing \(\epsilon_0\) by the current scalar tolerance in (67) would give a term \(e\nu^{1/16}P(X)\).

For continuous scalar maps this can fail to tend to zero.

For example, a map with modulus comparable to \(1/|\log t|\) near zero can produce \(e\) of order \(1/\log\nu\). Multiplying this by \(\nu^{1/16}\) destroys convergence.

The correction is to use the fitted chain for the moments and final observable as in (25), (28), (61) and (65). The energy factor remains confined to the local leverage gap. It never multiplies a scalar displacement.

### 8.2 Probability of the enlarged fitted event

Here is an explicit way to verify that the event enlargement retains the probability order and the independence of the size exponent from \(s\).

Let \(N_F\) be the number of terminal chains. With separate chains for the four tests, \(L\) possible moments and one final observable, one may take

\[
N_F\le4K+L+1.
\]

There are at most \(KN_F\) eligible local chain checks. Adding any fixed number of auxiliary tests changes this finite count only.

Let \(Z(X)\) be a controlled common upper bound for all step coefficients, chain amplitudes, primitive envelopes, inverse scales and the coefficients of the deterministic energy and leverage estimates. Let \(d_*\ge1\) bound their row growth degrees, including the finitely many gap energy degrees.

All these choices precede the probability order.

**Stopped moment estimate.** For every fixed integer \(h\ge1\), every row and every successful prefix \(E\),

\[
\mathbb E[\mathbf1_E(1+\|u\|)^h]
\le C_h X^{a h},
\tag{68}
\]

where \(a\) is independent of \(h\).

Indeed, on a successful preceding prefix the executed gate scalar inputs lie in their boxes, and the fitted mean and scale bounds give an inequality

\[
1+\|(u,Y)\|
\le C X^b(1+\|u\|)^d(1+|G|)
\]

in the conditional Gaussian marginal representation, with \(d\ge1\) and \(C,b\) fixed by the step certificates. Raise to \(h\), drop the additional indicator of success at the new step, and integrate conditionally. If the preceding moment exponent is \(a_{\rm old}\), the new exponent can be chosen as

\[
a_{\rm new}=b+d\,a_{\rm old}.
\]

Start at zero and iterate at most \(K\) times. The constants \(C_h\) involve the corresponding Gaussian moments and program envelopes. This proves (68). No independence of empirical rows is required.

The same proof and the polynomial envelopes give an exponent \(a_*\), independent of \(h\), bounding the stopped \(h\)-th moments of all local chain envelopes and all energy functions by

\[
C_h'X^{a_*h}.
\tag{69}
\]

Increase \(a_*\) to at least one.

Choose the polynomial size condition sufficiently strong that

\[
X^{a_*}\le\nu^{1/128},
\tag{70}
\]

and (51), (53) hold. Each requirement follows from a condition \(C_0X^{c_0}\le\sqrt\nu\) with \(C_0,c_0\) independent of \(s\).

For a prescribed \(s\ge0\), put \(s_1=\lceil s\rceil+1\).

**Energy checks.** Use Markov's inequality and (69) at order \(32s_1\), at the energy threshold \(\nu^{1/16}\). Jensen's inequality permits replacing the power of an empirical average by the empirical average of the power. The failure probability of one such check on the preceding successful event is at most

\[
C_{32s_1}'X^{32a_*s_1}\nu^{-2s_1}
\le C_{32s_1}'\nu^{-7s_1/4}.
\tag{71}
\]

The same argument supplies the higher-degree energy checks used in the projected-floor proof.

**Local sampling checks.** Condition on the successful preceding transcript. The branch functions satisfy the cube family hypotheses with dimension (18). During cube differentiation the actually drawn mean, projection and scale are frozen.

Apply the accepted projected-floor lemma with order \(h=16s_1\) and the choice (49). Its threshold is \(\eta\sqrt{m_L/n_a}\). The envelope moment required by that lemma is \(4h+4=64s_1+4\). After integrating the conditional bound and applying (69), its failure cost is bounded by

\[
C_{p,h,\eta}
\frac{1+X^{a_*(64s_1+4)}}{m_L^{16s_1}}.
\]

Since \(m_L\ge\nu^{1/4}/2\), (70) makes this at most

\[
C_{p,h,\eta}'\,
\nu^{-4s_1+(64s_1+4)/128}
\le C_{p,h,\eta}'\nu^{-s_1}.
\tag{72}
\]

For the conditional application one first establishes the current input record and leverage from the preceding successful prefix. The new vector draw is then sampled. This order avoids any conditioning on future successes.

The exact inactive checks fail on successful prefixes with probability zero by §6.

Sum the first-failure probabilities of the finitely many checks. This proves that constants \(C_0,c_0\) independent of \(s\), and \(K_s<\infty\), can be chosen so that

\[
\boxed{
C_0X^{c_0}\le\sqrt\nu
\quad\Longrightarrow\quad
\Pr(E^c)\le K_s\nu^{-s},
}
\tag{73}
\]

provided the deterministic forward smallness conditions hold.

Here \(K_s\) depends on \(p,K,N_F\), the finite primitive and chain certificates, the stopped Gaussian moment constants for orders determined by \(s_1\), and the projected-floor constants. The polynomial exponent in the size condition is independent of \(s\).

The adaptive Gaussian resampling identity continues to hold with feedback. At each fresh matrix use, orthogonal Gaussian decomposition is conditional on the earlier transcript, which fixes its input. Intervening scalars are measurable functions of that transcript and later revealed draws. They reveal no additional information about the independent residual of that matrix. At its return, the usual projected conditional law follows. Induction transfers (73) from the stage-seed construction to the matrix execution.

### 8.3 Uniform convergence of the forward tolerances

On \(D_R\), Proposition 2.4 gives \(\rho\le\rho_R\). The safe scalar radius has a uniform positive lower bound \(r_R\). Set

\[
X_R=\rho_R/r_R.
\]

Replace every moment coefficient in (59) by its uniform upper bound \(M_{\ell,R}=C_\ell X_R^{c_\ell}\). Use the common compact moduli (62). Write \(E_r(\nu)\) for the resulting deterministic tolerances.

Initially

\[
E_0(\nu)=\nu^{-3/8}\longrightarrow0.
\]

If \(E_r(\nu)\to0\), then a vector step retains this limit. A moment step satisfies

\[
E_{r+1}(\nu)=\max(1,M_{\ell,R})E_r(\nu)\longrightarrow0.
\]

A map step satisfies

\[
E_{r+1}(\nu)=
\max\{E_r(\nu),\omega_\ell(E_r(\nu))\}
\longrightarrow0
\]

by (63).

Finite induction proves

\[
\boxed{E_{\rm end}(\nu)\longrightarrow0.}
\tag{74}
\]

Every profile-specific recursion is bounded by this recursion, by monotonicity. Thus the convergence is uniform over \(D_R\).

### Theorem 3 — Every-order tracking on \(D_R\)

**PROVED.** Under §1.2, for every admissible observable \(f\), every \(\varepsilon>0\) and every \(s\ge0\), there is a finite \(B_{\varepsilon,s}\) such that for all \(n\in D_R\),

\[
\boxed{
\begin{aligned}
\Pr_n\bigg\{
&\left|\operatorname{Ave}_c f(u_i;\widehat\theta)
-\int f(u;\theta^*(n))\,d\mu^*_{K,c,n}(u)\right|
\ge\varepsilon\\
&\quad\text{or}\quad
\max_{\ell<L}|\widehat\theta_\ell-\theta_\ell^*(n)|
\ge\varepsilon
\bigg\}
\le B_{\varepsilon,s}\nu^{-s}.
\end{aligned}
}
\tag{75}
\]

**Proof.** By (74), choose an integer \(\nu_0(\varepsilon)\ge2\) such that for all \(\nu\ge\nu_0(\varepsilon)\),

\[
\begin{aligned}
C_0X_R^{c_0}&\le\sqrt\nu,\\
E_{\rm end}(\nu)&\le
\min\left\{r_R,\frac1{2C_{\rm sm}X_R^{c_{\rm sm}}}\right\},\\
(1+M_f(X_R))E_{\rm end}(\nu)&<\varepsilon.
\end{aligned}
\tag{76}
\]

Theorem 7.1 makes the event in (75) a subset of \(E^c\). Apply (73).

For \(1\le\nu<\nu_0(\varepsilon)\), use the trivial probability bound one. A valid constant is

\[
\boxed{
B_{\varepsilon,s}=K_s+\nu_0(\varepsilon)^s.
}
\tag{77}
\]

The threshold depends on \(\varepsilon\), the program, \(R\), the gate, moment and test envelopes, the compact scalar-map moduli, the inactive neighbourhoods and the positive support floors. It can be chosen independently of \(s\) with the probability accounting above. ∎

This replaces the backward tolerance construction and explicit constant (68) by a forward limit proof and an existential threshold.

---

## 9. The quantitative version and the correct size

### 9.1 Hypotheses for Theorem \(3'\)

Assume a profile family with the following certificates.

1. Each gate, moment and observable has polynomially bounded mixed scalar jets on the required boxes, with the bounds polynomial in \(\rho\).
2. Population scalar centres, moments and slope certificates are polynomially controlled in \(\rho\).
3. Every scalar map has a Lipschitz bound on the relevant boxes of the form
   \[
   |\Phi_\ell(x)-\Phi_\ell(y)|
   \le L_\ell\rho^{b_\ell}\|x-y\|_\infty.
   \tag{78}
   \]
4. Active pivots and inactive steps satisfy the prescribed branches. The inactive zero neighbourhoods and the scalar regularity boxes contain the radius-\(r_\theta(n)\) box about the corresponding centres.

The global `PolyJet` and `PolyLip` hypotheses of the current formalisation provide the required primitive growth and scalar-map bounds, using the quantitative population theorem for the centres. If only local regularity on compact sets is assumed, polynomial dependence outside \(D_R\) requires a separate certificate.

Put

\[
r(n)=\min(1,r_\theta(n)),
\qquad
X(n)=\frac{\rho(n)}{r(n)}.
\tag{79}
\]

If live/dead patterns vary across profiles, one may apply the argument separately on each of the at most \(2^K\) patterns, with uniform certificates, and take finite maxima of the resulting constants.

### 9.2 Polynomial propagation

At a moment, (59) gives a multiplier bounded by \(1+C_\ell X^{c_\ell}\). At a scalar map, (78) gives a multiplier bounded by \(1+L_\ell X^{b_\ell}\).

Therefore

\[
e_{\rm end}\le
\epsilon_0
\prod_{\ell\ {\rm moment}}(1+C_\ell X^{c_\ell})
\prod_{\ell\ {\rm map}}(1+L_\ell X^{b_\ell}).
\]

As \(X\ge1\),

\[
\boxed{
e_{\rm end}\le C_eX^{c_e}\nu^{-3/8},
}
\tag{80}
\]

where one can take

\[
C_e=\prod_{\ell\ {\rm moment}}(1+C_\ell)
\prod_{\ell\ {\rm map}}(1+L_\ell),
\qquad
c_e=\sum_{\ell\ {\rm moment}}c_\ell+
\sum_{\ell\ {\rm map}}b_\ell.
\tag{81}
\]

For the observable and the scalar maximum together, choose \(C_*,c_*\) with

\[
(1+M_f(X))C_eX^{c_e}\le C_*X^{c_*}.
\]

Theorem 7.1 gives

\[
\max\left\{
|\widehat\mu f_{\widehat\theta}-\mu^*f_{\theta^*}|,
\|\widehat\theta-\theta^*\|_\infty
\right\}
\le C_*X^{c_*}\nu^{-3/8}.
\tag{82}
\]

For smallness, choose \(D\ge1,d\in\mathbb N\) satisfying

\[
D X^d\ge
2C_{\rm sm}X^{c_{\rm sm}}C_eX^{c_e}
+C_eX^{c_e+1}.
\]

The condition

\[
D^2X^{2d}\le\sqrt\nu
\]

gives \(DX^d\le\nu^{1/4}\), hence \(DX^d\nu^{-3/8}\le1\). It implies (55), including the radius check since \(r^{-1}\le X\).

Combining this condition with (73) by increasing \(C_0,c_0\) gives a single polynomial width condition independent of the order \(s\).

### Theorem \(3'\) — Quantitative tracking with scalar feedback

**PROVED.** There exist \(c,c_0\in\mathbb N\) and \(C_0>0\), depending only on the program, graph, class, polynomial growth and jet certificates and scalar-map certificates, such that for every \(s\ge0\) there is \(K_s'<\infty\) satisfying the following.

For every \(0<\kappa<1/8\) and every profile with

\[
\nu\ge2,\qquad
X^{c_0}\le\sqrt\nu/C_0,
\]

one has

\[
\boxed{
\Pr_n\left\{
\max\left(
|\widehat\mu f_{\widehat\theta}-\mu^*f_{\theta^*}|,
\|\widehat\theta-\theta^*\|_\infty
\right)
\ge X^c\nu^{-\kappa}
\right\}
\le K_s'\nu^{-s}.
}
\tag{83}
\]

The constants \(c,c_0,C_0\) are independent of \(s,\kappa\). The constant \(K_s'\) is independent of \(\kappa\). The same assertion applies to profile-dependent observables under a common jet envelope, with their corresponding individual good events.

**Proof.** Take \(c=c_*\) in (82). If \(\nu\ge(2\max(1,C_*))^4\), then

\[
C_*\nu^{-3/8}
\le\tfrac12\nu^{-1/8}<\nu^{-\kappa}.
\]

Apply (73) and (82). For smaller widths increase the probability constant by \((2\max(1,C_*))^{4s}\). ∎

In particular, along any family with \(X=\nu^{o(1)}\), every fixed positive tolerance is eventually attained with failure probability \(O_s(\nu^{-s})\).

### 9.3 Is \(\rho/r_\theta\) the right size?

**Yes, as a sufficient polynomial size**, after capping the radius at one.

The equivalent size \(\max(\rho,r^{-1})\) works as well, since

\[
\max(\rho,r^{-1})\le\rho/r
\le\max(\rho,r^{-1})^2.
\]

If \(r^{-1}\) is polynomially controlled by \(\rho\), then \(\rho\) alone suffices after increasing the exponents.

Without such a condition, \(\rho\) alone does not suffice in general.

### Counterexample — Superpolynomially shrinking inactive neighbourhood

Take integers \(m\to\infty\), widths

\[
n_c=N_m=\lceil e^m\rceil,\qquad n_b=m^2N_m.
\]

All other widths are \(N_m\).

Use the returning pair

\[
z=A\mathbf1/\sqrt{n_c},
\qquad
x=A^\top z/\sqrt{n_b}.
\]

Introduce the moment \(T=\operatorname{Ave}_c x\). The exact formulas are

\[
T^*=m,
\qquad
\widehat T=m\,\operatorname{Ave}_b z^2.
\tag{84}
\]

Using an independent fresh Gaussian vector \(Y\) of width \(N_m\), introduce the moment \(H=\operatorname{Ave}Y\). Then

\[
H^*=0,\qquad
\widehat H\sim N(0,N_m^{-1}).
\]

Use one more fresh matrix with the constant-in-row gate

\[
\phi(u;T,H)=\big(H-e^{-T^2}\big)_+^{L+2}.
\tag{85}
\]

This gate has the required mixed derivatives through order \(L\), with global polynomial bounds. The scalar maps, if any are needed, can be identities.

At each population centre the final gate vanishes throughout an open neighbourhood. Its population pivot is zero. The other pivots are one, and the only nontrivial refocusing weight is \(m\). Consequently

\[
\rho=1+m=\nu^{o(1)}.
\]

However, by the law of large numbers,

\[
\Pr\{\widehat T\ge m/2\}\to1.
\]

On that event \(e^{-\widehat T^2}\le e^{-m^2/4}\), while

\[
\Pr\{\widehat H>e^{-m^2/4}\}
=
\Pr\{G>\sqrt{N_m}e^{-m^2/4}\}\to\tfrac12.
\]

With probability at least \(1/2-o(1)\), (85) is strictly positive at the executed scalars.

Conditionally on this event, the final fresh vector has nondegenerate Gaussian row marginals, so every row is nonzero almost surely. The bounded Borel test

\[
f(y)=\mathbf1_{\{y\ne0\}}
\]

has empirical average one and population expectation zero.

Thus even fixed-tolerance tracking fails with probability bounded away from zero, despite subpolynomial \(\rho\).

The radius at the centre \((m,0)\) is at most \(e^{-m^2}\). The enlarged size (79) excludes precisely this uncontrolled situation.

---

## 10. Formalisation consequences

The following is a sufficient sequence of lemmas for implementing the argument.

1. **`StepRecord.mono_eps` and `Record.mono_eps`.** Prove (46)–(47) by fieldwise multiplication and recursion.
2. **Scalar matching coordinates.** Extend `FitData` with an order-preserving embedding of \(L\) scalar axes disjoint from the slope and scale axes. Extend `exists_param` by (19) and (35).
3. **Parameterised fitted features.** Replace the parameter-independent `feature` in the fitted mean by its scalar jet, using the read restrictions and (27). Preserve the existing floor-span weights.
4. **Joint terminal families.** Use `test_close` and `test_cross` directly for the scalar-parameterised terminal jets. The empirical endpoint and chain endpoint use the same fitted parameter. The comparison endpoint is the cube centre.
5. **Parameterised extra slots.** Construct fitted chains for every moment and for the observable. Avoid the population-ladder factor \(\nu^{1/16}\) in the feedback error.
6. **`ChkSetup` at a larger tolerance.** Keep `thr`, `gapErr`, energy bounds and cube constants unchanged. Supply the new smallness hypotheses, weaken the local error sums, and reapply `gap_of_record` at the new tolerance. The `gap` field cannot be transported by weakening its input record in the reverse direction.
7. **Scalar-block induction.** Within time \(k\), induct on the scalar index in program order. This is the empirical analogue of the same-time scalar induction already used in [Population.lean](https://github.com/SwayStar123/Tensor-Engine/blob/master/formal/TensorEngine/Proofs/DyckTracking/Population.lean).
8. **Inactive common-null lemma.** Combine one countable dense scalar subset per zero neighbourhood with restricted active-row absolute continuity.
9. **Uniform convergence.** For continuous maps use the finite forward-composition limit (74). For polynomial Lipschitz maps use the product estimate (80).

The main numerical invariant can be stated compactly as

\[
\boxed{
\begin{gathered}
\epsilon_0=\nu^{-3/8}\le e_r\le e_{\rm end},\\
e_{\rm end}\le
\min\left(r_\theta,(2C_{\rm sm}X^{c_{\rm sm}})^{-1}\right),\\
\operatorname{StepRecord}_j(B_j,c_j,e_{r(j)})
\quad\text{for every executed vector }j,\\
|\widehat\theta_\ell-\theta_\ell^*|\le e_{r(\ell)}
\quad\text{for every executed scalar }\ell.
\end{gathered}
}
\]

The statistical scale is fixed once. The deterministic tolerances propagate forward. All dependence on earlier scalar errors enters through the matched cube displacement, and the tagged comparison retains the floor-span factor. This closes the four requested gaps under the corrected hypotheses.