# Sharp uniform convergence and spread attention for every fixed training horizon

Give complete proofs or explicit counterexamples. Label each research part **PROVED**, **REFUTED** (with a counterexample), or **OPEN** (with the precise remaining gap). State every hypothesis, the dependence of every constant, every logarithmic correction, and whether each hypothesis is necessary or merely sufficient.

The goal is a complete theorem for **every fixed integer \(T\ge2\)**, with explicit dependence on \(T\), concerning joint width–sequence-length convergence and trained attention spread. A theorem only for the next training step is not the requested endpoint. A recurrence defining constants or sharp exponents for all fixed \(T\) is acceptable.

Everything in **GIVENS** is established and may be used without proof. Do not spend the answer re-deriving those results. No repository access is needed.

## Setting

Let \(n\to\infty\), \(S=S_n\to\infty\), and initially allow \(S\le n^\gamma\), where \(\gamma>0\) is fixed. The training horizon \(T\), learning-rate constant \(\eta>0\), and loss-control constant \(L<\infty\) are independent of \(n,S\).

**Tokens.** The frozen deterministic tokens \(H_0,\ldots,H_{S-1}\in\mathbb R^n\) have normalized Gram matrix
\[
C_{pq}=\frac{\langle H_p,H_q\rangle}{n},\qquad C\succeq0,\qquad C_{pp}=1.
\]
Always impose realizability, \(\operatorname{rank}C\le n\). In particular, \(C=I\) and
\[
C=(1-\rho)I+\rho\mathbf1\mathbf1^\top,\qquad 0\le\rho<1,
\]
have rank \(S\), so require \(S\le n\). Orthogonal invariance makes the law depend only on \(C\).

**Network.** Independently initialize every entry of
\[
W_Q,W_K,W_V,W_O\in\mathbb R^{n\times n},\qquad v\in\mathbb R^n
\]
as \(N(0,1)\). Define
\[
Q_p=n^{-1/2}W_QH_p,\quad K_p=n^{-1/2}W_KH_p,\quad
V_p=n^{-1/2}W_VH_p,
\]
\[
s_{pq}=\frac{\langle Q_p,K_q\rangle}{n},\qquad
P_{pq}=\frac{\mathbf1_{\{q\le p\}}e^{s_{pq}}}
{\sum_{j=0}^{p}e^{s_{pj}}},
\]
\[
A_p=\sum_{q\le p}P_{pq}V_q,\qquad
Y_p=n^{-1/2}W_OA_p,\qquad f_p=\frac{\langle v,Y_p\rangle}{n}.
\]

**Loss and training.** Use
\[
\mathcal L_S=\frac1S\sum_{p=0}^{S-1}\ell_{S,p}(f_p),
\]
where the losses are deterministic, fixed for each \(S\), and satisfy the strengthened hypotheses
\[
|\ell_{S,p}'(0)|\le1,\qquad
|\ell_{S,p}'(x)-\ell_{S,p}'(y)|\le L|x-y|
\tag{L}
\]
with one common \(L\), uniformly in \(S,p,x,y\). Perform simultaneous gradient updates of all five parameter arrays with learning rate
\[
\eta nS^\beta.
\]
There is no additional minibatch randomness. Write
\[
a=\eta S^{\beta-1},\qquad \theta=\eta S^\beta=aS.
\]
Thus training with the averaged loss is exactly training with the sum loss and learning rate \(an\).

The principal positive scaling to investigate is
\[
\boxed{\beta=\frac23,}
\tag{E-rate}
\]
which genuinely normalizes the two-step mean-square scores for fixed positive equicorrelation and constant-target squared loss. It is not a universal normalization for other data or losses.

Write \(s^t,P^t\) for the executed quantities after \(t\) updates. For each finite \(S\), write \(s^{*,t}\) for the deterministic fixed-\(S\), infinite-width limit evaluated at the specified \(C\), losses, and \(a\). Set \(P^{*,t}\) equal to its causal softmax.

For a row of length \(k=p+1\), define
\[
P_{\max}^t(p)=\max_{q\le p}P_{pq}^t,\qquad
K_{\rm eff}^t(p)=\left(\sum_{q\le p}(P_{pq}^t)^2\right)^{-1},
\]
\[
\Delta_p^t=\max_{q,q'\le p}|s_{pq}^t-s_{pq'}^t|,
\qquad
\mathcal E_{n,S,T}=
\max_{0\le t\le T}\max_{q\le p<S}|s_{pq}^t-s_{pq}^{*,t}|.
\]
The convergence target is this error in the **raw scores**, not an error modulo rowwise additive constants.

The requested aggregate spread conclusions are
\[
K_{\rm eff}^t(p)=\Theta(k),\qquad P_{\max}^t(p)=O(k^{-1}),
\tag{Spread}
\]
uniformly over the stated rows and \(t\le T\). Distinguish these from the stronger assertion that **every** unmasked weight is two-sided \(\Theta(k^{-1})\).

There are two separate data settings of particular interest:

- **Equicorrelation:** \(C=(1-\rho)I+\rho\mathbf1\mathbf1^\top\), with fixed \(0<\rho<1\). The central unresolved benchmark uses \(\ell_{S,p}(f)=\tfrac12(f-1)^2\). Distinguish it from the full loss class (L).
- **The one-line Gram condition:** for specified relevant prefix lengths \(k_0(S)\le k\le S\), assume
  \[
  \boxed{
  \inf_{k_0(S)\le k\le S}\ \min_{0\le i<k}
  \frac{\#\{0\le j<k:C_{ij}=1\}}{k}\ge\delta_0>0.
  }
  \tag{G}
  \]
  Since tokens have unit normalized norm, \(C_{ij}=1\) means that the tokens are identical.

These are separate settings. Distinct equicorrelated tokens with \(0<\rho<1\) do not satisfy (G) on growing prefixes with a fixed \(\delta_0>0\).

## GIVENS — established results, not questions

### 1. Fixed-\(S\) limits, exact updates, and the dependence correction — PROVED

For every fixed \(S,T\), executed scores, attention weights, outputs, and backward signals at the attention weights converge in probability to deterministic limits. There is no growing-\(S\) rate implicit in this qualitative theorem. At initialization and after one update,
\[
s^{*,0}=s^{*,1}=0.
\]
In particular, \(P^{*,0}=P^{*,1}=U\), where
\[
U_{pq}=\frac{\mathbf1_{\{q\le p\}}}{p+1}.
\]

The following exact normalized formulation is available. Put
\[
h_p=H_p/\sqrt n,\quad M_X=W_X/\sqrt n,\quad
r=v/\sqrt n,\quad O=M_O,
\]
\[
q_p=M_Qh_p,\quad k_p=M_Kh_p,\quad z_p=M_Vh_p.
\]
Then \(s_{pq}=q_p^\top k_q\) and
\[
b_q=r^\top Oz_q,\quad f_p=\sum_qP_{pq}b_q,\quad
d_p=\ell_{S,p}'(f_p),
\]
\[
\mathcal G_{pq}=d_pP_{pq}(b_q-f_p),\quad
m=\frac1S\sum_{p,q}d_pP_{pq}z_q,\quad
\chi_i=\frac1S\sum_{p,q}d_pP_{pq}C_{qi}.
\]
The simultaneous updates are exactly
\[
\begin{aligned}
q_i'&=q_i-a\sum_{p,q}\mathcal G_{pq}C_{pi}k_q,\\
k_i'&=k_i-a\sum_{p,q}\mathcal G_{pq}C_{qi}q_p,\\
z_i'&=z_i-\theta O^\top r\,\chi_i,\\
r'&=r-\theta Om,\\
O'&=O-\theta rm^\top.
\end{aligned}
\tag{1}
\]
All quantities on the right are from the same pre-update state.

Consequently, trained queries and keys remain linear combinations of their initial query/key vectors, but are not independent of one another. In particular, the query update depends on the key matrix. Coherent diagonal contractions in the next score update must be retained; treating trained queries as independent of keys is invalid.

An exact finite-dictionary representation is also available. With
\[
\mathcal D_0=
\begin{pmatrix}0&O_0\\O_0^\top&0\end{pmatrix},
\]
the value path through time \(T\) can be represented using
\[
\mathcal D_0^j(r^0,0),\qquad
\mathcal D_0^j(0,z_q^0),\qquad 0\le j\le T+1,
\]
together with the initial query/key vectors in a separate auxiliary space. The updates become an exact coefficient recursion driven by the initial dictionary Gram entries.

For two value seeds, the limiting Gram entry at degrees \(j,k\) is
\[
C_{pq}\operatorname{Cat}_{(j+k)/2}
\]
when \(j+k\) is even, and zero otherwise; for two readout seeds replace \(C_{pq}\) by \(1\). Cross readout/value entries vanish. Here
\[
\operatorname{Cat}_m=\frac1{m+1}\binom{2m}{m}.
\]
Initial query/query and key/key Grams tend to \(C\), and their cross Gram tends to zero. This representation retains the coherent transpose corrections exactly.

### 2. Exact two-step formula — PROVED

For general losses, let
\[
e_p=\ell_{S,p}'(0),\qquad w=CU^\top e,\qquad m=Uw.
\]
Then
\[
f^{*,1}=-3am,
\]
and, defining
\[
D_{pq}=-3a\,\ell_{S,p}'(-3am_p)\,
U_{pq}(w_q-m_p),
\]
one has
\[
\boxed{s^{*,2}=-2aCDC.}
\tag{2}
\]

For squared loss \(\ell_{S,p}(f)=\tfrac12(f-y_p)^2\), put
\[
u=U^\top y,\qquad m=UCu,\qquad
D(h)_{pq}=U_{pq}\bigl(h_q-(Uh)_p\bigr).
\]
Then the exact formula is
\[
\boxed{
s^{*,2}=-6a^2C\,\operatorname{diag}(3am-y)\,D(Cu)\,C.
}
\tag{3}
\]
The factor \(3\) includes training \(W_V,W_O,v\); the factor \(2\) includes both query and key updates.

### 3. A universal score-normalizing exponent — REFUTED

Define
\[
E_S=\frac1{S^2}\sum_{q\le p}(s_{pq}^{*,2})^2.
\]

For \(C=I\), squared targets \(y_p=1\), and fixed \(\beta\),
\[
E_S\sim
\begin{cases}
36\eta^4S^{4\beta-6}\log S,&\beta<1,\\
108\eta^6S^{6\beta-8}(\log S)^3,&\beta\ge1.
\end{cases}
\]
Thus no pure power \(S^\beta\) makes \(E_S=\Theta(1)\). The corrected learning rate
\[
\eta nS^{4/3}(\log S)^{-1/2}
\]
gives \(E_S\to108\eta^6\).

For \(C=I\) and linear losses \(\ell_p(f)=-f\),
\[
E_S\sim36\eta^4S^{4\beta-6}\log S.
\]
The corrected learning rate
\[
\eta nS^{3/2}(\log S)^{-1/4}
\]
gives \(E_S\to36\eta^4\).

For fixed positive equicorrelation, write \(c=1-\rho\). Constant squared targets \(1\) have the genuine exponent
\[
\beta^*=\frac23,\qquad
E_S\longrightarrow\frac{2511}{4}\eta^6\rho^4c^4.
\tag{4}
\]
The same Gram with linear losses \(-f\) instead has
\[
\beta^*=1,\qquad
E_S\longrightarrow\frac{31}{16}(6\eta^2\rho c^2)^2.
\tag{5}
\]
Thus normalization depends on the losses as well as the Gram. Zero losses give an additional trivial degeneracy. No assertion here covers \(\rho=\rho_S\to0\) without further crossover analysis.

Repeated vocabulary tokens give another normalization. For iid tokens drawn from two orthogonal embeddings with probabilities \(\pi=(r,1-r)\), squared targets \(1\), and
\[
h=r^2+(1-r)^2,\qquad d=r(1-r)(2r-1),\qquad \sigma=(1,-1),
\]
the two-step score between query type \(a\) and key type \(b\), at \(\beta=0\), converges almost surely over the token sequence to
\[
-6\eta^2(3\eta h-1)\pi_a d\,\sigma_b.
\]
The normalization is generically \(\beta=0\), retaining \(r\ne1/2\) and \(3\eta h\ne1\). For \(\beta>0\),
\[
\frac{s_{ab}^{*,2}}{(\eta S^\beta)^3}
\longrightarrow-18h\pi_a d\,\sigma_b.
\]
In particular, at \(\pi=(3/4,1/4)\),
\[
E_S\longrightarrow
\frac{567}{8192}\eta^4\left(\frac{15\eta}{8}-1\right)^2
\quad(\beta=0),
\]
where \(\eta=8/15\) is a genuine exception, whereas
\[
\frac{\max_p\Delta_p^{*,2}}{S^2}
\longrightarrow\frac{405}{256}\eta^3
\quad(\beta=2/3).
\tag{6}
\]
Large score ranges can therefore coexist with aggregate spread.

### 4. Two-step range and concentration results — PROVED; unconditional spread — REFUTED

Let
\[
H_j=\sum_{i=1}^j\frac1i,\qquad
H_j^{(2)}=\sum_{i=1}^j\frac1{i^2},\qquad H_0=H_0^{(2)}=0,
\]
\[
G_{pq}=U_{pq}(H_{p+1}-H_q-1),
\]
\[
F_{S,q}=\sum_{r=q}^{S-1}G_{rq}
=\frac12(H_S-H_q)^2-(H_S-H_q)
+\frac12(H_S^{(2)}-H_q^{(2)}).
\]
One has \(G\mathbf1=0\), and for equicorrelation the correct identity is
\[
CGC=c^2G+\rho c\,\mathbf1(\mathbf1^\top G).
\tag{7}
\]

**Linear-loss sink.** For \(\ell_p(f)=-f\),
\[
s_{pq}^{*,2}=6a^2\rho c^2F_{S,q}+6a^2c^3G_{pq}.
\]
At its genuine normalization \(\beta=1\),
\[
\max_p\Delta_p^{*,2}
\sim3\eta^2\rho c^2(\log S)^2,
\]
\[
P_{S-1,0}^{*,2}\to1,\qquad K_{\rm eff}^{*,2}(S-1)\to1.
\tag{8}
\]

**Constant squared targets.** At \(\beta=2/3\), set
\[
A=18\eta^3\rho^2c^2,\qquad B=18\eta^3\rho c^3.
\]
Then, uniformly over causal pairs,
\[
s_{pq}^{*,2}=-AF_{S,q}-BG_{pq}+R_{S,pq},
\tag{9}
\]
where, writing \(H=H_S\),
\[
\max_{p,q}|R_{S,pq}|
\le
6\eta^2S^{-2/3}c^2
[1+3\eta cS^{-1/3}(1+H)]
\left[c+\rho\left(\frac{H^2}{2}+\frac{3H}{2}\right)\right]
\longrightarrow0.
\]
Consequently,
\[
\max_p\Delta_p^{*,2}
\sim9\eta^3\rho^2c^2(\log S)^2.
\tag{10}
\]
Nevertheless, for every fixed \(0<\delta\le1\), all sufficiently large \(S\), and every row \(k=p+1\ge\delta S\),
\[
P_{\max}^{*,2}(p)\le\frac{C_\delta}{k},\qquad
K_{\rm eff}^{*,2}(p)\ge\frac{k}{C_\delta},
\]
with the valid explicit constant
\[
C_\delta=
2\exp\!\left[
A\left(\frac32+\frac12\log^2\frac3\delta\right)+2B+2
\right].
\tag{11}
\]
Early keys are suppressed, so the divergent range does not force final-row concentration.

Uniform spread over all growing rows is false even here: for
\[
k=p+1=\lfloor\sqrt{\log S}\rfloor,
\]
\[
P_{p,p}^{*,2}\to1,\qquad K_{\rm eff}^{*,2}(p)\to1.
\tag{12}
\]

**Bounded signed squared targets.** For \(4\mid S\), choose
\[
y_p=
\begin{cases}
-1,&p<S/4,\\
1,&p\ge S/4.
\end{cases}
\]
These losses have common derivative Lipschitz constant exactly \(1\). At the same \(\beta=2/3\),
\[
\Delta_{S-1}^{*,2}
\sim\frac92\eta^3\rho^2c^2(\log S)^2,
\]
\[
P_{S-1,0}^{*,2}\to1,\qquad K_{\rm eff}^{*,2}(S-1)\to1.
\tag{13}
\]
This family still has a positive finite limiting \(E_S\). More precisely, with
\[
A_y=9\eta^3\rho^2c^2,\qquad
F(x)=\frac12\log^2(1/x)-\log(1/x),
\]
\[
F_y(x)=
\begin{cases}
-F(x)+(\log4)^2-2\log4+\frac32,&0<x<1/4,\\
F(x)+\frac12(x^{-1}-1),&1/4\le x\le1,
\end{cases}
\]
one has
\[
E_S\longrightarrow A_y^2\int_0^1(1-x)F_y(x)^2\,dx\in(0,\infty).
\]
Thus (L), bounded targets, positive equicorrelation, and a genuine two-step critical exponent do not imply even macroscopic-row spread for arbitrary targets.

**Bounded absolute Gram row sums.** If
\[
\max_p\sum_q|C_{pq}|\le M,\qquad |y_p|\le1,
\]
then
\[
\max_p\Delta_p^{*,2}
\le24a^2M^3H_S(1+3aMH_S),
\tag{14}
\]
which tends to zero for every fixed \(\beta<1\).

This condition does not guarantee spread at the larger orthogonal score-normalizing rate. For \(C=I,y=1\), let \(k=p+1\) and \(m_k=1+H_S-H_k\). Exactly,
\[
\Delta_p^{*,2}=\frac{6a^2}{k}|3am_k-1|H_{k-1}.
\]
At \(a=\eta S^{1/3}/\sqrt{\log S}\),
\[
\max_p\Delta_p^{*,2}\sim\frac{9\eta^3S}{\sqrt{\log S}},
\]
and rows \(k=\lfloor S^{1/4}\rfloor\) satisfy
\[
P_{p,p}^{*,2}\to1,\qquad K_{\rm eff}^{*,2}(p)\to1.
\tag{15}
\]

Every deterministic concentration example can be transferred to an executed network along a sufficiently slowly growing diagonal sequence \(S_n\le n^\gamma\), for any prescribed \(\gamma>0\), using fixed-\(S\) convergence. This is not a quantitative statement for every polynomial sequence. The quantitative convergence theorem below gives additional explicit transfers; for example, (8) transfers when \(\gamma<1/292\).

### 5. Two complete all-horizon spread certificates — PROVED

**Bounded effective step size.** Under (L) and \(\beta\le0\), define
\[
B_0=8,\qquad
B_{t+1}=B_t+2\eta(1+LB_t^3)B_t^4.
\]
For arbitrary realizable normalized tokens, with probability at least
\[
1-10e^{-(8-2\log9)n},
\]
simultaneously for every row and \(t\le T\),
\[
\Delta_p^t\le2B_T^2,\qquad
\frac{e^{-2B_T^2}}{k}\le P_{pq}^t\le\frac{e^{2B_T^2}}{k},
\qquad
K_{\rm eff}^t(p)\ge e^{-2B_T^2}k.
\tag{16}
\]
No additional Gram condition or polynomial restriction on \(S\) is needed. The deterministic fixed-\(S\) limits obey the corresponding bounds.

**Repeated keys.** Under (G), exactly at every width, every training step, and every learning rate,
\[
\boxed{
P_{\max}^t(p)\le\frac1{\delta_0k},\qquad
K_{\rm eff}^t(p)\ge\delta_0k
\quad(k\ge k_0(S)).
}
\tag{17}
\]
This result needs neither (L) nor a score-range bound. It gives no uniform lower bound on every weight.

For iid tokens from a finite vocabulary of \(m\) types with minimum positive probability \(\pi_{\min}\), take \(\delta_0=\pi_{\min}/2\). Then
\[
\Pr(\text{(G) fails in some prefix }k\ge k_0)
\le
\frac{m e^{-\pi_{\min}k_0/8}}
{1-e^{-\pi_{\min}/8}}.
\tag{18}
\]
Any \(k_0(S)\to\infty\) makes this probability vanish; an appropriate multiple of \(\log S\) gives polynomially small failure. A fixed cutoff is not generally enough for probability tending to one solely from iid frequencies.

These are sufficient certificates, not necessary characterizations of spread. In particular, proving (17) again does not solve the open critical-scaling convergence problem under (G).

### 6. Quantitative convergence with common loss control — PROVED, but not sharp

For arbitrary realizable normalized Grams, (L), fixed \(T,\eta,L\), and polynomial \(S\), let
\[
\beta_+=\max(\beta,0),\qquad
r_T=\frac{7^T-1}{6},\qquad
e_T=T+(8T+2)r_T.
\]
Then
\[
\boxed{
\mathcal E_{n,S,T}
=O_{\mathbb P,T,\eta,L,\gamma}
\left(S^{\beta_+e_T}\sqrt{\frac{\log n}{n}}\right).
}
\tag{19}
\]
Thus convergence holds for every finite \(\gamma\) if \(\beta\le0\), and for
\[
\gamma<\frac1{2\beta e_T}
\quad\text{if }\beta>0.
\tag{20}
\]
For \(T=2\), \(e_2=146\); at \(\beta=2/3\), the sufficient condition is
\[
\gamma<\frac3{584}.
\tag{21}
\]
This is a conservative sufficient bound, not an identified sharp threshold.

The proof uses initial dictionary Gram error
\[
O_{\mathbb P,T,\gamma}\!\left(\sqrt{\frac{\log n}{n}}\right),
\]
coefficient magnitude \(O(S^{\beta_+r_T})\), and coefficient-recursion amplification \(O(S^{\beta_+e_T})\). It retains query/key dependence exactly.

Conditioning on
\[
\mathcal A_n=\sigma(W_Q^0,W_V^0,W_O^0,v^0),
\]
a localized extension agreeing with a score on a high-probability bounded-key event has a conditional Gaussian-concentration variance proxy
\[
O_{T,\eta,L}(S^{2\beta_+e_T}/n).
\]
This is a localized statement, not a global trained-score independence assertion.

Without common loss control, universal convergence fails for every positive polynomial growth allowance. An explicit example uses fixed \(0\le\rho<1\), \(S=\lfloor n^\epsilon\rfloor\), \(0<\epsilon<\min(\gamma,1)\), equicorrelated tokens, and
\[
\ell_{1,S}(f)=\tfrac12e^Sf^2,\qquad \ell_{p,S}=0\ (p\ne1).
\]
Every derivative is individually Lipschitz and vanishes at zero. The deterministic trajectory has \(s^{*,t}=0\), but the executed first-step maximum score error diverges in probability, for every prescribed fixed \(\beta\). These examples do not have a nondegenerate score-normalizing exponent. They show the need for uniform loss control in a theorem over the whole loss class; a common global Lipschitz bound is not necessary for each individual benign family.

### 7. Sharp first-step universal threshold — PROVED

Under (L), for every \(\eta>0,\beta>0\), uniformly over all realizable normalized Grams, the sharp polynomial threshold through one update is
\[
\boxed{\gamma<\frac1{2\beta}.}
\tag{22}
\]
The boundary is excluded.

More precisely, let
\[
\kappa=8-2\log9,\qquad
u=64\sqrt{\frac{2x}{n}},\qquad
D=16\eta S^\beta(1+Lu)u.
\]
For every \(x>0\),
\[
\Pr\!\left(
\mathcal E_{n,S,1}\le u+16D+D^2
\right)
\ge1-10e^{-\kappa n}-2(S^2+S)e^{-x}.
\tag{23}
\]
Choosing \(x=\log(4n(S^2+S))\) proves sufficiency when \(\beta\gamma<1/2\).

For sharpness, take alternating antipodal tokens and bounded squared targets:
\[
\sigma_p=(-1)^p,\qquad
H_p=\sigma_p\sqrt n\,e_1,\qquad
C_{pq}=\sigma_p\sigma_q,\qquad
\ell_p(f)=\tfrac12(f+\sigma_p)^2.
\]
Along even \(S_n\) with \(S_n^\beta/\sqrt n\to1\), the first-step score associated with the positive query/key directions converges in distribution to
\[
-2\eta Z,\qquad Z\sim N(0,1),
\]
whereas its fixed-\(S\) limit is zero. This disproves convergence for a theorem allowing \(\gamma\ge1/(2\beta)\).

The same tokens satisfy (G), for example with \(\delta_0=1/3\). Thus multiplicity guarantees aggregate attention spread without guaranteeing score convergence.

This sharpness theorem is universal over Grams. It does **not** establish the sharp threshold for the full-rank equicorrelated constant-target family. At \(\beta=2/3\), \(3/4\) is the universal first-step obstruction, not an established equicorrelation threshold.

### 8. The proposed small conditional variance premise — REFUTED

Retain the exact conditioning \(\mathcal A_n\) above. Fix \(\eta>0\), \(0<\rho<1\), \(c=1-\rho\), and take
\[
C=cI+\rho\mathbf1\mathbf1^\top,\qquad
\ell_p(f)=\tfrac12(f-1)^2,\qquad
\beta=\frac23,\qquad S=\lfloor n^{1/1000}\rfloor.
\]
Define
\[
\alpha=9\eta^3\rho^2c,\qquad
v_*=\frac{c\alpha^2}{512}
=\frac{81\eta^6\rho^4c^3}{512}.
\]
There exist \(\mathcal A_n\)-measurable events \(E_n\), with \(\Pr(E_n)\to1\), on which, for every \(\mathcal A_n\)-measurable center \(m_n\),
\[
\Pr\!\left(
|s^2_{S-1,S-1}-m_n|
\ge\frac{\sqrt{v_*}}4\sqrt{\frac Sn}
\ \middle|\ \mathcal A_n
\right)\ge\frac1{2000}
\tag{24}
\]
for all sufficiently large \(n\). In particular,
\[
\boxed{
\operatorname{Var}(s^2_{S-1,S-1}\mid\mathcal A_n)
\ge\frac{v_*}{32000}\frac Sn
\quad\text{on }E_n.
}
\tag{25}
\]

Thus a conditional sub-Gaussian variance proxy \(O((\log n)^d/n)\), for fixed \(d\), is false here. So is a conditional sub-exponential moment-generating-function bound whose **variance parameter** has that order. The anti-concentration obstruction persists under modifications agreeing with the score with conditional probability \(1-o(1)\).

The coherent term is explicitly present: if \(F_S(\Gamma)\) is this two-step score as a function of the initial dictionary Gram array, then at its deterministic limit
\[
D_{KK}F_S[\Xi]=-w^\top\Xi e_{S-1},
\]
where
\[
D_1=3ac\,\operatorname{diag}(E)G,\qquad
E_r=3a\{\rho S+c(1+H_S-H_{r+1})\}-1,
\]
\[
w^\top=a\,e_{S-1}^\top CD_1,\qquad w^\top\mathbf1=0.
\]
For all sufficiently large \(S\),
\[
\|w\|_2^2\ge\frac{\alpha^2S}{512}.
\]
The centered quadratic key contribution has conditional variance
\[
\frac{c\|w\|_2^2+c^2w_{S-1}^2}{n}.
\]
Its Gaussian quadratic component cannot cancel against the remaining linear component. A verified Taylor remainder bound is
\[
R_S=O_{\mathbb P,\eta}\!\left(S^{104/3}\frac{\log n}{n}\right)
=o_{\mathbb P}\!\left(\sqrt{S/n}\right)
\]
at the displayed \(S=\lfloor n^{1/1000}\rfloor\).

This refutes the proposed premise under the specified **initial** conditioning. It does not automatically refute an independently specified conditioning on trained quantities. It also does not refute uniform convergence at this slowly growing \(S\): \(S/n\to0\). Neither the exponent \(1/1000\) nor a sharp convergence threshold follows from this obstruction.

### 9. Softmax derivative lower bounds: exact noncancellation criterion — PROVED; automatic noncancellation — REFUTED

For a probability row \(p=(p_i)_{i=1}^k\), let
\[
J=\operatorname{diag}(p)-pp^\top.
\]
If
\[
\frac{\underline a}{k}\le p_i\le\frac{\overline b}{k}
\quad(0<\underline a\le\overline b<\infty),
\]
write
\[
\bar g=\frac1k\sum_i g_i,\qquad g^\circ=g-\bar g\mathbf1.
\]
Then
\[
\boxed{
\frac{\underline a}{k}\|g^\circ\|_2
\le\|Jg\|_2
\le\frac{\overline b}{k}\|g^\circ\|_2.
}
\tag{26}
\]
Consequently, a uniform matching lower bound relative to \(\|g\|_2/k\) holds **if and only if**
\[
\boxed{\|g^\circ\|_2\ge\varepsilon\|g\|_2}
\tag{NC}
\]
for some fixed \(\varepsilon>0\). Under (NC),
\[
\frac{\underline a\varepsilon}{k}\|g\|_2
\le\|Jg\|_2\le\frac{\overline b}{k}\|g\|_2.
\tag{27}
\]
Conversely, a lower constant \(c_0\) forces (NC) with \(\varepsilon=c_0/\overline b\).

For (16), the explicit lower derivative constant is
\[
\varepsilon e^{-2B_T^2}.
\]
A nonzero constant backward signal has \(Jg=0\), even at uniform attention. Zero losses are also allowed. Thus attention spread and (L) cannot supply a universal positive backward lower bound.

For an individual coordinate, the corresponding condition is pointwise:
\[
\left|g_i-\sum_jp_jg_j\right|\ge\varepsilon V
\quad\Longrightarrow\quad
|(Jg)_i|\ge\frac{\underline a\varepsilon V}{k}.
\]
The norm condition (NC) does not imply this at every coordinate.

Aggregate spread alone does not replace two-sided weight bounds. For \(k=2m\), two equally frequent types with total masses \(1-\delta,\delta\), and \(g=1,-1\) on the respective types,
\[
P_{\max}\le\frac2k,\qquad
K_{\rm eff}=\frac{k}{2((1-\delta)^2+\delta^2)}\ge\frac k2,
\]
and \(\bar g=0\), but
\[
\frac{\|Jg\|_2}{\|g\|_2/k}=4\delta(1-\delta)\to0.
\tag{28}
\]
Aggregate spread does give the operator upper bound
\[
\|J\|_{\rm op}\le P_{\max}.
\]

### 10. Standard \(1/\sqrt n\) score scaling: initialization — PROVED; universal training persistence with the inherited rate — REFUTED

This is settled background, not a request to change the main model’s scaling.

If scores are instead \(n^{-1/2}\langle Q_p,K_q\rangle\), fixed equicorrelation \(0\le\rho<1\) and a growing row of length \(k\) give, at initialization,
\[
\frac{K_{\rm eff}}k\to e^{-(1-\rho)},\qquad
\frac{\log(kP_{\max})}{\sqrt{2\log k}}\to\sqrt{1-\rho}
\]
in probability. Thus \(P_{\max}=k^{-1+o_{\mathbb P}(1)}\), while \(kP_{\max}\to\infty\). Identical keys, \(\rho=1\), are an exception and give exact uniformity.

The effective-key law is uniform over sufficiently long rows: on the event that all query norm ratios are at most \(2\), the two normalized lognormal sums defining \(K_{\rm eff}\) have joint failure probability, over rows \(k\ge k_0>1\), at most
\[
\frac{24e^{48}}{\epsilon^4(k_0-1)}.
\]

Keeping the original learning rate while changing only the score scaling does not preserve spread universally. With orthogonal tokens and only
\[
\ell_{S-1}(f)=\tfrac12(f-1)^2
\]
nonzero, for fixed \(S\ge2\),
\[
\frac{s^1_{S-1,j}}{\sqrt n}\Rightarrow
2a\,\pi_j(X_j-\bar X),
\]
where \(Z,X\) are independent iid standard Gaussian families,
\[
\pi=\operatorname{softmax}(Z),\qquad \bar X=\sum_j\pi_jX_j.
\]
The limiting vector has a unique maximum almost surely, so
\[
P_{\max}^1(S-1)\to1,\qquad K_{\rm eff}^1(S-1)\to1.
\]
A slowly growing diagonal \(S_n\le n^\gamma\) gives this failure for every \(\gamma>0\) and every fixed \(\beta\). Persistence with a different training normalization is a separate problem.

## Research questions — resolve the full fixed-\(T\) endpoint

### 1. Sharp joint-limit convergence for every fixed \(T\ge2\)

At (E-rate), determine the sharp growth condition on \(S=S_n\) for
\[
\mathcal E_{n,S,T}\xrightarrow{\mathbb P}0
\]
for every fixed \(T\), in the following settings:

1. Fixed \(0<\rho<1\), equicorrelation, and constant-target squared loss \(y_p=1\).
2. Equicorrelation with the full common-\(L\) loss class (L), clearly distinguishing this uniform-over-losses statement from the preceding benchmark.
3. The Gram class (G), with the full loss class (L), stating any dependence on \(\delta_0\) and the relevant prefix cutoff.

Give a sharp exponent or a sharper explicit scale, including endpoint logarithmic factors. Specify precisely whether the conclusion is uniform over all admissible deterministic Grams and losses or concerns a single prescribed family. Respect \(S\le n\) in the full-rank equicorrelation cases; distinguish an actual convergence obstruction from this realizability restriction.

A sharp answer must supply matching failure examples outside its asserted range, under the same hypotheses. If no single exponent describes a class, formulate the correct criterion and demonstrate the dependence that prevents one.

Give quantitative high-probability bounds with explicit powers of \(S,n,\log n,\log S\), and constants whose permitted parameter dependence is stated. An explicit recurrence in \(T\) is acceptable, but merely repeating (19)–(21), proving only one further step, or importing the rank-one threshold into equicorrelation is not a resolution.

Handle the simultaneous query/key dependence and value-path amplification. Do not assume the refuted conditional variance premise. Any new conditioning must be specified exactly and its consequences proved.

### 2. Trained spread in the critical equicorrelated constant-target family

Resolve the following candidate for **all fixed \(T\)**:

> For every fixed \(T\ge2\), \(\eta>0\), \(0<\rho<1\), and \(0<\delta\le1\), the deterministic critical-scaling trajectory with squared targets \(1\) satisfies
> \[
> \sup_{\substack{0\le t\le T\\p+1\ge\delta S}}
> (p+1)P_{\max}^{*,t}(p)\le C_{T,\eta,\rho,\delta}
> \]
> for all sufficiently large \(S\), with an explicit finite constant independent of \(S\). Consequently,
> \[
> K_{\rm eff}^{*,t}(p)\ge
> \frac{p+1}{C_{T,\eta,\rho,\delta}}.
> \]

The divergent two-step range (10) means that a uniform bounded-range proof cannot simply be assumed. Establish whatever sharper control of score profiles, partition functions, or favorable-key multiplicities is actually needed.

If this candidate is false, give an explicit counterexample within this **constant-target** family, identify the failing horizon and mechanism, and formulate and prove the correct replacement for every fixed \(T\). State any necessary restriction on learning-rate constant, rate normalization, losses, data, or row domain. Do not silently replace the critical rate by a different one.

The already given signed-target sink (13) settles the unrestricted-target spread claim; repeating it does not settle this constant-target question. Likewise, (12) already rules out spread over all growing rows with only a fixed cutoff. State the valid row domain explicitly, and determine whether macroscopic rows are sufficient at all fixed horizons or require a further correction.

For (G), use the exact all-time spread theorem (17) as a given. The unresolved contribution there is sharp convergence and the resulting combined theorem, not another proof that repeated keys share their mass.

### 3. Complete finite-width theorem, or its correct replacement

Combine the preceding results into a theorem valid for every fixed \(T\), with explicit hypotheses, row domain \(\mathcal I_S\), constants, error rate \(r_{n,S,T}\to0\), and failure probability \(\varepsilon_{n,S,T}\to0\), of the form
\[
\Pr\!\left(
\mathcal E_{n,S,T}\le r_{n,S,T}
\ \text{and}\
\forall\,t\le T,\ p+1\in\mathcal I_S:
\frac{p+1}{C_T}\le K_{\rm eff}^t(p)\le p+1,\quad
P_{\max}^t(p)\le\frac{C_T}{p+1}
\right)
\ge1-\varepsilon_{n,S,T}.
\tag{29}
\]

State separate versions for critical equicorrelation and (G). Under (G), the aggregate spread portion is exact independently of the convergence event.

If the proposed critical-regime theorem fails, provide a counterexample satisfying its strengthened hypotheses and a precise all-fixed-\(T\) replacement. A counterexample alone, or only restating the already given \(\beta\le0\) and multiplicity certificates, does not complete the requested analysis of the remaining critical regime.

For every added hypothesis, distinguish:

- what is necessary for the stated uniform theorem;
- what is merely sufficient for the proof;
- what fails when it is removed, supported by an example when necessity is claimed.

### 4. What the final theorem discharges

End with a precise mapping to these engine assumptions and rules:

| Result obtained | Engine consequence |
|---|---|
| Sharp growing-\(S\), finite-width comparison | Strengthens the qualitative fixed-\(S\) results `attention_t_steps_limit` / `attention_limit`; convergence alone does not establish spread. |
| \(K_{\rm eff}=\Theta(k)\) and \(P_{\max}=O(1/k)\) | Discharges the corresponding aggregate clauses of `SPREAD_ATTENTION` on the proved data class, row domain, growth range, and fixed training horizon. |
| Uniform bounded score range, or another proof of two-sided weight bounds | Supplies the stronger all-weight \(\Theta(1/k)\) premise used by `softmax_uniform_init` and its bounded-range spread clause. Aggregate spread alone does not supply this. |
| \(P_{\max}=O(1/k)\) | Supplies the \(O(1/k)\) operator upper bound for `softmax_derivative`. |
| Two-sided weight bounds together with (NC) | Supplies the matching norm lower bound for `softmax_derivative`, with explicit constants from (26)–(27). A coordinatewise claim requires the stated pointwise noncancellation condition. |

Use the derivative criterion as a given. Do not claim that spread automatically verifies noncancellation, or that the aggregate repeated-key certificate supplies two-sided weights. If the new critical-regime result proves only aggregate spread, state exactly which lower derivative claims remain conditional.

These conclusions concern the displayed ordinary-attention network, the width and key axes, and fixed training horizons. They do not automatically certify other architectures, head scaling, or an additional sink slot.