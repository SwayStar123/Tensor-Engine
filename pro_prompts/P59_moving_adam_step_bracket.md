**Scope correction.** The literal proposal in the lead's “(2) Strongest candidate” is underspecified: conditional centring and an upper fourth-moment bound do not normalize the innovations' covariance. With zero innovations and zero force its proposed positive noise lower bound is false. Below, the innovations have conditional covariance \(I\), and the noise scale is inserted exactly once. P47 already proves a moving-parameter slow-Adam limit and its interior-time RMS expectation formula; asking for those again would duplicate an answered question. The target here is the additional, uniform, two-sided **finite-scale bracket**, with a stated threshold and an audit of its proposed constant dependencies.

I need to know whether the engine's **“filtered step RMS” (`FILTERED_RMS`)** assumption can be replaced by a finite-scale theorem for executed, bias-corrected Adam with two slow clocks, while its parameter and gradient law move during training. The engine substitutes filtered mean energy plus filtered innovation energy for the numerator's second moment, and a root mean second moment for the random denominator. Both substitutions need two-sided bounds, especially when drift and noise have comparable filtered energies. The lead reports reach of about 113 slow-clock Adam model readings, within the non-SGD part of 146 readings retaining a frozen Gaussian innovation premise. These are motivation counts, not theorem hypotheses; any discharge must be restricted to the oracle and parameter ranges actually proved. It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If the target is false, give the counterexample and the strongest true replacement.

## Setting

You have no repository access. All mathematical context available as givens is stated below; P45, P47 and P48 are provenance labels, not documents you must retrieve. The output sought is mathematics, not code or a literature survey.

**Oracle and filtration.** Fix a finite dimension \(d\ge1\), a deterministic \(\theta_0\in\mathbb R^d\), and a filtration \(\mathcal F_0\subseteq\mathcal F_1\subseteq\cdots\). At step \(j\ge1\),
\[
 g_j=F(\theta_{j-1})+S(\theta_{j-1})\xi_j,
 \qquad S(x)=\operatorname{diag}(s_1(x),\ldots,s_d(x)),
\]
where \(\xi_j\) is \(\mathcal F_j\)-measurable, \(\theta_{j-1}\) is \(\mathcal F_{j-1}\)-measurable, and
\[
 \mathbb E[\xi_j\mid\mathcal F_{j-1}]=0,\qquad
 \mathbb E[\xi_j\xi_j^\top\mid\mathcal F_{j-1}]=I_d,\qquad
 \mathbb E[|\xi_{j,i}|^4\mid\mathcal F_{j-1}]\le\kappa
 \quad(1\le i\le d).
 \tag{1}
\]
Here \(\kappa\ge1\), \(0<\lambda\le1\), \(\sigma>0\), and
\[
 \sqrt\lambda\,\sigma\le s_i(x)\le\sigma,
 \qquad \|F(x)\|_\infty\le A<\infty,
 \qquad \|F(x)-F(y)\|_\infty\le L\|x-y\|_\infty.
 \tag{2}
\]
Initially assume only that the \(s_i\) are Borel measurable. No independence, identical distribution, symmetry, Gaussianity, or regularity of the conditional innovation law beyond (1) is assumed. In particular, (1) permits history-dependent laws. A theorem needing more must say so explicitly. If regularity of \(S\) is needed, use a named bound \(\max_i|s_i(x)-s_i(y)|\le L_S\|x-y\|_\infty\).

**Executed recursion.** Let \(K\in\mathbb N\), \(h=1/K\), \(c,c_1,c_2>0\), \(\eta=ch\), and
\[
 b_1=1-c_1h,\qquad b_2=1-c_2h.
\]
Start \(m_0=v_0=0\), and execute, entrywise,
\[
 \begin{aligned}
 m_j&=b_1m_{j-1}+(1-b_1)g_j, &
 v_j&=b_2v_{j-1}+(1-b_2)g_j^{\odot2},\\
 \widehat m_j&=m_j/(1-b_1^j), &
 \widehat v_j&=v_j/(1-b_2^j),\\
 u_j&=\widehat m_j/(\sqrt{\widehat v_j}+\varepsilon), &
 \theta_j&=\theta_{j-1}-ch\,u_j,
 \end{aligned}
 \tag{3}
\]
with \(\varepsilon>0\) outside the square root. There is no weight decay, projection, clipping, warm start, or rounding of the clocks. The step labelled \(j\) is the executed increment \(\theta_j-\theta_{j-1}\), including \(j=K\).

For the actual increment \(\Delta\theta_k:=\theta_k-\theta_{k-1}\), define the normalized vector RMS by
\[
 \operatorname{RMS}_d(\Delta\theta_k)
 :=\left(\frac1d\sum_{i=1}^d\mathbb E(\Delta\theta_{k,i})^2\right)^{1/2}.
\]

Retain the lead's restriction \(b_1^2<b_2\) in the primary target. For a concrete admissible range, choose \(0<c_2<2c_1\) and work at
\[
 0<h\le h_{\rm adm}:=
 \min\left\{1,\frac1{2c_1},\frac1{2c_2},
                 \frac{2c_1-c_2}{2c_1^2}\right\}.
 \tag{4}
\]
Fix an interior fraction \(0<\delta<1\). Only \(\lceil\delta K\rceil\le k\le K\) is requested in the main bracket.

**Exact objects to compare.** For \(1\le j\le k\), put
\[
 a_{kj}=\frac{(1-b_1)b_1^{k-j}}{1-b_1^k},\qquad
 q_{kj}=\frac{(1-b_2)b_2^{k-j}}{1-b_2^k},\qquad
 \rho_k=\sum_{j=1}^ka_{kj}^2.
\]
For each coordinate \(i\), define the random filtered drift and martingale numerator
\[
 B_{k,i}=\sum_{j=1}^ka_{kj}F_i(\theta_{j-1}),\qquad
 Z_{k,i}=\sum_{j=1}^ka_{kj}s_i(\theta_{j-1})\xi_{j,i},
 \qquad \widehat m_{k,i}=B_{k,i}+Z_{k,i}.
 \tag{5}
\]
Write
\[
 \nu_{k,i}^2=\mathbb E Z_{k,i}^2
   =\sum_{j=1}^ka_{kj}^2\mathbb E s_i(\theta_{j-1})^2,
 \qquad
 D_{k,i}=\bigl(\sqrt{\mathbb E\widehat v_{k,i}}+\varepsilon\bigr)^2,
\]
and distinguish the two deterministic comparators
\[
 R_{k,i}=\frac{\mathbb E B_{k,i}^2+\nu_{k,i}^2}{D_{k,i}},
 \qquad
 R^{\rm lead}_{k,i}
   =\frac{\mathbb E B_{k,i}^2+\sigma^2\rho_k}{D_{k,i}}.
 \tag{6}
\]
The square in \(\mathbb E B_{k,i}^2\) is inside the expectation. Do not replace it by \((\mathbb E B_{k,i})^2\), a filtered sum of individual drift energies, or the bound \(A^2\).

**Units and uniformity.** Set
\[
 \alpha=A/\sigma,\qquad e=\varepsilon/\sigma,\qquad
 \Lambda=cL/\sigma.
 \tag{7}
\]
Indeed, with \(x=\theta/c\), the normalized force is \(f(x)=F(cx)/\sigma\), its Lipschitz bound is \(\Lambda\), and \(x_j=x_{j-1}-h u_j\). Thus the lead's dependence on \(c\operatorname{Lip}(F)\) is interpreted in units with noise scale one. If \(S\) is Lipschitz, its corresponding dimensionless bound is \(H=cL_S/\sigma\). The strongest candidate asks for constants independent of \(\alpha\), \(e>0\), \(d\), \(\theta_0\), and the particular oracle law. These independence claims are part of the question, not established facts. Data may depend on \(h\) provided the named uniform bounds hold; no convergence of an oracle family is assumed for the finite-scale claim.

## Take as given (proved; quote, do not re-derive)

- **EMA identities and deterministic Adam envelope — P45, exactness and finite accumulated-clock theorem; P47, EMA calculation.** Both weight families sum to one, and
  \[
  \rho_k=\frac{1-b_1}{1+b_1}\frac{1+b_1^k}{1-b_1^k}.
  \tag{8}
  \]
  For any deterministic gradient history and every \(\varepsilon\ge0\), using \(0/0=0\) when necessary, the supremum of the absolute scalar readout is
  \[
  S_k=\left(\sum_{j=1}^k\frac{a_{kj}^2}{q_{kj}}\right)^{1/2},\qquad
  S_k^2=
  \frac{(1-b_1)^2}{(1-b_1^k)^2}
  \frac{1-b_2^k}{1-b_2}
  \sum_{r=0}^{k-1}(b_1^2/b_2)^r.
  \tag{9}
  \]
  At zero epsilon this is attained by histories proportional to \(a_{kj}/q_{kj}\) with a nonzero proportionality constant; at positive epsilon it is approached by multiplying that history by arbitrarily large constants. For fixed \(0<b_1,b_2<1\), the all-time supremum is finite exactly when \(b_1^2<b_2\). Separately, if \(h\le\min\{1,(2c_1)^{-1},(2c_2)^{-1}\}\) and \(kh\le1\), the finite-horizon certificate
  \[
  |u_{k,i}|\le S_k\le(1+c_1)e^{c_2}
  \tag{10}
  \]
  holds for every \(c_1,c_2>0\), without the all-time stability restriction. In the same range,
  \[
  \max_j a_{kj}\le e^{2c_1}/k,\quad
  1/k\le\rho_k\le e^{2c_1}/k,\quad
  \min_j q_{kj}\ge e^{-2c_2}/k.
  \tag{11}
  \]
  These are pathwise upper bounds, not stochastic lower bounds on the step.

- **Martingale and denominator estimates — P47, §1.2, including its conditional version.** Under (1)–(2), coordinatewise,
  \[
  \lambda\sigma^2\rho_k\le\nu_{k,i}^2\le\sigma^2\rho_k,
  \qquad
  \|Z_{k,i}\|_4^2\le
       \sigma^2(\sqrt\kappa+\sqrt2)\rho_k.
  \tag{12}
  \]
  Set
  \[
   p_* =\frac{\lambda^2}{32\kappa},\qquad
   v_* =\frac{e^{-2c_2}\lambda p_*}{4}.
  \]
  For every predictable scalar shift \(r_j\), the conditional probability of
  \((r_j+s_i(\theta_{j-1})\xi_{j,i})^2\ge\lambda\sigma^2/2\)
  is at least \(p_*\). Consequently, for (3), in the clock range of (11),
  \[
  \Pr\{\widehat v_{k,i}<v_*\sigma^2\}
       \le e^{-p_*k/8}.
  \tag{13}
  \]
  This does not require a deterministic or independent drift. It gives a lower-tail denominator estimate; it does not decouple numerator energy from large denominators or control cancellation in (5).

- **Frozen numerator identity and failure of exact nonlinear RMS substitution — P47, §6.5 / §6(e), retained by its comparison.** For \(g_j=r+\zeta_j\), with deterministic \(r\) and iid centered scalar \(\zeta_j\) of variance \(\sigma^2\),
  \[
   \mathbb E\widehat m_k^2=r^2+\sigma^2\rho_k.
   \tag{14}
  \]
  It is not an identity after substituting a moving predictable force for \(r\). Even frozen Gaussian noise does not give exact nonlinear RMS substitution: at the first step with \(r=0\), \(\sigma=\varepsilon=1\), and \(G\sim N(0,1)\),
  \[
   \mathbb E u_1^2
     =\mathbb E\frac{G^2}{(|G|+1)^2}<\frac14
     =\frac{\mathbb E\widehat m_1^2}
            {(\sqrt{\mathbb E\widehat v_1}+1)^2}.
   \tag{15}
  \]
  This refutes equality, not every comparison up to constants.

- **The moving slow-Adam result already established — P47, §§1.2–1.3 and §6.5, checked and reconciled in its comparison; the moving RMS consequence is also recorded in the Codex-answer verification, item 6.** The following is a different scaling from (3). Fix \(d\), globally Lipschitz \(f\), and bounded globally Lipschitz diagonal \(S_0\) with \(Q=S_0^2\) uniformly positive. Let
  \[
    g_j=\sigma\bigl(\sqrt h\,f(\theta_{j-1})
                         +S_0(\theta_{j-1})\zeta_j\bigr),
    \quad \eta=c\sqrt h,\quad\varepsilon=e\sigma,
    \quad b_i=1-c_i h,
  \]
  with zero EMAs, deterministic initial parameter, iid centered innovations of covariance \(I_d\) and a uniform fourth-moment bound. Their law may vary with \(h\). Define the joint floor interpolation by
  \[
    X^h(t)=\left(\theta_{\lfloor t/h\rfloor},
    \frac{m_{\lfloor t/h\rfloor}}{\sigma\sqrt h},
    \frac{v_{\lfloor t/h\rfloor}}{\sigma^2}\right),
    \qquad 0\le t\le1.
  \]
  For fixed \(e>0\), \(X^h\) converges in law in \(D([0,1];\mathbb R^{3d})\), equipped with the Skorokhod \(J_1\) topology, to the unique continuous solution
  \[
  \begin{aligned}
    d\theta_i(t)&=-c\,
       \frac{M_i(t)/\gamma_1(t)}
            {\sqrt{V_i(t)/\gamma_2(t)}+e}\,dt,\\
    dM(t)&=c_1(f(\theta(t))-M(t))\,dt
                       +c_1 S_0(\theta(t))\,dW_t,\\
    dV_i(t)&=c_2(Q_{ii}(\theta(t))-V_i(t))\,dt,
    \qquad \gamma_r(t)=1-e^{-c_rt},\quad r=1,2,
  \end{aligned}
  \tag{16}
  \]
  with \(M(0)=V(0)=0\), interpreting the parameter equation as an integrable improper integral at zero. For \(h\le\min\{1,(2c_1)^{-1},(2c_2)^{-1}\}\) and \(1\le p\le4\),
  \[
    \|u_{k,i}\|_p\le C(\sqrt h+k^{-1/2}),\qquad k\le1/h,
    \tag{17}
  \]
  for a finite constant depending on the fixed oracle bounds, initial data, dimension, \(c,c_1,c_2,p\), uniformly in \(e\ge0\). At \(e=0\), adopt \(0/0=0\); the checked theorem also extends (16) with that convention. Neither (16) nor (17) requires \(c_2<2c_1\).

  For each fixed \(t\in(0,1]\) and executed indices \(k_hh\to t\), fourth-moment control gives
  \[
   \frac{\mathbb E(\theta_{k_h,i}-\theta_{k_h-1,i})^2}{h^2}
       \longrightarrow
   c^2\mathbb E\frac{(M_i(t)/\gamma_1(t))^2}
                    {(\sqrt{V_i(t)/\gamma_2(t)}+e)^2}.
   \tag{18}
  \]
  For scalar constant \(f=f_0\) and \(Q=\tau^2\), with \(\tau:=\sqrt Q>0\), this coefficient is
  \[
    \frac{c^2}{(\tau+e)^2}
       \left[f_0^2+\frac{c_1\tau^2}{2}
                         \coth(c_1t/2)\right].
    \tag{19}
  \]
  The uniform startup assertion \(\sup_k\|u_k/\sqrt h\|_p<\infty\) is false: already \(u_1=G/(|G|+e)\) for standard Gaussian noise. The valid bound is (17). Results (16)–(19) retain the expectation of the nonlinear quotient, not a quotient of state moments. They provide neither the proposed bracket (6) nor a uniform explicit threshold for it under (1)–(2) and \(\eta=ch\).

- **What generic non-cancellation supplies, and what it does not — P48, §1.2 and §6.8, both retained by its verification.** In \(L^2(\Omega;\mathbb R^d)\), if \(P\) is an orthogonal projection, \(PR=0\), and \(\|PA\|_2^2\ge\gamma\|A\|_2^2\), then
  \[
    \mathbb E\|A+R\|^2\ge\gamma\,\mathbb E\|A\|^2.
    \tag{20}
  \]
  Its usefulness requires deriving the projection conditions from the actual dynamics. There is no unrestricted history-survival theorem: for two scalar Adam gradients \(g_1=a\ne0\), \(g_2=-b_1a\), zero initial EMAs give \(m_2=0\) and \(v_2>0\). Such gradients can be realized by two prescribed squared-loss labels. This example does not satisfy the time-homogeneous, nondegenerate oracle restrictions of the present target; it warns against importing generic momentum non-cancellation without proving those restrictions do the needed work.

## Target

1. **Resolve the full moving, finite-scale bracket.** Decide whether there are explicit functions
   \[
     c_->0,\quad C_+<\infty,\quad 0<h_0\le h_{\rm adm},
     \qquad
     (c_-,C_+,h_0)=\Psi(c_1,c_2,\kappa,\lambda,\delta,\Lambda),
     \tag{21}
   \]
   such that, for every oracle in (1)–(2), every \(h=1/K\le h_0\), every \(\lceil\delta K\rceil\le k\le K\), and every coordinate \(i\),
   \[
     \boxed{\qquad
       c_-R_{k,i}\le\mathbb E u_{k,i}^2\le C_+R_{k,i}.
       \qquad}
     \tag{BR}
   \]
   Give the corresponding constants for \(R^{\rm lead}_{k,i}\), keeping the ellipticity factor explicit. The candidate in (21) is uniform over finite \(\alpha\), all \(e>0\), all \(d\), initial positions, and all allowed history dependence. Audit these quantifiers rather than silently weakening them. If this dependence or the oracle class is false, produce an admissible counterexample, identify the missing dimensionless parameters or law conditions, and prove a replacement bracket with explicit constants and threshold on a substantive class with actual feedback. A frozen-force result, an upper bound alone, or an unspecified “sufficiently small \(h\)” is not the end goal.

2. **Resolve both sources of dependence, without assuming the conclusion.** The exact decomposition is
   \[
    \mathbb E\widehat m_{k,i}^2
      =\mathbb E B_{k,i}^2+\nu_{k,i}^2
           +2\mathbb E[B_{k,i}Z_{k,i}].
    \tag{22}
   \]
   Predictability of each \(F(\theta_{j-1})\) does not make the filtered drift \(B_{k,i}\) independent of earlier innovations. Establish a quantitative survival of the order-\(\rho_k\) innovation energy through this feedback, or exhibit its failure. Explain why using only the final innovation's conditional variance does or does not recover the required order \(h\), rather than merely order \(h^2\), at interior steps. Separately control numerator energy occurring on large-denominator events: (13) alone handles the opposite tail. Determine whether the two intermediate comparisons
   \[
    \mathbb E\widehat m_{k,i}^2
        \asymp\mathbb E B_{k,i}^2+\nu_{k,i}^2,
    \qquad
    \mathbb E\frac{\widehat m_{k,i}^2}
                     {(\sqrt{\widehat v_{k,i}}+\varepsilon)^2}
       \asymp\frac{\mathbb E\widehat m_{k,i}^2}{D_{k,i}}
    \tag{23}
   \]
   hold with the proposed uniformity. They are possible proof routes, not extra givens or mandatory separate conclusions if (BR) can be proved directly. A correlation gap, small-ball margin for the final numerator, conditional density bound, or positivity of a limiting expectation must be derived from a stated, checkable oracle/dynamics class; assuming it without that derivation leaves the principal problem unresolved. Distinguish results for the full conditional-moment oracle from results requiring iid, symmetric, Gaussian, or regular state-dependent noise.

3. **Give the complete engine-facing consequence in every filtered dominance regime.** Translate the bracket into explicit two-sided bounds on the RMS of the actual increment in (3), uniformly over the stated interior steps. Use (11) to expose the \(h\)-scale of \(\rho_k\). Treat noise-dominated, comparable, and drift-dominated **filtered** energies, with a named quantitative ratio when a regime needs one; a bound on \(A\) alone does not specify a regime. Keep the denominator's scale and epsilon explicit. In particular, distinguish the present learning rate \(ch\) from P47's \(c\sqrt h\), and distinguish a bound on step RMS from a process limit or accumulated displacement. For \(\operatorname{RMS}_d\), justify averaging the coordinate bounds with their individual denominators; state any dimension dependence introduced by the proof. State the checkable oracle, clock, and parameter conditions a reading must satisfy for the theorem to discharge its `FILTERED_RMS` assumption and frozen-innovation premises, conditional on verified law bounds. Concrete reading membership and counts require an additional inventory and verification data. Do not infer an innovation lifetime, integrated covariance, optimal learning rate, or that the declared noise scale stays fixed along width/depth from an instantaneous RMS bracket.

4. **Locate the boundary and finish with one usable theorem.** Determine whether the all-time condition \(b_1^2<b_2\) is actually necessary on \(kh\le1\), given (10), and whether the bracket can hold uniformly as \(e\downarrow0\), \(\alpha\to\infty\), \(\lambda\downarrow0\), \(\delta\downarrow0\), or \(d\to\infty\). Establish the dependencies you claim, or give counterexamples to proposed omissions; distinguish necessary restrictions from restrictions of a proof. Verify the final result on explicit examples including a nonconstant force and genuine parameter feedback, and, if covered, moving variance. End with a single theorem specifying the accepted oracle class, admissible clocks and step sizes, every constant dependency, an explicit \(h_0\) (equivalently an explicit integer horizon threshold), all time and coordinate quantifiers, and the resulting bracket and RMS bounds. If the full target fails, still assemble the strongest replacement you prove; do not stop after its counterexample or a list of promising lemmas.

Go further if possible: generalise the oracle, clocks or finite-horizon range, identify the strongest correct statement, and state the most valuable next result beyond the theorem you have actually proved. Keep any conjectures, numerical evidence and unproved extensions clearly labelled.
