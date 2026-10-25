# Gain-cotangent nondegeneracy

Setting: $h\in\mathbb R^n$ the gain-free normalised input ($\|h\|_2^2=n$, $\|h\|_1\ge\kappa n$), gain $\gamma$,
$W\in\mathbb R^{n\times n}$ with $W_{ij}\sim N(0,c_W/n)$, readout $R\in\mathbb R^{k\times n}$ ($k$ fixed) with
$R_{ij}\sim N(0,s^2/n)$ for any $s=s_n>0$ ($s=n^{-1/2}$: the engine's $n^{-1}$ readout; $s=\Theta(1)$: $R_{ij}=\Theta(n^{-1/2})$),
softmax cross-entropy cotangent $a=\operatorname{softmax}(\ell)-e_y$, $\ell=RW(\gamma\odot h)$. The gain-output cotangent is
$q=W^TR^Ta$, the gain gradient $g=q\odot h$, the Adam direction $u=\hat m/(\sqrt{\hat v}+\epsilon)$, the step
$\Delta\gamma=-\eta u$. $q_c=W_T^TR_T^Ta_T$, $q_0=W_0^TR_0^Ta_0$, $e=q_c-q_0$. Premises of the earlier note:
(a) $\|e\|_\infty\le\tau_n\|q_0\|_2/\sqrt n$ with $\tau_n\to0$ plus a small-ball bound for $q_0$; (b)
$\sum_i|g_i|\ge c\|q\|_2\|h\|_2$.

## 0. What the engine's constant gain lr actually rests on

`derive_for(norm→square→readout, ADAM)` gives gain lr $1$, $\epsilon=n^{-1}$, gradient $n^{-1}$, and
`attained_delta["gain"] = 1`. The lr is pinned by the gain's own change $\Delta\gamma\odot h$:

- *Upper bound (unconditional at finite $t$):* $|u_j|\le S_t$ (`ADAM_STEP_BOUND`, `adam_direction_bound`, in Lean), so
  $\|\Delta\gamma\odot h\|\le\eta S_t\|h\|$, $\|W_T(\Delta\gamma\odot h)\|\le\|W_T\|_{op}\eta S_t\|h\|$ and
  $\|R_TW_T(\Delta\gamma\odot h)\|=O(\eta)$, since $\|W_T\|_{op}=O(1)$ and $\|R_T\|_{op}=O(n^{-1/2})$ under the engine's
  finite-step update sizes.
- *Lower bound (attained / non-lazy):* $\|u\odot h\|\ge c\|h\|$. This is condition (A1) below, a step-magnitude
  condition. It needs no sign alignment.

So neither (a) nor (b) is read by any engine computation. Premise (b) matters only for the stronger statement that
the gain moves the loss linearisation by $\Theta(\eta)$ (findings 2026-10-07), and the engine does not output that
statement. **The engine does not state (A1), for gains or for any other parameter of a damped transform** (§5).

## 1. Trained remainder: premise (a) is false (proved)

Exact decomposition: $e=\Delta W^TR_T^Ta_T+W_0^T\Delta R^Ta_T+W_0^TR_0^T(a_T-a_0)$. Under the engine's $t$-step Adam
sizes ($|\Delta W_{ij}|,|\Delta R_{ij}|\le\eta tS_t/n$), $\|\Delta W\|_{op}\le\eta tS_t$ and
$\|\Delta R\|_{op}\le\eta tS_t\sqrt{k/n}$, so each term is $O_p(n^{-1/2})$, the order of $\|q_0\|$. None of them is small:

**Proposition 1.** $\langle e,h\rangle=a_T^T\tilde\ell_T-a_0^T\ell_0$, where $\tilde\ell_T=R_TW_Th$. Proof: by the Euler
identity, $\langle W^TR^Ta,h\rangle=a^TRWh$. Hence $\|e\|\ge(|a_T^T\tilde\ell_T|-|a_0^T\ell_0|)/\sqrt n$.
At $s=n^{-1/2}$ we have $|a_0^T\ell_0|=O_p(n^{-1/2})$ and $\|q_0\|=O_p(n^{-1/2})$ (proof of Thm 2), so
$\|e\|/\|q_0\|\ge c\,|a_T^T\tilde\ell_T|-o_p(1)$. Premise (a) gives $\|e\|\le\sqrt n\|e\|_\infty\le\tau_n\|q_0\|$, so it
fails whenever the example's cross-entropy gap $a_T^T\tilde\ell_T=\mathbb E_{p_T}\tilde\ell_T-\tilde\ell_{T,y}$ stays
bounded away from 0. That is the generic outcome of $\Theta(1)$ μP training. The new $h$-component is the readout
and feature learning itself, so no perturbation argument around $q_0$ can work. The sign-flip route is closed.

Measured (validation only; a numpy reimplementation of the derived parameterisation, since torch is absent here;
$B=8$, $\eta=0.1$, $6$ seeds; script `partB/terms_np.py` in the session scratchpad):

| $T$ | $n$ | $\|t_{\Delta W}\|/\|q_0\|$ | $\|t_{\Delta R}\|/\|q_0\|$ | $\|t_{\Delta a}\|/\|q_0\|$ | $\|e\|/\|q_0\|$ | sign flips | (b) ratio |
|---|---|---|---|---|---|---|---|
| 5 | 128 / 2048 | 0.25 / 0.21 | 0.67 / 0.57 | 0.19 / 0.21 | 0.86 / 0.73 | 0.26 / 0.23 | 0.65 / 0.66 |
| 20 | 128 / 2048 | | | | 0.98 / 0.98 | 0.42 / 0.37 | 0.67 / 0.70 |

All columns are flat in width. The flips do not vanish, but alignment (b) persists.

## 2. Initialisation, any readout scale: (b) and (A1) proved

**Theorem 2.** Take $h$ deterministic and $a=A(\ell)$ any function of the logits (cross-entropy included), at
$\gamma=1$. For every $\delta>0$, $P\big(\sum_j|g_j|\ge(\sqrt{2/\pi}\,\kappa-\delta)\|q\|\|h\|\big)\to1$, uniformly in
$s_n$. For Gaussian $h$ the constant is $2/\pi$ (measured $0.630$–$0.654$ at both $s$).

*Proof.* (1) Put $z=Wh$ and $P_h=hh^T/n$. Then $W=zh^T/n+W(I-P_h)$. Because the rows of $W$ are isotropic Gaussians,
$W(I-P_h)$ is independent of $(z,R)$, and jointly $(z,R,W(I-P_h))\overset d=(z,R,W'(I-P_h))$ with $W'$ an independent copy.
With $r=R^Ta$, a function of $(z,R)$: $q=\xi+\alpha h$, where $\xi=W'^Tr\mid(z,R)\sim N(0,\sigma^2I_n)$,
$\sigma^2=c_W\|r\|^2/n$, and $\alpha=(\ell^Ta-h^T\xi)/n$ (using $z^Tr=\ell^Ta$).
(2) Conditionally, for $t\ge1$: $S=\sum_j|h_j\xi_j|$ has mean $\sigma\sqrt{2/\pi}\|h\|_1$ and variance
$\le\sigma^2n$. Also $h^T\xi\sim N(0,\sigma^2n)$ and $\|\xi\|^2/\sigma^2\sim\chi^2_n$. By Chebyshev, with probability
$\ge1-3/t^2$: $S\ge\sigma(\sqrt{2/\pi}\kappa n-t\sqrt n)$, $|h^T\xi|\le t\sigma\sqrt n$ and
$\|\xi\|\le\sigma\sqrt{n+t\sqrt{2n}}$.
(3) Then $\sum|g_j|\ge S-|\alpha|\|h\|^2\ge\sigma\sqrt{2/\pi}\kappa n-2t\sigma\sqrt n-|\ell^Ta|$ and
$\|q\|\|h\|\le\sigma n\sqrt{1+t\sqrt{2/n}}+t\sigma\sqrt n+|\ell^Ta|$.
(4) Given $z\ne0$, $R=\ell z^T/\|z\|^2+R(I-P_z)$, with $R(I-P_z)$ independent of $\ell$. So
$\|r\|^2\ge\|(I-P_z)R''^Ta\|^2\overset d=(s^2\|a\|^2/n)\chi^2_{n-1}$ and $\sigma n\ge\tfrac12\sqrt{c_Wn}\,s\|a\|$ w.p.
$\to1$. Since $z\sim N(0,c_WI_n)$ and $\ell\mid z\sim N(0,s^2\|z\|^2/n\,I_k)$, we get
$|\ell^Ta|\le\|\ell\|\|a\|\le s\sqrt{2c_Wk}\,t\|a\|$ w.p. $\ge1-1/t^2-o(1)$. Hence
$|\ell^Ta|/(\sigma n)\le2\sqrt{2k}\,t/\sqrt n$. Both $s$ and $\|a\|$ cancel (if $a=0$, then $g=0$ and the claim is trivial).
(5) Dividing (3) gives a ratio of at least $\sqrt{2/\pi}\kappa-O(t/\sqrt n)$ w.p. $\ge1-4/t^2-o(1)$. Let $n\to\infty$,
then $t\to\infty$. ∎

**Corollary 3 ((A1) at step 1).** Add $\sum_jh_j^4\le Mn$ and match $\epsilon$ to the gradient scale,
$\epsilon=\tilde\epsilon s/\sqrt n$ (the engine's $\tilde\epsilon/n$ at $s=n^{-1/2}$). Put $w_j=h_j^2/n$. Then
$\sum_jw_j\min(|g_j|/\epsilon,1)\ge(1-\lambda^2)\,\mathbb E\min(\beta\lambda|Z|,1)-o_p(1)$ for every $\lambda\in(0,1)$,
where $\beta=\sqrt{c_W}\,a_{\min}/(2\tilde\epsilon)$ and $a_{\min}$ is a lower bound in probability on $\|a\|$. For cross-entropy,
$\|a\|\ge1-p_y$, which is bounded below because $\ell$ is tight. *Proof.* $\sigma/\epsilon\ge\beta$ by step (4). The summands
$w_j\min(\cdot)$ are independent given $(z,R)$ with $\sum w_j^2\le M/n$, so the sum concentrates. The rank-one
part costs $\le|\alpha|\sum_jh_j^4/(n\epsilon)=O_p(n^{-1/2})$, and coordinates with $|h_j|<\lambda$ carry energy $\le\lambda^2$. ∎ With Lemma B,
$\|u\odot h\|^2/\|h\|^2$ is bounded below.

This supersedes the $s=n^{-1/2}$ sign-flip/small-ball argument (findings 2026-10-15): it needs no reference cotangent
and gives $O_p(n^{-1/2})$ error terms. *Batch:* the same proof works for $g_j=\sum_bq_{b,j}h_{b,j}$. Its Gaussian part has
independent coordinates $N(0,s_j^2)$ with $s_j^2=(c_W/n)\|\sum_bh_{b,j}r_b\|^2$, so the bound becomes the deterministic
delocalisation ratio $\sum_js_j/(\sqrt n\,(\sum_js_j^2)^{1/2})$.

## 3. Trained weights: reduced to one limit nondegeneracy (conditional)

Represent $t$ Adam steps as an NE⊗OR⊤ program: the gain is a vector parameter (TP4b Remark 2.9.9), with
$\epsilon\propto n^{-1}$ (Remark 2.2.6). If the Master Theorem (TP4b Thm 2.6.10) applies, then a.s.
$\sum|g_j|/(\|q\|\|h\|)\to\mathbb E|Z^g|/(\mathbb E(Z^{nq})^2\,\mathbb E(Z^h)^2)^{1/2}$, where $Z^g=Z^{nq}Z^h$, and
$\sum_jw_j\min(n|g_j|/\tilde\epsilon,1)\to\mathbb E[(Z^h)^2\min(|Z^g|/\tilde\epsilon,1)]$. **Both (b) and step-1 (A1)
hold iff $P(Z^{g_T}\ne0)>0$**, that is, iff the gain gradient's derived scale $n^{-1}$ is attained in the width limit.
Later-step (A1) holds iff $P(\hat m_T\ne0)>0$ in the limit (momentum noncancellation).

*Sufficient (fresh direction).* Write $\hat Z^{W_0^Tv_T}=\sum c_s\hat Z^{W_0^Tv_s}+G_\perp$, with $v=nR^Ta$ and the sum
over all other vectors that $W_0^T$ multiplies. Then $G_\perp\sim N(0,\sigma_\perp^2)$ is independent of $Z^h$, of the
Ż-terms and of the $\Delta W^Tv_T$ terms. Since $\mathbb E|G+f|\ge\mathbb E|G|$ (convex and even in $f$),
$\mathbb E|Z^g|\ge\sigma_\perp\sqrt{2/\pi}\,\mathbb E|Z^h|$. Here $\sigma_\perp^2=c_W\,\mathrm{dist}^2_{L^2}(Z^{v_T},\operatorname{span}\{Z^{v_s}\})$.

*Caveats.* TP4b covers Adam in the form $\sqrt{v+\epsilon^2}$; its footnote (tex:480) says the executed form
$\sqrt v+\epsilon$ fails Assumption 2.3.2. That executed form is nevertheless globally Lipschitz in the gradient
history for $\epsilon>0$ ($m/(N+\epsilon)$ on the cone $|m|\le CN$ has gradient bounded by $\max(1,C/4)/\epsilon$), which
meets the inequality form of the assumption as quoted. Unresolved. The input normaliser $1/\sqrt{\langle x^2\rangle}$ needs the
standard local modification near $0$.

**Open (missing lemma).** Show $P(Z^{g_T}\ne0)>0$ from structure. Candidate M1: for the smooth form
$\sqrt{v+\epsilon^2}$ and analytic nonlinearities, the TP limit is real-analytic in the base lr $\eta$. Since its
value at $\eta=0$ is the initial one, which is positive by Thm 2, it would then vanish only on a discrete set of $\eta$.
Candidate M2: $\sigma_\perp>0$. Neither is proved. Both can fail at special points, so the engine must state the condition.

## 4. Adam conditions (finite-dimensional, proved)

Take $t\ge2$ and $D_j=\sqrt{\hat v_{t,j}}+\epsilon$. Then $\hat m_t=a_tg_t+b_t\hat m_{t-1}$, with
$a_t=\frac{1-\beta_1}{1-\beta_1^t}\ge1-\beta_1$ and $b_t=1-a_t$. Also $\hat v_t$ is a convex combination of the $g_s^2$, so
$\sqrt{\hat v_t}\le G:=\max_{s\le t}|g_s|$ entrywise.

- **A (upper, in Lean):** $|u_j|\le S_t$.
- **B (step-1 magnitude):** $\frac{|g|}{|g|+\epsilon}\ge\frac12\min(|g|/\epsilon,1)$. Hence, for $w\ge0$ with
  $\sum w=1$, $\sum_jw_ju_j^2\ge\frac14(\sum_jw_j\min(|g_j|/\epsilon,1))^2$ (Jensen). This is (A1) at step 1.
- **C (step-1 pairing, in Lean `adam_first_step_pairing`):** $\sum g_ju_j\ge\sum|g_j|-n\epsilon$. Also
  $g_ju_j\ge|g_j|/2$ whenever $|g_j|\ge\epsilon$.
- **D (later pairing):** the identity
  $\sum_jg_{t,j}u_{t,j}=a_t\sum_jg_{t,j}^2/D_j+b_t\sum_jg_{t,j}\hat m_{t-1,j}/D_j$ holds. Assume the cone condition
  $b_t\sum g_t\hat m_{t-1}/D\ge-(1-\theta)a_t\sum g_t^2/D$ (for $\theta=1$ it suffices that the past moment pairs
  nonnegatively) and the persistence condition $\sum_{j:|g_{t,j}|\ge\kappa(G_j+\epsilon)}|g_{t,j}|\ge\pi\sum|g_{t,j}|$. Then
  $\sum g_tu_t\ge\theta\kappa\pi(1-\beta_1)\sum|g_t|$. Some condition is necessary: `momentum_late_step_no_pairing`
  (Lean) is a counterexample without one. At $\beta_1=0$ we have $b_t=0$.
- **E (later magnitude):** $|u_{t,j}|\ge|\hat m_{t,j}|/(G_j+\epsilon)$. So (A1) at step $t$ follows from
  $\sum_jw_j\min(|\hat m_{t,j}|/(G_j+\epsilon),1)\ge c$, the entrywise form of `MOMENTUM_NONCANCELLATION`.

## 5. What the engine should state

(A1) is the unstated premise. It is not specific to gains: a matrix's `tested-use noncancellation` also assumes
$\operatorname{rms}(U)$ attains the lr. Proposed text for `assumptions.py`, returned by `calculus.Elementwise.assumes` and by
`assumptions_for` (damped branch, every step including 1):

> **attained step magnitude**: a damped scale-invariant step m̂/(√v̂ + eps) has entry magnitude at least a fixed
> positive constant on entries carrying a fixed fraction of the input energy each entry multiplies (all entries for an
> added bias): the gradient attains its derived scale against eps there, and the momentum numerator does not cancel
> entrywise. Without it the derived update size is an upper bound only. Proved at step 1 at initialisation for a norm
> gain feeding a Gaussian linear map and a cross-entropy readout; after training it is the nonvanishing of the
> gradient's width limit, which is not derived.

Premise (b) needs no statement because no coefficient reads it. Premise (a) should be dropped: it is false for trained weights.

## Status

- **Proved:** Prop 1 (the trained remainder is of order $\|q_0\|$, so (a) fails); Thm 2 and Cor 3 ((b) and step-1 (A1) at
  initialisation, for any readout scale and cross-entropy); Lemmas A–E.
- **Conditional on TP4b's Master Theorem:** for trained weights, (b) and (A1) are each equivalent to $P(Z^{g_T}\ne0)>0$
  (respectively $P(\hat m_T\ne0)>0$); fresh-direction lower bound.
- **Open:** the nonvanishing of that limit (M1 or M2); the executed $\sqrt v+\epsilon$ form under TP4b.
