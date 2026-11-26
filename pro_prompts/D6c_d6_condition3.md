# P152 — The one estimate d6 needs for real networks: a uniform one-layer replacement bound on the trained Adam hypergradient

You are working on the theory behind a library that derives μP-style scaling rules along width and depth. Answer as
a mathematician. Label every claim **Proved**, **Heuristic** or **Conjecture**, with full proofs for Proved. The full end
goal is stated below; go as far toward it as you can.

## Setting

Untied pre-norm residual MLP stack. Width $n\to\infty$ in μP; depth $L$ with CompleteP-style $\alpha=1$ branch scaling:
$$h_{\ell+1}=h_\ell+\frac{a}{L}\,W^{(2)}_\ell\,\phi\big(W^{(1)}_\ell\,\mathrm{RMSNorm}(h_\ell)\big),\qquad \ell=1..L.$$
- Every layer is initialized i.i.d. from one law (untied).
- The embedding is $E$; the readout is a final RMSNorm followed by a linear head.
- The loss is cross-entropy or squared loss.

Training is bias-corrected Adam with $\beta_1,\beta_2\in[0,1)$ fixed, horizon $T$ fixed, and per-layer learning rate and $\epsilon$
scaled as the depth reduction requires: lr $\eta$, and $\epsilon/L$ outside the root (equivalently $\epsilon/L^2$ under it).

Write $R_L(a)$ for the terminal held-out risk as a function of the branch prefactor $a$ on a compact $I\subset(0,\infty)$.
Write $s_L^2(a)$ and $d_L^2(a)$ for the terminal write statistics:
- $s=\|\sum_\ell W_\ell\|/\|E\|$, where $W_\ell$ is layer $\ell$'s whole terminal write;
- $d^2=\frac1L\sum\|U_\ell\|^2$, with $U_\ell=W_\ell/(c\|E\|)$.

## Givens (proved and refereed; use them)

- **R1.** $c\sqrt H=s/d=m$ identically. The d6 depth law is exact iff each depth's optimum selects the same $m$.
- **R2.** If $R_L\to R_\infty$ in $C^2(I)$ near a nondegenerate minimum, and $s_L^2,d_L^2$ converge in $C^1(I)$, all at rate $O(1/L)$,
  then d6 holds with relative error $O(1/L)$ at the target depth. The exact relative transfer error from base depth
  $L_0$ is $m^*_L/m^*_{L_0}-1$. Only $R$ needs $C^1$, actually $C^2$ at the minimum; the write statistics need $C^0$ plus
  convergence of their values.
- **R3.** A conditional proof at $\alpha=1$ by *one-layer replacement* (swapping layer $\ell$'s initialization from one draw
  to an independent one, one layer at a time): the first-order term has mean zero and each swap costs $O(\Delta^2)$.
  This handles i.i.d. untied layers, with limit Gram $\mathbb E\|U\|^2$ on the diagonal and $\langle\bar U,\bar U\rangle$ off it.
  It rests on **condition 3**: second variations of the trained observables (the through-training hypergradient
  $R_L'(a)$ and the write statistics) with respect to one layer's initialization are bounded uniformly in width, at
  scale $O(L^{-2})$ per layer.
- **R4.** Condition 3 fails *pointwise* for Adam, because the update map $x\mapsto x/(|x|+\epsilon)$ has a jump in its second
  derivative at $0$.

## The end goal

**Prove condition 3**, or the weakest averaged substitute that still yields R2, for the stack above. That proves the
d6 law with an explicit $O(1/L)$ error for a real, untied, nonlinear, pre-norm network trained by Adam, a result no
published depth parameterization has. Concretely:

1. A one-layer replacement bound for the trained Adam hypergradient and the write statistics, uniform in width, at
   $\alpha=1$. Handle the kink of R4 in averaged form: show that the measure of coordinates whose pre-update gradient
   falls in the $\bar\epsilon$-neighbourhood of zero is controlled at correctly scaled $\bar\epsilon>0$, so the jump contributes
   only $O(L^{-2})$ per swap in expectation. Make every assumption on $\phi$ (smoothness, growth), on the data law and on
   $(\beta_1,\beta_2,T)$ explicit.
2. The same with sign-SGD or a smoothed Adam ($x/\sqrt{x^2+\epsilon^2}$) first, if that is the tractable stepping stone. Then
   say exactly what extra estimate plain Adam needs.
3. Extend to attention blocks (pre-norm causal softmax attention plus MLP per block), or identify precisely what
   breaks: for example, softmax's dependence on the full stream, or position mixing.
4. Give the explicit constants' dependence on $T$, $\beta$, $\epsilon$ and $\phi$, so the bound is meaningful at $L_0=2$–$8$. If
   the honest answer is that the constants are vacuous at small $L_0$, say so and give the leading correction.

If a full proof is out of reach, prove the strongest rigorous partial result: for example, the linearized-in-$a$
(small-step) regime, or the first $T_0$ steps, or SGD. Clearly separate what remains. If you find that condition 3 is
false even in averaged form, give the counterexample and what replaces R2. Also say what the most valuable next step is.
