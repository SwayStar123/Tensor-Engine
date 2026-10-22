# Gain-cotangent nondegeneracy

Let $h\in\mathbb R^n$ be the gain-free normalised input, $q_c\in\mathbb R^n$ the coupled cotangent of the
normaliser output, $q_0\in\mathbb R^n$ a stated reference cotangent, and $e=q_c-q_0$. The gain gradient is
$g=q_c\odot h$ at a fixed training step $T$. Write $s_n=\|q_0\|_2/\sqrt n$. A sufficient premise for comparing
the coupled and reference cotangents requires, for some
$\tau_n\to0$,

$$n^{-1}\#\{i:|(q_0)_i|\leq \tau_n s_n\}\to0,\qquad
\frac{\sum_i|(q_c)_i h_i|}{\|q_c\|_2\|h\|_2}\geq c>0,$$

and the actual remainder satisfies
$\|e\|_\infty\leq\tau_n s_n$. These statements may be conditional on the training data. They must
hold at each of the finitely many steps in question; they are not consequences of bounded operator size or rank.
The engine states only the intrinsic consequence
$\|g\|_1\geq c\sqrt n\|g\|_2$ as `gain gradient density`; this reference-cotangent decomposition remains a proof
strategy rather than an exported premise.

## Conditional implication

If $(q_0)_i$ and $(q_c)_i=(q_0)_i+e_i$ have different signs, then $|(q_0)_i|\leq|e_i|$. Hence the sign-flip fraction is
at most the displayed small-ball fraction and therefore vanishes.  The second inequality gives the ideal
sign-step pairing

$$\sum_i |g_i|=\sum_i|(q_c)_i h_i|\geq c\|q_c\|_2\|h\|_2.$$

For Adam with positive epsilon, the exact first-step pairing is

$$\sum_i\frac{|g_i|^2}{|g_i|+\epsilon}.$$

Retaining a constant fraction of the ideal pairing requires this expression to be at least
$c_\epsilon\sum_i|g_i|$ for some $c_\epsilon>0$. This is a first-step caveat, not an engine assumption;
later updates need an as-yet unstated accumulated-moment condition.
In particular, a conditional small-ball bound
$n^{-1}\#\{|(q_0)_i|\leq t s_n\}=O_p(t)$ and
$\|e\|_\infty=O_p(n^{-1/3}s_n)$ gives an $O_p(n^{-1/3})$ flip fraction.

## Why the $R_{ij}=\Theta(n^{-1/2})$ proof remains open

At the proved $R_{ij}=\Theta(n^{-1})$ scale, the initial logits vanish and the leading softmax cotangent can
be separated from the random matrices used in $q_0=W^TR^Ta$. At the $n^{-1/2}$ scale the logits are order one,
so $a=\operatorname{softmax}(RWh)-e_y$ depends on both $W$ and $R$ at leading order.  Conditioning on $R$ and
$a$ no longer leaves the columns of $W$ Gaussian; conditioning on $R^Ta$ has the same problem.  Thus the
independent Gaussian small-ball step, and consequently its alignment argument, do not apply.  A Gaussian
conditioning or leave-one-out estimate controlling this dependence is still required.  The conditional theorem
above records exactly what that argument, and a trained-weight argument, must establish; it does not prove either.
