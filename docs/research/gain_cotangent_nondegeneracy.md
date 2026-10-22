# Gain-cotangent nondegeneracy

Let $h\in\mathbb R^n$ be the gain-free normalised input, $q\in\mathbb R^n$ the cotangent of the
normaliser output, and $g=q\odot h$ the gain gradient at a fixed training step $T$.  Write
$s_n=\|q\|_2/\sqrt n$.  The gain rule is conditional on the following checkable premise: for some
$\tau_n\to0$,

$$n^{-1}\#\{i:|q_i|\leq \tau_n s_n\}\to0,\qquad
\frac{\sum_i|q_i h_i|}{\|q\|_2\|h\|_2}\geq c>0,$$

and the actual finite-width remainder $e$ between the coupled cotangent and its stated leading or independent
cotangent satisfies
$\|e\|_\infty\leq\tau_n s_n$.  For Adam epsilon $\epsilon>0$, also require

$$\sum_i\frac{|g_i|^2}{|g_i|+\epsilon}\geq c_\epsilon\sum_i|g_i|$$

for some $c_\epsilon>0$. These statements may be conditional on the training data.  They must
hold at each of the finitely many steps in question; they are not consequences of bounded operator size or rank.

## Conditional implication

If $q_i$ and $q_i+e_i$ have different signs, then $|q_i|\leq|e_i|$.  Hence the sign-flip fraction is
at most the displayed small-ball fraction and therefore vanishes.  The second inequality gives the ideal
sign-step pairing

$$\sum_i |g_i|=\sum_i|q_i h_i|\geq c\|q\|_2\|h\|_2.$$

For Adam with positive epsilon, the exact first-step pairing replaces this sum by the left side of the damping
condition, which retains a constant fraction of the displayed lower bound. This is a first-step Adam identity;
an implication for later updates additionally needs control of Adam's accumulated moments.
In particular, a conditional small-ball bound
$n^{-1}\#\{|q_i|\leq t s_n\}=O_p(t)$ and
$\|e\|_\infty=O_p(n^{-1/3}s_n)$ gives an $O_p(n^{-1/3})$ flip fraction.

## Why the $R_{ij}=\Theta(n^{-1/2})$ proof remains open

At the proved $R_{ij}=\Theta(n^{-1})$ scale, the initial logits vanish and the leading softmax cotangent can
be separated from the random matrices used in $q=W^TR^Ta$.  At the $n^{-1/2}$ scale the logits are order one,
so $a=\operatorname{softmax}(RWh)-e_y$ depends on both $W$ and $R$ at leading order.  Conditioning on $R$ and
$a$ no longer leaves the columns of $W$ Gaussian; conditioning on $R^Ta$ has the same problem.  Thus the
independent Gaussian small-ball step, and consequently its alignment argument, do not apply.  A Gaussian
conditioning or leave-one-out estimate controlling this dependence is still required.  The conditional theorem
above records exactly what that argument, and a trained-weight argument, must establish; it does not prove either.
