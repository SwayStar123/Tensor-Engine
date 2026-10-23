# Gain-cotangent nondegeneracy

Let $h\in\mathbb R^n$ be the gain-free normalised input, $q_c\in\mathbb R^n$ the coupled cotangent of the
normaliser output, $q_0\in\mathbb R^n$ a stated reference cotangent, and $e=q_c-q_0$. The gain gradient is
$g=q_c\odot h$ at a fixed training step $T$. Write $s_n=\|q_0\|_2/\sqrt n$. Two separate premises, which may be
conditional on the training data and must hold at each of the finitely many steps in question (they are not
consequences of bounded operator size or rank):

(a) *Reference/remainder premise* (sufficient for the sign-flip conclusion): for some $\tau_n\to0$,
$n^{-1}\#\{i:|(q_0)_i|\leq \tau_n s_n\}\to0$ and $\|e\|_\infty\leq\tau_n s_n$.

(b) *Trained-cotangent alignment premise* (sufficient for the sign-step pairing):
$\sum_i|(q_c)_i h_i|\geq c\|q_c\|_2\|h\|_2$ for some $c>0$.

The engine states neither: an engine-checkable form needs the graph IR to identify the reference cotangent and its
remainder.

## Conditional implications

If $(q_0)_i$ and $(q_c)_i=(q_0)_i+e_i$ have different signs, then $|(q_0)_i|\leq|e_i|$. Under (a) the sign-flip
fraction is therefore at most the small-ball fraction and vanishes. Quantitatively, suppose the small-ball bound
holds uniformly, $\sup_{t\geq t_0}\, n^{-1}\#\{|(q_0)_i|\leq t s_n\}/t=O_p(1)$ for some $t_0=o(n^{-1/3})$, and
$\|e\|_\infty=O_p(n^{-1/3}s_n)$. For $\delta>0$ choose $M$ with $P(\|e\|_\infty>Mn^{-1/3}s_n)<\delta$; on the
complement the flip fraction is at most $n^{-1}\#\{|(q_0)_i|\leq Mn^{-1/3}s_n\}=O_p(Mn^{-1/3})$, so the flip
fraction is $O_p(n^{-1/3})$. A bound stated only pointwise in deterministic $t$ does not suffice, because the
threshold $\|e\|_\infty/s_n$ is random.

Premise (b) gives the ideal sign-step pairing $\sum_i |g_i|\geq c\|q_c\|_2\|h\|_2$. For Adam with positive epsilon
the exact first-step pairing is $\sum_i|g_i|^2/(|g_i|+\epsilon)$; retaining a constant fraction of the ideal pairing
requires it to be at least $c_\epsilon\sum_i|g_i|$ for some $c_\epsilon>0$. This is a first-step caveat; later
updates need an as-yet unstated accumulated-moment condition.

## Why the $R_{ij}=\Theta(n^{-1/2})$ proof remains open

At the proved $R_{ij}=\Theta(n^{-1})$ scale, the initial logits vanish and the leading softmax cotangent can
be separated from the random matrices used in $q_0=W^TR^Ta$. At the $n^{-1/2}$ scale the logits are order one,
so $a=\operatorname{softmax}(RWh)-e_y$ depends on both $W$ and $R$ at leading order.  Conditioning on $R$ and
$a$ no longer leaves the columns of $W$ Gaussian; conditioning on $R^Ta$ has the same problem.  Thus the
independent Gaussian small-ball step, and consequently its alignment argument, do not apply.  A Gaussian
conditioning or leave-one-out estimate controlling this dependence is still required.  Premises (a) and (b)
are one sufficient set for that argument and for a trained-weight argument; neither is proved here.
