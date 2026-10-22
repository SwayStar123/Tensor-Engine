# Dynamic mean field for long TP training runs

This note fixes the state needed for a particle-free-in-width long-horizon
calculator.  It also marks the smaller, closed recursion implemented today.

## State and recursion

Let \(a=1,\ldots,B\) index a fixed batch, \(t,s=0,\ldots,T\) training
times, and \(l=0,\ldots,L\) layers.  For
\(h^l_t(a)=n_{l-1}^{-1/2}W^l_t x^{l-1}_t(a)\) and
\(x^l_t(a)=\phi(h^l_t(a))\), the required forward order parameter is

\[
 C^{x,l}_{ts}(a,b)=E[x^l_t(a)x^l_s(b)].
\]

The reverse pass analogously needs
\(C^{g,l}_{ts}(a,b)=E[g^l_t(a)g^l_s(b)]\).  Covariances alone are not
closed after training: reuse of a weight correlates its field with earlier
fields.  For every Gaussian innovation \(\xi^l_s(b)\), retain the causal
response

\[
 R^{l}_{ts}(a,b)=E[\partial h^l_t(a)/\partial\xi^l_s(b)],\qquad R_{ts}=0
 \text{ for }s>t.
\]

The effective field is a jointly Gaussian innovation with covariance obtained
from the \(C\)'s, plus the retarded self-interaction \(\sum_{s<t}R_{ts}x_s\)
(the Tensor-Programs \(\dot Z\) term).  Gaussian expectation of \(\phi\),
\(\phi'\), and the loss derivative updates the forward kernels, backward
kernels, and responses layer by layer.  Full-batch SGD adds the rank-\(B\)
term \(-\eta B^{-1}\sum_a g^l_t(a)x^{l-1}_t(a)^T\).  Thus its next \(C\)
and \(R\) are contractions of those stored two-time arrays.  Storage is
\(O(LT^2B^2)\), and straightforward contractions are polynomial in \(T,B,L\)
and independent of width.  A residual block
\(x^{l+1}=x^l+\alpha\phi(h^{l+1})\) uses the same recursion with the skip
covariances and skip responses added; independent branch weights make the
initial cross term zero, but trained-time cross kernels must be retained.

This is a specification, not yet an implementation of feature-learning DMFT:
closing the retarded forward and backward recursions in code remains open.
The implemented `tp.kernel` recursion is the exact lazy specialization: its
layer kernels are time-independent, and squared-loss SGD obeys
\(f_{t+1}-y=(I-\eta\Theta/B)(f_t-y)\).  Its response is
\(R(t,s)=-\eta(I-\eta\Theta/B)^{t-s-1}\Theta/B\), so hundreds of steps require
no growing Gaussian basis.

## Adam obstruction

For Adam, the forward/backward Gaussian fields and the rank-\(B\) raw-gradient
kernel are still described by \(C\) and \(R\).  The update, however, applies
\(m/\sqrt{v+\epsilon}\) entrywise.  Its expectation is not determined by the
first two moments of the raw gradient: two coordinate laws can have identical
kernels and different preconditioned updates.  Closure therefore additionally
needs the joint law, at each parameter population, of the \(B\)-dimensional
gradient coordinate and its optimizer state through time.  Those are
low-dimensional (batch-coordinate) integrals or particles, not width-sized
particles, but their state is not a finite collection of kernels.  The code
raises an explicit error rather than substituting a Gaussian or silently
falling back to the existing particle limit.
