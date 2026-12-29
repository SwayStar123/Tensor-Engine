# Applying the path estimates to the moving law

Paper proof supplement. In a prefix of length k let H be its actual Cholesky hat
matrix. Let J be diagonal, one exactly on the discarded coordinates. Set W=H+J,
and let R fix retained slots and on every discarded slot act by the exact earlier
retained-input relation there. These relations are fixed by moment-free rigidity.
Then R is a fixed causal projection. H has zero columns on discarded slots;
R W=H by the hat recursion. For the actual row Z, R Z=Z by zero-pivot
reconstruction. W is invertible lower triangular.

Write b for any table of earlier normal-equation solutions. Put F(z)=b X(Rz),
the opposite-use sums of the original gates. For a standard Gaussian vector ξ,
Z+Jξ−F(Z+Jξ)=Wξ almost surely. The shear Y=id−F is volume preserving with
explicit inverse by strict triangularity, before one knows compatibility. Thus
Z+Jξ has density q(Yz) on the full row space, q the positive density of Wξ.
In particular R F=F a.e., since that is true at Z+Jξ. This shows compatibility
without presupposing a density on the singular support.

Here is a finite alternative to choosing a basis separately in each parameter
ordering. For any fixed linear subspace V of tables and any subset S of entries,
preselect for each j outside S a vector in V vanishing on S with j-entry one,
if it exists (else zero). Eliminate entries in increasing weight order by these
vectors, recording the current entry each time. If the original entries are
bounded by their weights, then after m steps the remainder is bounded by the
weights times (1+max absolute preselected entry)^m. Each coefficient is bounded
by that multiple of *every* weight where its vector is nonzero. This is a fixed
finite spanning family for every ordering, including ties and zero weights.
Use it first in the space of compatible tables, then in the range of R with
weights |d_j|. In particular with bounded earlier tree sums the chosen table
parameters satisfy a common box as well as the active-pair bounds.

The induction also maintains upper bounds on all earlier input second moments
and lower bounds on positive pivots. These bound W and its inverse by triangularity,
and its determinant above and away from zero. The Gaussian weights q are thus
uniformly rapidly decaying, and q(Yz) has a common strictly positive minorant:
for each fixed z, Yz is bounded since b is bounded. The minorant transfers the
independence of the retained inputs plus the new input if retained, giving the
next pivot floor. The next input moment is bounded by polynomial growth through
the forward recursion. No such assertion is made for unbounded parameters.

For any innovation direction v, shifting Wξ by t Wv in the forward formula
has the same reconstructed row as shifting by t d with d=R Wv. Gaussian
translation therefore identifies the source derivative with E[(v·ξ) X_k].
It is linear in d (kernel directions give zero). Apply the labelled product
bound to each preselected direction in the range of R. A path price is at
most the incoming syntactic path weight of its starting slot. Summing the
decomposition gives C sum_j |(Hv)_j| incoming(k,j). Separation now gives a
simultaneous box solution on all earlier uses. Its non-opposite terms disappear
by block orthogonality; closing a path gives the original refocusing sum for
each opposite term. This is the induction step. Reduce to the retained basis
only at the end.

Two consequences of the same induction. Apply the minorant argument to
each orientation's retained set, which is fixed over the profiles, instead
of adjoining the next positive pivot. Taking a finite minimum over steps
and orientations gives a common lower eigenvalue bound on all retained
Gram blocks. The same-orientation regression coefficients have a common
upper bound in absolute value: in triangular back substitution all the
columns used are retained, so only *positive* pivots need a lower bound,
and the upper Gram diagonal bounds control every Cholesky entry.
