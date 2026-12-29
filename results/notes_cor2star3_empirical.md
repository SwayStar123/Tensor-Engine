# Relative variation of the source response

Paper supplement to the empirical argument in notes_cor2star3.md. Use the same
completed innovation space and fixed projection R as for the population proof.
The free-table subspace is the space of compatible lifts, not the subspace of
normal-equation solutions.

To compare two tables, decompose the base table and the *increment divided by
the perturbation size* separately with the same universal frame. A common
weight for label l is the larger of the two absolute coefficients divided
by a constant. It is at most 1 and at most m(j,r)+ρ(output j) at each active
pair. Along the segment the parameters are within twice the weighted box.

Apply the labelled product argument starting with a single derivative in
label l. Allow one extra derivative in the finite family of majorants. This
gives the same path-price bound after multiplication by the weight of l.
Vary one coordinate at a time and use the mean value theorem. This avoids
differentiating a Borel gate or choosing a basis continuously in the weights.
Every edge along a path to the terminal input has the same class. Replacing
its weight by the minimum with m changes the product by at most ρ per edge;
hence a path pays at most its incoming weight plus Kρ.

For the Gaussian perturbation write S for the covariance, H for its inverse,
and q for the density of the completed hats. A compact, uniformly positive
covariance box controls H and the normalizing constant and makes them
Lipschitz. For the normalized difference Δq=(q'-q)/δ, the exponential
difference bound gives rapid decay at order zero using the two endpoint
Gaussians, not a segment of invertible factors. The identity
D_v Δq = -(x·H'v) Δq - (x·ΔH v) q gives the same at every order by the
product rule. Thus the original labelled bound applies to this signed
density. The finite direction frame converts the fixed-direction estimates
into a simultaneous bound, with each direction coefficient charged only to
the coordinates on its support. In particular neither an individual path
of the substituted expansion nor a reciprocal class floor is required.
