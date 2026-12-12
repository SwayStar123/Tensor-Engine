# Fixed-trace Gaussian steps (O17b)

For the open product, spike, Stein and rate arguments see the initial note at commit `29c7f5163`.

On the live iid rectangle r × m (2 ≤ r ≤ m), use s=L√x, L²=`grad_f2()`.
The standard real Gaussian Z has direction independent of ||Z||² ~ χ²_rm;
x are eigenvalues λ of ZZᵀ divided by that radius squared. Thus divide
E Σλ^p by 2^p (rm/2)_p to obtain E Σx^p, (a)_p=Γ(a+p)/Γ(a).
Rank one has x=1. A d-entry live block has energy fraction
Beta(d/2,(rm−d)/2) by independent chi squares, mean root Eχ_d/Eχ_rm
(also for d=rm). RMS division uses the stored width including zeros.

## Fractional powers, including the hard edge

Use [Cunden et al.](https://maths.ucd.ie/~noconnell/pubs/cmos19.pdf)
(A.5), (A.8)–(A.12), real Laguerre ensemble, a=m−r, b=(a+1)/2,
j=r−1. Set ψ_i = λ^(b−1) exp(−λ/2) times the monic Laguerre polynomial
of parameter a divided by √(i! Γ(i+a+1)), Φ_i its primitive centred
between the endpoint values, c_i=√(i(i+a)). The count density is

    Σ_{i<j} λ ψ_i² + c_j ψ_j Φ_{j−1}/2 + [r odd] ψ_j / ∫ψ_j.

Indeed 2(λψ_i)' = c_i ψ_{i−1} − c_{i+1} ψ_{i+1} by the Laguerre
recursions. Its integral gives both the primitive recurrence and the
ratio of successive even masses, reducing (A.5) to this form for odd r.
The real Wishart joint density ∝ ∏λ_i^(b−1) exp(−λ_i/2) ∏_{i<k}|λ_i−λ_k|
gives finiteness iff p>−b (bound the Vandermonde by a polynomial; for
necessity hold all other eigenvalues apart and away from zero).
For independent Gaussian products use the smallest two live dimensions:
factor about the smallest dimension by conditioning on the opposite
factor and rotating it to its nonzero singular directions. The two
rectangular factors then have that common rank. Their smallest singular
values multiply to a lower bound; a bounded, well-conditioned opposite
factor gives necessity. Fixed full-rank colours only change comparison
constants; restrict singular colours to their image first.

Integrate against λ^p, in units H=(a+1)_p. The matrix
I_ik=∫λ^(1+p)ψ_iψ_k/H is a Gram matrix in the Laguerre basis of
parameter a+p. Indeed L_i^a=Σ_{l≤i} (−p)_{i−l} L_l^(a+p)/(i−l)!
by multiplying the generating series by (1−z)^p. Including the
normalisations gives `_moment.row`: diagonal √∏_{h=1}^i(1+p/(a+h));
moving from l to l−1 multiply by (i−l−p)√(l/(a+p+l))/(i−l+1),
up to row signs (only equal parities paired). No ill-conditioned
alternating monomial sums.

Use the primitive recurrence down to Φ₀ (even r) or zero (odd r).
For even r let M_i=∫λ^p ψ_i Φ₀/H. Integration by parts gives
c_{i+1}M_{i+1}=c_i M_{i−1}+2pM_i+2I_i0. With R=2^p(b)_p/H,
M₀=R√π(1−2 I_{1/2}(b+p,b))/(b)_{1/2}: compare two independent
gammas of shapes b+p,b by their beta ratio (I is regularised beta).
For odd r replace Φ₀ by 1/∫ψ₀: start at R, omit the I_i0 term
and divide by the even mass ratio ∫ψ_j/∫ψ₀.

## Polynomial maps

For Q_i=E Σλ^i, Q₀=r, Q₁=mr, Q₂=mr(m+r+1) by Gaussian pairings.
Cunden et al. (8.16), (8.18), (8.23), i≥2, d=m+r−1:

    R_i = Q_{i+1} − 2d Q_i − ((2i−1)²−a²) Q_{i−1}, R₂ = −3mr(m−1)(r−1),
    (i+3)R_{i+1} = (2i+1)d R_i + (i−2)(i²−a²)R_{i−1}.

After radial division form cosine moments by T_k(2x−1)=cos(kθ),
x=cos²(θ/2). The midpoint cosine transform is exact through degree
4095 by discrete orthogonality. Weight omitted coefficients by r in
absolute value (|T_k|≤1); `enclosed_midpoint` refuses a wide integral.
Bounds exclude floating-point roundoff and error of the ensemble itself.
