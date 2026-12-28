# The reuse floor (paper argument)

Fix a moment-free FreeReusable prefix of length K with positive pivots at one profile.
Write L_k for 1 plus the sum of the refocusing weights ending before k, and
Λ_k(R) for 1 plus their count times max(R,0). Thus L_k ≤ Λ_k on D_R, and
Λ_0 = Λ_1 = 1. Let π_k be the minimum of 1 and the pivots before k.

## Borel gates: K−2 exponentials, with quadratic bottom argument

For each k < K, take a fixed cube of radius r_k ≥ 1 on which the gates through k
in each orientation are linearly independent modulo null sets. Indeed the kernels
of their linear combinations on the cubes of integer radius are nested subspaces
of a finite-dimensional space, so stabilize at their intersection, zero by gate
independence. Take b_k > 0 the minimum of 1 and the least eigenvalues of these
(nonempty) Lebesgue Gram matrices on the cube. Local boundedness gives finiteness.
These data must depend on the gates, not just on their growth envelopes.

Put ρ = L_{k−1}/π_k (truncated subtraction). For each j < k, size_j ≤ ρ.
Use the hat estimates *through j*, before paying for the new links: the
regression coefficient sum and √q_j are polynomially bounded in ρ by the
moment, pivot and regression estimates. The new absolute link sum is bounded by
L_k times a polynomial in ρ by the Yang step (sum over the earlier slots).
Thus, by the row mean estimate, |m_j(u)| ≤ L_k P_k(ρ) on the cube for all j < k.
The separation of L_k is important at k=2.

Concretely, given common upper monomials S, H, Y for √q_j, coefficient sums
and link sums divided by L_k, respectively, and oscillation data A,d, take
P = [A(1+Y)+H k(1+A(1+Y))](1+r_k)^d. Majorize
√(2π) S + (r_k + P)^2 ρ by B_k ρ^{a_k}. More precisely, for a joint
monomial Dρ^c bounding S and P take B_k = √(2π)D + (r_k+D)^2 and a_k = 2c+1.
All bounds are profile-independent data of the program: the monomials come
from the polynomial controls applied to the family of **all** profiles, not to
D_R separately. They need not be optimal or computable for abstract Borel gates.
Since exp(x) ≥ x and 1/q_j ≤ ρ, every conditional Gaussian density on
the cube is at least exp(−B_k ρ^{a_k} L_k²). Multiplying these densities
transfers the cube Gram bound to the row law. It applies to a retained subblock
by padding with zeros, and to the pivot by using its residual coefficients
(which include a 1). Consequently the following explicit common floor works:

    δ_0 = 1
    δ_{k+1} = min(δ_k, b_k exp(−k B_k (Λ_{k−1}/δ_k)^{a_k} Λ_k²)).

δ_1 and δ_2 are constants, δ_3 ≥ exp(−C(1+R)²) for R ≥ 0. Each further
step adds at most one exponential: for T_h(x) the h-fold exponential, h≥1,
a fixed positive power of T_h(x) times a polynomial in R is ≤ T_h(C'x)
for x ≥ (1+R)² and sufficiently large C'. Thus for K≥3 the inverse floor
is at most T_{K−2}(C(1+R)²). In particular the inverse floor is ν^{o(1)}
if (1+R)² = o(log^{(K−2)} ν), with iterated logs and fixed K≥3. This
concerns the population, not a proof of finite-width tracking under reuse.

## Sharpness

Use A on 1, then Aᵀ on z₀. The pivots are 1 and z₁ has law N(γ,1), γ
the edge ratio at the return. Continue with K−2 fresh matrices on the gates
1{|z₁|≤1}, then 1{|z_{j−1}|≥1} for j≥3. Every gate reads only its predecessor;
all pivots are positive at every profile. The only refocusing pair is the
first two instructions; choose widths with γ = floor(R) (integer squared
width ratio; both widths may grow). For γ>2, q₂ ≤ exp(−(γ−2)²/2) and
q_j ≤ exp(−1/(2q_{j−1})) by Gaussian tails. For large R this gives
1/q₂ ≥ 4 exp(R²/16); if 1/q_j ≥ 4T then 1/q_{j+1} ≥ exp(2T) ≥ 4 exp(T)
for T≥log 4. Thus the best floor is at most 1/T_{K−2}(R²/16). This already occurs in a subclass; no repeated
orientation is needed. The tower order is worst-case for fixed depth with
enough matrices, not forced on every graph. Smooth bounded bumps supported in
the same window and tails and nonzero on open sets work too. A polynomial jet
*envelope in the scalar parameters* (none here) is not polynomiality in the row.

## Actual row polynomials

Now the common floor is at worst inverse polynomial. Indeed on innovation
space every linear combination F of the row gates pulls back to a polynomial
G of degree ≤ D fixed by the program (compose the triangular row recursion,
multiplying by max(1,gate degree) at each step). For |u|∞ ≤ r_k the inverse
innovation coordinates (u_j−m_j(u_{<j}))/√q_j have modulus at most
Z=(r_k+L_k P_k(ρ))ρ. With N monomials of degree ≤ D and λ the smallest
eigenvalue of their standard Gaussian Gram matrix, Cauchy gives
|F(u)|² ≤ N(1+Z)^{2D} E[G²]/λ. Here λ>0 by full support and polynomial
uniqueness. Integrate on the cube: replace the exponential factor in the
recurrence by λ/[(2r_k)^k N(1+Z)^{2D}], using Λ and δ. Finite iteration
uses only polynomials in the previous inverse floor and 1+R.

A constant floor, valid for simple polynomial gates, is false with reuse.
After the above first two steps use a fresh B twice, first on z₁ then on 1
(both B inputs in the class of z₁). The fourth pivot is exactly
1−γ²/(1+γ²)=1/(1+γ²); the earlier pivots are 1,1,1+γ², the earlier
retained blocks have floors ≥1. No extra refocusing pair occurs. More
generally with z₁^m followed by z₁^{m−1}, …, 1, the last residual is at
most E[(1−z₁/γ)^{2m}]=(2m−1)!!/γ^{2m}.
