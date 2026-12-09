p='/tmp/claude-0/s/454921412071/scratchpad/p450/T3.md'; s=open(p).read()
def R(a,b):
    global s
    assert s.count(a)==1, a[:70]
    s=s.replace(a,b)
R("### Proposition 4.1 (finitely closed programs) — PROVED\n",
  "### Proposition 4.1 (finitely closed programs) — PROVED\nWhat is new here is only the random-K_n perturbation of the given finite-dimensional result. The network case, which\nis the actual question, stays OPEN (below).\n")
R("DΦ(x*; K) has a simple real eigenvalue r > 1 with left eigenvector ℓ,",
  "DΦ(x*; K) has a simple real eigenvalue of modulus r > 1 (either sign; a negative one alternates the sign of the\nescaping component and changes nothing else) with left eigenvector ℓ,")
R("MSE), μP output f₀ = O(n^{−½}) (d = ½), lr above the edge of stability (r = ηλ_max(K) − 1 > 1):",
  "MSE), μP output f₀ = O(n^{−½}) (d = ½), lr above the edge of stability: the unstable eigenvalue is\n1 − ηλ_max(K) = −r with r = ηλ_max − 1 > 1, so")
a=s.index("**Proposition 5.2 (constant row sums) — PROVED.**"); b=s.index("## Lean formalisability")
new='''**Proposition 5.2 (self-similar bounds) — PROVED.** Assume A ≥ 0 with A − I invertible and
α := (A − I)⁻¹1 > 0 componentwise, i.e. (Aα)_i = α_i + 1. This is exactly the condition for the scaling
x_i ↦ λ^{α_i}x_i(λt) to leave ẋ_i = c_iΠ_jx_j^{A_ij} invariant (self-similar blow-up x_i ~ (T−t)^{−α_i}). Then the onset
T (first time max_i x_i ≥ ε₀) satisfies
**c·n^{min_i d_i/α_i} ≤ T ≤ C·n^{max_i d_i/α_i}.**
*Proof.* Let L := max_i x_i^{1/α_i} and m := min_i x_i^{1/α_i}. At an index i attaining L, x_j ≤ L^{α_j} for all j and
A ≥ 0, so ẋ_i ≤ c₊L^{(Aα)_i} = c₊L^{α_i+1}, and d/dt x_i^{1/α_i} = α_i⁻¹x_i^{1/α_i−1}ẋ_i ≤ (c₊/α_i)L². Hence
D⁺L ≤ C₊L² (Danskin: the upper Dini derivative of a finite max is at most the max over active indices), so
L(t) ≤ L(0)/(1 − C₊L(0)t). Thus L ≤ 2L(0) for t ≤ 1/(2C₊L(0)), and L(0) = n^{−min_i d_i/α_i}·O(1). Onset needs
L ≥ min_i ε₀^{1/α_i} = Θ(1), which gives the lower bound. Symmetrically, D⁻m ≥ C₋m², so m blows up (and with it every x_i)
by time ≍ 1/m(0) = n^{max_i d_i/α_i}. Euler steps with η: the same with the recursion y_{k+1} = y_k + ηCy_k². ∎
Constant row sums θ > 1 give α_i = 1/(θ−1), hence n^{(θ−1)d_min} ≲ T ≲ n^{(θ−1)d_max}; for uniform d this is
T = Θ(n^{d(θ−1)}), the symmetric m-factor saddle's n^{d(m−2)} (θ = m − 1).

**Example 5.3 — the Perron root does not determine the onset exponent, even at uniform deficit.**
(a) Referee's example: A = [[0,3],[1,0]], Perron root √3, x(0) = (n⁻², n⁻²). The Perron rule predicts n^{2(√3−1)} = n^{1.464}.
Here α = (2, 1), so Prop 5.2 gives n¹ ≲ T ≲ n². Computed (`onset3.py`): T = 216.7, 2201, 2.204·10⁴ at
n = 10², 10³, 10⁴ (log–log slopes 1.0069, 1.0007), so **T = Θ(n¹)**, the lower bound. The referee independently found
T/n → 2.2048 up to n = 10⁵.
(b) A = [[0,2],[2,0]] (θ = 2, α = (1,1)), x(0) = (n⁻¹, n⁻²): x₁³ − x₂³ is conserved, and
T = n∫₁^∞(u³−1)^{−2/3}du·(1+o(1)) = 1.7666n (= (1/3)B(1/3,1/3)). Computed T/n = 1.737, 1.764, 1.766 at n = 10², 10³,
10⁴. Uniform d = 2 gives T/n² = 1.000, and uniform d = 1 gives T/n = 0.980, 0.998, 1.000. Here κ₁ = 0, so n^{κ₁} is not
the answer either.

**Conjecture 5.4 (sharpness).** For irreducible A ≥ 0 with α = (A−I)⁻¹1 > 0: **T = Θ(n^{min_i d_i/α_i})**, i.e. the lower
bound of Prop 5.2 is attained. This is the referee's formula, for which Prop 5.2 now supplies the proved half.
Evidence (all computed by ODE integration):
- A = [[0,3],[1,0]]: d = (2,2) gives slope 1.0007 (predicted 1); d = (1,2) gives 0.5418, 0.5124 (predicted 0.5);
  d = (2,1) gives 1.0085, 1.0008 (predicted 1). The referee also reports d = (1,3): 0.512, 0.504 (predicted 0.5).
- Ex 5.3(b): exponent 1 = min(1/1, 2/1).
- Constant row sums with uniform d: exact by Prop 5.2.

What is missing is the upper bound. The coordinate attaining min d_i/α_i must pull the others up within the same time
scale (a cascade); irreducibility is the natural hypothesis.

**General A — OPEN** beyond Prop 5.2 and the conjecture. In particular, α > 0 can fail (e.g. Perron root ≤ 1 in some
block, or mixed signs of (A−I)⁻¹1), and then there is no self-similar profile. For networks, the result also needs a
Master Theorem over polynomially many steps (n^{κ}), far beyond T3.4's log n.

---

'''
s=s[:a]+new+s[b:]
open(p,'w').write(s); print('ok')
