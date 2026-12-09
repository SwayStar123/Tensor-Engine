p='/tmp/claude-0/s/454921412071/scratchpad/p450/T3.md'; s=open(p).read()
def R(a,b):
    global s
    assert s.count(a)==1, a[:70]
    s=s.replace(a,b)
R("| 3 growing P = n^c | **PROVED at init** (exact dichotomy γ ∈ {½, 1}); trained: heuristic with stated assumptions, theorem **OPEN** |",
  "| 3 growing P = n^c | **PROVED at init for layer 1** (γ = 1 iff M > 0; γ = ½ in probability under an exact zero, with P·rms² → Σλ_kZ_k² in law); deeper layers conditional on uniform kernel convergence; accidental zeros a third (crossover) case, sketch; trained: heuristic, theorem **OPEN** |")
R("| 5 θ > 1 components | **PROVED** for constant-row-sum slope matrices; \"Perron root alone fixes the exponent\" **REFUTED**; general **OPEN** |",
  "| 5 θ > 1 components | **PROVED**: two-sided bound n^{min d_i/α_i} ≲ T ≲ n^{max d_i/α_i}, α = (A−I)⁻¹1 > 0 (contains the constant-row-sum case); \"Perron root fixes the exponent\" **REFUTED** even at uniform deficit; sharpness of the lower bound: **conjecture** |")
R("A limit program L(c): constants c ∈ ℝ^p (lrs, momentum β, wd, init variances, input coordinates, targets).",
  "A limit program L(c): constants c ∈ ℝ^p (lrs, momentum β, wd, init standard deviations σ (not variances), input coordinates, targets).")
R("𝓕 := functions H(z; θ) on ℝ^N × Θ (Θ open), C^∞, with every ∂_z^α∂_θ^β H bounded by C_K(1+|z|)^{p_K} for θ in a\ncompact K.",
  "𝓕 := functions H(z; θ) on ℝ^N × Θ (Θ open), C^∞, with every ∂_z^α∂_θ^β H bounded by C_{K,α,β}(1+|z|)^{p_{K,α,β}} for θ\nin a compact K (the exponent may depend on α, β).")
R("which every scalar argument lies in its domain (e.g. all normaliser energies > 0).",
  "which every scalar argument lies in its domain (e.g. all normaliser energies > 0). Covariances are σ²·(Gram), so in the\ncoordinate σ they stay in S₊ on a full neighbourhood of σ = 0; in the coordinate σ² the statements below are one-sided\nat σ² = 0 (σ² < 0 leaves S₊, where Lemma 1.A does not apply).")
R("in ρ̄'s denominators, the SGD/Muon-type ‖A‖_F² = αᵀ(K^c∘K^d)α) is C^∞ on 𝒪,",
  "in ρ̄'s denominators, the SGD-type ‖A‖_F² = αᵀ(K^c∘K^d)α) is C^∞ on 𝒪,")
R("derivative order already present); polynomial growth *for convenience* (domination; some growth bound is needed for\nthe limits to exist at all, e.g. φ = e^{z²} gives E φ(G) = ∞ at variance ½);",
  "derivative order already present); polynomial growth *for convenience in its polynomial form*, but some integrability\nbound is *necessary* (φ = e^{z²} gives E φ(G) = ∞ at variance ½, so the limit does not even exist);")
R("Let η = tη̂ (all lrs scaled together; momentum β fixed; weight decay coupled, i.e. added to the gradient, or β = 0), (H-smooth).",
  "Let η = tη̂ (all lrs scaled together; momentum β fixed; weight decay λ = tλ̂, on hidden n×n matrices with the width\nscaling λ ∝ n^{−½} so that decay ≍ update), (H-smooth).")
R("replaced by Y; it does not depend on k. If both factors are trained, the same holds with both replaced by their Y's.",
  "replaced by Y. If weight decay is coupled (added to the gradient) or β = 0, or there is no wd, ρ̄_* does not depend on k.\nIf both factors are trained, the same holds with both replaced by their Y's. With hidden-matrix wd, A = W_{k−1} − W₀\ncontains −tΩ_kλ̂W₀, which is not of the form n⁻¹Σα c dᵀ: ‖A‖_F²/n² gains the Θ(1) term t²Ω_k²λ̂²σ_W² plus TP-scalar\ncross terms (at fixed λ instead, n·rms(λW₀) = λ√n → ∞ and ρ_k → 0 for every t: the width scaling is needed).")
R("positive factor Ω_k cancels. ∎ (Decoupled wd with β > 0 weights the two directions Ω_k : (k−1), so ρ̄_* then depends\non k: the coupling hypothesis is *necessary* for k-independence.)",
  "positive factor Ω_k cancels. ∎\n**The coupling hypothesis is necessary for k-independence only** (the t → 0⁺ limit exists at each k regardless).\nExample (referee's): frozen features x, B = 1, readout v trained by heavy ball β with *decoupled* wd, S = Σ_iΔv_ix_i,\nρ = cos(Δv, x). Δv_{k−1} = −t(Ω_kη̂χ₀x + (k−1)λ̂v₀) + O(t²), v₀ ⊥ x in the limit, so\nρ̄_* = Ω_k|χ₀|‖x‖/(Ω_k²χ₀²‖x‖² + (k−1)²λ̂²‖v₀‖²)^{½}. At β = ½, λ̂ = η̂ = |χ₀| = ‖x‖ = ‖v₀‖ = 1: k = 2 (Ω = 1) gives\n0.7071, k = 3 (Ω = 2.5) gives 0.7809. Coupled: ρ̄_* = |χ₀|‖x‖/(χ₀²‖x‖² + λ̂²‖v₀‖²)^{½} for every k.")
R("Mechanism: F(a) = a E[φ′(U)·(P_τφ′)(U)] at τ = a²φ′(U)²,\nP_τ the heat semigroup, which is analytic in τ at 0 iff φ is entire of order ≤ 2 (tanh, SiLU have poles; GELU is\nentire of order 2).",
  "Mechanism (heuristic, pointwise in U, while here τ = a²φ′(U)²\nvaries with U): F(a) = a E[φ′(U)·(P_τφ′)(U)], P_τ the heat semigroup, which is analytic in τ at 0 iff φ is entire of\norder < 2, or of order 2 and finite type (Kowalevski's heat-equation example); the radius is tied to the type. tanh and\nSiLU have poles; GELU is entire of order 2, finite type.")
R("Deciding k_S = ∞ by jets is unsound for these φ (T2 must supply symmetry certificates).",
  "Deciding k_S = ∞ by jets is not known to be sound for these φ (no flat nonzero limit is exhibited, but none is\nexcluded; T2 must supply symmetry certificates).")
R("more generally every scalar in which, conditionally on c-free variables, the constants multiply",
  "(loose sketch, not a theorem) more generally every scalar in which, conditionally on c-free variables, the constants multiply")
open(p,'w').write(s)
print('ok')
