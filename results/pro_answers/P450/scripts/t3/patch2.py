p='/tmp/claude-0/s/454921412071/scratchpad/p450/T3.md'; s=open(p).read()
def R(a,b):
    global s
    assert s.count(a)==1, a[:70]
    s=s.replace(a,b)
R("**m₂ = Σ_u E[Z^{dh_{1,u}}]·(β_u − η_W χ_{1,u} K_u(ξ))**, β_u := E[∂Z^{x₂(ξ)}/∂Ẑ^{W₀ᵀdh_{1,u}}],",
  "**m₂ = Σ_u E[Z^{dh_{1,u}}]·(β_u − η_W χ_{1,u} K_u(ξ))**, β_u := σ_W² E[∂Z^{x₂(ξ)}/∂Ẑ^{W₀ᵀdh_{1,u}}] (Yang's Ż carries σ_W²),")
R("killing every l = 0 term. The same computation at θ₁ has only l = 0 terms. ∎\nBiases: a trained bias of h adds −η_bχ_{1,u}E[Z^{dh_{1,u}}] terms; weight decay multiplies β_u by (1−λη)².",
  "killing every l = 0 term. The same computation at θ₁ has only l = 0 terms. ∎\nBiases: a trained bias of h adds −η_bχ_{1,u}E[Z^{dh_{1,u}}] terms. Decoupled weight decay (W ← (1−λη)W − ηg):\nW₂ = (1−λη)²W₀ − η((1−λη)+β_mom)g₀ − ηg₁, so the same proof gives\nm₂ = Σ_u E[Z^{dh_{1,u}}]((1−λη)²β_u − η_Wχ_{1,u}K_u(ξ)), where **every** quantity (dh₁, x₂, χ₁, K, and β_u, whose\nderivative already contains the rescaled W₁ᵀdh₁ = (1−λη)W₀ᵀdh₁ + …) is that of the run with decay. The v1 remark\n(\"wd multiplies β_u by (1−λη)²\") was ambiguous on this point; this is the precise form.")
R("Actual n×n network, t = 0.4, 12 seeds: n = 8000:\nm₁ = −0.0005 ± 0.0093 (sd), m₂ = 0.0500 ± 0.0101 vs limit 0.0506; n = 2000: m₂ = 0.0384 ± 0.025.",
  "Actual n×n network, t = 0.4, 12 seeds, mean ± se:\nn = 8000: m₁ = −0.0005 ± 0.0027, m₂ = 0.0500 ± 0.0029 vs limit 0.0506; n = 2000: m₂ = 0.0384 ± 0.0072 (the referee's\nindependent 8 seeds at n = 8000: 0.0476 ± 0.0044). A check of ≈ 6–10 % precision, consistent with the limit.\nScope: k_S = 3 is a theorem for this model (frozen features, B = 1). For general networks the result is Thm 2.1 plus\nthe certificate M ≠ 0; nonvanishing of M and genericity in deep SiLU/GELU nets are not proved.")
open(p,'w').write(s); print('ok')
