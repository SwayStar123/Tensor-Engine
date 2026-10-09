"""A fixed-rank bottleneck followed by a zero-initialised matrix.

This is the part of the two-step adapter program that ordinary NETSOR-transpose does not cover: the
bottleneck has fixed dimension, so its CLT limit remains random rather than becoming an empirical moment.
"""
from .core import Claim

AREA = "LoraLimit"
LEAN_IMPORTS = ("TensorEngine.Proofs.LoraLimit.Core",)
EXTRA_THEOREMS = ("LoraLimit.step1_nonzero_witness",)

FIXED_RANK_ZERO_INIT = Claim(
    name="fixed_rank_zero_init",
    used_by=("the fixed-output fluctuation retained by `tp.series.bilinear` and the exact-zero onset reported by "
             "`provenance.first_steps` for a zero-initialised matrix after a fixed-rank bottleneck"),
    statement=("Fixed rank r, with no architecture-specific assumptions. Let u_N : Fin r -> R be the random CLT "
               "bottleneck value at width N, let g be the downstream signal, and take the following sign/Adam-limit "
               "first update of a zero matrix: B1_ik = -eta sign(g_i u_Nk). The executed adapter output is exactly "
               "-eta sign(g_i) sum_k |u_Nk| when g_i is nonzero. The upstream matrix has zero first update because "
               "B0 = 0. If u_N converges coordinatewise to u, the output converges to the same nonzero random "
               "function of u. This theorem bounds the executed first-step adapter, conditional only on the CLT "
               "bottleneck convergence; it does not assert that convergence or independence. Its explicit r=1 "
               "witness has u=g=eta=1, output -1, hence is nondegenerate."),
    terms=(),
    lean_identity="""
(∀ {r m : ℕ} (η : ℝ) (u : Fin r → ℝ) (g : Fin m → ℝ),
    (∀ i, g i ≠ 0) →
    (∀ i, LoraLimit.out (LoraLimit.signStep η u g) u i = -η * Real.sign (g i) * ∑ k, |u k|) ∧
    LoraLimit.upstreamGrad (r := r) (fun (_ : Fin m) (_ : Fin r) => (0 : ℝ)) g = fun (_ : Fin r) => 0) ∧
(∀ {r m : ℕ} (η : ℝ) (uN : ℕ → Fin r → ℝ) (u : Fin r → ℝ) (g : Fin m → ℝ),
    (∀ k, Filter.Tendsto (fun N => uN N k) Filter.atTop (nhds (u k))) →
    ∀ i, Filter.Tendsto (fun N => -η * Real.sign (g i) * ∑ k, |uN N k|)
      Filter.atTop (nhds (-η * Real.sign (g i) * ∑ k, |u k|))) ∧
LoraLimit.out (LoraLimit.signStep 1 (fun _ : Fin 1 => 1) (fun _ : Fin 1 => 1))
  (fun _ => 1) 0 = -1
""",
)

CLAIMS = (FIXED_RANK_ZERO_INIT,)
