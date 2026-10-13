# Attention first-step Adam non-cancellation

Covariance-based T2 is false for nonlinear RMS-normalised inputs. For `K=3`, `h=8`, `|f|h=0.05`, linear loss `D=1`,
take independent coordinatewise Rademachers and rows `Y1=A`, `Y2=(R+0.1B)/sqrt(1.01)`,
`Y3=(R+0.1C)/sqrt(1.01)`. They are RMS-normalised, the Gram law is positive definite with
`λ_min=0.01/1.01`, and the regime is unsaturated, yet `sign(z_j)=R_j` pathwise. Thus
`E(x1ᵀ sign(z))²=n` while `γ²/w≈0.2`: the action is `O(n)`, not the predicted `O(n²)`. Ratios to the T2
normalisation were `0.072`, `0.019`, `0.0049` at `n=64,256,1024`.

What can replace HL requires a uniform empirical law over all coefficient vectors (the realised backward coefficients
may depend on everything), a backward-relevant Gaussian innovation after conditioning on downstream observations,
with residual covariance `Ŝ-ŜP(PᵀŜP)⁺PᵀŜ`, and a positive optimizer response. The last quantity depends on
the law and optimizer history and is not implied by covariance; the innovation vanishes when every value direction is
observed.

Positive results remain: T1 for arbitrary signed uses from a Gram lower bound and fourth moment; value T2 pathwise
for nonnegative inputs and for odd monotone nonlinearities of Gaussian preactivations with nonnegative correlations;
explicit query/key constants when the residual reads `X` and current values only through `o`; a fixed-loss,
all-finite-time theorem for frozen inputs and simultaneous Q/K/V Adam; and a many-head theorem with shared output
projection (`-uᵀΔz >= c > 0` with high probability). Arbitrary Adam histories can cancel exactly
(`G2=-β1 G1`). Changing inputs, multi-query and fully coupled training remain open.

The correct object is `F_U,t=E[A_t(Θ)²]/E[a_Θ r_U(Θ)]`, where `A_t=E_ν[X_t U_Θ(Z)]` and
`r_U=E_ν[U²]`. Here `U` is the actual whole-history optimizer functional and all uses are aggregated before it is
applied. The linear overlap `Q_t=E[χ²/ω]` agrees only for conditionally Gaussian coordinates, up to `2/π` at
zero epsilon. RMS normalisation does not centre: the intercept term `μ_t E[U(G)]` remains.

The attention application also remains open because arbitrary targets can make the residual zero; it needs an explicit
residual small-ball hypothesis plus score and upstream branch bounds. The Gram-conditioned model, HL and conditional
second-moment identity also remain to be formalized and tied to the engine probe.

The shipped probe measures the row-aggregated squared uncentered cosine at a checkpoint; it is diagnostic only.
Population and attention guarantees remain open pending an empirical-law/noncancellation assumption and checked
changing-input and multi-query bounds.
