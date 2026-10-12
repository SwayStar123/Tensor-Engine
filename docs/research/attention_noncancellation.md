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

An unverified external result (astra-pro, 2026-10-12) gives an exact checkpoint statistic. For each attention row,
`A_hat=n^-1 sum_j x_tj U_j`, `a_hat=n^-1 sum_j x_tj^2`, and `r_hat=n^-1 sum_j U_j^2` use the actual accumulated
gradient and optimizer state to form `U`; `f_hat=A_hat^2/(a_hat r_hat)` is the squared uncentered cosine. Rows aggregate
as `sum A_hat^2 / sum(a_hat r_hat)`, not a mean of fractions. The shipped optimizer-response probe computes this
statistic. It is a checkpoint observation, not a population guarantee; confidence needs an empirical-law hypothesis.

The same source gives a trained-stream counterexample with an independent Gaussian component, bounded corrections,
positive damping and well-conditioned covariance but response zero despite `gamma=w>0`; its finite-width second
moment is `O(n)`. Covariance-based `P_eff` is therefore wrong for non-Gaussian inputs unless a noncancellation
assumption is supplied. Bounded corrections change the response by at most
`d_t+2 sqrt(2/pi) sqrt(a_G) min(B_b/sqrt(w_G),1)`; independent Gaussian innovation with
`E[B_t|R]R>=0` remains positive. Whole-history Adam uses the Lipschitz constant
`C_T=sqrt(sum_s a_s^2/c_s)` rather than a one-step comparison.

For changing inputs the stated arbitrary-dependence bound is
`|A_2| >= |A_1|-C_2||x_2-x_1||_n-C_2||x_1||_n||g_2-g_1||_n/(eps sqrt(1+beta2))`; large upstream
motion can still make `U_2=0`. With multiple queries, rank `r` observations reveal `r-1` centred contrasts, and the
remaining score variance has leverage gap `1-l_k`; the exact aggregate is
`||(I-Pi_{Sigma^1/2 P}) Sigma^1/2 B||_F^2`, `B=sum_a d_a D_a^T`. The probe checks the required noncancellation
assumption rather than deriving it.
