# F200-G28: first-step response kernels per optimizer transform

Master `bbf02df`. Check: `python fleet/G28/check_kernels.py` (numpy only, ~3 min; output in `check_output.txt`: 26 gated checks pass, 2 approximation errors reported and counted as passed).
No engine, test or doc file is touched.

## Object

One stored matrix W (m x n) read at K uses. Inputs X (n x K), signals D (m x K), gradient G = D X^T.
Input Gram `Sn = X^T X` (population: n S). Signal Gram `A = D^T D` (population: m Γ, rows of D ~ N(0, Γ)).
Step ΔW = T(G) per unit lr; output change of use q: Δh_q = T(G) x_q, ΔH = T(G) X (m x K).

**Kernel** `𝒦 = E ΔH^T ΔH / m` (K x K): the covariance of two uses' output changes per output coordinate
(rows are exchangeable; the mean over signals is zero by sign symmetry). `Σ𝒦 = ΔH^T ΔH` is its sum over rows.

Two quadratures recur (both 1-D, in `check_kernels.py`):

- `Q'(S, Γ) = E_{δ~N(0,Γ)} δδ^T / (δ^T S δ) = ∫_0^∞ det(I + 2tΓS)^(-1/2) Γ (I + 2tSΓ)^(-1) dt`, and `Q = S Q' S`.
- `B(S, Γ) = E_{ξ~N(0,S)} ξξ^T / sqrt(ξ^T Γ ξ) = (2/√π) ∫_0^∞ det(I + 2u²SΓ)^(-1/2) S (I + 2u²ΓS)^(-1) du`.

K = 1: `Q = S`, closed form. Large effective uses: `Q ≈ SΓS / tr(SΓ)` (the engine's `ratio_closure`), an
approximation: 4.7% off at 24 uses with input correlation 0.02, 30% off at correlation 0.3.

## The table

| Transform (engine) | First step T(G) | Kernel | Source | MC |
|---|---|---|---|---|
| SGD (`Identity`) | G | `Σ𝒦 = Sn A Sn`; `𝒦 = n(n+1) SΓS + n tr(SΓ) S` | closed form, exact | pass |
| Momentum (`Momentum` forms) | h0 G; h0 = 1 heavy ball, 1-μ EMA, 1+μ Nesterov, 1-μ² Nesterov EMA | h0² x SGD's | closed form, exact | pass |
| Adam, first step (`Elementwise`, ε → 0) | Sign(G) | `𝒦 = (2/π) n(n-1) Q + n S` | 1-D quadrature, exact in n; closed form at K = 1 | pass |
| Sign / Lion (`damped=False`) | Sign(G) | Adam's | same | pass |
| Adamax (`stock_reading`, read as Adam) | Sign(G) | Adam's | same | pass |
| RMSprop (`PostSecondMoment`, uncorrected V) | Sign(G) / sqrt(1-α) | Adam's / (1-α) | same | pass |
| Adam with ε = u·sd(G) not small | φ(g) = g / (\|g\| + ε) per entry | `n² E_δ[c(σ_δ)² (Sδ)(Sδ)^T / σ_δ²] + O(n)`, c(σ) = E φ(σz) z, σ_δ² = δ^T S δ | 2-D quadrature | not checked |
| Adam, stationary (β2 → 1, zero-mean gradients, fresh inputs per step) | m_t / sqrt(E g²), E g² = tr(SΓ) | `[(1-β1)² Sn Γ Sn + X^T P X] / tr(SΓ)`, P = Σ_{k≥1} h_k² X_k Γ X_k^T; `E P = (1-β1)β1²/(1+β1) tr(SΓ) I`, so the past adds `n S (1-β1)β1²/(1+β1)` | closed form, under the stated premises | pass |
| Row blocks (Adam-mini rows; a vector in one block) | g_ij / RMS(row i) | `𝒦 = n Sn Q'(Sn, Γ) Sn` given X; `n² Q` at large n | 1-D quadrature | pass |
| Column blocks | g_ij / RMS(column j) | `n² B Γ B` (m, n → ∞) | 1-D quadrature | pass |
| Adafactor (`moment="factored"`) | g_ij ‖G‖_F / (‖row i‖ ‖col j‖) | `n² tr(SΓ) B Q' B` (m, n → ∞); exactly Sign(G) at K = 1 | two 1-D quadratures | pass |
| Muon, exact polar (`Orthogonal`) | U V^T | `Σ𝒦 = Sn` exactly, no Γ; ΔH = D (A^-1 # Sn), # the matrix geometric mean | closed form, exact | pass (1e-15) |
| Muon, quintic | U p⁵(s/‖G‖_F) V^T | `Σ𝒦 = Sn^½ f(M^½/sqrt(tr M))² Sn^½`, M = Sn^½ A Sn^½, f = the executed polynomial; M → m Sn^½ Γ Sn^½ | closed form, exact (K x K eigenproblem) | pass (1e-15; 1% at m → ∞) |
| Shampoo (`Kronecker(¼, ¼)`) | U V^T (power 1 - 2(e_l + e_r) = 0), ε = 0 | Muon polar's | closed form, exact | pass |
| Kronecker, other powers p | U s^p V^T | `Σ𝒦 = Sn^½ M^p Sn^½` (p = 1: SGD, p = 0: polar) | closed form, exact | pass (p = ½) |
| SOAP, two-sided (`Rotated`) | U V^T | Muon polar's | closed form, exact | pass |
| SOAP one-sided / blocked, blocked Shampoo | not executed by the engine | none | not derivable here | n/a |
| LARS (`Relative(Identity)`) | ‖W‖_F G / ‖G‖_F | `Σ𝒦 = ‖W‖_F² Sn A Sn / tr(A Sn)` | closed form, exact | pass |
| LAMB (`Relative(Elementwise)`) | ‖W‖_F Sign(G) / sqrt(mn) | `‖W‖_F² / (mn)` x Adam's | 1-D quadrature | pass |

## The one response law this points to

Every row above is one of three shapes.

1. **Entrywise map φ** (SGD φ = id, sign, damped Adam): given a row's signal δ, its entries are i.i.d. over
   columns, and Stein gives the mean change `n c(σ_δ) Sδ / σ_δ`. So
   `𝒦 = n(n-1) E_δ[c² (Sδ)(Sδ)^T / σ_δ²] + n E[φ² ξξ^T]`. A coherent n² part and an incoherent n part.
2. **Singular-value map f** (SGD f = s, polar f = 1, quintic, Kronecker powers): `Σ𝒦 = Sn^½ f(M^½)² Sn^½`. An
   identity, no law of X or D needed. The polar's kernel forgets Γ entirely; Γ enters only the mean ΔH.
3. **Normalisers** (row, column, factored, trust ratio): a scalar or diagonal reweighting of shape 1, read through
   Q' (row norms) and B (column norms).

## Findings against the engine

- `Elementwise.first_step` says factored and several-use block steps "have none over the law" and reads them on a
  draw (`drawn_step`). At large m and n they have the quadratures above (verified to about 1%).
- Row blocks equal the sign step with 2/π replaced by 1 (same Q).
- `ratio_closure` is 30% off Q at 24 equicorrelated uses with input correlation 0.3. The exact Q is a 1-D integral.
- The spectral kernels are exact at any size, so `coupling`'s "T^T T acts on the inputs' span as a scalar" holds
  only for the polar (and Shampoo, two-sided SOAP): the quintic's and other Kronecker powers' kernels read Γ.

## Limits of this report

- Model: Gaussian signals independent across rows, Gaussian inputs i.i.d. across columns, dense inputs. Lookups,
  signal profiles and a population mean gradient are not covered.
- Adam at stationarity is a model result (noise-dominated, β2 → 1, independent steps), checked given every step's
  inputs; the expectation of the past term is checked only through its trace (7.9% off in the run, one realisation of about 60 effective terms).
- Damped Adam (ε not small) is stated, not verified. ε = 0 everywhere else.
- AMSGrad, `Clipped`, `UnitRMS`, `Balanced`, `SignOrthogonal`, `AdEMAMix`, `Corrected`, `Grafted` and manifold
  steps were not in the task list and are not tabulated.
