# F200-V19 preregistration: break-it of the init row-moment calculus

Written before any script was run (master bbf02df). No engine, test or doc edits.

## Object

Row state: second moment m = E|x|^2 with bounds lo <= m <= hi, and K = E|x|^4 / (E|x|^2)^2 (>= 1; a row is one
token vector, the expectation is over the input law and the init). master ships no (lo, hi, K) propagator under
that name; the nearest shipped pieces are `Core/InitMoment.lean` (`Draw.fresh`, `projected`, `budget`) and the
stated premise `PROJECTION_MOMENTS` ("bounded kurtosis"). The claims are therefore tested as mathematical
statements, and each break is classed as IN SCOPE (the claim as worded is false) or SCOPE BOUNDARY (false only
outside a premise the shipped engine already refuses, named).

## Claims, attacks, predictions

C1. y = W x, W n_out x n_in i.i.d. N(0, s^2) independent of x: K_y = K_x (1 + 2/n_out) exactly.
 - A1 heavy-tailed, sparse (one-hot), correlated-coordinate x laws (finite support, K_x exact). Predict: HOLDS
   (conditional chi-square), any n_in, any x law with finite fourth moment.
 - A2 tied W_O: x = W^T u, y = W x. Predict: BREAKS (x depends on W).
 - A3 "Gaussian" init that is not Gaussian: torch `trunc_normal_` (+-2 sd), uniform, Rademacher. Predict: BREAKS,
   factor 1 + 2/n_out + (kappa_w - 3) p4(x) / n_out, p4 = E sum x_j^4 / E|x|^4-weighted; worst on sparse x.
 - A4 batch-pooled reading (K of the mean of |y_b|^2 over B rows sharing W). Predict: factor < 1 + 2/n_out unless
   rows are collinear.
 Pass band: |K_y / (K_x (1 + 2/n_out)) - 1| <= 4 delta-method standard errors; a break needs > 6.

C2. Normalisers never raise K. Exact enumeration on finite-support laws through the torch ops.
 - B1 RMSNorm, eps = 0 and eps > 0, random search over 2000 finite laws. Predict: HOLDS (K_y = 1 at eps 0;
   s/(s+eps) is star-shaped so K falls).
 - B2 LayerNorm (centring) with constant rows / rows of variance << eps. Predict: BREAKS (K_x = 1, K_y > 1).
 - B3 BatchNorm on one-hot rows with unequal channel frequencies. Predict: BREAKS.
 - B4 RMSNorm with a non-uniform elementwise gain on sparse rows. Predict: BREAKS (not an init state when gain = 1).

C3. Depth-L residual stack, multiplier a = L^-alpha: K bounded in L iff alpha >= 1/2.
 - D1 linear fresh-Gaussian blocks x' = x + a W x, W ~ N(0, 1/n). Closed form predicted:
   m factor (1 + a^2) per block; K factor 1 + (4 a^2 + 2 a^4) / (n (1 + a^2)^2) per block. So K_L / K_0 ~
   exp(4 L^(1-2 alpha) / n): alpha = 0.4 grows at fixed n, but NOT when n grows with L^0.2 / n -> 0 (width first).
   Predict: "alpha = 0.4 must grow" holds at fixed width, fails width-first; m itself always grows at 0.4.
 - D2 pre-norm branch x' = x + a W rmsnorm(x). Predict: m grows like L^(1-2 alpha) at 0.4 but K does NOT grow
   (falls toward 1 + 2/n-like): "only if" BREAKS for K.
 - D3 depth-tied W (same W in every block), alpha = 1/2. Predict: m and K blow up like exp(c sqrt L): "if" BREAKS
   outside `Draw.fresh` (depthTied); bounded needs alpha >= 1.
 - D4 heavy-tailed x_0 at alpha >= 1/2. Predict: ratio K_L / K_0 bounded (holds).
 Monte Carlo checks of the closed forms: same 4 / 6 standard-error bands.

## Verdict rule

Per claim: HOLDS / BROKEN IN SCOPE / BROKEN AT SCOPE BOUNDARY, with the smallest counterexample. Seeds fixed in
the script; float64; nothing fitted.
