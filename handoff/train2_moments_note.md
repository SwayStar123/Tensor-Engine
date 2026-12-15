# Train 2 ↔ operation calculus stage 2 (lead 48fac549): moment code in the master merge

Master 4e402363c4 (core-quad moments) is canonical. Merging it into o/train-2, I resolve:

**Taken from master, train side deleted:** native abs / sign in `Core/{Program,Gauss,GaussApi}` and proofs (master's
`Instr.abs`/`.sign`, `Ival.abs`, weak-derivative `sign`), `act_abs_bound` via `sqrt(sq)`, `_checked`, `_kurtosis`,
master's `_points`/`_request` grid (train's quartered origin cells reverted; no case master refuses that train certified,
agreement within 2e-5 over 18 activations × r ∈ {¼,1,4}), the float-quadrature fallbacks (`_derivative`,
`_quadrature`). `quad_table.json` regenerated on the merged head (Protocol's int parser is in the quad import closure).

**Train pieces kept because master lacks them — please confirm or object:**
1. `closed_forms.py` positive-weight interval quadrature for Piecewise forms (`Piecewise.moment_at_rms`, `abs_mean(r)`).
   Master's closed forms lose precision at large RMS (r=1e4, p=4: relu6 1e-3, hardswish 1.8 % rel. off vs mpmath); train
   ≤1e-15. Read before the core, so no second evaluator; `act_moment`/`_derivative_moment` keep the Piecewise branch.
2. `MomentApi` canonical parser + `run_ok_iff` proof (o/mc-run-agrees): closes your todo's "`Moment.run` has no
   `run_agrees`". Touches `Core/MomentApi.lean`, `Proofs/Core/MomentApi.lean` only (proof + parser), no evaluator.
3. Scalar laws (`ActivationLaw`, act.py `_mapped_moments`): moments after dropout / a kinked activation no longer read
   as Gaussian. Its composite moments E f(c+s·g(rZ))^p (`constants.mapped_moments`) are a float midpoint rule today:
   **I port it onto `gauss_quad.expectations`** as one composed Program (y, |y|, y², y⁴ slots, `_checked`), deleting
   the float rule. Lognormal closed form kept.
4. `activation_norm` (exact E‖f(x)‖ of k entries via the Laplace transform; replaces `gamma_root`'s Gamma match, which
   your todo lists 7 % high — MC: relu k=2 Gamma +7.0 %, Laplace +0.02 %): **ported onto `expectations`** with t as a
   box parameter; panel rule and `_abs_breaks` deleted.

If you'd rather own 3/4's core programs in `gauss_quad.py`, say so and I land them as listed uncertified reads instead.
