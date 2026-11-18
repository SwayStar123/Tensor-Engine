# κ_model: definition, why 1/κ_model sets the base constant, and when it cannot

## Definition (init statistics only)

An arm fixes init θ₀ and per-group lr ratios r_g (engine arm: the engine's rules at the target's sizes; global arm:
r_g = 1, PyTorch init). Training is a one-parameter family in the base constant c, lr_g = c·r_g.

- Δ_b(c): one AdamW step from θ₀ on training minibatch b (the run's betas, ε, weight decay; bias-corrected, so the
  step is −c·r_g·(g/(|g|+ε_g) + wd_g·θ₀)).
- z(θ): logits on a fixed held-out probe (64 validation windows × 32 positions), centred over classes per position
  (the softmax-invariant shift removed).
- **κ_model(c) = E_b ‖z(θ₀ + Δ_b(c)) − z(θ₀)‖_rms / c**, E_b over 8 independent minibatches; read at the
  **source's operating base** c_op (its measured optimum), a finite step. κ_loss(c) = E_b [L(θ₀) − L(θ₀ + Δ_b(c))]/c
  on the probe is the loss-rate variant.
- Prediction: log₂ c*_B − log₂ c*_A = −log₂(κ_B/κ_A); lr_g(B) = r_g(B) · c*_A · κ_A/κ_B.

**Assumption (stated, not derived):** in the delta-rule mixers the tangent κ (c → 0) is ill-conditioned (P132
referee, `cl-verify-p132`), so the rate that matters is the response to a step of the operating size. One finite
definition is used for every model so the ratios compare like with like; where the tangent exists (dense), the
finite and tangent readings are both reported.

## Why 1/κ_model sets the base constant

Theorem S (`docs/research/cross_arch_conversion.md` §1, at `1e2997a3`): in (Q), a group's optimal output-space rate ρ*
is a data statistic, ρ = κ·c, so c* = ρ*/κ. If A → B acts on **every** group through one common Jacobian factor s
(s_h = s, exposure e_h = 1, residual share ρ_h = 1), every κ_h and the summed first step scale by s, the whole loss
surface in c of B is A's at c·s, and c*_B = c*_A·κ_A/κ_B exactly ("a common s is one global scalar"). The engine
rules already carry the exponents along width (and depth, batch, duration), so at fixed engine-rule ratios the only
remaining freedom is that one scalar, and κ_model is the init statistic that measures it.

## When it should fail

1. **Not a common rescale.** κ_model is the norm of the *summed* step, dominated by whichever groups move the output
   most at init. If the change rescales groups differently (res4: block outputs ×¼, embedding and head not), c* is
   set by a combination of per-group optima the summed norm does not weight correctly.
2. **A constraint outside output space (out8).** Logits ×⅛ is a common Jacobian rescale *at the output*, so (Q)
   predicts exactly +3 octaves. But Adam normalises every gradient, so the hidden updates per unit c are unchanged:
   at 8× the lr the internal features move 8× more per step. With feature learning the optimum balances the output
   rate (wants +3) against internal feature stability (wants 0), so the true shift lies strictly between, and an
   output-only κ overshoots. This is (Q)'s linear-response premise failing, not a measurement error; neither the
   logit nor the loss rate can see it, since both read the output.
3. **Mass, not Jacobian (ffn4, new components).** Added parameters change the residual share ρ_h; Theorem S's factor
   ρ_h^{1/(α+1)} is a data statistic κ does not carry (Theorem I for unmatched components).
4. **Transient directions (negative control).** Adam's first step is sign-like: every coordinate moves by c·r_g
   whatever its SNR or how long its direction stays useful. A direction that is learned in a few steps and then
   stops (logits of classes that never occur, pushed down coherently) inflates κ but not the rate that matters
   over training, so c* should not move while κ_model does. `dense_pad8` (vocabulary padded 65 → 520, the extra
   classes never occur) is built to fail this way.
5. **Regime / exponent change.** If B moves a group to another clock or noise regime, the exponents themselves
   change and no scalar fixes them.
