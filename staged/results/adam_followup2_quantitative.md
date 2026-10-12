- **Quantitative (second follow-up, unverified).** First step: c_1(q) ≥ (η²κ_q²/(4ε²)) m_2(min{1, εκ_q/(2M_q)}) with
  κ_q² = zᵀQz, Q the activation-derivative Gram E[φ'(p_b·U)φ'(p_c·U)] (closed forms for ReLU and exact GELU), so the
  data condition is signed (input singular values alone do not suffice: a B > d ReLU example is stationary at
  nonzero residuals). Nearly coincident inputs p ± δw: ReLU Θ(δ) at every t and every later history (dead-row event);
  GELU / SiLU Θ(δ²) at t = 1 but Θ(δ⁴) minimax over second-step histories (first-order updates cancel; an even-in-
  readout second-order term survives), so first-step movement does not carry forward. All-t bounds: ReLU uniform over
  every history with full-row-rank inputs; smooth activations uniform over bounded histories, which covers executed
  shallow squared-loss training via a data-only derivative envelope. Plain (non-residual) depth with N(0, 1/n) init:
  bottom-layer movement Θ(2^−L) (ReLU), Θ(4^−L) (GELU / SiLU), so no depth-uniform bound there. Deep squared-loss
  batches: finite-width almost-every-target residuals nonzero; the infinite-width statement remains open. The
  eight-step SiLU / Lion cancellation occurs only in the tail surrogate (rational certificate, c_8 > 6·10⁻⁸).
