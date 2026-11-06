# Probe-measured structural inputs: open work

Structural inputs the engine cannot derive from the graph, and the SOAP spread / damping items that rest on them (todo P2.12, P3.20-23).

## P2.12 Probe-measured structural inputs
The frontend measures, from one or a few forward/backward passes, and annotates the IR:
- P_eff (and its growth with width; P_eff = S_qq w / γ², T3);
- position correlation beta;
- gradient noise scale;
- the decay exponents of E[δδᵀ] and E[xxᵀ] per hidden layer (SOAP's spread is derived from them, `Rotated(decay=...)`,
  T7; Muon's gain at K > 1 uses reads the spectra themselves, `SpectralProbe`, T11), with the identification condition
  n_eff ≳ n^(1-a); then predict the transformer's 26 / 52 / 74 and 4.7 / 6.1 / 6.3 from the measured spectra (GPU task);
- Muon's effective rank, set by the decay of the gradient's singular spectrum (`Orthogonal` assumes a flat spectrum
  over min(R, fans), `calculus.FLAT_SPECTRUM`; findings 2026-10-02), like SOAP's spread;
- gamma (P1.7, `adam_clock_rule.md`);
- attention's effective number of keys K_eff = 1 / sum_k p_k^2: the softmax / attend rules assume spread attention
  (K_eff ~ keys, `assumptions.SPREAD_ATTENTION`); sharp heads and attention sinks at long context have K_eff ~ O(1),
  where per-entry and init readings under-estimate; the score lrs hold (findings 2026-10-29).
These are inputs to the theory, like shapes, never fitted rules. Goal: predict HDiT's drift.

## P3.20 Envelopes for init scales
Sigma is still pinned to per-axis values.

## P3.21 SOAP's spread
Derived from the gradient covariance's spectral decay (2026-10-03, T7: `Rotated(decay=...)`, `gradient_spectrum`;
spread = clip(2 (1 − a), 0, 1); done.md "T7, SOAP's spread from theory"), asymptotic: over a 4x range of widths the
apparent spread is a local slope between 2 (1 − a) and 1. Open: the decays a_out, a_in themselves, which are
structural inputs from the probe (P2.12). SOAP's measured (0.75, 0.2) is not predicted: inverted through the model it
gives asymptotic spreads (0.63, 0), a hypothesis for the GPU run.

## P3.22 SOAP's damping floor
SOAP's rank-one rule needs eps / ||G||_F above float32's noise (findings 2026-10-02; the conformance failure was the
harness's base eps 1e-12, now `validate.BASE_EPS = 1e-4`; SOAP passes). Stated as `calculus.DAMPING_ABOVE_ROUNDOFF` on
two-sided rank-one `Rotated`. Open: a dtype-aware damping floor in the executor relative to ||G||_F (a numerical
constant, not a fitted one; a clean floor needs ~sqrt(n) u ||G||_F, which starts to damp genuine dense coordinates near
n ~ 4096 in float32): decide with evidence.

## P3.23 SOAP's second moment at a basis refresh
Stays with the eigenvalue rank (stated approximation, 2026-10-05). Open: a transport option (rotate v with the basis
change) and evidence on which one tracks the true second moment near degenerate eigenvalues.
