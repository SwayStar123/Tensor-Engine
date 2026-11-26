# P150 referee (Claude Opus, native subagent, 2026-11-27), verdicts in brief

## Results
- **The exact condition is right.** Both "optimizer-compatible reduction" theorems hold, and they are near-definitional: c√H = s/d = m, so d6 is exact iff every depth selects the same m.
  - Sol's loss-profile collapse in m is sound, provided m_L(c) is monotone.
  - Astra additionally requires d to be depth-free, which is stronger than needed.
- **The regular joint limit is right.** The error bound (D+MA/λ)/L and the first-order expansion check out. But:
  - the bound covers c_L√H_L, not the transfer ratio from a shallow base, which carries an O(1/L0) error;
  - the proven class (tied or layer-time-smooth parameters) excludes untied i.i.d.-init Adam networks;
  - in the regular α=1 limit, ρ_T tends to a constant, so g = 0. The shipped drift exponent g=0.22 is not derived.
- **Counterexamples** (final-only loss + exchangeability is insufficient): both correct; sol's was verified numerically and is the stronger one.
- **Floor ρ_t ≥ ρ_1 refuted:** both instances were verified numerically.
- **Coherence:**
  - The Gram identities are right.
  - A leading SDE cannot identify g.
  - The linearization formulas are right, but they hold for the frozen-Jacobian model only; B_i(X) belongs inside the expectation.
- **Extensions:** the multi-write, weighted (AttnRes), transported (hyper-connections) and chord (normalized stream) Grams are all correct identities, exact along the realized trajectory only.

## For the engine
- State the premise as G1 (s*/d* constant), with the optimizer-compatible reduction as its sufficient condition, not graph-checkable.
- Check the optimizer half of the reduction from the derivation: per-block lr and ε scale as the reduction requires.
- Implement the weighted, transported and chord Grams as the exact H for AttnRes, hyper-connections and nGPT, with a stated "along the realized trajectory" caveat.
- m-collapse is a documented user-side diagnostic, not shipped, because it needs a loss scan.
- Don't ship ρ_1 as ρ_T: it needs data moments, and the floor is refuted.
- State g as user-asserted, not derived.

## Open
- The regular-limit hypotheses for untied Adam transformers.
- Theory that yields an intermediate g.
- The error of the transfer ratio from a shallow base.
- ρ_T beyond linearization.
- Whether the floor holds on G4's model.
- The empirical m* test.
