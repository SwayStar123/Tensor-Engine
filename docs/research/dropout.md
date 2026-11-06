# Dropout: open work

Done (`docs/done.md`, T12 "Tensor Programs limits for every primitive and dropout leftovers"): the primitive, the
frontend tracing of `nn.Dropout` / `F.dropout` / drop-path / attention-probability dropout, the TP limit and the
nondegeneracy rows. The attention-probability rule is composed from `DROPOUT_NOISE`, the attend's sum over keys and the
stated `SPREAD_ATTENTION`, not a rule of its own.

- **Fading dropout.** Fading per-example dropout with `e < -1/2` exceeds the TP series window; represent its
  typical-path correction without silent pruning. Fading coordinate dropout also remains rejected pending its Poisson /
  LLN aggregate across growing coordinate axes (`-1/2 <= e < 0` is done, `docs/done.md`).
- **A1 vs A2 at alpha = 1.** Harden the transfer sweep (finer grid around p*, lr retuned per depth, a task where a
  moderate p is optimal, a transformer; prepared in `experiments/dropout_transfer.py`); if A2 holds, decide whether the
  engine's default desideratum should be the stream's ratio.
