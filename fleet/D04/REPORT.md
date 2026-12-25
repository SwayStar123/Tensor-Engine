F200-D04 | NEGATIVE | 0 wrong coefficients: every sequence-state model is refused or answered consistently across spellings

# F200-D04: sequence-state models, dynamic soundness hunt

Master bbf02df, verified core built (`tools/build_core.py`), Adam, MSE, tiny config (B 4, T 6, F 5, widths 4/8; third
build 16). 29 models traced through the public path (`trace` -> `derive_for` -> `parameterize`). No finding.
Repros: `python fleet/D04/pN_*.py` from `fleet/D04` (outputs in `*.out`).

## Per model

| Model | Result |
|---|---|
| `nn.LSTM`, `nn.GRU` | Refused: "has no module rule and its forward does not trace" (FX and export both fail). |
| LSTM / GRU / Elman as a python loop over T | Answered (unrolled, tied weights): input 1 / lr 1, recurrent n^-1/2 / lr n^-1, readout n^-1 / lr n^-1. Standard muP. |
| Selective scan, `cumprod` + `cumsum` with `/p` | Refused: "division of two tensors is not supported". |
| Selective scan as a loop (`h = a_t h + b_t u_t`) | Answered, muP exponents. |
| RWKV-4 time-mix (num / den) | Refused: tensor division; the `cat([zeros, u[:, :-1]])` shift is refused too. |
| RWKV-5 style diagonal state loop (no division) | Answered, muP exponents. |
| Linear attention, matrix state `S_t` (einsum or `@`) | Refused: einsum form / "contraction requires 2 position axes". |
| Linear attention, closed form (tril buffer) and as explicit dot-product loops | Answered, identical tables. |
| Delta rule, matrix-state loop | Refused, as above. |

## Hunts on the answered models (all clean)

1. **Loop vs scan, fixed T** (`p2_hunt.py`): `cumsum`, loop + `stack`, loop last state, `cumsum[:, -1]`, `sum(dim=1)`
   give one table. Linear attention closed vs loop (`p4_more.py`): one table.
2. **T as a scaling axis** (`axes={"width", "seq"}`, `p3_time_axis.py`, `p5_seq_respell.py`): every spelling refuses.
   Loops: "the builds trace to different graphs". `cumsum`: growing-positions refusal. `sum(dim=1)`: growing position
   reduction refusal. Tril-buffer matmul / einsum / masked scores: three distinct refusals. No respelling slipped
   through.
3. **Tied weights** (`p4_more.py`, `p5_seq_respell.py`): a readout tied to the input matrix transposed is *not*
   counted independent: `inp.weight` moves to std n^-1/2, lr n^-1/2, eps n^-1/2 (untied: 1, 1, n^-1); hand-checked
   (U^T tanh(Ux) is a coherent sum, Theta(1) at that std). One block repeated over a depth axis is refused, auto and
   with `stacks=`.
4. Hand checks of the linear-attention table (q, k std n^-1, lr n^-3/2, eps n^-1; scores Theta(1) once aligned) agree.

## Notes (not soundness)

- The tied-stack refusal reads "the forward does not execute added block '1'"; the block runs, its parameters are
  shared. A message naming the sharing would be clearer (`frontend.py`, stack checks).
- Reach: nothing with a matrix state or tensor division traces, so stock LSTM / GRU / Mamba / RWKV-4 / DeltaNet are
  all refusals today (todo R2).

Not run: optimizers other than Adam, cross-entropy, numerical conformance of the answered tables.
