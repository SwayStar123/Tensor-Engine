
## Additional notes for this probe-group comparison
- The question has several independent networks; each source answers per network. Keep one set of tables per network
  (Table 1 AdamW, Table 2 SGD, Table T tensors), rows by `named_parameters()` name.
- The `engine` file has one section per network (`########## network <Class>`). Each table section is followed by a
  `--- tensor scales` block: one line per traced op, `kind [param]: inputs -> output | forward | gradient | per-step
  change`, each an exponent monomial of the typical entry RMS (forward at init; loss gradient at init; change per step
  under that table's rules); `None` = not derived. Traced tensors are named after the op that made them (a parameter
  use's output carries the parameter's name, e.g. `a.weight` = the output of `a`). Map each source tag `[tN]` to the
  traced tensor by the expression it marks, and record the mapping (with any tag that has no traced tensor, e.g. one
  inside a fused kernel: those cells are `n/c` for that source) in the mapping-and-notes file. Use the Table 1 (AdamW)
  tensor block for Table T.
- There is no Muon table here; ignore the Muon instructions above. SGD has no ε: `-` / "irrelevant" agree.
- In the cells file, Table T cells are compared like any other cell (AGREE/DIFF), per network and tag.
