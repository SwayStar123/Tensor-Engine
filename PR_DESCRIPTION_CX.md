Adds certificates for three solver statements. Each statement is removed only where its check proves the reading; otherwise it remains explicit, with the refusal recorded. Certification leaves coefficient formulas unchanged.

- **Previous-solve fixed point:** checks self-consistent frozen reads, monotonicity of the formal build, containment of the solved rows, and preservation of refused desiderata. The shipped-operation negative control `test_negative_control_a_refused_desideratum_is_met_from_a_lower_read` shows why the last condition is needed.
- **Inits held on joint rays:** checks exact rule equality over a parametric atlas. Derived shares, grown starts, pretrained inits, and exchange rows retain their stated limitations.
- **Exchange midpoint:** checks exact stream-preserving loss rescalings, every moved rule, and the transforms' recursively declared gradient, weight, and damping homogeneity. Noncovariant transforms, incompatible damping grades, manifolds, and coupled L2 retain the statement. Certificates are keyed to update descriptors. Executed trajectories validate these declarations; no sampled execution or numerical tolerance participates in certification.

The fixed-point checker has a Lean soundness proof; its Python/Lean boundary is documented in the claim. The held-init atlas and exchange checker have no Lean certificate.

Review fixes address fp16 row-norm overflow in `Balanced` and weight-RMS underflow in `Relative`, with paired-scaling regressions. Execution validation now uses exact binary-compatible pairs instead of the eight-ulp and `1e-13` allowances.

**Verification pending:** no tests, Lean commands, builds, or generators were run for these review edits. Earlier results at `8a2bea879` are historical and do not verify this revision. `NOTES_CX.md` contains the regression names, cloud verification commands, and generated-file handoff. The execution golden must be regenerated and checked on the Windows reference machine.
