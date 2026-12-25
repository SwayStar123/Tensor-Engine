F200-LD1 | DONE | A compile -> Net bridge would generate about 45% of Transformer/ (1,596 of 3,541 lines) and 49% of PreNormLimit/ (2,200 of 4,487): above the 40% bar, but half of each directory is architecture mathematics it cannot touch.

Master bbf02df. Lines are non-blank; file headers and imports go to the file's main tag. Per-lemma tags:
`transformer_tags.tsv` (377 declarations), `prenormlimit_tags.tsv` (337).

| tag | Transformer decls / lines / % | PreNormLimit decls / lines / % |
|---|---|---|
| 1 well-order | 13 / 103 / 2.9 | 88 / 517 / 11.5 |
| 2 exec = denote | 128 / 1,241 / 35.0 | 117 / 1,381 / 30.8 |
| 3 regularity | 22 / 147 / 4.2 | 9 / 181 / 4.0 |
| 4 pivots | 31 / 249 / 7.0 | 9 / 121 / 2.7 |
| 5 rates | 15 / 105 / 3.0 | 0 / 0 / 0 |
| architecture maths | 168 / 1,696 / 47.9 | 114 / 2,287 / 51.0 |

- **Generated:** tags 1, 2, 3, 5 in both; PreNormLimit's pivots too (first-use pivots, the case `Proofs/Core/NetsorPivots.lean` proves once).
- **Not generated:** Transformer's pivots (`InitGram.lean`): they need Gram(x_l) ⪰ I from orthonormal tokens and serve G2, not the limit (G1 uses `NoAtom.of_reg`).
- **Architecture maths:** Transformer G2 feature learning (1,405) and G3 QK parity (291); PreNormLimit one-step depth bounds (1,393), the q_l recursion and depth (662), ε = 0 (208).
- **Tag 2 includes** the executed-network spec and statements (Transformer 247 lines), which a bridge replaces rather than proves, and per-primitive derivative lemmas (`FwdDiff.lean`, `GradTail.lean`) owed once per primitive.

Caveats, not checked: `compile` targets `Core.Netsor.Prog` (init pass and SGD tape), not `AdamNet.Net`; whether it accepts
softmax and RMS-norm rows or the Adam run was not verified, so both figures are upper bounds. Tagging is by reading
declarations and docstrings, file default plus per-declaration overrides; nothing was built.
