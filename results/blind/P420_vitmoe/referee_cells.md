# Disputed cells: vitmoe

Exponents are per axis (width n, depth L, experts N) of the coefficient relative to its base value; cells marked
DISPUTED differ between claim A and claim B; the other rows of each group agree on both sides or are listed as
context. Cell ids are `<parameter>|<coefficient>|<axis>`.

## Linked group — Group 1: attention query / key (q.weight, q.bias, k.weight, k.bias)

| cell id | A | B | |
|---|---|---|---|
| blocks.*.attn.q.weight|init_std|width | -3/4 | -3/4 | context |
| blocks.*.attn.q.weight|init_std|depth | 0 | 0 | context |
| blocks.*.attn.q.weight|init_std|experts | 0 | 0 | context |
| blocks.*.attn.q.weight|lr|width | -5/4 | -5/4 | context |
| blocks.*.attn.q.weight|lr|depth | 0 | 0 | context |
| blocks.*.attn.q.weight|lr|experts | 0 | 0 | context |
| blocks.*.attn.q.weight|eps|width | -5/4 | -3/4 | DISPUTED |
| blocks.*.attn.q.weight|eps|depth | -1 | -1 | context |
| blocks.*.attn.q.weight|eps|experts | 0 | 0 | context |
| blocks.*.attn.q.weight|wd|width | 5/4 | 5/4 | context |
| blocks.*.attn.q.weight|wd|depth | 0 | 0 | context |
| blocks.*.attn.q.weight|wd|experts | 0 | 0 | context |
| blocks.*.attn.q.bias|init_std|width | zero | zero | context |
| blocks.*.attn.q.bias|init_std|depth | zero | zero | context |
| blocks.*.attn.q.bias|init_std|experts | zero | zero | context |
| blocks.*.attn.q.bias|lr|width | -1/4 | -1/4 | context |
| blocks.*.attn.q.bias|lr|depth | 0 | 0 | context |
| blocks.*.attn.q.bias|lr|experts | 0 | 0 | context |
| blocks.*.attn.q.bias|eps|width | -5/4 | -3/4 | DISPUTED |
| blocks.*.attn.q.bias|eps|depth | -1 | -1 | context |
| blocks.*.attn.q.bias|eps|experts | 0 | 0 | context |
| blocks.*.attn.q.bias|wd|width | 1/4 | 1/4 | context |
| blocks.*.attn.q.bias|wd|depth | 0 | 0 | context |
| blocks.*.attn.q.bias|wd|experts | 0 | 0 | context |
| blocks.*.attn.k.weight|init_std|width | -3/4 | -3/4 | context |
| blocks.*.attn.k.weight|init_std|depth | 0 | 0 | context |
| blocks.*.attn.k.weight|init_std|experts | 0 | 0 | context |
| blocks.*.attn.k.weight|lr|width | -5/4 | -5/4 | context |
| blocks.*.attn.k.weight|lr|depth | 0 | 0 | context |
| blocks.*.attn.k.weight|lr|experts | 0 | 0 | context |
| blocks.*.attn.k.weight|eps|width | -5/4 | -3/4 | DISPUTED |
| blocks.*.attn.k.weight|eps|depth | -1 | -1 | context |
| blocks.*.attn.k.weight|eps|experts | 0 | 0 | context |
| blocks.*.attn.k.weight|wd|width | 5/4 | 5/4 | context |
| blocks.*.attn.k.weight|wd|depth | 0 | 0 | context |
| blocks.*.attn.k.weight|wd|experts | 0 | 0 | context |
| blocks.*.attn.k.bias|init_std|width | zero | zero | context |
| blocks.*.attn.k.bias|init_std|depth | zero | zero | context |
| blocks.*.attn.k.bias|init_std|experts | zero | zero | context |
| blocks.*.attn.k.bias|lr|width | not applicable (no optimizer step) | -1/4 | DISPUTED |
| blocks.*.attn.k.bias|lr|depth | not applicable (no optimizer step) | 0 | DISPUTED |
| blocks.*.attn.k.bias|lr|experts | not applicable (no optimizer step) | 0 | DISPUTED |
| blocks.*.attn.k.bias|eps|width | not applicable (no optimizer step) | -3/4 | DISPUTED |
| blocks.*.attn.k.bias|eps|depth | not applicable (no optimizer step) | -1 | DISPUTED |
| blocks.*.attn.k.bias|eps|experts | not applicable (no optimizer step) | 0 | DISPUTED |
| blocks.*.attn.k.bias|wd|width | not applicable (no optimizer step) | 1/4 | DISPUTED |
| blocks.*.attn.k.bias|wd|depth | not applicable (no optimizer step) | 0 | DISPUTED |
| blocks.*.attn.k.bias|wd|experts | not applicable (no optimizer step) | 0 | DISPUTED |

- Claim A: blocks.*.attn.k.bias: declares this parameter has exactly zero gradient (a per-head shift of all keys cancels in the softmax), so it receives no optimizer step and its lr / eps / wd are not applicable.
- Claim B: blocks.*.attn.k.bias: declares this parameter has exactly zero gradient (a per-head shift of all keys cancels in the softmax), so any lr / eps / wd exponents are admissible; the listed values are its chosen member.
- Claim B: q / k split: declares the split of the attention-logit scale between q and k open (q coordinates n^-a, k coordinates n^-(1/2-a), a in [0, 1/2]; width exponents q.weight init -1/2-a, lr -1-a, wd 1+a, eps -1+a; k.weight init -1+a, lr -3/2+a, wd 3/2-a, eps -1/2-a) and picks a = 1/4.

## Linked group — Group 2: MoE router (moe.router.weight)

| cell id | A | B | |
|---|---|---|---|
| blocks.*.moe.router.weight|init_std|width | -1 | -1 | context |
| blocks.*.moe.router.weight|init_std|depth | 0 | 0 | context |
| blocks.*.moe.router.weight|init_std|experts | 0 | 0 | context |
| blocks.*.moe.router.weight|lr|width | -1 | -1 | context |
| blocks.*.moe.router.weight|lr|depth | 0 | 0 | context |
| blocks.*.moe.router.weight|lr|experts | 0 | 0 | context |
| blocks.*.moe.router.weight|eps|width | -1/2 | 0 | DISPUTED |
| blocks.*.moe.router.weight|eps|depth | -1 | -1 | context |
| blocks.*.moe.router.weight|eps|experts | -1/2 | -1 | context |
| blocks.*.moe.router.weight|wd|width | 1 | 1 | context |
| blocks.*.moe.router.weight|wd|depth | 0 | 0 | context |
| blocks.*.moe.router.weight|wd|experts | 0 | 0 | context |

- Claim B: blocks.*.moe.router.weight: declares its width init exponent open (any value <= -1, including zero init) and picks -1.
- Claim B: blocks.*.moe.router.weight, moe.up, moe.down: declare the experts exponent of eps open between -1 and 0 (-1/2 for a steady-state reading of the second moment) and pick -1.
